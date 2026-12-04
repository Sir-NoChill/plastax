"""The products of a bucket of connection rows: CSR, Triton and XLA."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, no_type_check

import jax
import jax.numpy as jnp
from jax.experimental import sparse as jsparse
from jaxtyping import Array, Float

from plastax import monoid
from plastax._types import (
    DEAD,
    FROM_ID,
    WEIGHT,
    ConnField,
    UnitField,
)
from plastax.state import (
    Columns,
)

if TYPE_CHECKING:
    pass


def linear_input_field(conn_half: object, unit_half: object) -> UnitField[Any] | None:
    """The unit field a pass is linear in, or None.

    A ForwardConnPolicy or BackwardConnPolicy may declare, structurally,
    `linear_input`: a unit field F such that its `map` is exactly
    `WEIGHT * u[F, other]` (the source unit for forward, the destination for
    backward). When the unit half's `combine` is the additive monoid of one of
    `monoid.LINEAR_SEMIRINGS`, the pass's accumulation is a sparse matrix
    product, which the CSR layout computes with cuSPARSE instead of the
    per-connection map; `apply` is unchanged. The declaration is trusted --
    `map` is not consulted on the CSR path -- so it must be true.

    Args:
        conn_half: The connection half of a forward or backward pass.
        unit_half: The unit half of the same pass.

    Returns:
        The declared field when the pair qualifies, else None.
    """
    field = getattr(conn_half, "linear_input", None)
    combine = getattr(unit_half, "combine", None)
    if isinstance(field, UnitField) and any(
        combine is semiring.add for semiring in monoid.LINEAR_SEMIRINGS
    ):
        return field
    return None


def bucket_csr(
    bucket: Columns, num_units: int, *, rows: ConnField[Any], cols: ConnField[Any]
) -> jsparse.BCSR:
    """A `(num_units, num_units)` CSR view of one bucket's live edges.

    Built on device from the arena in one radix sort (by `rows`), so it is
    always current: in-place churn needs no invalidation. Dead slots stay in
    the view as explicit zeros in an extra null row `num_units` (the matrix is
    `(num_units + 1, num_units)`; callers slice the product), keeping every
    shape static without touching a real unit's row.

    Args:
        bucket: The bucket's columns.
        num_units: Total unit count (the matrix side).
        rows: TO_ID for the forward (rows are destinations), FROM_ID for the
            backward's transpose.
        cols: The other endpoint column.

    Returns:
        The BCSR matrix whose row r < num_units holds the weights of the live
        edges with `rows == r`, at column `cols`; row num_units is the dead
        slots' null row.
    """
    dead = bucket[DEAD.name]
    cap = dead.shape[0]
    row_id = jnp.where(dead, jnp.int32(num_units), bucket[rows.name])
    _, perm = jax.lax.sort_key_val(row_id, jnp.arange(cap, dtype=jnp.int32))
    sorted_rows = row_id[perm]
    counts = jnp.zeros((num_units + 1,), jnp.int32).at[sorted_rows].add(1)
    indptr = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(counts)])
    values = jnp.where(dead[perm], jnp.float32(0.0), bucket[WEIGHT.name][perm])
    return jsparse.BCSR(
        (values, bucket[cols.name][perm].astype(jnp.int32), indptr),
        shape=(num_units + 1, num_units),
        indices_sorted=False,
        unique_indices=False,
    )


# Elements (edges x batch lanes) per Triton program: the edge block shrinks as
# the batch widens so a program's tile stays this size (a 512-edge block at
# B = 32 spilled and ran 25x slower). 1024-4096 and 2-8 warps time within
# ~7 % of each other at 5.4M edges.
_TRITON_TILE = 2048

# Widest padded batch at which the backward product pre-reduces each run of
# equal targets inside a tile before its atomic. Buckets are source-major, so
# the backward's targets (FROM_ID) come in runs of one source's fan-out, and
# unreduced they serialise on one address: at 5.4M edges the pre-reduction
# makes the backward 2.2x faster at B = 1 and 2, 1.2x at 8, and 1.3x slower
# at 32, where the in-tile scan costs more than the contention.
_TRITON_SEGMENT_MAX_WIDTH = 8


@functools.cache
def nvidia_triton_available() -> bool:
    """Whether the jax_triton kernel can run here.

    That needs an NVIDIA (CUDA) default backend with `jax_triton` and `triton`
    importable (the `plastax[triton]` extra).

    Returns:
        True when the Triton edge kernel is usable.
    """
    if jax.default_backend() != "gpu":
        return False
    try:
        platform_version = jax.devices()[0].client.platform_version.lower()
    except Exception:  # noqa: BLE001 - any failure means "not known to be CUDA"
        return False
    if "cuda" not in platform_version:
        return False
    try:
        import jax_triton  # noqa: F401  # ty: ignore[import-not-found]
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


# no_type_check keeps jaxtyping's test-time import hook from wrapping the nested
# kernels, which would hide their closure (`tl`) from Triton.
@functools.cache
@no_type_check
def _triton_edge_kernel() -> Any:
    """The Triton kernel, built on first use so plastax never imports triton."""
    import triton
    import triton.language as tl

    # Triton kernel arguments are pointers and constexprs, which carry no
    # Python annotations the type checkers understand.
    @triton.jit
    def segment_add(f1, v1, f2, v2):  # noqa: ANN001, ANN202
        # Segmented sum over (run-head flag, value): associative for any flags.
        return f1 | f2, tl.where(f2 != 0, v2, v1 + v2)

    @triton.jit
    def edge_product(  # noqa: ANN202
        tgt_ptr,  # noqa: ANN001
        src_ptr,  # noqa: ANN001
        w_ptr,  # noqa: ANN001
        dead_ptr,  # noqa: ANN001
        x_ptr,  # noqa: ANN001
        out_ptr,  # noqa: ANN001
        n_edges,  # noqa: ANN001
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
        SEGMENTED: tl.constexpr,
    ):
        start = tl.program_id(0) * BLOCK
        offs = start + tl.arange(0, BLOCK)
        m = offs < n_edges
        # Dead slots are masked here rather than sent to a null row: every
        # such atomic hits one address and serialises (3.9x slower at 5 %
        # dead slots, 13x at 20 %).
        live = m & (tl.load(dead_ptr + offs, mask=m, other=1) == 0)
        t = tl.load(tgt_ptr + offs, mask=m, other=0)
        s = tl.load(src_ptr + offs, mask=m, other=0)
        w = tl.load(w_ptr + offs, mask=m, other=0.0)
        lanes = tl.arange(0, WIDTH)
        xv = tl.load(
            x_ptr + s[:, None] * WIDTH + lanes[None, :],
            mask=live[:, None],
            other=0.0,
        )
        v = tl.where(live[:, None], w[:, None] * xv, 0.0)
        if SEGMENTED:
            # One atomic per run of equal targets in the tile, at its last
            # edge, carrying the run's sum.
            nxt = offs + 1
            t_prev = tl.load(tgt_ptr + offs - 1, mask=m & (offs > start), other=-1)
            t_next = tl.load(
                tgt_ptr + nxt, mask=(nxt < n_edges) & (nxt < start + BLOCK), other=-1
            )
            head = tl.broadcast_to((t != t_prev).to(tl.int32)[:, None], v.shape)
            _, v = tl.associative_scan((head, v), 0, segment_add)
            keep = m & (t != t_next)
        else:
            keep = live
        tl.atomic_add(
            out_ptr + t[:, None] * WIDTH + lanes[None, :],
            v,
            mask=keep[:, None],
            sem="relaxed",
        )

    return edge_product


def triton_bucket_product(
    bucket: Columns,
    x: Float[Array, "num_units batch"],
    num_units: int,
    *,
    rows: ConnField[Any],
    cols: ConnField[Any],
) -> Float[Array, "num_units batch"]:
    """`bucket_csr(...) @ x` as one edge-once Triton kernel (NVIDIA GPUs).

    Each program loads a block of edges, gathers its `(block, batch)` slab of
    x once (the batch lanes contiguous, so a lane group is one coalesced
    access), and adds `weight * slab` into the target rows with relaxed
    atomics: no sort, every edge read once for the whole batch. Dead edges are
    masked in the kernel. With `rows` = FROM_ID (the backward; buckets are
    source-major, so its targets come in runs) and a batch of at most
    `_TRITON_SEGMENT_MAX_WIDTH`, each run in a tile is summed before one
    atomic. The batch is padded to a power of two (a Triton tile constraint).
    Called through `jax_triton` -- the Pallas Triton lowering this replaces is
    deprecated in jax.

    Args:
        bucket: The bucket's columns.
        x: `(num_units, batch)` input values.
        num_units: Total unit count.
        rows: TO_ID (forward) or FROM_ID (backward): the accumulation target.
        cols: The other endpoint: the gathered row of x.

    Returns:
        The `(num_units, batch)` product.
    """
    import jax_triton  # ty: ignore[import-not-found]

    cap = bucket[DEAD.name].shape[0]
    batch = x.shape[1]
    width = 1 << max(batch - 1, 0).bit_length()
    block = max(16, _TRITON_TILE // width)
    x_pad = x if width == batch else jnp.pad(x, ((0, 0), (0, width - batch)))
    out = jax_triton.triton_call(
        bucket[rows.name].astype(jnp.int32),
        bucket[cols.name].astype(jnp.int32),
        bucket[WEIGHT.name].astype(jnp.float32),
        # A bool buffer goes in as-is (one byte per slot): a cast would be a
        # separate XLA pass over the bucket.
        bucket[DEAD.name],
        x_pad.astype(jnp.float32),
        kernel=_triton_edge_kernel(),
        out_shape=jax.ShapeDtypeStruct((num_units, width), jnp.float32),  # type: ignore[no-untyped-call]
        grid=(-(-cap // block),),
        zeroed_outputs=(0,),
        n_edges=cap,
        WIDTH=width,
        BLOCK=block,
        SEGMENTED=(rows.name == FROM_ID.name and width <= _TRITON_SEGMENT_MAX_WIDTH),
    )
    product: Float[Array, "num_units batch"] = out if width == batch else out[:, :batch]
    return product


def xla_bucket_product(
    bucket: Columns,
    x: Float[Array, "num_units batch"],
    num_units: int,
    *,
    rows: ConnField[Any],
    cols: ConnField[Any],
) -> Float[Array, "num_units batch"]:
    """The same edge-once product in plain XLA, for any backend.

    One gather of `(edges, batch)` rows and one segment sum (dead edges to the
    null row). The portable counterpart of `triton_bucket_product`, used on
    non-NVIDIA backends.

    Args:
        bucket: The bucket's columns.
        x: `(num_units, batch)` input values.
        num_units: Total unit count.
        rows: TO_ID (forward) or FROM_ID (backward): the accumulation target.
        cols: The other endpoint: the gathered row of x.

    Returns:
        The `(num_units, batch)` product.
    """
    target = jnp.where(bucket[DEAD.name], jnp.int32(num_units), bucket[rows.name])
    contrib = bucket[WEIGHT.name][:, None] * x[bucket[cols.name]]
    product: Float[Array, "num_units batch"] = jax.ops.segment_sum(
        contrib, target, num_units + 1
    )[:num_units]
    return product
