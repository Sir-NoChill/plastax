"""Configuration for the interface tests."""

import pathlib

import pytest

HERE = pathlib.Path(__file__).resolve().parent


# The test files of each feature under work, for `--smoke=<feature>`: a run short
# enough to repeat after every change. Add a feature when work on it starts.
SMOKE: dict[str, tuple[str, ...]] = {
    # The driver `init` returns, and every file that runs through `support.Runner`.
    "network-runner": (
        "test_network_init.py",
        "test_accumulators.py",
        "test_backward.py",
        "test_build_errors.py",
        "test_connection_growth.py",
        "test_connection_pruning.py",
        "test_deepr.py",
        "test_fields.py",
        "test_forward.py",
        "test_globals.py",
        "test_handle_notation.py",
        "test_imprinting.py",
        "test_initial_values.py",
        "test_inputs_and_references.py",
        "test_losses_and_outputs.py",
        "test_pooling.py",
        "test_rng.py",
        "test_running.py",
        "test_topology.py",
        "test_unit_lifecycle.py",
        "test_update_and_shared_weights.py",
    ),
    "layer-growth": (
        "test_layer_view.py",
        "test_layer_growth_rules.py",
        "test_layer_growth_scopes.py",
        "test_layer_growth.py",
        "test_deepr_hybrid.py",
        "test_layer_phases.py",
        "test_layer_policies.py",
        "test_layout.py",
    ),
    "dense": (
        "test_dense_format.py",
        "test_dense_record.py",
        "test_hints.py",
    ),
    "policy": ("test_policy_decorator.py", "test_framework_globals.py"),
    "dense-masking": (
        "test_dense_masking.py",
        "test_deepr_hybrid.py",
        "test_dense_format.py",
        "test_dense_walk.py",
    ),
    "shared-weights": (
        "test_shared_weights.py",
        "test_shared_weight_pruning.py",
        "test_shared_weight_growth.py",
        "test_shared_rewiring.py",
        "test_dense_record.py",
        "test_primitives_record.py",
    ),
    "sharding": ("test_sharding_refused.py",),
    "conv": ("test_conv.py", "test_where.py", "test_cnn.py"),
    "cnn": ("test_skip_and_add.py", "test_max_pool.py", "test_cnn_sketch.py"),
}


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add `--smoke`, which runs the test files of the named features only."""
    parser.addoption(
        "--smoke",
        default=None,
        metavar="FEATURE[,FEATURE]",
        help=f"run the interface tests of these features only: {', '.join(SMOKE)}",
    )


def _smoke_files(config: pytest.Config) -> set[str] | None:
    """The file names `--smoke` selects, or None when it was not given."""
    given = config.getoption("--smoke", default=None)
    if given is None:
        return None
    features = [name.strip() for name in given.split(",") if name.strip()]
    unknown = [name for name in features if name not in SMOKE]
    if unknown or not features:
        raise pytest.UsageError(
            f"--smoke={given}: no feature named {', '.join(unknown) or '(none)'}. "
            f"The features are {', '.join(SMOKE)}; they are listed in "
            f"tests/interface/conftest.py."
        )
    return {file for name in features for file in SMOKE[name]}


def pytest_configure(config: pytest.Config) -> None:
    """Register the marker for tests of behaviour the design has not settled."""
    _smoke_files(config)  # an unknown feature stops the run before collection
    config.addinivalue_line(
        "markers",
        "open_question(reason): tests behaviour the design document leaves undecided; "
        "written against a best guess",
    )
    config.addinivalue_line(
        "markers",
        "serial: compares two float executions at a tight tolerance; run without -n",
    )


def _is_parallel(config: pytest.Config) -> bool:
    """Whether this run uses pytest-xdist (the controller or a worker)."""
    return bool(config.getoption("numprocesses", default=None)) or hasattr(
        config, "workerinput"
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip the `serial` tests in a parallel run; they run in `-m serial`."""
    if not _is_parallel(config):
        return
    skip = pytest.mark.skip(
        reason="serial: run without -n (pytest tests/interface -m serial)"
    )
    for item in items:
        if item.get_closest_marker("serial") is not None:
            item.add_marker(skip)


def pytest_ignore_collect(
    collection_path: pathlib.Path, config: pytest.Config
) -> bool | None:
    """Collect these tests only when a run names this directory or a file in it.

    The interface they test does not exist yet, so most of these files fail at import. A
    run of the rest of the suite (`pytest`, `pytest tests`) must not be stopped by that.
    Remove that part of this hook once the interface is in place. With `--smoke`, a
    test file of no named feature is left out too.
    """
    root = config.invocation_params.dir
    for arg in config.args:
        named = (root / arg.split("::")[0]).resolve()
        if named == HERE or HERE in named.parents:
            break
    else:
        return True
    smoke = _smoke_files(config)
    if (
        smoke is not None
        and collection_path.parent == HERE
        and collection_path.name.startswith("test_")
        and collection_path.name not in smoke
    ):
        return True
    return None
