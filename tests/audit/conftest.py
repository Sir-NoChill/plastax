"""Configuration for the audit tests."""

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Register the audit set's markers."""
    config.addinivalue_line(
        "markers",
        "not_built(name): the test is the specification of something that is not "
        "built yet, and names what it waits for. It is expected to fail, and a test "
        "that passes with this mark fails the run: the mark is then removed",
    )
    config.addinivalue_line(
        "markers",
        "open_question(reason): tests behaviour the design document leaves undecided; "
        "written against a best guess",
    )


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Expect a `not_built` test to fail, strictly."""
    for item in items:
        mark = item.get_closest_marker("not_built")
        if mark is not None:
            waits_for = ", ".join(str(arg) for arg in mark.args) or "the interface"
            item.add_marker(
                pytest.mark.xfail(reason=f"not built: {waits_for}", strict=True)
            )
