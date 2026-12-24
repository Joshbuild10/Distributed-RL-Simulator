import pytest


def pytest_addoption(parser):
    parser.addoption("--full", action="store_true", help="also run the slow tests (full gate, results)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--full"):
        return
    skip = pytest.mark.skip(reason="slow: run with --full")
    for it in items:
        if "slow" in it.keywords:
            it.add_marker(skip)


def pytest_runtest_logfinish(nodeid, location):
    """Persist solver results after every test, so the next run starts warm even if this one is interrupted.
    Results are keyed by the model-code hash, so a code change still recomputes them."""
    from analysis import sweep
    sweep.flush()
