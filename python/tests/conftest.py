"""Fails a test skipped for a missing package where GPFLASH_TEST_REQUIRE_EXTRAS is set, as in the CI job that installs
every optional one: an import that broke would otherwise pass as a skip."""

import os
from collections.abc import Generator

import pytest


def _fail_if_skipped_for_import(report: pytest.TestReport | pytest.CollectReport) -> None:
    if not report.skipped or not os.environ.get("GPFLASH_TEST_REQUIRE_EXTRAS"):
        return
    # A skip's longrepr is (path, line, reason).
    reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
    if "could not import" in reason:
        report.outcome = "failed"
        report.longrepr = f"{reason}, and GPFLASH_TEST_REQUIRE_EXTRAS is set"


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport() -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    _fail_if_skipped_for_import(report)
    return report


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report() -> Generator[None, pytest.CollectReport, pytest.CollectReport]:
    report = yield
    _fail_if_skipped_for_import(report)
    return report
