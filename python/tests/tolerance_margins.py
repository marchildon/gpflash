"""A pytest plugin that reports how much of each tolerance the tests use.

    PYTHONPATH=python/tests python -m pytest -p tolerance_margins python/tests

Every numpy.testing.assert_allclose, torch.testing.assert_close and pytest.approx comparison records, per call site,
the largest |actual - expected| / (atol + rtol |expected|) it saw. At the end the plugin lists the sites whose margin,
the inverse of that fraction, is below 30: those can fail where other hardware rounds differently. A site reported as
exact compared equal values here, which says nothing about other hardware.
"""

import inspect
import os

import numpy as np
import pytest

MIN_MARGIN = 30.0
_used_by_site: dict[str, float] = {}


def _call_site() -> str:
    for frame_info in inspect.stack()[2:]:
        if os.path.basename(frame_info.filename).startswith("test_"):
            return f"{os.path.basename(frame_info.filename)}:{frame_info.lineno} ({frame_info.function})"
    return "?"


def _record(fraction: float) -> None:
    site = _call_site()
    _used_by_site[site] = max(_used_by_site.get(site, 0.0), fraction)


def _fraction_used(actual, expected, rtol: float, atol: float) -> float:
    actual, expected = np.broadcast_arrays(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float))
    err = np.abs(actual - expected)
    tol = atol + rtol * np.abs(expected)
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = np.where(err == 0.0, 0.0, err / tol)
    return float(np.nanmax(fraction)) if fraction.size else 0.0


_assert_allclose = np.testing.assert_allclose


def _recording_assert_allclose(actual, desired, rtol=1e-7, atol=0, **kwargs):
    try:
        _record(_fraction_used(actual, desired, rtol, atol))
    except (TypeError, ValueError):
        pass
    return _assert_allclose(actual, desired, rtol=rtol, atol=atol, **kwargs)


_approx = pytest.approx


class _RecordingApprox:
    __hash__ = None
    __array_ufunc__ = None  # numpy defers to __eq__, as it does for pytest.approx
    __array_priority__ = 100

    def __init__(self, expected, rel=None, abs=None, nan_ok=False):
        self._args = (expected, rel, abs, nan_ok)

    def __eq__(self, actual):
        expected, rel, abs_tol, nan_ok = self._args
        try:
            actual_array, expected_array = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
            err = np.abs(actual_array - expected_array)
            tol = np.maximum(
                (1e-6 if rel is None else rel) * np.abs(expected_array), 1e-12 if abs_tol is None else abs_tol
            )
            _record(float(np.max(np.where(err == 0.0, 0.0, err / tol))))
        except (TypeError, ValueError):
            pass
        return actual == _approx(expected, rel=rel, abs=abs_tol, nan_ok=nan_ok)

    def __repr__(self):
        return repr(_approx(self._args[0], rel=self._args[1], abs=self._args[2]))


def pytest_configure(config):
    np.testing.assert_allclose = _recording_assert_allclose
    pytest.approx = _RecordingApprox
    try:
        import torch
    except ImportError:
        return
    assert_close = torch.testing.assert_close

    def recording_assert_close(actual, expected, *args, rtol=None, atol=None, **kwargs):
        try:
            expected_tensor = torch.as_tensor(expected)
            # assert_close's defaults: 1e-7 for float64, 1.3e-6 and 1e-5 for float32.
            default_rtol, default_atol = (1e-7, 1e-7) if expected_tensor.dtype == torch.float64 else (1.3e-6, 1e-5)
            _record(
                _fraction_used(
                    torch.as_tensor(actual).detach().double().cpu().numpy(),
                    expected_tensor.detach().double().cpu().numpy(),
                    default_rtol if rtol is None else rtol,
                    default_atol if atol is None else atol,
                )
            )
        except (TypeError, ValueError, RuntimeError):
            pass
        return assert_close(actual, expected, *args, rtol=rtol, atol=atol, **kwargs)

    torch.testing.assert_close = recording_assert_close


def pytest_terminal_summary(terminalreporter):
    thin = sorted((fraction, site) for site, fraction in _used_by_site.items() if fraction * MIN_MARGIN > 1.0)
    terminalreporter.section("tolerance margins")
    terminalreporter.write_line(
        f"{len(_used_by_site)} comparison sites, {len(thin)} with a margin below {MIN_MARGIN:g}"
    )
    for fraction, site in reversed(thin):
        terminalreporter.write_line(f"  {1.0 / fraction:8.1f}x  {site}")
