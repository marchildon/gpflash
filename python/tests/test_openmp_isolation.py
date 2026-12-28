"""The module's OpenMP runtime shares a process with another library's: on macOS it is linked in and hidden."""

import os
import subprocess
import sys
import textwrap

import pytest

from gpflash import _core

# A fit large enough to enter the OpenMP regions (n_train >= PERF_OMP_MIN_N_POINT, core/Platform.hpp), printing its
# MLL. A module named as the script's argument is imported before gpflash, so its OpenMP runtime starts first.
_FIT_SCRIPT = textwrap.dedent(
    """
    import importlib
    import sys

    import numpy as np

    if len(sys.argv) > 1:
        importlib.import_module(sys.argv[1])
    import gpflash

    rng = np.random.default_rng(0)
    X_train_mat = rng.random((300, 4))
    f_val_train_vec = np.sin(3 * X_train_mat).sum(axis=1)
    print(gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, sig2_f_val="estimate").mll())
    """
)

macos_only = pytest.mark.skipif(sys.platform != "darwin", reason="the macOS wheel links its OpenMP runtime statically")


def _run_fit(first_import: str | None = None) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    env.pop("KMP_DUPLICATE_LIB_OK", None)  # the runtime must not need it
    script_args = [] if first_import is None else [first_import]
    return subprocess.run(
        [sys.executable, "-c", _FIT_SCRIPT, *script_args], env=env, capture_output=True, text=True, timeout=300
    )


@macos_only
def test_module_links_no_openmp_dylib():
    linked = subprocess.run(["otool", "-L", _core.__file__], capture_output=True, text=True, check=True).stdout
    assert "libomp" not in linked


@macos_only
def test_module_exports_only_its_entry_point():
    exported = subprocess.run(["nm", "-gU", _core.__file__], capture_output=True, text=True, check=True).stdout
    assert [line.split()[-1] for line in exported.splitlines()] == ["_PyInit__core"]


def test_fit_runs_in_a_fresh_process():
    result = _run_fit()
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("first_import", ["torch", "sklearn"])
def test_fit_runs_beside_another_openmp_runtime(first_import):
    pytest.importorskip(first_import)
    result = _run_fit(first_import)
    assert result.returncode == 0, result.stderr
    assert float(result.stdout) == pytest.approx(float(_run_fit().stdout), rel=1e-8)
