"""What a speed or accuracy report needs to say about an installation: gpflash.show_config()."""

import os
import platform
import warnings
from typing import Any

import numpy as np

from . import _core

# The variables that set thread counts and where threads run.
_ENV_NAMES = (
    "OMP_NUM_THREADS",
    "OMP_PROC_BIND",
    "OMP_PLACES",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _warn_if_blas_threads_differ(n_blas_thread: int, n_thread: int) -> None:
    """Warns where OpenBLAS runs threads of its own (0 of them otherwise) and their number is not GpFlash's."""
    if n_blas_thread in (0, n_thread):
        return
    warnings.warn(
        f"This build of GpFlash links an OpenBLAS that uses its own threads, {n_blas_thread}, not GpFlash's "
        f"{n_thread}, which can make fits much slower. Set OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to the same "
        "number, or build GpFlash with an OpenBLAS that uses OpenMP.",
        RuntimeWarning,
        stacklevel=3,
    )


def _count_usable_cpus() -> int | None:
    """The CPUs this process may run on, which a job scheduler can make fewer than the machine's."""
    if hasattr(os, "sched_getaffinity"):  # Linux only
        return len(os.sched_getaffinity(0))
    return os.cpu_count()


def get_config() -> dict[str, Any]:
    """What ``show_config`` prints, as a dict.

    It holds versions, the build, the CPU's instruction set and thread settings, and no path, host or user name.
    """
    build_info = _core._make_build_info()
    return {
        "gpflash": _core.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": f"{platform.system()} {platform.machine()}",
        "compiler": build_info["compiler"],
        "simd": build_info["simd"],
        "blas_vendor": build_info["blas_vendor"],
        "blas_loaded": build_info["blas_loaded"] or None,
        "num_threads": _core.get_num_threads(),
        "limits_threads": build_info["limits_threads"],
        "usable_cpus": _count_usable_cpus(),
        "environment": {name: os.environ[name] for name in _ENV_NAMES if name in os.environ},
    }


def show_config() -> None:
    """Print the versions, build and thread settings, to include in a bug report."""
    config = get_config()
    environment = config.pop("environment")
    for name, value in config.items():
        print(f"{name + ':':<16}{'unknown' if value is None else value}")
    print(f"{'environment:':<16}{' '.join(f'{name}={value}' for name, value in environment.items()) or 'none set'}")
