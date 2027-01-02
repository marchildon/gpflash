"""OptzOptions from parameters that can be copied and pickled, which an OptzOptions cannot be: what the wrappers for
other libraries (sklearn.py, openmdao.py) take."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from . import _core  # pyright: ignore[reportPrivateUsage]  (the package's own compiled module)

# x_spread_method's names, as the kernels' are: lower case with underscores.
_X_SPREAD_METHOD_BY_NAME = {
    "auto": _core.XSpreadMethod.Auto,
    "none": _core.XSpreadMethod.None_,
    "std_dev": _core.XSpreadMethod.StdDev,
    "percentile_range": _core.XSpreadMethod.PercentileRange,
    "mad": _core.XSpreadMethod.Mad,
}


def _as_positive_int(value: int, arg_name: str) -> int:
    value_int = int(value)
    if value_int < 1:
        raise ValueError(f"{arg_name} must be at least 1; got {value}.")
    return value_int


def make_optz_opts(
    *,
    kernel: str | _core.KernelId | _core.KernelSpec,
    mean_model_degree: int,
    n_ind_optz: int,
    n_ind_optz_at_once: int,
    x_spread_method: str | _core.XSpreadMethod,
    x_scale_vec: ArrayLike | None,
) -> _core.OptzOptions:
    """The OptzOptions of these parameters, whose meanings GpFlashRegressor states, checked."""
    optz_opts = _core.OptzOptions()
    optz_opts.model_options.kernel_spec = kernel
    optz_opts.model_options.mean_model_degree_vec = [int(mean_model_degree)]
    optz_opts.n_ind_optz = _as_positive_int(n_ind_optz, "n_ind_optz")
    optz_opts.n_ind_optz_at_once = _as_positive_int(n_ind_optz_at_once, "n_ind_optz_at_once")
    if isinstance(x_spread_method, _core.XSpreadMethod):
        optz_opts.x_spread_method = x_spread_method
    elif isinstance(x_spread_method, str) and x_spread_method in _X_SPREAD_METHOD_BY_NAME:
        optz_opts.x_spread_method = _X_SPREAD_METHOD_BY_NAME[x_spread_method]
    else:
        raise ValueError(
            f"x_spread_method must be one of {sorted(_X_SPREAD_METHOD_BY_NAME)} or an XSpreadMethod; "
            f"got {x_spread_method!r}."
        )
    if x_scale_vec is not None:
        optz_opts.x_scale_vec = np.atleast_1d(np.asarray(x_scale_vec, dtype=np.float64))
    return optz_opts
