"""GpFlash priors from BoTorch's: a log-normal HpPrior, and the OptzOptions of BoTorch's default SingleTaskGP."""

from __future__ import annotations

import math

import numpy as np

from .. import _core  # pyright: ignore[reportPrivateUsage]  (the package's own compiled module)

# The lengthscale's prior and lower bound, and the noise variance's, in botorch.models.utils.gpytorch_modules.
# The lengthscale prior's ln_mean is _LENGTHSCALE_LN_MEAN_1D + ln(n_dim) / 2, its median growing as sqrt(n_dim).
_LENGTHSCALE_LN_MEAN_1D = math.sqrt(2.0)
_LENGTHSCALE_LN_STDDEV = math.sqrt(3.0)
_LENGTHSCALE_LB = 2.5e-2
_NOISE_VAR_LN_MEAN = -4.0
_NOISE_VAR_LN_STDDEV = 1.0
_NOISE_VAR_LB = 1e-4


def make_botorch_default_optz_opts(
    n_dim: int, kernel_spec: _core.KernelSpec | _core.KernelId | str | None = None
) -> _core.OptzOptions:
    """The model of BoTorch's default SingleTaskGP, for inputs in [0, 1]^n_dim and standardized outputs.

    A squared exponential kernel with hp_sig2_k fixed at 1 and a constant mean, with log-normal priors on the length
    scales, whose median grows as sqrt(n_dim), and on the noise variance (Hvarfner et al., 2024). BoTorch's lower bounds
    on both are GpFlash's bounds, in absolute units, and the first optimization starts at the priors' modes, as
    BoTorch's does. The noise variance of gradient data, which BoTorch has no model for, has no prior here and starts at
    the same value as the noise variance.

    kernel_spec, if given, replaces the squared exponential one. The prior and bound on the length scales then apply to
    those of every factor, a periodic one's periods included, and the first optimization starts at GpFlash's default
    start, which sets repeated kernels apart.
    """
    lengthscale_ln_mean = _LENGTHSCALE_LN_MEAN_1D + 0.5 * math.log(n_dim)
    optz_opts = _core.OptzOptions()
    optz_opts.hp_sig2_k.fixed_val_vec = 1.0
    optz_opts.length_scale_prior = _core.HpPrior.log_normal(lengthscale_ln_mean, _LENGTHSCALE_LN_STDDEV)
    optz_opts.hp_sig2_f_val.prior = _core.HpPrior.log_normal(_NOISE_VAR_LN_MEAN, _NOISE_VAR_LN_STDDEV)

    optz_opts.hp_gamma.ub_vec = 1.0 / _LENGTHSCALE_LB
    optz_opts.scale_variance_bounds_by_residual_var = False
    optz_opts.hp_sig2_f_val.lb_vec = _NOISE_VAR_LB

    if kernel_spec is not None:
        optz_opts.model_options.kernel_spec = kernel_spec
        return optz_opts

    optz_opts.model_options.kernel_spec = _core.KernelId.SqExp
    # A log-normal prior's mode is exp(ln_mean - ln_stddev^2).
    hp_val_init_struct = _core.HpVal()
    lengthscale_mode = math.exp(lengthscale_ln_mean - _LENGTHSCALE_LN_STDDEV**2)
    hp_val_init_struct.hp_gamma_vec = np.full(n_dim, 1.0 / lengthscale_mode)
    hp_val_init_struct.hp_sig2_f_val = math.exp(_NOISE_VAR_LN_MEAN - _NOISE_VAR_LN_STDDEV**2)
    hp_val_init_struct.hp_sig2_f_grad = hp_val_init_struct.hp_sig2_f_val  # read only where the fit estimates it
    optz_opts.hp_val_init_struct = hp_val_init_struct
    return optz_opts
