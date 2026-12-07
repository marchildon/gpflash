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


def make_log_normal_hp_prior(ln_mean: float, ln_stddev: float) -> _core.HpPrior:
    """A log-normal prior: ln(quantity) is normal, with mean ln_mean and standard deviation ln_stddev."""
    hp_prior = _core.HpPrior()
    hp_prior.kind = _core.HpPriorKind.LogNormal
    hp_prior.ln_mean = ln_mean
    hp_prior.ln_stddev = ln_stddev
    return hp_prior


def make_botorch_default_optz_opts(n_dim: int) -> _core.OptzOptions:
    """The model of BoTorch's default SingleTaskGP, for inputs in [0, 1]^n_dim and standardized outputs.

    A squared exponential kernel with hp_sig2_k fixed at 1 and a constant mean, with log-normal priors on the length
    scales, whose median grows as sqrt(n_dim), and on the noise variance (Hvarfner et al., 2024). BoTorch's lower bounds
    on both are GpFlash's bounds, in absolute units, and the first optimization starts at the priors' modes, as
    BoTorch's does.
    """
    lengthscale_ln_mean = _LENGTHSCALE_LN_MEAN_1D + 0.5 * math.log(n_dim)
    optz_opts = _core.OptzOptions()
    optz_opts.model_options.kernel_id = _core.KernelId.SqExp
    optz_opts.hp_sig2_k_fixed = 1.0
    optz_opts.hp_gamma_prior = make_log_normal_hp_prior(lengthscale_ln_mean, _LENGTHSCALE_LN_STDDEV)
    optz_opts.hp_sig2_f_val_prior = make_log_normal_hp_prior(_NOISE_VAR_LN_MEAN, _NOISE_VAR_LN_STDDEV)

    optz_opts.hp_gamma_ub_vec = np.array([1.0 / _LENGTHSCALE_LB])
    optz_opts.scale_variance_bounds_by_residual_var = False
    optz_opts.hp_sig2_f_val_lb = _NOISE_VAR_LB

    # A log-normal prior's mode is exp(ln_mean - ln_stddev^2).
    hp_val_init_struct = _core.HpVal()
    lengthscale_mode = math.exp(lengthscale_ln_mean - _LENGTHSCALE_LN_STDDEV**2)
    hp_val_init_struct.hp_gamma_vec = np.full(n_dim, 1.0 / lengthscale_mode)
    hp_val_init_struct.hp_sig2_f_val = math.exp(_NOISE_VAR_LN_MEAN - _NOISE_VAR_LN_STDDEV**2)
    optz_opts.hp_val_init_struct = hp_val_init_struct
    return optz_opts
