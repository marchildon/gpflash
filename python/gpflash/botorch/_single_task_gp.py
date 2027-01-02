"""GpFlashFittedSingleTaskGP: a SingleTaskGP whose hyperparameters GpFlash fits.

fit_gpytorch_mll calls its custom_fit, which fits the transformed training data with GpFlash and loads the result into
the GPyTorch modules. For a stationary kernel the two models are the same: outputscale = hp_sig2_k (1 without a
ScaleKernel), lengthscale = 1 / hp_gamma, constant = hp_beta_vec[0] and noise = sig2_f_val + hp_sig2_k * kmat_eta. A
LogNormalPrior, GammaPrior, HalfCauchyPrior or NormalPrior on the lengthscale, the outputscale or the noise becomes
GpFlash's prior on the same quantity.
"""

from __future__ import annotations

import math
import operator
from typing import Any

import numpy as np
import torch
from botorch.models import SingleTaskGP
from botorch.models.transforms.input import InputTransform
from botorch.models.transforms.outcome import OutcomeTransform
from botorch.utils.types import DEFAULT, _DefaultType
from gpytorch.constraints import Interval, Positive
from gpytorch.distributions import MultivariateNormal
from gpytorch.kernels import Kernel, MaternKernel, RBFKernel, ScaleKernel
from gpytorch.likelihoods import FixedNoiseGaussianLikelihood, GaussianLikelihood, Likelihood
from gpytorch.means import ConstantMean, Mean
from gpytorch.mlls import MarginalLogLikelihood
from gpytorch.priors import GammaPrior, HalfCauchyPrior, LogNormalPrior, NormalPrior, Prior
from linear_operator.operators import DiagLinearOperator
from torch import Tensor

from .. import _core  # pyright: ignore[reportPrivateUsage]  (the package's own compiled module)
from ._tensors import (
    NoiseVarRequest,
    check_input_transform_fixed,
    check_train_tensors,
    make_train_data,
    to_noise_var_request,
)

# How far inside a GPyTorch constraint GpFlash's bound is pulled, so a fitted value cannot round to just outside it.
_CONSTRAINT_MARGIN = 1e-9

# MaternKernel's nu to GpFlash's kernel.
_MATERN_KERNEL_ID = {2.5: _core.KernelId.Matern52, 1.5: _core.KernelId.Matern32}


def _kernel_id_of(base_kernel: Kernel) -> _core.KernelId:
    if type(base_kernel) is RBFKernel:
        return _core.KernelId.SqExp
    if type(base_kernel) is MaternKernel and base_kernel.nu in _MATERN_KERNEL_ID:
        return _MATERN_KERNEL_ID[base_kernel.nu]
    nu_str = f" with nu = {base_kernel.nu}" if hasattr(base_kernel, "nu") else ""
    raise ValueError(
        "GpFlashFittedSingleTaskGP fits an RBFKernel or a MaternKernel with nu = 2.5 or 1.5, alone or in a "
        f"ScaleKernel; got {type(base_kernel).__name__}{nu_str}."
    )


def _constraint_bounds(constraint: Interval) -> tuple[float, float]:
    """A GPyTorch constraint's interval, pulled inside by _CONSTRAINT_MARGIN: (0, inf) for Positive."""
    lb_val = max(float(constraint.lower_bound), 0.0)  # the float32 value GPyTorch checks against
    ub_val = float(constraint.upper_bound)
    return lb_val * (1.0 + _CONSTRAINT_MARGIN), ub_val * (1.0 - _CONSTRAINT_MARGIN)


def _is_nontrivial(lb_val: float, ub_val: float) -> bool:
    return lb_val > 0.0 or math.isfinite(ub_val)


def _narrowed_bounds(
    lb_vec: np.ndarray, ub_vec: np.ndarray, constraint_lb_val: float, constraint_ub_val: float, name: str
) -> tuple[np.ndarray, np.ndarray]:
    """GpFlash's bounds intersected with a GPyTorch constraint's, refused where the two do not overlap."""
    narrowed_lb_vec = np.maximum(lb_vec, constraint_lb_val)
    narrowed_ub_vec = np.minimum(ub_vec, constraint_ub_val)
    if np.any(narrowed_lb_vec >= narrowed_ub_vec):
        raise ValueError(
            f"The GPyTorch constraint on {name}, [{constraint_lb_val:.6g}, {constraint_ub_val:.6g}] in GpFlash's "
            f"units, does not overlap GpFlash's bounds [{np.min(lb_vec):.6g}, {np.max(ub_vec):.6g}] (optz_opts)."
        )
    return narrowed_lb_vec, narrowed_ub_vec


# The OptzOptions fields for the priors GPyTorch's modules may have.
_HP_PRIOR_FIELD_NAMES = ("length_scale_prior", "hp_sig2_k.prior", "hp_sig2_f_val.prior")

# The GPyTorch priors GpFlash supports: the HpPrior factory, and the GPyTorch attributes that are its arguments.
_HP_PRIOR_FACTORY_BY_CLASS = {
    LogNormalPrior: (_core.HpPrior.log_normal, ("loc", "scale")),
    GammaPrior: (_core.HpPrior.gamma, ("concentration", "rate")),
    HalfCauchyPrior: (_core.HpPrior.half_cauchy, ("scale",)),
    NormalPrior: (_core.HpPrior.normal, ("loc", "scale")),
}


def _to_fixed_hp_sig2_k(optz_opts: _core.OptzOptions) -> float | None:
    """The value optz_opts.hp_sig2_k.fixed_val_vec holds hp_sig2_k at, or None where the fit searches it."""
    fixed_val_vec = optz_opts.hp_sig2_k.fixed_val_vec
    if fixed_val_vec.size == 0:
        return None
    return float(fixed_val_vec[0])


def _to_hp_prior(prior: Prior, prior_name: str) -> _core.HpPrior:
    """GpFlash's prior for a GPyTorch LogNormalPrior, GammaPrior, HalfCauchyPrior or NormalPrior with one value per
    parameter, which GpFlash applies to every component.

    GPyTorch evaluates the density at the constrained value itself, and so does GpFlash.
    """
    if type(prior) not in _HP_PRIOR_FACTORY_BY_CLASS:
        names = ", ".join(prior_class.__name__ for prior_class in _HP_PRIOR_FACTORY_BY_CLASS)
        raise ValueError(f"GpFlash supports a {names}, but {prior_name} is a {type(prior).__name__}.")
    # With a transform GPyTorch evaluates the density at transform(value); GpFlash does not.
    if getattr(prior, "_transform", None) is not None:
        raise ValueError(f"GpFlash's priors take no transform, but {prior_name} has one; drop it.")
    make_hp_prior, attribute_names = _HP_PRIOR_FACTORY_BY_CLASS[type(prior)]
    parameter_list = []
    for attribute_name in attribute_names:
        parameter_vec = torch.unique(getattr(prior, attribute_name).detach())
        if parameter_vec.numel() != 1:
            raise ValueError(
                f"GpFlash applies one prior to every component, but {prior_name} has several values of "
                f"{attribute_name}."
            )
        parameter_list.append(float(parameter_vec[0]))
    return make_hp_prior(*parameter_list)


class GpFlashFittedSingleTaskGP(SingleTaskGP):
    """A SingleTaskGP whose hyperparameters GpFlash fits.

    Takes SingleTaskGP's arguments, plus optz_opts for GpFlash's fit; the modules default to SingleTaskGP's. Supports
    one output, float64 tensors, a ConstantMean, an estimated noise variance or a known train_Yvar, and an RBFKernel or
    a MaternKernel (nu = 2.5 or 1.5) with one length scale per dimension, in a ScaleKernel or alone, which fixes
    hp_sig2_k at 1. The modules' constraints bound GpFlash's search, and their priors (log-normal, gamma, half-Cauchy or
    normal, without a transform) on the lengthscale, the outputscale and an estimated noise variance are GpFlash's
    priors, so the fit maximizes what fit_gpytorch_mll does. The noise variance's prior is on sig2_f_val, the
    likelihood's noise less GpFlash's kernel nugget.

    The model cannot be pickled, since GpFlash's options and fit result cannot; copy.deepcopy works. To save it, save
    state_dict() and load it into a model built with the same arguments.
    """

    # Unlike SingleTaskGP, this class takes one output; Ax then builds a model per metric.
    _supports_batched_models = False

    def __init__(
        self,
        train_X: Tensor,
        train_Y: Tensor,
        train_Yvar: Tensor | None = None,
        likelihood: Likelihood | None = None,
        covar_module: Kernel | None = None,
        mean_module: Mean | None = None,
        outcome_transform: OutcomeTransform | _DefaultType | None = DEFAULT,
        input_transform: InputTransform | None = None,
        *,
        optz_opts: _core.OptzOptions | None = None,
    ) -> None:
        check_train_tensors(train_X, train_Y, type(self).__name__)
        check_input_transform_fixed(input_transform, type(self).__name__)
        super().__init__(
            train_X,
            train_Y,
            train_Yvar=train_Yvar,
            likelihood=likelihood,
            covar_module=covar_module,
            mean_module=mean_module,
            outcome_transform=outcome_transform,
            input_transform=input_transform,
        )
        if train_Yvar is not None and likelihood is None:
            # The fixed-noise likelihood SingleTaskGP built, plus a second noise term to hold the kernel nugget.
            self.likelihood = FixedNoiseGaussianLikelihood(
                noise=self.likelihood.noise_covar.noise, learn_additional_noise=True, noise_constraint=Positive()
            )

        self._kernel_id = self._check_modules(train_X.shape[-1])
        self._hp_prior_by_field = self._read_hp_priors()
        self._optz_opts = _core.OptzOptions(optz_opts) if optz_opts is not None else _core.OptzOptions()
        self._check_optz_opts()
        self._mll_optz_result: _core.MllOptzResult | None = None  # set by custom_fit

    # ── What the class can map ───────────────────────────────────────────────

    @property
    def _has_scale_kernel(self) -> bool:
        """Whether covar_module is a ScaleKernel, whose outputscale is hp_sig2_k. Without one, the outputscale is 1."""
        return isinstance(self.covar_module, ScaleKernel)

    @property
    def _base_kernel(self) -> Kernel:
        """The kernel in the ScaleKernel, or covar_module itself."""
        return self.covar_module.base_kernel if self._has_scale_kernel else self.covar_module

    def _check_modules(self, n_dim: int) -> _core.KernelId:
        base_kernel = self._base_kernel
        kernel_id = _kernel_id_of(base_kernel)
        if base_kernel.ard_num_dims != n_dim or base_kernel.active_dims is not None:
            raise ValueError(
                f"The base kernel needs one length scale per input dimension ({n_dim}) and no active_dims; got "
                f"ard_num_dims = {base_kernel.ard_num_dims}, active_dims = {base_kernel.active_dims}."
            )
        if type(self.mean_module) is not ConstantMean:
            raise ValueError(
                f"mean_module must be a ConstantMean, GpFlash's constant mean model; got "
                f"{type(self.mean_module).__name__}."
            )
        constant_constraint = getattr(self.mean_module, "raw_constant_constraint", None)
        if constant_constraint is not None and (
            math.isfinite(constant_constraint.lower_bound) or math.isfinite(constant_constraint.upper_bound)
        ):
            raise ValueError(
                f"mean_module must have no bounds on its constant, which GpFlash solves for without any; got "
                f"{constant_constraint}."
            )
        if isinstance(self.likelihood, FixedNoiseGaussianLikelihood):
            if self.likelihood.second_noise_covar is None:
                raise ValueError(
                    "A FixedNoiseGaussianLikelihood must be built with learn_additional_noise=True, to carry GpFlash's "
                    "kernel nugget; leave likelihood unset to get one."
                )
            second_noise_lb_val, second_noise_ub_val = _constraint_bounds(
                self.likelihood.second_noise_covar.raw_noise_constraint
            )
            if _is_nontrivial(second_noise_lb_val, second_noise_ub_val):
                raise ValueError(
                    "The FixedNoiseGaussianLikelihood's additional noise holds GpFlash's kernel nugget, whose "
                    "size GpFlash sets, so its noise_constraint must be Positive(); GPyTorch's default is "
                    "GreaterThan(1e-4). Leave likelihood unset to get one."
                )
        elif type(self.likelihood) is not GaussianLikelihood:
            raise ValueError(f"Unsupported likelihood {type(self.likelihood).__name__}.")
        return kernel_id

    def _read_hp_priors(self) -> dict[str, _core.HpPrior]:
        """GpFlash's priors from the modules', by OptzOptions field. A prior GpFlash has no field for is refused."""
        # The estimated noise variance's module; a known noise variance takes no prior.
        noise_covar = self.likelihood.noise_covar if type(self.likelihood) is GaussianLikelihood else None
        hp_prior_by_field: dict[str, _core.HpPrior] = {}
        for module, module_name in (
            (self.covar_module, "covar_module"),
            (self.mean_module, "mean_module"),
            (self.likelihood, "likelihood"),
        ):
            for prior_name, owner, prior, *_ in module.named_priors():
                attribute_name = prior_name.rsplit(".", 1)[-1]
                if owner is self._base_kernel and attribute_name == "lengthscale_prior":
                    field_name = "length_scale_prior"
                elif owner is self.covar_module and attribute_name == "outputscale_prior":
                    field_name = "hp_sig2_k.prior"
                elif owner is noise_covar and attribute_name == "noise_prior":
                    field_name = "hp_sig2_f_val.prior"
                else:
                    raise ValueError(
                        f"GpFlash cannot honor the prior {module_name}.{prior_name}: it takes priors only on the "
                        f"lengthscale, the outputscale and an estimated noise variance."
                    )
                hp_prior_by_field[field_name] = _to_hp_prior(prior, f"{module_name}.{prior_name}")
        return hp_prior_by_field

    def _check_optz_opts(self) -> None:
        model_opts = self._optz_opts.model_options
        is_constant_mean = (
            model_opts.has_mean_model_constant
            and not np.any(np.asarray(model_opts.mean_model_degree_vec) != 0)
            and model_opts.mean_model_power_nterm_ndim_mat.size == 0
        )
        if not is_constant_mean:
            raise ValueError(
                "optz_opts.model_options must keep the constant mean model (has_mean_model_constant = True, every "
                "mean_model_degree_vec entry 0, no mean_model_power_nterm_ndim_mat): the GPyTorch model's mean is a "
                "ConstantMean."
            )
        if model_opts.hp_beta_fixed_vec.size > 0:
            raise ValueError("optz_opts.model_options.hp_beta_fixed_vec must be empty: the fit sets the ConstantMean.")
        if model_opts.kernel_spec.is_sum_of_products():
            raise ValueError(
                "optz_opts.model_options.kernel_spec must not be a sum of products: covar_module is the kernel. "
                "GpFlashBoTorchModel takes a sum of products."
            )
        if model_opts.symmetry_spec.is_on():
            raise ValueError("optz_opts.model_options.symmetry_spec must be off: GPyTorch's kernels have no mirror.")
        x_spread_method_unset = (_core.XSpreadMethod.Auto, _core.XSpreadMethod.None_)
        if self._optz_opts.x_spread_method not in x_spread_method_unset or self._optz_opts.x_scale_vec.size > 0:
            raise ValueError(
                "optz_opts.x_spread_method and optz_opts.x_scale_vec must be unset: the lengthscale's constraint and "
                "prior are in the inputs' units. Scale the inputs with an input_transform instead."
            )
        for field_name in _HP_PRIOR_FIELD_NAMES:
            if operator.attrgetter(field_name)(self._optz_opts).kind != _core.HpPriorKind.None_:
                raise ValueError(
                    f"optz_opts.{field_name} must be unset: the priors come from the GPyTorch modules; set them there."
                )
        hp_sig2_k_fixed = _to_fixed_hp_sig2_k(self._optz_opts)
        if not self._has_scale_kernel and hp_sig2_k_fixed is not None and hp_sig2_k_fixed != 1.0:
            raise ValueError(
                f"covar_module has no ScaleKernel, so its outputscale is 1, but optz_opts.hp_sig2_k.fixed_val_vec is "
                f"{hp_sig2_k_fixed:.6g}; leave it unset or put the kernel in a ScaleKernel."
            )

    # ── The fit ──────────────────────────────────────────────────────────────

    def _sig2_f_val_request(self) -> NoiseVarRequest:
        """GpFlash's noise variance request: "estimate", or the fixed-noise likelihood's known ones."""
        if not isinstance(self.likelihood, FixedNoiseGaussianLikelihood):
            return "estimate"
        return to_noise_var_request(self.likelihood.noise_covar.noise, "train_Yvar")

    def custom_fit(self, mll: MarginalLogLikelihood, **kwargs: Any) -> MarginalLogLikelihood:
        """Fit with GpFlash and load the result. fit_gpytorch_mll calls this; its optimizer arguments are ignored."""
        X_train_mat = self.train_inputs[0]  # (n_train, n_dim), one point per row
        if hasattr(self, "input_transform") and not self._has_transformed_inputs:
            with torch.no_grad():
                X_train_mat = self.input_transform.preprocess_transform(X_train_mat)
        train_data = make_train_data(X_train_mat, self.train_targets, self._sig2_f_val_request())

        optz_opts = self._constrained_optz_opts(train_data.f_val_train_vec, isinstance(train_data.sig2_f_val, str))
        mll_optz_result = _core.select_hp_with_max_mll(train_data, optz_opts)

        mll.train()  # so that eval() rebuilds GPyTorch's prediction caches
        self._load_hp(mll_optz_result)
        self._mll_optz_result = mll_optz_result
        return mll.eval()

    def _constrained_optz_opts(self, f_val_train_vec: np.ndarray, is_noise_var_estimated: bool) -> _core.OptzOptions:
        """The fit's OptzOptions, its bounds narrowed to the modules' constraints so that every fitted value loads.

        The variance bounds are relative to f_val_train's sample variance, the constant mean model's residual variance,
        unless scale_variance_bounds_by_residual_var is cleared. A fixed hp_sig2_k (optz_opts.hp_sig2_k.fixed_val_vec)
        is not searched, so it is checked against the outputscale's constraint instead of narrowing a bound. A kernel
        without a ScaleKernel has an outputscale of 1, so hp_sig2_k is fixed there. The modules' priors are set here.
        """
        optz_opts = _core.OptzOptions(self._optz_opts)
        optz_opts.model_options.kernel_spec = self._kernel_id
        optz_opts.x_spread_method = _core.XSpreadMethod.None_  # the constraints are in the inputs' units
        for field_name, hp_prior in self._hp_prior_by_field.items():
            block_name, _, attribute_name = field_name.rpartition(".")
            owner = getattr(optz_opts, block_name) if block_name else optz_opts
            setattr(owner, attribute_name, hp_prior)
        base_kernel = self._base_kernel
        n_dim = base_kernel.ard_num_dims
        variance_scale_val = (
            float(np.var(f_val_train_vec, ddof=1)) if optz_opts.scale_variance_bounds_by_residual_var else 1.0
        )
        if not variance_scale_val > 0.0:
            variance_scale_val = 1.0  # a constant f_val_train: unscaled, as GpFlash's fit leaves them

        # Each block's constraint in GpFlash's units, and its name for the error messages.
        lengthscale_lb_val, lengthscale_ub_val = _constraint_bounds(base_kernel.raw_lengthscale_constraint)
        blocks = {
            "hp_gamma": (
                1.0 / lengthscale_ub_val if math.isfinite(lengthscale_ub_val) else 0.0,
                1.0 / lengthscale_lb_val if lengthscale_lb_val > 0.0 else math.inf,
                "the lengthscale (as hp_gamma = 1 / lengthscale)",
            ),
        }
        if not self._has_scale_kernel:
            optz_opts.hp_sig2_k.fixed_val_vec = 1.0
        else:
            outputscale_lb_val, outputscale_ub_val = _constraint_bounds(self.covar_module.raw_outputscale_constraint)
            hp_sig2_k_fixed = _to_fixed_hp_sig2_k(optz_opts)
            if hp_sig2_k_fixed is not None:
                # Both are in the standardized space, so the value compares with the constraint as it is. _load_hp
                # assigns it to the outputscale, which GPyTorch refuses outside its constraint.
                if not outputscale_lb_val <= hp_sig2_k_fixed <= outputscale_ub_val:
                    raise ValueError(
                        f"optz_opts.hp_sig2_k.fixed_val_vec = {hp_sig2_k_fixed:.6g} lies outside the GPyTorch "
                        f"constraint on the outputscale, [{outputscale_lb_val:.6g}, {outputscale_ub_val:.6g}]."
                    )
            else:
                blocks["hp_sig2_k"] = (
                    outputscale_lb_val / variance_scale_val,
                    outputscale_ub_val / variance_scale_val,
                    "the outputscale (as hp_sig2_k)",
                )
        if is_noise_var_estimated:
            # The likelihood's noise variance is hp_sig2_f_val plus the kernel nugget, so a floor on hp_sig2_f_val also
            # holds for it.
            noise_lb_val, noise_ub_val = _constraint_bounds(self.likelihood.noise_covar.raw_noise_constraint)
            blocks["hp_sig2_f_val"] = (
                noise_lb_val / variance_scale_val,
                noise_ub_val / variance_scale_val,
                "the likelihood's noise variance (as hp_sig2_f_val)",
            )

        if not optz_opts.use_bounds:
            constrained_names = [name for lb_val, ub_val, name in blocks.values() if _is_nontrivial(lb_val, ub_val)]
            if constrained_names:
                raise ValueError(
                    f"optz_opts.use_bounds is False, so the fit cannot keep to the constraints on "
                    f"{', '.join(constrained_names)}; set use_bounds = True or make those constraints Positive()."
                )
            return optz_opts

        for block_name, block in blocks.items():
            hp_block_opts = getattr(optz_opts, block_name)
            n_hp = n_dim if block_name == "hp_gamma" else 1
            hp_block_opts.lb_vec, hp_block_opts.ub_vec = _narrowed_bounds(
                np.broadcast_to(hp_block_opts.lb_vec, (n_hp,)), np.broadcast_to(hp_block_opts.ub_vec, (n_hp,)), *block
            )
        return optz_opts

    def mll_optz_result(self) -> _core.MllOptzResult:
        """GpFlash's fit result, as GaussianProcess.mll_optz_result() returns it."""
        if self._mll_optz_result is None:
            raise RuntimeError("mll_optz_result() needs a fit; call fit_gpytorch_mll on this model's MLL first.")
        return self._mll_optz_result

    def _load_hp(self, mll_optz_result: _core.MllOptzResult) -> None:
        def as_tensor(value: Any, like: Tensor) -> Tensor:
            return torch.as_tensor(np.asarray(value, dtype=np.float64), dtype=like.dtype, device=like.device)

        hp_val_struct = mll_optz_result.hp_val_struct
        hp_sig2_k = hp_val_struct.hp_sig2_k
        kmat_nugget_val = hp_sig2_k * mll_optz_result.kmat_eta  # what the kernel nugget adds to Sigma's diagonal
        base_kernel = self._base_kernel
        with torch.no_grad():
            base_kernel.lengthscale = as_tensor(1.0 / np.asarray(hp_val_struct.hp_gamma_vec), base_kernel.lengthscale)
            if self._has_scale_kernel:
                self.covar_module.outputscale = as_tensor(hp_sig2_k, self.covar_module.outputscale)
            self.mean_module.constant = as_tensor(mll_optz_result.hp_beta_vec[0], self.mean_module.constant)
            if isinstance(self.likelihood, FixedNoiseGaussianLikelihood):
                # One value, so with noise that differs by point GPyTorch's model lacks GpFlash's kmat_eta V.
                self.likelihood.second_noise = as_tensor([kmat_nugget_val], self.likelihood.second_noise)
            else:  # a GaussianLikelihood, whose noise variance GpFlash estimated
                # The fit bounds hp_sig2_f_val by the constraint, but the nugget is known only once the fit is done, so
                # a fit at the upper bound would put the sum outside it. Clamped there, the noise loses at most the
                # nugget, GpFlash's conditioning, rather than GPyTorch refusing it.
                _, noise_ub_val = _constraint_bounds(self.likelihood.noise_covar.raw_noise_constraint)
                noise_var = min(hp_val_struct.hp_sig2_f_val + kmat_nugget_val, noise_ub_val)
                self.likelihood.noise = as_tensor([noise_var], self.likelihood.noise)

    # ── The posterior ────────────────────────────────────────────────────────

    def _apply_noise(
        self, X: Tensor, mvn: MultivariateNormal, observation_noise: bool | Tensor = False
    ) -> MultivariateNormal:
        """The noise variance SingleTaskGP adds at new points for observation_noise: the tensor given, or the mean of
        the likelihood's noise variances. With a fixed-noise likelihood the base class would also add the likelihood's
        second noise variance, GpFlash's kernel nugget, which belongs to the training covariance and not to a new
        observation."""
        if observation_noise is False or not isinstance(self.likelihood, FixedNoiseGaussianLikelihood):
            return super()._apply_noise(X=X, mvn=mvn, observation_noise=observation_noise)
        noise_shape = mvn.batch_shape + mvn.event_shape
        if isinstance(observation_noise, Tensor):
            noise_var_tensor = observation_noise.squeeze(-1).expand(noise_shape)
        else:
            noise_var_tensor = self.likelihood.noise.mean(dim=-1, keepdim=True).expand(noise_shape)
        return MultivariateNormal(mvn.mean, mvn.lazy_covariance_matrix + DiagLinearOperator(noise_var_tensor))
