"""GpFlashBoTorchModel: GpFlash as a BoTorch model; its fit and posterior are both GpFlash's.

The posterior comes from gpflash.torch, whose functions return GpFlash's gradients through torch's autograd. One point
per batch (q = 1) takes the marginal mean and variance; several take the joint posterior.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
from botorch.acquisition.objective import PosteriorTransform
from botorch.exceptions.errors import UnsupportedError
from botorch.models.gpytorch import GPyTorchModel
from botorch.models.model import FantasizeMixin
from botorch.models.transforms.input import InputTransform
from botorch.models.transforms.outcome import OutcomeTransform, Standardize
from botorch.posteriors.gpytorch import GPyTorchPosterior
from botorch.posteriors.posterior import Posterior
from botorch.utils.types import DEFAULT, _DefaultType
from gpytorch.constraints import Positive
from gpytorch.distributions import MultivariateNormal
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import MarginalLogLikelihood
from gpytorch.models import GP
from linear_operator.operators import DenseLinearOperator, DiagLinearOperator
from torch import Tensor

from .. import _core  # pyright: ignore[reportPrivateUsage]  (the package's own compiled module)
from ..torch import eval_joint_post, eval_post
from ._default_optz_opts import make_botorch_default_optz_opts
from ._model_base import BaseModelState, GpFlashModelMixin, calc_observation_noise_tensor
from ._tensors import (
    check_input_transform_fixed,
    check_train_tensors,
    is_noise_var_estimated,
    make_train_data,
    to_sig2_f_val_request,
)

# The noise the likelihood shows after a noise-free fit, since Positive() cannot hold 0.
_NOISE_FREE_LIKELIHOOD_NOISE = 1e-300


class GpFlashBoTorchModel(GpFlashModelMixin, GPyTorchModel, GP, FantasizeMixin):
    """A single-output BoTorch model whose fit and posterior are GpFlash's.

    optz_opts, copied, configures GpFlash's fit, with any of its kernels, mean models and priors. It defaults to
    make_botorch_default_optz_opts(n_dim), BoTorch's default SingleTaskGP, so that Ax, which passes no optz_opts, fits
    the same model with either. train_Yvar, if given, is a known noise variance for each point. add_cov_nugget adds
    GpFlash's conditioning nugget to the joint covariance of several points, so that its Cholesky succeeds; clear it for
    the exact covariance. Fit with fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model)), which calls
    custom_fit; a refit starts from the current hyperparameters. GP is a base class only because the MLL requires one,
    and GPyTorchModel because BoTorch's cache_root (qLogNEI's default) supports only its subclasses.

    share_common_points evaluates the leading rows every batch shares, such as qLogNEI's baseline, once, and gives
    their gradient, summed over the batches, to the first batch's rows. That is exact when the rows are one expanded
    tensor or need no gradient, so with a gradient only leading rows that are training points are shared. Clear it if
    each batch's leading rows are separate tensors at training points that need their own gradients.

    The arguments train_X to input_transform, the methods and the properties keep BoTorch's names, since BoTorch and Ax
    call them by name; Ax reads the arguments by inspection, so they are not keyword-only. GpFlash computes in float64
    on the CPU, so a move to another dtype or device is refused.

    The model cannot be pickled, since GpFlash's options and fit result cannot; copy.deepcopy works. To save it, save
    state_dict() and load it into a model built with the same arguments.
    """

    def __init__(
        self,
        train_X: Tensor,
        train_Y: Tensor,
        train_Yvar: Tensor | None = None,
        outcome_transform: OutcomeTransform | _DefaultType | None = DEFAULT,
        input_transform: InputTransform | None = None,
        *,
        optz_opts: _core.OptzOptions | None = None,
        add_cov_nugget: bool = True,
        share_common_points: bool = True,
    ) -> None:
        super().__init__()
        check_train_tensors(train_X, train_Y, type(self).__name__)
        check_input_transform_fixed(input_transform, type(self).__name__)
        n_dim = train_X.shape[-1]

        # The training data are stored transformed, which is what GpFlash fits and its posterior evaluates against. As
        # SingleTaskGP does, in training mode, so a transform such as Normalize without bounds learns them from train_X.
        X_train_mat = train_X
        if input_transform is not None:
            with torch.no_grad():
                X_train_mat = self.transform_inputs(X=train_X, input_transform=input_transform)
            self.input_transform = input_transform
        # The untransformed points and values, kept so load_state_dict can transform them with what it loads. The
        # points are Model's _original_train_inputs, with _has_transformed_inputs set as Model's eval() sets it, so
        # BoTorch's get_X_baseline reads them in the original space.
        self._original_train_inputs = train_X.detach().clone()
        self._has_transformed_inputs = True
        self._train_Y = train_Y.detach().clone()
        self._train_Yvar = None if train_Yvar is None else train_Yvar.detach().clone()
        if outcome_transform is DEFAULT:
            outcome_transform = Standardize(m=1)
        if outcome_transform is not None:
            self.outcome_transform = outcome_transform
            train_Y, train_Yvar = outcome_transform(train_Y, train_Yvar, X=X_train_mat)
        # Attributes, not buffers: state_dict holds the hyperparameters and the outcome transform's statistics, as a
        # GPyTorch model's does, so Ax can load one fit's state into a model of more data.
        self.X_train_mat = X_train_mat.detach().clone()  # (n_train, n_dim)
        self._set_train_targets(train_Y, train_Yvar)

        self._optz_opts = (
            _core.OptzOptions(optz_opts) if optz_opts is not None else make_botorch_default_optz_opts(n_dim)
        )
        self._add_cov_nugget = add_cov_nugget
        self._share_common_points = share_common_points
        n_hp_kern_extra = _core.n_hp_kern_extra(self._optz_opts.model_options.kernel_id, n_dim)
        # The fitted hyperparameters, NaN until a fit or load_state_dict sets them.
        self.register_buffer("hp_gamma_vec", torch.full((n_dim,), float("nan"), dtype=torch.float64))
        self.register_buffer("hp_kern_extra_vec", torch.full((n_hp_kern_extra,), float("nan"), dtype=torch.float64))
        self.register_buffer("hp_sig2_k", torch.tensor(float("nan"), dtype=torch.float64))
        # The noise variance: the fit's estimate, the one given, or the mean of those given per point, which is what
        # observation_noise=True adds at new points, as SingleTaskGP's fixed-noise likelihood does.
        self.register_buffer("hp_sig2_f_val", torch.tensor(float("nan"), dtype=torch.float64))
        # For ExactMarginalLogLikelihood, which requires a likelihood, to show the fitted noise variance, and for
        # BoTorch's leave-one-out (forward). In float64, as GPyTorch's default float32 would round the noise variance.
        self.likelihood = GaussianLikelihood(noise_constraint=Positive()).to(torch.float64)
        self._gp_posterior: _core.GpPosterior | None = None
        self._mll_optz_result: _core.MllOptzResult | None = None
        self._train_point_keys: frozenset[bytes] | None = None  # the training points' bytes, for _count_common_points
        self._base_model_state: BaseModelState | None = None  # for _conditioning_state

    @property
    def batch_shape(self) -> torch.Size:
        return torch.Size([])

    @property
    def train_inputs(self) -> tuple[Tensor]:
        """The transformed training points, (n_train, n_dim), as a GPyTorch model holds them in eval mode: BoTorch's
        max-value entropy search adds them to its candidate set, and the proximal acquisition functions read them."""
        return (self.X_train_mat,)

    @property
    def train_targets(self) -> Tensor:
        """The outcome-transformed training values, (n_train), which some BoTorch input constructors and look-ahead
        value functions read."""
        return self.f_val_train_vec

    @property
    def covar_module(self) -> _KernelScales:
        """The length scales, where Ax's feature_importances reads them."""
        return _KernelScales(self.hp_gamma_vec)

    def _apply(self, fn: Any, recurse: bool = True) -> GpFlashBoTorchModel:
        """Refuse a move to another dtype or device (to(), float(), cuda()) before any buffer changes."""
        moved = fn(torch.zeros(1, dtype=torch.float64))
        if moved.dtype != torch.float64 or moved.device.type != "cpu":
            raise TypeError(
                f"GpFlash computes in float64 on the CPU; {type(self).__name__} cannot move to {moved.dtype} on "
                f"{moved.device}."
            )
        return super()._apply(fn, recurse=recurse)

    def _set_train_targets(self, train_Y: Tensor, train_Yvar: Tensor | None) -> None:
        """Store the transformed values, (n_train, 1), and their noise variances: what GpFlash fits."""
        self.f_val_train_vec = train_Y.detach().squeeze(-1).clone()  # (n_train)
        self._sig2_f_val_request = to_sig2_f_val_request(train_Yvar)

    def _train_data(self) -> _core.TrainingData:
        return make_train_data(self.X_train_mat, self.f_val_train_vec, self._sig2_f_val_request)

    def custom_fit(self, mll: MarginalLogLikelihood, **kwargs: Any) -> MarginalLogLikelihood:
        """Fit with GpFlash. fit_gpytorch_mll calls this, and its optimizer arguments are ignored."""
        train_data = self._train_data()
        # Start from the current hyperparameters, a previous fit's or those load_state_dict loaded (as in Ax's refits),
        # as fit_gpytorch_mll does for a GPyTorch model. Use the default start when there are none, or when this fit
        # estimates the noise variance and the buffer holds a noise-free fit's 0.
        optz_opts = self._optz_opts
        is_noise_var_valid_start = not is_noise_var_estimated(self._sig2_f_val_request) or self.hp_sig2_f_val > 0.0
        if torch.isfinite(self.hp_sig2_k) and is_noise_var_valid_start:
            optz_opts = _core.OptzOptions(optz_opts)
            optz_opts.hp_val_init_struct = self._hp_val_struct_from_buffers()
        # Release the old posterior before the fit; a failed fit rebuilds it from the buffers when next asked for.
        self._gp_posterior = None
        self._base_model_state = None
        mll_optz_result = _core.select_hp_with_max_mll(train_data, optz_opts)
        self._set_hp_buffers(mll_optz_result.hp_val_struct)
        self._gp_posterior = _core.make_posterior_from_fit(train_data, mll_optz_result)
        self._mll_optz_result = mll_optz_result
        return mll.eval()

    def _set_hp_buffers(self, hp_val_struct: _core.HpVal) -> None:
        with torch.no_grad():
            self.hp_gamma_vec.copy_(torch.as_tensor(np.asarray(hp_val_struct.hp_gamma_vec)))
            self.hp_kern_extra_vec.copy_(torch.as_tensor(np.asarray(hp_val_struct.hp_kern_extra_vec)))
            self.hp_sig2_k.fill_(hp_val_struct.hp_sig2_k)
        self._set_sig2_f_val_buffer(self._fitted_sig2_f_val(hp_val_struct))

    def _set_sig2_f_val_buffer(self, sig2_f_val: float) -> None:
        with torch.no_grad():
            self.hp_sig2_f_val.fill_(sig2_f_val)
            self.likelihood.noise = torch.as_tensor(
                [max(sig2_f_val, _NOISE_FREE_LIKELIHOOD_NOISE)], dtype=torch.float64
            )

    def _fitted_sig2_f_val(self, hp_val_struct: _core.HpVal) -> float:
        """The noise variance in the standardized space: the fit's estimate, the one given, or the mean of those given
        per point."""
        if is_noise_var_estimated(self._sig2_f_val_request):
            return hp_val_struct.hp_sig2_f_val
        return self._known_sig2_f_val()

    def _known_sig2_f_val(self) -> float:
        """The known noise variance, or the mean of those given per point, in the standardized space."""
        return float(np.mean(self._sig2_f_val_request))

    def load_state_dict(self, state_dict: Any, strict: bool = True, assign: bool = False) -> Any:
        """Load the hyperparameter buffers and the outcome transform's statistics; the fit itself is not restored.

        The training points and values are transformed again with the loaded input transform and statistics, as
        SingleTaskGP's are, since the loaded hyperparameters were fitted in their space. GpFlash's posterior is rebuilt
        when next asked for, so a refit that follows at once, as Ax's warm start does, does not build one in vain.
        Uses torch's load_state_dict, since GPyTorchModel's expects GPyTorch's training targets."""
        result = torch.nn.Module.load_state_dict(self, state_dict, strict=strict, assign=assign)
        if hasattr(self, "input_transform"):
            with torch.no_grad():  # with the loaded coefficients, learning none
                self.X_train_mat = (
                    self.input_transform.preprocess_transform(self._original_train_inputs).detach().clone()
                )
            self._train_point_keys = None
        outcome_transform = getattr(self, "outcome_transform", None)
        if outcome_transform is not None:
            was_training = outcome_transform.training
            outcome_transform.eval()  # transform with the loaded statistics rather than learn new ones
            with torch.no_grad():
                train_Y, train_Yvar = outcome_transform(self._train_Y, self._train_Yvar, X=self.X_train_mat)
            outcome_transform.train(was_training)
            self._set_train_targets(train_Y, train_Yvar)
        if not is_noise_var_estimated(self._sig2_f_val_request):
            # The loaded buffer holds the other model's known noise variance; this model's is set as a fit sets it.
            self._set_sig2_f_val_buffer(self._known_sig2_f_val())
        self._gp_posterior = None
        self._base_model_state = None
        self._mll_optz_result = None
        return result

    def _hp_val_struct_from_buffers(self) -> _core.HpVal:
        """The hyperparameter buffers as GpFlash's HpVal, the noise variance only where the fit estimates it."""
        hp_val_struct = _core.HpVal()
        hp_val_struct.hp_gamma_vec = self.hp_gamma_vec.cpu().numpy()
        hp_val_struct.hp_kern_extra_vec = self.hp_kern_extra_vec.cpu().numpy()
        hp_val_struct.hp_sig2_k = self.hp_sig2_k.item()
        if is_noise_var_estimated(self._sig2_f_val_request):
            hp_val_struct.hp_sig2_f_val = self.hp_sig2_f_val.item()
        return hp_val_struct

    def _require_gp_posterior(self) -> _core.GpPosterior:
        """GpFlash's posterior, built from the hyperparameter buffers if a load_state_dict left none."""
        if self._gp_posterior is None:
            if not torch.isfinite(self.hp_sig2_k):
                raise RuntimeError("posterior() needs a fit; call fit_gpytorch_mll on this model's MLL first.")
            self._gp_posterior = _core.make_posterior(
                self._train_data(), self._hp_val_struct_from_buffers(), self._optz_opts.model_options
            )
        return self._gp_posterior

    def _conditioning_state(self) -> BaseModelState:
        """What a conditioned model holds of this one, copied once per fit or load_state_dict rather than once per
        conditioning, since qKG conditions at every evaluation."""
        gp_posterior = self._require_gp_posterior()
        state = self._base_model_state
        if state is None or state.gp_posterior is not gp_posterior:
            state = BaseModelState(
                gp_posterior=gp_posterior,
                X_train_mat=self.X_train_mat,
                X_train_orig_mat=self._original_train_inputs,
                f_val_train_vec=self.f_val_train_vec,
                sig2_f_val=self.hp_sig2_f_val.detach().clone(),
                likelihood=copy.deepcopy(self.likelihood),
                input_transform=copy.deepcopy(getattr(self, "input_transform", None)),
                outcome_transform=copy.deepcopy(getattr(self, "outcome_transform", None)),
            )
            self._base_model_state = state
        return state

    def gp_posterior(self) -> _core.GpPosterior:
        """GpFlash's posterior, in the transformed space the model fits in: for what BoTorch's interface does not
        reach, such as calc_leave_one_out."""
        return self._require_gp_posterior()

    def mll_optz_result(self) -> _core.MllOptzResult:
        """GpFlash's fit result, as GaussianProcess.mll_optz_result() returns it."""
        if self._mll_optz_result is None:
            raise RuntimeError(
                "mll_optz_result() needs a fit; call fit_gpytorch_mll on this model's MLL first. A model restored with "
                "load_state_dict has its hyperparameters but not the fit."
            )
        return self._mll_optz_result

    # ── The posterior ────────────────────────────────────────────────────────

    def posterior(
        self,
        X: Tensor,
        output_indices: list[int] | None = None,
        observation_noise: bool | Tensor = False,
        posterior_transform: PosteriorTransform | None = None,
        **kwargs: Any,
    ) -> Posterior:
        """The posterior at X, batch x q x d, in the original output units: marginal for q = 1, joint otherwise."""
        gp_posterior = self._require_gp_posterior()
        self._check_query(X, output_indices)
        self.eval()
        X = self.transform_inputs(X)
        batch_shape, n_joint, n_dim = X.shape[:-2], X.shape[-2], X.shape[-1]
        if n_joint == 1:
            mvn = self._marginal_mvn(gp_posterior, X.reshape(-1, n_dim), batch_shape, observation_noise)
        else:
            mvn = self._joint_mvn(gp_posterior, X.reshape(-1, n_joint, n_dim), batch_shape, observation_noise)
        return self._to_output_units(GPyTorchPosterior(mvn), X, posterior_transform)

    def forward(self, x: Tensor) -> MultivariateNormal:
        """The prior at transformed points x, (n, d): the mean model, and sigma_k^2 times the kernel, without the nugget
        or noise. Not differentiable. BoTorch's efficient leave-one-out (loo_cv, and Ax's cross-validation through it)
        reads it at the training points, with the likelihood adding the noise, and matches GpFlash's
        GpPosterior.calc_leave_one_out up to the nugget. Refused for a known noise variance per point, which the
        likelihood, holding their mean, cannot add: Ax then falls back to its per-fold cross-validation, and
        calc_leave_one_out on GpFlash's posterior gives the leave-one-out directly."""
        if not isinstance(self._sig2_f_val_request, float):
            raise UnsupportedError(
                f"{type(self).__name__}.forward: the likelihood holds the mean of the known noise variances given per "
                "point, so BoTorch's leave-one-out, which adds the likelihood's noise to this prior, would use the "
                "wrong noise. Use GpFlash's own, gp_posterior().calc_leave_one_out()."
            )
        if x.dim() != 2:
            raise ValueError(f"{type(self).__name__}.forward takes x of shape (n, d); got {tuple(x.shape)}.")
        prior_result = self._require_gp_posterior().eval_prior(x.detach().cpu().contiguous().numpy().T)
        return MultivariateNormal(
            torch.as_tensor(prior_result.mean_prior_vec, dtype=torch.float64, device=x.device),
            DenseLinearOperator(torch.as_tensor(prior_result.cov_prior_mat, dtype=torch.float64, device=x.device)),
        )

    def _marginal_mvn(
        self,
        gp_posterior: _core.GpPosterior,
        X_post_mat: Tensor,
        batch_shape: torch.Size,
        observation_noise: bool | Tensor,
    ) -> MultivariateNormal:
        """One point per batch: the means and variances, the covariance diagonal."""
        mean_vec, var_vec = eval_post(gp_posterior, X_post_mat)
        noise_tensor = calc_observation_noise_tensor(
            observation_noise, self.hp_sig2_f_val, torch.Size([*batch_shape, 1]), var_vec
        )
        var_mat = var_vec.reshape(*batch_shape, 1)
        if noise_tensor is not None:
            var_mat = var_mat + noise_tensor
        return MultivariateNormal(mean_vec.reshape(*batch_shape, 1), DiagLinearOperator(var_mat))

    def _joint_mvn(
        self,
        gp_posterior: _core.GpPosterior,
        X_post_tensor: Tensor,
        batch_shape: torch.Size,
        observation_noise: bool | Tensor,
    ) -> MultivariateNormal:
        """Several points per batch: each batch's mean vector and joint covariance."""
        n_joint = X_post_tensor.shape[-2]
        mean_mat, cov_tensor = self._eval_joint_post(gp_posterior, X_post_tensor, self._add_cov_nugget)
        cov_tensor = cov_tensor.reshape(*batch_shape, n_joint, n_joint)
        noise_shape = torch.Size([*batch_shape, n_joint])
        noise_tensor = calc_observation_noise_tensor(observation_noise, self.hp_sig2_f_val, noise_shape, cov_tensor)
        if noise_tensor is not None:
            cov_tensor = cov_tensor + torch.diag_embed(noise_tensor)
        # Lazy, as a GPyTorch model's is: Standardize scales a lazy covariance as it is, but factorizes a plain tensor's
        # to scale its Cholesky factor, and BoTorch's cached-root sampling then reads rows back through that factor.
        return MultivariateNormal(mean_mat.reshape(*batch_shape, n_joint), DenseLinearOperator(cov_tensor))

    def _eval_joint_post(
        self,
        gp_posterior: _core.GpPosterior,
        X_post_tensor: Tensor,
        add_cov_nugget: bool,
    ) -> tuple[Tensor, Tensor]:
        """The joint posterior of (n_group, n_joint, n_dim) transformed points, the first _count_common_points rows
        evaluated once."""
        n_shared = self._count_common_points(X_post_tensor)
        return _eval_joint_post_shared(gp_posterior, X_post_tensor, add_cov_nugget, n_shared)

    def _count_common_points(self, X_post_tensor: Tensor) -> int:
        """How many leading rows of (n_group, n_joint, n_dim) points to share across the batches; 0 with one batch or
        share_common_points cleared."""
        if not self._share_common_points or X_post_tensor.shape[0] < 2:
            return 0
        is_common_vec = (X_post_tensor == X_post_tensor[:1]).all(dim=-1).all(dim=0)  # (n_joint)
        n_common = int(torch.cumprod(is_common_vec.to(torch.int64), dim=0).sum())
        if n_common == 0 or not X_post_tensor.requires_grad:
            return n_common
        # With a gradient, only the leading rows that are training points, as a baseline's are. Compared by bytes,
        # since both went through the same transform.
        if self._train_point_keys is None:
            self._train_point_keys = frozenset(row.tobytes() for row in self.X_train_mat.detach().cpu().numpy())
        common_row_array = X_post_tensor[0, :n_common].detach().cpu().numpy()
        n_shared = 0
        while n_shared < n_common and common_row_array[n_shared].tobytes() in self._train_point_keys:
            n_shared += 1
        return n_shared


class _KernelScales:
    """The lengthscale, (1, n_dim) = 1 / hp_gamma_vec, the one kernel attribute Ax's feature_importances reads. Not a
    kernel."""

    def __init__(self, hp_gamma_vec: Tensor) -> None:
        self._hp_gamma_vec = hp_gamma_vec

    @property
    def lengthscale(self) -> Tensor:
        return (1.0 / self._hp_gamma_vec).unsqueeze(0)


def _eval_joint_post_shared(
    gp_posterior: _core.GpPosterior, X_post_tensor: Tensor, add_cov_nugget: bool, n_shared: int
) -> tuple[Tensor, Tensor]:
    """The joint posterior of (n_group, n_joint, n_dim) points, the first n_shared rows, the same in every group,
    evaluated once."""
    if n_shared == 0:
        return eval_joint_post(gp_posterior, X_post_tensor, add_cov_nugget=add_cov_nugget)
    return eval_joint_post(
        gp_posterior, X_post_tensor[:, n_shared:], X_post_tensor[0, :n_shared], add_cov_nugget=add_cov_nugget
    )
