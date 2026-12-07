"""GpFlashConditionedModel: GpFlashBoTorchModel given more observations at its hyperparameters, conditioned in torch on
GpFlash's joint posterior."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from botorch.acquisition.objective import PosteriorTransform
from botorch.models.model import FantasizeMixin, Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from botorch.posteriors.posterior import Posterior
from gpytorch.distributions import MultivariateNormal
from linear_operator.operators import DenseLinearOperator, DiagLinearOperator, RootLinearOperator
from torch import Tensor

from ..torch import eval_joint_post, eval_joint_post_blocks
from ._model_base import GpFlashModelMixin, calc_observation_noise_tensor

if TYPE_CHECKING:
    from ._botorch_model import GpFlashBoTorchModel


class GpFlashConditionedModel(GpFlashModelMixin, Model, FantasizeMixin):
    """GpFlashBoTorchModel given more observations at its hyperparameters, as condition_on_observations and BoTorch's
    fantasize return it.

    Its posterior at X conditions GpFlash's joint posterior of the observations and X, in torch:

        mean_X|obs = mean_X + S_X,obs (S_obs,obs + D)^-1 (Y - mean_obs)
        cov_X|obs  = S_X,X - S_X,obs (S_obs,obs + D)^-1 S_obs,X

    with D the nugget and noise variance GpFlash gives a training point (GpPosterior.calc_obs_nugget_noise_vec), so
    the result is the posterior of the enlarged data at the same hyperparameters, nugget and mean model weights. Its
    batch_shape is the observations', fantasies first; conditioning it again stacks the observations. It holds a
    snapshot of the base model, whose add_cov_nugget and share_common_points it keeps.

    The points, the values and D each keep their own batch shape: the joint posterior and the factor of S_obs,obs + D
    are formed per set of points, not per fantasy, and only the residual's solve runs at the values' batch shape."""

    def __init__(
        self,
        source: GpFlashBoTorchModel | GpFlashConditionedModel,
        X_cond_orig_tensor: Tensor,
        X_cond_tensor: Tensor,
        Y_cond_tensor: Tensor,
        noise: Tensor | None,
    ) -> None:
        """source (the base model or a conditioned one) also given these observations: the points as given and
        transformed, batch x m x d; the values, outcome-transformed, batch x m; noise, batch x m x 1, or None for the
        fitted noise variance."""
        super().__init__()
        is_conditioned = isinstance(source, GpFlashConditionedModel)
        self._state = source._state if is_conditioned else source._conditioning_state()
        self._add_cov_nugget = source._add_cov_nugget
        self._share_common_points = source._share_common_points
        # fantasize reads the likelihood (qMultiStepLookahead conditions again) and ModelListGP requires one. The
        # outcome_transform is set only when the base model has one, since ModelListGP transforms values only then.
        self.likelihood = self._state.likelihood
        if self._state.input_transform is not None:
            self.input_transform = self._state.input_transform
        if self._state.outcome_transform is not None:
            self.outcome_transform = self._state.outcome_transform
        # As GpFlashBoTorchModel has it, so BoTorch's get_X_baseline reads the points in the original space.
        self._has_transformed_inputs = True

        # Each at its own batch shape, the earlier observations then the new.
        obs_nugget_noise_tensor = self._calc_obs_nugget_noise_tensor(X_cond_tensor, noise)
        if is_conditioned:
            X_cond_orig_tensor = _stack(source._X_cond_orig_tensor, X_cond_orig_tensor, 2)
            X_cond_tensor = _stack(source._X_cond_tensor, X_cond_tensor, 2)
            Y_cond_tensor = _stack(source._Y_cond_tensor, Y_cond_tensor, 1)
            obs_nugget_noise_tensor = _stack(source._obs_nugget_noise_tensor, obs_nugget_noise_tensor, 1)
        self._X_cond_orig_tensor = X_cond_orig_tensor
        self._X_cond_tensor = X_cond_tensor
        self._Y_cond_tensor = Y_cond_tensor
        self._obs_nugget_noise_tensor = obs_nugget_noise_tensor

    @classmethod
    def on_observations(
        cls,
        source: GpFlashBoTorchModel | GpFlashConditionedModel,
        X: Tensor,
        Y: Tensor,
        noise: Tensor | None,
        is_outcome_transformed: bool,
    ) -> GpFlashConditionedModel:
        """What condition_on_observations and get_fantasy_model share: source given observations Y, batch x m x 1, at
        X, batch x m x d in the original input space, and noise, Y's shape and outcome-transformed, or None. Y is
        outcome-transformed here unless is_outcome_transformed."""
        source.eval()
        X_cond_tensor = source.transform_inputs(X)
        if not is_outcome_transformed and hasattr(source, "outcome_transform"):
            Y, _ = source.outcome_transform(Y, X=X_cond_tensor)
        return cls(source, X, X_cond_tensor, Y.squeeze(-1), noise)

    def _calc_obs_nugget_noise_tensor(self, X_cond_tensor: Tensor, noise: Tensor | None) -> Tensor:
        """D, batch x m: the nugget and noise variance GpFlash gives a training point, detached. The nugget is constant
        in X for a kernel with a unit diagonal; otherwise its derivative, which carries the small factor eta, is
        dropped. BoTorch never differentiates by the noise."""
        n_obs, n_dim = X_cond_tensor.shape[-2:]
        noise_tensor = (
            self._state.sig2_f_val.to(X_cond_tensor).expand(n_obs) if noise is None else noise.squeeze(-1).detach()
        )
        batch_shape = torch.broadcast_shapes(X_cond_tensor.shape[:-2], noise_tensor.shape[:-1])
        # One call over every batch's observations, since D is per point; GpFlash takes (n_dim, n_obs).
        X_obs_array = X_cond_tensor.detach().expand(*batch_shape, n_obs, n_dim).reshape(-1, n_dim).cpu().numpy()
        noise_array = noise_tensor.expand(*batch_shape, n_obs).reshape(-1).cpu().numpy()
        obs_nugget_noise_array = self._state.gp_posterior.calc_obs_nugget_noise_vec(X_obs_array.T, noise_array)
        return torch.as_tensor(obs_nugget_noise_array, dtype=X_cond_tensor.dtype, device=X_cond_tensor.device).reshape(
            *batch_shape, n_obs
        )

    @property
    def batch_shape(self) -> torch.Size:
        return torch.broadcast_shapes(
            self._X_cond_tensor.shape[:-2], self._Y_cond_tensor.shape[:-1], self._obs_nugget_noise_tensor.shape[:-1]
        )

    @property
    def train_inputs(self) -> tuple[Tensor]:
        """The base model's training points and the observations', transformed, batch x (n_train + m) x d."""
        return (self._join_with_training(self._state.X_train_mat, self._X_cond_tensor),)

    @property
    def _original_train_inputs(self) -> Tensor:
        """The same in the original input space."""
        return self._join_with_training(self._state.X_train_orig_mat, self._X_cond_orig_tensor)

    @property
    def train_targets(self) -> Tensor:
        """The base model's training values and the observations', outcome-transformed, batch x (n_train + m)."""
        batch_shape = self.batch_shape
        base_targets = self._state.f_val_train_vec
        return torch.cat([base_targets.expand(*batch_shape, -1), self._Y_cond_tensor.expand(*batch_shape, -1)], dim=-1)

    def _join_with_training(self, X_train_mat: Tensor, X_cond_tensor: Tensor) -> Tensor:
        """The training points then the observations', at the model's batch shape, as in a GPyTorch fantasy model."""
        batch_shape = self.batch_shape
        return torch.cat(
            [
                X_train_mat.expand(*batch_shape, *X_train_mat.shape),
                X_cond_tensor.expand(*batch_shape, *X_cond_tensor.shape[-2:]),
            ],
            dim=-2,
        )

    def posterior(
        self,
        X: Tensor,
        output_indices: list[int] | None = None,
        observation_noise: bool | Tensor = False,
        posterior_transform: PosteriorTransform | None = None,
        **kwargs: Any,
    ) -> Posterior:
        """The posterior at X, batch x q x d, in the original output units, its batch broadcast with the
        observations'."""
        self._check_query(X, output_indices)
        state = self._state
        self.eval()
        X_query_tensor = self.transform_inputs(X)
        n_obs, n_dim = self._X_cond_tensor.shape[-2:]
        n_query = X_query_tensor.shape[-2]
        # The covariance depends on the points and D only; the values may add batch dimensions (fantasies).
        point_batch_shape = torch.broadcast_shapes(
            X_query_tensor.shape[:-2], self._X_cond_tensor.shape[:-2], self._obs_nugget_noise_tensor.shape[:-1]
        )
        batch_shape = torch.broadcast_shapes(point_batch_shape, self._Y_cond_tensor.shape[:-1])
        X_query_expanded_tensor = X_query_tensor.expand(*point_batch_shape, n_query, n_dim)
        # Rows several batches share are evaluated once: the query points if the same in every batch (qNIPV's MC
        # points), else each set of observations (qKG's, read by every fantasy). Each is one expanded tensor, so the
        # summed gradient is exact; no value comparison.
        is_query_shared = (
            X_query_tensor.shape[:-2].numel() == 1 and point_batch_shape.numel() > 1 and self._share_common_points
        )
        # The exact joint posterior (add_cov_nugget=False): D supplies the observations' nugget.
        if is_query_shared:
            # In blocks, so the query block is formed once, not once per batch.
            mean_mat, cov_query_mat, cov_obs_query_tensor, cov_obs_tensor, _ = eval_joint_post_blocks(
                state.gp_posterior,
                self._X_cond_tensor.expand(*point_batch_shape, n_obs, n_dim).reshape(-1, n_obs, n_dim),
                X_query_tensor.reshape(n_query, n_dim),
                add_cov_nugget=False,
            )
            mean_tensor = mean_mat.reshape(*point_batch_shape, n_query + n_obs)
            mean_query_prior_tensor, mean_obs_tensor = mean_tensor[..., :n_query], mean_tensor[..., n_query:]
            cov_obs_query_tensor = cov_obs_query_tensor.reshape(*point_batch_shape, n_obs, n_query)
            cov_obs_tensor = cov_obs_tensor.reshape(*point_batch_shape, n_obs, n_obs)
        else:
            # In full, the observations first, each set of them evaluated once if several batches read it.
            mean_tensor, cov_tensor = self._eval_obs_query_joint_post(X_query_expanded_tensor, point_batch_shape)
            mean_obs_tensor, mean_query_prior_tensor = mean_tensor[..., :n_obs], mean_tensor[..., n_obs:]
            cov_query_mat = cov_tensor[..., n_obs:, n_obs:]
            cov_obs_query_tensor = cov_tensor[..., :n_obs, n_obs:]
            cov_obs_tensor = cov_tensor[..., :n_obs, :n_obs]

        # W = L_obs^-1 S_obs,X at the points' batch shape: cov_X|obs = S_X,X - W^T W. The residual's solve, at the
        # values' batch shape, broadcasts the factor: mean_X|obs = mean_X + W^T L_obs^-1 r.
        L_obs_tensor = torch.linalg.cholesky(
            cov_obs_tensor + torch.diag_embed(self._obs_nugget_noise_tensor.expand(*point_batch_shape, n_obs))
        )
        W_tensor = torch.linalg.solve_triangular(L_obs_tensor, cov_obs_query_tensor, upper=False)
        residual_tensor = (self._Y_cond_tensor - mean_obs_tensor).unsqueeze(-1)
        lin_sol_residual_tensor = torch.linalg.solve_triangular(L_obs_tensor, residual_tensor, upper=False)
        mean_query_tensor = mean_query_prior_tensor + (W_tensor.transpose(-1, -2) @ lin_sol_residual_tensor).squeeze(-1)
        # The diagonal gains the noise and, for several points as in GpFlashBoTorchModel, a nugget, trace / (cond_max -
        # 1) with the conditioned covariance's trace bounding lambda_max, so its condition number stays within cond_max.
        diag_add_tensor = torch.zeros(*point_batch_shape, n_query, dtype=mean_query_tensor.dtype)
        if self._add_cov_nugget and n_query > 1:
            cond_max = state.gp_posterior.post_model_info().cond_max
            trace_tensor = torch.diagonal(cov_query_mat, dim1=-2, dim2=-1).sum(-1) - W_tensor.square().sum((-2, -1))
            diag_add_tensor = diag_add_tensor + (trace_tensor / (cond_max - 1.0)).unsqueeze(-1)
        # A noise tensor may carry the values' batch dimensions too.
        noise_batch_shape = batch_shape if isinstance(observation_noise, Tensor) else point_batch_shape
        noise_tensor = calc_observation_noise_tensor(
            observation_noise, state.sig2_f_val, torch.Size([*noise_batch_shape, n_query]), diag_add_tensor
        )
        if noise_tensor is not None:
            diag_add_tensor = diag_add_tensor + noise_tensor

        # Lazy, as in GpFlashBoTorchModel._joint_mvn, and expanded as views. With the query block shared, W^T W stays a
        # root, so a marginal variance never forms the full covariance.
        W_query_tensor = W_tensor.transpose(-1, -2).expand(*batch_shape, n_query, n_obs)
        if is_query_shared:
            cov_operator = (
                DenseLinearOperator(cov_query_mat.expand(*batch_shape, n_query, n_query))
                + RootLinearOperator(W_query_tensor).mul(-1.0)
                + DiagLinearOperator(diag_add_tensor.expand(*batch_shape, n_query))
            )
        else:
            cov_query_tensor = cov_query_mat - W_tensor.transpose(-1, -2) @ W_tensor + torch.diag_embed(diag_add_tensor)
            cov_operator = DenseLinearOperator(cov_query_tensor.expand(*batch_shape, n_query, n_query))
        posterior: Posterior = GPyTorchPosterior(
            MultivariateNormal(mean_query_tensor.expand(*batch_shape, n_query), cov_operator)
        )
        return self._to_output_units(posterior, X_query_tensor, posterior_transform)

    def _eval_obs_query_joint_post(
        self, X_query_expanded_tensor: Tensor, point_batch_shape: torch.Size
    ) -> tuple[Tensor, Tensor]:
        """The exact joint posterior of [observations; query points] per batch: the means, point_batch_shape x (m + q),
        and the covariances, point_batch_shape x (m + q) x (m + q).

        When the observations' batch shape is point_batch_shape's trailing dimensions (qKG's fantasies lead), each set
        of observations is shared by the batches that read it, so its rows are evaluated once rather than per batch:
        the groups go to GpFlash set-major, then back."""
        n_obs, n_dim = self._X_cond_tensor.shape[-2:]
        n_query = X_query_expanded_tensor.shape[-2]
        n_group_point = n_obs + n_query
        obs_batch_shape = self._X_cond_tensor.shape[:-2]
        while len(obs_batch_shape) > 0 and obs_batch_shape[0] == 1:
            obs_batch_shape = obs_batch_shape[1:]
        n_set = obs_batch_shape.numel()
        n_group_per_set = point_batch_shape.numel() // n_set
        is_trailing = point_batch_shape[len(point_batch_shape) - len(obs_batch_shape) :] == obs_batch_shape
        if not (self._share_common_points and is_trailing and n_group_per_set > 1):
            X_obs_tensor = self._X_cond_tensor.expand(*point_batch_shape, n_obs, n_dim)
            mean_mat, cov_tensor = eval_joint_post(
                self._state.gp_posterior,
                torch.cat([X_obs_tensor, X_query_expanded_tensor], dim=-2).reshape(-1, n_group_point, n_dim),
                add_cov_nugget=False,
            )
            return (
                mean_mat.reshape(*point_batch_shape, n_group_point),
                cov_tensor.reshape(*point_batch_shape, n_group_point, n_group_point),
            )
        # Batch (i_group_in_set, i_set) is group i_set n_group_per_set + i_group_in_set. One set is the matrix of
        # shared points.
        X_query_set_tensor = X_query_expanded_tensor.reshape(n_group_per_set, n_set, n_query, n_dim).transpose(0, 1)
        X_obs_set_tensor = self._X_cond_tensor.reshape(n_set, n_obs, n_dim)
        mean_mat, cov_tensor = eval_joint_post(
            self._state.gp_posterior,
            X_query_set_tensor.reshape(-1, n_query, n_dim),
            add_cov_nugget=False,
            X_shared_mat=X_obs_set_tensor if n_set > 1 else X_obs_set_tensor[0],
        )
        # Contiguous again, as BoTorch views the results (qMultiStepLookahead).
        mean_tensor = mean_mat.reshape(n_set, n_group_per_set, n_group_point).transpose(0, 1).contiguous()
        cov_tensor = (
            cov_tensor.reshape(n_set, n_group_per_set, n_group_point, n_group_point).transpose(0, 1).contiguous()
        )
        return (
            mean_tensor.reshape(*point_batch_shape, n_group_point),
            cov_tensor.reshape(*point_batch_shape, n_group_point, n_group_point),
        )


def _stack(old_tensor: Tensor, new_tensor: Tensor, n_trailing: int) -> Tensor:
    """The earlier observations then the new, along dimension -n_trailing (2 for points, 1 for values), at the
    broadcast batch shape."""
    batch_shape = torch.broadcast_shapes(old_tensor.shape[:-n_trailing], new_tensor.shape[:-n_trailing])
    old_expanded = old_tensor.expand(*batch_shape, *old_tensor.shape[-n_trailing:])
    new_expanded = new_tensor.expand(*batch_shape, *new_tensor.shape[-n_trailing:])
    return torch.cat([old_expanded, new_expanded], dim=-n_trailing)
