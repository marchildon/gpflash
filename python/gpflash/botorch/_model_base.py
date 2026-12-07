"""What GpFlashBoTorchModel and GpFlashConditionedModel share: their common methods, the snapshot of the base model a
conditioned one holds, and the observation noise both add."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from botorch.acquisition.objective import PosteriorTransform
from botorch.models.transforms.input import InputTransform
from botorch.models.transforms.outcome import OutcomeTransform
from botorch.posteriors.posterior import Posterior
from gpytorch.likelihoods import GaussianLikelihood
from torch import Tensor

from .. import _core  # pyright: ignore[reportPrivateUsage]  (the package's own compiled module)

if TYPE_CHECKING:
    from ._conditioned_model import GpFlashConditionedModel


class GpFlashModelMixin:
    """The methods GpFlashBoTorchModel and GpFlashConditionedModel share. Listed first among a model's base classes, so
    these override BoTorch's."""

    @property
    def num_outputs(self) -> int:
        return 1

    # The inputs are held transformed, so Model's eval() and train() have nothing to swap.
    def _set_transformed_inputs(self) -> None:
        pass

    def _revert_to_original_inputs(self) -> None:
        pass

    def subset_output(self, idcs: list[int]) -> Any:
        if idcs != [0]:
            raise ValueError(f"{type(self).__name__} has one output; got idcs = {idcs}.")
        return self

    def condition_on_observations(
        self, X: Tensor, Y: Tensor, noise: Tensor | None = None, **kwargs: Any
    ) -> GpFlashConditionedModel:
        """The model also given observations Y, batch x m x 1, at X, batch x m x d, at its hyperparameters; BoTorch's
        fantasize (qKG, qNIPV, max-value entropy) builds on this. X is in the original input space; noise, Y's shape,
        is outcome-transformed, the fitted noise variance by default. A conditioned model stacks them on its own.

        The conditioning is done in torch on GpFlash's joint posterior, so gradients with respect to X and Y reach
        autograd. The mean model weights stay fixed, as for BoTorch's constant mean."""
        from ._conditioned_model import GpFlashConditionedModel  # here, since that module imports this one

        return GpFlashConditionedModel.on_observations(self, X, Y, noise, is_outcome_transformed=False)

    def get_fantasy_model(
        self, inputs: Tensor, targets: Tensor, noise: Tensor | None = None, **kwargs: Any
    ) -> GpFlashConditionedModel:
        """GPyTorch's form of condition_on_observations, which ModelListGP calls: inputs, batch x m x d, in the original
        input space; targets and noise, batch x m, already outcome-transformed."""
        from ._conditioned_model import GpFlashConditionedModel  # here, since that module imports this one

        return GpFlashConditionedModel.on_observations(
            self,
            inputs,
            targets.unsqueeze(-1),
            None if noise is None else noise.unsqueeze(-1),
            is_outcome_transformed=True,
        )

    def _check_query(self, X: Tensor, output_indices: list[int] | None) -> None:
        """Refuse a query posterior() cannot evaluate: another output, another dtype, or fewer than 2 dimensions."""
        name = type(self).__name__
        if output_indices not in (None, [0]):
            raise ValueError(f"{name} has one output; got output_indices = {output_indices}.")
        if X.dtype != torch.float64:
            raise TypeError(f"GpFlash computes in double precision; X must be torch.float64, got {X.dtype}.")
        if X.dim() < 2:
            raise ValueError(f"X must be batch x q x d, at least 2-D; got shape {tuple(X.shape)}.")

    def _to_output_units(
        self, posterior: Posterior, X_transformed: Tensor, posterior_transform: PosteriorTransform | None
    ) -> Posterior:
        """The posterior in the original output units, then through posterior_transform, both given the transformed
        query points, as BoTorch's models give them."""
        outcome_transform = getattr(self, "outcome_transform", None)
        if outcome_transform is not None:
            posterior = outcome_transform.untransform_posterior(posterior, X=X_transformed)
        if posterior_transform is not None:
            posterior = posterior_transform(posterior=posterior, X=X_transformed)
        return posterior


def calc_observation_noise_tensor(
    observation_noise: bool | Tensor, sig2_f_val: Tensor, shape: torch.Size, like: Tensor
) -> Tensor | None:
    """The noise variance to add to each variance, broadcast to shape: the tensor given (batch x q, or batch x q x 1
    as BoTorch also accepts), sig2_f_val for True, or None for False."""
    if isinstance(observation_noise, Tensor):
        if observation_noise.dim() == len(shape) + 1 and observation_noise.shape[-1] == 1:
            observation_noise = observation_noise.squeeze(-1)
        return observation_noise.to(like).expand(shape)
    if observation_noise:
        return sig2_f_val.to(like).expand(shape)
    return None


@dataclass(frozen=True)
class BaseModelState:
    """A snapshot of the base model for a conditioned one, so a later fit or load_state_dict of the base model does
    not change it."""

    gp_posterior: _core.GpPosterior
    # The training data, held rather than copied: load_state_dict replaces these tensors and never writes into them.
    X_train_mat: Tensor  # transformed, (n_train, n_dim)
    X_train_orig_mat: Tensor  # as given
    f_val_train_vec: Tensor  # outcome-transformed, (n_train)
    # Copies, since a fit or load_state_dict writes into the originals.
    sig2_f_val: Tensor
    likelihood: GaussianLikelihood
    input_transform: InputTransform | None
    outcome_transform: OutcomeTransform | None
