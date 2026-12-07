"""GpFlash's sample paths as BoTorch's: draw_matheron_paths on a GpFlashBoTorchModel returns GpFlashSamplePath, which
evaluates GpFlash's PosteriorSamplePaths. BoTorch's Thompson sampling, get_optimal_samples and the entropy search
acquisition functions built on it, such as qJointEntropySearch, then run on the model.
"""

from __future__ import annotations

import torch
from botorch.exceptions.errors import UnsupportedError
from botorch.sampling.pathwise.paths import SamplePath
from botorch.sampling.pathwise.posterior_samplers import DrawMatheronPaths
from botorch.sampling.pathwise.prior_samplers import TPathwisePriorSampler, draw_kernel_feature_paths
from botorch.sampling.pathwise.update_strategies import TPathwiseUpdate, gaussian_update
from botorch.sampling.pathwise.utils import get_input_transform, get_output_transform
from torch import Size, Tensor

from .. import _core  # pyright: ignore[reportPrivateUsage]  (the package's own compiled module)
from ..torch import eval_sample_paths_paired
from ._botorch_model import GpFlashBoTorchModel
from ._conditioned_model import GpFlashConditionedModel

# The largest seed drawn from torch's generator, so torch.manual_seed fixes the paths.
_SEED_MAX = 2**63 - 1


class GpFlashSamplePath(SamplePath):
    """sample_shape paths of a GpFlashBoTorchModel's posterior, each a function evaluable anywhere and differentiable
    in its input. Evaluated at x, (*batch, n, d) in the original input space, it returns (*shape, n) in the original
    output units, with shape the broadcast of batch and sample_shape: each path evaluates the points of its batch, as
    BoTorch's own paths do. The model's input and outcome transforms are applied around GpFlash's paths, which live in
    the model's transformed space."""

    def __init__(self, sample_paths: _core.PosteriorSamplePaths, sample_shape: Size, model: GpFlashBoTorchModel):
        super().__init__()
        self._sample_paths = sample_paths
        self.sample_shape = Size(sample_shape)
        self.input_transform = get_input_transform(model)
        self.output_transform = get_output_transform(model)

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() < 2:
            raise ValueError(f"{type(self).__name__} takes x of shape (*batch, n, d); got {tuple(x.shape)}.")
        n_point, n_dim = x.shape[-2], x.shape[-1]
        batch_shape = torch.broadcast_shapes(x.shape[:-2], self.sample_shape)
        n_sample_dim = len(self.sample_shape)
        x_batch_shape = x.shape[:-2]
        n_lead_dim = max(0, len(x_batch_shape) - n_sample_dim)
        is_shared = all(size == 1 for size in x_batch_shape[n_lead_dim:])
        if is_shared and not (torch.is_grad_enabled() and x.requires_grad):
            # The same points on every path, as a candidate set is: each point's kernel row and features once, for
            # all paths together, rather than once per path.
            X_shared_mat = x.detach().cpu().contiguous().reshape(-1, n_dim)
            path_val_mat = torch.as_tensor(
                self._sample_paths.eval(X_shared_mat.numpy().T), dtype=torch.float64, device=x.device
            )  # (n_lead * n_point, n_path)
            lead_shape = x_batch_shape[:n_lead_dim]
            path_val_tensor = path_val_mat.reshape(*lead_shape, n_point, *self.sample_shape)
            path_val_tensor = path_val_tensor.movedim(len(lead_shape), -1)  # the points last
            return path_val_tensor.reshape(*batch_shape, n_point)
        X_batch_tensor = x.expand(*batch_shape, n_point, n_dim)
        # Each point's path: the sample dimensions are the trailing batch dimensions, so a path's index broadcasts
        # over the leading ones and the points.
        n_path = self._sample_paths.n_path()
        idx_path_tensor = torch.arange(n_path).reshape(*self.sample_shape, 1).expand(*batch_shape, n_point)
        path_val_vec = eval_sample_paths_paired(
            self._sample_paths, X_batch_tensor.reshape(-1, n_dim), idx_path_tensor.reshape(-1)
        )
        return path_val_vec.reshape(*batch_shape, n_point)

    def set_ensemble_as_batch(self, ensemble_as_batch: bool) -> None:
        """Nothing to set: the model is not an ensemble."""


@DrawMatheronPaths.register(GpFlashBoTorchModel)
def _draw_matheron_paths_gpflash(
    model: GpFlashBoTorchModel,
    *,
    sample_shape: Size,
    prior_sampler: TPathwisePriorSampler = draw_kernel_feature_paths,
    update_strategy: TPathwiseUpdate = gaussian_update,
) -> GpFlashSamplePath:
    """GpFlash's paths, with 1024 random Fourier features, as BoTorch's default. The seed is drawn from torch's
    generator, so torch.manual_seed, and MatheronPathModel's seed, fix the paths."""
    if prior_sampler is not draw_kernel_feature_paths or update_strategy is not gaussian_update:
        raise UnsupportedError(
            "GpFlashBoTorchModel draws its paths with GpFlash's own random Fourier features and Matheron update; a "
            "custom prior_sampler or update_strategy is not supported."
        )
    seed = int(torch.randint(_SEED_MAX, (1,)).item())
    n_path = Size(sample_shape).numel()  # 1 for an empty sample_shape
    sample_paths = model.gp_posterior().make_sample_paths(n_path, seed)
    return GpFlashSamplePath(sample_paths, sample_shape, model)


@DrawMatheronPaths.register(GpFlashConditionedModel)
def _draw_matheron_paths_gpflash_conditioned(model: GpFlashConditionedModel, **kwargs: object) -> GpFlashSamplePath:
    """Refused: a conditioned model holds a batch of fantasies, which GpFlash's paths do not draw from."""
    raise UnsupportedError(
        "GpFlashConditionedModel has no sample paths; draw them from the GpFlashBoTorchModel it was conditioned from."
    )
