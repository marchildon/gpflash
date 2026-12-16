"""GpFlash as a BoTorch model. Needs botorch (pip install gpflash[botorch]).

GpFlashBoTorchModel's fit and posterior are both GpFlash's; GpFlashFittedSingleTaskGP is a SingleTaskGP that GpFlash
fits and GPyTorch evaluates. Both default to BoTorch's default SingleTaskGP, whose OptzOptions
make_botorch_default_optz_opts returns. Import gpflash.botorch.ax to register GpFlashBoTorchModel with Ax.

BoTorch's draw_matheron_paths on a GpFlashBoTorchModel returns GpFlash's sample paths, so Thompson sampling and the
entropy search acquisition functions run on it, and its forward, the prior, gives BoTorch's leave-one-out, loo_cv.

Both fit values alone: BoTorch has no model for gradient data, so a gradient-enhanced model goes through
gpflash.GaussianProcess.
"""

from . import _sample_paths  # noqa: F401  (registers GpFlash's paths with draw_matheron_paths)
from ._botorch_model import GpFlashBoTorchModel
from ._conditioned_model import GpFlashConditionedModel
from ._default_optz_opts import make_botorch_default_optz_opts
from ._single_task_gp import GpFlashFittedSingleTaskGP

__all__ = [
    "GpFlashBoTorchModel",
    "GpFlashConditionedModel",
    "GpFlashFittedSingleTaskGP",
    "make_botorch_default_optz_opts",
]
