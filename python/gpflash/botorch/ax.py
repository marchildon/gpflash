"""Registers GpFlashBoTorchModel with Ax (the ax-platform package); only this module needs Ax.

Ax fits and saves only the model classes it knows: without this import, an experiment that selects the model with
ModelConfig(botorch_model_class=GpFlashBoTorchModel) fails when Ax fits it and when Ax saves the experiment. Import it
once, before running such an experiment."""

from __future__ import annotations

from typing import Any

from ax.generators.torch.botorch_modular.utils import fit_botorch_model
from ax.storage.botorch_modular_registry import register_model
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import MarginalLogLikelihood

from ._botorch_model import GpFlashBoTorchModel


@fit_botorch_model.register(GpFlashBoTorchModel)
def _fit_gpflash_botorch_model(
    model: GpFlashBoTorchModel, mll_class: type[MarginalLogLikelihood], mll_options: dict[str, Any] | None = None
) -> None:
    # As Ax fits a GPyTorch model: fit_gpytorch_mll hands the fit to GpFlashBoTorchModel.custom_fit.
    fit_gpytorch_mll(mll_class(likelihood=model.likelihood, model=model, **(mll_options or {})))


register_model(GpFlashBoTorchModel)
