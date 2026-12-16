"""Checks and conversions both models share: tensors in, GpFlash's TrainingData out."""

from __future__ import annotations

import numpy as np
import torch
from botorch.models.transforms.input import InputTransform
from numpy.typing import NDArray
from torch import Tensor

from .. import _core  # pyright: ignore[reportPrivateUsage]  (the package's own compiled module)


def check_train_tensors(train_X: Tensor, train_Y: Tensor, class_name: str) -> None:
    """float64, train_X (n, d) and train_Y (n, 1): one output, no batch dimension."""
    if train_X.dtype != torch.float64 or train_Y.dtype != torch.float64:
        raise TypeError(
            f"GpFlash computes in double precision; train_X and train_Y must be torch.float64, got {train_X.dtype} "
            f"and {train_Y.dtype}."
        )
    if train_X.dim() != 2 or train_Y.dim() != 2 or train_Y.shape[-1] != 1:
        raise ValueError(
            f"{class_name} takes train_X of shape (n, d) and train_Y of shape (n, 1), one output and no batch "
            f"dimension; got {tuple(train_X.shape)} and {tuple(train_Y.shape)}. For several outputs, use a model list."
        )


def check_input_transform_fixed(input_transform: InputTransform | None, class_name: str) -> None:
    """Refuse an input transform with learnable parameters, such as Warp: GpFlash's fit would leave them at their
    initial values."""
    if input_transform is not None and any(parameter.requires_grad for parameter in input_transform.parameters()):
        raise ValueError(
            f"{class_name} cannot fit an input transform's parameters, which {type(input_transform).__name__} has; "
            "GpFlash's fit learns the kernel's hyperparameters only. Use a transform without parameters, such as "
            "Normalize, or BoTorch's SingleTaskGP."
        )


# GpFlash's noise variance request: -1 to estimate it, one known noise variance, or a known noise variance per point.
Sig2FValRequest = float | NDArray[np.float64]


def to_sig2_f_val_request(sig2_f_val_tensor: Tensor | None) -> Sig2FValRequest:
    """The noise variance request for a train_Yvar-like tensor: -1 for none, so the fit estimates the noise variance;
    one value when every point shares it, which keeps GpFlash's single-variance path; otherwise each point's."""
    if sig2_f_val_tensor is None:
        return -1.0
    # The cast below would drop an imaginary part.
    if sig2_f_val_tensor.is_complex():
        raise TypeError(f"train_Yvar must be real; got {sig2_f_val_tensor.dtype}.")
    sig2_f_val_vec = sig2_f_val_tensor.detach().cpu().numpy().astype(np.float64).ravel()
    # Refused here, since one negative value shared by every point would read as a request to estimate the noise
    # variance.
    if np.any(sig2_f_val_vec < 0.0):
        raise ValueError("train_Yvar must be non-negative: it is a known noise variance for each point.")
    if np.all(sig2_f_val_vec == sig2_f_val_vec[0]):
        return float(sig2_f_val_vec[0])
    return sig2_f_val_vec


def is_noise_var_estimated(sig2_f_val_request: Sig2FValRequest) -> bool:
    """Whether the request asks the fit to estimate the noise variance, which only the scalar -1 does."""
    return isinstance(sig2_f_val_request, float) and sig2_f_val_request < 0.0


def make_train_data(
    X_train_mat: Tensor, f_val_train_vec: Tensor, sig2_f_val_request: Sig2FValRequest
) -> _core.TrainingData:
    """GpFlash's TrainingData from (n_train, n_dim) points, one per row, their (n_train) values, and the noise variance
    request."""
    train_data = _core.TrainingData()
    train_data.X_ndim_ntrain_mat = X_train_mat.detach().cpu().numpy().T
    train_data.f_val_train_vec = f_val_train_vec.detach().cpu().numpy()
    if isinstance(sig2_f_val_request, float):
        train_data.sig2_f_val = sig2_f_val_request
    else:
        train_data.sig2_f_val_vec = sig2_f_val_request
    return train_data
