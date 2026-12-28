"""Checks and conversions both models share: tensors in, GpFlash's TrainingData out."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from botorch.exceptions.errors import UnsupportedError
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


# The points or the inputs with derivatives, counted from 0.
IndexLike = Tensor | NDArray[Any] | Sequence[int]


def to_idx_w_der_vec(idx_w_der_vec: IndexLike | None, n_point_or_dim: int, name: str) -> NDArray[np.int64] | None:
    """A copy of a list of points or inputs with derivatives, checked: distinct indices from 0 to n_point_or_dim - 1."""
    if idx_w_der_vec is None:
        return None
    idx_array = np.asarray(idx_w_der_vec)
    is_idx_vec = idx_array.ndim == 1 and idx_array.size > 0 and idx_array.dtype.kind in "iu"
    if (
        not is_idx_vec
        or idx_array.min() < 0
        or idx_array.max() >= n_point_or_dim
        or len(np.unique(idx_array)) < len(idx_array)
    ):
        raise ValueError(f"{name} takes one or more different indices, each from 0 to {n_point_or_dim - 1}.")
    return idx_array.astype(np.int64)


def check_train_grad_tensors(
    train_X: Tensor,
    train_Y_grad: Tensor | None,
    train_Y_grad_var: Tensor | None,
    idx_train_w_der_vec: NDArray[np.int64] | None,
    idx_dim_w_der_vec: NDArray[np.int64] | None,
    class_name: str,
) -> None:
    """float64, train_Y_grad (n_train_w_der, n_der), the lists' lengths or, without a list, at most train_X's, and
    train_Y_grad_var one value or (n_der)."""
    if train_Y_grad is None:
        for name, value in (
            ("train_Y_grad_var", train_Y_grad_var),
            ("idx_train_w_der_vec", idx_train_w_der_vec),
            ("idx_dim_w_der_vec", idx_dim_w_der_vec),
        ):
            if value is not None:
                raise ValueError(f"{class_name}: {name} describes train_Y_grad, which is None.")
        return
    if train_Y_grad.dtype != torch.float64:
        raise TypeError(
            f"GpFlash computes in double precision; train_Y_grad must be torch.float64, got {train_Y_grad.dtype}."
        )
    n_train, n_dim = train_X.shape
    if train_Y_grad.dim() != 2 or not 1 <= train_Y_grad.shape[0] <= n_train or not 1 <= train_Y_grad.shape[1] <= n_dim:
        raise ValueError(
            f"{class_name} takes train_Y_grad of shape (n_train_w_der, n_der), the gradients at n_train_w_der <= "
            f"{n_train} points in n_der <= {n_dim} inputs; got {tuple(train_Y_grad.shape)}."
        )
    for name, idx_w_der_vec, n_w_der in (
        ("idx_train_w_der_vec", idx_train_w_der_vec, train_Y_grad.shape[0]),
        ("idx_dim_w_der_vec", idx_dim_w_der_vec, train_Y_grad.shape[1]),
    ):
        if idx_w_der_vec is not None and len(idx_w_der_vec) != n_w_der:
            raise ValueError(
                f"{class_name} takes train_Y_grad with one row per point of idx_train_w_der_vec and one column per "
                f"input of idx_dim_w_der_vec; {name} has {len(idx_w_der_vec)} entries for {n_w_der}."
            )
    if train_Y_grad_var is not None and tuple(train_Y_grad_var.shape) not in ((), (1,), (train_Y_grad.shape[1],)):
        raise ValueError(
            f"{class_name} takes train_Y_grad_var as one noise variance or one per input with derivatives, "
            f"({train_Y_grad.shape[1]},); got shape {tuple(train_Y_grad_var.shape)}."
        )


# How far a scaling transform's derivatives may differ between points, relative to the scale: rounding only.
_SCALE_RTOL = 1e-12


def calc_column_scale_vec(transform_fn: Callable[[Tensor], Tensor], point_mat: Tensor, name: str) -> Tensor:
    """The scale of each column, (n_col), of a transform that scales and shifts the columns of point_mat, (n, n_col),
    each on its own: the derivative of each transformed column in its own. Refuses any other transform, whose
    derivatives would couple the inputs or change from point to point, and their noise variance with them."""
    point_mat = point_mat.detach().clone().requires_grad_()
    with torch.enable_grad():
        transformed_mat = transform_fn(point_mat)
        is_scaling = transformed_mat.shape == point_mat.shape and transformed_mat.requires_grad
        scale_vec = torch.ones(point_mat.shape[-1], dtype=point_mat.dtype)
        for i_col in range(point_mat.shape[-1] if is_scaling else 0):
            (d_transformed_mat,) = torch.autograd.grad(transformed_mat[:, i_col].sum(), point_mat, retain_graph=True)
            scale_vec[i_col] = d_transformed_mat[0, i_col]
            expected_mat = torch.zeros_like(d_transformed_mat)
            expected_mat[:, i_col] = scale_vec[i_col]
            # Relative to the scale, which is small for large values: an absolute tolerance would pass any transform.
            max_abs_err = (d_transformed_mat - expected_mat).abs().max()
            is_scaling = is_scaling and bool(max_abs_err < _SCALE_RTOL * scale_vec[i_col].abs())
    if not is_scaling:
        raise UnsupportedError(
            f"With train_Y_grad, the {name} must scale and shift each column on its own, as Normalize and Standardize "
            "do, so that the gradients can be scaled with it."
        )
    return scale_vec


# TrainingData.sig2_f_val: "estimate", one known noise variance, or a known noise variance per point. sig2_f_grad is
# alike, with one per input with derivatives in place of one per point.
NoiseVarRequest = str | float | NDArray[np.float64]


def to_noise_var_request(sig2_tensor: Tensor | None, name: str) -> NoiseVarRequest:
    """The noise variance request for train_Yvar, or for train_Y_grad_var: "estimate" for none; one value when all are
    equal, which keeps GpFlash's single-variance path; otherwise each one. name is the argument's, for the errors."""
    if sig2_tensor is None:
        return "estimate"
    # The cast below would drop an imaginary part.
    if sig2_tensor.is_complex():
        raise TypeError(f"{name} must be real; got {sig2_tensor.dtype}.")
    sig2_vec = sig2_tensor.detach().cpu().numpy().astype(np.float64).ravel()
    if np.any(sig2_vec < 0.0):
        raise ValueError(f"{name} must be non-negative: it holds known noise variances.")
    if np.all(sig2_vec == sig2_vec[0]):
        return float(sig2_vec[0])
    return sig2_vec


def is_noise_var_estimated(noise_var_request: NoiseVarRequest) -> bool:
    """Whether the request asks the fit to estimate the noise variance, which only the string does."""
    return isinstance(noise_var_request, str)


def make_train_data(
    X_train_mat: Tensor,
    f_val_train_vec: Tensor,
    sig2_f_val_request: NoiseVarRequest,
    f_grad_train_mat: Tensor | None = None,
    sig2_f_grad_request: NoiseVarRequest = 0.0,
    idx_train_w_der_vec: NDArray[np.int64] | None = None,
    idx_dim_w_der_vec: NDArray[np.int64] | None = None,
) -> _core.TrainingData:
    """GpFlash's TrainingData from (n_train, n_dim) points, one per row, their (n_train) values, and the noise variance
    request; and, unless None, the (n_train_w_der, n_der) gradients with theirs, at the points and in the inputs
    listed, or the first ones without a list."""
    train_data = _core.TrainingData()
    train_data.X_ntrain_ndim_mat = X_train_mat.detach().cpu().numpy()
    train_data.f_val_train_vec = f_val_train_vec.detach().cpu().numpy()
    train_data.sig2_f_val = sig2_f_val_request
    if f_grad_train_mat is not None:
        if idx_train_w_der_vec is None:
            train_data.n_train_w_der = f_grad_train_mat.shape[0]
        else:
            train_data.idx_train_w_der_vec = idx_train_w_der_vec
        if idx_dim_w_der_vec is None:
            train_data.n_der = f_grad_train_mat.shape[1]
        else:
            train_data.idx_dim_w_der_vec = idx_dim_w_der_vec
        train_data.f_grad_train_ntrainwder_nder_mat = f_grad_train_mat.detach().cpu().numpy()
        train_data.sig2_f_grad = sig2_f_grad_request
    return train_data
