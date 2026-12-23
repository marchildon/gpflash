"""Fit the same few points twice, from their values alone and with their gradients, and compare the predictions."""

import numpy as np

import gpflash


def eval_target(X_mat):
    return np.sin(5 * X_mat[:, 0]) * np.cos(3 * X_mat[:, 1])


def eval_target_grad(X_mat):
    """One gradient per row."""
    angle_0_vec, angle_1_vec = 5 * X_mat[:, 0], 3 * X_mat[:, 1]
    return np.column_stack(
        (5 * np.cos(angle_0_vec) * np.cos(angle_1_vec), -3 * np.sin(angle_0_vec) * np.sin(angle_1_vec))
    )


rng = np.random.default_rng(1)
X_train_mat = rng.random((15, 2))
X_post_mat = rng.random((500, 2))
f_val_train_vec = eval_target(X_train_mat)

gp_from_values = gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec)
gp_with_grads = gpflash.GaussianProcess().fit(
    X_train_mat, f_val_train_vec, f_grad_train_mat=eval_target_grad(X_train_mat)
)

for name, gp in (("15 values", gp_from_values), ("15 values and 15 gradients", gp_with_grads)):
    error_vec = gp.predict(X_post_mat, return_var=False).mean_post_vec - eval_target(X_post_mat)
    print(f"RMSE from {name}: {np.sqrt(np.mean(error_vec**2)):.4f}")
