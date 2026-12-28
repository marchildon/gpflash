"""Fit a Gaussian process to noisy samples of a function, estimating the noise, and predict at new points."""

import numpy as np

import gpflash


def eval_target(X_mat):
    """The function to learn, at one point per row."""
    return np.sin(3 * X_mat[:, 0]) + X_mat[:, 1] ** 2


noise_stddev = 0.05
rng = np.random.default_rng(0)
X_train_mat = rng.random((80, 2))
f_val_train_vec = eval_target(X_train_mat) + noise_stddev * rng.standard_normal(80)

# The Matern 5/2 kernel and a constant mean, unless OptzOptions says otherwise. sig2_f_val="estimate" estimates the
# noise.
gp = gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, sig2_f_val="estimate")

X_post_mat = rng.random((200, 2))
prediction = gp.predict(X_post_mat)
error_vec = prediction.mean_post_vec - eval_target(X_post_mat)
stddev_vec = np.sqrt(prediction.var_post_vec)

print(f"noise standard deviation: {np.sqrt(gp.hp_val_struct().hp_sig2_f_val):.3f} estimated, {noise_stddev} true")
print(f"prediction error (RMSE): {np.sqrt(np.mean(error_vec**2)):.4f}")
print(f"predictions within two standard deviations: {np.mean(np.abs(error_vec) <= 2 * stddev_vec):.0%}")
