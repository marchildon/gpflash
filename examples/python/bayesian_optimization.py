"""Minimize a function in few evaluations: each new point has the largest expected improvement under the model.

To show the idea, the point is the best of many random ones. For real use, gpflash.botorch and gpflash.sklearn plug
GpFlash into BoTorch, Ax and scikit-optimize.
"""

import math

import numpy as np

import gpflash


def eval_branin(X_mat):
    """The Branin function on the unit square; its minimum is 0.397887."""
    x_0_vec, x_1_vec = 15 * X_mat[:, 0] - 5, 15 * X_mat[:, 1]
    return (
        (x_1_vec - 5.1 / (4 * np.pi**2) * x_0_vec**2 + 5 / np.pi * x_0_vec - 6) ** 2
        + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x_0_vec)
        + 10
    )


def calc_expected_improvement(mean_vec, var_vec, f_best):
    stddev_vec = np.sqrt(np.maximum(var_vec, 1e-18))
    z_vec = (f_best - mean_vec) / stddev_vec
    cdf_vec = np.array([0.5 * math.erfc(-z / math.sqrt(2)) for z in z_vec])
    pdf_vec = np.exp(-0.5 * z_vec**2) / math.sqrt(2 * math.pi)
    return stddev_vec * (z_vec * cdf_vec + pdf_vec)


rng = np.random.default_rng(0)
X_mat = rng.random((8, 2))
f_vec = eval_branin(X_mat)

for i_iter in range(20):
    gp = gpflash.GaussianProcess().fit(X_mat, f_vec)
    X_candidate_mat = rng.random((5000, 2))
    prediction = gp.predict(X_candidate_mat)
    improvement_vec = calc_expected_improvement(prediction.mean_post_vec, prediction.var_post_vec, f_vec.min())
    X_new_mat = X_candidate_mat[[np.argmax(improvement_vec)]]
    X_mat = np.vstack((X_mat, X_new_mat))
    f_vec = np.append(f_vec, eval_branin(X_new_mat))
    if i_iter % 5 == 4:
        print(f"{len(f_vec)} evaluations: best value {f_vec.min():.4f}")

print("true minimum: 0.3979")
