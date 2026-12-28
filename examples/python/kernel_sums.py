"""Choose a kernel's structure: a sum of kernels on pairs of inputs against one kernel on all of them."""

import numpy as np

import gpflash
from gpflash import KernelSpec

rng = np.random.default_rng(0)


def target(X_mat):
    """A sum of functions of two inputs each."""
    return np.sin(3 * X_mat[:, 0] * X_mat[:, 1]) + np.cos(4 * X_mat[:, 2] - 2 * X_mat[:, 3])


X_train_mat, X_test_mat = rng.random((60, 4)), rng.random((500, 4))
f_val_train_vec, f_val_test_vec = target(X_train_mat), target(X_test_mat)

kernel_spec_list = [
    KernelSpec("matern_5_2"),
    KernelSpec("matern_5_2", dims=[0, 1]) + KernelSpec("matern_5_2", dims=[2, 3]),  # as the target
    KernelSpec("matern_5_2", dims=[0, 2]) + KernelSpec("matern_5_2", dims=[1, 3]),  # the wrong pairs
]
for kernel_spec in kernel_spec_list:
    gp = gpflash.GaussianProcess(kernel_spec=kernel_spec).fit(X_train_mat, f_val_train_vec, sig2_f_val="estimate")
    error_vec = gp.predict(X_test_mat, return_var=False).mean_post_vec - f_val_test_vec
    rel_error = np.sqrt(np.mean(error_vec**2)) / f_val_test_vec.std()
    # The MLL needs no test data: the structure with the highest one is the one to keep.
    print(f"{gp.kernel_name():45s} MLL {gp.mll():7.1f}   error / standard deviation {rel_error:.3f}")
