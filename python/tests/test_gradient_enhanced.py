"""A gradient-enhanced model through GaussianProcess, in the row convention, tested on properties of the model.

The small case has unequal dimensions and values in every entry of the gradients, so a transposition at the boundary
cannot pass.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import gpflash

X_TRAIN_MAT = np.array([[-0.5, 0.25], [0.3, -0.7], [0.8, 0.6]])
F_VAL_TRAIN_VEC = np.array([1.2, -0.4, 0.9])
F_GRAD_TRAIN_MAT = np.array([[0.5, -0.3], [-1.1, 0.7], [0.2, 1.4]])
SIG2_F_VAL = 1e-2
SIG2_F_GRAD = 3e-2
X_POST_MAT = np.array([[0.1, -0.2]])
SIG2_F_GRAD_FIT = 2.5e-3  # the noise variance on the gradients in make_fit_data

CONVERGED_STOP_REASONS = (gpflash.OptzStopReason.ToleranceMet, gpflash.OptzStopReason.RoundoffLimited)
KERNEL_NAMES = ("sq_exp", "matern_5_2", "rat_quad", "periodic")
FD_STEP = 1e-4
TOL_FD = 1e-6
# A noise-free posterior misses its data only by what the nugget adds, near 1e-9 here.
TOL_TRAINING_POINT = 1e-7


def make_gp(kernel_name: str = "matern_5_2") -> gpflash.GaussianProcess:
    optz_opts = gpflash.OptzOptions()
    optz_opts.model_options.kernel_spec = kernel_name
    optz_opts.model_options.cond_max = 1e10
    return gpflash.GaussianProcess(optz_opts)


def make_hp_val_struct(kernel_name: str = "matern_5_2") -> gpflash.HpVal:
    hp_val_struct = gpflash.HpVal()
    if kernel_name == "rat_quad":
        hp_val_struct.hp_kern_extra_vec = [1.7]
    hp_val_struct.hp_gamma_vec = [1.5, 0.8]
    if kernel_name == "periodic":  # inverse periods, longer than the points' spread
        hp_val_struct.hp_gamma_vec = [0.3, 0.2]
        hp_val_struct.hp_kern_extra_vec = [1.5, 1.2]
    hp_val_struct.hp_sig2_k = 2.0
    return hp_val_struct


def make_fit_data(n_train: int = 15) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    X_train_mat = rng.random((n_train, 2))
    f_val_train_vec = np.sin(3 * X_train_mat[:, 0]) + X_train_mat[:, 1] ** 2
    f_grad_train_mat = np.column_stack((3 * np.cos(3 * X_train_mat[:, 0]), 2 * X_train_mat[:, 1]))
    return X_train_mat, f_val_train_vec, f_grad_train_mat + np.sqrt(SIG2_F_GRAD_FIT) * rng.standard_normal((n_train, 2))


def calc_central_difference(val_at: Callable[[float], float], val: float) -> float:
    step = FD_STEP * val
    return (val_at(val + step) - val_at(val - step)) / (2.0 * step)


@pytest.mark.parametrize("kernel_name", KERNEL_NAMES)
def test_mll_gradient_against_differences(kernel_name: str) -> None:
    gp = make_gp(kernel_name)

    def calc_mll(
        hp_gamma_vec: list[float],
        hp_sig2_k: float = 2.0,
        sig2_f_val: float = SIG2_F_VAL,
        sig2_f_grad: float = SIG2_F_GRAD,
    ) -> float:
        hp_val_struct = make_hp_val_struct(kernel_name)
        hp_val_struct.hp_gamma_vec = hp_gamma_vec
        hp_val_struct.hp_sig2_k = hp_sig2_k
        return gp.eval_mll(
            X_TRAIN_MAT,
            F_VAL_TRAIN_VEC,
            hp_val_struct,
            sig2_f_val=sig2_f_val,
            f_grad_train_mat=F_GRAD_TRAIN_MAT,
            sig2_f_grad=sig2_f_grad,
        ).mll

    mll_hp_grad = gp.eval_mll(
        X_TRAIN_MAT,
        F_VAL_TRAIN_VEC,
        make_hp_val_struct(kernel_name),
        return_mll_grad=True,
        sig2_f_val=SIG2_F_VAL,
        f_grad_train_mat=F_GRAD_TRAIN_MAT,
        sig2_f_grad=SIG2_F_GRAD,
    ).mll_hp_grad_struct
    d_mll_d_hp_gamma_vec = np.ravel(mll_hp_grad.d_mll_d_hp_gamma_vec)
    gamma_0, gamma_1 = np.ravel(make_hp_val_struct(kernel_name).hp_gamma_vec)
    assert d_mll_d_hp_gamma_vec[0] == pytest.approx(
        calc_central_difference(lambda gamma: calc_mll([gamma, gamma_1]), gamma_0), abs=TOL_FD
    )
    assert d_mll_d_hp_gamma_vec[1] == pytest.approx(
        calc_central_difference(lambda gamma: calc_mll([gamma_0, gamma]), gamma_1), abs=TOL_FD
    )
    assert mll_hp_grad.d_mll_d_hp_sig2_k == pytest.approx(
        calc_central_difference(lambda val: calc_mll([gamma_0, gamma_1], hp_sig2_k=val), 2.0), abs=TOL_FD
    )
    assert mll_hp_grad.d_mll_d_hp_sig2_f_val == pytest.approx(
        calc_central_difference(lambda val: calc_mll([gamma_0, gamma_1], sig2_f_val=val), SIG2_F_VAL), abs=TOL_FD
    )
    assert mll_hp_grad.d_mll_d_hp_sig2_f_grad == pytest.approx(
        calc_central_difference(lambda val: calc_mll([gamma_0, gamma_1], sig2_f_grad=val), SIG2_F_GRAD), abs=TOL_FD
    )


@pytest.mark.parametrize("kernel_name", KERNEL_NAMES)
def test_mll_does_not_depend_on_the_order_of_the_points(kernel_name: str) -> None:
    def calc_mll(point_order: list[int]) -> float:
        return (
            make_gp(kernel_name)
            .eval_mll(
                X_TRAIN_MAT[point_order],
                F_VAL_TRAIN_VEC[point_order],
                make_hp_val_struct(kernel_name),
                sig2_f_val=SIG2_F_VAL,
                f_grad_train_mat=F_GRAD_TRAIN_MAT[point_order],
                sig2_f_grad=SIG2_F_GRAD,
            )
            .mll
        )

    assert calc_mll([2, 0, 1]) == pytest.approx(calc_mll([0, 1, 2]), rel=1e-12)


@pytest.mark.parametrize("kernel_name", KERNEL_NAMES)
def test_noise_free_posterior_reproduces_the_data(kernel_name: str) -> None:
    gp = make_gp(kernel_name).make_posterior(
        X_TRAIN_MAT, F_VAL_TRAIN_VEC, make_hp_val_struct(kernel_name), f_grad_train_mat=F_GRAD_TRAIN_MAT
    )
    prediction = gp.predict(X_TRAIN_MAT, return_mean_grad=True)
    assert prediction.d_mean_post_d_x_post_mat.shape == F_GRAD_TRAIN_MAT.shape  # one gradient per row
    assert prediction.mean_post_vec == pytest.approx(F_VAL_TRAIN_VEC, abs=TOL_TRAINING_POINT)
    assert prediction.d_mean_post_d_x_post_mat == pytest.approx(F_GRAD_TRAIN_MAT, abs=TOL_TRAINING_POINT)
    assert prediction.var_post_vec == pytest.approx(np.zeros(3), abs=TOL_TRAINING_POINT)


@pytest.mark.parametrize("kernel_name", KERNEL_NAMES)
def test_mean_alone_matches_the_mean_beside_the_variance(kernel_name: str) -> None:
    # The mean alone takes a path that forms no cross-covariance, so the two are compared to rounding.
    gp = make_gp(kernel_name).make_posterior(
        X_TRAIN_MAT, F_VAL_TRAIN_VEC, make_hp_val_struct(kernel_name), f_grad_train_mat=F_GRAD_TRAIN_MAT
    )
    X_post_mat = np.random.default_rng(5).random((200, 2))
    full = gp.predict(X_post_mat)
    mean_only = gp.predict(X_post_mat, return_var=False)
    assert mean_only.var_post_vec is None
    np.testing.assert_allclose(
        mean_only.mean_post_vec, full.mean_post_vec, rtol=0.0, atol=1e-11 * np.abs(full.mean_post_vec).max()
    )


def test_posterior_weights_rebuild_the_mean() -> None:
    # Each point owns three rows of the weights v: its value, then its gradient in the units of x. With the squared
    # exponential, the mean is beta + hp_sig2_k sum_i k_i (v_i0 + sum_d gamma_d^2 (x - x_i)_d v_id), so this pins the
    # row order and the units. The sum has 9 terms, so it rounds like the mean itself.
    hp_val_struct = make_hp_val_struct()
    gp = make_gp("sq_exp").make_posterior(
        X_TRAIN_MAT,
        F_VAL_TRAIN_VEC,
        hp_val_struct,
        sig2_f_val=SIG2_F_VAL,
        f_grad_train_mat=F_GRAD_TRAIN_MAT,
        sig2_f_grad=SIG2_F_GRAD,
    )
    posterior = gp.posterior()
    weight_mat = posterior.lin_sol_sigma_residual_vec().reshape(X_TRAIN_MAT.shape[0], 3)
    gamma_sq_vec = np.asarray(hp_val_struct.hp_gamma_vec) ** 2
    X_post_mat = np.random.default_rng(6).random((20, 2))
    r_tensor = X_post_mat[:, None, :] - X_TRAIN_MAT[None, :, :]  # (n_post, n_train, n_dim)
    k_mat = np.exp(-0.5 * np.sum(gamma_sq_vec * r_tensor**2, axis=2))
    weighted_mat = weight_mat[None, :, 0] + np.sum(gamma_sq_vec * r_tensor * weight_mat[None, :, 1:], axis=2)
    mean_vec = posterior.hp_beta_vec()[0] + posterior.hp_sig2_k() * np.sum(k_mat * weighted_mat, axis=1)
    mean_post_vec = gp.predict(X_post_mat, return_var=False).mean_post_vec
    np.testing.assert_allclose(mean_post_vec, mean_vec, rtol=0.0, atol=1e-13 * np.abs(mean_post_vec).max())


@pytest.mark.parametrize("kernel_name", KERNEL_NAMES)
def test_posterior_gradients_against_differences(kernel_name: str) -> None:
    gp = make_gp(kernel_name).make_posterior(
        X_TRAIN_MAT,
        F_VAL_TRAIN_VEC,
        make_hp_val_struct(kernel_name),
        sig2_f_val=SIG2_F_VAL,
        f_grad_train_mat=F_GRAD_TRAIN_MAT,
        sig2_f_grad=SIG2_F_GRAD,
    )
    prediction = gp.predict(X_POST_MAT, return_mean_grad=True, return_var_grad=True)
    for i_dim in range(2):
        x_step_mat = np.zeros((1, 2))
        x_step_mat[0, i_dim] = FD_STEP
        plus = gp.predict(X_POST_MAT + x_step_mat)
        minus = gp.predict(X_POST_MAT - x_step_mat)
        assert prediction.d_mean_post_d_x_post_mat[0, i_dim] == pytest.approx(
            (plus.mean_post_vec[0] - minus.mean_post_vec[0]) / (2.0 * FD_STEP), abs=TOL_FD
        )
        assert prediction.d_var_post_d_x_post_mat[0, i_dim] == pytest.approx(
            (plus.var_post_vec[0] - minus.var_post_vec[0]) / (2.0 * FD_STEP), abs=TOL_FD
        )


def test_fit_reports_the_gradient_noise() -> None:
    X_train_mat, f_val_train_vec, f_grad_train_mat = make_fit_data()
    sig2_f_val = 1e-6
    gp = make_gp().fit(
        X_train_mat, f_val_train_vec, sig2_f_val=sig2_f_val, f_grad_train_mat=f_grad_train_mat, sig2_f_grad="estimate"
    )
    mll_optz_result = gp.mll_optz_result()
    hp_val_struct = gp.hp_val_struct()
    assert "hp_sig2_f_grad" in gp.to_summary_string()
    assert mll_optz_result.build_best_local_optz_result().stop_reason in CONVERGED_STOP_REASONS
    assert not mll_optz_result.calc_hp_at_bound_struct().hp_sig2_f_grad_at_bound
    # The stopping test, an MLL change of 1e-10 relative to it, leaves a small projected gradient.
    assert mll_optz_result.optimality < 1e-2

    # At an optimum the MLL is no lower than at the noise variance the gradient data carries, to the stopping accuracy.
    hp_true_struct = gpflash.HpVal(hp_val_struct)
    hp_true_struct.hp_sig2_f_grad = SIG2_F_GRAD_FIT
    mll_at_true_val = gp.eval_mll(
        X_train_mat,
        f_val_train_vec,
        hp_true_struct,
        sig2_f_val=sig2_f_val,
        f_grad_train_mat=f_grad_train_mat,
        sig2_f_grad="estimate",
    ).mll
    assert gp.mll() >= mll_at_true_val - 1e-8 * abs(mll_at_true_val)
    # An estimate from 30 noisy entries, so it is near the true value rather than at it.
    assert 0.1 * SIG2_F_GRAD_FIT < hp_val_struct.hp_sig2_f_grad < 10.0 * SIG2_F_GRAD_FIT

    # A query inside the training points' unit square, against the target function there, within the posterior's spread.
    prediction = gp.predict(np.array([[0.4, 0.6]]))
    assert prediction.mean_post_vec[0] == pytest.approx(
        np.sin(1.2) + 0.36, abs=4.0 * np.sqrt(prediction.var_post_vec[0])
    )


def test_estimated_noise_survives_make_posterior() -> None:
    hp_val_struct = make_hp_val_struct()
    hp_val_struct.hp_sig2_f_grad = 0.05
    gp = make_gp().make_posterior(
        X_TRAIN_MAT,
        F_VAL_TRAIN_VEC,
        hp_val_struct,
        sig2_f_val=SIG2_F_VAL,
        f_grad_train_mat=F_GRAD_TRAIN_MAT,
        sig2_f_grad="estimate",
    )
    assert gp.hp_val_struct().hp_sig2_f_grad == 0.05
    assert gp.posterior().post_model_info().sig2_f_grad == 0.05


def test_omitting_the_gradients_is_gradient_free() -> None:
    gp = make_gp()
    grad_free_mll = gp.eval_mll(X_TRAIN_MAT, F_VAL_TRAIN_VEC, make_hp_val_struct(), sig2_f_val=SIG2_F_VAL).mll
    train_data = gpflash.TrainingData()
    train_data.X_ntrain_ndim_mat = X_TRAIN_MAT
    train_data.f_val_train_vec = F_VAL_TRAIN_VEC
    train_data.sig2_f_val = SIG2_F_VAL
    # Two factorizations of one small, well-conditioned Sigma, which some BLAS builds repeat only to rounding.
    model_opts = gp.optz_opts().model_options
    assert grad_free_mll == pytest.approx(gpflash.eval_mll(train_data, make_hp_val_struct(), model_opts).mll, rel=1e-12)
    assert repr(train_data) == f"TrainingData(n_dim=2, n_train=3, sig2_f_val={SIG2_F_VAL})"


def test_cache_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "gradient_enhanced.h5"
    gp = make_gp().make_posterior(
        X_TRAIN_MAT,
        F_VAL_TRAIN_VEC,
        make_hp_val_struct(),
        sig2_f_val=SIG2_F_VAL,
        f_grad_train_mat=F_GRAD_TRAIN_MAT,
        sig2_f_grad=SIG2_F_GRAD,
    )
    gp.save_precompute(path)
    assert gpflash.peek_info(str(path)).has_f_grad
    assert gpflash.peek_info(str(path)).post_model_info.sig2_f_grad == SIG2_F_GRAD

    gp_loaded = gpflash.GaussianProcess.load_posterior(path)
    assert gp_loaded.predict(X_POST_MAT).mean_post_vec[0] == gp.predict(X_POST_MAT).mean_post_vec[0]

    gp_verified = make_gp().load_posterior_verified(
        path,
        X_TRAIN_MAT,
        F_VAL_TRAIN_VEC,
        make_hp_val_struct(),
        sig2_f_val=SIG2_F_VAL,
        f_grad_train_mat=F_GRAD_TRAIN_MAT,
        sig2_f_grad=SIG2_F_GRAD,
    )
    assert gp_verified.mll() == gp.mll()

    with pytest.raises(gpflash.InvalidInputError):
        make_gp().load_posterior_verified(
            path,
            X_TRAIN_MAT,
            F_VAL_TRAIN_VEC,
            make_hp_val_struct(),
            sig2_f_val=SIG2_F_VAL,
            f_grad_train_mat=F_GRAD_TRAIN_MAT + 1e-3,
            sig2_f_grad=SIG2_F_GRAD,
        )


@pytest.mark.parametrize(
    ("f_grad_train_mat", "sig2_f_grad"),
    [
        (F_GRAD_TRAIN_MAT[0], 0.0),  # 1-D
        (np.full_like(F_GRAD_TRAIN_MAT, np.nan), 0.0),
        (F_GRAD_TRAIN_MAT, float("nan")),
        (None, 1e-3),  # a noise variance on no gradient data
        (F_GRAD_TRAIN_MAT, np.full(3, 1e-3)),  # one noise variance per input, of which there are 2
        (F_GRAD_TRAIN_MAT, np.full((1, 2), 1e-3)),
        (F_GRAD_TRAIN_MAT, np.array([1e-3, -1e-3])),  # estimating one per input is not supported
        (None, np.full(2, 1e-3)),
    ],
)
def test_bad_inputs_are_refused(f_grad_train_mat: np.ndarray | None, sig2_f_grad: float | np.ndarray) -> None:
    with pytest.raises(gpflash.InvalidInputError):
        make_gp().eval_mll(
            X_TRAIN_MAT,
            F_VAL_TRAIN_VEC,
            make_hp_val_struct(),
            f_grad_train_mat=f_grad_train_mat,
            sig2_f_grad=sig2_f_grad,
        )


def test_shape_error_is_in_the_row_convention() -> None:
    with pytest.raises(gpflash.InvalidInputError, match=r"f_grad_train_mat must be \(n_train, n_dim\)"):
        make_gp().eval_mll(X_TRAIN_MAT, F_VAL_TRAIN_VEC, make_hp_val_struct(), f_grad_train_mat=F_GRAD_TRAIN_MAT.T)


def test_unsupported_kernel_is_refused() -> None:
    with pytest.raises(gpflash.NotImplementedFeatureError):
        make_gp("matern_3_2").eval_mll(
            X_TRAIN_MAT, F_VAL_TRAIN_VEC, make_hp_val_struct(), f_grad_train_mat=F_GRAD_TRAIN_MAT
        )


@pytest.mark.parametrize("is_even_symmetry", [True, False])
@pytest.mark.parametrize("kernel_name", KERNEL_NAMES)
def test_symmetry_model_mirrors_the_posterior(kernel_name: str, is_even_symmetry: bool) -> None:
    mirror_sign_vec = np.array([-1.0, 1.0])
    parity_sign = 1.0 if is_even_symmetry else -1.0
    optz_opts = gpflash.OptzOptions()
    model_opts = optz_opts.model_options
    model_opts.kernel_spec = kernel_name
    model_opts.symmetry_spec.mirror_sign_vec = mirror_sign_vec
    model_opts.symmetry_spec.is_even_symmetry = is_even_symmetry
    model_opts.has_mean_model_constant = is_even_symmetry
    # A point and another's mirror image can be close, so shorter length scales keep K well conditioned and the nugget's
    # share of the error small.
    hp_val_struct = make_hp_val_struct(kernel_name)
    hp_val_struct.hp_gamma_vec = 3.0 * np.ravel(hp_val_struct.hp_gamma_vec)
    gp = gpflash.GaussianProcess(optz_opts).make_posterior(
        X_TRAIN_MAT, F_VAL_TRAIN_VEC, hp_val_struct, f_grad_train_mat=F_GRAD_TRAIN_MAT
    )
    # The data at the training points' mirror images, which the model never saw.
    prediction = gp.predict(X_TRAIN_MAT * mirror_sign_vec, return_mean_grad=True)
    assert prediction.mean_post_vec == pytest.approx(parity_sign * F_VAL_TRAIN_VEC, abs=TOL_TRAINING_POINT)
    assert prediction.d_mean_post_d_x_post_mat == pytest.approx(
        parity_sign * F_GRAD_TRAIN_MAT * mirror_sign_vec, abs=TOL_TRAINING_POINT
    )


# Which derivatives are given, as (n_train_w_der, n_der); None means all of them.
PARTIAL_COUNTS = [(2, None), (None, 1), (2, 1)]


@pytest.mark.parametrize(("n_train_w_der", "n_der"), PARTIAL_COUNTS)
def test_partial_gradients_reproduce_the_data(n_train_w_der: int | None, n_der: int | None) -> None:
    f_grad_train_mat = F_GRAD_TRAIN_MAT[:n_train_w_der, :n_der]
    gp = make_gp().make_posterior(
        X_TRAIN_MAT,
        F_VAL_TRAIN_VEC,
        make_hp_val_struct(),
        f_grad_train_mat=f_grad_train_mat,
        n_train_w_der=n_train_w_der,
        n_der=n_der,
    )
    prediction = gp.predict(X_TRAIN_MAT, return_mean_grad=True)
    d_mean_mat = prediction.d_mean_post_d_x_post_mat
    assert d_mean_mat.shape == X_TRAIN_MAT.shape  # every input, with or without derivatives
    assert prediction.mean_post_vec == pytest.approx(F_VAL_TRAIN_VEC, abs=TOL_TRAINING_POINT)
    assert d_mean_mat[:n_train_w_der, :n_der] == pytest.approx(f_grad_train_mat, abs=TOL_TRAINING_POINT)


def test_largest_counts_mean_every_derivative() -> None:
    def calc_mll(n_train_w_der: int | None, n_der: int | None) -> float:
        return (
            make_gp()
            .eval_mll(
                X_TRAIN_MAT,
                F_VAL_TRAIN_VEC,
                make_hp_val_struct(),
                sig2_f_val=SIG2_F_VAL,
                f_grad_train_mat=F_GRAD_TRAIN_MAT,
                sig2_f_grad=SIG2_F_GRAD,
                n_train_w_der=n_train_w_der,
                n_der=n_der,
            )
            .mll
        )

    assert calc_mll(3, 2) == pytest.approx(calc_mll(None, None), rel=1e-12)


def test_noise_per_input_matches_one_value() -> None:
    def calc_mll(sig2_f_grad: float | np.ndarray) -> float:
        return (
            make_gp()
            .eval_mll(
                X_TRAIN_MAT,
                F_VAL_TRAIN_VEC,
                make_hp_val_struct(),
                sig2_f_val=SIG2_F_VAL,
                f_grad_train_mat=F_GRAD_TRAIN_MAT,
                sig2_f_grad=sig2_f_grad,
            )
            .mll
        )

    assert calc_mll(np.full(2, SIG2_F_GRAD)) == pytest.approx(calc_mll(SIG2_F_GRAD), rel=1e-12)
    assert abs(calc_mll(np.array([SIG2_F_GRAD, 0.3])) - calc_mll(SIG2_F_GRAD)) > 1e-3


def test_fit_takes_partial_gradients() -> None:
    X_train_mat, f_val_train_vec, f_grad_train_mat = make_fit_data()
    gp = make_gp().fit(
        X_train_mat,
        f_val_train_vec,
        sig2_f_val=1e-6,
        f_grad_train_mat=f_grad_train_mat[:8, :1],
        sig2_f_grad=np.array([SIG2_F_GRAD_FIT]),
        n_train_w_der=8,
        n_der=1,
    )
    assert gp.mll_optz_result().build_best_local_optz_result().stop_reason in CONVERGED_STOP_REASONS
    assert gp.posterior().lin_sol_sigma_residual_vec().size == 15 + 8
    assert gp.hp_val_struct().hp_sig2_f_grad < 0.0  # known noise, so nothing was estimated


@pytest.mark.parametrize(("n_train_w_der", "n_der"), PARTIAL_COUNTS)
def test_partial_cache_round_trip(tmp_path: Path, n_train_w_der: int | None, n_der: int | None) -> None:
    path = tmp_path / "partial.h5"
    f_grad_train_mat = F_GRAD_TRAIN_MAT[:n_train_w_der, :n_der]
    n_train, n_dim = f_grad_train_mat.shape
    sig2_f_grad_vec = np.array([0.03, 0.05])[:n_dim]

    def load_verified(n_train_w_der: int | None, n_der: int | None) -> gpflash.GaussianProcess:
        return make_gp().load_posterior_verified(
            path,
            X_TRAIN_MAT,
            F_VAL_TRAIN_VEC,
            make_hp_val_struct(),
            f_grad_train_mat=f_grad_train_mat,
            sig2_f_grad=sig2_f_grad_vec,
            n_train_w_der=n_train_w_der,
            n_der=n_der,
        )

    gp = make_gp().make_posterior(
        X_TRAIN_MAT,
        F_VAL_TRAIN_VEC,
        make_hp_val_struct(),
        f_grad_train_mat=f_grad_train_mat,
        sig2_f_grad=sig2_f_grad_vec,
        n_train_w_der=n_train_w_der,
        n_der=n_der,
    )
    gp.save_precompute(path)
    cache_info = gpflash.peek_info(str(path))
    assert (cache_info.n_train_w_der, cache_info.n_der) == (n_train, n_dim)
    assert cache_info.has_sig2_f_grad_vec
    assert np.array_equal(cache_info.post_model_info.sig2_f_grad_vec, sig2_f_grad_vec)
    mean_post_vec = gp.predict(X_POST_MAT).mean_post_vec
    assert np.array_equal(load_verified(n_train_w_der, n_der).predict(X_POST_MAT).mean_post_vec, mean_post_vec)
    assert np.array_equal(load_verified(n_train, n_dim).predict(X_POST_MAT).mean_post_vec, mean_post_vec)


@pytest.mark.parametrize(
    ("f_grad_train_mat", "n_train_w_der", "n_der"),
    [
        (F_GRAD_TRAIN_MAT[:2], None, None),  # the count must be set
        (F_GRAD_TRAIN_MAT, 2, None),
        (F_GRAD_TRAIN_MAT[:, :1], None, 2),
        (F_GRAD_TRAIN_MAT, 0, None),  # a computed 0 must not mean all
        (F_GRAD_TRAIN_MAT, None, 0),
        (F_GRAD_TRAIN_MAT, 4, None),
        (F_GRAD_TRAIN_MAT, None, -1),
        (None, 2, None),  # counts without gradient data
        (None, None, 1),
    ],
)
def test_bad_counts_are_refused(
    f_grad_train_mat: np.ndarray | None, n_train_w_der: int | None, n_der: int | None
) -> None:
    with pytest.raises(gpflash.InvalidInputError):
        make_gp().eval_mll(
            X_TRAIN_MAT,
            F_VAL_TRAIN_VEC,
            make_hp_val_struct(),
            f_grad_train_mat=f_grad_train_mat,
            n_train_w_der=n_train_w_der,
            n_der=n_der,
        )


# The derivatives in the second input and then the first, at the third point and then the first.
LISTED_KWARGS = {
    "f_grad_train_mat": F_GRAD_TRAIN_MAT[np.ix_([2, 0], [1, 0])],
    "idx_train_w_der_vec": [2, 0],
    "idx_dim_w_der_vec": np.array([1, 0]),
}


def test_listed_gradients_reproduce_the_data(tmp_path: Path) -> None:
    """The points and inputs, and all that comes back, stay in the user's order."""
    gp = make_gp().make_posterior(X_TRAIN_MAT, F_VAL_TRAIN_VEC, make_hp_val_struct(), **LISTED_KWARGS)
    prediction = gp.predict(X_TRAIN_MAT, return_mean_grad=True)
    assert prediction.mean_post_vec == pytest.approx(F_VAL_TRAIN_VEC, abs=TOL_TRAINING_POINT)
    assert prediction.d_mean_post_d_x_post_mat[[0, 2]] == pytest.approx(
        F_GRAD_TRAIN_MAT[[0, 2]], abs=TOL_TRAINING_POINT
    )

    cache_path = tmp_path / "listed.h5"
    gp.save_precompute(cache_path)
    cache_info = gpflash.peek_info(str(cache_path))
    assert cache_info.has_idx_train_w_der_vec and cache_info.has_idx_dim_w_der_vec
    loaded_gp = make_gp().load_posterior_verified(
        cache_path, X_TRAIN_MAT, F_VAL_TRAIN_VEC, make_hp_val_struct(), **LISTED_KWARGS
    )
    assert np.array_equal(loaded_gp.predict(X_TRAIN_MAT).mean_post_vec, prediction.mean_post_vec)


def test_lists_match_reordered_data() -> None:
    """Listing the second input at every other point fits what the same data in a derivatives-first order does."""
    X_train_mat, f_val_train_vec, f_grad_train_mat = make_fit_data()
    idx_train_w_der_vec, idx_dim_w_der_vec = np.arange(1, len(X_train_mat), 2), [1]
    known_grad_mat = f_grad_train_mat[np.ix_(idx_train_w_der_vec, idx_dim_w_der_vec)]
    sig2_kwargs = {"sig2_f_val": 1e-6, "sig2_f_grad": [SIG2_F_GRAD_FIT]}
    listed_gp = make_gp().fit(
        X_train_mat,
        f_val_train_vec,
        f_grad_train_mat=known_grad_mat,
        idx_train_w_der_vec=idx_train_w_der_vec,
        idx_dim_w_der_vec=idx_dim_w_der_vec,
        **sig2_kwargs,
    )
    idx_train_vec = np.concatenate((idx_train_w_der_vec, np.arange(0, len(X_train_mat), 2)))
    ordered_gp = make_gp().fit(
        X_train_mat[idx_train_vec][:, ::-1],
        f_val_train_vec[idx_train_vec],
        f_grad_train_mat=known_grad_mat,
        n_train_w_der=len(idx_train_w_der_vec),
        n_der=1,
        **sig2_kwargs,
    )
    assert listed_gp.mll() == pytest.approx(ordered_gp.mll(), rel=1e-8)
    assert listed_gp.hp_val_struct().hp_gamma_vec == pytest.approx(
        ordered_gp.hp_val_struct().hp_gamma_vec[::-1], rel=1e-3
    )
    # At one set of hyperparameters: the points left out come back in the order given.
    loo_residual_vec = listed_gp.calc_leave_one_out().residual_vec
    ordered_loo_residual_vec = ordered_gp.calc_leave_one_out().residual_vec
    assert loo_residual_vec[idx_train_vec] == pytest.approx(ordered_loo_residual_vec, abs=1e-5)


@pytest.mark.parametrize(
    ("changed_kwargs", "error_type", "message"),
    [
        ({"idx_train_w_der_vec": [2, 3]}, ValueError, "idx_train_w_der_vec"),  # no point 3
        ({"idx_train_w_der_vec": [2, 2]}, ValueError, "idx_train_w_der_vec"),
        ({"idx_train_w_der_vec": [2, -1]}, ValueError, "idx_train_w_der_vec"),
        ({"idx_train_w_der_vec": [2, 0.5]}, ValueError, "idx_train_w_der_vec"),
        ({"idx_train_w_der_vec": [2]}, ValueError, "f_grad_train_mat must be"),
        ({"idx_train_w_der_vec": np.array([], dtype=int)}, ValueError, "empty"),  # must not mean all
        ({"idx_dim_w_der_vec": [True, False]}, TypeError, "flatnonzero"),
        ({"idx_dim_w_der_vec": [[0, 1]]}, ValueError, "1-D"),
        ({"n_train_w_der": 2}, ValueError, "n_train_w_der"),  # a list and a count
        ({"n_der": 2}, ValueError, "n_der"),
        ({"f_grad_train_mat": None}, ValueError, "idx_train_w_der_vec"),
    ],
)
def test_bad_lists_are_refused(changed_kwargs: dict, error_type: type[Exception], message: str) -> None:
    with pytest.raises(error_type, match=message):
        make_gp().eval_mll(X_TRAIN_MAT, F_VAL_TRAIN_VEC, make_hp_val_struct(), **{**LISTED_KWARGS, **changed_kwargs})


def test_repr_names_the_partial_data() -> None:
    train_data = gpflash.TrainingData()
    train_data.X_ntrain_ndim_mat = X_TRAIN_MAT
    train_data.f_val_train_vec = F_VAL_TRAIN_VEC
    train_data.f_grad_train_ntrainwder_nder_mat = F_GRAD_TRAIN_MAT[:, :1]
    train_data.n_der = 1
    train_data.sig2_f_grad = [0.1]
    assert repr(train_data) == ("TrainingData(n_dim=2, n_train=3, sig2_f_val=0.0, n_der=1, sig2_f_grad=(n_der))")
    train_data.n_der = 0
    train_data.idx_dim_w_der_vec = [1]
    assert np.array_equal(train_data.idx_dim_w_der_vec, [1])
    assert "idx_dim_w_der_vec=(n_der), " in repr(train_data)


@pytest.mark.parametrize(("n_train_w_der", "n_der"), [(None, None), *PARTIAL_COUNTS])
def test_conditioning_on_a_value_reproduces_it(n_train_w_der: int | None, n_der: int | None) -> None:
    gp = make_gp().make_posterior(
        X_TRAIN_MAT,
        F_VAL_TRAIN_VEC,
        make_hp_val_struct(),
        f_grad_train_mat=F_GRAD_TRAIN_MAT[:n_train_w_der, :n_der],
        n_train_w_der=n_train_w_der,
        n_der=n_der,
        n_post_cond_obs_max=1,
    )
    obs_data = gpflash.TrainingData()
    obs_data.X_ntrain_ndim_mat = X_POST_MAT
    obs_data.f_val_train_vec = [0.35]
    cond_posterior = gp.posterior().condition_on_observations(obs_data)
    X_all_mat = np.vstack((X_TRAIN_MAT, X_POST_MAT))
    f_val_all_vec = np.append(F_VAL_TRAIN_VEC, 0.35)
    assert cond_posterior.eval(X_all_mat).mean_post_vec == pytest.approx(f_val_all_vec, abs=TOL_TRAINING_POINT)
    assert cond_posterior.calc_leave_one_out().residual_vec.shape == (4,)

    # The observations are values alone.
    obs_data.f_grad_train_ntrainwder_nder_mat = np.ones((1, 2))
    with pytest.raises(gpflash.InvalidInputError, match="values alone"):
        gp.posterior().condition_on_observations(obs_data)


def test_leave_one_out_leaves_out_the_derivatives_too() -> None:
    # A point's own derivatives do not enter its prediction, so changing them leaves its residual unchanged.
    def calc_residual(f_grad_train_mat: np.ndarray) -> float:
        optz_opts = make_gp().optz_opts()
        optz_opts.model_options.has_mean_model_constant = False  # weights solved from all the data would couple the two
        gp = gpflash.GaussianProcess(optz_opts).make_posterior(
            X_TRAIN_MAT,
            F_VAL_TRAIN_VEC,
            make_hp_val_struct(),
            sig2_f_val=SIG2_F_VAL,
            f_grad_train_mat=f_grad_train_mat,
            sig2_f_grad=SIG2_F_GRAD,
        )
        result = gp.calc_leave_one_out()
        var_obs_vec = result.var_post_vec + result.nugget_noise_vec
        np.testing.assert_allclose(
            result.log_predictive_density_vec,
            -0.5 * (np.log(2 * np.pi * var_obs_vec) + result.standardized_residual_vec**2),
            rtol=1e-11,
        )
        return result.residual_vec[1]

    other_grad_mat = F_GRAD_TRAIN_MAT.copy()
    other_grad_mat[1] += 5.0
    assert calc_residual(other_grad_mat) == pytest.approx(calc_residual(F_GRAD_TRAIN_MAT), abs=1e-10)
