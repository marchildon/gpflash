"""gpflash.sklearn.GpFlashRegressor: scikit-learn's estimator checks, the parameters reaching GpFlash, predict's three
forms agreeing, its gradients, sample_y, pickling, use in a search, and scikit-optimize's Bayesian optimization. The
numerics are GaussianProcess's, tested elsewhere."""

import pickle

import numpy as np
import pytest

pytest.importorskip("sklearn")

from sklearn.model_selection import GridSearchCV
from sklearn.utils.estimator_checks import parametrize_with_checks

import gpflash
from gpflash.sklearn import GpFlashRegressor

N_DIM, N_TRAIN, N_POST, N_SAMPLE = 2, 25, 6, 4
EPS = np.finfo(np.float64).eps
# One variance by two paths, each free to round differently: the measured differences are below 1e-15 of the prior
# variance.
ALT_PATH_RTOL = 1e-12
# Central differences with step FD_STEP: the error falls as the step squared down to about 5e-5, so at 1e-4 it is
# truncation, at most 7e-7 of the gradient's scale over 30 data sets.
FD_STEP = 1e-4
FD_RTOL = 3e-5


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X_train_mat = rng.random((N_TRAIN, N_DIM))
    y_train_vec = np.sin(3.0 * X_train_mat).sum(1) + 0.05 * rng.standard_normal(N_TRAIN)
    return X_train_mat, y_train_vec, rng.random((N_POST, N_DIM))


@pytest.fixture(scope="module")
def regressor(data):
    X_train_mat, y_train_vec, _ = data
    return GpFlashRegressor().fit(X_train_mat, y_train_vec)


def calc_mean_rounding_tol(regressor, X_post_mat):
    """The rounding bound of the posterior mean's sum, sigma_k^2 k_*^T v with v = Sigma^-1 r, which two paths add in
    different orders: n_train eps times the largest sum of the terms' magnitudes. The terms cancel to a mean hundreds of
    times smaller, so the mean is not the scale; the measured differences are below 0.02 of this bound."""
    gp = regressor.gp_
    X_train_mat, y_train_vec = regressor.X_train_, regressor.y_train_
    n_post = X_post_mat.shape[0]
    cov_prior_mat = gp.posterior().eval_prior(np.vstack([X_post_mat, X_train_mat])).cov_prior_mat
    Sigma = cov_prior_mat[n_post:, n_post:] + np.diag(gp.calc_leave_one_out().nugget_noise_vec)
    lin_sol_sigma_residual_vec = np.linalg.solve(Sigma, y_train_vec - gp.hp_beta_vec()[0])  # the constant mean model
    term_scale = np.abs(cov_prior_mat[:n_post, n_post:] * lin_sol_sigma_residual_vec).sum(1).max()
    return X_train_mat.shape[0] * EPS * term_scale


@parametrize_with_checks([GpFlashRegressor(), GpFlashRegressor(x_spread_method="percentile_range")])
def test_sklearn_estimator_checks(estimator, check):
    check(estimator)


def test_parameters_reach_gpflash(data):
    X_train_mat, y_train_vec, _ = data
    regressor = GpFlashRegressor(
        kernel="sq_exp", mean_model_degree=1, sig2_f_val=0.01, n_ind_optz=3, n_ind_optz_at_once=2
    )
    optz_opts = regressor.fit(X_train_mat, y_train_vec).gp_.optz_opts()
    assert optz_opts.model_options.kernel_spec == gpflash.KernelId.SqExp
    assert list(optz_opts.model_options.mean_model_degree_vec) == [1]
    assert optz_opts.n_ind_optz == 3
    assert optz_opts.n_ind_optz_at_once == 2
    # A known noise variance, held: each training point's noise variance and nugget, at least the noise.
    assert np.all(regressor.gp_.calc_leave_one_out().nugget_noise_vec >= 0.01)
    assert regressor.mll_ == regressor.gp_.mll()
    # A KernelId works as its name does, and one optimization is not a multistart.
    by_id = GpFlashRegressor(kernel=gpflash.KernelId.SqExp).fit(X_train_mat, y_train_vec)
    assert by_id.gp_.kernel_spec() == gpflash.KernelId.SqExp
    assert by_id.gp_.optz_opts().n_ind_optz == 1


@pytest.mark.parametrize(
    ("x_spread_method", "method_enum"),
    [
        ("none", gpflash.XSpreadMethod.None_),
        ("std_dev", gpflash.XSpreadMethod.StdDev),
        ("percentile_range", gpflash.XSpreadMethod.PercentileRange),
        ("mad", gpflash.XSpreadMethod.Mad),
        (gpflash.XSpreadMethod.Mad, gpflash.XSpreadMethod.Mad),
    ],
)
def test_x_spread_reaches_gpflash(data, x_spread_method, method_enum):
    # The method, by name or enum, reaches the options, and the fit records a spread for each input dimension, or none.
    X_train_mat, y_train_vec, _ = data
    regressor = GpFlashRegressor(x_spread_method=x_spread_method).fit(X_train_mat, y_train_vec)
    assert regressor.gp_.optz_opts().x_spread_method == method_enum
    x_spread_vec = regressor.gp_.mll_optz_result().x_spread_vec
    if method_enum == gpflash.XSpreadMethod.None_:
        assert x_spread_vec.size == 0
    else:
        assert x_spread_vec.shape == (N_DIM,) and np.all(x_spread_vec > 0.0)


def test_x_scale_vec_reaches_gpflash(data):
    # x_scale_vec is the spread, broadcast from one entry.
    X_train_mat, y_train_vec, _ = data
    regressor = GpFlashRegressor(x_scale_vec=[2.0]).fit(X_train_mat, y_train_vec)
    np.testing.assert_array_equal(regressor.gp_.optz_opts().x_scale_vec, [2.0])
    np.testing.assert_array_equal(regressor.gp_.mll_optz_result().x_spread_vec, [2.0, 2.0])
    with pytest.raises(gpflash.InvalidInputError, match="Set one of the two"):
        GpFlashRegressor(x_spread_method="mad", x_scale_vec=[2.0]).fit(X_train_mat, y_train_vec)


def test_invalid_parameters_are_refused_at_fit(data):
    X_train_mat, y_train_vec, _ = data
    with pytest.raises(ValueError, match="n_ind_optz"):
        GpFlashRegressor(n_ind_optz=0).fit(X_train_mat, y_train_vec)
    with pytest.raises(ValueError, match="n_ind_optz_at_once"):
        GpFlashRegressor(n_ind_optz_at_once=0).fit(X_train_mat, y_train_vec)
    with pytest.raises(TypeError, match="kernel"):
        GpFlashRegressor(kernel=3).fit(X_train_mat, y_train_vec)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="x_spread_method"):
        GpFlashRegressor(x_spread_method="range").fit(X_train_mat, y_train_vec)
    with pytest.raises(gpflash.InvalidInputError, match="x_scale_vec"):
        GpFlashRegressor(x_scale_vec=[1.0, -1.0]).fit(X_train_mat, y_train_vec)


def test_predict_forms_agree(regressor, data):
    # The mean alone, with the standard deviation, and with the joint covariance: the same mean, to the rounding of its
    # sum, and the covariance's diagonal the variance, to rounding at the prior variance's scale. Both at once is
    # refused, as scikit-learn's is.
    _, _, X_post_mat = data
    mean_vec = regressor.predict(X_post_mat)
    mean_std_vec, std_vec = regressor.predict(X_post_mat, return_std=True)
    mean_cov_vec, cov_mat = regressor.predict(X_post_mat, return_cov=True)
    assert cov_mat.shape == (N_POST, N_POST)
    mean_rounding_tol = calc_mean_rounding_tol(regressor, X_post_mat)
    np.testing.assert_allclose(mean_std_vec, mean_vec, rtol=0.0, atol=mean_rounding_tol)
    np.testing.assert_allclose(mean_cov_vec, mean_vec, rtol=0.0, atol=mean_rounding_tol)
    hp_sig2_k = regressor.gp_.hp_val_struct().hp_sig2_k
    np.testing.assert_allclose(np.diag(cov_mat), std_vec**2, rtol=0.0, atol=ALT_PATH_RTOL * hp_sig2_k)
    np.testing.assert_array_equal(cov_mat, cov_mat.T)
    with pytest.raises(RuntimeError, match="not both"):
        regressor.predict(X_post_mat, return_std=True, return_cov=True)


def test_sample_y(regressor, data):
    # An int random_state is GpFlash's seed; any other is drawn from, so a RandomState gives samples too.
    _, _, X_post_mat = data
    sample_mat = regressor.sample_y(X_post_mat, N_SAMPLE, random_state=5)
    assert sample_mat.shape == (N_POST, N_SAMPLE)
    np.testing.assert_array_equal(sample_mat, regressor.gp_.sample_post(X_post_mat, N_SAMPLE, seed=5))
    assert regressor.sample_y(X_post_mat, N_SAMPLE, random_state=np.random.RandomState(1)).shape == (N_POST, N_SAMPLE)


@pytest.mark.parametrize(
    ("sig2_f_val", "x_spread_method"),
    [("estimate", "none"), (0.0, "none"), (0.01, "none"), ("estimate", "percentile_range")],
)
def test_pickle_rebuilds_the_posterior(data, sig2_f_val, x_spread_method):
    # The loaded regressor rebuilds the posterior from the data and hyperparameters, for an estimated, a zero and a
    # known noise variance, and with a spread, and predicts as the original does, to rounding.
    X_train_mat, y_train_vec, X_post_mat = data
    regressor = GpFlashRegressor(sig2_f_val=sig2_f_val, x_spread_method=x_spread_method).fit(X_train_mat, y_train_vec)
    loaded = pickle.loads(pickle.dumps(regressor))
    assert loaded.get_params() == regressor.get_params()
    assert "gp_" in vars(regressor)  # pickling leaves the original fitted
    mean_vec, std_vec = regressor.predict(X_post_mat, return_std=True)
    loaded_mean_vec, loaded_std_vec = loaded.predict(X_post_mat, return_std=True)
    np.testing.assert_allclose(loaded_mean_vec, mean_vec, rtol=0.0, atol=calc_mean_rounding_tol(regressor, X_post_mat))
    hp_sig2_k = regressor.gp_.hp_val_struct().hp_sig2_k
    np.testing.assert_allclose(loaded_std_vec**2, std_vec**2, rtol=0.0, atol=ALT_PATH_RTOL * hp_sig2_k)


def test_grid_search(data):
    # GridSearchCV clones the regressor and sets its parameters; every candidate is fitted and scored.
    X_train_mat, y_train_vec, _ = data
    search = GridSearchCV(GpFlashRegressor(), {"kernel": ["sq_exp", "matern_5_2"]}, cv=3).fit(X_train_mat, y_train_vec)
    assert search.best_params_["kernel"] in ("sq_exp", "matern_5_2")
    assert np.all(np.isfinite(search.cv_results_["mean_test_score"]))


def calc_central_diff_mat(fun, X_post_mat):
    """The central difference of fun, (n_post) values at (n_post, n_dim) points, with respect to each point's
    coordinates: (n_post, n_dim)."""
    fd_mat = np.zeros_like(X_post_mat)
    for i_dim in range(X_post_mat.shape[1]):
        step_vec = np.zeros(X_post_mat.shape[1])
        step_vec[i_dim] = FD_STEP
        fd_mat[:, i_dim] = (fun(X_post_mat + step_vec) - fun(X_post_mat - step_vec)) / (2.0 * FD_STEP)
    return fd_mat


def test_predict_gradients_match_finite_differences(regressor, data):
    # The mean's gradient and the standard deviation's, (n_post, n_dim) each, after the mean and standard deviation.
    _, _, X_post_mat = data
    mean_vec, std_vec, d_mean_mat, d_std_mat = regressor.predict(
        X_post_mat, return_std=True, return_mean_grad=True, return_std_grad=True
    )
    assert d_mean_mat.shape == d_std_mat.shape == (N_POST, N_DIM)
    fd_mean_mat = calc_central_diff_mat(regressor.predict, X_post_mat)
    fd_std_mat = calc_central_diff_mat(lambda X: regressor.predict(X, return_std=True)[1], X_post_mat)
    np.testing.assert_allclose(d_mean_mat, fd_mean_mat, rtol=0.0, atol=FD_RTOL * np.abs(fd_mean_mat).max())
    np.testing.assert_allclose(d_std_mat, fd_std_mat, rtol=0.0, atol=FD_RTOL * np.abs(fd_std_mat).max())
    # The mean gradient alone, without the standard deviation: GpFlash's mean-only path, which rounds differently.
    mean_alone_vec, d_mean_alone_mat = regressor.predict(X_post_mat, return_mean_grad=True)
    np.testing.assert_allclose(d_mean_alone_mat, fd_mean_mat, rtol=0.0, atol=FD_RTOL * np.abs(fd_mean_mat).max())
    assert mean_alone_vec.shape == mean_vec.shape and std_vec.shape == (N_POST,)


def test_gradient_arguments_refused(regressor, data):
    _, _, X_post_mat = data
    with pytest.raises(ValueError, match="return_std"):
        regressor.predict(X_post_mat, return_std_grad=True)
    with pytest.raises(RuntimeError, match="gradients"):
        regressor.predict(X_post_mat, return_cov=True, return_mean_grad=True)


@pytest.mark.parametrize("acq_optimizer", ["sampling", "lbfgs"])
def test_scikit_optimize(acq_optimizer):
    # scikit-optimize's gp_minimize with GpFlashRegressor as its model, its acquisition function optimized by sampling
    # or by L-BFGS, which reads predict's gradients; and its acquisition gradient, built from them, against central
    # differences of its value.
    pytest.importorskip("skopt")
    from skopt import gp_minimize
    from skopt.acquisition import gaussian_acquisition_1D

    def objective_fun(x_list):
        return float(np.sin(3.0 * x_list[0]) + (x_list[1] - 0.3) ** 2)

    n_call = 8
    bound_list = [(0.0, 2.0), (0.0, 1.0)]
    result = gp_minimize(
        objective_fun,
        bound_list,
        base_estimator=GpFlashRegressor(),
        acq_optimizer=acq_optimizer,
        n_calls=n_call,
        n_initial_points=4,
        random_state=0,
    )
    assert len(result.func_vals) == n_call
    assert all(lower <= x_val <= upper for x_val, (lower, upper) in zip(result.x, bound_list, strict=True))

    regressor = result.models[-1]
    x_vec = np.array([0.7, 0.4])
    y_opt = float(np.min(result.func_vals))
    _, acq_grad_mat = gaussian_acquisition_1D(x_vec, regressor, y_opt, "LCB")
    fd_acq_mat = calc_central_diff_mat(
        lambda X: np.array(
            [gaussian_acquisition_1D(x_row, regressor, y_opt, "LCB", return_grad=False)[0] for x_row in X]
        ),
        x_vec[np.newaxis, :],
    )
    np.testing.assert_allclose(np.ravel(acq_grad_mat), fd_acq_mat[0], rtol=0.0, atol=FD_RTOL * np.abs(fd_acq_mat).max())


@pytest.mark.parametrize("x_spread_method", ["std_dev", "percentile_range", "mad"])
def test_scikit_optimize_raw_range(x_spread_method):
    # scikit-optimize's Optimizer passes a non-scikit-learn model its points unscaled, here on [0, 1e6]: with the
    # spread, the length scales are searched in units of it, and the search reaches the minimum, -1. Without it the
    # length scales need hp_gamma near 1e-6, below its default bound, and the same search stops near -0.5.
    pytest.importorskip("skopt")
    from skopt import Optimizer

    span = 1e6

    def objective_fun(x_list):
        return float(np.sin(3.0 * x_list[0] / (span / 2.0)) + (x_list[1] / span - 0.3) ** 2)

    optimizer = Optimizer(
        [(0.0, span), (0.0, span)],
        base_estimator=GpFlashRegressor(x_spread_method=x_spread_method),
        n_initial_points=5,
        acq_optimizer="sampling",
        random_state=0,
    )
    for _ in range(15):
        x_list = optimizer.ask()
        optimizer.tell(x_list, objective_fun(x_list))
    # The searches measured over four seeds and three methods all reached -0.997 or below.
    assert min(optimizer.yi) <= -0.95
