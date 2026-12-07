"""GpPosterior.calc_leave_one_out, eval_prior and make_sample_paths through the bindings, and gpflash.torch's
eval_sample_paths_paired. The C++ tests check the methods against refits and the paths' statistics; these check what the
bindings and the torch function add, and how the methods combine with conditioning, empty queries and cache files."""

import copy

import numpy as np
import pytest

import gpflash

N_TRAIN, N_DIM, N_POST, N_PATH = 20, 2, 7, 5
SIG2_F_VAL = 1e-2
EPS = np.finfo(np.float64).eps
Z_MAX = 5.0  # standard errors a mean over paths may miss the posterior mean by


@pytest.fixture(scope="module")
def train_set():
    rng = np.random.default_rng(0)
    X_train_mat = rng.random((N_TRAIN, N_DIM))
    f_val_train_vec = np.sin(3.0 * X_train_mat).sum(axis=1)
    return X_train_mat, f_val_train_vec


@pytest.fixture(scope="module")
def gp_posterior(train_set):
    X_train_mat, f_val_train_vec = train_set
    return gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, sig2_f_val=SIG2_F_VAL).posterior()


@pytest.fixture(scope="module")
def X_post_mat():
    return np.random.default_rng(1).random((N_POST, N_DIM))


def test_leave_one_out_matches_dense_formula(gp_posterior, train_set):
    # Sigma is the prior covariance at the training points plus each row's noise and nugget, so the leave-one-out
    # formulas evaluated on it densely give what calc_leave_one_out gives from the factor, up to rounding of order
    # eps cond(Sigma) at the terms' scale. This ties calc_leave_one_out to eval_prior.
    X_train_mat, f_val_train_vec = train_set
    leave_one_out_result = gp_posterior.calc_leave_one_out()
    prior_result = gp_posterior.eval_prior(X_train_mat.T)
    assert leave_one_out_result.residual_vec.shape == (N_TRAIN,)
    assert leave_one_out_result.var_post_vec.shape == (N_TRAIN,)
    assert prior_result.cov_prior_mat.shape == (N_TRAIN, N_TRAIN)
    np.testing.assert_allclose(
        leave_one_out_result.nugget_noise_vec, SIG2_F_VAL, rtol=1e-3
    )  # the noise and a small nugget

    Sigma = prior_result.cov_prior_mat + np.diag(leave_one_out_result.nugget_noise_vec)
    residual_vec = f_val_train_vec - prior_result.mean_prior_vec
    Sigma_inv = np.linalg.inv(Sigma)
    sigma_inv_diag_vec = np.diag(Sigma_inv)
    rounding_tol = 10.0 * EPS * np.linalg.cond(Sigma)
    np.testing.assert_allclose(
        leave_one_out_result.residual_vec,
        (Sigma_inv @ residual_vec) / sigma_inv_diag_vec,
        rtol=0.0,
        atol=rounding_tol * np.abs(residual_vec).max(),
    )
    np.testing.assert_allclose(
        leave_one_out_result.var_post_vec,
        1.0 / sigma_inv_diag_vec - leave_one_out_result.nugget_noise_vec,
        rtol=0.0,
        atol=rounding_tol * np.diag(Sigma).max(),
    )


def test_prior_is_symmetric_with_kernel_diagonal(gp_posterior, X_post_mat):
    # Exactly symmetric, its diagonal sigma_k^2 (a stationary kernel's k(x, x) = 1), and its mean the mean model's.
    prior_result = gp_posterior.eval_prior(X_post_mat.T)
    np.testing.assert_array_equal(prior_result.cov_prior_mat, prior_result.cov_prior_mat.T)
    np.testing.assert_allclose(np.diag(prior_result.cov_prior_mat), gp_posterior.hp_sig2_k(), rtol=1e-14)
    assert prior_result.mean_prior_vec.shape == (N_POST,)


def test_sample_paths_binding(gp_posterior, X_post_mat):
    sample_path_opts = gpflash.SamplePathOptions()
    sample_path_opts.n_fourier_term = 64
    sample_paths = gp_posterior.make_sample_paths(N_PATH, seed=3, sample_path_opts=sample_path_opts)
    assert (sample_paths.n_path(), sample_paths.n_dim(), sample_paths.n_fourier_term()) == (N_PATH, N_DIM, 64)
    path_val_mat = sample_paths.eval(X_post_mat.T)
    assert path_val_mat.shape == (N_POST, N_PATH)

    # Point p on path p mod N_PATH: eval_paired's value is eval's entry there, by another order of the same sums.
    idx_path_vec = np.arange(N_POST) % N_PATH
    sample_path_result = sample_paths.eval_paired(X_post_mat.T, idx_path_vec, return_gradient=True)
    np.testing.assert_allclose(
        sample_path_result.path_val_vec,
        path_val_mat[np.arange(N_POST), idx_path_vec],
        rtol=0.0,
        atol=1e-12 * np.abs(path_val_mat).max(),
    )
    assert sample_path_result.d_path_val_d_x_post_ndim_npost_mat.shape == (N_DIM, N_POST)
    assert sample_paths.eval_paired(X_post_mat.T, idx_path_vec).d_path_val_d_x_post_ndim_npost_mat.size == 0

    # A seed gives the same paths, another seed others, and a copy evaluates as the original.
    same_paths = gp_posterior.make_sample_paths(N_PATH, seed=3, sample_path_opts=sample_path_opts)
    np.testing.assert_array_equal(same_paths.eval(X_post_mat.T), path_val_mat)
    other_paths = gp_posterior.make_sample_paths(N_PATH, seed=4, sample_path_opts=sample_path_opts)
    assert not np.array_equal(other_paths.eval(X_post_mat.T), path_val_mat)
    np.testing.assert_array_equal(copy.deepcopy(sample_paths).eval(X_post_mat.T), path_val_mat)
    assert copy.copy(sample_path_opts).n_fourier_term == 64


def test_sample_paths_refusals(gp_posterior, X_post_mat):
    with pytest.raises(gpflash.InvalidInputError, match="n_path"):
        gp_posterior.make_sample_paths(0)
    sample_paths = gp_posterior.make_sample_paths(N_PATH)
    with pytest.raises(gpflash.InvalidInputError, match="idx_path_vec"):
        sample_paths.eval_paired(X_post_mat.T, np.full(N_POST, N_PATH))
    with pytest.raises(gpflash.InvalidInputError, match="idx_path_vec"):
        sample_paths.eval_paired(X_post_mat.T, np.zeros(N_POST - 1))
    with pytest.raises(ValueError, match="integers"):
        sample_paths.eval_paired(X_post_mat.T, np.full(N_POST, 0.5))


def test_sample_paths_torch_gradient(gp_posterior, X_post_mat):
    torch = pytest.importorskip("torch")
    from gpflash.torch import eval_sample_paths_paired

    sample_paths = gp_posterior.make_sample_paths(N_PATH, seed=5)
    idx_path_tensor = torch.arange(N_POST) % N_PATH
    X_post_tensor = torch.as_tensor(X_post_mat).clone().requires_grad_(True)
    path_val_vec = eval_sample_paths_paired(sample_paths, X_post_tensor, idx_path_tensor)
    np.testing.assert_array_equal(
        path_val_vec.detach().numpy(), sample_paths.eval_paired(X_post_mat.T, idx_path_tensor.numpy()).path_val_vec
    )
    assert torch.autograd.gradcheck(
        lambda X: eval_sample_paths_paired(sample_paths, X, idx_path_tensor),
        (X_post_tensor,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )
    with pytest.raises(TypeError, match="float64"):
        eval_sample_paths_paired(sample_paths, X_post_tensor.float(), idx_path_tensor)


def make_conditioned_posterior(train_set):
    """The fitted posterior, and one conditioned on three observations, which leave-one-out and the paths count as
    rows."""
    X_train_mat, f_val_train_vec = train_set
    base_posterior = (
        gpflash.GaussianProcess()
        .fit(X_train_mat, f_val_train_vec, sig2_f_val=SIG2_F_VAL, n_post_cond_obs_max=3)
        .posterior()
    )
    obs_data = gpflash.TrainingData()
    obs_data.X_ndim_ntrain_mat = np.random.default_rng(2).random((N_DIM, 3))
    obs_data.f_val_train_vec = np.array([2.0, -2.0, 1.5])  # far from the fit, so conditioning moves the posterior
    obs_data.sig2_f_val = 1e-4
    cond_posterior = base_posterior.condition_on_observations(obs_data, keep_base_posterior=True)
    return base_posterior, cond_posterior, obs_data


def test_paths_and_leave_one_out_after_conditioning(train_set, X_post_mat):
    # After conditioning, leave-one-out has a row per observation too, and the paths' mean over many paths is the
    # conditioned posterior's mean, at the observations and elsewhere, to Z_MAX standard errors (the paths' mean is
    # exact; their spread is the posterior's up to the Fourier features' error).
    _, cond_posterior, obs_data = make_conditioned_posterior(train_set)
    assert cond_posterior.calc_leave_one_out().residual_vec.shape == (N_TRAIN + 3,)
    X_query_mat = np.hstack([obs_data.X_ndim_ntrain_mat, X_post_mat.T])
    n_path = 2000
    path_val_mat = cond_posterior.make_sample_paths(n_path, seed=6).eval(X_query_mat)
    post_result = cond_posterior.eval(X_query_mat)
    z_vec = (path_val_mat.mean(axis=1) - post_result.mean_post_vec) / np.sqrt(path_val_mat.var(axis=1) / n_path)
    assert np.abs(z_vec).max() < Z_MAX


def test_paths_outlive_conditioning_in_place(train_set, X_post_mat):
    # Paths copy what they evaluate: conditioning their posterior in place afterwards leaves them as they were.
    base_posterior, _, obs_data = make_conditioned_posterior(train_set)
    sample_paths = base_posterior.make_sample_paths(N_PATH, seed=7)
    path_val_mat = sample_paths.eval(X_post_mat.T)
    base_posterior.condition_on_observations(obs_data)
    np.testing.assert_array_equal(sample_paths.eval(X_post_mat.T), path_val_mat)


def test_empty_queries(gp_posterior):
    # No points give empty results, as GpPosterior.eval does.
    X_empty_mat = np.zeros((N_DIM, 0))
    assert gp_posterior.eval_prior(X_empty_mat).cov_prior_mat.size == 0
    sample_paths = gp_posterior.make_sample_paths(N_PATH)
    assert sample_paths.eval(X_empty_mat).shape == (0, N_PATH)
    sample_path_result = sample_paths.eval_paired(X_empty_mat, np.zeros(0), return_gradient=True)
    assert sample_path_result.path_val_vec.shape == (0,)


def test_cache_files(train_set, tmp_path):
    # A posterior loaded with its variance data gives the same leave-one-out, by the same arithmetic on the same
    # stored factor; a mean-only file has no factor, so both methods refuse.
    X_train_mat, f_val_train_vec = train_set
    gp = gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, sig2_f_val=SIG2_F_VAL)
    gp.save_precompute(tmp_path / "full.h5")
    gp.save_precompute(tmp_path / "mean_only.h5", include_variance_data=False)
    loaded_result = gpflash.load_posterior(str(tmp_path / "full.h5")).calc_leave_one_out()
    np.testing.assert_array_equal(loaded_result.residual_vec, gp.calc_leave_one_out().residual_vec)
    np.testing.assert_array_equal(loaded_result.var_post_vec, gp.calc_leave_one_out().var_post_vec)
    mean_only_posterior = gpflash.load_posterior(str(tmp_path / "mean_only.h5"))
    with pytest.raises(gpflash.InvalidInputError, match="mean-only"):
        mean_only_posterior.calc_leave_one_out()
    with pytest.raises(gpflash.InvalidInputError, match="mean-only"):
        mean_only_posterior.make_sample_paths(N_PATH)
