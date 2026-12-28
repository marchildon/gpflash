"""The C++ interface's numbers, against a direct NumPy implementation and finite differences.

The reference is the textbook GP with a squared-exponential kernel, k = exp(-0.5 ||gamma * (x - y)||^2), a
constant mean model whose weight is solved by generalized least squares, and a known noise variance. GpFlash adds a
nugget of about n_train / cond_max to K, which the reference takes from the MLL result.
"""

import numpy as np
import pytest

import gpflash

N_DIM, N_TRAIN = 2, 30
HP_GAMMA = np.array([1.7, 0.6])
HP_SIG2_K = 1.3
SIG2_F_VAL = 1e-3


@pytest.fixture(scope="module")
def problem():
    rng = np.random.default_rng(42)
    X_ntrain_ndim_mat = rng.random((N_TRAIN, N_DIM))
    f_val_train_vec = (
        np.sin(3.0 * X_ntrain_ndim_mat[:, 0]) + X_ntrain_ndim_mat[:, 1] ** 2 + 0.01 * rng.standard_normal(N_TRAIN)
    )
    train_data = gpflash.TrainingData()
    train_data.X_ntrain_ndim_mat = X_ntrain_ndim_mat
    train_data.f_val_train_vec = f_val_train_vec
    train_data.sig2_f_val = SIG2_F_VAL
    hp_val_struct = gpflash.HpVal()
    hp_val_struct.hp_gamma_vec = HP_GAMMA
    hp_val_struct.hp_sig2_k = HP_SIG2_K
    model_opts = gpflash.ModelOptions()
    model_opts.kernel_spec = gpflash.KernelId.SqExp
    return train_data, hp_val_struct, model_opts


def sq_exp(X_a_mat, X_b_mat, hp_gamma_vec):
    diff = (X_a_mat[:, None, :] - X_b_mat[None, :, :]) * hp_gamma_vec
    return np.exp(-0.5 * np.sum(diff**2, axis=2))


def reference_fit(X_ntrain_ndim_mat, f_val_train_vec, hp_gamma_vec, hp_sig2_k, sig2_f_val, kmat_eta=0.0):
    n_train = X_ntrain_ndim_mat.shape[0]
    K = sq_exp(X_ntrain_ndim_mat, X_ntrain_ndim_mat, hp_gamma_vec)
    Sigma = hp_sig2_k * (K + kmat_eta * np.eye(n_train)) + sig2_f_val * np.eye(n_train)
    L = np.linalg.cholesky(Sigma)
    ones = np.ones(n_train)
    Sigma_inv_ones = np.linalg.solve(Sigma, ones)
    beta = Sigma_inv_ones @ f_val_train_vec / (Sigma_inv_ones @ ones)
    alpha = np.linalg.solve(Sigma, f_val_train_vec - beta)
    mll = -0.5 * (f_val_train_vec - beta) @ alpha - np.sum(np.log(np.diag(L))) - 0.5 * n_train * np.log(2.0 * np.pi)
    return Sigma, beta, alpha, mll


@pytest.mark.parametrize(("sig2_f_val", "rel_tol"), [(SIG2_F_VAL, 1e-11), (0.0, 1e-6)])
def test_mll_matches_reference(problem, sig2_f_val, rel_tol):
    # With the reported nugget, the reference's Sigma is GpFlash's, so the MLLs agree to rounding. Noise-free, Sigma's
    # condition number reaches cond_max = 1e8, which costs the dense reference about eight digits.
    train_data, hp_val_struct, model_opts = problem
    model_opts_case = gpflash.ModelOptions(model_opts)
    model_opts_case.cond_max = 1e8
    train_data_case = gpflash.TrainingData(train_data)
    train_data_case.sig2_f_val = sig2_f_val
    mll_result = gpflash.eval_mll(train_data_case, hp_val_struct, model_opts_case)
    assert mll_result.hp_sig2_k_from_closed_form == (sig2_f_val == 0.0)
    assert mll_result.hp_sig2_k_from_closed_form or mll_result.hp_sig2_k == HP_SIG2_K
    assert mll_result.kmat_eta > 0.0
    _, beta, _, mll = reference_fit(
        train_data.X_ntrain_ndim_mat,
        train_data.f_val_train_vec,
        HP_GAMMA,
        mll_result.hp_sig2_k,
        sig2_f_val,
        kmat_eta=mll_result.kmat_eta,
    )
    assert mll_result.mll == pytest.approx(mll, rel=rel_tol)
    np.testing.assert_allclose(mll_result.hp_beta_vec, [beta], rtol=rel_tol)


def test_mll_gradient_matches_finite_difference(problem):
    train_data, hp_val_struct, model_opts = problem
    mll_result = gpflash.eval_mll(train_data, hp_val_struct, model_opts, return_mll_grad=True)
    mll_hp_grad_struct = mll_result.mll_hp_grad_struct
    step = 1e-6
    for i_dim in range(N_DIM):
        hp_plus_struct, hp_minus_struct = gpflash.HpVal(hp_val_struct), gpflash.HpVal(hp_val_struct)
        hp_plus_struct.hp_gamma_vec = HP_GAMMA + step * np.eye(N_DIM)[i_dim]
        hp_minus_struct.hp_gamma_vec = HP_GAMMA - step * np.eye(N_DIM)[i_dim]
        fd = (
            gpflash.eval_mll(train_data, hp_plus_struct, model_opts).mll
            - gpflash.eval_mll(train_data, hp_minus_struct, model_opts).mll
        ) / (2.0 * step)
        assert mll_hp_grad_struct.d_mll_d_hp_gamma_vec[i_dim] == pytest.approx(fd, rel=1e-5)
    hp_plus_struct, hp_minus_struct = gpflash.HpVal(hp_val_struct), gpflash.HpVal(hp_val_struct)
    hp_plus_struct.hp_sig2_k = HP_SIG2_K + step
    hp_minus_struct.hp_sig2_k = HP_SIG2_K - step
    fd = (
        gpflash.eval_mll(train_data, hp_plus_struct, model_opts).mll
        - gpflash.eval_mll(train_data, hp_minus_struct, model_opts).mll
    ) / (2.0 * step)
    assert mll_hp_grad_struct.d_mll_d_hp_sig2_k == pytest.approx(fd, rel=1e-5)


def test_posterior_matches_reference(problem):
    train_data, hp_val_struct, model_opts = problem
    X_ntrain_ndim_mat, f_val_train_vec = train_data.X_ntrain_ndim_mat, train_data.f_val_train_vec
    kmat_eta = gpflash.eval_mll(train_data, hp_val_struct, model_opts).kmat_eta
    Sigma, beta, alpha, _ = reference_fit(
        X_ntrain_ndim_mat, f_val_train_vec, HP_GAMMA, HP_SIG2_K, SIG2_F_VAL, kmat_eta=kmat_eta
    )
    X_npost_ndim_mat = np.random.default_rng(7).random((10, N_DIM))
    k_star = HP_SIG2_K * sq_exp(X_ntrain_ndim_mat, X_npost_ndim_mat, HP_GAMMA)
    mean_ref = beta + k_star.T @ alpha
    var_ref = HP_SIG2_K - np.sum(k_star * np.linalg.solve(Sigma, k_star), axis=0)

    posterior = gpflash.make_posterior(train_data, hp_val_struct, model_opts)
    posterior_result = posterior.eval(X_npost_ndim_mat)
    # The reference's Sigma is GpFlash's, so these agree to rounding; a small variance's rounding error is absolute.
    np.testing.assert_allclose(posterior_result.mean_post_vec, mean_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(posterior_result.var_post_vec, var_ref, rtol=1e-10, atol=1e-11)


def test_posterior_weights_match_reference(problem):
    # The weights are Sigma^-1 (f - beta), and with them the mean is beta + hp_sig2_k k_*^T v. Two solves with Sigma
    # differ by about cond(Sigma) eps max|v|, near 3e4 eps here; a wrong scale or noise would miss by order one.
    train_data, hp_val_struct, model_opts = problem
    X_ntrain_ndim_mat, f_val_train_vec = train_data.X_ntrain_ndim_mat, train_data.f_val_train_vec
    kmat_eta = gpflash.eval_mll(train_data, hp_val_struct, model_opts).kmat_eta
    Sigma, _, alpha, _ = reference_fit(
        X_ntrain_ndim_mat, f_val_train_vec, HP_GAMMA, HP_SIG2_K, SIG2_F_VAL, kmat_eta=kmat_eta
    )
    posterior = gpflash.make_posterior(train_data, hp_val_struct, model_opts)
    weight_vec = posterior.lin_sol_sigma_residual_vec()
    atol_solve = 10.0 * np.linalg.cond(Sigma) * np.finfo(float).eps * np.abs(alpha).max()
    np.testing.assert_allclose(weight_vec, alpha, rtol=0.0, atol=atol_solve)

    X_npost_ndim_mat = np.random.default_rng(7).random((10, N_DIM))
    k_star_mat = sq_exp(X_ntrain_ndim_mat, X_npost_ndim_mat, HP_GAMMA)
    mean_vec = posterior.hp_beta_vec()[0] + posterior.hp_sig2_k() * k_star_mat.T @ weight_vec
    np.testing.assert_allclose(posterior.eval(X_npost_ndim_mat).mean_post_vec, mean_vec, rtol=1e-12, atol=1e-12)


def test_posterior_weights_survive_a_save_and_load(problem, tmp_path):
    # Stored as they are, so a load returns them to the bit, with or without the variance data.
    train_data, hp_val_struct, model_opts = problem
    posterior = gpflash.make_posterior(train_data, hp_val_struct, model_opts)
    for include_variance_data in (True, False):
        path = str(tmp_path / f"model_{include_variance_data}.h5")
        posterior.save_precompute(path, include_variance_data=include_variance_data)
        np.testing.assert_array_equal(
            gpflash.load_posterior(path).lin_sol_sigma_residual_vec(), posterior.lin_sol_sigma_residual_vec()
        )


def test_conditioning_appends_the_observations_weights(problem):
    # After conditioning on N_OBS more points, the weights cover all N_TRAIN + N_OBS, in that order, and rebuild the
    # conditioned mean as the training points' weights rebuild the fitted one (test_posterior_weights_match_reference).
    n_obs = 4
    train_data, hp_val_struct, model_opts = problem
    post_build_opts = gpflash.PosteriorBuildOptions()
    post_build_opts.n_post_cond_obs_max = n_obs
    posterior = gpflash.make_posterior(train_data, hp_val_struct, model_opts, post_build_opts)
    rng = np.random.default_rng(11)
    obs_data = gpflash.TrainingData()
    obs_data.X_ntrain_ndim_mat = rng.random((n_obs, N_DIM))
    obs_data.f_val_train_vec = np.sin(3.0 * obs_data.X_ntrain_ndim_mat[:, 0]) + obs_data.X_ntrain_ndim_mat[:, 1] ** 2
    obs_data.sig2_f_val = SIG2_F_VAL
    posterior.condition_on_observations_inplace(obs_data)

    weight_vec = posterior.lin_sol_sigma_residual_vec()
    assert weight_vec.shape == (N_TRAIN + n_obs,)
    X_nall_ndim_mat = np.vstack((train_data.X_ntrain_ndim_mat, obs_data.X_ntrain_ndim_mat))
    X_npost_ndim_mat = rng.random((10, N_DIM))
    k_star_mat = sq_exp(X_nall_ndim_mat, X_npost_ndim_mat, HP_GAMMA)
    mean_vec = posterior.hp_beta_vec()[0] + posterior.hp_sig2_k() * k_star_mat.T @ weight_vec
    np.testing.assert_allclose(posterior.eval(X_npost_ndim_mat).mean_post_vec, mean_vec, rtol=1e-12, atol=1e-12)


def test_eta_result_matches_the_fit(problem):
    # The nugget make_eta_result gives the kernel matrix is the one the MLL used; the two K differ only by the rounding
    # of how each is built, which moves a row sum of N_TRAIN terms by about 1e-15.
    train_data, hp_val_struct, model_opts = problem
    K_mat = sq_exp(train_data.X_ntrain_ndim_mat, train_data.X_ntrain_ndim_mat, HP_GAMMA)
    eta_result = gpflash.make_eta_result(K_mat, model_opts.cond_max)
    assert eta_result.eta == pytest.approx(gpflash.eval_mll(train_data, hp_val_struct, model_opts).kmat_eta, rel=1e-12)


def make_spd_mat(n_row):
    # A kernel matrix scaled to a diagonal that is not 1, so the preconditioning matters.
    X_nrow_ndim_mat = np.random.default_rng(5).random((n_row, N_DIM))
    scale_vec = np.linspace(0.5, 3.0, n_row)
    return scale_vec[:, None] * sq_exp(X_nrow_ndim_mat, X_nrow_ndim_mat, HP_GAMMA) * scale_vec[None, :]


def test_eta_result_against_its_definition():
    # eta = (1 + max_i sum_{j != i} |M_precon_ij| + margin) / (cond_max - 1), with M_precon = P^-1 M P^-1.
    M_mat = make_spd_mat(12)
    cond_max, margin = 1e6, 3.0
    precon_scale_vec = np.sqrt(np.diag(M_mat))
    M_precon_mat = M_mat / np.outer(precon_scale_vec, precon_scale_vec)
    np.fill_diagonal(M_precon_mat, 0.0)
    abs_row_sum_vec = np.abs(M_precon_mat).sum(axis=1)
    idx_row = int(np.argmax(abs_row_sum_vec))
    # Rounding of sums of a dozen terms of order one.
    rel_tol = 1e-13

    eta_result = gpflash.make_eta_result(M_mat, cond_max, gpflash.EigMaxUbMethod.Gershgorin, margin)
    assert eta_result.eta == pytest.approx((1.0 + abs_row_sum_vec[idx_row] + margin) / (cond_max - 1.0), rel=rel_tol)
    assert eta_result.eig_max_ub_M_precon == pytest.approx(1.0 + abs_row_sum_vec[idx_row], rel=rel_tol)
    assert eta_result.idx_M_precon_max_abs_row_sum == idx_row
    np.testing.assert_allclose(eta_result.active_row_M_precon_vec, M_precon_mat[idx_row], rtol=rel_tol, atol=rel_tol)
    assert eta_result.active_row_M_precon_vec[idx_row] == 0.0
    np.testing.assert_allclose(eta_result.precon_scale_vec, precon_scale_vec, rtol=rel_tol)

    # Only the lower triangle is read, so the strict upper may hold anything, NaN included.
    for garbage_val in (7.0, np.nan):
        M_upper_garbage_mat = M_mat + np.triu(np.full_like(M_mat, garbage_val), 1)
        garbage_result = gpflash.make_eta_result(
            M_upper_garbage_mat, cond_max, gpflash.EigMaxUbMethod.Gershgorin, margin
        )
        assert garbage_result.eta == eta_result.eta

    # The trace bound is n_row, and no row sets it.
    trace_result = gpflash.make_eta_result(M_mat, cond_max, gpflash.EigMaxUbMethod.Trace)
    assert trace_result.eta == pytest.approx(12.0 / (cond_max - 1.0), rel=rel_tol)
    assert trace_result.idx_M_precon_max_abs_row_sum == -1
    assert trace_result.active_row_M_precon_vec.size == 0


@pytest.mark.parametrize(
    ("M_mat", "cond_max"),
    [
        (np.ones((2, 3)), 1e6),
        (np.diag([1.0, 0.0]), 1e6),
        (np.eye(2), 1.0),
        (np.array([[1.0, np.nan], [np.nan, 1.0]]), 1e6),
    ],
)
def test_eta_result_refuses_bad_inputs(M_mat, cond_max):
    with pytest.raises(gpflash.InvalidInputError):
        gpflash.make_eta_result(M_mat, cond_max)


def test_posterior_gradient_matches_finite_difference(problem):
    train_data, hp_val_struct, model_opts = problem
    posterior = gpflash.make_posterior(train_data, hp_val_struct, model_opts)
    post_opts = gpflash.PosteriorOptions()
    post_opts.return_mean_grad = True
    post_opts.return_var_grad = True
    x_post_vec = np.array([0.3, 0.8])
    posterior_result = posterior.eval(x_post_vec, post_opts)
    step = 1e-6
    for i_dim in range(N_DIM):
        x_plus_vec, x_minus_vec = x_post_vec.copy(), x_post_vec.copy()
        x_plus_vec[i_dim] += step
        x_minus_vec[i_dim] -= step
        posterior_result_plus, posterior_result_minus = posterior.eval(x_plus_vec), posterior.eval(x_minus_vec)
        fd_mean = (posterior_result_plus.mean_post_vec[0] - posterior_result_minus.mean_post_vec[0]) / (2.0 * step)
        fd_var = (posterior_result_plus.var_post_vec[0] - posterior_result_minus.var_post_vec[0]) / (2.0 * step)
        d_mean = posterior_result.d_mean_post_d_x_post_npost_ndim_mat[0, i_dim]
        d_var = posterior_result.d_var_post_d_x_post_npost_ndim_mat[0, i_dim]
        assert d_mean == pytest.approx(fd_mean, rel=1e-5, abs=1e-8)
        assert d_var == pytest.approx(fd_var, rel=1e-4, abs=1e-8)


def test_fit_improves_mll_and_feeds_posterior(problem):
    train_data, hp_val_struct, model_opts = problem
    optz_opts = gpflash.OptzOptions()
    optz_opts.model_options = model_opts
    mll_optz_result = gpflash.select_hp_with_max_mll(train_data, optz_opts)
    assert mll_optz_result.mll() >= gpflash.eval_mll(train_data, hp_val_struct, model_opts).mll
    assert mll_optz_result.calc_n_failed_start() == 0
    assert mll_optz_result.calc_n_at_bound(mll_optz_result.idx_best()) == 0
    assert mll_optz_result.model_options.kernel_spec == gpflash.KernelId.SqExp
    # The fit's own MLL, re-evaluated at its hyperparameters.
    mll_result = gpflash.eval_mll(train_data, mll_optz_result.hp_val_struct, mll_optz_result.model_options)
    assert mll_result.mll == pytest.approx(mll_optz_result.mll(), rel=1e-11)
    posterior = gpflash.make_posterior_from_fit(train_data, mll_optz_result)
    assert posterior.mll() == pytest.approx(mll_optz_result.mll(), rel=1e-11)
    assert "marginal log lik" in mll_optz_result.to_summary_string()


def test_save_and_load(problem, tmp_path):
    train_data, hp_val_struct, model_opts = problem
    posterior = gpflash.make_posterior(train_data, hp_val_struct, model_opts)
    path = str(tmp_path / "model.h5")
    posterior.save_precompute(path, "test note")
    X_npost_ndim_mat = np.random.default_rng(3).random((8, N_DIM))
    expected_result = posterior.eval(X_npost_ndim_mat)

    loaded = gpflash.load_posterior(path)
    assert loaded.kernel_spec() == gpflash.KernelId.SqExp
    assert loaded.input_hash() == posterior.input_hash()
    np.testing.assert_array_equal(loaded.eval(X_npost_ndim_mat).mean_post_vec, expected_result.mean_post_vec)
    np.testing.assert_array_equal(loaded.eval(X_npost_ndim_mat).var_post_vec, expected_result.var_post_vec)

    verified = gpflash.load_posterior_verified(path, train_data, hp_val_struct, model_opts)
    np.testing.assert_array_equal(verified.eval(X_npost_ndim_mat).mean_post_vec, expected_result.mean_post_vec)
    other_data = gpflash.TrainingData(train_data)
    other_data.f_val_train_vec = train_data.f_val_train_vec + 1.0
    with pytest.raises(gpflash.InvalidInputError):
        gpflash.load_posterior_verified(path, other_data, hp_val_struct, model_opts)
