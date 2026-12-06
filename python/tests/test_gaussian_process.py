"""The GaussianProcess wrapper: NumPy (n_points, n_dim) layout, fitting, prediction, saving."""

import threading

import numpy as np
import pytest

import gpflash


def target(X_mat):
    return np.sin(3.0 * X_mat[:, 0]) + X_mat[:, 1] ** 2


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X_train_mat = rng.random((40, 2))
    return X_train_mat, target(X_train_mat), rng.random((25, 2))


@pytest.fixture(scope="module")
def gp(data):
    X_train_mat, f_val_train_vec, _ = data
    return gpflash.GaussianProcess(make_optz_opts(gpflash.KernelId.SqExp)).fit(X_train_mat, f_val_train_vec)


def make_optz_opts(kernel_id=gpflash.KernelId.Matern52):
    optz_opts = gpflash.OptzOptions()
    optz_opts.model_options.kernel_id = kernel_id
    return optz_opts


def predict_mean(gp, X_post_mat):
    return gp.predict(X_post_mat, return_var=False).mean_post_vec


def test_noise_free_fit_interpolates(gp, data):
    # Nearly, not exactly: the nugget that keeps K factorizable, sized from cond_max, smooths the fit slightly.
    X_train_mat, f_val_train_vec, _ = data
    prediction = gp.predict(X_train_mat)
    np.testing.assert_allclose(prediction.mean_post_vec, f_val_train_vec, atol=1e-3)
    assert np.all(prediction.var_post_vec < 1e-6)


def test_predicts_held_out_points(gp, data):
    _, _, X_post_mat = data
    np.testing.assert_allclose(predict_mean(gp, X_post_mat), target(X_post_mat), atol=1e-2)


def test_defaults_match_posterior_options(gp, data):
    # The mean and the variance by default, as in C++; the gradients on request; anything not asked for is None.
    _, _, X_post_mat = data
    prediction = gp.predict(X_post_mat)
    assert prediction.mean_post_vec.shape == prediction.var_post_vec.shape == (25,)
    assert prediction.d_mean_post_d_x_post_mat is None
    assert prediction.d_var_post_d_x_post_mat is None
    mean_only = gp.predict(X_post_mat, return_var=False)
    assert mean_only.var_post_vec is None
    var_only = gp.predict(X_post_mat, return_mean=False)
    assert var_only.mean_post_vec is None
    np.testing.assert_array_equal(var_only.var_post_vec, prediction.var_post_vec)


def test_one_pass_matches_separate_requests(gp, data):
    _, _, X_post_mat = data
    everything = gp.predict(X_post_mat, return_mean_gradient=True, return_var_gradient=True)
    # Without the variance, k_*^T v is summed in another order, so the two agree to rounding, eps sum |k_i v_i|:
    # about 3e-11 here, as the near-interpolating fit has weights near 5e3. Other hardware rounds differently, by a few
    # times, so the tolerance sits well above that.
    np.testing.assert_allclose(everything.mean_post_vec, predict_mean(gp, X_post_mat), rtol=1e-9, atol=0)
    np.testing.assert_array_equal(everything.var_post_vec, gp.predict(X_post_mat).var_post_vec)
    assert everything.d_mean_post_d_x_post_mat.shape == everything.d_var_post_d_x_post_mat.shape == (25, 2)


def test_matches_core_interface(data):
    X_train_mat, f_val_train_vec, X_post_mat = data
    sig2_f_val = 1e-3
    train_data = gpflash.TrainingData()
    train_data.X_ndim_ntrain_mat = X_train_mat.T
    train_data.f_val_train_vec = f_val_train_vec
    train_data.sig2_f_val = sig2_f_val
    optz_opts = make_optz_opts(gpflash.KernelId.SqExp)
    # The C++ fit's posterior carries the MLL at its own hyperparameters.
    posterior = gpflash.fit_and_make_posterior(train_data, optz_opts)
    fitted_hp_val_struct = gpflash.HpVal()
    fitted_hp_val_struct.hp_gamma_vec = posterior.hp_gamma_vec()
    fitted_hp_val_struct.hp_sig2_k = posterior.hp_sig2_k()
    mll_result = gpflash.eval_mll(train_data, fitted_hp_val_struct, optz_opts.model_options)
    assert posterior.mll() == pytest.approx(mll_result.mll, rel=1e-12)
    # At one fit's hyperparameters both interfaces build the same posterior, to rounding with Sigma's condition number.
    gp = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, sig2_f_val=sig2_f_val)
    core_posterior = gpflash.make_posterior(train_data, gp.hp_val_struct(), optz_opts.model_options)
    assert core_posterior.mll() == pytest.approx(gp.mll(), rel=1e-12)
    np.testing.assert_allclose(predict_mean(gp, X_post_mat), core_posterior.eval(X_post_mat.T).mean_post_vec, rtol=1e-9)


def test_memory_layout_does_not_change_results(gp, data):
    # Every layout becomes the same buffer before the C++ call, so the results are bitwise equal.
    _, _, X_post_mat = data
    expected = predict_mean(gp, X_post_mat)
    np.testing.assert_array_equal(predict_mean(gp, np.asfortranarray(X_post_mat)), expected)
    np.testing.assert_array_equal(predict_mean(gp, np.repeat(X_post_mat, 2, axis=0)[::2]), expected)
    np.testing.assert_array_equal(predict_mean(gp, X_post_mat.tolist()), expected)
    # A single point is a batch of one, which BLAS runs through different kernels than a batch of 25, so it agrees to
    # rounding rather than bitwise.
    np.testing.assert_allclose(predict_mean(gp, X_post_mat[:1]), expected[:1], rtol=1e-10)


def test_points_must_be_2d(gp, data):
    # A 1-D array could be one point or a 1-D problem, so neither reading is guessed.
    X_train_mat, f_val_train_vec, X_post_mat = data
    with pytest.raises(gpflash.InvalidInputError, match="2-D"):
        gp.predict(X_post_mat[0])
    with pytest.raises(gpflash.InvalidInputError, match="2-D"):
        gpflash.GaussianProcess().fit(X_train_mat[:, 0], f_val_train_vec)
    one_dim = gpflash.GaussianProcess().fit(X_train_mat[:, :1], f_val_train_vec)
    assert one_dim.predict(X_post_mat[:, :1]).mean_post_vec.shape == (25,)


def test_gradient_matches_finite_difference(gp, data):
    _, _, X_post_mat = data
    prediction = gp.predict(
        X_post_mat[:3], return_mean=False, return_var=False, return_mean_gradient=True, return_var_gradient=True
    )
    assert prediction.d_mean_post_d_x_post_mat.shape == prediction.d_var_post_d_x_post_mat.shape == (3, 2)
    step = 1e-6
    x_plus_mat, x_minus_mat = X_post_mat[:1].copy(), X_post_mat[:1].copy()
    x_plus_mat[0, 1] += step
    x_minus_mat[0, 1] -= step
    fd = (predict_mean(gp, x_plus_mat)[0] - predict_mean(gp, x_minus_mat)[0]) / (2.0 * step)
    assert prediction.d_mean_post_d_x_post_mat[0, 1] == pytest.approx(fd, rel=1e-4)


def test_unchecked_query_matches_checked(gp, data):
    _, _, X_post_mat = data
    np.testing.assert_array_equal(
        gp.predict(X_post_mat, check_query_finite=False, return_var=False).mean_post_vec, predict_mean(gp, X_post_mat)
    )


def test_unchecked_query_still_checks_dimension(gp, data):
    # Cleared, the flag skips only the finiteness scan: the C++ query, which the wrapper's own check does not guard,
    # still refuses points of another dimension rather than reading past the training features.
    _, _, X_post_mat = data
    post_opts = gpflash.PosteriorOptions()
    post_opts.check_query_finite = False
    X_wrong_mat = np.asfortranarray(np.hstack([X_post_mat, X_post_mat]).T)
    with pytest.raises(gpflash.InvalidInputError, match="X_ndim_npost_mat"):
        gp.posterior().eval(X_wrong_mat, post_opts)
    post_opts.return_mean = post_opts.return_var = False
    with pytest.raises(gpflash.InvalidInputError, match="X_ndim_npost_mat"):
        gp.posterior().eval(X_wrong_mat, post_opts)


def test_hyperparameters_and_fit(gp):
    hp_val_struct = gp.hp_val_struct()
    assert hp_val_struct.hp_sig2_k > 0.0
    assert hp_val_struct.hp_sig2_f_val < 0.0  # unset: noise-free data has none to estimate
    assert hp_val_struct.hp_gamma_vec.shape == (2,)
    assert hp_val_struct.hp_kern_extra_vec.shape == (0,)
    assert gp.hp_beta_vec().shape == (1,)
    assert gp.mll() == pytest.approx(gp.mll_optz_result().mll())
    assert gp.kernel_id() == gpflash.KernelId.SqExp
    assert "marginal log lik" in gp.to_summary_string()
    assert repr(gp) == "<GaussianProcess kernel_id=KernelId.SqExp, with a posterior>"
    assert repr(hp_val_struct).startswith("HpVal(hp_sig2_k=")


def test_hp_val_struct_is_a_copy(gp):
    hp_val_struct = gp.hp_val_struct()
    hp_val_struct.hp_sig2_k = 123.0
    assert gp.hp_val_struct().hp_sig2_k != 123.0


def test_estimated_noise_var():
    rng = np.random.default_rng(1)
    X_train_mat = rng.random((60, 1))
    f_val_train_vec = np.sin(6.0 * X_train_mat[:, 0]) + 0.1 * rng.standard_normal(60)
    gp = gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, sig2_f_val=-1.0)
    hp_sig2_f_val = gp.hp_val_struct().hp_sig2_f_val
    assert 1e-3 < hp_sig2_f_val < 1e-1
    # A posterior made at those hyperparameters, with the noise variance still estimated, reports the same one.
    remade = gpflash.GaussianProcess().make_posterior(X_train_mat, f_val_train_vec, gp.hp_val_struct(), sig2_f_val=-1.0)
    assert remade.hp_val_struct().hp_sig2_f_val == pytest.approx(hp_sig2_f_val, rel=1e-10)
    # Evaluating the MLL under another noise case leaves the posterior, and so the reported noise variance, as it was.
    # hp_sig2_f_val is set only when sig2_f_val < 0 asks for an estimate; C++ refuses it otherwise.
    noise_free_hp_val_struct = gp.hp_val_struct()
    noise_free_hp_val_struct.hp_sig2_f_val = -1.0
    remade.eval_mll(X_train_mat, f_val_train_vec, noise_free_hp_val_struct, sig2_f_val=0.0)
    assert remade.hp_val_struct().hp_sig2_f_val == pytest.approx(hp_sig2_f_val, rel=1e-10)
    noise_free = gpflash.GaussianProcess().make_posterior(X_train_mat, f_val_train_vec, noise_free_hp_val_struct)
    noise_free.eval_mll(X_train_mat, f_val_train_vec, gp.hp_val_struct(), sig2_f_val=-1.0)
    assert noise_free.hp_val_struct().hp_sig2_f_val < 0.0
    # With a known noise variance, nothing is estimated, so the field stays unset.
    known = gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, sig2_f_val=0.01)
    assert known.hp_val_struct().hp_sig2_f_val < 0.0


def test_per_point_noise_vars(data, tmp_path):
    # A 1-D sig2_f_val gives each value its own known noise variance, so the fit estimates no noise variance and the
    # posterior carries the vector, through a save and a verified load too.
    X_train_mat, f_val_train_vec, X_post_mat = data
    n_train = X_train_mat.shape[0]
    sig2_f_val_vec = np.logspace(-3.0, -1.0, n_train)
    sig2_f_val_vec[::4] = 0.0  # zero noise variance on some points
    gp = gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, sig2_f_val=sig2_f_val_vec)
    hp_val_struct = gp.hp_val_struct()
    assert hp_val_struct.hp_sig2_f_val < 0.0  # unset: the noise variances are the data's
    post_model_info = gp.posterior().post_model_info()
    assert post_model_info.sig2_f_val == 0.0
    np.testing.assert_array_equal(post_model_info.sig2_f_val_vec, sig2_f_val_vec)
    # One shared value, as a vector, is the scalar's model: at the scalar fit's hyperparameters, the same MLL and the
    # same posterior.
    shared_vec = np.full(n_train, 0.01)
    scalar = gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, sig2_f_val=0.01)
    shared_mll_result = scalar.eval_mll(X_train_mat, f_val_train_vec, scalar.hp_val_struct(), sig2_f_val=shared_vec)
    scalar_mll_result = scalar.eval_mll(X_train_mat, f_val_train_vec, scalar.hp_val_struct(), sig2_f_val=0.01)
    assert shared_mll_result.mll == pytest.approx(scalar_mll_result.mll, rel=1e-12)
    remade = gpflash.GaussianProcess().make_posterior(
        X_train_mat, f_val_train_vec, scalar.hp_val_struct(), sig2_f_val=shared_vec
    )
    np.testing.assert_allclose(predict_mean(remade, X_post_mat), predict_mean(scalar, X_post_mat), rtol=1e-10)
    # The file records the vector, and a verified load takes the same vector and refuses another.
    path = tmp_path / "per_point.h5"
    gp.save_precompute(path)
    cache_info = gpflash.peek_info(str(path))
    assert cache_info.has_sig2_f_val_vec and (cache_info.format_version, cache_info.format_minor_version) >= (1, 1)
    assert "per point" in cache_info.to_summary_string()
    verified = gpflash.GaussianProcess().load_posterior_verified(
        path, X_train_mat, f_val_train_vec, hp_val_struct, sig2_f_val=sig2_f_val_vec
    )
    np.testing.assert_array_equal(predict_mean(verified, X_post_mat), predict_mean(gp, X_post_mat))
    with pytest.raises(gpflash.InvalidInputError):
        gpflash.GaussianProcess().load_posterior_verified(
            path, X_train_mat, f_val_train_vec, hp_val_struct, sig2_f_val=2.0 * sig2_f_val_vec
        )
    # Refused: a wrong length, a 2-D array, a negative noise variance.
    with pytest.raises(gpflash.InvalidInputError, match="one noise variance per row"):
        gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, sig2_f_val=sig2_f_val_vec[:-1])
    with pytest.raises(gpflash.InvalidInputError, match="one noise variance per row"):
        gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, sig2_f_val=sig2_f_val_vec[:, None])
    with pytest.raises(gpflash.InvalidInputError, match="negative"):
        gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, sig2_f_val=-sig2_f_val_vec)


def test_fit_controls(data):
    # hp_val_init_struct starts the fit there: a fit stopped after one evaluation stays at a distinctive start, and
    # without it at another point. hp_sig2_k_fixed fixes the signal variance, here on noise-free data, where it would
    # otherwise be solved in closed form.
    X_train_mat, f_val_train_vec, _ = data
    optz_opts = make_optz_opts(gpflash.KernelId.SqExp)
    optz_opts.max_evals = 1
    start = gpflash.HpVal()
    start.hp_gamma_vec = [3.7, 0.45]
    start.hp_sig2_k = 0.8
    warm = (
        gpflash.GaussianProcess(optz_opts)
        .fit(X_train_mat, f_val_train_vec, sig2_f_val=0.01, hp_val_init_struct=start)
        .hp_val_struct()
    )
    np.testing.assert_allclose(warm.hp_gamma_vec, start.hp_gamma_vec, rtol=1e-12)
    assert warm.hp_sig2_k == pytest.approx(start.hp_sig2_k, rel=1e-12)
    cold = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, sig2_f_val=0.01).hp_val_struct()
    assert not np.allclose(cold.hp_gamma_vec, start.hp_gamma_vec, rtol=1e-3)
    optz_opts.max_evals = gpflash.OptzOptions().max_evals
    sig2_k_only_start = gpflash.HpVal()
    sig2_k_only_start.hp_sig2_k = 1.0  # set, so it is read, but without the hp_gamma_vec every fit searches
    with pytest.raises(gpflash.InvalidInputError, match=r"hp_val_init_struct\.hp_gamma_vec"):
        gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, hp_val_init_struct=sig2_k_only_start)
    optz_opts.hp_sig2_k_fixed = 2.5
    fixed = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec)
    assert fixed.hp_val_struct().hp_sig2_k == 2.5
    optz_opts.hp_sig2_k_fixed = 0.0
    with pytest.raises(gpflash.InvalidInputError, match="hp_sig2_k_fixed"):
        gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec)


def test_fixed_components(data):
    # hp_gamma_fixed_vec and hp_kern_extra_fixed_vec reach the fit: a fixed component comes back at its value, a
    # negative entry leaves its component free, a single entry broadcasts, and a malformed vector is refused. The
    # arrays are copied in, so a whole array is assigned.
    X_train_mat, f_val_train_vec, _ = data
    optz_opts = make_optz_opts(gpflash.KernelId.RatQuad)
    assert optz_opts.hp_gamma_fixed_vec.size == 0 and optz_opts.hp_kern_extra_fixed_vec.size == 0
    optz_opts.hp_gamma_fixed_vec = [-1.0, 0.7]
    optz_opts.hp_kern_extra_fixed_vec = [2.5]
    fixed = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, sig2_f_val=0.01).hp_val_struct()
    assert fixed.hp_gamma_vec[1] == 0.7
    assert fixed.hp_kern_extra_vec[0] == 2.5
    assert fixed.hp_gamma_vec[0] != 0.7
    optz_opts.hp_gamma_fixed_vec = [0.9]
    broadcast = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, sig2_f_val=0.01).hp_val_struct()
    np.testing.assert_array_equal(broadcast.hp_gamma_vec, [0.9, 0.9])
    optz_opts.hp_gamma_fixed_vec = [0.9, 0.9, 0.9]
    with pytest.raises(gpflash.InvalidInputError, match="hp_gamma_fixed_vec"):
        gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, sig2_f_val=0.01)
    optz_opts.hp_gamma_fixed_vec = []
    optz_opts.hp_kern_extra_fixed_vec = [0.0]
    with pytest.raises(gpflash.InvalidInputError, match="hp_kern_extra_fixed_vec"):
        gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, sig2_f_val=0.01)
    # Noise-free data solves hp_sig2_k in closed form, so fixing every hp_gamma component leaves nothing to search.
    optz_opts = make_optz_opts(gpflash.KernelId.SqExp)
    optz_opts.hp_gamma_fixed_vec = [0.9]
    with pytest.raises(gpflash.InvalidInputError, match="no hyperparameter to search"):
        gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec)


def test_start_candidates(data):
    # n_sampled_start_candidate reaches the fit: the warm start, the default start and each candidate cost one
    # value-only evaluation. Which start wins is checked in C++ (test_gpflash_fit_controls), not by comparing two fits.
    # With multistart, or without bounds, it is refused.
    X_train_mat, f_val_train_vec, _ = data
    poor_start = gpflash.HpVal()
    poor_start.hp_gamma_vec = [100.0, 100.0]
    optz_opts = make_optz_opts(gpflash.KernelId.SqExp)
    optz_opts.n_sampled_start_candidate = 8
    fitted = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, hp_val_init_struct=poor_start)
    assert fitted.mll_optz_result().n_total_mll_eval() >= optz_opts.n_sampled_start_candidate + 2
    for field_name, value in (("use_multistart", True), ("use_bounds", False)):
        refused_opts = gpflash.OptzOptions(optz_opts)
        setattr(refused_opts, field_name, value)
        with pytest.raises(gpflash.InvalidInputError, match="n_sampled_start_candidate"):
            gpflash.GaussianProcess(refused_opts).fit(X_train_mat, f_val_train_vec)


def _trace_bound_inputs(data, n_train):
    """The first n_train points as TrainingData, and a squared exponential model with the trace bound, whose nugget
    depends on the row count alone, so reserving m points gives the nugget of a build on n_train + m."""
    X_train_mat, f_val_train_vec, _ = data
    train_data = gpflash.TrainingData()
    train_data.X_ndim_ntrain_mat = np.asfortranarray(X_train_mat[:n_train].T)
    train_data.f_val_train_vec = f_val_train_vec[:n_train]
    train_data.sig2_f_val = 0.01
    hp_val_struct = gpflash.HpVal()
    hp_val_struct.hp_gamma_vec = np.full(X_train_mat.shape[1], 1.5)
    hp_val_struct.hp_sig2_k = 0.8
    model_opts = gpflash.ModelOptions()
    model_opts.kernel_id = gpflash.KernelId.SqExp
    model_opts.cond_max = 1e6
    model_opts.kmat_eig_max_ub_method = gpflash.EigMaxUbMethod.Trace
    return train_data, hp_val_struct, model_opts


def test_reserve_widens_the_posterior_nugget(data):
    # n_post_cond_obs_max is 0 by default, reaches the build, and the record keeps it.
    train_data, hp_val_struct, model_opts = _trace_bound_inputs(data, 12)
    assert gpflash.PosteriorBuildOptions().n_post_cond_obs_max == 0
    post_build_opts = gpflash.PosteriorBuildOptions()
    post_build_opts.n_post_cond_obs_max = 3
    posterior = gpflash.make_posterior(train_data, hp_val_struct, model_opts, post_build_opts)
    assert posterior.post_model_info().n_post_cond_obs_max == 3


def test_condition_on_observations(data):
    # Conditioning in place returns the posterior itself and matches a build on the enlarged data (no mean model, since
    # a build would re-solve its weights); keep_base_posterior returns a copy and leaves the base unchanged.
    _, _, X_post_mat = data
    train_data, hp_val_struct, model_opts = _trace_bound_inputs(data, 12)
    model_opts.has_mean_model_constant = False
    full_data, _, _ = _trace_bound_inputs(data, 15)
    obs_data = gpflash.TrainingData()
    obs_data.X_ndim_ntrain_mat = np.asfortranarray(full_data.X_ndim_ntrain_mat[:, 12:])
    obs_data.f_val_train_vec = full_data.f_val_train_vec[12:]
    obs_data.sig2_f_val = 0.01
    post_build_opts = gpflash.PosteriorBuildOptions()
    post_build_opts.n_post_cond_obs_max = 3

    base = gpflash.make_posterior(train_data, hp_val_struct, model_opts, post_build_opts)
    base_mean_vec = base.eval(X_post_mat.T).mean_post_vec
    kept = base.condition_on_observations(obs_data, keep_base_posterior=True)
    np.testing.assert_array_equal(base.eval(X_post_mat.T).mean_post_vec, base_mean_vec)
    assert base.n_cond_obs() == 0 and kept.n_cond_obs() == 3
    assert base.condition_on_observations(obs_data) is base

    reference = gpflash.make_posterior(full_data, hp_val_struct, model_opts)
    result, reference_result = base.eval(X_post_mat.T), reference.eval(X_post_mat.T)
    np.testing.assert_allclose(result.mean_post_vec, reference_result.mean_post_vec, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(result.var_post_vec, reference_result.var_post_vec, rtol=0.0, atol=1e-9)
    np.testing.assert_array_equal(kept.eval(X_post_mat.T).mean_post_vec, result.mean_post_vec)


def test_mean_model_var(data, tmp_path):
    # include_mean_model_var adds the uncertainty in the mean model weights: never below the variance without it, well
    # above it far from the data, it survives a save, and a conditioned posterior refuses it. Off by default.
    X_train_mat, f_val_train_vec, X_post_mat = data
    optz_opts = make_optz_opts()
    optz_opts.model_options.mean_model_degree_vec = [1]
    gp = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, sig2_f_val=1e-4)
    X_far_mat = np.array([[5.0, -4.0]])

    var_vec = gp.predict(X_post_mat).var_post_vec
    var_with_vec = gp.predict(X_post_mat, include_mean_model_var=True).var_post_vec
    assert np.all(var_with_vec >= var_vec - 1e-15) and np.any(var_with_vec > var_vec)
    far_with_val = gp.predict(X_far_mat, include_mean_model_var=True).var_post_vec[0]
    assert far_with_val > 1.1 * gp.predict(X_far_mat).var_post_vec[0]
    assert not gpflash.PosteriorOptions().include_mean_model_var

    path = str(tmp_path / "mean_model_var.h5")
    gp.save_precompute(path)
    assert gpflash.peek_info(path).has_mean_model_var_data
    loaded = gpflash.GaussianProcess.load_posterior(path)
    np.testing.assert_array_equal(loaded.predict(X_post_mat, include_mean_model_var=True).var_post_vec, var_with_vec)

    posterior = gpflash.make_posterior(
        _training_data(X_train_mat, f_val_train_vec), gp.hp_val_struct(), gp.optz_opts().model_options
    )
    assert posterior.has_mean_model_var_data()
    obs_data = _training_data(X_post_mat[:2], target(X_post_mat[:2]))
    posterior.condition_on_observations(obs_data)
    assert not posterior.has_mean_model_var_data()
    post_opts = gpflash.PosteriorOptions()
    post_opts.include_mean_model_var = True
    with pytest.raises(gpflash.InvalidInputError, match="include_mean_model_var"):
        posterior.eval(X_post_mat.T, post_opts)


def _training_data(X_mat, f_val_vec, sig2_f_val=1e-4):
    train_data = gpflash.TrainingData()
    train_data.X_ndim_ntrain_mat = np.asfortranarray(X_mat.T)
    train_data.f_val_train_vec = f_val_vec
    train_data.sig2_f_val = sig2_f_val
    return train_data


def test_n_post_cond_obs_max_through_gaussian_process(data, tmp_path):
    # fit, make_posterior and load_posterior_verified pass n_post_cond_obs_max to the build: the record keeps it, the
    # posterior takes that many observations, and a verified load needs the file's value, which enters the input hash.
    X_train_mat, f_val_train_vec, _ = data
    _, hp_val_struct, model_opts = _trace_bound_inputs(data, 12)
    model_opts.has_mean_model_constant = False
    optz_opts = gpflash.OptzOptions()
    optz_opts.model_options = model_opts
    gp = gpflash.GaussianProcess(optz_opts).make_posterior(
        X_train_mat[:12], f_val_train_vec[:12], hp_val_struct, sig2_f_val=0.01, n_post_cond_obs_max=3
    )
    assert gp.posterior().post_model_info().n_post_cond_obs_max == 3
    obs_data = gpflash.TrainingData()
    obs_data.X_ndim_ntrain_mat = np.asfortranarray(X_train_mat[12:15].T)
    obs_data.f_val_train_vec = f_val_train_vec[12:15]
    obs_data.sig2_f_val = 0.01
    gp.posterior().condition_on_observations(obs_data)
    assert gp.posterior().n_train() == 15

    fitted = gpflash.GaussianProcess(optz_opts).fit(
        X_train_mat, f_val_train_vec, sig2_f_val=0.01, n_post_cond_obs_max=2
    )
    assert fitted.posterior().post_model_info().n_post_cond_obs_max == 2
    path = tmp_path / "reserved.h5"
    fitted.save_precompute(path)
    verified = gpflash.GaussianProcess(optz_opts).load_posterior_verified(
        path, X_train_mat, f_val_train_vec, fitted.hp_val_struct(), sig2_f_val=0.01, n_post_cond_obs_max=2
    )
    assert verified.posterior().post_model_info().n_post_cond_obs_max == 2
    with pytest.raises(gpflash.InvalidInputError):
        gpflash.GaussianProcess(optz_opts).load_posterior_verified(
            path, X_train_mat, f_val_train_vec, fitted.hp_val_struct(), sig2_f_val=0.01
        )


def test_fit_terms_are_reported(data):
    # A fit exposes its mean model weights, ln|Sigma| and both nuggets, and its posterior's record carries the nuggets.
    # The values are checked in C++ (test_gpflash_fit_controls fit_terms_reported).
    X_train_mat, f_val_train_vec, _ = data
    optz_opts = make_optz_opts(gpflash.KernelId.SqExp)
    optz_opts.model_options.mean_model_degree_vec = [1]
    gp = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, sig2_f_val=0.01)
    mll_optz_result = gp.mll_optz_result()
    post_model_info = gp.posterior().post_model_info()
    # The constant and one linear column per dimension.
    assert mll_optz_result.hp_beta_vec.shape == (1 + X_train_mat.shape[1],)
    for fit_term in (mll_optz_result.ln_det_sigma, mll_optz_result.kmat_eta, mll_optz_result.mean_model_eta):
        assert isinstance(fit_term, float)
    assert post_model_info.kmat_eta == mll_optz_result.kmat_eta
    assert post_model_info.mean_model_eta == mll_optz_result.mean_model_eta


def test_rat_quad_and_multistart(data):
    X_train_mat, f_val_train_vec, _ = data
    optz_opts = make_optz_opts(gpflash.KernelId.RatQuad)
    optz_opts.use_multistart = True
    optz_opts.n_ind_optz = 3
    optz_opts.hypercube_sampling_seed = 11
    gp = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec)
    assert gp.mll_optz_result().n_ind_optz_run() == 3
    assert gp.hp_val_struct().hp_kern_extra_vec.shape == (1,)


def test_mean_models(data):
    X_train_mat, f_val_train_vec, _ = data
    zero_mean_opts = make_optz_opts()
    zero_mean_opts.model_options.has_mean_model_constant = False
    zero_mean = gpflash.GaussianProcess(zero_mean_opts).fit(X_train_mat, f_val_train_vec)
    assert zero_mean.hp_beta_vec().shape == (0,)
    linear_mean_opts = make_optz_opts()
    linear_mean_opts.model_options.mean_model_degree_vec = [1]
    linear_mean = gpflash.GaussianProcess(linear_mean_opts).fit(X_train_mat, f_val_train_vec)
    assert linear_mean.hp_beta_vec().shape == (3,)  # the constant, then one weight per dimension


def test_eval_mll_and_make_posterior_at_given_hyperparameters(gp, data):
    X_train_mat, f_val_train_vec, X_post_mat = data
    hp_val_struct = gp.hp_val_struct()
    model = gpflash.GaussianProcess(make_optz_opts(gpflash.KernelId.SqExp))
    mll_result = model.eval_mll(X_train_mat, f_val_train_vec, hp_val_struct, return_mll_gradient=True)
    assert mll_result.mll == pytest.approx(gp.mll())
    assert mll_result.mll_hp_grad_struct.d_mll_d_hp_gamma_vec.shape == (2,)
    model.make_posterior(X_train_mat, f_val_train_vec, hp_val_struct)
    with pytest.raises(RuntimeError, match="needs a fit"):
        model.mll_optz_result()
    # The same factorization built twice; on some BLAS builds (Accelerate on x86_64) the two differ by rounding.
    np.testing.assert_allclose(predict_mean(model, X_post_mat), predict_mean(gp, X_post_mat), rtol=1e-8)
    with pytest.raises(RuntimeError, match="fit"):
        model.to_summary_string()


def test_options_are_set_once(data):
    X_train_mat, f_val_train_vec, _ = data
    optz_opts = make_optz_opts(gpflash.KernelId.Matern32)
    optz_opts.numerical_optz_algorithm = gpflash.NumericalOptzAlgorithm.Ccsaq
    # A bound holds in the fit: the unbounded optimum is above 0.5 in both dimensions.
    optz_opts.hp_gamma_ub_vec = np.array([0.5])
    gp = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, sig2_f_val=1e-6)
    assert gp.kernel_id() == gpflash.KernelId.Matern32
    assert np.all(gp.hp_val_struct().hp_gamma_vec <= 0.5 * (1.0 + 1e-12))
    # The constructor copied the options, and optz_opts() returns a copy, so neither edit reaches the model.
    optz_opts.model_options.kernel_id = gpflash.KernelId.SqExp
    gp.optz_opts().model_options.kernel_id = gpflash.KernelId.SqExp
    assert gp.optz_opts().model_options.kernel_id == gpflash.KernelId.Matern32
    assert gpflash.GaussianProcess().optz_opts().model_options.kernel_id == gpflash.KernelId.Matern52


def test_save_and_load(gp, data, tmp_path):
    _, _, X_post_mat = data
    path = tmp_path / "gp.h5"
    gp.save_precompute(path, note="wrapper test")
    loaded = gpflash.GaussianProcess.load_posterior(path)
    assert loaded.kernel_id() == gpflash.KernelId.SqExp
    assert loaded.optz_opts().model_options.has_mean_model_constant
    loaded_prediction = loaded.predict(X_post_mat)
    expected_prediction = gp.predict(X_post_mat)
    np.testing.assert_array_equal(loaded_prediction.mean_post_vec, expected_prediction.mean_post_vec)
    np.testing.assert_array_equal(loaded_prediction.var_post_vec, expected_prediction.var_post_vec)
    assert loaded.hp_val_struct().hp_sig2_k == gp.hp_val_struct().hp_sig2_k
    with pytest.raises(RuntimeError, match="fit"):
        loaded.to_summary_string()


def test_load_restores_mean_model_constant(data, tmp_path):
    # The file records whether the mean model has a constant, so the loaded model's options say so too.
    X_train_mat, f_val_train_vec, _ = data
    path = tmp_path / "zero_mean.h5"
    optz_opts = make_optz_opts(gpflash.KernelId.SqExp)
    optz_opts.model_options.has_mean_model_constant = False
    gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec).save_precompute(path)
    loaded_opts = gpflash.GaussianProcess.load_posterior(path).optz_opts()
    assert loaded_opts.model_options.kernel_id == gpflash.KernelId.SqExp
    assert not loaded_opts.model_options.has_mean_model_constant


def test_load_posterior_verified(gp, data, tmp_path):
    X_train_mat, f_val_train_vec, X_post_mat = data
    path = tmp_path / "gp.h5"
    gp.save_precompute(path)
    verified = gpflash.GaussianProcess(make_optz_opts(gpflash.KernelId.SqExp)).load_posterior_verified(
        path, X_train_mat, f_val_train_vec, gp.hp_val_struct()
    )
    np.testing.assert_array_equal(predict_mean(verified, X_post_mat), predict_mean(gp, X_post_mat))
    with pytest.raises(gpflash.InvalidInputError):
        gpflash.GaussianProcess(make_optz_opts(gpflash.KernelId.SqExp)).load_posterior_verified(
            path, X_train_mat, f_val_train_vec + 1.0, gp.hp_val_struct()
        )


def test_mean_only_file_cannot_return_variance(gp, data, tmp_path):
    _, _, X_post_mat = data
    path = tmp_path / "mean_only.h5"
    gp.save_precompute(path, include_variance_data=False)
    loaded = gpflash.GaussianProcess.load_posterior(path)
    np.testing.assert_array_equal(predict_mean(loaded, X_post_mat), predict_mean(gp, X_post_mat))
    with pytest.raises(gpflash.InvalidInputError):
        loaded.predict(X_post_mat)  # the variance is asked for by default


def test_input_errors(gp, data):
    X_train_mat, f_val_train_vec, _ = data
    with pytest.raises(RuntimeError, match="no posterior"):
        gpflash.GaussianProcess().predict(X_train_mat)
    # Every bad input raises InvalidInputError, a ValueError, from either layer.
    with pytest.raises(gpflash.InvalidInputError, match="columns"):
        gp.predict(np.ones((3, 5)))
    with pytest.raises(gpflash.InvalidInputError, match="one value per row"):
        gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec[:-1])
    with pytest.raises(gpflash.InvalidInputError, match="sig2_f_val"):
        gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, sig2_f_val=float("nan"))
    with pytest.raises(gpflash.InvalidInputError, match="sig2_f_val"):
        gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, sig2_f_val=float("inf"))
    with pytest.raises(TypeError, match="parse_kernel_id"):
        gpflash.GaussianProcess("sq_exp")
    X_nan_mat = X_train_mat.copy()
    X_nan_mat[0, 0] = np.nan
    with pytest.raises(gpflash.InvalidInputError):
        gpflash.GaussianProcess().fit(X_nan_mat, f_val_train_vec)


def test_concurrent_predictions_agree(gp, data):
    # The GIL is released during a query, so threads overlap; each must still get the serial answer.
    _, _, X_post_mat = data
    expected = predict_mean(gp, X_post_mat)
    results = [None] * 8

    def worker(i_thread):
        results[i_thread] = predict_mean(gp, X_post_mat)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(results))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    # To rounding, as for a batch of one above: a race would move a mean by far more.
    for result in results:
        np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_concurrent_cache_calls_agree(data, tmp_path):
    # The GIL is released during cache calls too, which HDF5, not built thread-safe, only survives because GpFlash runs
    # them one at a time. Without that lock this fails or crashes, how often depending on the timing.
    X_train_mat, f_val_train_vec, X_post_mat = data
    optz_opts = make_optz_opts(gpflash.KernelId.SqExp)
    paths = [tmp_path / f"gp_{i_file}.h5" for i_file in range(4)]
    for i_file, path in enumerate(paths):
        gpflash.GaussianProcess(optz_opts).fit(X_train_mat, (1.0 + i_file) * f_val_train_vec).save_precompute(path)
    expected = [predict_mean(gpflash.GaussianProcess.load_posterior(path), X_post_mat) for path in paths]
    saved_gp = gpflash.GaussianProcess.load_posterior(paths[0])
    results = [[] for _ in paths]
    errors = []

    def load(i_file):
        for _ in range(10):
            results[i_file].append(predict_mean(gpflash.GaussianProcess.load_posterior(paths[i_file]), X_post_mat))

    def peek():
        for _ in range(10):
            for path in paths:
                assert gpflash.peek_info(str(path)).n_train == X_train_mat.shape[0]

    def save():
        for _ in range(10):
            saved_gp.save_precompute(tmp_path / "gp_saved.h5")

    def run(task, *args):
        try:
            task(*args)
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=run, args=(load, i_file)) for i_file in range(len(paths))]
    threads += [threading.Thread(target=run, args=(peek,)), threading.Thread(target=run, args=(save,))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    for result_list, expected_mean in zip(results, expected, strict=True):
        assert len(result_list) == 10
        for result in result_list:
            np.testing.assert_array_equal(result, expected_mean)
    gpflash.load_posterior(str(tmp_path / "gp_saved.h5"))


def test_mean_model_degree_must_be_whole():
    model_opts = gpflash.ModelOptions()
    with pytest.raises(ValueError, match="integers"):
        model_opts.mean_model_degree_vec = [1.9]
    model_opts.mean_model_degree_vec = [2.0, 1]
    np.testing.assert_array_equal(model_opts.mean_model_degree_vec, [2, 1])


def test_sample_post(gp, data):
    # Joint samples: (n_post, n_sample), reproducible from the seed, and from given standard normals the mean plus the
    # covariance's factor times them.
    _, _, X_post_mat = data
    X_post_mat = X_post_mat[:4]
    sample_mat = gp.sample_post(X_post_mat, 5, seed=3)
    assert sample_mat.shape == (4, 5)
    np.testing.assert_array_equal(sample_mat, gp.sample_post(X_post_mat, 5, seed=3))
    assert not np.array_equal(sample_mat, gp.sample_post(X_post_mat, 5, seed=4))

    posterior = gp.posterior()
    std_normal_mat = np.random.default_rng(0).standard_normal((4, 3))
    joint_post_opts = gpflash.JointPosteriorOptions()
    joint_post_opts.keep_gradient_data = False
    joint_post_result = posterior.eval_joint_post(X_post_mat.T, joint_post_opts).result()
    cov_mat = joint_post_result.cov_ngrouppoint_ngrouppoint_ngroup_cube[:, :, 0]
    expected_mat = joint_post_result.mean_ngrouppoint_ngroup_mat[:, :1] + np.linalg.cholesky(cov_mat) @ std_normal_mat
    np.testing.assert_allclose(posterior.calc_sample_post_mat(X_post_mat.T, std_normal_mat), expected_mat, atol=1e-10)
    X_ndim_njoint_ngroup_cube = np.asfortranarray(np.stack([X_post_mat.T, X_post_mat.T], axis=2))
    sample_cube = posterior.calc_sample_post_cube(X_ndim_njoint_ngroup_cube, 3, 7)
    assert sample_cube.shape == (4, 3, 2)
    with pytest.raises(gpflash.InvalidInputError, match="n_sample"):
        gp.sample_post(X_post_mat, 0)
