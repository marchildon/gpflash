"""The GaussianProcess wrapper: NumPy (n_points, n_dim) layout, fitting, prediction, saving."""

import threading
import warnings

import numpy as np
import pytest

import gpflash

Z_MAX = 5.0  # posterior standard deviations a held-out prediction may miss by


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
    optz_opts.model_options.kernel_spec = kernel_id
    return optz_opts


def predict_mean(gp, X_post_mat):
    return gp.predict(X_post_mat, return_var=False).mean_post_vec


def test_noise_free_fit_interpolates(gp, data):
    # Nearly, not exactly: the nugget D that keeps K factorizable, sized from cond_max, smooths the fit. At a training
    # point the miss is exactly D [Sigma^-1 r]_i, which leave-one-out gives as D residual / (var + D). The miss is
    # D times a solve, so it agrees to eps cond(Sigma) of its own size.
    X_train_mat, f_val_train_vec, _ = data
    prediction = gp.predict(X_train_mat)
    leave_one_out_result = gp.calc_leave_one_out()
    nugget_noise_vec = leave_one_out_result.nugget_noise_vec
    miss_ref_vec = (
        nugget_noise_vec * leave_one_out_result.residual_vec / (leave_one_out_result.var_post_vec + nugget_noise_vec)
    )
    Sigma = gp.posterior().eval_prior(X_train_mat).cov_prior_mat + np.diag(nugget_noise_vec)
    rounding_tol = 10.0 * np.finfo(np.float64).eps * np.linalg.cond(Sigma)
    np.testing.assert_allclose(
        f_val_train_vec - prediction.mean_post_vec,
        miss_ref_vec,
        rtol=0.0,
        atol=rounding_tol * np.abs(miss_ref_vec).max(),
    )
    assert np.all(prediction.var_post_vec < 1e-6)


def test_predicts_held_out_points(gp, data):
    # Model error, bounded in posterior standard deviations; measured at most 1.1 here.
    _, _, X_post_mat = data
    prediction = gp.predict(X_post_mat)
    z_vec = (prediction.mean_post_vec - target(X_post_mat)) / np.sqrt(prediction.var_post_vec)
    assert np.abs(z_vec).max() < Z_MAX


@pytest.mark.parametrize(
    ("x_spread_method", "x_scale_vec"),
    [
        (gpflash.XSpreadMethod.StdDev, None),
        (gpflash.XSpreadMethod.PercentileRange, None),
        (gpflash.XSpreadMethod.Mad, None),
        (gpflash.XSpreadMethod.None_, [2.0**13, 2.0**-13]),
    ],
)
def test_x_spread_fits_scaled_inputs(data, x_spread_method, x_scale_vec):
    # Inputs scaled per dimension by 2^13 and 2^-13 need hp_gamma outside its default bounds; with a spread they are
    # read relative to it, no hp_gamma ends on one, the fit records the spread, and the model predicts held-out points
    # as the unscaled fit does (test_predicts_held_out_points), in the inputs' units: measured at most 1.03 standard
    # deviations; with the option off, both hp_gamma end on a bound and the miss is 8.3.
    X_train_mat, f_val_train_vec, X_post_mat = data
    scale_vec = np.array([2.0**13, 2.0**-13])
    optz_opts = make_optz_opts()
    optz_opts.x_spread_method = x_spread_method
    if x_scale_vec is not None:
        optz_opts.x_scale_vec = x_scale_vec
    gp = gpflash.GaussianProcess(optz_opts).fit(X_train_mat * scale_vec, f_val_train_vec)
    assert gp.optz_opts().x_spread_method == x_spread_method

    mll_optz_result = gp.mll_optz_result()
    x_spread_vec = mll_optz_result.x_spread_vec
    assert x_spread_vec.shape == (2,) and np.all(x_spread_vec > 0.0)
    if x_scale_vec is not None:
        np.testing.assert_array_equal(x_spread_vec, x_scale_vec)
    assert not np.any(mll_optz_result.calc_at_bound_flags_vec(mll_optz_result.idx_best())[:2])

    prediction = gp.predict(X_post_mat * scale_vec)
    z_vec = (prediction.mean_post_vec - target(X_post_mat)) / np.sqrt(prediction.var_post_vec)
    assert np.abs(z_vec).max() < Z_MAX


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
    everything = gp.predict(X_post_mat, return_mean_grad=True, return_var_grad=True)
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
    train_data.X_ntrain_ndim_mat = X_train_mat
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
    np.testing.assert_allclose(predict_mean(gp, X_post_mat), core_posterior.eval(X_post_mat).mean_post_vec, rtol=1e-9)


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
        X_post_mat[:3], return_mean=False, return_var=False, return_mean_grad=True, return_var_grad=True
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
    X_wrong_mat = np.hstack([X_post_mat, X_post_mat])
    with pytest.raises(gpflash.InvalidInputError, match="X_npost_ndim_mat"):
        gp.posterior().eval(X_wrong_mat, post_opts)
    post_opts.return_mean = post_opts.return_var = False
    with pytest.raises(gpflash.InvalidInputError, match="X_npost_ndim_mat"):
        gp.posterior().eval(X_wrong_mat, post_opts)


def test_hyperparameters_and_fit(gp):
    hp_val_struct = gp.hp_val_struct()
    assert hp_val_struct.hp_sig2_k > 0.0
    assert hp_val_struct.hp_sig2_f_val < 0.0  # unset: noise-free data has none to estimate
    assert hp_val_struct.hp_gamma_vec.shape == (2,)
    assert hp_val_struct.hp_kern_extra_vec.shape == (0,)
    assert gp.hp_beta_vec().shape == (1,)
    assert gp.mll() == pytest.approx(gp.mll_optz_result().mll())
    assert gp.kernel_spec() == gpflash.KernelId.SqExp
    assert "marginal log lik" in gp.to_summary_string()
    assert repr(gp) == "<GaussianProcess kernel=sq_exp, with a posterior>"
    assert repr(hp_val_struct).startswith("HpVal(hp_sig2_k=")


# An odd model of data that is not odd can end hp_gamma on its upper bound; only the queries are tested here.
@pytest.mark.filterwarnings("ignore:The fit left hp_gamma")
def test_far_query_with_symmetry(data):
    # A finite query far enough out that its squared norm overflows is clamped like any distance, the mirrored one
    # included, so it gets the prior mean and a finite variance rather than NaN.
    X_train_mat, f_val_train_vec, _ = data
    X_far_mat = np.array([[0.5, 1e155], [1e155, 0.5]])
    for kernel_id in (gpflash.KernelId.Matern52, gpflash.KernelId.Matern32, gpflash.KernelId.RatQuad):
        for is_even_symmetry in (True, False):
            optz_opts = make_optz_opts(kernel_id)
            optz_opts.model_options.symmetry_spec.mirror_sign_vec = np.array([1.0, -1.0])
            optz_opts.model_options.symmetry_spec.is_even_symmetry = is_even_symmetry
            optz_opts.model_options.has_mean_model_constant = is_even_symmetry  # an odd model's mean has no constant
            prediction = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec).predict(X_far_mat)
            assert np.all(np.isfinite(prediction.mean_post_vec))
            assert np.all(np.isfinite(prediction.var_post_vec))


def test_target_in_small_units(data):
    # The variance bounds scale with the residual variance, and are raised to the smallest variance a posterior accepts,
    # so a target in small units fits and predicts; one whose bounds lie wholly below that floor is refused by name.
    X_train_mat, f_val_train_vec, X_post_mat = data
    prediction = (
        gpflash.GaussianProcess().fit(X_train_mat, 1e-9 * f_val_train_vec, sig2_f_val="estimate").predict(X_post_mat)
    )
    assert np.all(np.isfinite(prediction.mean_post_vec)) and np.all(prediction.var_post_vec >= 0.0)
    with pytest.raises(gpflash.InvalidInputError, match="Rescale f_val_train_vec"):
        gpflash.GaussianProcess().fit(X_train_mat, 1e-12 * f_val_train_vec, sig2_f_val="estimate")


def test_fit_on_default_gamma_bound_warns():
    # With x_spread_method None_, inputs far from unit spread put hp_gamma on a default bound: every dimension on the
    # lower one when the inputs are wide, on the upper one when they are narrow. Unit-spread inputs leave both bounds
    # alone, and so does the default, which reads them relative to the spread.
    rng = np.random.default_rng(0)
    X_train_mat = rng.random((40, 2))
    f_val_train_vec = np.sin(3.0 * X_train_mat[:, 0]) + X_train_mat[:, 1] ** 2
    optz_opts = gpflash.OptzOptions()
    optz_opts.x_spread_method = gpflash.XSpreadMethod.None_
    for x_scale, bound_name in ((1e5, "lower bound"), (1e-5, "upper bound")):
        with pytest.warns(UserWarning, match=f"default {bound_name}.*x_spread_method"):
            gpflash.GaussianProcess(optz_opts).fit(x_scale * X_train_mat, f_val_train_vec)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec)
        gpflash.GaussianProcess().fit(1e5 * X_train_mat, f_val_train_vec)
        gpflash.GaussianProcess().fit(1e-5 * X_train_mat, f_val_train_vec)


def test_fit_on_constant_values_warns(data):
    # Constant values leave the kernel nothing to fit, so hp_sig2_k ends on its lower bound; the fit says so.
    X_train_mat, _, _ = data
    with pytest.warns(UserWarning, match="f_val_train_vec is constant"):
        gpflash.GaussianProcess().fit(X_train_mat, np.full(X_train_mat.shape[0], 2.5))


def test_fit_result_members_are_copies(gp):
    # The fit result's struct members are read-only, so setting a field of one edits a copy, never the result.
    mll_optz_result = gp.mll_optz_result()
    hp_sig2_k = mll_optz_result.hp_val_struct.hp_sig2_k
    mll_optz_result.hp_val_struct.hp_sig2_k = 2.0 * hp_sig2_k
    mll_optz_result.model_options.cond_max = 7.0
    assert mll_optz_result.hp_val_struct.hp_sig2_k == hp_sig2_k
    assert mll_optz_result.model_options.cond_max != 7.0
    assert gp.hp_val_struct().hp_sig2_k == hp_sig2_k


def test_hp_val_struct_is_a_copy(gp):
    hp_val_struct = gp.hp_val_struct()
    hp_val_struct.hp_sig2_k = 123.0
    assert gp.hp_val_struct().hp_sig2_k != 123.0


def test_estimated_noise_var():
    rng = np.random.default_rng(1)
    X_train_mat = rng.random((60, 1))
    f_val_train_vec = np.sin(6.0 * X_train_mat[:, 0]) + 0.1 * rng.standard_normal(60)
    gp = gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, sig2_f_val="estimate")
    hp_sig2_f_val = gp.hp_val_struct().hp_sig2_f_val
    assert 1e-3 < hp_sig2_f_val < 1e-1
    # A posterior made at those hyperparameters, with the noise variance still estimated, reports the same one.
    remade = gpflash.GaussianProcess().make_posterior(
        X_train_mat, f_val_train_vec, gp.hp_val_struct(), sig2_f_val="estimate"
    )
    assert remade.hp_val_struct().hp_sig2_f_val == pytest.approx(hp_sig2_f_val, rel=1e-10)
    # Evaluating the MLL under another noise case leaves the posterior, and so the reported noise variance, as it was.
    # hp_sig2_f_val is set only when sig2_f_val < 0 asks for an estimate; C++ refuses it otherwise.
    noise_free_hp_val_struct = gp.hp_val_struct()
    noise_free_hp_val_struct.hp_sig2_f_val = -1.0
    remade.eval_mll(X_train_mat, f_val_train_vec, noise_free_hp_val_struct, sig2_f_val=0.0)
    assert remade.hp_val_struct().hp_sig2_f_val == pytest.approx(hp_sig2_f_val, rel=1e-10)
    noise_free = gpflash.GaussianProcess().make_posterior(X_train_mat, f_val_train_vec, noise_free_hp_val_struct)
    noise_free.eval_mll(X_train_mat, f_val_train_vec, gp.hp_val_struct(), sig2_f_val="estimate")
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
    with pytest.raises(gpflash.InvalidInputError, match="One noise variance per point"):
        gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, sig2_f_val=sig2_f_val_vec[:-1])
    with pytest.raises(gpflash.InvalidInputError, match="1-D array"):
        gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, sig2_f_val=sig2_f_val_vec[:, None])
    with pytest.raises(gpflash.InvalidInputError, match="negative"):
        gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, sig2_f_val=-sig2_f_val_vec)


def test_fit_controls(data):
    # hp_val_init_struct starts the fit there: a fit stopped after one evaluation stays at a distinctive start, and
    # without it at another point. hp_sig2_k.fixed_val_vec fixes the signal variance, here on noise-free data, where it
    # would otherwise be solved in closed form.
    X_train_mat, f_val_train_vec, _ = data
    optz_opts = make_optz_opts(gpflash.KernelId.SqExp)
    optz_opts.local_optz.max_evals = 1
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
    optz_opts.local_optz.max_evals = gpflash.OptzOptions().local_optz.max_evals
    sig2_k_only_start = gpflash.HpVal()
    sig2_k_only_start.hp_sig2_k = 1.0  # set, so it is read, but without the hp_gamma_vec every fit searches
    with pytest.raises(gpflash.InvalidInputError, match=r"hp_val_init_struct\.hp_gamma_vec"):
        gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, hp_val_init_struct=sig2_k_only_start)
    optz_opts.hp_sig2_k.fixed_val_vec = 2.5
    fixed = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec)
    assert fixed.hp_val_struct().hp_sig2_k == 2.5
    # Its eval_mll holds hp_sig2_k as the fit did, so it gives the fit's MLL; the bare call solves it instead.
    assert fixed.mll_optz_result().is_hp_sig2_k_fixed()
    fixed_mll = fixed.eval_mll(X_train_mat, f_val_train_vec, fixed.hp_val_struct()).mll
    assert fixed_mll == pytest.approx(fixed.mll(), rel=1e-11)
    train_data = gpflash.TrainingData()
    train_data.X_ntrain_ndim_mat = np.asarray(X_train_mat)
    train_data.f_val_train_vec = np.asarray(f_val_train_vec)
    model_opts = fixed.optz_opts().model_options
    held_mll = gpflash.eval_mll(train_data, fixed.hp_val_struct(), model_opts, is_hp_sig2_k_fixed=True).mll
    assert held_mll == pytest.approx(fixed_mll, rel=1e-11)
    # Without the hold, noise-free data has hp_sig2_k solved: the MLL's maximum over it, so another value and a higher
    # MLL.
    solved_mll_result = gpflash.eval_mll(train_data, fixed.hp_val_struct(), model_opts)
    assert solved_mll_result.hp_sig2_k != 2.5 and solved_mll_result.mll > fixed_mll
    optz_opts.hp_sig2_k.fixed_val_vec = 0.0
    with pytest.raises(gpflash.InvalidInputError, match=r"hp_sig2_k\.fixed_val_vec"):
        gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec)


def test_fixed_components(data):
    # hp_gamma.fixed_val_vec and hp_kern_extra.fixed_val_vec reach the fit: a fixed component comes back at its value,
    # idx_fixed_vec leaves the others free, a single entry broadcasts, and a malformed vector is refused. The arrays are
    # copied in, so a whole array is assigned.
    X_train_mat, f_val_train_vec, _ = data
    optz_opts = make_optz_opts(gpflash.KernelId.RatQuad)
    assert optz_opts.hp_gamma.fixed_val_vec.size == 0 and optz_opts.hp_kern_extra.fixed_val_vec.size == 0
    optz_opts.hp_gamma.fixed_val_vec = [0.7]
    optz_opts.hp_gamma.idx_fixed_vec = [1]
    np.testing.assert_array_equal(optz_opts.hp_gamma.idx_fixed_vec, [1])
    optz_opts.hp_kern_extra.fixed_val_vec = [2.5]
    fixed = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, sig2_f_val=0.01).hp_val_struct()
    assert fixed.hp_gamma_vec[1] == 0.7
    assert fixed.hp_kern_extra_vec[0] == 2.5
    assert fixed.hp_gamma_vec[0] != 0.7
    optz_opts.hp_gamma.idx_fixed_vec = [2]
    with pytest.raises(gpflash.InvalidInputError, match=r"hp_gamma\.idx_fixed_vec"):
        gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, sig2_f_val=0.01)
    with pytest.raises(ValueError, match="idx_fixed_vec"):
        optz_opts.hp_gamma.idx_fixed_vec = [-1]
    optz_opts.hp_gamma.idx_fixed_vec = []
    optz_opts.hp_gamma.fixed_val_vec = [0.9]
    broadcast = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, sig2_f_val=0.01).hp_val_struct()
    np.testing.assert_array_equal(broadcast.hp_gamma_vec, [0.9, 0.9])
    # With every component of a block fixed, its bounds and start are not read, so empty or invalid ones are accepted.
    optz_opts.hp_gamma.lb_vec = []
    optz_opts.hp_gamma.ub_vec = []
    optz_opts.hp_kern_extra.lb_vec = []
    optz_opts.hp_kern_extra.ub_vec = []
    optz_opts.hp_kern_extra.init_val_vec = -1.0
    unread = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, sig2_f_val=0.01).hp_val_struct()
    np.testing.assert_array_equal(unread.hp_gamma_vec, [0.9, 0.9])
    assert unread.hp_kern_extra_vec[0] == 2.5
    optz_opts = make_optz_opts(gpflash.KernelId.RatQuad)
    optz_opts.hp_gamma.fixed_val_vec = [0.9]
    optz_opts.hp_kern_extra.fixed_val_vec = [2.5]
    optz_opts.hp_gamma.fixed_val_vec = [0.9, 0.9, 0.9]
    with pytest.raises(gpflash.InvalidInputError, match=r"hp_gamma\.fixed_val_vec"):
        gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, sig2_f_val=0.01)
    optz_opts.hp_gamma.fixed_val_vec = []
    optz_opts.hp_kern_extra.fixed_val_vec = [0.0]
    with pytest.raises(gpflash.InvalidInputError, match=r"hp_kern_extra\.fixed_val_vec"):
        gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, sig2_f_val=0.01)
    # Noise-free data solves hp_sig2_k in closed form, so fixing every hp_gamma component leaves nothing to search.
    optz_opts = make_optz_opts(gpflash.KernelId.SqExp)
    optz_opts.hp_gamma.fixed_val_vec = [0.9]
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
    for field_name, value in (("n_ind_optz", 2), ("use_bounds", False)):
        refused_opts = gpflash.OptzOptions(optz_opts)
        setattr(refused_opts, field_name, value)
        with pytest.raises(gpflash.InvalidInputError, match="n_sampled_start_candidate"):
            gpflash.GaussianProcess(refused_opts).fit(X_train_mat, f_val_train_vec)


def _trace_bound_inputs(data, n_train):
    """The first n_train points as TrainingData, and a squared exponential model with the trace bound, whose nugget
    depends on the row count alone, so reserving m points gives the nugget of a build on n_train + m."""
    X_train_mat, f_val_train_vec, _ = data
    train_data = gpflash.TrainingData()
    train_data.X_ntrain_ndim_mat = X_train_mat[:n_train]
    train_data.f_val_train_vec = f_val_train_vec[:n_train]
    train_data.sig2_f_val = 0.01
    hp_val_struct = gpflash.HpVal()
    hp_val_struct.hp_gamma_vec = np.full(X_train_mat.shape[1], 1.5)
    hp_val_struct.hp_sig2_k = 0.8
    model_opts = gpflash.ModelOptions()
    model_opts.kernel_spec = gpflash.KernelId.SqExp
    model_opts.cond_max = 1e6
    model_opts.kmat_eig_max_ub_method = gpflash.EigMaxUbMethod.Trace
    return train_data, hp_val_struct, model_opts


def test_reserve_widens_the_posterior_nugget(data):
    # n_post_cond_obs_max is 0 by default, reaches the build, widens its nugget, and the record keeps it.
    train_data, hp_val_struct, model_opts = _trace_bound_inputs(data, 12)
    assert gpflash.PosteriorBuildOptions().n_post_cond_obs_max == 0
    post_build_opts = gpflash.PosteriorBuildOptions()
    post_build_opts.n_post_cond_obs_max = 3
    posterior = gpflash.make_posterior(train_data, hp_val_struct, model_opts, post_build_opts)
    assert posterior.post_model_info().n_post_cond_obs_max == 3
    # The room widens the kernel nugget over the one a build without it gets.
    no_room_posterior = gpflash.make_posterior(train_data, hp_val_struct, model_opts)
    assert posterior.post_model_info().kmat_eta > no_room_posterior.post_model_info().kmat_eta > 0.0


def test_condition_on_observations(data):
    # The conditioned posterior is a new one, which leaves its base unchanged. Conditioning in place gives the same
    # posterior, which matches a build on the enlarged data (no mean model, since a build would re-solve its weights).
    _, _, X_post_mat = data
    train_data, hp_val_struct, model_opts = _trace_bound_inputs(data, 12)
    model_opts.has_mean_model_constant = False
    full_data, _, _ = _trace_bound_inputs(data, 15)
    obs_data = gpflash.TrainingData()
    obs_data.X_ntrain_ndim_mat = full_data.X_ntrain_ndim_mat[12:]
    obs_data.f_val_train_vec = full_data.f_val_train_vec[12:]
    obs_data.sig2_f_val = 0.01
    post_build_opts = gpflash.PosteriorBuildOptions()
    post_build_opts.n_post_cond_obs_max = 3

    base = gpflash.make_posterior(train_data, hp_val_struct, model_opts, post_build_opts)
    base_mean_vec = base.eval(X_post_mat).mean_post_vec
    conditioned = base.condition_on_observations(obs_data)
    np.testing.assert_array_equal(base.eval(X_post_mat).mean_post_vec, base_mean_vec)
    assert base.n_cond_obs() == 0 and conditioned.n_cond_obs() == 3
    base.condition_on_observations_inplace(obs_data)
    assert base.n_cond_obs() == 3

    reference = gpflash.make_posterior(full_data, hp_val_struct, model_opts)
    result, reference_result = base.eval(X_post_mat), reference.eval(X_post_mat)
    np.testing.assert_allclose(result.mean_post_vec, reference_result.mean_post_vec, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(result.var_post_vec, reference_result.var_post_vec, rtol=0.0, atol=1e-9)
    np.testing.assert_array_equal(conditioned.eval(X_post_mat).mean_post_vec, result.mean_post_vec)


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
    posterior.condition_on_observations_inplace(obs_data)
    assert not posterior.has_mean_model_var_data()
    post_opts = gpflash.PosteriorOptions()
    post_opts.include_mean_model_var = True
    with pytest.raises(gpflash.InvalidInputError, match="include_mean_model_var"):
        posterior.eval(X_post_mat, post_opts)


def _training_data(X_mat, f_val_vec, sig2_f_val=1e-4):
    train_data = gpflash.TrainingData()
    train_data.X_ntrain_ndim_mat = X_mat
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
    obs_data.X_ntrain_ndim_mat = X_train_mat[12:15]
    obs_data.f_val_train_vec = f_val_train_vec[12:15]
    obs_data.sig2_f_val = 0.01
    gp.posterior().condition_on_observations_inplace(obs_data)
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
    optz_opts.n_ind_optz = 3
    optz_opts.hypercube_sampling_seed = 11
    gp = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec)
    assert gp.mll_optz_result().n_ind_optz_run() == 3
    assert gp.hp_val_struct().hp_kern_extra_vec.shape == (1,)


def test_multistart_at_once(data):
    # Several optimizations at once reach what they reach one after another, from the same starts.
    X_train_mat, f_val_train_vec, _ = data
    optz_opts = make_optz_opts()
    optz_opts.n_ind_optz = 4
    one_by_one = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec)
    optz_opts.n_ind_optz_at_once = 4
    at_once = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec)
    assert at_once.mll_optz_result().n_ind_optz_run() == 4
    assert at_once.mll() == pytest.approx(one_by_one.mll(), rel=1e-6)
    optz_opts.n_ind_optz_at_once = 0
    with pytest.raises(gpflash.InvalidInputError, match="n_ind_optz_at_once"):
        gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec)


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
    mll_result = model.eval_mll(X_train_mat, f_val_train_vec, hp_val_struct, return_mll_grad=True)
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
    optz_opts.local_optz.algorithm = gpflash.NumericalOptzAlgorithm.Ccsaq
    # A bound holds in the fit: the unbounded optimum is above 0.5 in both dimensions.
    optz_opts.hp_gamma.ub_vec = np.array([0.5])
    gp = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, sig2_f_val=1e-6)
    assert gp.kernel_spec() == gpflash.KernelId.Matern32
    assert np.all(gp.hp_val_struct().hp_gamma_vec <= 0.5 * (1.0 + 1e-12))
    # The constructor copied the options, and optz_opts() returns a copy, so neither edit reaches the model.
    optz_opts.model_options.kernel_spec = gpflash.KernelId.SqExp
    gp.optz_opts().model_options.kernel_spec = gpflash.KernelId.SqExp
    assert gp.optz_opts().model_options.kernel_spec == gpflash.KernelId.Matern32
    assert gpflash.GaussianProcess().optz_opts().model_options.kernel_spec == gpflash.KernelId.Matern52


def test_save_and_load(gp, data, tmp_path):
    _, _, X_post_mat = data
    path = tmp_path / "gp.h5"
    gp.save_precompute(path, note="wrapper test")
    loaded = gpflash.GaussianProcess.load_posterior(path)
    assert loaded.kernel_spec() == gpflash.KernelId.SqExp
    assert loaded.optz_opts().model_options.has_mean_model_constant
    loaded_prediction = loaded.predict(X_post_mat)
    expected_prediction = gp.predict(X_post_mat)
    np.testing.assert_array_equal(loaded_prediction.mean_post_vec, expected_prediction.mean_post_vec)
    np.testing.assert_array_equal(loaded_prediction.var_post_vec, expected_prediction.var_post_vec)
    assert loaded.hp_val_struct().hp_sig2_k == gp.hp_val_struct().hp_sig2_k
    with pytest.raises(RuntimeError, match="fit"):
        loaded.to_summary_string()


def test_load_keeps_the_estimated_noise(data, tmp_path):
    # The file records that the noise was estimated, so the loaded model reports it as the fit does; a known noise
    # stays unset in both.
    X_train_mat, f_val_train_vec, _ = data
    for sig2_f_val, is_estimated in (("estimate", True), (1e-4, False)):
        gp = gpflash.GaussianProcess(make_optz_opts()).fit(X_train_mat, f_val_train_vec, sig2_f_val=sig2_f_val)
        path = tmp_path / "noise.h5"
        gp.save_precompute(path)
        loaded = gpflash.GaussianProcess.load_posterior(path)
        assert loaded.posterior().post_model_info().is_sig2_f_val_estimated == is_estimated
        assert loaded.hp_val_struct().hp_sig2_f_val == gp.hp_val_struct().hp_sig2_f_val
        assert (gp.hp_val_struct().hp_sig2_f_val > 0.0) == is_estimated


def test_load_restores_model_options(data, tmp_path):
    # The file records the model options, so the loaded model holds them: its eval_mll evaluates the fitted model, and
    # load_posterior_verified accepts the file on it.
    X_train_mat, f_val_train_vec, _ = data
    path = tmp_path / "model_options.h5"
    optz_opts = make_optz_opts(gpflash.KernelId.SqExp)
    model_opts = optz_opts.model_options
    model_opts.has_mean_model_constant = False
    model_opts.mean_model_degree_vec = np.array([1, 2], dtype=np.uint64)
    model_opts.cond_max = 1e6
    model_opts.kmat_eig_max_ub_method = gpflash.EigMaxUbMethod.Trace
    model_opts.mean_model_eig_max_ub_method = gpflash.EigMaxUbMethod.Gershgorin
    model_opts.symmetry_spec.mirror_sign_vec = np.array([1.0, -1.0])
    model_opts.symmetry_spec.is_even_symmetry = True
    fitted = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec)
    fitted.save_precompute(path)

    loaded = gpflash.GaussianProcess.load_posterior(path)
    loaded_opts = loaded.optz_opts().model_options
    assert loaded_opts.kernel_spec == gpflash.KernelId.SqExp
    assert not loaded_opts.has_mean_model_constant
    np.testing.assert_array_equal(loaded_opts.mean_model_degree_vec, [1, 2])
    assert loaded_opts.cond_max == 1e6
    assert loaded_opts.kmat_eig_max_ub_method == gpflash.EigMaxUbMethod.Trace
    assert loaded_opts.mean_model_eig_max_ub_method == gpflash.EigMaxUbMethod.Gershgorin
    np.testing.assert_array_equal(loaded_opts.symmetry_spec.mirror_sign_vec, [1.0, -1.0])
    assert loaded_opts.symmetry_spec.is_even_symmetry
    hp_val_struct = fitted.hp_val_struct()
    # To rounding: the two evaluations may sum in a different order, which moves the MLL by about 1e-16 relative. Each
    # option, restored wrongly, moves it by at least 1e-8 relative (the mean model's eigenvalue bound), so rel = 1e-12
    # lies far from both.
    assert loaded.eval_mll(X_train_mat, f_val_train_vec, hp_val_struct).mll == pytest.approx(
        fitted.eval_mll(X_train_mat, f_val_train_vec, hp_val_struct).mll, rel=1e-12
    )
    loaded.load_posterior_verified(path, X_train_mat, f_val_train_vec, hp_val_struct)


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
    # Invalid data is named as that, before the hash would call it data the file was not built from.
    X_nan_mat = X_train_mat.copy()
    X_nan_mat[0, 0] = np.nan
    with pytest.raises(gpflash.InvalidInputError, match="non-finite"):
        gpflash.GaussianProcess(make_optz_opts(gpflash.KernelId.SqExp)).load_posterior_verified(
            path, X_nan_mat, f_val_train_vec, gp.hp_val_struct()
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
    with pytest.raises(TypeError, match="kernel_spec"):
        gpflash.GaussianProcess("sq_exp")
    X_nan_mat = X_train_mat.copy()
    X_nan_mat[0, 0] = np.nan
    with pytest.raises(gpflash.InvalidInputError):
        gpflash.GaussianProcess().fit(X_nan_mat, f_val_train_vec)
    # A flag or a count of the wrong type is refused, as the core's own fields refuse it, rather than converted: the
    # string "False" would read as true, and a count of 2.9 as 2.
    with pytest.raises(TypeError):
        gp.predict(X_train_mat, return_var="False")
    with pytest.raises(TypeError):
        gp.sample_post(X_train_mat[:3], 2, include_mean_model_var="False")
    with pytest.raises(TypeError):
        gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, n_post_cond_obs_max=2.9)
    with pytest.raises(TypeError):
        gp.make_sample_paths(2.5)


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
    with pytest.raises(ValueError, match="integers"):
        model_opts.mean_model_power_nterm_ndim_mat = [[0.5, 1.0]]


def test_mean_model_products_with_given_weights(data, tmp_path):
    # The mean 2 x_0^2 - 0.5 x_0 x_1 with its weights given: the kernel then fits what is left, so far from the data the
    # prediction is that mean. A saved file keeps both options.
    X_train_mat, f_val_train_vec, _ = data
    power_mat = np.array([[2, 0], [1, 1]])
    hp_beta_vec = np.array([2.0, -0.5])
    optz_opts = gpflash.OptzOptions()
    model_opts = optz_opts.model_options
    model_opts.has_mean_model_constant = False
    model_opts.mean_model_power_nterm_ndim_mat = power_mat
    model_opts.hp_beta_fixed_vec = hp_beta_vec
    gp = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec)
    path = str(tmp_path / "mean_model_products.h5")
    gp.save_precompute(path)
    loaded = gpflash.GaussianProcess.load_posterior(path)

    X_far_mat = np.array([[1e4, 2e4]])  # k_* underflows to 0 here, so nothing but the mean is left
    mean_ref_val = 2.0 * X_far_mat[0, 0] ** 2 - 0.5 * X_far_mat[0, 0] * X_far_mat[0, 1]
    for model in (gp, loaded):
        assert model.predict(X_far_mat).mean_post_vec[0] == pytest.approx(mean_ref_val, rel=1e-12)
        loaded_opts = model.optz_opts().model_options
        np.testing.assert_array_equal(loaded_opts.mean_model_power_nterm_ndim_mat, power_mat)
        np.testing.assert_array_equal(loaded_opts.hp_beta_fixed_vec, hp_beta_vec)
    cache_info = gpflash.peek_info(path)
    assert cache_info.n_mean_model_term == 2 and cache_info.has_fixed_mean_model_weights


def test_sample_post(gp, data):
    # Joint samples: (n_post, n_sample), reproducible from the seed, and from given standard normals the mean plus the
    # covariance's factor times them.
    _, _, X_post_mat = data
    X_post_mat = X_post_mat[:4]
    sample_mat = gp.sample_post(X_post_mat, 5, seed=3)
    assert sample_mat.shape == (4, 5)
    np.testing.assert_array_equal(sample_mat, gp.sample_post(X_post_mat, 5, seed=3))
    assert not np.array_equal(sample_mat, gp.sample_post(X_post_mat, 5, seed=4))

    # Each sampling option reaches the covariance: the nugget, and the mean model variance, which the fixture's constant
    # mean model makes nonzero. The joint posterior with the same options gives the covariance to compare with.
    #
    # The samples are the mean, of order 1, plus a covariance factor whose entries are of order 1e-4 here. The two
    # routes agree to rounding at the mean's scale, of order 1e-16; sample_atol sits far above that, and far below what
    # each option changes the samples by (at least 1e-7, checked below), so a sampler that ignored an option fails.
    sample_atol = 1e-10
    posterior = gp.posterior()
    std_normal_mat = np.random.default_rng(0).standard_normal((4, 3))
    sample_by_option_list = []
    for add_cov_nugget, include_mean_model_var in ((True, False), (False, False), (True, True)):
        joint_post_opts = gpflash.JointPosteriorOptions()
        joint_post_opts.keep_grad_data = False
        joint_post_opts.add_cov_nugget = add_cov_nugget
        joint_post_opts.include_mean_model_var = include_mean_model_var
        joint_post_result = posterior.eval_joint_post(X_post_mat, joint_post_opts).result()
        cov_mat = joint_post_result.cov_ngroup_ngrouppoint_ngrouppoint_cube[0]
        expected_mat = joint_post_result.mean_ngroup_ngrouppoint_mat.T + np.linalg.cholesky(cov_mat) @ std_normal_mat
        post_sample_opts = gpflash.PosteriorSampleOptions()
        post_sample_opts.add_cov_nugget = add_cov_nugget
        post_sample_opts.include_mean_model_var = include_mean_model_var
        sample_by_option_mat = posterior.calc_sample_post_mat(X_post_mat, std_normal_mat, post_sample_opts)
        np.testing.assert_allclose(sample_by_option_mat, expected_mat, rtol=0.0, atol=sample_atol)
        sample_by_option_list.append(sample_by_option_mat)
    # Each option moves the samples by far more than sample_atol, so the comparison above can tell them apart: a
    # sampler that ignored one would miss the other covariance's samples by this much. Rounding alone could not.
    assert np.abs(sample_by_option_list[0] - sample_by_option_list[1]).max() > 10.0 * sample_atol
    assert np.abs(sample_by_option_list[0] - sample_by_option_list[2]).max() > 10.0 * sample_atol
    # The wrapper passes include_mean_model_var through.
    without_mean_model_var_mat = gp.sample_post(X_post_mat, 3, seed=5)
    with_mean_model_var_mat = gp.sample_post(X_post_mat, 3, seed=5, include_mean_model_var=True)
    assert np.abs(with_mean_model_var_mat - without_mean_model_var_mat).max() > 10.0 * sample_atol
    # By group: (n_group, n_joint, n_sample). Each group from its standard normals is the same as on its own.
    X_ngroup_njoint_ndim_cube = np.stack([X_post_mat, X_post_mat[::-1]])
    assert posterior.calc_sample_post_cube(X_ngroup_njoint_ndim_cube, 5, 7).shape == (2, 4, 5)
    std_normal_cube = np.stack([std_normal_mat, 2.0 * std_normal_mat])
    sample_cube = posterior.calc_sample_post_cube(X_ngroup_njoint_ndim_cube, std_normal_cube)
    for i_group in range(2):
        group_sample_mat = posterior.calc_sample_post_mat(X_ngroup_njoint_ndim_cube[i_group], std_normal_cube[i_group])
        np.testing.assert_allclose(sample_cube[i_group], group_sample_mat, rtol=0.0, atol=sample_atol)
    with pytest.raises(gpflash.InvalidInputError, match="n_sample"):
        gp.sample_post(X_post_mat, 0)


def test_sample_paths_are_the_posterior_s(gp, data):
    # GaussianProcess.make_sample_paths passes its arguments on and returns the posterior's PosteriorSamplePaths.
    _, _, X_post_mat = data
    sample_paths = gp.make_sample_paths(3, seed=1, n_fourier_term=64)
    sample_path_opts = gpflash.SamplePathOptions()
    sample_path_opts.n_fourier_term = 64
    expected_mat = gp.posterior().make_sample_paths(3, 1, sample_path_opts).eval(X_post_mat)
    np.testing.assert_array_equal(sample_paths.eval(X_post_mat), expected_mat)
    with pytest.raises(gpflash.InvalidInputError, match="columns"):
        sample_paths.eval(X_post_mat[:, :1])
    with pytest.raises(ValueError, match=r"Reshape to \(n_post, 1\)"):
        sample_paths.eval(X_post_mat[0])


def test_include_noise(data):
    # Every layer passes include_noise on: the variance of a new measurement is the function's plus the noise variance,
    # here the fit's estimate. The numerics are tested in C++.
    X_train_mat, f_val_train_vec, X_post_mat = data
    noisy_vec = f_val_train_vec + 0.1 * np.random.default_rng(0).standard_normal(len(f_val_train_vec))
    gp = gpflash.GaussianProcess(make_optz_opts()).fit(X_train_mat, noisy_vec, sig2_f_val="estimate")
    sig2_f_val = gp.hp_val_struct().hp_sig2_f_val
    assert sig2_f_val > 1e-4
    var_vec = gp.predict(X_post_mat).var_post_vec
    noise_var_vec = gp.predict(X_post_mat, include_noise=True).var_post_vec
    np.testing.assert_allclose(noise_var_vec, var_vec + sig2_f_val, rtol=1e-12)
    # A sample's difference is the noise's: the two covariances differ, and the standard normals do not.
    sample_mat = gp.sample_post(X_post_mat, 3, seed=5)
    assert np.abs(gp.sample_post(X_post_mat, 3, seed=5, include_noise=True) - sample_mat).max() > 1e-3 * sig2_f_val**0.5

    gp.fit(X_train_mat, noisy_vec, sig2_f_val=np.linspace(0.01, 0.02, len(noisy_vec)))
    with pytest.raises(gpflash.InvalidInputError, match="noise variance per point"):
        gp.predict(X_post_mat, include_noise=True)


def test_leave_one_out_is_the_posterior_s(gp):
    # GaussianProcess.calc_leave_one_out is its posterior's.
    np.testing.assert_array_equal(
        gp.calc_leave_one_out().residual_vec, gp.posterior().calc_leave_one_out().residual_vec
    )


def test_fit_at_the_variance_floor_builds_its_posterior():
    # Noise alone, of a variance near the smallest accepted, so the signal variance ends at its lower bound.
    rng = np.random.default_rng(0)
    gp = gpflash.GaussianProcess().fit(rng.random((60, 2)), 1e-10 * rng.standard_normal(60), sig2_f_val="estimate")
    assert gp.hp_val_struct().hp_sig2_k < 2e-20
    assert np.isfinite(gp.predict(rng.random((3, 2))).var_post_vec).all()


def test_missing_cache_file_raises_file_access_error(tmp_path):
    with pytest.raises(gpflash.FileAccessError, match="cannot open"):
        gpflash.load_posterior(str(tmp_path / "missing.h5"))
    assert issubclass(gpflash.FileAccessError, gpflash.InvalidInputError)
