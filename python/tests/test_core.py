"""The binding layer: names, enums, struct fields, array conversion and error mapping."""

import copy
import threading
import time

import numpy as np
import pytest

import gpflash
from gpflash import _core


def test_version_matches_package_metadata():
    from importlib.metadata import version

    assert gpflash.__version__ == version("gpflash")


def test_enums_are_native():
    import enum

    for enum_type in (
        gpflash.KernelId,
        gpflash.EigMaxUbMethod,
        gpflash.NumericalOptzAlgorithm,
        gpflash.OptzStopReason,
        gpflash.SymmetryKind,
        gpflash.HpPriorKind,
    ):
        assert issubclass(enum_type, enum.Enum)
    assert gpflash.KernelId["SqExp"] is gpflash.KernelId.SqExp
    assert gpflash.KernelId(gpflash.KernelId.RatQuad.value) is gpflash.KernelId.RatQuad


def test_structs_print_their_fields():
    hp_val_struct = gpflash.HpVal()
    hp_val_struct.hp_gamma_vec = [1.0, 2.0]
    assert repr(hp_val_struct) == (
        "HpVal(hp_sig2_k=-1.0, hp_sig2_f_val=-1.0, hp_gamma_vec=[1.0, 2.0], hp_kern_extra_vec=[])"
    )
    train_data = gpflash.TrainingData()
    train_data.X_ntrain_ndim_mat = np.ones((7, 3))
    assert repr(train_data) == "TrainingData(n_dim=3, n_train=7, sig2_f_val=0.0)"


def test_structs_copy():
    # copy.deepcopy goes through the C++ copy constructor, so an object holding one copies, as GPyTorch's
    # get_fantasy_model copies a whole model; the copy is independent of the original.
    optz_opts = gpflash.OptzOptions()
    optz_opts.length_scale_prior = gpflash.HpPrior.log_normal(ln_mean=0.5, ln_stddev=1.0)
    optz_copy = copy.deepcopy(optz_opts)
    optz_copy.local_optz.max_evals = optz_opts.local_optz.max_evals + 1
    assert optz_copy.length_scale_prior.ln_mean == 0.5
    assert optz_opts.local_optz.max_evals != optz_copy.local_optz.max_evals
    optz_opts.hp_gamma.ub_vec = 10  # a number is one entry, which broadcasts
    assert optz_opts.hp_gamma.ub_vec.tolist() == [10.0] and optz_copy.hp_gamma.ub_vec.tolist() == [1e3]
    with pytest.raises(ValueError, match="read-only"):
        optz_opts.hp_gamma.ub_vec[0] = 5.0
    structs = (
        gpflash.HpVal(),
        gpflash.ModelOptions(),
        gpflash.TrainingData(),
        gpflash.PosteriorOptions(),
        gpflash.PosteriorBuildOptions(),
    )
    for struct in structs:
        assert type(copy.copy(struct)) is type(struct) and type(copy.deepcopy(struct)) is type(struct)


def test_kernel_names_round_trip():
    for kernel_id in gpflash.KernelId.__members__.values():
        assert gpflash.parse_kernel_id(gpflash.kernel_name(kernel_id)) == kernel_id
    assert gpflash.parse_kernel_id("matern_5_2") == gpflash.KernelId.Matern52


def test_unknown_kernel_raises_invalid_input():
    with pytest.raises(gpflash.InvalidInputError):
        gpflash.parse_kernel_id("not_a_kernel")
    # InvalidInputError is a ValueError, so either except clause catches it.
    with pytest.raises(ValueError):
        gpflash.parse_kernel_id("not_a_kernel")


def test_n_hp_kern_extra():
    assert gpflash.n_hp_kern_extra(gpflash.KernelId.SqExp, 3) == 0
    assert gpflash.n_hp_kern_extra(gpflash.KernelId.RatQuad, 3) == 1
    kernel = gpflash.KernelSpec("rat_quad") + gpflash.KernelSpec("sq_exp") * gpflash.KernelSpec("periodic", dims=[0, 2])
    assert gpflash.n_hp_kern_extra(kernel, 3) == 3  # of every factor


def test_defaults_match_cpp():
    model_opts = gpflash.ModelOptions()
    assert model_opts.kernel_spec == gpflash.KernelId.Matern52
    assert model_opts.cond_max == gpflash.COND_MAX_DEFAULT
    assert model_opts.has_mean_model_constant
    np.testing.assert_array_equal(model_opts.mean_model_degree_vec, [0])
    optz_opts = gpflash.OptzOptions()
    assert optz_opts.n_ind_optz == 1
    assert optz_opts.n_ind_optz_at_once == 1
    assert optz_opts.local_optz.algorithm == gpflash.NumericalOptzAlgorithm.Sqp
    assert optz_opts.length_scale_prior.kind == gpflash.HpPriorKind.None_
    hp_val_struct = gpflash.HpVal()
    assert hp_val_struct.hp_sig2_k < 0.0
    assert hp_val_struct.hp_gamma_vec.shape == (0,)


@pytest.mark.parametrize("name", ["sig2_f_val", "sig2_f_grad"])
def test_noise_field(name):
    # One field holds a number, an array of known variances or "estimate", and reads back as it was given.
    train_data = gpflash.TrainingData()
    assert getattr(train_data, name) == 0.0
    setattr(train_data, name, "estimate")
    assert getattr(train_data, name) == "estimate"
    assert f"{name}='estimate'" in repr(train_data) or name == "sig2_f_grad"  # shown only with gradient data
    setattr(train_data, name, [0.1, 0.2])
    np.testing.assert_array_equal(getattr(train_data, name), [0.1, 0.2])
    with pytest.raises(ValueError, match="read-only"):
        getattr(train_data, name)[0] = 0.3
    setattr(train_data, name, np.float64(0.01))
    assert getattr(train_data, name) == 0.01
    # Refused, leaving the field as it was.
    for bad_val, message in ((-1.0, "Use 'estimate'"), ("estimated", "one string"), (np.ones((2, 1)), "1-D array")):
        with pytest.raises(gpflash.InvalidInputError, match=message):
            setattr(train_data, name, bad_val)
    with pytest.raises(TypeError, match="must be real"):
        setattr(train_data, name, 1.0 + 1.0j)
    assert getattr(train_data, name) == 0.01


def test_hp_prior_factories():
    # Each names its kind and sets that kind's parameters, which the repr gives back.
    hp_prior = gpflash.HpPrior.log_normal(ln_mean=0.5, ln_stddev=2.0)
    assert (hp_prior.kind, hp_prior.ln_mean, hp_prior.ln_stddev) == (gpflash.HpPriorKind.LogNormal, 0.5, 2.0)
    assert repr(hp_prior) == "HpPrior.log_normal(ln_mean=0.5, ln_stddev=2.0)"
    hp_prior = gpflash.HpPrior.gamma(concentration=3.0, rate=6.0)
    assert (hp_prior.kind, hp_prior.concentration, hp_prior.rate) == (gpflash.HpPriorKind.Gamma, 3.0, 6.0)
    assert repr(hp_prior) == "HpPrior.gamma(concentration=3.0, rate=6.0)"
    hp_prior = gpflash.HpPrior.half_cauchy(scale=0.1)
    assert (hp_prior.kind, hp_prior.scale) == (gpflash.HpPriorKind.HalfCauchy, 0.1)
    assert repr(hp_prior) == "HpPrior.half_cauchy(scale=0.1)"
    hp_prior = gpflash.HpPrior.normal(mean=1.0, stddev=0.5)
    assert (hp_prior.kind, hp_prior.mean, hp_prior.stddev) == (gpflash.HpPriorKind.Normal, 1.0, 0.5)
    assert repr(hp_prior) == "HpPrior.normal(mean=1.0, stddev=0.5)"
    assert repr(gpflash.HpPrior()) == "HpPrior()"


def test_fit_with_prior_reports_the_log_prior():
    # A fit with a prior reports it, in the summary too, and a bad prior raises InvalidInputError.
    rng = np.random.default_rng(0)
    train_data = gpflash.TrainingData()
    train_data.X_ntrain_ndim_mat = rng.uniform(size=(20, 2))
    train_data.f_val_train_vec = np.sin(3.0 * train_data.X_ntrain_ndim_mat[:, 0])
    train_data.sig2_f_val = "estimate"
    optz_opts = gpflash.OptzOptions()
    optz_opts.hp_sig2_f_val.prior = gpflash.HpPrior.log_normal(ln_mean=-4.0, ln_stddev=1.0)
    mll_optz_result = gpflash.select_hp_with_max_mll(train_data, optz_opts)
    assert mll_optz_result.has_hp_prior()
    assert "ln prior" in mll_optz_result.to_summary_string()
    optz_opts.hp_sig2_f_val.prior.ln_stddev = 0.0
    with pytest.raises(gpflash.InvalidInputError, match=r"hp_sig2_f_val\.prior\.ln_stddev"):
        gpflash.select_hp_with_max_mll(train_data, optz_opts)


def test_array_fields_round_trip_and_are_copies():
    train_data = gpflash.TrainingData()
    X_ntrain_ndim_mat = np.arange(6.0).reshape(2, 3)
    train_data.X_ntrain_ndim_mat = X_ntrain_ndim_mat
    np.testing.assert_array_equal(train_data.X_ntrain_ndim_mat, X_ntrain_ndim_mat)
    # A value, not a view: editing what a getter returned leaves the struct unchanged.
    train_data.X_ntrain_ndim_mat[0, 0] = 99.0
    assert train_data.X_ntrain_ndim_mat[0, 0] == 0.0
    # Non-contiguous and integer inputs are converted.
    train_data.X_ntrain_ndim_mat = np.arange(12).reshape(3, 4)[::2, ::2]
    np.testing.assert_array_equal(train_data.X_ntrain_ndim_mat, [[0.0, 2.0], [8.0, 10.0]])


def test_array_field_rejects_wrong_rank():
    hp_val_struct = gpflash.HpVal()
    with pytest.raises(ValueError):
        hp_val_struct.hp_gamma_vec = np.ones((2, 2))
    train_data = gpflash.TrainingData()
    with pytest.raises(ValueError):
        train_data.X_ntrain_ndim_mat = np.ones(3)


def test_array_field_rejects_complex():
    # A cast to float64 would drop the imaginary part without an error.
    train_data = gpflash.TrainingData()
    with pytest.raises(TypeError, match="must be real"):
        train_data.X_ntrain_ndim_mat = np.ones((2, 3)) + 1j
    with pytest.raises(TypeError, match="must be real"):
        train_data.f_val_train_vec = np.ones(3, dtype=np.complex128)
    rng = np.random.default_rng(0)
    X_train_mat = rng.random((6, 2))
    f_val_train_vec = np.sin(X_train_mat.sum(axis=1))
    gp = gpflash.GaussianProcess()
    with pytest.raises(gpflash.InvalidInputError, match="X_train_mat must be real"):
        gp.fit(X_train_mat + 1j, f_val_train_vec)
    with pytest.raises(gpflash.InvalidInputError, match="f_val_train_vec must be real"):
        gp.fit(X_train_mat, f_val_train_vec + 0j)


def test_nested_options_are_edited_in_place():
    optz_opts = gpflash.OptzOptions()
    optz_opts.model_options.kernel_spec = gpflash.KernelId.SqExp
    optz_opts.model_options.symmetry_spec.is_even_symmetry = False
    assert optz_opts.model_options.kernel_spec == gpflash.KernelId.SqExp
    assert not optz_opts.model_options.symmetry_spec.is_even_symmetry


def test_copy_constructor_is_independent():
    model_opts = gpflash.ModelOptions()
    model_copy = gpflash.ModelOptions(model_opts)
    model_copy.kernel_spec = gpflash.KernelId.SqExp
    assert model_opts.kernel_spec == gpflash.KernelId.Matern52


def test_invalid_hyperparameters_raise_invalid_input():
    train_data = gpflash.TrainingData()
    train_data.X_ntrain_ndim_mat = np.random.default_rng(0).random((5, 2))
    train_data.f_val_train_vec = np.zeros(5)
    hp_val_struct = gpflash.HpVal()
    hp_val_struct.hp_gamma_vec = [1.0]  # n_dim is 2
    with pytest.raises(gpflash.InvalidInputError, match="hp_gamma_vec"):
        gpflash.eval_mll(train_data, hp_val_struct, gpflash.ModelOptions())


def test_exception_hierarchy():
    assert issubclass(gpflash.InvalidInputError, ValueError)
    assert issubclass(gpflash.NumericalFailureError, ArithmeticError)
    assert issubclass(gpflash.NotImplementedFeatureError, NotImplementedError)
    assert _core.InvalidInputError is gpflash.InvalidInputError


def test_queries_during_inplace_conditioning():
    # Queries release the GIL; conditioning in place takes the posterior lock exclusively, so a concurrent query sees
    # the posterior between two conditionings, never mid-change.
    rng = np.random.default_rng(3)
    n_train, n_cond, n_obs, n_reader = 200, 10, 5, 4

    def make_data(n_point):
        train_data = gpflash.TrainingData()
        train_data.X_ntrain_ndim_mat = rng.random((n_point, 2))
        train_data.f_val_train_vec = rng.random(n_point)
        train_data.sig2_f_val = 0.01
        return train_data

    hp_val_struct = gpflash.HpVal()
    hp_val_struct.hp_gamma_vec = [1.5, 1.5]
    hp_val_struct.hp_sig2_k = 0.8
    post_build_opts = gpflash.PosteriorBuildOptions()
    post_build_opts.n_post_cond_obs_max = n_cond * n_obs
    posterior = gpflash.make_posterior(make_data(n_train), hp_val_struct, gpflash.ModelOptions(), post_build_opts)
    X_post_mat = rng.random((100, 2))
    obs_list = [make_data(n_obs) for _ in range(n_cond)]

    # Every state the readers may see, from copies conditioned the same way.
    expected = [posterior.eval(X_post_mat).var_post_vec]
    stage = posterior
    for obs_data in obs_list:
        stage = stage.condition_on_observations(obs_data)
        expected.append(stage.eval(X_post_mat).var_post_vec)

    done = threading.Event()
    n_bad, n_read = [0] * n_reader, [0] * n_reader

    def reader(i_thread):
        while not done.is_set():
            n_read[i_thread] += 1
            try:
                var_vec = posterior.eval(X_post_mat).var_post_vec
                n_bad[i_thread] += not any(np.allclose(var_vec, exp, rtol=1e-12, atol=0.0) for exp in expected)
            except (gpflash.InvalidInputError, RuntimeError):  # a size check that read the posterior mid-change
                n_bad[i_thread] += 1

    threads = [threading.Thread(target=reader, args=(i,)) for i in range(n_reader)]
    for thread in threads:
        thread.start()
    while min(n_read) == 0:  # every reader querying, so the conditionings overlap their queries
        time.sleep(1e-4)
    for obs_data in obs_list:
        posterior.condition_on_observations_inplace(obs_data)
    done.set()
    for thread in threads:
        thread.join()
    assert posterior.n_cond_obs() == n_cond * n_obs and n_bad == [0] * n_reader
    np.testing.assert_allclose(posterior.eval(X_post_mat).var_post_vec, expected[-1], rtol=1e-12, atol=0.0)


def test_metric_grad():
    # Along a scaling of input l the metric's derivative is hp_gamma's, d hp_gamma_l = dM_ll / 2 at M = I.
    rng = np.random.default_rng(0)
    train_data = gpflash.TrainingData()
    train_data.X_ntrain_ndim_mat = 2.0 * rng.random((10, 3))
    train_data.f_val_train_vec = np.sin(train_data.X_ntrain_ndim_mat @ [2.0, 1.0, -0.5])
    hp_val_struct = gpflash.HpVal()
    hp_val_struct.hp_gamma_vec = np.ones(3)
    model_opts = gpflash.ModelOptions()
    model_opts.kmat_eig_max_ub_method = gpflash.EigMaxUbMethod.Trace
    mll_result = gpflash.eval_mll_with_metric_grad(train_data, hp_val_struct, model_opts)
    mll_hp_grad = mll_result.mll_hp_grad_struct
    d_mll_d_metric_mat = mll_hp_grad.d_mll_d_metric_ndim_ndim_mat
    assert d_mll_d_metric_mat.shape == (3, 3)
    assert np.array_equal(d_mll_d_metric_mat, d_mll_d_metric_mat.T)
    assert 2.0 * np.diag(d_mll_d_metric_mat) == pytest.approx(mll_hp_grad.d_mll_d_hp_gamma_vec, rel=1e-9)
    assert mll_result.mll == gpflash.eval_mll(train_data, hp_val_struct, model_opts).mll

    hp_val_struct.hp_gamma_vec = [1.0, 2.0, 1.0]
    with pytest.raises(gpflash.NotImplementedFeatureError):
        gpflash.eval_mll_with_metric_grad(train_data, hp_val_struct, model_opts)
