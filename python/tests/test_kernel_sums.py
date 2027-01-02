"""Sums and products of kernels from Python: the KernelSpec class, and each layer passing the terms and weights on. The
numerics are tested in C++."""

import pickle

import numpy as np
import pytest

import gpflash
from gpflash import GaussianProcess, KernelId, KernelSpec

N_DIM, N_TRAIN, N_POST = 3, 30, 5
KERNEL_NAME = "matern_5_2[0,1] + sq_exp[2] * periodic[0]"
# The same evaluation in another layer or after a reload, so equal up to a last-place rounding.
SAME_RTOL = 1e-12


def make_kernel() -> KernelSpec:
    product = KernelSpec(KernelId.SqExp, dims=[2]) * KernelSpec("periodic", dims=[0])
    return KernelSpec("matern_5_2", dims=[0, 1]) + product


def make_optz_opts() -> gpflash.OptzOptions:
    optz_opts = gpflash.OptzOptions()
    optz_opts.model_options.kernel_spec = make_kernel()
    return optz_opts


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    X_train_mat = rng.uniform(-1.0, 1.0, (N_TRAIN, N_DIM))
    f_val_train_vec = np.sin(3.0 * X_train_mat[:, 0]) + X_train_mat[:, 1] ** 2 + 0.5 * np.cos(X_train_mat[:, 2])
    return X_train_mat, f_val_train_vec, rng.uniform(-1.0, 1.0, (N_POST, N_DIM))


@pytest.fixture(scope="module")
def gp(data):
    X_train_mat, f_val_train_vec, _ = data
    return GaussianProcess(make_optz_opts()).fit(X_train_mat, f_val_train_vec, sig2_f_val=1e-3)


def to_structure(kernel_spec):
    return [(f.idx_term, f.kernel_id, f.idx_dim_vec.tolist()) for f in kernel_spec.kern_factor_vec()]


def test_kernel_builds_terms():
    assert to_structure(make_kernel()) == [
        (0, KernelId.Matern52, [0, 1]),
        (1, KernelId.SqExp, [2]),
        (1, KernelId.Periodic, [0]),
    ]
    assert make_kernel().n_term() == 2
    assert to_structure(KernelSpec("rat_quad")) == [(0, KernelId.RatQuad, [])]


def test_kernel_is_a_value():
    kernel = make_kernel()
    assert kernel == make_kernel() and hash(kernel) == hash(make_kernel())
    assert kernel != KernelSpec("matern_5_2")
    assert eval(repr(kernel)) == kernel
    assert pickle.loads(pickle.dumps(kernel)) == kernel


def test_a_kernel_by_name_id_or_spec():
    """Every place that takes a kernel takes all three, and names the kernels when it does not know one."""
    for kernel in ("rat_quad", KernelId.RatQuad, KernelSpec("rat_quad")):
        model_opts = gpflash.ModelOptions()
        model_opts.kernel_spec = kernel
        assert model_opts.kernel_spec == GaussianProcess(kernel_spec=kernel).kernel_spec() == KernelSpec("rat_quad")
        assert model_opts.kernel_spec.kernel_id() == KernelId.RatQuad
        assert gpflash.kernel_name(kernel) == "rat_quad"
    with pytest.raises(gpflash.InvalidInputError, match=r"unknown kernel 'rbf'.*sq_exp"):
        GaussianProcess(kernel_spec="rbf")


def test_kernel_spec_replaces_the_options_kernel():
    optz_opts = make_optz_opts()
    assert GaussianProcess(optz_opts, kernel_spec="sq_exp").kernel_spec() == KernelSpec("sq_exp")
    assert optz_opts.model_options.kernel_spec == make_kernel()


@pytest.mark.parametrize("dims", [[], [1, 0], [0, 0], [-1]])
def test_kernel_refuses_dims(dims):
    with pytest.raises(gpflash.InvalidInputError, match="list of inputs"):
        KernelSpec("sq_exp", dims=dims)


def test_kernel_refuses_a_sum_in_a_product():
    kernel_sum = KernelSpec("sq_exp") + KernelSpec("matern_5_2")
    for multiply in (lambda: kernel_sum * KernelSpec("periodic"), lambda: KernelSpec("periodic") * kernel_sum):
        with pytest.raises(gpflash.InvalidInputError, match=r"A \* C \+ B \* C"):
            multiply()


def test_kernel_refuses_other_types():
    for combine in (lambda: KernelSpec("sq_exp") + 1.0, lambda: 2.0 * KernelSpec("sq_exp")):
        with pytest.raises(TypeError):
            combine()
    with pytest.raises(TypeError):
        KernelSpec(3)


def test_fit_reports_its_kernel(gp):
    hp_val_struct = gp.hp_val_struct()
    assert gpflash.calc_idx_dim_of_hp_gamma_vec(gp.kernel_spec(), N_DIM).tolist() == [0, 1, 2, 0]
    assert hp_val_struct.hp_gamma_vec.size == 4
    assert hp_val_struct.hp_kern_extra_vec.size == 1
    assert hp_val_struct.hp_kern_weight_vec.size == 1
    assert f"hp_kern_weight_vec={hp_val_struct.hp_kern_weight_vec.tolist()}" in repr(hp_val_struct)
    assert gp.mll_optz_result().calc_hp_at_bound_struct().hp_kern_weight_at_bound_vec.size == 1
    assert gp.kernel_name() == gpflash.kernel_name(make_kernel()) == KERNEL_NAME
    assert KERNEL_NAME in repr(gp)
    assert KERNEL_NAME in repr(gp.posterior().post_model_info())
    kernel_spec = gp.posterior().post_model_info().kernel_spec
    assert kernel_spec == gp.kernel_spec() == GaussianProcess(kernel_spec=make_kernel()).kernel_spec() == make_kernel()
    assert kernel_spec.is_sum_of_products()
    with pytest.raises(gpflash.InvalidInputError):
        kernel_spec.kernel_id()


def test_given_hyperparameters_reach_the_model(gp, data):
    X_train_mat, f_val_train_vec, X_post_mat = data
    same_gp = GaussianProcess(make_optz_opts()).make_posterior(
        X_train_mat, f_val_train_vec, gp.hp_val_struct(), sig2_f_val=1e-3
    )
    np.testing.assert_allclose(
        same_gp.predict(X_post_mat).mean_post_vec, gp.predict(X_post_mat).mean_post_vec, rtol=SAME_RTOL
    )


def test_fixed_weight_is_held(data):
    X_train_mat, f_val_train_vec, _ = data
    optz_opts = make_optz_opts()
    optz_opts.hp_kern_weight.fixed_val_vec = [0.4]
    gp = GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, sig2_f_val=1e-3)
    np.testing.assert_allclose(gp.hp_val_struct().hp_kern_weight_vec, [0.4], rtol=SAME_RTOL)


def test_gradient_enhanced_with_some_derivatives(data):
    """Derivatives at some points in some inputs: the mean follows the data, whose noise is small."""
    X_train_mat, f_val_train_vec, _ = data
    f_grad_train_mat = np.column_stack((3.0 * np.cos(3.0 * X_train_mat[:8, 0]), 2.0 * X_train_mat[:8, 1]))
    gp = GaussianProcess(make_optz_opts()).fit(
        X_train_mat,
        f_val_train_vec,
        sig2_f_val=1e-6,
        f_grad_train_mat=f_grad_train_mat,
        sig2_f_grad=1e-6,
        n_train_w_der=8,
        n_der=2,
    )
    prediction = gp.predict(X_train_mat[:8], return_mean_grad=True)
    np.testing.assert_allclose(prediction.mean_post_vec, f_val_train_vec[:8], atol=0.05)
    np.testing.assert_allclose(prediction.d_mean_post_d_x_post_mat[:, :2], f_grad_train_mat, atol=0.2)


def test_save_and_load(gp, data, tmp_path):
    X_train_mat, _, X_post_mat = data
    train_data = gpflash.TrainingData()
    train_data.X_ntrain_ndim_mat = X_train_mat
    path = gpflash.calc_default_cache_path(gp.kernel_spec(), train_data, str(tmp_path))
    gp.save_precompute(path)
    loaded_gp = GaussianProcess.load_posterior(path)
    assert loaded_gp.kernel_name() == KERNEL_NAME
    assert loaded_gp.optz_opts().model_options.kernel_spec == make_kernel()
    np.testing.assert_array_equal(loaded_gp.hp_val_struct().hp_kern_weight_vec, gp.hp_val_struct().hp_kern_weight_vec)
    np.testing.assert_allclose(
        loaded_gp.predict(X_post_mat).var_post_vec, gp.predict(X_post_mat).var_post_vec, rtol=SAME_RTOL
    )
    assert gpflash.peek_kernel_spec(path) == make_kernel()


def test_warning_names_the_input(data):
    """An entry of hp_gamma_vec is not an input's index in a sum of products: the warning names the input."""
    X_train_mat, _, _ = data
    optz_opts = gpflash.OptzOptions()
    kernel = KernelSpec("matern_5_2", dims=[0, 1]) * KernelSpec("rat_quad", dims=[1, 2])
    optz_opts.model_options.kernel_spec = kernel
    optz_opts.x_spread_method = gpflash.XSpreadMethod.None_
    # A function of input 2 alone, in units that put its best hp_gamma, the last entry, near twice the upper bound.
    X_small_mat = X_train_mat * np.array([1.0, 1.0, 1e-3])
    hp_val_init_struct = gpflash.HpVal()
    hp_val_init_struct.hp_gamma_vec = [0.01, 0.01, 0.01, 500.0]
    hp_val_init_struct.hp_kern_extra_vec = [1.0]
    hp_val_init_struct.hp_sig2_k = 1.0
    with pytest.warns(UserWarning, match=r"dimension\(s\) \[2\]"):
        GaussianProcess(optz_opts).fit(
            X_small_mat, np.sin(4.0 * X_train_mat[:, 2]), sig2_f_val=1e-6, hp_val_init_struct=hp_val_init_struct
        )


def test_sample_paths(gp, data):
    """The paths' mean is the posterior mean, within 5 standard errors."""
    _, _, X_post_mat = data
    n_path = 400
    path_val_mat = gp.make_sample_paths(n_path, n_fourier_term=256).eval(X_post_mat)  # (n_post, n_path)
    mean_vec = gp.predict(X_post_mat).mean_post_vec
    std_err_vec = path_val_mat.std(axis=1) / np.sqrt(n_path)
    assert np.all(np.abs(path_val_mat.mean(axis=1) - mean_vec) < 5.0 * std_err_vec)

    linear_gp = GaussianProcess(kernel_spec=KernelSpec("sq_exp") + KernelSpec("linear", dims=[0]))
    linear_gp.fit(data[0], data[1], sig2_f_val=1e-3)
    with pytest.raises(gpflash.NotImplementedFeatureError, match="linear"):
        linear_gp.make_sample_paths(2)


def test_sklearn_regressor(data):
    pytest.importorskip("sklearn")
    from sklearn.base import clone

    from gpflash.sklearn import GpFlashRegressor

    X_train_mat, f_val_train_vec, X_post_mat = data
    regressor = clone(GpFlashRegressor(kernel=make_kernel(), sig2_f_val=1e-3)).fit(X_train_mat, f_val_train_vec)
    assert regressor.gp_.kernel_name() == KERNEL_NAME
    loaded_regressor = pickle.loads(pickle.dumps(regressor))
    np.testing.assert_allclose(loaded_regressor.predict(X_post_mat), regressor.predict(X_post_mat), rtol=SAME_RTOL)


def test_torch_mll_gradient(gp, data):
    """gpflash.torch.eval_mll passes the weights on, and returns each block's gradient to its own tensor."""
    torch = pytest.importorskip("torch")
    from gpflash.torch import eval_mll

    X_train_mat, f_val_train_vec, _ = data
    train_data = gpflash.TrainingData()
    train_data.X_ntrain_ndim_mat = X_train_mat
    train_data.f_val_train_vec = f_val_train_vec
    train_data.sig2_f_val = 1e-3
    model_opts = make_optz_opts().model_options
    hp_val_struct = gp.hp_val_struct()
    hp_val_struct.hp_kern_weight_vec = 1.3 * hp_val_struct.hp_kern_weight_vec  # away from the optimum
    tensor_by_name = {
        name: torch.tensor(np.array(getattr(hp_val_struct, name)), dtype=torch.float64, requires_grad=True)
        for name in ("hp_gamma_vec", "hp_kern_extra_vec", "hp_kern_weight_vec", "hp_sig2_k")
    }
    mll = eval_mll(train_data, model_opts, **tensor_by_name)
    mll.backward()

    mll_result = gpflash.eval_mll(train_data, hp_val_struct, model_opts, return_mll_grad=True)
    np.testing.assert_allclose(mll.item(), mll_result.mll, rtol=SAME_RTOL)
    for name, hp_tensor in tensor_by_name.items():
        np.testing.assert_allclose(
            hp_tensor.grad.numpy(), getattr(mll_result.mll_hp_grad_struct, f"d_mll_d_{name}"), rtol=SAME_RTOL
        )
