"""gpflash.openmdao.GpFlashSurrogate in a MetaModelUnStructuredComp: the predictions and partials are GaussianProcess's,
for scalar, array and vectorized outputs, the options reach the fit, and an optimization finds the minimum. The numerics
are GaussianProcess's, tested elsewhere."""

import numpy as np
import pytest

pytest.importorskip("openmdao")

import openmdao.api as om

import gpflash
from gpflash.openmdao import GpFlashSurrogate

N_TRAIN = 30
# Central differences of the mean, whose error is truncation at this step.
FD_STEP = 1e-4
FD_RTOL = 1e-5


@pytest.fixture(scope="module")
def data():
    """Points (x, y_0, y_1), a scalar output with its gradient, and an output with two entries."""
    X_train_mat = np.random.default_rng(3).random((N_TRAIN, 3))
    x, y_0, y_1 = X_train_mat.T
    f_val_vec = np.sin(3.0 * x) + y_0 * y_1
    f_grad_mat = np.column_stack([3.0 * np.cos(3.0 * x), y_1, y_0])
    return X_train_mat, f_val_vec, f_grad_mat, np.column_stack([f_val_vec, np.exp(-x) * y_0])


def make_problem(data, default_surrogate, vec_size=1, **f_kwargs):
    """The component with inputs x, a scalar, and y, two entries, and outputs f, a scalar, and g, two entries."""
    X_train_mat, f_val_vec, _, g_val_mat = data
    comp = om.MetaModelUnStructuredComp(vec_size=vec_size, default_surrogate=default_surrogate)
    y_shape = (2,) if vec_size == 1 else (vec_size, 2)
    comp.add_input("x", np.zeros(vec_size), training_data=X_train_mat[:, 0])
    comp.add_input("y", np.zeros(y_shape), training_data=X_train_mat[:, 1:])
    comp.add_output("f", np.zeros(vec_size), training_data=f_val_vec, **f_kwargs)
    comp.add_output("g", np.zeros(y_shape), training_data=g_val_mat)
    prob = om.Problem(reports=False)
    prob.model.add_subsystem("comp", comp, promotes=["*"])
    prob.setup()
    return prob, comp


# The queries GpFlashSurrogate makes: with the variance, the mean is summed another way and rounds differently.
def predict_mean(gp, x_post_vec):
    return gp.predict([x_post_vec], return_var=False).mean_post_vec[0]


def predict_mean_grad_vec(gp, x_post_vec):
    return gp.predict(
        [x_post_vec], return_mean=False, return_var=False, return_mean_grad=True
    ).d_mean_post_d_x_post_mat[0]


def run_at(prob, X_post_mat):
    prob.set_val("x", X_post_mat[:, 0])
    prob.set_val("y", X_post_mat[:, 1:].reshape(prob.get_val("y").shape))
    prob.run_model()


@pytest.mark.parametrize("vec_size", [1, 4])
def test_outputs_and_partials_are_the_gaussian_process(data, vec_size):
    X_train_mat, _, _, g_val_mat = data
    X_post_mat = np.random.default_rng(5).random((vec_size, 3))
    prob, _ = make_problem(data, GpFlashSurrogate(), vec_size)
    run_at(prob, X_post_mat)
    totals = prob.compute_totals(of=["f", "g"], wrt=["x", "y"])

    # One query at a time, as OpenMDAO evaluates them, so that the two agree exactly.
    for i_output in range(2):
        gp = gpflash.GaussianProcess().fit(X_train_mat, g_val_mat[:, i_output])
        g_rows = i_output + 2 * np.arange(vec_size)
        for i_post in range(vec_size):
            mean = predict_mean(gp, X_post_mat[i_post])
            grad_vec = predict_mean_grad_vec(gp, X_post_mat[i_post])
            assert prob.get_val("g").reshape(vec_size, 2)[i_post, i_output] == mean
            g_row = g_rows[i_post]
            np.testing.assert_allclose(totals["g", "x"][g_row, i_post], grad_vec[0], rtol=1e-12)
            np.testing.assert_allclose(totals["g", "y"][g_row, 2 * i_post : 2 * i_post + 2], grad_vec[1:], rtol=1e-12)
            if i_output == 0:  # f's data is g's first column
                assert prob.get_val("f")[i_post] == mean


def test_partials_match_finite_differences(data):
    prob, _ = make_problem(data, GpFlashSurrogate())
    x_post_vec = np.array([0.3, 0.6, 0.45])

    def calc_outputs(x_vec):
        run_at(prob, x_vec[np.newaxis])
        return np.concatenate([np.ravel(prob.get_val("f")), np.ravel(prob.get_val("g"))])

    steps = FD_STEP * np.eye(3)
    fd_mat = np.column_stack([calc_outputs(x_post_vec + step) - calc_outputs(x_post_vec - step) for step in steps])
    fd_mat /= 2.0 * FD_STEP
    calc_outputs(x_post_vec)
    totals = prob.compute_totals(of=["f", "g"], wrt=["x", "y"])
    partials_mat = np.block([[totals["f", "x"], totals["f", "y"]], [totals["g", "x"], totals["g", "y"]]])
    np.testing.assert_allclose(partials_mat, fd_mat, atol=FD_RTOL * np.abs(partials_mat).max())


def test_options_reach_the_fit_and_each_output_has_its_own(data):
    surrogate = GpFlashSurrogate(kernel="sq_exp", sig2_f_val="estimate", eval_rmse=True)
    surrogate.options["mean_model_degree"] = 1
    prob, comp = make_problem(data, GpFlashSurrogate(), surrogate=surrogate)
    run_at(prob, np.array([[0.3, 0.6, 0.45]]))

    f_surrogate = comp._metadata("f")["surrogate"]
    (gp,) = f_surrogate.gp_list
    assert gp.posterior().post_model_info().is_sig2_f_val_estimated
    assert gp.hp_beta_vec().size == 4  # the constant and a slope per input
    gp_ref = gpflash.GaussianProcess(gp._optz_opts, kernel_spec="sq_exp").fit(*data[:2], sig2_f_val="estimate")
    assert gp.mll() == gp_ref.mll()
    std = np.sqrt(gp.predict([[0.3, 0.6, 0.45]]).var_post_vec)
    np.testing.assert_array_equal(comp._metadata("f")["rmse"], std)
    assert len(comp._metadata("g")["surrogate"].gp_list) == 2


def test_training_gradients(data):
    X_train_mat, f_val_vec, f_grad_mat, _ = data
    few = slice(0, 8)
    surrogate = GpFlashSurrogate(f_grad_train=f_grad_mat[few])
    surrogate.train(X_train_mat[few], f_val_vec[few, np.newaxis])
    gp = gpflash.GaussianProcess().fit(X_train_mat[few], f_val_vec[few], f_grad_train_mat=f_grad_mat[few])
    x_post_vec = X_train_mat[-1]
    assert surrogate.predict(x_post_vec)[0] == predict_mean(gp, x_post_vec)
    # Eight values alone do not determine the function; with their gradients the error is small.
    assert abs(surrogate.predict(x_post_vec)[0] - f_val_vec[-1]) < 0.02

    both = GpFlashSurrogate(f_grad_train=np.stack([f_grad_mat[few], 2.0 * f_grad_mat[few]], axis=1))
    both.train(X_train_mat[few], np.column_stack([f_val_vec[few], 2.0 * f_val_vec[few]]))
    assert both.linearize(x_post_vec).shape == (2, 3)
    np.testing.assert_array_equal(both.linearize(x_post_vec)[0], surrogate.linearize(x_post_vec)[0])

    surrogate.options["f_grad_train"] = f_grad_mat
    with pytest.raises(gpflash.InvalidInputError, match="f_grad_train must be"):
        surrogate.train(X_train_mat[few], f_val_vec[few])


def test_optimization_on_the_surrogate():
    X_train_mat = np.random.default_rng(1).uniform(-1.0, 1.0, (40, 2))
    f_val_vec = (X_train_mat[:, 0] - 0.3) ** 2 + 2.0 * (X_train_mat[:, 1] + 0.2) ** 2
    comp = om.MetaModelUnStructuredComp(default_surrogate=GpFlashSurrogate())
    comp.add_input("x", np.zeros(2), training_data=X_train_mat)
    comp.add_output("f", 0.0, training_data=f_val_vec)
    prob = om.Problem(reports=False)
    prob.model.add_subsystem("comp", comp, promotes=["*"])
    prob.model.add_design_var("x", lower=-1.0, upper=1.0)
    prob.model.add_objective("f")
    prob.driver = om.ScipyOptimizeDriver(optimizer="SLSQP", tol=1e-10, disp=False)
    prob.setup()
    prob.run_driver()
    np.testing.assert_allclose(prob.get_val("x"), [0.3, -0.2], atol=5e-3)


def test_errors(data):
    with pytest.raises(RuntimeError, match="not been trained"):
        GpFlashSurrogate().predict(np.zeros(3))
    with pytest.raises(RuntimeError, match="not been trained"):
        GpFlashSurrogate().linearize(np.zeros(3))
    with pytest.raises(KeyError, match="kernl"):
        GpFlashSurrogate(kernl="sq_exp")
    with pytest.raises(ValueError, match="n_ind_optz must be at least 1"):
        GpFlashSurrogate(n_ind_optz=0).train(data[0], data[1])
    with pytest.raises(gpflash.InvalidInputError, match="must be real"):
        GpFlashSurrogate().train(data[0] + 1e-30j, data[1])
