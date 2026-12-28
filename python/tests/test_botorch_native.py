"""GpFlashBoTorchModel: GpFlash's posterior, with gradients, behind BoTorch's model interface; checked against the
GPyTorch model."""

import copy
import pickle

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("botorch")

from botorch.acquisition import LogExpectedImprovement, UpperConfidenceBound, qMaxValueEntropy  # noqa: E402
from botorch.models.transforms.input import Normalize, Warp  # noqa: E402
from botorch.optim import optimize_acqf  # noqa: E402
from botorch.optim.fit import fit_gpytorch_mll_scipy  # noqa: E402
from botorch.optim.utils import get_X_baseline  # noqa: E402
from botorch_test_support import (  # noqa: E402
    add_nugget_to_noise_vars,
    assert_posteriors_match,
    fit,
    gpytorch_objective,
    make_reference_at_fit,
    sq_exp_modules,
    sq_exp_optz_opts,
)
from gpytorch.mlls import ExactMarginalLogLikelihood  # noqa: E402

import gpflash  # noqa: E402
from gpflash.botorch import GpFlashBoTorchModel, GpFlashFittedSingleTaskGP  # noqa: E402

N_TRAIN, N_DIM, N_POST = 40, 3, 30
# A fit ends at a point the backend cannot improve, by its tolerances or by rounding.
CONVERGED_STOP_REASONS = (gpflash.OptzStopReason.ToleranceMet, gpflash.OptzStopReason.RoundoffLimited)


@pytest.fixture(scope="module")
def data():
    gen = torch.Generator().manual_seed(0)
    X_train_mat = torch.rand(N_TRAIN, N_DIM, generator=gen, dtype=torch.float64)
    noise_mat = 0.05 * torch.randn(N_TRAIN, 1, generator=gen, dtype=torch.float64)
    Y_train_mat = torch.sin(3.0 * X_train_mat).sum(dim=-1, keepdim=True) + noise_mat
    X_post_tensor = torch.rand(N_POST, 1, N_DIM, generator=gen, dtype=torch.float64)  # batch x q x d, q = 1
    return X_train_mat, Y_train_mat, X_post_tensor


@pytest.fixture(scope="module")
def model_pair(data):
    """The native model, fitted by GpFlash, and the GPyTorch one at its hyperparameters."""
    X_train_mat, Y_train_mat, _ = data
    native = fit(GpFlashBoTorchModel(X_train_mat, Y_train_mat, optz_opts=sq_exp_optz_opts()))
    return native, make_reference_at_fit(native, X_train_mat, Y_train_mat, **sq_exp_modules(N_DIM))


@pytest.mark.parametrize("sig2_f_val", ["estimate", 0.01])
def test_fit_is_an_optimum_of_the_gpytorch_objective(data, sig2_f_val):
    # The GPyTorch model at the native fit's hyperparameters, refitted by BoTorch's own optimizer from there, does not
    # improve GPyTorch's objective beyond what GpFlash's stopping tolerances leave. The known noise's second noise
    # holds GpFlash's kernel nugget, which is not a hyperparameter, so it is not refitted.
    X_train_mat, Y_train_mat, _ = data
    train_Yvar = None if sig2_f_val == "estimate" else torch.full_like(Y_train_mat, sig2_f_val)
    modules = sq_exp_modules(N_DIM, is_noise_var_estimated=sig2_f_val == "estimate")
    native = fit(GpFlashBoTorchModel(X_train_mat, Y_train_mat, train_Yvar, optz_opts=sq_exp_optz_opts()))
    reference = make_reference_at_fit(native, X_train_mat, Y_train_mat, train_Yvar=train_Yvar, **modules)
    restarted = copy.deepcopy(reference)
    if train_Yvar is not None:
        restarted.likelihood.second_noise_covar.raw_noise.requires_grad_(False)
    mll = ExactMarginalLogLikelihood(restarted.likelihood, restarted)
    mll.train()
    fit_gpytorch_mll_scipy(mll)
    restarted.eval()

    objective_val = gpytorch_objective(reference)
    assert gpytorch_objective(restarted) <= objective_val + 1e-8 * abs(objective_val)
    mll_optz_result = native.mll_optz_result()
    assert mll_optz_result.build_best_local_optz_result().stop_reason in CONVERGED_STOP_REASONS
    assert mll_optz_result.optimality < 1e-2


def test_posterior_matches_gpytorch_model(data, model_pair):
    _, _, X_post_tensor = data
    native, reference = model_pair
    with torch.no_grad():
        posterior, reference_posterior = native.posterior(X_post_tensor), reference.posterior(X_post_tensor)
    assert posterior.mean.shape == reference_posterior.mean.shape == (N_POST, 1, 1)
    assert_posteriors_match(posterior, reference_posterior, reference)


@pytest.mark.parametrize("acqf_name", ["log_ei", "ucb"])
def test_acquisition_value_and_gradient_match(data, model_pair, acqf_name):
    _, Y_train_mat, X_post_tensor = data

    def make_acqf(model):
        if acqf_name == "log_ei":
            return LogExpectedImprovement(model, best_f=Y_train_mat.median())
        return UpperConfidenceBound(model, beta=2.0)

    # Outside the training points' cube, where the posterior is uncertain: where it is sure, the best_f is many standard
    # deviations z away, and log EI, about -z^2 / 2, amplifies rounding.
    values, grads = [], []
    for model in model_pair:
        X_query_tensor = (1.0 + X_post_tensor).requires_grad_(True)
        acqf_vec = make_acqf(model)(X_query_tensor)
        acqf_vec.sum().backward()
        values.append(acqf_vec.detach().numpy())
        grads.append(X_query_tensor.grad.numpy())
    np.testing.assert_allclose(values[0], values[1], rtol=1e-9)
    np.testing.assert_allclose(grads[0], grads[1], rtol=1e-6, atol=1e-9 * np.abs(grads[1]).max())


@pytest.mark.parametrize("has_pending", [False, True])
def test_max_value_entropy_and_baseline_read_the_training_points(data, has_pending):
    # Max-value entropy samples the maximum over its candidate set and train_inputs, so both models sample the same
    # maxima, and get_X_baseline returns the original points. Pending points take its fantasize path and end the
    # baseline. No covariance nugget, since GPyTorch's adds none. Queried outside the training points' cube, where the
    # values vary: inside, they sit at a floor that hides any difference.
    X_train_mat, Y_train_mat, X_post_tensor = data
    # Pending points are fantasy observations, to which GpFlash adds its nugget and GPyTorch does not: a large cond_max
    # makes that difference negligible, as in test_botorch_lookahead.py's model_pair.
    optz_opts = sq_exp_optz_opts()
    optz_opts.model_options.cond_max = 1e12
    native = fit(GpFlashBoTorchModel(X_train_mat, Y_train_mat, optz_opts=optz_opts, add_cov_nugget=False))
    model_pair = (native, make_reference_at_fit(native, X_train_mat, Y_train_mat, **sq_exp_modules(N_DIM)))
    candidate_set = torch.rand(64, N_DIM, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    X_pending = (
        torch.rand(2, N_DIM, generator=torch.Generator().manual_seed(8), dtype=torch.float64) if has_pending else None
    )
    values, max_values = [], []
    for model in model_pair:
        torch.manual_seed(0)
        acqf = qMaxValueEntropy(model, candidate_set=candidate_set, X_pending=X_pending)
        with torch.no_grad():
            values.append(acqf(1.0 + X_post_tensor).numpy())
        max_values.append(acqf.posterior_max_values.numpy())
        # A fantasy model's training points end with the pending ones.
        X_baseline_ref = X_train_mat if X_pending is None else torch.cat([X_train_mat, X_pending])
        np.testing.assert_array_equal(get_X_baseline(acqf).numpy(), X_baseline_ref.numpy())
    assert np.ptp(values[1]) > 1e-2 * np.abs(values[1]).max()
    np.testing.assert_allclose(max_values[0], max_values[1], rtol=1e-9)
    # The values are small differences of entropies, about 1e-5 here, whose rounding scales with the largest of them.
    np.testing.assert_allclose(values[0], values[1], rtol=1e-7, atol=1e-7 * np.abs(values[1]).max())


def test_optimize_acqf_improves_on_its_start(data, model_pair):
    # An optimization from the best of many points rises from there, and the GPyTorch model agrees at what it finds.
    # Two optimizations would be free to find different local optima.
    _, Y_train_mat, _ = data
    native, reference = model_pair
    bounds = torch.stack([torch.zeros(N_DIM), torch.ones(N_DIM)]).to(torch.float64)
    acqf = LogExpectedImprovement(native, best_f=Y_train_mat.max())
    X_start_tensor = torch.rand(256, 1, N_DIM, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    with torch.no_grad():
        start_vec = acqf(X_start_tensor)
    i_best = start_vec.argmax()
    candidate, value = optimize_acqf(
        acqf, bounds, q=1, num_restarts=1, batch_initial_conditions=X_start_tensor[i_best : i_best + 1]
    )
    assert value.item() >= start_vec[i_best].item() - 1e-8 * abs(start_vec[i_best].item())
    with torch.no_grad():
        reference_value = LogExpectedImprovement(reference, best_f=Y_train_mat.max())(candidate)
    assert value.item() == pytest.approx(reference_value.item(), rel=1e-8)


def test_observation_noise_adds_the_fitted_noise(data, model_pair):
    _, _, X_post_tensor = data
    native, _ = model_pair
    with torch.no_grad():
        latent_var = native.posterior(X_post_tensor).variance
        observed_var = native.posterior(X_post_tensor, observation_noise=True).variance
    noise_var = native.hp_sig2_f_val.item() * native.outcome_transform.stdvs.item() ** 2  # in the original units
    np.testing.assert_allclose((observed_var - latent_var).numpy(), noise_var, rtol=1e-12)


@pytest.mark.parametrize("has_bounds", [True, False])
def test_input_transform_matches_gpytorch_model(data, has_bounds):
    # With bounds given, and without, when Normalize learns them from the training points as SingleTaskGP's does.
    X_train_mat, Y_train_mat, X_post_tensor = data
    lb, ub = -2.0, 8.0

    def normalize():
        if not has_bounds:
            return Normalize(d=N_DIM)
        return Normalize(d=N_DIM, bounds=torch.tensor([[lb] * N_DIM, [ub] * N_DIM], dtype=torch.float64))

    X_scaled_mat = lb + (ub - lb) * X_train_mat
    native = fit(
        GpFlashBoTorchModel(X_scaled_mat, Y_train_mat, optz_opts=sq_exp_optz_opts(), input_transform=normalize())
    )
    reference = make_reference_at_fit(
        native, X_scaled_mat, Y_train_mat, input_transform=normalize(), **sq_exp_modules(N_DIM)
    )
    X_query_tensor = lb + (ub - lb) * X_post_tensor
    with torch.no_grad():
        posterior, reference_posterior = native.posterior(X_query_tensor), reference.posterior(X_query_tensor)
    assert_posteriors_match(posterior, reference_posterior, reference)


@pytest.mark.parametrize("sig2_f_val", ["estimate", 0.0, 0.01])
def test_any_gpflash_model_matches_gaussian_process(data, sig2_f_val):
    # Beyond what GPyTorch can express: the rational quadratic kernel, a linear mean model, and (sig2_f_val = 0)
    # GpFlash's noise-free fit, which a known zero train_Yvar reaches here.
    X_train_mat, Y_train_mat, X_post_tensor = data
    optz_opts = gpflash.OptzOptions()
    optz_opts.model_options.kernel_spec = gpflash.KernelId.RatQuad
    optz_opts.model_options.mean_model_degree_vec = [1]
    train_Yvar = None if sig2_f_val == "estimate" else torch.full_like(Y_train_mat, sig2_f_val)
    native = fit(GpFlashBoTorchModel(X_train_mat, Y_train_mat, train_Yvar, optz_opts=optz_opts))

    Y_mean_val, Y_std_val = Y_train_mat.mean().item(), Y_train_mat.std().item()  # what Standardize applies
    known_sig2_f_val = sig2_f_val if sig2_f_val == "estimate" else sig2_f_val / Y_std_val**2
    # At the fit's hyperparameters, since these values differ from Standardize's by rounding, which moves where a fit
    # stops far more than it moves a posterior at given hyperparameters.
    reference = gpflash.GaussianProcess(optz_opts).make_posterior(
        X_train_mat.numpy(),
        (Y_train_mat.squeeze(-1).numpy() - Y_mean_val) / Y_std_val,
        native.mll_optz_result().hp_val_struct,
        sig2_f_val=known_sig2_f_val,
    )
    reference_prediction = reference.predict(X_post_tensor.squeeze(1).numpy())
    with torch.no_grad():
        posterior = native.posterior(X_post_tensor)
    np.testing.assert_allclose(
        posterior.mean.squeeze().numpy(), reference_prediction.mean_post_vec * Y_std_val + Y_mean_val, rtol=1e-10
    )
    np.testing.assert_allclose(
        posterior.variance.squeeze().numpy(), reference_prediction.var_post_vec * Y_std_val**2, rtol=1e-9
    )


def test_state_dict_round_trip(data, model_pair):
    X_train_mat, Y_train_mat, X_post_tensor = data
    native, reference = model_pair
    restored = GpFlashBoTorchModel(X_train_mat, Y_train_mat, optz_opts=sq_exp_optz_opts())
    restored.load_state_dict(native.state_dict())
    np.testing.assert_array_equal(restored.hp_gamma_vec.numpy(), native.hp_gamma_vec.numpy())
    assert restored.hp_sig2_k.item() == native.hp_sig2_k.item()
    # The factorization is built again, which some BLAS builds repeat only to rounding.
    with torch.no_grad():
        assert_posteriors_match(restored.posterior(X_post_tensor), native.posterior(X_post_tensor), reference)
    with pytest.raises(RuntimeError, match="load_state_dict"):
        restored.mll_optz_result()


def test_load_state_dict_transforms_points_with_loaded_bounds(data):
    # Normalize's learned bounds are state, so a model of more points that loads them, as Ax's warm start does,
    # transforms its points with them, in whose space the loaded hyperparameters were fitted, rather than its own.
    X_train_mat, Y_train_mat, _ = data
    previous = fit(
        GpFlashBoTorchModel(
            X_train_mat[:10], Y_train_mat[:10], optz_opts=sq_exp_optz_opts(), input_transform=Normalize(d=N_DIM)
        )
    )
    larger = GpFlashBoTorchModel(
        X_train_mat, Y_train_mat, optz_opts=sq_exp_optz_opts(), input_transform=Normalize(d=N_DIM)
    )
    larger.load_state_dict(previous.state_dict())
    with torch.no_grad():
        expected = previous.input_transform.preprocess_transform(X_train_mat)
    np.testing.assert_array_equal(larger.X_train_mat.numpy(), expected.numpy())
    # Not vacuous: with its own bounds, learned from all the points, the larger model transforms them differently.
    own_X_train_mat = GpFlashBoTorchModel(X_train_mat, Y_train_mat, input_transform=Normalize(d=N_DIM)).X_train_mat
    assert not torch.equal(own_X_train_mat, larger.X_train_mat)


def test_unsupported_queries_are_refused(data, model_pair):
    X_train_mat, Y_train_mat, X_post_tensor = data
    native, _ = model_pair
    with pytest.raises(ValueError, match="batch x q x d"):
        native.posterior(torch.rand(N_DIM, dtype=torch.float64))
    with pytest.raises(TypeError, match="float64"):
        native.posterior(X_post_tensor.float())
    with pytest.raises(ValueError, match="one output"):
        native.posterior(X_post_tensor, output_indices=[1])
    with pytest.raises(RuntimeError, match="needs a fit"):
        GpFlashBoTorchModel(X_train_mat, Y_train_mat).posterior(X_post_tensor)


def test_per_point_noise_vars_match_gpytorch_model(data):
    # A train_Yvar that varies between points, against the GPyTorch model's fixed-noise likelihood holding GpFlash's
    # Sigma. At new points observation_noise=True adds the mean of the training noise variances.
    X_train_mat, Y_train_mat, X_post_tensor = data
    train_Yvar = torch.linspace(0.005, 0.02, N_TRAIN, dtype=torch.float64).unsqueeze(-1)
    native = fit(GpFlashBoTorchModel(X_train_mat, Y_train_mat, train_Yvar, optz_opts=sq_exp_optz_opts()))
    reference = make_reference_at_fit(
        native, X_train_mat, Y_train_mat, train_Yvar=train_Yvar, **sq_exp_modules(N_DIM, is_noise_var_estimated=False)
    )
    add_nugget_to_noise_vars(reference)
    with torch.no_grad():
        posterior = native.posterior(X_post_tensor)
        observed_var_tensor = native.posterior(X_post_tensor, observation_noise=True).variance
        reference_posterior = reference.posterior(X_post_tensor)
    assert_posteriors_match(posterior, reference_posterior, reference)
    np.testing.assert_allclose((observed_var_tensor - posterior.variance).numpy(), train_Yvar.mean().item(), rtol=1e-12)


def test_refit_starts_from_the_loaded_hyperparameters(data):
    # Ax's refit after a new observation: a model of more data loads the previous fit's state_dict and fits from
    # there.
    X_train_mat, Y_train_mat, _ = data
    train_Yvar = torch.full_like(Y_train_mat, 0.01)
    optz_opts = sq_exp_optz_opts()
    previous = fit(GpFlashBoTorchModel(X_train_mat[:-1], Y_train_mat[:-1], train_Yvar[:-1], optz_opts=optz_opts))

    # A fit stopped after one evaluation shows where it started.
    one_eval_optz_opts = sq_exp_optz_opts()
    one_eval_optz_opts.local_optz.max_evals = 1
    started = GpFlashBoTorchModel(X_train_mat, Y_train_mat, train_Yvar, optz_opts=one_eval_optz_opts)
    started.load_state_dict(previous.state_dict())
    fit(started)
    np.testing.assert_allclose(started.hp_gamma_vec.numpy(), previous.hp_gamma_vec.numpy(), rtol=1e-14)
    assert started.hp_sig2_k.item() == pytest.approx(previous.hp_sig2_k.item(), rel=1e-14)

    # And a full fit from there converges.
    warm = GpFlashBoTorchModel(X_train_mat, Y_train_mat, train_Yvar, optz_opts=optz_opts)
    warm.load_state_dict(previous.state_dict())
    fit(warm)
    assert warm.mll_optz_result().build_best_local_optz_result().stop_reason in CONVERGED_STOP_REASONS
    assert warm.mll_optz_result().optimality < 1e-2
    # A noise-free fit leaves a noise variance of 0, which cannot start a fit that estimates the noise variance, so
    # that fit uses the default start.
    noise_free = fit(
        GpFlashBoTorchModel(X_train_mat[:-1], Y_train_mat[:-1], torch.zeros_like(train_Yvar[:-1]), optz_opts=optz_opts)
    )
    estimating = GpFlashBoTorchModel(X_train_mat, Y_train_mat, optz_opts=optz_opts)
    estimating.load_state_dict(noise_free.state_dict())
    assert fit(estimating).hp_sig2_f_val.item() > 0.0


def test_load_state_dict_sets_this_models_known_noise(data):
    # The loaded buffers hold the other model's known noise variance; observation_noise=True adds this model's, the
    # mean of its own train_Yvar, as a fit of it would.
    X_train_mat, Y_train_mat, X_post_tensor = data
    previous = fit(
        GpFlashBoTorchModel(X_train_mat, Y_train_mat, torch.full_like(Y_train_mat, 0.04), optz_opts=sq_exp_optz_opts())
    )
    train_Yvar = torch.linspace(0.005, 0.02, N_TRAIN, dtype=torch.float64).unsqueeze(-1)
    loaded = GpFlashBoTorchModel(X_train_mat, Y_train_mat, train_Yvar, optz_opts=sq_exp_optz_opts())
    loaded.load_state_dict(previous.state_dict())
    with torch.no_grad():
        noise_var_tensor = (
            loaded.posterior(X_post_tensor, observation_noise=True).variance - loaded.posterior(X_post_tensor).variance
        )
    np.testing.assert_allclose(noise_var_tensor.numpy(), train_Yvar.mean().item(), rtol=1e-12)
    # The likelihood, which shows the noise variance, holds it in float32.
    Y_std_val = loaded.outcome_transform.stdvs.item()
    assert loaded.likelihood.noise.item() == pytest.approx(train_Yvar.mean().item() / Y_std_val**2, rel=1e-6)


@pytest.mark.parametrize("n_joint", [1, 3])
def test_observation_noise_tensor_shapes(data, model_pair, n_joint):
    # A tensor of noise variances, batch x q or batch x q x 1 as BoTorch takes both, adds to each point's variance, in
    # the standardized space as BoTorch's models take it.
    _, _, X_post_tensor = data
    native, _ = model_pair
    X_query_tensor = X_post_tensor[: 4 * n_joint].reshape(4, n_joint, N_DIM)
    noise_var_mat = torch.linspace(0.01, 0.1, 4 * n_joint, dtype=torch.float64).reshape(4, n_joint)
    expected_tensor = noise_var_mat.unsqueeze(-1) * native.outcome_transform.stdvs.item() ** 2
    with torch.no_grad():
        latent_var_tensor = native.posterior(X_query_tensor).variance
        for noise_tensor in (noise_var_mat, noise_var_mat.unsqueeze(-1)):
            observed_var_tensor = native.posterior(X_query_tensor, observation_noise=noise_tensor).variance
            np.testing.assert_allclose(
                (observed_var_tensor - latent_var_tensor).numpy(), expected_tensor.numpy(), rtol=1e-10
            )


def test_posterior_transform_receives_the_points(data, model_pair):
    # As BoTorch's models do, the posterior transform is called with the query points.
    from botorch.acquisition.objective import ScalarizedPosteriorTransform

    _, _, X_post_tensor = data
    native, _ = model_pair
    received_X_list = []

    class RecordingTransform(ScalarizedPosteriorTransform):
        def forward(self, posterior, X=None):
            received_X_list.append(X)
            return super().forward(posterior, X=X)

    with torch.no_grad():
        posterior = native.posterior(X_post_tensor, posterior_transform=RecordingTransform(torch.tensor([2.0])))
        untransformed_posterior = native.posterior(X_post_tensor)
    assert len(received_X_list) == 1 and torch.equal(received_X_list[0], X_post_tensor)
    np.testing.assert_allclose(posterior.mean.numpy(), 2.0 * untransformed_posterior.mean.numpy(), rtol=1e-14)


def test_unsupported_models_are_refused(data):
    X_train_mat, Y_train_mat, _ = data
    with pytest.raises(TypeError, match="float64"):
        GpFlashBoTorchModel(X_train_mat.float(), Y_train_mat.float())
    with pytest.raises(ValueError, match="one output"):
        GpFlashBoTorchModel(X_train_mat, Y_train_mat.repeat(1, 2))
    with pytest.raises(ValueError, match="non-negative"):
        GpFlashBoTorchModel(X_train_mat, Y_train_mat, torch.full_like(Y_train_mat, -0.01))
    # An input transform with learnable parameters, which GpFlash's fit would leave at their initial values.
    for model_class in (GpFlashBoTorchModel, GpFlashFittedSingleTaskGP):
        with pytest.raises(ValueError, match="Warp"):
            model_class(X_train_mat, Y_train_mat, input_transform=Warp(d=N_DIM, indices=list(range(N_DIM))))


def test_moves_off_float64_on_the_cpu_are_refused(model_pair):
    # Refused before any buffer changes, so the model stays float64.
    native, _ = model_pair
    hp_gamma_vec = native.hp_gamma_vec.clone()
    for move in (lambda: native.to(torch.float32), native.float, native.half, lambda: native.to("meta")):
        with pytest.raises(TypeError, match="float64 on the CPU"):
            move()
    assert native.hp_gamma_vec.dtype == torch.float64
    np.testing.assert_array_equal(native.hp_gamma_vec.numpy(), hp_gamma_vec.numpy())
    assert native.to(torch.float64) is native


def test_training_values_and_length_scales_match_gpytorch_model(model_pair):
    # train_targets and covar_module's length scales (read by Ax's feature importances) match the GPyTorch model's.
    native, reference = model_pair
    np.testing.assert_allclose(native.train_targets.numpy(), reference.train_targets.numpy(), rtol=1e-12)
    np.testing.assert_allclose(
        native.covar_module.lengthscale.numpy(),
        reference.covar_module.base_kernel.lengthscale.detach().numpy(),
        rtol=1e-10,
    )
    get_feature_importances = pytest.importorskip(
        "ax.generators.torch.utils"
    ).get_feature_importances_from_botorch_model
    np.testing.assert_allclose(get_feature_importances(native), get_feature_importances(reference), rtol=1e-10)


def test_nonfinite_query_is_refused(model_pair):
    native, _ = model_pair
    X_query_tensor = torch.full((1, 1, N_DIM), float("nan"), dtype=torch.float64)
    with pytest.raises(gpflash.InvalidInputError):
        native.posterior(X_query_tensor)


@pytest.mark.filterwarnings("ignore:Data \\(outcome observations\\) is not standardized")  # BoTorch's, as intended
@pytest.mark.parametrize("model_class", [GpFlashBoTorchModel, GpFlashFittedSingleTaskGP])
def test_constant_values_fit_to_their_value(data, model_class):
    # Values with no variation: the posterior mean is that value everywhere, and the variance stays non-negative.
    X_train_mat, _, X_post_tensor = data
    Y_const_val = 3.0
    model = fit(model_class(X_train_mat, torch.full((N_TRAIN, 1), Y_const_val, dtype=torch.float64)))
    with torch.no_grad():
        posterior = model.posterior(X_post_tensor)
    np.testing.assert_allclose(posterior.mean.numpy(), Y_const_val, rtol=1e-12)
    assert torch.all(posterior.variance >= 0.0)


@pytest.mark.parametrize("model_class", [GpFlashBoTorchModel, GpFlashFittedSingleTaskGP])
def test_deepcopy_is_independent_and_pickle_is_refused(data, model_class):
    # A deep copy has the same posterior and owns its state: loading other hyperparameters into it leaves the original
    # as it was. Pickling is refused, since GpFlash's options and fit result cannot be pickled.
    X_train_mat, Y_train_mat, X_post_tensor = data
    model = fit(model_class(X_train_mat, Y_train_mat))
    copied = copy.deepcopy(model)
    with torch.no_grad():
        mean_tensor = model.posterior(X_post_tensor).mean
        np.testing.assert_array_equal(copied.posterior(X_post_tensor).mean.numpy(), mean_tensor.numpy())
    state_dict = copied.state_dict()
    for name, value in state_dict.items():
        if "lengthscale" in name or "hp_gamma" in name:
            state_dict[name] = 2.0 * value
    copied.load_state_dict(state_dict)
    with torch.no_grad():
        assert not torch.equal(copied.posterior(X_post_tensor).mean, mean_tensor)
        np.testing.assert_array_equal(model.posterior(X_post_tensor).mean.numpy(), mean_tensor.numpy())
    with pytest.raises(TypeError, match="cannot pickle"):
        pickle.dumps(model)
