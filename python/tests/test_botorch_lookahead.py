"""GpFlashBoTorchModel's conditioning, fantasize and the look-ahead acquisition functions, against GpFlash's own
conditioning and the GPyTorch model."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("botorch")

from botorch.acquisition import qKnowledgeGradient, qMultiStepLookahead, qNegIntegratedPosteriorVariance  # noqa: E402
from botorch.models import ModelListGP  # noqa: E402
from botorch.models.transforms.input import Normalize  # noqa: E402
from botorch.sampling import SobolQMCNormalSampler  # noqa: E402
from botorch_test_support import fit, make_reference_at_fit, sq_exp_modules, sq_exp_optz_opts  # noqa: E402
from linear_operator.operators import DenseLinearOperator  # noqa: E402

import gpflash  # noqa: E402
from gpflash.botorch import GpFlashBoTorchModel, GpFlashConditionedModel  # noqa: E402
from gpflash.botorch import _botorch_model as botorch_model_module  # noqa: E402
from gpflash.botorch import _conditioned_model as conditioned_model_module  # noqa: E402
from gpflash.torch import eval_joint_post, eval_joint_post_blocks  # noqa: E402

N_TRAIN, N_DIM, N_OBS = 30, 3, 2


@pytest.fixture(scope="module")
def data():
    gen = torch.Generator().manual_seed(0)
    X_train_mat = torch.rand(N_TRAIN, N_DIM, generator=gen, dtype=torch.float64)
    Y_train_mat = torch.sin(3.0 * X_train_mat).sum(-1, keepdim=True)
    Y_train_mat = Y_train_mat + 0.05 * torch.randn(N_TRAIN, 1, generator=gen, dtype=torch.float64)
    X_obs_mat = torch.rand(N_OBS, N_DIM, generator=gen, dtype=torch.float64)
    return X_train_mat, Y_train_mat, X_obs_mat


@pytest.fixture(scope="module")
def plain_model(data):
    """The native model with no outcome transform and the exact joint posterior (no covariance nugget)."""
    X_train_mat, Y_train_mat, _ = data
    return fit(
        GpFlashBoTorchModel(
            X_train_mat, Y_train_mat, optz_opts=sq_exp_optz_opts(), outcome_transform=None, add_cov_nugget=False
        )
    )


def make_obs_data(X_obs_mat, Y_obs_vec, noise_var):
    """GpFlash's observations; noise_var is one noise variance or a tensor of one per point."""
    obs_data = gpflash.TrainingData()
    obs_data.X_ndim_ntrain_mat = np.asfortranarray(X_obs_mat.numpy().T)
    obs_data.f_val_train_vec = Y_obs_vec.numpy()
    if isinstance(noise_var, torch.Tensor):
        obs_data.sig2_f_val_vec = noise_var.numpy()
    else:
        obs_data.sig2_f_val = noise_var
    return obs_data


def assert_marginals_match(posterior, reference, X_query_mat):
    """A conditioned model's marginal posterior at X_query_mat, (n, d), against GpFlash's conditioned posterior."""
    reference_result = reference.eval(X_query_mat.numpy().T)
    np.testing.assert_allclose(posterior.mean.reshape(-1).numpy(), reference_result.mean_post_vec, atol=1e-9)
    np.testing.assert_allclose(posterior.variance.reshape(-1).numpy(), reference_result.var_post_vec, atol=1e-9)


def test_matches_gpflash_conditioning(data, plain_model):
    # The torch conditioning matches GpFlash's condition_on_observations, marginally and jointly at two points.
    _, _, X_obs_mat = data
    Y_obs_vec = torch.tensor([0.3, -0.2], dtype=torch.float64)
    conditioned = plain_model.condition_on_observations(X_obs_mat, Y_obs_vec.unsqueeze(-1))
    assert isinstance(conditioned, GpFlashConditionedModel)

    reference = plain_model._require_gp_posterior().condition_on_observations(
        make_obs_data(X_obs_mat, Y_obs_vec, plain_model.hp_sig2_f_val.item()), keep_base_posterior=True
    )
    X_query_mat = torch.rand(5, N_DIM, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    with torch.no_grad():
        assert_marginals_match(conditioned.posterior(X_query_mat.unsqueeze(-2)), reference, X_query_mat)

    joint_opts = gpflash.JointPosteriorOptions()
    joint_opts.add_cov_nugget = False
    with torch.no_grad():
        joint_posterior = conditioned.posterior(X_query_mat[:2].unsqueeze(0))
    reference_joint = reference.eval_joint_post(np.asfortranarray(X_query_mat[:2].numpy().T), joint_opts).result()
    np.testing.assert_allclose(
        joint_posterior.mvn.covariance_matrix[0].numpy(),
        reference_joint.cov_ngrouppoint_ngrouppoint_ngroup_cube[:, :, 0],
        atol=1e-9,
    )


def test_noise_per_point_matches_gpflash_conditioning(data, plain_model):
    # A known noise variance per observation matches GpFlash's conditioning.
    _, _, X_obs_mat = data
    Y_obs_vec = torch.tensor([0.3, -0.2], dtype=torch.float64)
    noise_vec = torch.tensor([0.02, 0.2], dtype=torch.float64)
    conditioned = plain_model.condition_on_observations(
        X_obs_mat, Y_obs_vec.unsqueeze(-1), noise=noise_vec.unsqueeze(-1)
    )
    reference = plain_model._require_gp_posterior().condition_on_observations(
        make_obs_data(X_obs_mat, Y_obs_vec, noise_vec), keep_base_posterior=True
    )
    # At the observations, where the noise matters most, and elsewhere.
    X_new_mat = torch.rand(3, N_DIM, generator=torch.Generator().manual_seed(13), dtype=torch.float64)
    X_query_mat = torch.cat([X_obs_mat, X_new_mat], dim=0)
    with torch.no_grad():
        assert_marginals_match(conditioned.posterior(X_query_mat.unsqueeze(-2)), reference, X_query_mat)


def test_gradients(data, plain_model):
    # gradcheck through the query points, the observations' points and their values, as one-shot qKG needs.
    _, _, X_obs_mat = data
    X_query_tensor = torch.rand(2, 2, N_DIM, generator=torch.Generator().manual_seed(2), dtype=torch.float64)

    def conditioned_moments(X_query, X_obs, Y_obs):
        posterior = plain_model.condition_on_observations(X_obs, Y_obs).posterior(X_query)
        return posterior.mean, posterior.mvn.covariance_matrix

    assert torch.autograd.gradcheck(
        conditioned_moments,
        (
            X_query_tensor.requires_grad_(True),
            X_obs_mat.clone().requires_grad_(True),
            torch.tensor([[0.3], [-0.2]], dtype=torch.float64, requires_grad=True),
        ),
        eps=1e-6,
        atol=1e-6,
    )


def test_conditioning_twice_stacks(data, plain_model):
    _, _, X_obs_mat = data
    Y_obs_mat = torch.tensor([[0.3], [-0.2]], dtype=torch.float64)
    once = plain_model.condition_on_observations(X_obs_mat, Y_obs_mat)
    twice = plain_model.condition_on_observations(X_obs_mat[:1], Y_obs_mat[:1]).condition_on_observations(
        X_obs_mat[1:], Y_obs_mat[1:]
    )
    X_query_tensor = torch.rand(4, 1, N_DIM, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    with torch.no_grad():
        np.testing.assert_allclose(
            twice.posterior(X_query_tensor).mean.numpy(), once.posterior(X_query_tensor).mean.numpy(), atol=1e-12
        )
        np.testing.assert_allclose(
            twice.posterior(X_query_tensor).variance.numpy(),
            once.posterior(X_query_tensor).variance.numpy(),
            atol=1e-12,
        )


def test_conditioned_nugget_only_for_several_points(data, plain_model, monkeypatch):
    # As in the base model, the covariance nugget joins the joint covariance of several points, its conditioned trace
    # over cond_max - 1, and not one point's variance; a query that is not float64 or not batch x q x d is refused.
    _, _, X_obs_mat = data
    Y_obs_mat = torch.tensor([[0.3], [-0.2]], dtype=torch.float64)
    exact = plain_model.condition_on_observations(X_obs_mat, Y_obs_mat)
    monkeypatch.setattr(plain_model, "_add_cov_nugget", True)
    with_nugget = plain_model.condition_on_observations(X_obs_mat, Y_obs_mat)
    X_query_tensor = torch.rand(3, 2, N_DIM, generator=torch.Generator().manual_seed(16), dtype=torch.float64)
    with torch.no_grad():
        var_tensor = with_nugget.posterior(X_query_tensor[:, :1]).variance
        exact_var_tensor = exact.posterior(X_query_tensor[:, :1]).variance
        cov_tensor = with_nugget.posterior(X_query_tensor).mvn.covariance_matrix
        exact_cov_tensor = exact.posterior(X_query_tensor).mvn.covariance_matrix
    np.testing.assert_array_equal(var_tensor.numpy(), exact_var_tensor.numpy())

    cond_max = plain_model._gp_posterior.post_model_info().cond_max
    cov_eta_ref_vec = torch.diagonal(exact_cov_tensor, dim1=-2, dim2=-1).sum(-1) / (cond_max - 1.0)
    cov_diff_tensor = cov_tensor - exact_cov_tensor
    np.testing.assert_array_equal(cov_diff_tensor[:, 0, 1].numpy(), 0.0)
    # The nugget is about 1e-10 of the covariance, so its difference keeps about six digits.
    for i_joint in range(2):
        np.testing.assert_allclose(cov_diff_tensor[:, i_joint, i_joint].numpy(), cov_eta_ref_vec.numpy(), rtol=1e-4)

    with pytest.raises(TypeError, match="float64"):
        exact.posterior(X_query_tensor.float())
    with pytest.raises(ValueError, match="at least 2-D"):
        exact.posterior(X_query_tensor[0, 0])


@pytest.fixture(scope="module", params=["no_input_transform", "normalize"])
def model_pair(data, request):
    """The native model and the GPyTorch model at its hyperparameters, with BoTorch's default outcome transform and
    with or without Normalize."""
    X_train_mat, Y_train_mat, _ = data

    def make_input_transform():
        return Normalize(d=N_DIM) if request.param == "normalize" else None

    # GpFlash gives fantasy observations its nugget as well as the noise, which GPyTorch's fantasies lack. A large
    # cond_max makes that nugget, and so the difference, negligible: at the default the look-ahead gradients differed
    # by up to 2e-7 of their largest, in proportion to 1 / cond_max, rather than by rounding.
    optz_opts = sq_exp_optz_opts()
    optz_opts.model_options.cond_max = 1e12
    native = fit(
        GpFlashBoTorchModel(
            X_train_mat,
            Y_train_mat,
            optz_opts=optz_opts,
            input_transform=make_input_transform(),
            add_cov_nugget=False,
        )
    )
    reference = make_reference_at_fit(
        native, X_train_mat, Y_train_mat, input_transform=make_input_transform(), **sq_exp_modules(N_DIM)
    )
    return native, reference


def test_knowledge_gradient_matches_gpytorch_model(model_pair):
    # One-shot qKG's value and gradient, same fantasy samples; the GPyTorch model also holds its mean fixed.
    values, grads = [], []
    for model in model_pair:
        acqf = qKnowledgeGradient(model, num_fantasies=8, sampler=SobolQMCNormalSampler(torch.Size([8]), seed=0))
        X_tensor = torch.rand(3, 1 + 8, N_DIM, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
        X_tensor.requires_grad_(True)
        acqf_vec = acqf(X_tensor)
        acqf_vec.sum().backward()
        values.append(acqf_vec.detach().numpy())
        grads.append(X_tensor.grad.numpy())
    # Two routes to one value, which differ by the rounding of their solves: about 1e-12 here, the gradient's 2e-10.
    np.testing.assert_allclose(values[0], values[1], rtol=1e-8)
    np.testing.assert_allclose(grads[0], grads[1], rtol=1e-6, atol=1e-8 * np.abs(grads[1]).max())


def test_integrated_posterior_variance_matches_gpytorch_model(model_pair, monkeypatch):
    # qNIPV's value matches the GPyTorch model's; its gradient passes gradcheck and matches the model without shared
    # MC points. Not compared with the GPyTorch model's gradient, which disagrees with its own finite differences.
    native, reference = model_pair
    mc_points = torch.rand(16, N_DIM, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    X_tensor = torch.rand(2, 1, N_DIM, generator=torch.Generator().manual_seed(6), dtype=torch.float64)

    def acqf_value_and_grad(model):
        X_leaf = X_tensor.clone().requires_grad_(True)
        acqf_vec = qNegIntegratedPosteriorVariance(model, mc_points=mc_points)(X_leaf)
        acqf_vec.sum().backward()
        return acqf_vec.detach().numpy(), X_leaf.grad.numpy()

    value_vec, grad_tensor = acqf_value_and_grad(native)
    with torch.no_grad():
        reference_value_vec = qNegIntegratedPosteriorVariance(reference, mc_points=mc_points)(X_tensor).numpy()
    np.testing.assert_allclose(value_vec, reference_value_vec, rtol=1e-10)
    assert torch.autograd.gradcheck(
        lambda X: qNegIntegratedPosteriorVariance(native, mc_points=mc_points)(X),
        (X_tensor.clone().requires_grad_(True),),
        eps=1e-6,
        atol=1e-6 * np.abs(grad_tensor).max(),
        rtol=1e-4,
    )
    monkeypatch.setattr(native, "_share_common_points", False)
    unshared_value_vec, unshared_grad_tensor = acqf_value_and_grad(native)
    np.testing.assert_allclose(value_vec, unshared_value_vec, rtol=1e-10)
    np.testing.assert_allclose(grad_tensor, unshared_grad_tensor, rtol=1e-8, atol=1e-10 * np.abs(grad_tensor).max())


def test_model_list_fantasize_matches_gpytorch_models(model_pair):
    # ModelListGP's fantasize, as Ax uses for several outcomes, calls each model's fantasize.
    X_obs_tensor = torch.rand(3, 1, N_DIM, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    X_query_tensor = torch.rand(3, 2, N_DIM, generator=torch.Generator().manual_seed(8), dtype=torch.float64)
    moments = []
    for model in model_pair:
        model_list = ModelListGP(model, model)
        fantasy_model = model_list.fantasize(X_obs_tensor, SobolQMCNormalSampler(torch.Size([4]), seed=0))
        with torch.no_grad():
            posterior = fantasy_model.posterior(X_query_tensor)
        moments.append((posterior.mean.numpy(), posterior.variance.numpy()))
    assert moments[0][0].shape == (4, 3, 2, 2)
    np.testing.assert_allclose(moments[0][0], moments[1][0], rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(moments[0][1], moments[1][1], rtol=1e-6, atol=1e-12)


def test_model_list_conditioning_matches_the_models(model_pair):
    # ModelListGP's condition_on_observations, twice (base then conditioned model's get_fantasy_model), matches
    # conditioning the model directly.
    native, _ = model_pair
    X_obs_mat = torch.rand(2, N_DIM, generator=torch.Generator().manual_seed(14), dtype=torch.float64)
    Y_obs_mat = torch.tensor([[2.5], [-1.5]], dtype=torch.float64)
    direct = native.condition_on_observations(X_obs_mat, Y_obs_mat)
    model_list = ModelListGP(native).condition_on_observations([X_obs_mat[:1]], Y_obs_mat[:1])
    model_list = model_list.condition_on_observations([X_obs_mat[1:]], Y_obs_mat[1:])
    assert isinstance(model_list.models[0], GpFlashConditionedModel)
    X_query_tensor = torch.rand(4, 2, N_DIM, generator=torch.Generator().manual_seed(15), dtype=torch.float64)
    with torch.no_grad():
        posterior, direct_posterior = model_list.posterior(X_query_tensor), direct.posterior(X_query_tensor)
        # ModelListGP's outcome transform gives values without a batch a batch of 1.
        cov_tensor = posterior.mvn.covariance_matrix.reshape(4, 2, 2)
        np.testing.assert_allclose(posterior.mean.reshape(4, 2, 1).numpy(), direct_posterior.mean.numpy(), atol=1e-9)
        np.testing.assert_allclose(cov_tensor.numpy(), direct_posterior.mvn.covariance_matrix.numpy(), atol=1e-12)


def test_multi_step_lookahead_matches_gpytorch_model(model_pair):
    # Two look-ahead steps: the second fantasizes from a conditioned model.
    values = []
    for model in model_pair:
        samplers = [SobolQMCNormalSampler(torch.Size([2]), seed=0), SobolQMCNormalSampler(torch.Size([2]), seed=1)]
        acqf = qMultiStepLookahead(model, batch_sizes=[1, 1], samplers=samplers)
        n_aug = acqf.get_augmented_q_batch_size(1)
        X_tensor = torch.rand(2, n_aug, N_DIM, generator=torch.Generator().manual_seed(9), dtype=torch.float64)
        with torch.no_grad():
            values.append(acqf(X_tensor).numpy())
    # Conditioned twice, so its rounding, about 1e-9 here, compounds.
    np.testing.assert_allclose(values[0], values[1], rtol=1e-7)


def test_conditioned_training_data(data, plain_model):
    # train_inputs and train_targets are the base model's then the observations', as in a GPyTorch fantasy model.
    X_train_mat, _, X_obs_mat = data
    Y_obs_tensor = torch.tensor([[[0.3], [-0.2]], [[0.1], [0.4]]], dtype=torch.float64)  # 2 fantasies x 2 x 1
    conditioned = plain_model.condition_on_observations(X_obs_mat, Y_obs_tensor)
    assert conditioned.train_inputs[0].shape == (2, N_TRAIN + N_OBS, N_DIM)
    np.testing.assert_array_equal(conditioned.train_inputs[0][1, N_TRAIN:].numpy(), X_obs_mat.numpy())
    np.testing.assert_array_equal(conditioned._original_train_inputs[0, :N_TRAIN].numpy(), X_train_mat.numpy())
    np.testing.assert_array_equal(conditioned.train_targets[:, N_TRAIN:].numpy(), Y_obs_tensor.squeeze(-1).numpy())
    np.testing.assert_array_equal(conditioned.train_targets[0, :N_TRAIN].numpy(), plain_model.train_targets.numpy())


@pytest.mark.parametrize("change", ["load_state_dict", "refit"])
def test_conditioned_model_keeps_the_base_as_conditioned(data, plain_model, change):
    # A later load_state_dict or refit of the base model leaves a conditioned model unchanged.
    X_train_mat, Y_train_mat, X_obs_mat = data
    model = GpFlashBoTorchModel(
        X_train_mat, Y_train_mat, optz_opts=sq_exp_optz_opts(), outcome_transform=None, add_cov_nugget=False
    )
    model.load_state_dict(plain_model.state_dict())
    conditioned = model.condition_on_observations(X_obs_mat, torch.tensor([[2.5], [-1.5]], dtype=torch.float64))
    X_query_tensor = torch.rand(3, 2, N_DIM, generator=torch.Generator().manual_seed(16), dtype=torch.float64)
    with torch.no_grad():
        before = conditioned.posterior(X_query_tensor, observation_noise=True)
        state_dict = plain_model.state_dict()
        state_dict["hp_sig2_k"] = 2.0 * state_dict["hp_sig2_k"]
        state_dict["hp_sig2_f_val"] = 2.0 * state_dict["hp_sig2_f_val"]
        model.load_state_dict(state_dict)
        if change == "refit":
            fit(model)
        after = conditioned.posterior(X_query_tensor, observation_noise=True)
    np.testing.assert_array_equal(after.mean.numpy(), before.mean.numpy())
    np.testing.assert_array_equal(after.mvn.covariance_matrix.numpy(), before.mvn.covariance_matrix.numpy())


@pytest.mark.parametrize("is_query_shared", [False, True])
def test_observation_noise_tensor_with_fantasy_dims(data, plain_model, is_query_shared):
    # A noise tensor with fantasy and query batch dimensions adds to the covariance's diagonal, with the query points
    # per batch or shared (no batch dimension).
    _, _, X_obs_mat = data
    fantasy_model = plain_model.fantasize(X_obs_mat.expand(3, N_OBS, N_DIM), SobolQMCNormalSampler(torch.Size([2])))
    gen = torch.Generator().manual_seed(17)
    X_query_tensor = torch.rand(*(() if is_query_shared else (3,)), 2, N_DIM, generator=gen, dtype=torch.float64)
    noise_tensor = 0.1 * torch.rand(2, 3, 2, 1, generator=gen, dtype=torch.float64)
    with torch.no_grad():
        latent_cov_tensor = fantasy_model.posterior(X_query_tensor).mvn.covariance_matrix
        cov_tensor = fantasy_model.posterior(X_query_tensor, observation_noise=noise_tensor).mvn.covariance_matrix
    assert cov_tensor.shape == (2, 3, 2, 2)
    np.testing.assert_allclose(
        (cov_tensor - latent_cov_tensor).numpy(), torch.diag_embed(noise_tensor.squeeze(-1)).numpy(), atol=1e-12
    )


def test_points_are_evaluated_once_per_distinct_set(plain_model, monkeypatch):
    # Fantasies of the same points share one joint posterior evaluation, and query points every batch shares (qNIPV's
    # MC points) are evaluated once.
    calls = []

    def recording_eval_joint_post(gp_posterior, X_post_tensor, X_shared_mat=None, **kwargs):
        calls.append((X_post_tensor.shape[0], 0 if X_shared_mat is None else X_shared_mat.shape[0]))
        return eval_joint_post(gp_posterior, X_post_tensor, X_shared_mat, **kwargs)

    def recording_eval_joint_post_blocks(gp_posterior, X_post_tensor, X_shared_mat, **kwargs):
        calls.append((X_post_tensor.shape[0], X_shared_mat.shape[0]))
        return eval_joint_post_blocks(gp_posterior, X_post_tensor, X_shared_mat, **kwargs)

    monkeypatch.setattr(conditioned_model_module, "eval_joint_post", recording_eval_joint_post)
    monkeypatch.setattr(conditioned_model_module, "eval_joint_post_blocks", recording_eval_joint_post_blocks)
    gen = torch.Generator().manual_seed(10)
    fantasy_model = plain_model.fantasize(
        torch.rand(4, 1, N_DIM, generator=gen, dtype=torch.float64), SobolQMCNormalSampler(torch.Size([8]), seed=0)
    )
    assert fantasy_model.batch_shape == torch.Size([8, 4])
    with torch.no_grad():
        fantasy_model.posterior(torch.rand(4, 2, N_DIM, generator=gen, dtype=torch.float64))
    assert calls[-1] == (4, 0)  # 4 groups of points, not 8 fantasies x 4
    conditioned = plain_model.condition_on_observations(
        torch.rand(4, 1, N_DIM, generator=gen, dtype=torch.float64), torch.zeros(4, 1, 1, dtype=torch.float64)
    )
    with torch.no_grad():
        posterior = conditioned.posterior(torch.rand(16, N_DIM, generator=gen, dtype=torch.float64))
    assert calls[-1] == (4, 16)  # the 16 query points shared by the 4 batches, in blocks
    # The covariance stays lazy, so the variance is read without forming it.
    assert not isinstance(posterior.mvn.lazy_covariance_matrix, DenseLinearOperator)
    assert posterior.variance.shape == (4, 16, 1)


def test_fantasy_observations_evaluated_once_per_set(plain_model, monkeypatch):
    # Query points with a fantasy dimension, as qKG's value function has them: each set of observations, read by
    # every fantasy, is evaluated once, as one of the shared sets, not once per fantasy.
    calls = []

    def recording_eval_joint_post(gp_posterior, X_post_tensor, X_shared_mat=None, **kwargs):
        calls.append((tuple(X_post_tensor.shape), None if X_shared_mat is None else tuple(X_shared_mat.shape)))
        return eval_joint_post(gp_posterior, X_post_tensor, X_shared_mat, **kwargs)

    monkeypatch.setattr(conditioned_model_module, "eval_joint_post", recording_eval_joint_post)
    gen = torch.Generator().manual_seed(18)
    fantasy_model = plain_model.fantasize(
        torch.rand(4, 2, N_DIM, generator=gen, dtype=torch.float64), SobolQMCNormalSampler(torch.Size([8]), seed=0)
    )
    with torch.no_grad():
        fantasy_model.posterior(torch.rand(8, 4, 1, N_DIM, generator=gen, dtype=torch.float64))
    assert calls[-1] == ((8 * 4, 1, N_DIM), (4, 2, N_DIM))  # 4 sets of 2 observations, each for its 8 fantasies


def test_knowledge_gradient_matches_without_shared_sets(model_pair, monkeypatch):
    # qKG's value and gradient with each set of observations evaluated once are those of every fantasy's rows
    # evaluated separately.
    native, _ = model_pair
    X_tensor = torch.rand(3, 2 + 8, N_DIM, generator=torch.Generator().manual_seed(19), dtype=torch.float64)

    def acqf_value_and_grad():
        acqf = qKnowledgeGradient(native, num_fantasies=8, sampler=SobolQMCNormalSampler(torch.Size([8]), seed=0))
        X_leaf = X_tensor.clone().requires_grad_(True)
        acqf_vec = acqf(X_leaf)
        acqf_vec.sum().backward()
        return acqf_vec.detach().numpy(), X_leaf.grad.numpy()

    value_vec, grad_tensor = acqf_value_and_grad()
    monkeypatch.setattr(native, "_share_common_points", False)
    unshared_value_vec, unshared_grad_tensor = acqf_value_and_grad()
    np.testing.assert_allclose(value_vec, unshared_value_vec, rtol=1e-12)
    np.testing.assert_allclose(grad_tensor, unshared_grad_tensor, rtol=1e-10, atol=1e-12 * np.abs(grad_tensor).max())


def test_shared_rows_keep_each_batch_gradient(data, plain_model):
    # Leading rows equal by value but separate tensors (restarts clamped to one corner) keep their own gradients.
    X_train_mat, Y_train_mat, _ = data
    unshared_model = GpFlashBoTorchModel(
        X_train_mat,
        Y_train_mat,
        optz_opts=sq_exp_optz_opts(),
        outcome_transform=None,
        add_cov_nugget=False,
        share_common_points=False,
    )
    unshared_model.load_state_dict(plain_model.state_dict())
    X_tensor = torch.rand(2, 3, N_DIM, generator=torch.Generator().manual_seed(11), dtype=torch.float64)
    X_tensor[1, 0] = X_tensor[0, 0]
    grads = []
    for model in (plain_model, unshared_model):
        X_leaf = X_tensor.clone().requires_grad_(True)
        posterior = model.posterior(X_leaf)
        (posterior.mean.sum() + posterior.mvn.covariance_matrix.sum()).backward()
        grads.append(X_leaf.grad.numpy())
    np.testing.assert_allclose(grads[0], grads[1], rtol=1e-10, atol=1e-12)


def test_baseline_shared_under_normalize_with_gradient(data, monkeypatch):
    # Under Normalize a baseline of training points is still shared with a gradient, since the transformed baseline
    # equals the stored points bit for bit; the candidates' gradient is the unshared model's.
    X_train_mat, Y_train_mat, _ = data

    def make_model(share_common_points):
        return GpFlashBoTorchModel(
            X_train_mat,
            Y_train_mat,
            optz_opts=sq_exp_optz_opts(),
            input_transform=Normalize(d=N_DIM),
            add_cov_nugget=False,
            share_common_points=share_common_points,
        )

    shared_model = fit(make_model(True))
    unshared_model = make_model(False)
    unshared_model.load_state_dict(shared_model.state_dict())
    calls = []

    def recording_eval_joint_post(gp_posterior, X_post_tensor, X_shared_mat=None, **kwargs):
        calls.append(0 if X_shared_mat is None else X_shared_mat.shape[0])
        return eval_joint_post(gp_posterior, X_post_tensor, X_shared_mat, **kwargs)

    monkeypatch.setattr(botorch_model_module, "eval_joint_post", recording_eval_joint_post)
    X_candidate = torch.rand(3, 2, N_DIM, generator=torch.Generator().manual_seed(12), dtype=torch.float64)
    values, grads = [], []
    for model in (shared_model, unshared_model):
        X_leaf = X_candidate.clone().requires_grad_(True)
        posterior = model.posterior(torch.cat([X_train_mat.expand(3, N_TRAIN, N_DIM), X_leaf], dim=-2))
        value = posterior.mean.sum() + posterior.mvn.covariance_matrix[:, N_TRAIN:].sum()
        value.backward()
        values.append(value.item())
        grads.append(X_leaf.grad.numpy())
    assert calls == [N_TRAIN, 0]
    assert values[0] == pytest.approx(values[1], rel=1e-10)
    np.testing.assert_allclose(grads[0], grads[1], rtol=1e-8, atol=1e-10 * np.abs(grads[1]).max())


def test_posterior_transform_receives_the_transformed_points(data):
    # As BoTorch's models do, both models call the posterior transform with the input-transformed query points.
    from botorch.acquisition.objective import ScalarizedPosteriorTransform

    X_train_mat, Y_train_mat, X_obs_mat = data
    bounds = torch.tensor([[-1.0] * N_DIM, [3.0] * N_DIM], dtype=torch.float64)  # far from the identity
    model = fit(
        GpFlashBoTorchModel(
            X_train_mat, Y_train_mat, optz_opts=sq_exp_optz_opts(), input_transform=Normalize(d=N_DIM, bounds=bounds)
        )
    )
    conditioned = model.condition_on_observations(X_obs_mat, torch.zeros(N_OBS, 1, dtype=torch.float64))
    received_X_list = []

    class RecordingTransform(ScalarizedPosteriorTransform):
        def forward(self, posterior, X=None):
            received_X_list.append(X)
            return super().forward(posterior, X=X)

    X_query_tensor = torch.rand(4, 2, N_DIM, generator=torch.Generator().manual_seed(20), dtype=torch.float64)
    for each_model in (model, conditioned):
        with torch.no_grad():
            mean_tensor = each_model.posterior(
                X_query_tensor, posterior_transform=RecordingTransform(torch.tensor([2.0], dtype=torch.float64))
            ).mean
            np.testing.assert_allclose(
                mean_tensor.numpy(), 2.0 * each_model.posterior(X_query_tensor).mean.numpy(), rtol=1e-12
            )
        torch.testing.assert_close(received_X_list[-1], model.transform_inputs(X_query_tensor), rtol=0.0, atol=0.0)


def test_observations_with_a_leading_unit_batch_are_shared(plain_model, monkeypatch):
    # Observations of batch shape (1, 4), read by query points of batch shape (8, 4): the unit dimension is dropped, so
    # each of the 4 sets is evaluated once for its 8 batches, with the result of evaluating every batch separately.
    gen = torch.Generator().manual_seed(21)
    conditioned = plain_model.condition_on_observations(
        torch.rand(1, 4, N_OBS, N_DIM, generator=gen, dtype=torch.float64),
        torch.randn(1, 4, N_OBS, 1, generator=gen, dtype=torch.float64),
    )
    X_query_tensor = torch.rand(8, 4, 2, N_DIM, generator=gen, dtype=torch.float64)
    calls = []

    def recording_eval_joint_post(gp_posterior, X_post_tensor, X_shared_mat=None, **kwargs):
        calls.append(None if X_shared_mat is None else tuple(X_shared_mat.shape))
        return eval_joint_post(gp_posterior, X_post_tensor, X_shared_mat, **kwargs)

    monkeypatch.setattr(conditioned_model_module, "eval_joint_post", recording_eval_joint_post)
    with torch.no_grad():
        shared_mvn = conditioned.posterior(X_query_tensor).mvn
        monkeypatch.setattr(conditioned, "_share_common_points", False)
        separate_mvn = conditioned.posterior(X_query_tensor).mvn
    assert calls == [(4, N_OBS, N_DIM), None]
    np.testing.assert_allclose(shared_mvn.mean.numpy(), separate_mvn.mean.numpy(), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        shared_mvn.covariance_matrix.numpy(), separate_mvn.covariance_matrix.numpy(), rtol=1e-10, atol=1e-12
    )


def test_one_output_only(data, plain_model):
    # Both models have one output: subset_output([0]) is the model itself, and any other output is refused.
    _, _, X_obs_mat = data
    conditioned = plain_model.condition_on_observations(X_obs_mat, torch.zeros(N_OBS, 1, dtype=torch.float64))
    for model in (plain_model, conditioned):
        assert model.num_outputs == 1
        assert model.subset_output([0]) is model
        with pytest.raises(ValueError, match="one output"):
            model.subset_output([1])
        with pytest.raises(ValueError, match="one output"):
            model.posterior(X_obs_mat, output_indices=[1])


def test_train_and_eval_keep_the_inputs(data, plain_model):
    # The inputs are held transformed, so switching between train() and eval() changes neither model's points; the
    # base model has no batch dimension.
    _, _, X_obs_mat = data
    conditioned = plain_model.condition_on_observations(X_obs_mat, torch.zeros(N_OBS, 1, dtype=torch.float64))
    assert plain_model.batch_shape == torch.Size([])
    for model in (plain_model, conditioned):
        X_train_tensor = model.train_inputs[0].clone()
        model.train()
        model.eval()
        torch.testing.assert_close(model.train_inputs[0], X_train_tensor, rtol=0.0, atol=0.0)
