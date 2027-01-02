"""GpFlashBoTorchModel with several points per batch: the joint posterior and Monte Carlo acquisition functions,
checked against the GPyTorch model at its hyperparameters."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("botorch")

from botorch.acquisition import qLogExpectedImprovement, qLogNoisyExpectedImprovement  # noqa: E402
from botorch.acquisition.multi_objective import qLogNoisyExpectedHypervolumeImprovement  # noqa: E402
from botorch.acquisition.objective import GenericMCObjective  # noqa: E402
from botorch.models import ModelListGP  # noqa: E402
from botorch.models.model import ModelList  # noqa: E402
from botorch.optim import optimize_acqf  # noqa: E402
from botorch.sampling import ListSampler, SobolQMCNormalSampler  # noqa: E402
from botorch_test_support import (  # noqa: E402
    calc_rounding_tol,
    fit,
    make_reference_at_fit,
    sq_exp_modules,
    sq_exp_optz_opts,
)

from gpflash.botorch import GpFlashBoTorchModel  # noqa: E402

N_TRAIN, N_DIM = 40, 3


@pytest.fixture(scope="module")
def data():
    gen = torch.Generator().manual_seed(0)
    X_train_mat = torch.rand(N_TRAIN, N_DIM, generator=gen, dtype=torch.float64)
    noise_mat = 0.05 * torch.randn(N_TRAIN, 2, generator=gen, dtype=torch.float64)
    Y_train_mat = torch.stack([torch.sin(3.0 * X_train_mat).sum(-1), torch.cos(2.0 * X_train_mat).sum(-1)], -1)
    return X_train_mat, Y_train_mat + noise_mat  # two outputs; the single-output tests use the first


def make_model_pair(X_train_mat, Y_train_mat, add_cov_nugget):
    native = fit(
        GpFlashBoTorchModel(X_train_mat, Y_train_mat, optz_opts=sq_exp_optz_opts(), add_cov_nugget=add_cov_nugget)
    )
    return native, make_reference_at_fit(native, X_train_mat, Y_train_mat, **sq_exp_modules(N_DIM))


@pytest.fixture(scope="module")
def exact_model_pair(data):
    """GpFlashBoTorchModel with its nugget cleared, and the GPyTorch model, which adds none."""
    X_train_mat, Y_train_mat = data
    return make_model_pair(X_train_mat, Y_train_mat[:, :1], add_cov_nugget=False)


@pytest.mark.parametrize("batch_shape", [(5,), (2, 4)])
def test_joint_posterior_matches_gpytorch_model(exact_model_pair, batch_shape):
    native, reference = exact_model_pair
    X_query_tensor = torch.rand(*batch_shape, 3, N_DIM, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    with torch.no_grad():
        posterior, reference_posterior = native.posterior(X_query_tensor), reference.posterior(X_query_tensor)
    cov_tensor, reference_cov_tensor = posterior.mvn.covariance_matrix, reference_posterior.mvn.covariance_matrix
    assert posterior.mean.shape == reference_posterior.mean.shape == (*batch_shape, 3, 1)
    assert cov_tensor.shape == (*batch_shape, 3, 3)
    tol = calc_rounding_tol(reference)
    Y_std_val = reference.outcome_transform.stdvs.item()
    np.testing.assert_allclose(posterior.mean.numpy(), reference_posterior.mean.numpy(), rtol=0.0, atol=tol * Y_std_val)
    np.testing.assert_allclose(cov_tensor.numpy(), reference_cov_tensor.numpy(), rtol=0.0, atol=tol * Y_std_val**2)


def test_cov_nugget_changes_only_the_diagonal(data, exact_model_pair):
    X_train_mat, Y_train_mat = data
    exact_native, _ = exact_model_pair
    # The nugget on, the default, at the hyperparameters of the model without it.
    native = GpFlashBoTorchModel(X_train_mat, Y_train_mat[:, :1], optz_opts=sq_exp_optz_opts())
    native.load_state_dict(exact_native.state_dict())
    X_query_tensor = torch.rand(4, 3, N_DIM, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    with torch.no_grad():
        cov_eta_tensor = native.posterior(X_query_tensor).mvn.covariance_matrix
        cov_eta_tensor = cov_eta_tensor - exact_native.posterior(X_query_tensor).mvn.covariance_matrix
    # The two models share their hyperparameters, so the off-diagonal entries agree to rounding.
    diag_tensor = torch.diagonal(cov_eta_tensor, dim1=-2, dim2=-1)
    assert torch.all(diag_tensor > 1e3 * (cov_eta_tensor - torch.diag_embed(diag_tensor)).abs().max())


def make_mc_acqf(acqf_name, model, X_train_mat, Y_train_mat):
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([64]), seed=0)
    if acqf_name == "q_log_ei":
        return qLogExpectedImprovement(model, best_f=Y_train_mat[:, 0].max(), sampler=sampler)
    # cache_root cleared; test_cached_baseline_factor_matches_gpytorch_model tests it set.
    return qLogNoisyExpectedImprovement(
        model, X_baseline=X_train_mat, sampler=sampler, prune_baseline=False, cache_root=False
    )


@pytest.mark.parametrize(("acqf_name", "n_joint"), [("q_log_ei", 3), ("q_log_nei", 1), ("q_log_nei", 2)])
def test_mc_acquisition_value_and_gradient_match(data, exact_model_pair, acqf_name, n_joint):
    X_train_mat, Y_train_mat = data
    values, grads = [], []
    for model in exact_model_pair:
        X_query_tensor = torch.rand(6, n_joint, N_DIM, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
        X_query_tensor.requires_grad_(True)
        acqf_vec = make_mc_acqf(acqf_name, model, X_train_mat, Y_train_mat)(X_query_tensor)
        acqf_vec.sum().backward()
        values.append(acqf_vec.detach().numpy())
        grads.append(X_query_tensor.grad.numpy())
    np.testing.assert_allclose(values[0], values[1], rtol=1e-8)
    np.testing.assert_allclose(grads[0], grads[1], rtol=1e-6, atol=1e-8 * np.abs(grads[1]).max())


def test_cached_baseline_factor_matches_gpytorch_model(data, exact_model_pair):
    # qLogNEI's default cache_root (the baseline's cached Cholesky factor) applies to GpFlash's model and matches.
    X_train_mat, _ = data
    values, grads = [], []
    for model in exact_model_pair:
        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([64]), seed=0)
        acqf = qLogNoisyExpectedImprovement(model, X_baseline=X_train_mat, sampler=sampler, prune_baseline=False)
        assert acqf._cache_root
        X_query_tensor = torch.rand(6, 2, N_DIM, generator=torch.Generator().manual_seed(6), dtype=torch.float64)
        X_query_tensor.requires_grad_(True)
        acqf_vec = acqf(X_query_tensor)
        acqf_vec.sum().backward()
        values.append(acqf_vec.detach().numpy())
        grads.append(X_query_tensor.grad.numpy())
    np.testing.assert_allclose(values[0], values[1], rtol=1e-8)
    np.testing.assert_allclose(grads[0], grads[1], rtol=1e-6, atol=1e-8 * np.abs(grads[1]).max())


def test_common_points_shared_or_not(data, exact_model_pair):
    # qLogNEI's batches all start with its baseline: shared or per batch, values and candidate gradients agree.
    X_train_mat, Y_train_mat = data
    native, _ = exact_model_pair
    unshared = GpFlashBoTorchModel(
        X_train_mat, Y_train_mat[:, :1], optz_opts=sq_exp_optz_opts(), add_cov_nugget=False, share_common_points=False
    )
    unshared.load_state_dict(native.state_dict())
    values, grads = [], []
    for model in (native, unshared):
        X_query_tensor = torch.rand(6, 2, N_DIM, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
        X_query_tensor.requires_grad_(True)
        acqf_vec = make_mc_acqf("q_log_nei", model, X_train_mat, Y_train_mat)(X_query_tensor)
        acqf_vec.sum().backward()
        values.append(acqf_vec.detach().numpy())
        grads.append(X_query_tensor.grad.numpy())
    assert native._count_common_points(torch.cat([X_train_mat.expand(6, -1, -1), X_query_tensor], 1)) == N_TRAIN
    np.testing.assert_allclose(values[0], values[1], rtol=1e-10)
    np.testing.assert_allclose(grads[0], grads[1], rtol=1e-8, atol=1e-10 * np.abs(grads[1]).max())


def test_identical_batches_share_every_point(data, exact_model_pair):
    # Identical batches of training points share every row: each batch gets the single batch's posterior and the
    # gradient sums over the batches. (Non-training copies keep their own rows; see test_botorch_lookahead.)
    native, _ = exact_model_pair
    X_query_mat = native.X_train_mat[:2].clone()
    X_query_mat.requires_grad_(True)
    X_batch_tensor = X_query_mat.expand(3, -1, -1)
    assert native._count_common_points(X_batch_tensor) == 2
    posterior, single = native.posterior(X_batch_tensor), native.posterior(X_query_mat.unsqueeze(0))
    cov_tensor, single_cov_tensor = posterior.mvn.covariance_matrix, single.mvn.covariance_matrix
    np.testing.assert_allclose(
        posterior.mean.detach().numpy(), single.mean.expand(3, -1, -1).detach().numpy(), rtol=1e-12
    )
    np.testing.assert_allclose(
        cov_tensor.detach().numpy(),
        single_cov_tensor.expand(3, -1, -1).detach().numpy(),
        atol=1e-12 * single_cov_tensor.abs().max().item(),
    )
    (posterior.mean.sum() + cov_tensor.sum()).backward()
    grad_mat = X_query_mat.grad.clone()
    X_query_mat.grad = None
    (single.mean.sum() + single_cov_tensor.sum()).backward()
    np.testing.assert_allclose(grad_mat.numpy(), 3.0 * X_query_mat.grad.numpy(), rtol=1e-10)


def test_batches_starting_at_one_training_point_keep_their_gradients(data, exact_model_pair):
    # Each batch's rows are variables of their own, though the first ones start equal, at a training point.
    native, _ = exact_model_pair
    X_new_tensor = torch.rand(3, 1, N_DIM, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    X_batch_tensor = torch.cat([native.X_train_mat[:1].expand(3, -1, -1), X_new_tensor], dim=1)

    def calc_grad(X_tensor):
        X_leaf_tensor = X_tensor.detach().clone().requires_grad_(True)
        posterior = native.posterior(X_leaf_tensor)
        (posterior.mean.sum() + posterior.mvn.covariance_matrix.sum()).backward()
        return X_leaf_tensor.grad

    grad_tensor = calc_grad(X_batch_tensor)
    for i_batch in range(3):
        single_grad_tensor = calc_grad(X_batch_tensor[i_batch : i_batch + 1])[0]
        np.testing.assert_allclose(
            grad_tensor[i_batch].numpy(), single_grad_tensor.numpy(), atol=1e-9 * single_grad_tensor.abs().max().item()
        )


def test_optimize_acqf_improves_on_its_start(data, exact_model_pair):
    # An optimization from the best of many points rises from there, and the GPyTorch model agrees at what it finds.
    # Two optimizations would be free to find different local optima.
    X_train_mat, Y_train_mat = data
    native, reference = exact_model_pair
    bounds = torch.stack([torch.zeros(N_DIM), torch.ones(N_DIM)]).to(torch.float64)
    acqf = make_mc_acqf("q_log_nei", native, X_train_mat, Y_train_mat)
    X_start_tensor = torch.rand(64, 2, N_DIM, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    with torch.no_grad():
        start_vec = acqf(X_start_tensor)
    i_best = start_vec.argmax()
    candidate_mat, value = optimize_acqf(
        acqf, bounds, q=2, num_restarts=1, batch_initial_conditions=X_start_tensor[i_best : i_best + 1]
    )
    assert value.item() >= start_vec[i_best].item()
    with torch.no_grad():
        reference_value = make_mc_acqf("q_log_nei", reference, X_train_mat, Y_train_mat)(candidate_mat.unsqueeze(0))
    assert value.item() == pytest.approx(reference_value.item(), rel=1e-8)


def test_repeated_candidates_factor(data):
    # Two identical points have a singular joint covariance; the nugget, on by default, makes its Cholesky succeed.
    X_train_mat, Y_train_mat = data
    native = fit(GpFlashBoTorchModel(X_train_mat, Y_train_mat[:, :1], optz_opts=sq_exp_optz_opts()))
    X_query_tensor = torch.rand(1, 1, N_DIM, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    with torch.no_grad():
        cov_mat = native.posterior(X_query_tensor.expand(1, 2, N_DIM)).mvn.covariance_matrix[0]
    torch.linalg.cholesky(cov_mat)


def test_observation_noise_adds_to_the_diagonal(exact_model_pair):
    native, _ = exact_model_pair
    X_query_tensor = torch.rand(3, 2, N_DIM, generator=torch.Generator().manual_seed(6), dtype=torch.float64)
    with torch.no_grad():
        latent_cov_tensor = native.posterior(X_query_tensor).mvn.covariance_matrix
        observed_cov_tensor = native.posterior(X_query_tensor, observation_noise=True).mvn.covariance_matrix
    noise_var = native.hp_sig2_f_val.item() * native.outcome_transform.stdvs.item() ** 2  # in the original units
    noise_cube = np.broadcast_to(noise_var * np.eye(2), observed_cov_tensor.shape)
    np.testing.assert_allclose((observed_cov_tensor - latent_cov_tensor).numpy(), noise_cube, atol=1e-12)


def test_model_list_with_q_log_nehvi(data):
    # Two outputs, one model each, under the multi-objective qLogNEHVI. A small baseline and few samples, since its
    # box decomposition runs once per sample.
    X_train_mat, Y_train_mat = data
    model_pairs = [make_model_pair(X_train_mat, Y_train_mat[:, i : i + 1], add_cov_nugget=False) for i in range(2)]
    X_query_tensor = torch.rand(4, 2, N_DIM, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    values = []
    for i_model in range(2):
        model_list = ModelList(*(model_pair[i_model] for model_pair in model_pairs))
        acqf = qLogNoisyExpectedHypervolumeImprovement(
            model_list,
            ref_point=(Y_train_mat.min(dim=0).values - 1.0).tolist(),  # a hypervolume far from log's tail
            X_baseline=X_train_mat[:8],
            sampler=ListSampler(*(SobolQMCNormalSampler(sample_shape=torch.Size([16]), seed=i) for i in range(2))),
            prune_baseline=False,
            cache_root=False,
        )
        with torch.no_grad():
            values.append(acqf(X_query_tensor).numpy())
    assert np.all(np.isfinite(values[0]))
    np.testing.assert_allclose(values[0], values[1], rtol=1e-7)


def test_model_list_with_an_outcome_constraint(data):
    # The first output maximized where the second is at most its median, one model each. The two ModelLists draw the
    # same samples; a ModelListGP, for GPyTorch models, takes one sampler for all of its outputs.
    X_train_mat, Y_train_mat = data
    model_pairs = [make_model_pair(X_train_mat, Y_train_mat[:, i : i + 1], add_cov_nugget=False) for i in range(2)]
    list_sampler = ListSampler(*(SobolQMCNormalSampler(sample_shape=torch.Size([32]), seed=i) for i in range(2)))
    cases = [
        (ModelList(*(pair[0] for pair in model_pairs)), list_sampler),
        (ModelList(*(pair[1] for pair in model_pairs)), list_sampler),
        (ModelListGP(*(pair[1] for pair in model_pairs)), SobolQMCNormalSampler(torch.Size([32]), seed=0)),
    ]
    constraint_ub = Y_train_mat[:, 1].median()

    values, grads = [], []
    for model_list, sampler in cases:
        acqf = qLogNoisyExpectedImprovement(
            model_list,
            X_baseline=X_train_mat[:8],  # a joint covariance far from singular, whose factors agree
            sampler=sampler,
            objective=GenericMCObjective(lambda Y_tensor, X=None: Y_tensor[..., 0]),
            constraints=[lambda Y_tensor: Y_tensor[..., 1] - constraint_ub],
            prune_baseline=False,
            cache_root=False,
        )
        X_query_tensor = torch.rand(4, 2, N_DIM, generator=torch.Generator().manual_seed(8), dtype=torch.float64)
        X_query_tensor.requires_grad_(True)
        acqf_vec = acqf(X_query_tensor)
        acqf_vec.sum().backward()
        values.append(acqf_vec.detach().numpy())
        grads.append(X_query_tensor.grad.numpy())
    assert all(np.all(np.isfinite(array)) for array in values + grads)
    np.testing.assert_allclose(values[0], values[1], rtol=1e-7)
    np.testing.assert_allclose(grads[0], grads[1], rtol=1e-6, atol=1e-7 * np.abs(grads[1]).max())


def test_optimize_acqf_with_a_large_batch():
    # q = 20 on 300 points, as a batch of simulations asks for: the batch improves on its start, inside the bounds, and
    # its points are distinct.
    n_train, n_joint = 300, 20
    gen = torch.Generator().manual_seed(0)
    X_train_mat = torch.rand(n_train, N_DIM, generator=gen, dtype=torch.float64)
    Y_train_mat = torch.sin(3.0 * X_train_mat).sum(-1, keepdim=True)
    Y_train_mat = Y_train_mat + 0.05 * torch.randn(n_train, 1, generator=gen, dtype=torch.float64)
    model = fit(GpFlashBoTorchModel(X_train_mat, Y_train_mat, optz_opts=sq_exp_optz_opts()))
    acqf = qLogNoisyExpectedImprovement(
        model, X_baseline=X_train_mat, sampler=SobolQMCNormalSampler(sample_shape=torch.Size([32]), seed=0)
    )
    X_start_tensor = torch.rand(1, n_joint, N_DIM, generator=gen, dtype=torch.float64)
    with torch.no_grad():
        start_value = acqf(X_start_tensor).item()
    candidate_mat, value = optimize_acqf(
        acqf,
        torch.stack([torch.zeros(N_DIM), torch.ones(N_DIM)]).to(torch.float64),
        q=n_joint,
        num_restarts=1,
        batch_initial_conditions=X_start_tensor,
        options={"maxiter": 10},
    )
    assert candidate_mat.shape == (n_joint, N_DIM)
    assert candidate_mat.min() >= 0.0
    assert candidate_mat.max() <= 1.0
    assert value.item() > start_value
    assert torch.pdist(candidate_mat).min() > 0.0
