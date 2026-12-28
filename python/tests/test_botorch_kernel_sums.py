"""GpFlashBoTorchModel with a sum of products of kernels, against GpFlash's own posterior of the same model. The
kernel's numerics are tested in C++."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("botorch")

from botorch.acquisition import qLogNoisyExpectedImprovement  # noqa: E402
from botorch.cross_validation import loo_cv  # noqa: E402
from botorch.optim import optimize_acqf  # noqa: E402
from botorch.sampling import SobolQMCNormalSampler  # noqa: E402
from botorch.sampling.pathwise import draw_matheron_paths  # noqa: E402
from botorch_test_support import fit  # noqa: E402

import gpflash  # noqa: E402
from gpflash import KernelSpec  # noqa: E402
from gpflash.botorch import (  # noqa: E402
    GpFlashBoTorchModel,
    GpFlashFittedSingleTaskGP,
    make_botorch_default_optz_opts,
)

N_TRAIN, N_DIM = 30, 3
# The same evaluation through another layer, so equal up to rounding.
SAME_RTOL = 1e-10


def make_optz_opts():
    kernel = KernelSpec("matern_5_2", dims=[0, 1]) + KernelSpec("sq_exp") * KernelSpec("rat_quad", dims=[2])
    return make_botorch_default_optz_opts(N_DIM, kernel)


@pytest.fixture(scope="module")
def data():
    gen = torch.Generator().manual_seed(0)
    X_train_mat = torch.rand(N_TRAIN, N_DIM, generator=gen, dtype=torch.float64)
    Y_train_mat = torch.sin(3.0 * X_train_mat).sum(-1, keepdim=True)
    Y_train_mat = Y_train_mat + 0.05 * torch.randn(N_TRAIN, 1, generator=gen, dtype=torch.float64)
    X_post_tensor = torch.rand(4, 2, N_DIM, generator=gen, dtype=torch.float64)  # batch x q x d
    return X_train_mat, Y_train_mat, X_post_tensor


@pytest.fixture(scope="module")
def model(data):
    """In the training values' own units, and without the covariance nugget."""
    X_train_mat, Y_train_mat, _ = data
    return fit(
        GpFlashBoTorchModel(
            X_train_mat, Y_train_mat, optz_opts=make_optz_opts(), outcome_transform=None, add_cov_nugget=False
        )
    )


def test_fit_fills_every_hyperparameter(model):
    hp_val_struct = model.mll_optz_result().hp_val_struct
    n_hp_by_name = {"hp_gamma_vec": 6, "hp_kern_extra_vec": 1, "hp_kern_weight_vec": 1}
    for name, n_hp in n_hp_by_name.items():
        assert getattr(model, name).shape == (n_hp,)
        np.testing.assert_array_equal(getattr(model, name).numpy(), getattr(hp_val_struct, name))


def test_posterior_is_gpflash_posterior(data, model):
    _, _, X_post_tensor = data
    result = model.gp_posterior().eval(X_post_tensor.reshape(-1, N_DIM).numpy())
    with torch.no_grad():
        marginal = model.posterior(X_post_tensor.reshape(-1, 1, N_DIM))
        joint = model.posterior(X_post_tensor)
    for posterior in (marginal, joint):
        np.testing.assert_allclose(posterior.mean.numpy().ravel(), result.mean_post_vec, rtol=SAME_RTOL)
        np.testing.assert_allclose(posterior.variance.numpy().ravel(), result.var_post_vec, rtol=SAME_RTOL)


def test_gradients(data, model):
    # Of the joint posterior, and of the one conditioned on observations, in the points and the observed values.
    X_train_mat, _, X_post_tensor = data
    Y_obs_mat = torch.tensor([[0.3], [-0.2]], dtype=torch.float64, requires_grad=True)
    X_obs_mat = (0.9 * X_train_mat[:2] + 0.05).requires_grad_(True)
    X_query_tensor = X_post_tensor[:2].clone().requires_grad_(True)

    def calc_moments(X_query, X_obs, Y_obs):
        posteriors = (model.posterior(X_query), model.condition_on_observations(X_obs, Y_obs).posterior(X_query))
        return tuple(moment for post in posteriors for moment in (post.mean, post.mvn.covariance_matrix))

    assert torch.autograd.gradcheck(calc_moments, (X_query_tensor, X_obs_mat, Y_obs_mat), eps=1e-6, atol=1e-6)


def test_state_dict_restores_the_model(data, model):
    X_train_mat, Y_train_mat, X_post_tensor = data
    restored = GpFlashBoTorchModel(
        X_train_mat, Y_train_mat, optz_opts=make_optz_opts(), outcome_transform=None, add_cov_nugget=False
    )
    restored.load_state_dict(model.state_dict())
    with torch.no_grad():
        posterior, restored_posterior = model.posterior(X_post_tensor), restored.posterior(X_post_tensor)
    np.testing.assert_allclose(restored_posterior.mean.numpy(), posterior.mean.numpy(), rtol=SAME_RTOL)
    np.testing.assert_allclose(restored_posterior.variance.numpy(), posterior.variance.numpy(), rtol=SAME_RTOL)

    # One kernel's state holds no weights, so that it loads a state an earlier release saved.
    assert "hp_kern_weight_vec" in model.state_dict()
    assert "hp_kern_weight_vec" not in GpFlashBoTorchModel(X_train_mat, Y_train_mat).state_dict()


def test_refit_starts_from_the_fit(data):
    # Stopped at its first evaluation, a refit stays at its start: the weights and extras are part of it.
    X_train_mat, Y_train_mat, _ = data
    optz_opts = make_optz_opts()
    first = fit(GpFlashBoTorchModel(X_train_mat, Y_train_mat, optz_opts=optz_opts))
    optz_opts.local_optz.max_evals = 1
    second = GpFlashBoTorchModel(X_train_mat, Y_train_mat, optz_opts=optz_opts)
    second.load_state_dict(first.state_dict())
    fit(second)
    for name, first_tensor in first.state_dict().items():
        np.testing.assert_allclose(second.state_dict()[name].numpy(), first_tensor.numpy(), rtol=SAME_RTOL)


def test_acquisition_and_leave_one_out_run(data, model):
    X_train_mat, _, _ = data
    acqf = qLogNoisyExpectedImprovement(model, X_train_mat, sampler=SobolQMCNormalSampler(torch.Size([16]), seed=0))
    bounds = torch.tensor([[0.0] * N_DIM, [1.0] * N_DIM], dtype=torch.float64)
    X_next_mat, acqf_val = optimize_acqf(acqf, bounds, q=2, num_restarts=2, raw_samples=8, options={"maxiter": 5})
    assert X_next_mat.shape == (2, N_DIM) and torch.isfinite(acqf_val)
    assert torch.isfinite(loo_cv(model, observation_noise=True).posterior.mean).all()


def test_length_scale_of_each_input(data):
    """With these factors, the one kernel of these length scales has the sum's curvature at zero distance:
    k(h e_d) = sig2_k (1 - (hp_gamma_d h)^2 / 2 + O(h^4))."""
    X_train_mat, Y_train_mat, _ = data
    optz_opts = gpflash.OptzOptions()
    kernel = KernelSpec("sq_exp", dims=[0, 1]) + KernelSpec("sq_exp", dims=[1]) * KernelSpec("rat_quad", dims=[0])
    optz_opts.model_options.kernel_spec = kernel
    optz_opts.model_options.mean_model_degree_vec = [0, 0, 1]  # the only reader of input 2
    model = GpFlashBoTorchModel(X_train_mat, Y_train_mat, optz_opts=optz_opts, outcome_transform=None)
    state_dict = model.state_dict()
    hp_by_name = {"hp_gamma_vec": [1.0, 2.0, 3.0, 0.5], "hp_kern_extra_vec": [1.5], "hp_kern_weight_vec": [0.25]}
    for name, hp_val in {**hp_by_name, "hp_sig2_k": 2.0, "hp_sig2_f_val": 0.01}.items():
        state_dict[name] = torch.tensor(hp_val, dtype=torch.float64)
    model.load_state_dict(state_dict)
    hp_gamma_ndim_vec = 1.0 / model.covar_module.lengthscale.squeeze(0)

    step = 1e-3
    X_step_mat = torch.cat((torch.zeros(1, N_DIM, dtype=torch.float64), step * torch.eye(N_DIM, dtype=torch.float64)))
    k_vec = model(X_step_mat).covariance_matrix[0]
    np.testing.assert_allclose(hp_gamma_ndim_vec.numpy() ** 2, 2.0 * (1.0 - k_vec[1:] / k_vec[0]) / step**2, atol=1e-3)
    assert hp_gamma_ndim_vec[2] == 0.0

    get_feature_importances = pytest.importorskip(
        "ax.generators.torch.utils"
    ).get_feature_importances_from_botorch_model
    np.testing.assert_allclose(
        get_feature_importances(model).ravel(), hp_gamma_ndim_vec / hp_gamma_ndim_vec.sum(), rtol=SAME_RTOL
    )


def test_sample_paths(data, model):
    """BoTorch's paths are GpFlash's, drawn from the seed torch's generator gives."""
    _, _, X_post_tensor = data
    X_post_mat = X_post_tensor.reshape(-1, N_DIM)
    torch.manual_seed(4)
    path_val_mat = draw_matheron_paths(model, torch.Size([2]))(X_post_mat)
    torch.manual_seed(4)
    seed = int(torch.randint(2**63 - 1, (1,)).item())
    expected_mat = model.gp_posterior().make_sample_paths(2, seed).eval(X_post_mat.numpy())
    np.testing.assert_allclose(path_val_mat.detach().numpy().T, expected_mat, rtol=SAME_RTOL)


def test_what_is_refused(data):
    X_train_mat, Y_train_mat, _ = data
    with pytest.raises(ValueError, match="GpFlashBoTorchModel takes a sum of products"):
        GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat, optz_opts=make_optz_opts())
