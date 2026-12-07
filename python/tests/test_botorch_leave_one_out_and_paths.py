"""GpFlashBoTorchModel's leave-one-out and sample paths in BoTorch: loo_cv through the model's prior, and
draw_matheron_paths through GpFlash's paths, on which Thompson sampling and the entropy search acquisition functions
run."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("botorch")

from botorch.acquisition.joint_entropy_search import qJointEntropySearch  # noqa: E402
from botorch.acquisition.thompson_sampling import PathwiseThompsonSampling  # noqa: E402
from botorch.acquisition.utils import get_optimal_samples  # noqa: E402
from botorch.cross_validation import loo_cv  # noqa: E402
from botorch.exceptions.errors import UnsupportedError  # noqa: E402
from botorch.models.transforms.input import Normalize  # noqa: E402
from botorch.optim import optimize_acqf  # noqa: E402
from botorch.sampling.pathwise import draw_matheron_paths  # noqa: E402
from botorch_test_support import fit  # noqa: E402

from gpflash.botorch import GpFlashBoTorchModel  # noqa: E402
from gpflash.botorch._sample_paths import _SEED_MAX, GpFlashSamplePath  # noqa: E402

N_TRAIN, N_DIM, N_PATH, N_POINT = 20, 2, 4, 3
EPS = np.finfo(np.float64).eps
X_LOWER, X_UPPER = -1.0, 2.0  # the inputs' bounds, which Normalize maps to the unit cube


@pytest.fixture(scope="module")
def data():
    gen = torch.Generator().manual_seed(0)
    X_train_mat = X_LOWER + (X_UPPER - X_LOWER) * torch.rand(N_TRAIN, N_DIM, generator=gen, dtype=torch.float64)
    Y_train_mat = torch.sin(2.0 * X_train_mat).sum(-1, keepdim=True)
    return X_train_mat, 5.0 + 3.0 * Y_train_mat + 0.05 * torch.randn(N_TRAIN, 1, generator=gen, dtype=torch.float64)


def make_normalize():
    bounds = torch.tensor([[X_LOWER] * N_DIM, [X_UPPER] * N_DIM], dtype=torch.float64)
    return Normalize(d=N_DIM, bounds=bounds)


@pytest.fixture(scope="module")
def model(data):
    """Normalized inputs, standardized outputs and an estimated noise variance."""
    return fit(GpFlashBoTorchModel(*data, input_transform=make_normalize()))


def test_botorch_leave_one_out_is_dense_formula_on_gpflash_prior(model):
    # BoTorch's leave-one-out reads forward, the prior, and the likelihood's noise variance: its residuals and latent
    # variances are the dense leave-one-out formulas on Sigma = GpFlash's prior at the transformed training points plus
    # the fitted noise variance, against the standardized values, to rounding of order eps cond(Sigma) at the terms'
    # scale. GpFlash's own calc_leave_one_out adds its nugget to that Sigma (test_leave_one_out_and_sample_paths.py),
    # which BoTorch's likelihood does not, so the two differ by the nugget's effect.
    prior_result = model.gp_posterior().eval_prior(model.train_inputs[0].numpy().T)
    noise_var_val = model.hp_sig2_f_val.item()
    Sigma = prior_result.cov_prior_mat + noise_var_val * np.eye(N_TRAIN)
    residual_vec = model.train_targets.numpy() - prior_result.mean_prior_vec
    Sigma_inv = np.linalg.inv(Sigma)
    sigma_inv_diag_vec = np.diag(Sigma_inv)
    with torch.no_grad():
        cv_result = loo_cv(model, observation_noise=False, untransform=False)
        cv_residual_vec = (model.train_targets - cv_result.posterior.mean.squeeze()).numpy()
        cv_var_vec = cv_result.posterior.variance.squeeze().numpy()
    rounding_tol = 10.0 * EPS * np.linalg.cond(Sigma)
    np.testing.assert_allclose(
        cv_residual_vec,
        (Sigma_inv @ residual_vec) / sigma_inv_diag_vec,
        rtol=0.0,
        atol=rounding_tol * np.abs(residual_vec).max(),
    )
    np.testing.assert_allclose(
        cv_var_vec,
        1.0 / sigma_inv_diag_vec - noise_var_val,
        rtol=0.0,
        atol=rounding_tol * np.diag(Sigma).max(),
    )


def test_botorch_leave_one_out_refused_for_per_point_noise(data):
    # The likelihood holds the mean of the noise variances given per point, so BoTorch's leave-one-out would use the
    # wrong noise: forward refuses, which Ax reads as a request for its per-fold cross-validation.
    X_train_mat, Y_train_mat = data
    train_Yvar = torch.linspace(1e-3, 1e-2, N_TRAIN, dtype=torch.float64).unsqueeze(-1)
    per_point_model = fit(GpFlashBoTorchModel(X_train_mat, Y_train_mat, train_Yvar))
    with pytest.raises(UnsupportedError, match="calc_leave_one_out"):
        loo_cv(per_point_model)
    assert per_point_model.gp_posterior().calc_leave_one_out().residual_vec.shape == (N_TRAIN,)


def test_paths_are_gpflash_paths_in_original_units(model):
    # draw_matheron_paths returns GpFlash's paths, drawn from the seed torch's generator gives, with the input and
    # outcome transforms around them: the same as GpFlash's paths evaluated by hand at the normalized points and
    # untransformed. Each path evaluates every point of its batch, and the sample dimensions broadcast with X's.
    torch.manual_seed(7)
    sample_path = draw_matheron_paths(model, sample_shape=torch.Size([N_PATH]))
    assert isinstance(sample_path, GpFlashSamplePath)
    torch.manual_seed(7)
    seed = int(torch.randint(_SEED_MAX, (1,)).item())
    sample_paths = model.gp_posterior().make_sample_paths(N_PATH, seed)

    X_post_mat = X_LOWER + (X_UPPER - X_LOWER) * torch.rand(N_POINT, N_DIM, dtype=torch.float64)
    path_val_mat = sample_path(X_post_mat)  # (N_PATH, N_POINT)
    assert path_val_mat.shape == (N_PATH, N_POINT)
    X_unit_mat = (X_post_mat - X_LOWER) / (X_UPPER - X_LOWER)
    Y_mean_val, Y_std_val = model.outcome_transform.means.item(), model.outcome_transform.stdvs.item()
    ref_path_val_mat = Y_mean_val + Y_std_val * sample_paths.eval(X_unit_mat.numpy().T).T
    scale_val = np.abs(ref_path_val_mat).max()
    np.testing.assert_allclose(path_val_mat.detach().numpy(), ref_path_val_mat, rtol=0.0, atol=1e-12 * scale_val)

    # Batches: one point set per path, (N_PATH, N_POINT, N_DIM), and a leading batch broadcast over the paths.
    np.testing.assert_allclose(
        sample_path(X_post_mat.expand(N_PATH, N_POINT, N_DIM)).detach().numpy(),
        ref_path_val_mat,
        rtol=0.0,
        atol=1e-12 * scale_val,
    )
    path_val_tensor = sample_path(X_post_mat.expand(2, 1, N_POINT, N_DIM))
    assert path_val_tensor.shape == (2, N_PATH, N_POINT)
    np.testing.assert_allclose(
        path_val_tensor.detach().numpy(),
        np.broadcast_to(ref_path_val_mat, (2, N_PATH, N_POINT)),
        rtol=0.0,
        atol=1e-12 * scale_val,
    )

    # Differentiable in the original points, through the input transform.
    X_grad_mat = X_post_mat.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(lambda X: sample_path(X), (X_grad_mat,), eps=1e-6, atol=1e-6, rtol=1e-5)


def test_shared_points_match_paired_points(model):
    # Points shared by every path, as a candidate set is, take one evaluation for all paths; points that need a gradient
    # take the paired evaluation, one path per point. The two agree to rounding, with the paths in sample_shape's order
    # and leading batches kept, for a sample_shape of two dimensions, and with no points.
    sample_shape = torch.Size([2, 3])
    sample_path = draw_matheron_paths(model, sample_shape=sample_shape)
    for X_shape in [(N_POINT, N_DIM), (2, 1, 1, N_POINT, N_DIM), (0, N_DIM)]:
        X_post_tensor = X_LOWER + (X_UPPER - X_LOWER) * torch.rand(*X_shape, dtype=torch.float64)
        shared_val_tensor = sample_path(X_post_tensor)
        paired_val_tensor = sample_path(X_post_tensor.clone().requires_grad_(True)).detach()
        assert shared_val_tensor.shape == paired_val_tensor.shape
        assert shared_val_tensor.shape == (*X_shape[:-4], *sample_shape, X_shape[-2])
        if paired_val_tensor.numel():
            scale_val = paired_val_tensor.abs().max().item()
            np.testing.assert_allclose(
                shared_val_tensor.numpy(), paired_val_tensor.numpy(), rtol=0.0, atol=1e-12 * scale_val
            )


def test_unsupported_paths_are_refused(model):
    # A custom prior sampler or update, and a conditioned model's fantasies, which GpFlash's paths do not draw from.
    with pytest.raises(UnsupportedError, match="prior_sampler"):
        draw_matheron_paths(model, sample_shape=torch.Size([2]), prior_sampler=lambda **kwargs: None)
    conditioned_model = model.condition_on_observations(model.train_inputs[0][:2], model.train_targets[:2, None])
    with pytest.raises(UnsupportedError, match="GpFlashConditionedModel"):
        draw_matheron_paths(conditioned_model, sample_shape=torch.Size([2]))


def test_entropy_search_and_thompson_sampling_run(model):
    # get_optimal_samples maximizes GpFlash's paths, reproducibly under torch.manual_seed; qJointEntropySearch, which
    # takes its optima, and PathwiseThompsonSampling, built on paths, propose points inside the bounds.
    bounds = torch.tensor([[X_LOWER] * N_DIM, [X_UPPER] * N_DIM], dtype=torch.float64)
    optz_kwargs = {"raw_samples": 32, "num_restarts": 2}
    torch.manual_seed(0)
    X_opt_mat, f_opt_mat = get_optimal_samples(model, bounds=bounds, num_optima=N_PATH, **optz_kwargs)
    torch.manual_seed(0)
    X_opt_again_mat, f_opt_again_mat = get_optimal_samples(model, bounds=bounds, num_optima=N_PATH, **optz_kwargs)
    assert X_opt_mat.shape == (N_PATH, N_DIM) and f_opt_mat.shape == (N_PATH, 1)
    torch.testing.assert_close(X_opt_again_mat, X_opt_mat, rtol=0.0, atol=0.0)
    torch.testing.assert_close(f_opt_again_mat, f_opt_mat, rtol=0.0, atol=0.0)
    assert torch.isfinite(f_opt_mat).all()

    for acqf in (
        qJointEntropySearch(model, optimal_inputs=X_opt_mat, optimal_outputs=f_opt_mat),
        PathwiseThompsonSampling(model),
    ):
        candidate_mat, acqf_val = optimize_acqf(acqf, bounds=bounds, q=1, **optz_kwargs)
        assert torch.isfinite(acqf_val).all()
        assert ((candidate_mat >= bounds[0]) & (candidate_mat <= bounds[1])).all()
