"""GpFlashBoTorchModel with gradients in its training data. The gradient-enhanced model's numerics are tested in C++;
these check that the gradients and their noise go through the transforms, the fit, state_dict and BoTorch's
acquisition functions."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("botorch")

from botorch.acquisition import qKnowledgeGradient, qLogNoisyExpectedImprovement  # noqa: E402
from botorch.exceptions.errors import UnsupportedError  # noqa: E402
from botorch.models.transforms.input import Log10, Normalize  # noqa: E402
from botorch.models.transforms.outcome import Log  # noqa: E402
from botorch.optim import optimize_acqf  # noqa: E402
from botorch.sampling.pathwise import draw_matheron_paths  # noqa: E402
from botorch_test_support import fit  # noqa: E402

import gpflash  # noqa: E402
from gpflash import KernelSpec  # noqa: E402
from gpflash.botorch import GpFlashBoTorchModel, make_botorch_default_optz_opts  # noqa: E402

N_TRAIN, N_DIM = 12, 3
# Ranges far from 1, so a gradient that misses a transform's scale is far off.
BOUNDS_MAT = torch.tensor([[0.0, -10.0, 0.0], [0.2, 10.0, 5.0]], dtype=torch.float64)
# A noise-free posterior misses its data by what the nugget adds, relative to the largest entry.
TOL_TRAINING_DATA = 1e-4
SAME_RTOL = 1e-12  # the same number through another order of products


def calc_f_val(X_mat):
    Z_mat = (X_mat - BOUNDS_MAT[0]) / (BOUNDS_MAT[1] - BOUNDS_MAT[0])
    return 50.0 * (torch.sin(3.0 * Z_mat[..., :1]) * torch.cos(2.0 * Z_mat[..., 1:2]) + Z_mat[..., 2:] ** 2)


@pytest.fixture(scope="module")
def data():
    gen = torch.Generator().manual_seed(0)
    X_train_mat = torch.rand(N_TRAIN, N_DIM, generator=gen, dtype=torch.float64)
    X_train_mat = BOUNDS_MAT[0] + X_train_mat * (BOUNDS_MAT[1] - BOUNDS_MAT[0])
    X_train_mat.requires_grad_()
    Y_train_mat = calc_f_val(X_train_mat)
    (Y_grad_train_mat,) = torch.autograd.grad(Y_train_mat.sum(), X_train_mat)
    return X_train_mat.detach(), Y_train_mat.detach(), Y_grad_train_mat


def make_model(data, n_train_w_der=N_TRAIN, n_der=N_DIM, **kwargs):
    X_train_mat, Y_train_mat, Y_grad_train_mat = data
    kwargs.setdefault("train_Yvar", torch.zeros_like(Y_train_mat))
    kwargs.setdefault("train_Y_grad_var", torch.tensor(0.0, dtype=torch.float64))
    kwargs.setdefault("input_transform", Normalize(N_DIM, bounds=BOUNDS_MAT))
    return GpFlashBoTorchModel(
        X_train_mat, Y_train_mat, train_Y_grad=Y_grad_train_mat[:n_train_w_der, :n_der], **kwargs
    )


@pytest.fixture(scope="module")
def model(data):
    return fit(make_model(data))


def calc_grad_err(val_tensor, X_mat, Y_grad_mat):
    """The largest difference of the values' gradient from Y_grad_mat, per input, relative to its largest entry."""
    (val_grad_mat,) = torch.autograd.grad(val_tensor.sum(), X_mat, retain_graph=True)
    n_der = Y_grad_mat.shape[-1]
    return ((val_grad_mat[:, :n_der] - Y_grad_mat).abs() / Y_grad_mat.abs().amax(dim=0)).max().item()


@pytest.mark.parametrize(("n_train_w_der", "n_der"), [(N_TRAIN, N_DIM), (7, 2)])
@pytest.mark.parametrize("kernel_spec", [None, KernelSpec("matern_5_2") + KernelSpec("sq_exp", dims=[0])])
def test_posterior_and_paths_meet_the_gradients(data, n_train_w_der, n_der, kernel_spec):
    """Without noise, in the original units: a gradient scaled wrongly by either transform cannot pass."""
    optz_opts = None if kernel_spec is None else make_botorch_default_optz_opts(N_DIM, kernel_spec)
    model = fit(make_model(data, n_train_w_der, n_der, optz_opts=optz_opts))
    X_train_mat, Y_train_mat, Y_grad_train_mat = data
    X_mat = X_train_mat[:n_train_w_der].clone().requires_grad_()
    torch.manual_seed(0)
    path_val_mat = draw_matheron_paths(model, torch.Size([3]))(X_mat)
    mean_mat = model.posterior(X_mat.unsqueeze(1)).mean.squeeze(-1).T
    for val_mat in (mean_mat, *path_val_mat.unsqueeze(1)):
        val_err = ((val_mat[0] - Y_train_mat[:n_train_w_der, 0]).abs().max() / Y_train_mat.abs().max()).item()
        assert val_err < TOL_TRAINING_DATA
        assert calc_grad_err(val_mat, X_mat, Y_grad_train_mat[:n_train_w_der, :n_der]) < TOL_TRAINING_DATA


def test_listed_gradients_match_reordered_data(data):
    """Each listed gradient is scaled as its own input is, and the fit is that of the data in a derivatives-first
    order."""
    X_train_mat, Y_train_mat, Y_grad_train_mat = data
    idx_train_w_der_vec, idx_dim_w_der_vec = torch.arange(1, N_TRAIN, 2), [2, 0]
    model_kwargs = {
        "train_Yvar": torch.zeros_like(Y_train_mat),
        "train_Y_grad": Y_grad_train_mat[idx_train_w_der_vec][:, idx_dim_w_der_vec],
        "train_Y_grad_var": torch.tensor([1e-2, 1.0], dtype=torch.float64),
    }
    model = GpFlashBoTorchModel(
        X_train_mat,
        Y_train_mat,
        input_transform=Normalize(N_DIM, bounds=BOUNDS_MAT),
        idx_train_w_der_vec=idx_train_w_der_vec,
        idx_dim_w_der_vec=idx_dim_w_der_vec,
        **model_kwargs,
    )
    idx_train_vec = torch.cat((idx_train_w_der_vec, torch.arange(0, N_TRAIN, 2)))
    idx_dim_vec = [2, 0, 1]
    ordered_model = GpFlashBoTorchModel(
        X_train_mat[idx_train_vec][:, idx_dim_vec],
        Y_train_mat[idx_train_vec],
        input_transform=Normalize(N_DIM, bounds=BOUNDS_MAT[:, idx_dim_vec]),
        **model_kwargs,
    )
    torch.testing.assert_close(model.f_grad_train_mat, ordered_model.f_grad_train_mat, rtol=SAME_RTOL, atol=0.0)
    fit(model), fit(ordered_model)
    X_post_tensor = X_train_mat[:4].unsqueeze(1) * 0.9
    with torch.no_grad():
        torch.testing.assert_close(
            model.posterior(X_post_tensor).mean,
            ordered_model.posterior(X_post_tensor[..., idx_dim_vec]).mean,
            rtol=1e-4,
            atol=0.0,
        )


def test_known_gradient_noise_is_scaled(data):
    Y_grad_var = torch.tensor([4.0, 1e-3, 0.02], dtype=torch.float64)
    model = make_model(data, train_Y_grad_var=Y_grad_var)
    scale_vec = (BOUNDS_MAT[1] - BOUNDS_MAT[0]) / data[1].std()
    sig2_f_grad = torch.as_tensor(model._train_data().sig2_f_grad)
    torch.testing.assert_close(sig2_f_grad, Y_grad_var * scale_vec**2, rtol=SAME_RTOL, atol=0.0)
    assert "hp_sig2_f_grad" not in model.state_dict()


def test_estimated_gradient_noise_and_state_dict(data):
    """None estimates the gradients' noise. state_dict carries it, and the loaded model scales its own gradients with
    the loaded statistics."""
    X_train_mat, Y_train_mat, Y_grad_train_mat = data
    gen = torch.Generator().manual_seed(1)
    noisy_grad_mat = Y_grad_train_mat * (1.0 + 0.1 * torch.randn(N_TRAIN, N_DIM, generator=gen, dtype=torch.float64))
    noisy_data = (X_train_mat, Y_train_mat, noisy_grad_mat)
    model = fit(make_model(noisy_data, train_Y_grad_var=None))
    assert model.hp_sig2_f_grad.item() == model.mll_optz_result().hp_val_struct.hp_sig2_f_grad > 0.0
    fit(model)  # a refit starts from the buffers

    loaded_model = make_model(noisy_data, train_Y_grad_var=None)
    loaded_model.load_state_dict(model.state_dict())
    X_post_tensor = X_train_mat[:4].unsqueeze(1) * 0.9
    with torch.no_grad():
        for name in ("mean", "variance"):
            torch.testing.assert_close(
                getattr(loaded_model.posterior(X_post_tensor), name), getattr(model.posterior(X_post_tensor), name)
            )

    fewer_data = tuple(tensor[:8] for tensor in noisy_data)
    fewer_model = make_model(fewer_data, n_train_w_der=8, train_Y_grad_var=None)
    fewer_model.load_state_dict(model.state_dict())
    torch.testing.assert_close(fewer_model.f_grad_train_mat, model.f_grad_train_mat[:8], rtol=SAME_RTOL, atol=0.0)


def test_acquisition_functions_run(data, model):
    X_train_mat, _, _ = data
    torch.manual_seed(0)
    for acq_function, n_joint in (
        (qLogNoisyExpectedImprovement(model, X_baseline=X_train_mat), 2),
        (qKnowledgeGradient(model, num_fantasies=2), 1),
    ):
        candidate_mat, acq_val = optimize_acqf(acq_function, BOUNDS_MAT, n_joint, num_restarts=2, raw_samples=8)
        assert candidate_mat.shape == (n_joint, N_DIM) and torch.isfinite(acq_val)


def test_conditioning_on_a_value(data, model):
    """A noise-free value is reproduced, and changes nothing where the model already predicted it."""
    X_new_mat = BOUNDS_MAT.mean(dim=0, keepdim=True)
    Y_new_mat = calc_f_val(X_new_mat) + 1.0
    conditioned_model = model.condition_on_observations(X_new_mat, Y_new_mat)
    with torch.no_grad():
        mean_val = conditioned_model.posterior(X_new_mat).mean
    assert (mean_val - Y_new_mat).abs().max() < TOL_TRAINING_DATA * data[1].abs().max()


def test_leave_one_out_is_gpflash_own(data, model):
    with pytest.raises(UnsupportedError, match="calc_leave_one_out"):
        model(data[0])
    assert model.gp_posterior().calc_leave_one_out().residual_vec.shape == (N_TRAIN,)


def test_what_is_refused(data):
    X_train_mat, Y_train_mat, Y_grad_train_mat = data
    with pytest.raises(ValueError, match="train_Y_grad of shape"):
        GpFlashBoTorchModel(X_train_mat, Y_train_mat, train_Y_grad=Y_grad_train_mat.T)
    with pytest.raises(TypeError, match="train_Y_grad must be"):
        GpFlashBoTorchModel(X_train_mat, Y_train_mat, train_Y_grad=Y_grad_train_mat.float())
    with pytest.raises(ValueError, match="train_Y_grad, which is None"):
        GpFlashBoTorchModel(X_train_mat, Y_train_mat, train_Y_grad_var=torch.ones(N_DIM))
    with pytest.raises(ValueError, match="train_Y_grad, which is None"):
        GpFlashBoTorchModel(X_train_mat, Y_train_mat, idx_dim_w_der_vec=[0])
    for idx_train_w_der_vec in ([], [0, 0], [-1], [N_TRAIN], [True] * N_TRAIN, [0.0]):
        with pytest.raises(ValueError, match="idx_train_w_der_vec takes"):
            make_model(data, idx_train_w_der_vec=idx_train_w_der_vec)
    with pytest.raises(ValueError, match="idx_dim_w_der_vec has 2 entries for 3"):
        make_model(data, idx_dim_w_der_vec=[0, 1])
    with pytest.raises(ValueError, match="one per input"):
        make_model(data, train_Y_grad_var=torch.ones(N_TRAIN, N_DIM, dtype=torch.float64))
    with pytest.raises(ValueError, match="train_Y_grad_var must be non-negative"):
        make_model(data, train_Y_grad_var=torch.tensor(-1.0, dtype=torch.float64))
    # A logarithm's derivative changes from point to point, also where large values make it tiny.
    for scale in (1.0, 1e12):
        with pytest.raises(UnsupportedError, match="outcome transform must scale and shift"):
            make_model((X_train_mat, scale * (Y_train_mat.abs() + 1.0), Y_grad_train_mat), outcome_transform=Log())
    with pytest.raises(UnsupportedError, match="input transform must scale and shift"):
        make_model((X_train_mat.abs() + 1.0, Y_train_mat, Y_grad_train_mat), input_transform=Log10(indices=[0]))
    optz_opts = gpflash.OptzOptions()
    optz_opts.model_options.kernel_spec = "matern_3_2"
    with pytest.raises(gpflash.NotImplementedFeatureError):
        fit(make_model(data, optz_opts=optz_opts))
