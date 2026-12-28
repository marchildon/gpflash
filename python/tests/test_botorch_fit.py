"""GpFlashFittedSingleTaskGP: after the fit, GPyTorch's MLL, log prior and posterior must equal GpFlash's, to rounding;
and with SingleTaskGP's default modules, GpFlash and BoTorch maximize one objective."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("botorch")

from botorch.models import SingleTaskGP  # noqa: E402
from botorch.models.transforms.input import Normalize  # noqa: E402
from botorch.sampling import SobolQMCNormalSampler  # noqa: E402
from botorch_test_support import (  # noqa: E402
    add_nugget_to_noise_vars,
    calc_rounding_tol,
    fit,
    gpytorch_objective,
    sq_exp_modules,
)
from gpytorch.constraints import GreaterThan, Interval  # noqa: E402
from gpytorch.kernels import MaternKernel, PeriodicKernel, RBFKernel, ScaleKernel  # noqa: E402
from gpytorch.likelihoods import FixedNoiseGaussianLikelihood, GaussianLikelihood  # noqa: E402
from gpytorch.means import ConstantMean, LinearMean  # noqa: E402
from gpytorch.mlls import ExactMarginalLogLikelihood  # noqa: E402
from gpytorch.priors import GammaPrior, HalfCauchyPrior, LogNormalPrior, NormalPrior, SmoothedBoxPrior  # noqa: E402

import gpflash  # noqa: E402
from gpflash.botorch import (  # noqa: E402
    GpFlashBoTorchModel,
    GpFlashFittedSingleTaskGP,
    make_botorch_default_optz_opts,
)

N_TRAIN, N_DIM, N_POST = 40, 3, 25

KERNELS = {
    "rbf": lambda: None,  # the class's default, SingleTaskGP's: an RBFKernel with a prior on its lengthscale
    "matern_5_2": lambda: ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=N_DIM)),
    "matern_3_2": lambda: ScaleKernel(MaternKernel(nu=1.5, ard_num_dims=N_DIM)),
}


@pytest.fixture(scope="module")
def data():
    gen = torch.Generator().manual_seed(0)
    X_train_mat = torch.rand(N_TRAIN, N_DIM, generator=gen, dtype=torch.float64)
    noise_mat = 0.05 * torch.randn(N_TRAIN, 1, generator=gen, dtype=torch.float64)
    Y_train_mat = torch.sin(3.0 * X_train_mat).sum(dim=-1, keepdim=True) + noise_mat
    X_post_mat = torch.rand(N_POST, N_DIM, generator=gen, dtype=torch.float64)
    return X_train_mat, Y_train_mat, X_post_mat


def gpytorch_ln_prior_terms(model, hp_sig2_f_val=None):
    """GPyTorch's log prior at the model's hyperparameters, one term per prior. Given hp_sig2_f_val, the noise
    variance's prior is evaluated there, as GpFlash's is, rather than at the likelihood's noise, which adds GpFlash's
    nugget."""
    ln_prior_term_vec = []
    with torch.no_grad():
        for _, owner, prior, closure, _ in model.named_priors():
            prior_arg = closure(owner)
            if hp_sig2_f_val is not None and owner is model.likelihood.noise_covar:
                prior_arg = torch.full_like(prior_arg, hp_sig2_f_val)
            ln_prior_term_vec.append(prior.log_prob(prior_arg).sum().item())
    return ln_prior_term_vec


def gpytorch_ln_prior(model):
    return sum(gpytorch_ln_prior_terms(model))


def gpflash_posterior(model, X_post_mat, sig2_f_val):
    """GpFlash's posterior at the fitted hyperparameters, in the model's original output units."""
    train_data = gpflash.TrainingData()
    X_train_mat = model.train_inputs[0]  # transformed, since the fit left the model in eval mode
    train_data.X_ntrain_ndim_mat = X_train_mat.numpy()
    train_data.f_val_train_vec = model.train_targets.numpy()
    train_data.sig2_f_val = sig2_f_val
    posterior = gpflash.make_posterior_from_fit(train_data, model.mll_optz_result())
    X_post_transformed_mat = model.transform_inputs(X_post_mat) if hasattr(model, "input_transform") else X_post_mat
    result = posterior.eval(X_post_transformed_mat.numpy())
    Y_mean_val, Y_std_val = model.outcome_transform.means.item(), model.outcome_transform.stdvs.item()
    return result.mean_post_vec * Y_std_val + Y_mean_val, result.var_post_vec * Y_std_val**2


def assert_matches_gpflash(model, X_post_mat, sig2_f_val):
    assert not model.training
    mll_optz_result = model.mll_optz_result()
    assert mll_optz_result.has_hp_prior() == any(True for _ in model.named_priors())
    tol = 10.0 * calc_rounding_tol(model)  # the Matern kernels and the MLL, a sum of n_train terms, lose more
    assert gpytorch_objective(model) - gpytorch_ln_prior(model) == pytest.approx(mll_optz_result.mll(), abs=tol)
    # GPyTorch holds a prior's parameters in float32, so each term of its log prior is accurate to about 1e-7 only.
    ln_prior_term_vec = gpytorch_ln_prior_terms(model, hp_sig2_f_val=mll_optz_result.hp_val_struct.hp_sig2_f_val)
    assert np.sum(ln_prior_term_vec) == pytest.approx(
        mll_optz_result.ln_prior_val, abs=1e-6 * np.sum(np.abs(ln_prior_term_vec)) + 1e-12
    )
    mean_post_vec, var_post_vec = gpflash_posterior(model, X_post_mat, sig2_f_val)
    with torch.no_grad():
        posterior = model.posterior(X_post_mat)
    Y_std_val = model.outcome_transform.stdvs.item()
    np.testing.assert_allclose(posterior.mean.squeeze(-1).numpy(), mean_post_vec, rtol=0.0, atol=tol * Y_std_val)
    np.testing.assert_allclose(posterior.variance.squeeze(-1).numpy(), var_post_vec, rtol=0.0, atol=tol * Y_std_val**2)


def test_fantasize(data):
    # GPyTorch's get_fantasy_model deep-copies the model, GpFlash's fit options and fit result included.
    X_train_mat, Y_train_mat, X_post_mat = data
    model = fit(GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat))
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([4]), seed=0)
    fantasy_model = model.fantasize(X_post_mat[:2].unsqueeze(0), sampler)
    with torch.no_grad():
        assert fantasy_model.posterior(X_post_mat[:3]).mean.shape == (4, 1, 3, 1)
        assert torch.isfinite(model.posterior(X_post_mat[:3], observation_noise=True).variance).all()


@pytest.mark.parametrize("kernel_name", list(KERNELS))
def test_inferred_noise_matches_gpflash(data, kernel_name):
    X_train_mat, Y_train_mat, X_post_mat = data
    model = fit(GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat, covar_module=KERNELS[kernel_name]()))
    assert_matches_gpflash(model, X_post_mat, sig2_f_val="estimate")


@pytest.mark.parametrize("kernel_name", list(KERNELS))
def test_known_noise_matches_gpflash(data, kernel_name):
    X_train_mat, Y_train_mat, X_post_mat = data
    model = GpFlashFittedSingleTaskGP(
        X_train_mat, Y_train_mat, train_Yvar=torch.full_like(Y_train_mat, 0.01), covar_module=KERNELS[kernel_name]()
    )
    fit(model)
    sig2_f_val = float(model.likelihood.noise_covar.noise[0])  # in the standardized space
    assert_matches_gpflash(model, X_post_mat, sig2_f_val=sig2_f_val)
    assert model.likelihood.second_noise.item() > 0.0  # the kernel matrix nugget, hp_sig2_k * kmat_eta


def test_zero_train_yvar_is_raised_to_gpytorch_floor(data):
    # GPyTorch raises a fixed noise to settings.min_fixed_noise, so a zero train_Yvar reaches GpFlash as that variance.
    from gpytorch.settings import min_fixed_noise
    from gpytorch.utils.warnings import NumericalWarning

    X_train_mat, Y_train_mat, X_post_mat = data
    with pytest.warns(NumericalWarning, match="Very small noise"):
        model = GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat, train_Yvar=torch.zeros_like(Y_train_mat))
    fit(model)
    sig2_f_val = float(model.likelihood.noise_covar.noise[0])
    assert sig2_f_val == min_fixed_noise.value(torch.float64)
    assert_matches_gpflash(model, X_post_mat, sig2_f_val=sig2_f_val)


def test_input_transform_is_applied_before_the_fit(data):
    X_train_mat, Y_train_mat, X_post_mat = data
    lb, ub = -2.0, 8.0
    model = GpFlashFittedSingleTaskGP(
        lb + (ub - lb) * X_train_mat,
        Y_train_mat,
        input_transform=Normalize(d=N_DIM, bounds=torch.tensor([[lb] * N_DIM, [ub] * N_DIM], dtype=torch.float64)),
    )
    fit(model)
    assert_matches_gpflash(model, lb + (ub - lb) * X_post_mat, sig2_f_val="estimate")
    # Fitted on the unit cube: the same model without the transform, held at this fit's hyperparameters, scores the
    # same objective, to the rounding of the transform.
    optz_opts = gpflash.OptzOptions()
    optz_opts.hp_val_init_struct = model.mll_optz_result().hp_val_struct
    optz_opts.local_optz.max_evals = 1  # a fit stopped after one evaluation stays at its start
    reference = fit(GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat, optz_opts=optz_opts))
    assert model.mll_optz_result().mll_plus_ln_prior() == pytest.approx(
        reference.mll_optz_result().mll_plus_ln_prior(), rel=1e-10
    )


def test_constraints_bound_the_fit(data):
    # Binding here: unconstrained, the length scales are about 1.1, the outputscale 38 and the noise variance 0.013.
    X_train_mat, Y_train_mat, X_post_mat = data
    model = GpFlashFittedSingleTaskGP(
        X_train_mat,
        Y_train_mat,
        likelihood=GaussianLikelihood(noise_constraint=GreaterThan(0.05)),
        covar_module=ScaleKernel(
            RBFKernel(ard_num_dims=N_DIM, lengthscale_constraint=Interval(0.05, 0.5)),
            outputscale_constraint=Interval(0.1, 0.5),
        ),
    )
    fit(model)
    assert torch.all(model.covar_module.base_kernel.lengthscale <= 0.5)
    assert model.covar_module.outputscale.item() == pytest.approx(0.5, rel=1e-6)
    # The fit stops at the noise constraint's bound, which GPyTorch holds in float32, to the optimizer's accuracy
    # (measured 1e-9 relative); the likelihood's noise is the fitted noise variance plus GpFlash's nugget
    # (GpFlashFittedSingleTaskGP), to float64 rounding.
    mll_optz_result = model.mll_optz_result()
    hp_sig2_f_val = mll_optz_result.hp_val_struct.hp_sig2_f_val
    noise_lb_val = model.likelihood.noise_covar.raw_noise_constraint.lower_bound.item()
    assert hp_sig2_f_val == pytest.approx(noise_lb_val, rel=1e-6)
    noise_ref_val = hp_sig2_f_val + model.covar_module.outputscale.item() * mll_optz_result.kmat_eta
    assert model.likelihood.noise.item() == pytest.approx(noise_ref_val, rel=1e-12)
    assert_matches_gpflash(model, X_post_mat, sig2_f_val="estimate")


def test_noise_upper_bound_reached_loads(data):
    # Noisier data than the noise constraint allows, so the fit stops at its upper bound and the likelihood's noise,
    # hp_sig2_f_val plus the nugget, would exceed it: it loads clamped, losing at most the nugget.
    X_train_mat, Y_train_mat, _ = data
    Y_noisy_mat = Y_train_mat + 0.3 * torch.randn(N_TRAIN, 1, generator=torch.Generator().manual_seed(1))
    noise_constraint = Interval(1e-5, 1e-3)
    model = fit(
        GpFlashFittedSingleTaskGP(
            X_train_mat, Y_noisy_mat, likelihood=GaussianLikelihood(noise_constraint=noise_constraint)
        )
    )
    mll_optz_result = model.mll_optz_result()
    hp_sig2_f_val = mll_optz_result.hp_val_struct.hp_sig2_f_val
    noise_ub_val = float(noise_constraint.upper_bound)
    assert hp_sig2_f_val == pytest.approx(noise_ub_val, rel=1e-6)
    kmat_nugget_val = mll_optz_result.hp_val_struct.hp_sig2_k * mll_optz_result.kmat_eta
    noise_var = model.likelihood.noise.item()
    # GPyTorch stores the noise through its constraint's transform, which rounds it.
    rounding_val = 1e-12 * noise_ub_val
    assert (
        hp_sig2_f_val - rounding_val <= noise_var <= min(noise_ub_val, hp_sig2_f_val + kmat_nugget_val + rounding_val)
    )


def test_gpytorch_default_noise_floor_is_kept(data):
    # GaussianLikelihood()'s noise floor is 1e-4, which noise-free data would otherwise fit below.
    X_train_mat, _, X_post_mat = data
    Y_noise_free_mat = torch.sin(3.0 * X_train_mat).sum(dim=-1, keepdim=True)
    model = fit(GpFlashFittedSingleTaskGP(X_train_mat, Y_noise_free_mat, likelihood=GaussianLikelihood()))
    assert model.likelihood.noise.item() >= float(model.likelihood.noise_covar.raw_noise_constraint.lower_bound)
    assert_matches_gpflash(model, X_post_mat, sig2_f_val="estimate")


def test_constraint_outside_gpflash_bounds_is_refused(data):
    # A length scale of at least 2000 is an hp_gamma of at most 5e-4, below GpFlash's default bound of 1e-3.
    X_train_mat, Y_train_mat, _ = data
    covar_module = ScaleKernel(RBFKernel(ard_num_dims=N_DIM, lengthscale_constraint=GreaterThan(2000.0)))
    with pytest.raises(ValueError, match="does not overlap"):
        fit(GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat, covar_module=covar_module))


def test_fixed_sig2_k_is_checked_against_the_outputscale_constraint(data):
    # A fixed hp_sig2_k is not searched, so it is not narrowed into the constraint; one inside it loads as the
    # outputscale, and one outside is refused before the fit rather than by GPyTorch when it is assigned.
    X_train_mat, Y_train_mat, X_post_mat = data
    optz_opts = gpflash.OptzOptions()
    optz_opts.hp_sig2_k.fixed_val_vec = 0.3
    covar_module = ScaleKernel(RBFKernel(ard_num_dims=N_DIM), outputscale_constraint=Interval(0.1, 0.5))
    model = fit(GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat, covar_module=covar_module, optz_opts=optz_opts))
    assert model.covar_module.outputscale.item() == pytest.approx(0.3)
    assert_matches_gpflash(model, X_post_mat, sig2_f_val="estimate")
    optz_opts.hp_sig2_k.fixed_val_vec = 2.0
    covar_module = ScaleKernel(RBFKernel(ard_num_dims=N_DIM), outputscale_constraint=Interval(0.1, 0.5))
    with pytest.raises(ValueError, match=r"hp_sig2_k\.fixed_val_vec"):
        fit(GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat, covar_module=covar_module, optz_opts=optz_opts))


def test_constraint_without_bounds_is_refused(data):
    X_train_mat, Y_train_mat, _ = data
    optz_opts = gpflash.OptzOptions()
    optz_opts.use_bounds = False
    model = GpFlashFittedSingleTaskGP(
        X_train_mat, Y_train_mat, likelihood=GaussianLikelihood(noise_constraint=GreaterThan(0.05)), optz_opts=optz_opts
    )
    with pytest.raises(ValueError, match="use_bounds is False"):
        fit(model)


def test_additional_noise_constraint_is_refused(data):
    # The additional noise holds the kernel matrix nugget, which GpFlash sizes; its default floor is 1e-4.
    X_train_mat, Y_train_mat, _ = data
    likelihood = FixedNoiseGaussianLikelihood(
        noise=torch.full((N_TRAIN,), 0.01, dtype=torch.float64), learn_additional_noise=True
    )
    with pytest.raises(ValueError, match="must be Positive"):
        GpFlashFittedSingleTaskGP(
            X_train_mat, Y_train_mat, train_Yvar=torch.full_like(Y_train_mat, 0.01), likelihood=likelihood
        )


def test_fit_result_needs_a_fit(data):
    X_train_mat, Y_train_mat, _ = data
    with pytest.raises(RuntimeError, match="needs a fit"):
        GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat).mll_optz_result()


def test_complex_noise_variance_is_refused():
    # Its imaginary part would be dropped by the conversion to GpFlash's noise variances.
    from gpflash.botorch._tensors import to_noise_var_request

    with pytest.raises(TypeError, match="train_Yvar must be real"):
        to_noise_var_request(torch.full((N_TRAIN, 1), 0.01 + 0.01j, dtype=torch.complex128), "train_Yvar")


@pytest.mark.parametrize("is_per_point", [False, True])
def test_observation_noise_is_added_once(data, is_per_point):
    # SingleTaskGP adds the mean of the fixed-noise likelihood's noise variances at new points. The likelihood would
    # also add its second noise variance, GpFlash's nugget, which belongs to the training covariance; the model adds
    # the noise variances alone.
    X_train_mat, Y_train_mat, X_post_mat = data
    if is_per_point:
        train_Yvar = torch.linspace(0.005, 0.02, N_TRAIN, dtype=torch.float64).unsqueeze(-1)
    else:
        train_Yvar = torch.full_like(Y_train_mat, 0.01)
    model = fit(GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat, train_Yvar=train_Yvar))
    with torch.no_grad():
        noise_var_tensor = (
            model.posterior(X_post_mat, observation_noise=True).variance - model.posterior(X_post_mat).variance
        )
    noise_var = model.likelihood.noise.mean().item() * model.outcome_transform.stdvs.item() ** 2  # original units
    np.testing.assert_allclose(noise_var_tensor.numpy(), noise_var, rtol=1e-9)


def test_per_point_noise_vars_match_gpflash(data):
    # A train_Yvar that varies between points reaches GpFlash as one noise variance per point.
    X_train_mat, Y_train_mat, X_post_mat = data
    train_Yvar = torch.linspace(0.005, 0.02, N_TRAIN, dtype=torch.float64).unsqueeze(-1)
    model = fit(GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat, train_Yvar=train_Yvar))
    sig2_f_val_vec = model.likelihood.noise_covar.noise.numpy()  # in the standardized space
    assert model.likelihood.second_noise.item() > 0.0  # the kernel matrix nugget, hp_sig2_k * kmat_eta
    add_nugget_to_noise_vars(model)
    assert_matches_gpflash(model, X_post_mat, sig2_f_val=sig2_f_val_vec)


class OtherGaussianLikelihood(GaussianLikelihood):
    """A likelihood GpFlash does not map: the model checks the exact class."""


@pytest.mark.parametrize(
    ("make_model_kwargs", "error", "match"),
    [
        (
            lambda X_train_mat, Y_train_mat: {"train_X": X_train_mat.float(), "train_Y": Y_train_mat.float()},
            TypeError,
            "float64",
        ),
        (
            lambda X_train_mat, Y_train_mat: {"train_X": X_train_mat, "train_Y": Y_train_mat.repeat(1, 2)},
            ValueError,
            "one output",
        ),
        (
            lambda X_train_mat, Y_train_mat: {
                "train_X": X_train_mat,
                "train_Y": Y_train_mat,
                "covar_module": ScaleKernel(PeriodicKernel(ard_num_dims=N_DIM)),
            },
            ValueError,
            "PeriodicKernel",
        ),
        (
            lambda X_train_mat, Y_train_mat: {
                "train_X": X_train_mat,
                "train_Y": Y_train_mat,
                "covar_module": ScaleKernel(MaternKernel(nu=0.5, ard_num_dims=N_DIM)),
            },
            ValueError,
            "nu = 0.5",
        ),
        (
            lambda X_train_mat, Y_train_mat: {
                "train_X": X_train_mat,
                "train_Y": Y_train_mat,
                "covar_module": ScaleKernel(RBFKernel()),
            },
            ValueError,
            "one length scale per input dimension",
        ),
        (
            lambda X_train_mat, Y_train_mat: {
                "train_X": X_train_mat,
                "train_Y": Y_train_mat,
                "mean_module": LinearMean(N_DIM),
            },
            ValueError,
            "ConstantMean",
        ),
        (
            lambda X_train_mat, Y_train_mat: {
                "train_X": X_train_mat,
                "train_Y": Y_train_mat,
                "covar_module": ScaleKernel(
                    RBFKernel(ard_num_dims=N_DIM, lengthscale_prior=SmoothedBoxPrior(0.01, 10.0))
                ),
            },
            ValueError,
            "GpFlash supports a LogNormalPrior",
        ),
        (
            # GPyTorch would evaluate this density at exp(lengthscale).
            lambda X_train_mat, Y_train_mat: {
                "train_X": X_train_mat,
                "train_Y": Y_train_mat,
                "covar_module": RBFKernel(
                    ard_num_dims=N_DIM, lengthscale_prior=GammaPrior(3.0, 6.0, transform=torch.exp)
                ),
            },
            ValueError,
            "take no transform",
        ),
        (
            lambda X_train_mat, Y_train_mat: {
                "train_X": X_train_mat,
                "train_Y": Y_train_mat,
                "covar_module": RBFKernel(
                    ard_num_dims=N_DIM,
                    lengthscale_prior=LogNormalPrior(
                        torch.arange(N_DIM, dtype=torch.float64), torch.ones(N_DIM, dtype=torch.float64)
                    ),
                ),
            },
            ValueError,
            "several values of loc",
        ),
        (
            lambda X_train_mat, Y_train_mat: {
                "train_X": X_train_mat,
                "train_Y": Y_train_mat,
                "covar_module": RBFKernel(ard_num_dims=N_DIM),
                "mean_module": ConstantMean(constant_prior=LogNormalPrior(0.0, 1.0)),
            },
            ValueError,
            "mean_module.mean_prior",
        ),
        (
            lambda X_train_mat, Y_train_mat: {
                "train_X": X_train_mat,
                "train_Y": Y_train_mat,
                "train_Yvar": torch.full_like(Y_train_mat, 0.01),
                "likelihood": FixedNoiseGaussianLikelihood(noise=torch.full((N_TRAIN,), 0.01, dtype=torch.float64)),
            },
            ValueError,
            "learn_additional_noise=True",
        ),
        (
            lambda X_train_mat, Y_train_mat: {
                "train_X": X_train_mat,
                "train_Y": Y_train_mat,
                "likelihood": OtherGaussianLikelihood(),
            },
            ValueError,
            "Unsupported likelihood OtherGaussianLikelihood",
        ),
    ],
)
def test_unsupported_models_are_refused(data, make_model_kwargs, error, match):
    X_train_mat, Y_train_mat, _ = data
    with pytest.raises(error, match=match):
        GpFlashFittedSingleTaskGP(**make_model_kwargs(X_train_mat, Y_train_mat))


def test_kernel_without_scale_kernel_fixes_hp_sig2_k(data):
    # Without a ScaleKernel the outputscale is 1, so GpFlash fixes hp_sig2_k there; any other fixed value is refused.
    X_train_mat, Y_train_mat, X_post_mat = data
    model = fit(GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat, covar_module=RBFKernel(ard_num_dims=N_DIM)))
    assert model.mll_optz_result().hp_val_struct.hp_sig2_k == 1.0
    assert_matches_gpflash(model, X_post_mat, sig2_f_val="estimate")
    optz_opts = gpflash.OptzOptions()
    optz_opts.hp_sig2_k.fixed_val_vec = 0.5
    with pytest.raises(ValueError, match="no ScaleKernel"):
        GpFlashFittedSingleTaskGP(
            X_train_mat, Y_train_mat, covar_module=RBFKernel(ard_num_dims=N_DIM), optz_opts=optz_opts
        )


def test_priors_in_optz_opts_are_refused(data):
    # The modules carry the priors, so a prior in optz_opts could disagree with them.
    X_train_mat, Y_train_mat, _ = data
    optz_opts = gpflash.OptzOptions()
    optz_opts.length_scale_prior.kind = gpflash.HpPriorKind.LogNormal
    with pytest.raises(ValueError, match="length_scale_prior must be unset"):
        GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat, optz_opts=optz_opts)


# Priors on the lengthscale, the outputscale and the noise variance, one set per GPyTorch prior kind GpFlash maps.
PRIOR_SETS = {
    "gamma": (GammaPrior(3.0, 6.0), GammaPrior(2.0, 0.15), GammaPrior(1.1, 0.05)),
    "half_cauchy": (HalfCauchyPrior(1.0), HalfCauchyPrior(1.0), HalfCauchyPrior(0.1)),
    "normal": (NormalPrior(0.6, 0.3), NormalPrior(1.0, 0.5), NormalPrior(0.01, 0.02)),
}


@pytest.mark.parametrize("prior_set_name", list(PRIOR_SETS))
def test_prior_kinds_match_gpytorch(data, prior_set_name):
    # GpFlash's log prior, MLL and posterior match GPyTorch's at the fitted hyperparameters, and a GpFlash fit started
    # at fit_gpytorch_mll's optimum is at least as good by GPyTorch's objective.
    X_train_mat, Y_train_mat, X_post_mat = data
    lengthscale_prior, outputscale_prior, noise_prior = PRIOR_SETS[prior_set_name]

    def make_modules():
        return {
            "covar_module": ScaleKernel(
                RBFKernel(
                    ard_num_dims=N_DIM, lengthscale_prior=lengthscale_prior, lengthscale_constraint=GreaterThan(2.5e-2)
                ),
                outputscale_prior=outputscale_prior,
                outputscale_constraint=Interval(1e-3, 1e3),
            ),
            "likelihood": GaussianLikelihood(noise_prior=noise_prior, noise_constraint=GreaterThan(1e-4)),
        }

    model = fit(GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat, **make_modules()))
    assert_matches_gpflash(model, X_post_mat, sig2_f_val="estimate")

    reference = fit(SingleTaskGP(X_train_mat, Y_train_mat, **make_modules()))
    hp_val_init_struct = gpflash.HpVal()
    hp_val_init_struct.hp_gamma_vec = 1.0 / reference.covar_module.base_kernel.lengthscale.detach().numpy().ravel()
    hp_val_init_struct.hp_sig2_k = reference.covar_module.outputscale.item()
    hp_val_init_struct.hp_sig2_f_val = reference.likelihood.noise.item()
    optz_opts = gpflash.OptzOptions()
    optz_opts.hp_val_init_struct = hp_val_init_struct
    from_reference = fit(GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat, optz_opts=optz_opts, **make_modules()))
    reference_objective_val = gpytorch_objective(reference)
    assert gpytorch_objective(from_reference) >= reference_objective_val - 1e-6 * abs(reference_objective_val)


@pytest.mark.parametrize("n_dim", [2, 6, 20])
def test_default_model_reaches_botorch_optimum(n_dim):
    # SingleTaskGP and GpFlashFittedSingleTaskGP with their default modules maximize one MLL plus log prior. Each may
    # find a different local optimum, so each starts at the other's: by GPyTorch's objective, GpFlash from BoTorch's
    # optimum is no worse, and BoTorch from GpFlash's stays there. GpFlashBoTorchModel's default has the same objective.
    gen = torch.Generator().manual_seed(n_dim)
    X_train_mat = torch.rand(15, n_dim, generator=gen, dtype=torch.float64)
    Y_train_mat = torch.sin(3.0 * X_train_mat[:, :2]).sum(dim=-1, keepdim=True)
    Y_train_mat += 0.05 * torch.randn(15, 1, generator=gen, dtype=torch.float64)
    reference = fit(SingleTaskGP(X_train_mat, Y_train_mat))
    model = fit(GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat))
    restarted = SingleTaskGP(X_train_mat, Y_train_mat)
    restarted.load_state_dict(model.state_dict())
    fit(restarted)

    # What GPyTorch's float32 prior parameters and the start's noise, which lacks GpFlash's nugget, shift the objective.
    rel_tol = 1e-6
    hp_val_init_struct = gpflash.HpVal()
    hp_val_init_struct.hp_gamma_vec = 1.0 / reference.covar_module.lengthscale.detach().numpy().ravel()
    hp_val_init_struct.hp_sig2_f_val = reference.likelihood.noise.item()
    from_reference_optz_opts = gpflash.OptzOptions()
    from_reference_optz_opts.hp_val_init_struct = hp_val_init_struct
    from_reference = fit(GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat, optz_opts=from_reference_optz_opts))
    reference_objective_val = gpytorch_objective(reference)
    assert gpytorch_objective(from_reference) >= reference_objective_val - rel_tol * abs(reference_objective_val)

    objective_val = gpytorch_objective(model)
    assert gpytorch_objective(restarted) <= objective_val + rel_tol * abs(objective_val)

    native_optz_opts = make_botorch_default_optz_opts(n_dim)
    native_optz_opts.hp_val_init_struct = model.mll_optz_result().hp_val_struct
    native_optz_opts.local_optz.max_evals = 1  # a fit stopped after one evaluation stays at its start
    native = fit(GpFlashBoTorchModel(X_train_mat, Y_train_mat, optz_opts=native_optz_opts))
    assert native.mll_optz_result().mll_plus_ln_prior() == pytest.approx(
        model.mll_optz_result().mll_plus_ln_prior(), rel=rel_tol
    )


def test_map_gradient_matches_gpytorch_autograd(data):
    # GpFlash's gradient of the MLL plus the log prior against GPyTorch's autograd at one point, not at two optima. The
    # models coincide when GPyTorch's constant is GpFlash's closed-form hp_beta (the envelope theorem then equates the
    # partials) and its noise is sig2_f_val plus GpFlash's nugget, where the noise prior is also evaluated. Their
    # gradients differ by what is left:
    # - GpFlash's nugget eta follows the length scales, while GPyTorch's noise is held: GpFlash's gradient carries
    #   d mll / d noise * d eta / d l more, added to GPyTorch's with d eta / d l from a central difference of eta.
    # - GPyTorch holds its priors' parameters in float32, so GpFlash's side uses those rounded values.
    # - GPyTorch evaluates the length scale prior in float32: its gradient is good to a few float32 eps of its terms.
    # What remains is float64 rounding, of order eps cond(Sigma) (calc_rounding_tol).
    import math

    X_train_mat, Y_train_mat, _ = data
    reference = SingleTaskGP(X_train_mat, Y_train_mat)
    lengthscale_vec = np.array([0.4, 0.7, 1.1])
    sig2_f_val = 0.02
    train_data = gpflash.TrainingData()
    train_data.X_ntrain_ndim_mat = reference.train_inputs[0].numpy()
    train_data.f_val_train_vec = reference.train_targets.numpy()
    train_data.sig2_f_val = "estimate"
    optz_opts = make_botorch_default_optz_opts(N_DIM)
    hp_val_struct = gpflash.HpVal()
    hp_val_struct.hp_gamma_vec = 1.0 / lengthscale_vec
    hp_val_struct.hp_sig2_k = 1.0
    hp_val_struct.hp_sig2_f_val = sig2_f_val
    mll_result = gpflash.eval_mll(train_data, hp_val_struct, optz_opts.model_options, return_mll_grad=True)
    noise_var = sig2_f_val + mll_result.kmat_eta  # hp_sig2_k = 1

    def calc_kmat_eta(lengthscale_eval_vec):
        hp_val_eval_struct = gpflash.HpVal(hp_val_struct)
        hp_val_eval_struct.hp_gamma_vec = 1.0 / lengthscale_eval_vec
        return gpflash.eval_mll(train_data, hp_val_eval_struct, optz_opts.model_options).kmat_eta

    # Truncation of order step^2, far below rounding at eta's size.
    fd_step = 1e-4
    d_eta_d_lengthscale_vec = np.array(
        [
            (calc_kmat_eta(lengthscale_vec + fd_step * unit_vec) - calc_kmat_eta(lengthscale_vec - fd_step * unit_vec))
            / (2.0 * fd_step)
            for unit_vec in np.eye(N_DIM)
        ]
    )

    reference.covar_module.lengthscale = torch.tensor(lengthscale_vec)
    reference.likelihood.noise = torch.tensor(noise_var, dtype=torch.float64)  # a Python float would pass float32
    reference.mean_module.constant = torch.tensor(mll_result.hp_beta_vec[0])
    mll = ExactMarginalLogLikelihood(reference.likelihood, reference)
    reference.train()
    (mll(reference(*reference.train_inputs), reference.train_targets) * N_TRAIN).backward()
    grad_lengthscale_vec = reference.covar_module.raw_lengthscale.grad.numpy().ravel()  # raw is the value itself
    grad_lengthscale_vec = (
        grad_lengthscale_vec + mll_result.mll_hp_grad_struct.d_mll_d_hp_sig2_f_val * d_eta_d_lengthscale_vec
    )
    grad_noise_val = reference.likelihood.noise_covar.raw_noise.grad.item()

    def d_ln_prior_d_quantity(quantity_val, log_normal_prior):
        ln_mean, ln_stddev = log_normal_prior.loc.item(), log_normal_prior.scale.item()  # float32 values, as GPyTorch's
        return (-1.0 - (math.log(quantity_val) - ln_mean) / ln_stddev**2) / quantity_val

    # GpFlash's priors are these, to float32 rounding.
    lengthscale_prior = reference.covar_module.lengthscale_prior
    noise_prior = reference.likelihood.noise_covar.noise_prior
    assert lengthscale_prior.loc.item() == pytest.approx(optz_opts.length_scale_prior.ln_mean, rel=1e-6)
    assert noise_prior.loc.item() == pytest.approx(optz_opts.hp_sig2_f_val.prior.ln_mean, rel=1e-6)

    # d/d lengthscale = d/d hp_gamma times -1 / lengthscale^2.
    gpflash_grad_lengthscale_vec = -mll_result.mll_hp_grad_struct.d_mll_d_hp_gamma_vec / lengthscale_vec**2 + [
        d_ln_prior_d_quantity(lengthscale_val, lengthscale_prior) for lengthscale_val in lengthscale_vec
    ]
    gpflash_grad_noise_val = mll_result.mll_hp_grad_struct.d_mll_d_hp_sig2_f_val + d_ln_prior_d_quantity(
        noise_var, noise_prior
    )
    rounding_tol = calc_rounding_tol(reference)
    # The length scale prior's gradient, -1 / l - (ln l - ln_mean) / (ln_stddev^2 l), is the sum of these two terms.
    ln_mean, ln_stddev = lengthscale_prior.loc.item(), lengthscale_prior.scale.item()
    prior_term_scale = np.max(
        1.0 / lengthscale_vec + np.abs(np.log(lengthscale_vec) - ln_mean) / (ln_stddev**2 * lengthscale_vec)
    )
    np.testing.assert_allclose(
        gpflash_grad_lengthscale_vec,
        grad_lengthscale_vec,
        rtol=rounding_tol,
        atol=10.0 * np.finfo(np.float32).eps * prior_term_scale,
    )
    assert gpflash_grad_noise_val == pytest.approx(grad_noise_val, rel=rounding_tol)


def test_unsupported_mean_model_options_are_refused(data):
    X_train_mat, Y_train_mat, _ = data
    n_dim = X_train_mat.shape[-1]
    for field_name, val, match in (
        ("mean_model_degree_vec", [1], "constant mean model"),
        ("mean_model_power_nterm_ndim_mat", np.ones((1, n_dim)), "constant mean model"),
        ("hp_beta_fixed_vec", [0.5], "hp_beta_fixed_vec"),
    ):
        optz_opts = gpflash.OptzOptions()
        setattr(optz_opts.model_options, field_name, val)
        with pytest.raises(ValueError, match=match):
            GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat, optz_opts=optz_opts)


def test_symmetry_model_is_refused(data):
    # GPyTorch's kernels have no mirror, so the GPyTorch model could not hold the fit.
    X_train_mat, Y_train_mat, _ = data
    optz_opts = gpflash.OptzOptions()
    optz_opts.model_options.symmetry_spec.mirror_sign_vec = np.array([-1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="symmetry_spec must be off"):
        GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat, optz_opts=optz_opts)


def test_unbounded_fit_with_unconstrained_modules(data):
    # use_bounds = False is accepted when every module's constraint is Positive(), and the fit matches GpFlash's.
    X_train_mat, Y_train_mat, X_post_mat = data
    optz_opts = gpflash.OptzOptions()
    optz_opts.use_bounds = False
    model = fit(GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat, optz_opts=optz_opts, **sq_exp_modules(N_DIM)))
    assert_matches_gpflash(model, X_post_mat, sig2_f_val="estimate")


def test_tensor_observation_noise_with_per_point_noise(data):
    # With a fixed-noise likelihood, a tensor of noise variances, in the standardized space, is added as given.
    X_train_mat, Y_train_mat, X_post_mat = data
    train_Yvar = torch.linspace(0.005, 0.02, N_TRAIN, dtype=torch.float64).unsqueeze(-1)
    model = fit(GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat, train_Yvar=train_Yvar))
    noise_tensor = torch.linspace(0.01, 0.1, N_POST, dtype=torch.float64).unsqueeze(-1)
    with torch.no_grad():
        noise_var_tensor = (
            model.posterior(X_post_mat, observation_noise=noise_tensor).variance - model.posterior(X_post_mat).variance
        )
    Y_var_val = model.outcome_transform.stdvs.item() ** 2  # to the original units
    np.testing.assert_allclose(noise_var_tensor.numpy(), noise_tensor.numpy() * Y_var_val, rtol=1e-9)


@pytest.mark.parametrize("field_name", ["x_spread_method", "x_scale_vec"])
def test_input_spread_in_optz_opts_is_refused(data, field_name):
    # The lengthscale's constraint and prior are in the inputs' units, not multiples of the spread.
    X_train_mat, Y_train_mat, _ = data
    optz_opts = gpflash.OptzOptions()
    value = gpflash.XSpreadMethod.StdDev if field_name == "x_spread_method" else np.array([2.0])
    setattr(optz_opts, field_name, value)
    with pytest.raises(ValueError, match="must be unset"):
        GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat, optz_opts=optz_opts)


def test_bounded_mean_constant_is_refused(data):
    X_train_mat, Y_train_mat, _ = data
    mean_module = ConstantMean(constant_constraint=Interval(5.0, 6.0))
    with pytest.raises(ValueError, match="no bounds on its constant"):
        GpFlashFittedSingleTaskGP(X_train_mat, Y_train_mat, mean_module=mean_module)
