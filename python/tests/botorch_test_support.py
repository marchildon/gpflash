"""What the BoTorch tests share: the fit, a pair of models from one optimization, and the rounding they allow."""

import numpy as np
import torch
from botorch.fit import fit_gpytorch_mll
from gpytorch.constraints import Positive
from gpytorch.kernels import RBFKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood

import gpflash
from gpflash.botorch import GpFlashFittedSingleTaskGP


def fit(model):
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    return model


def sq_exp_optz_opts():
    optz_opts = gpflash.OptzOptions()
    optz_opts.model_options.kernel_spec = gpflash.KernelId.SqExp
    return optz_opts


def sq_exp_modules(n_dim, is_noise_var_estimated=True):
    """GPyTorch modules for the model sq_exp_optz_opts() fits: a ScaleKernel around an RBFKernel and a noise variance
    without priors or a floor."""
    modules = {"covar_module": ScaleKernel(RBFKernel(ard_num_dims=n_dim))}
    if is_noise_var_estimated:
        modules["likelihood"] = GaussianLikelihood(noise_constraint=Positive())
    return modules


def gpytorch_objective(model):
    """What fit_gpytorch_mll maximizes, the MLL plus the log prior, at the model's hyperparameters, times n_train:
    ExactMarginalLogLikelihood divides by it."""
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    model.train()
    with torch.no_grad():
        value = mll(model(*model.train_inputs), model.train_targets).item() * model.train_targets.shape[-1]
    model.eval()
    return value


def make_reference_at_fit(native, *args, **kwargs):
    """The GPyTorch model at the hyperparameters of native, a GpFlashBoTorchModel fitted with sq_exp_optz_opts().

    A fit stopped after one evaluation stays at its start, so comparing the two models takes one optimization only.
    Two would stop apart by the optimizer's accuracy, far more than the rounding the comparisons allow.
    """
    optz_opts = sq_exp_optz_opts()
    optz_opts.model_options = native.mll_optz_result().model_options  # the same nugget, through cond_max
    optz_opts.hp_val_init_struct = native.mll_optz_result().hp_val_struct
    optz_opts.local_optz.max_evals = 1
    return fit(GpFlashFittedSingleTaskGP(*args, optz_opts=optz_opts, **kwargs))


def calc_rounding_tol(model):
    """What rounding allows when GpFlash and GPyTorch solve with a squared exponential model's Sigma, in the
    standardized space: means and variances differ by a few eps cond(Sigma), so 10 eps cond(Sigma) bounds them."""
    X_train_mat = model.train_inputs[0]
    with torch.no_grad():
        noise_var_vec = model.likelihood.noise.expand(X_train_mat.shape[0])
        Sigma = model.covar_module(X_train_mat).to_dense() + torch.diag(noise_var_vec)
    return 10.0 * np.finfo(np.float64).eps * torch.linalg.cond(Sigma).item()


def assert_posteriors_match(posterior, reference_posterior, reference):
    """Two posteriors at the same hyperparameters agree to rounding, in reference's original output units.

    The rounding also grows with the size of the terms each posterior sums before they cancel: the targets' distance
    from the mean model for the mean, and the prior variance for the variance. A fit whose mean model sits far from the
    targets would otherwise use most of the tolerance."""
    tol = calc_rounding_tol(reference)
    Y_std_val = reference.outcome_transform.stdvs.item()
    X_train_mat = reference.train_inputs[0]
    with torch.no_grad():
        mean_scale = max(1.0, (reference.train_targets - reference.mean_module(X_train_mat)).abs().max().item())
        var_scale = max(1.0, reference.covar_module(X_train_mat).to_dense().diagonal().max().item())
    np.testing.assert_allclose(
        posterior.mean.numpy(), reference_posterior.mean.numpy(), rtol=0.0, atol=tol * mean_scale * Y_std_val
    )
    np.testing.assert_allclose(
        posterior.variance.numpy(), reference_posterior.variance.numpy(), rtol=0.0, atol=tol * var_scale * Y_std_val**2
    )


def add_nugget_to_noise_vars(model):
    """Make a fixed-noise model's Sigma GpFlash's, hp_sig2_k (K + kmat_eta I) + (1 + kmat_eta) V, for noise that differs
    by point: the second noise holds hp_sig2_k kmat_eta alone, as one value cannot hold kmat_eta V."""
    kmat_eta = model.likelihood.second_noise.item() / model.mll_optz_result().hp_val_struct.hp_sig2_k
    model.train()  # so that eval() rebuilds GPyTorch's prediction caches
    model.likelihood.noise_covar.noise = model.likelihood.noise_covar.noise * (1.0 + kmat_eta)
    model.eval()
