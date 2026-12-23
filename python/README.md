# GpFlash for Python

Fast, exact Gaussian process regression. GpFlash fits the hyperparameters by the marginal log likelihood (MLL) and its
analytic gradient, and its posterior gives:

- the mean and variance, with their gradients in the points;
- the joint posterior of groups of points, and joint samples;
- sample paths: functions drawn from the posterior, each evaluable anywhere with its gradient;
- leave-one-out predictions at every training point, without refits;
- conditioning on new observations, without a refit.

`gpflash.torch` passes these gradients to torch's autograd, `gpflash.sklearn` makes GpFlash a scikit-learn regressor,
and `gpflash.botorch` makes GpFlash a model for Bayesian optimization with BoTorch and Ax. Python bindings to the
header-only C++ library [GpFlash](https://github.com/marchildon/gpflash).

```
pip install gpflash
```

Wheels for Linux, macOS on Apple silicon and Windows need nothing else installed: BLAS/LAPACK, HDF5, NLopt and the
OpenMP runtime are included.

## Quick start

```python
import numpy as np
import gpflash

n_dim = 2
n_train = 50
n_post = 100

# Training data: n_train points, one per row, and the target function's values there.
rng = np.random.default_rng(0)
X_train_mat = rng.random((n_train, n_dim))
f_val_train_vec = np.sin(3 * X_train_mat[:, 0]) + X_train_mat[:, 1] ** 2

gp = gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec)  # the Matern 5/2 kernel and a constant mean

# The posterior mean and variance at n_post new points.
X_post_mat = rng.random((n_post, n_dim))
posterior_prediction = gp.predict(X_post_mat)
mean_post_vec = posterior_prediction.mean_post_vec  # (n_post)
var_post_vec = posterior_prediction.var_post_vec  # (n_post)

print(gp.to_summary_string())  # MLL, optimality, evaluations, bounds hit
print(gp.hp_val_struct())  # hp_sig2_k, hp_sig2_f_val, hp_gamma_vec, hp_kern_extra_vec
```

More complete programs are in [`examples/`](https://github.com/marchildon/gpflash/tree/main/examples).

## `GaussianProcess`

The options are C++'s `OptzOptions`, passed to the constructor; the data, with its noise
variances, go to `fit`. `GaussianProcess()` uses the defaults: the Matern 5/2 kernel, a constant
mean and one optimization. Any other choice is a field of `OptzOptions`, under its C++ name:

```python
optz_opts = gpflash.OptzOptions()
optz_opts.model_options.kernel_id = gpflash.KernelId.RatQuad  # or gpflash.parse_kernel_id("rat_quad")
optz_opts.model_options.mean_model_degree_vec = [1]  # a linear mean model
optz_opts.use_multistart = True  # 5 optimizations, the best kept
optz_opts.n_ind_optz = 5
optz_opts.hp_gamma_prior.kind = gpflash.HpPriorKind.LogNormal  # no prior by default; with one, the fit
optz_opts.hp_gamma_prior.ln_mean = 0.0  # maximizes the MLL plus the log prior of the length scales
optz_opts.hp_gamma_prior.ln_stddev = 1.0
optz_opts.x_spread_method = gpflash.XSpreadMethod.PercentileRange  # length scales relative to each input's spread

gp = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, sig2_f_val=-1.0)  # estimate the noise
```

The [kernel table](https://github.com/marchildon/gpflash#kernels) lists the kernels.
[`OptzOptions.hpp`](https://github.com/marchildon/gpflash/blob/main/include/gpflash/optimization/search_space/OptzOptions.hpp)
and [`ModelOptions.hpp`](https://github.com/marchildon/gpflash/blob/main/include/gpflash/inputs/ModelOptions.hpp)
list every other option with its default: bounds, tolerances, the algorithm, the conditioning
limit, symmetry. The constructor copies the options, so they are set once;
`gp.optz_opts()` returns a copy. Array fields are copied in and out too, so assign a whole array:
`optz_opts.hp_gamma_ub_vec = [100.0]` works; `optz_opts.hp_gamma_ub_vec[0] = 100.0` changes only
a copy. Every points argument is `(n_points, n_dim)`, one point per row,
and must be 2-D: a 1-D problem's points are `(n_points, 1)`, a single point is `(1, n_dim)`.

| Method | Returns |
|---|---|
| `fit(X_train_mat, f_val_train_vec, *, sig2_f_val=0.0, f_grad_train_mat=None, sig2_f_grad=0.0, n_train_w_der=None, n_dim_w_der=None, hp_val_init_struct=None, n_post_cond_obs_max=0)` | `self`. `sig2_f_val` is the noise variance on the values: `0.0` for noise-free data, a known variance > 0, a negative value to estimate it, or a 1-D array of known noise variances, one per point, each >= 0. `hp_val_init_struct`, such as a previous fit's `hp_val_struct()`, is where the first optimization starts. `n_post_cond_obs_max` leaves room in the posterior for that many observations `GpPosterior.condition_on_observations` may add, which makes the posterior differ slightly from the fitted model |
| `predict(X_post_mat, *, return_mean=True, return_var=True, return_mean_grad=False, return_var_grad=False, include_mean_model_var=False, check_query_finite=True)` | A `PosteriorPrediction` with `mean_post_vec`, `var_post_vec`, `d_mean_post_d_x_post_mat` and `d_var_post_d_x_post_mat`; the gradients are `(n_post, n_dim)`, and a field not asked for is `None`. The variance costs `O(n_row^2)` per point against `O(n_row)` for the mean. `include_mean_model_var` adds the uncertainty in the mean model weights to the variance, as universal Kriging does. With `check_query_finite=False`, a NaN or infinite point is not refused and gives NaN in every field |
| `sample_post(X_post_mat, n_sample, *, seed=0, include_mean_model_var=False)` | `n_sample` joint samples of the target function at the points, `(n_post, n_sample)`, one column per sample; the same seed gives the same standard normals on every platform, so the samples agree up to rounding |
| `make_sample_paths(n_path, *, seed=0, n_fourier_term=1024)` | A `SamplePaths`: `n_path` functions drawn from the posterior, each evaluable anywhere. `eval(X_post_mat)` gives every path at the points, `(n_post, n_path)`, and `eval_paired(X_post_mat, idx_path_vec, *, return_grad=False)` point `p` on path `idx_path_vec[p]`, with its gradient as a row. The paths hold the mean model weights fixed, and where the posterior variance is far below `sigma_k^2`, as near dense data, their variance can be off by a large factor, low or high |
| `calc_leave_one_out()` | Each training point predicted from all the others, without refits: a `LeaveOneOutResult` with each point's `residual_vec` (its value minus that prediction), `var_post_vec` and `nugget_noise_vec`, and two scores with the noise included, `standardized_residual_vec` and `log_predictive_density_vec`. A gradient-enhanced model's point is left out with its derivatives |
| `eval_mll(X_train_mat, f_val_train_vec, hp_val_struct, *, return_mll_grad=False, sig2_f_val=0.0, f_grad_train_mat=None, sig2_f_grad=0.0, n_train_w_der=None, n_dim_w_der=None)` | The MLL at given hyperparameters, an `MllResult`. On noise-free data it solves `hp_sig2_k` in closed form, unless `OptzOptions.hp_sig2_k_fixed` holds it, as the fit does |
| `make_posterior(X_train_mat, f_val_train_vec, hp_val_struct, *, sig2_f_val=0.0, f_grad_train_mat=None, sig2_f_grad=0.0, n_train_w_der=None, n_dim_w_der=None, n_post_cond_obs_max=0)` | `self`, with a posterior at given hyperparameters, without fitting |
| `hp_val_struct()`, `hp_beta_vec()`, `mll()`, `kernel_id()`, `optz_opts()` | The hyperparameters, the mean model weights, the MLL, the kernel and the options |
| `posterior()`, `mll_optz_result()` | The `GpPosterior` that `predict` evaluates, and the fit's `MllOptzResult`, for the C++ interface below |
| `to_summary_string()` | A short report of the fit |
| `save_precompute(path)` / `GaussianProcess.load_posterior(path)` | An HDF5 file the C++ library also reads; a loaded model predicts but holds no fit |
| `load_posterior_verified(path, X_train_mat, f_val_train_vec, hp_val_struct, *, sig2_f_val=0.0, f_grad_train_mat=None, sig2_f_grad=0.0, n_train_w_der=None, n_dim_w_der=None, n_post_cond_obs_max=0)` | `self`, loaded from a file only if these data, hyperparameters and `n_post_cond_obs_max` produced it |

The joint posterior of groups of points and conditioning on new observations are on the posterior itself,
`gp.posterior()`: `eval_joint_post` and `condition_on_observations` ([The C++ interface](#the-c-interface)).

Invalid inputs raise `gpflash.InvalidInputError`, a
`ValueError`, from either layer, except that an array of the wrong shape raises a plain `ValueError` and an argument
of the wrong type a `TypeError`. A cache file that cannot be opened, written or replaced raises its subclass
`gpflash.FileAccessError`.

A noise-free fit adds a small nugget to the kernel matrix's diagonal, sized from `ModelOptions.cond_max`, so the factorization is
always well conditioned; predictions at the training points then match the data closely rather
than exactly.

### Fitting gradients

Where the gradients of the target function are known, `f_grad_train_mat` of shape `(n_train, n_dim)`, one gradient per
row, makes the model gradient-enhanced. `sig2_f_grad` is the noise variance on those gradients, by `sig2_f_val`'s sign
rule, so a negative value estimates it as `hp_sig2_f_grad`; a 1-D array gives known ones instead, one per input with
derivatives. `predict` and everything else are unchanged. It needs the `sq_exp`, `matern_5_2`, `rat_quad` or `periodic`
kernel; the [main README](https://github.com/marchildon/gpflash#gradient-enhanced-models) sets out the model.

```python
f_grad_train_mat = np.column_stack((3 * np.cos(3 * X_train_mat[:, 0]), 2 * X_train_mat[:, 1]))  # (n_train, n_dim)

gp = gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, f_grad_train_mat=f_grad_train_mat)
```

When only some derivatives are known, `n_train_w_der` says that they are at the first points, `n_dim_w_der` that they
are in the first inputs, and `f_grad_train_mat` is `(n_train_w_der, n_dim_w_der)`; `None` means all. Order the points and
the inputs to put those with derivatives first, the inputs in every query too: GpFlash cannot detect a wrong order.
Predictions and their gradients still cover every input.

```python
# The derivative in the first input alone, at the first 10 points.
gp = gpflash.GaussianProcess().fit(
    X_train_mat, f_val_train_vec, f_grad_train_mat=f_grad_train_mat[:10, :1], n_train_w_der=10, n_dim_w_der=1
)
```

The BoTorch models below take values alone, since BoTorch has no model for gradient data.

## The C++ interface

The C++ library's interface is also available under its C++ names: `TrainingData`, `HpVal`,
`ModelOptions`, `OptzOptions`, `eval_mll`, `select_hp_with_max_mll`, `make_posterior`,
`GpPosterior`, `load_posterior` and the rest, so the
[C++ README](https://github.com/marchildon/gpflash#readme) documents this layer too. It keeps the
C++ shapes: points are columns, so `TrainingData.X_ndim_ntrain_mat` is `(n_dim, n_train)`.

```python
# The quick start's training data, transposed to the C++ layout.
train_data = gpflash.TrainingData()
train_data.X_ndim_ntrain_mat = X_train_mat.T  # (n_dim, n_train)
train_data.f_val_train_vec = f_val_train_vec

hp_val_struct = gpflash.HpVal()
hp_val_struct.hp_gamma_vec = [1.0, 1.0]  # inverse length scales
mll_result = gpflash.eval_mll(train_data, hp_val_struct, gpflash.ModelOptions(), return_mll_grad=True)
print(mll_result.mll, mll_result.mll_hp_grad_struct.d_mll_d_hp_gamma_vec)
```

Numerical failures raise `gpflash.NumericalFailureError`, an `ArithmeticError`. The enums
(`KernelId`, `OptzStopReason`, ...) are Python `enum.Enum` subclasses.

### Inspecting a fit and a saved file

```python
mll_optz_result = gp.mll_optz_result()
mll_optz_result.build_best_local_optz_result().stop_reason  # why the winning solve stopped
mll_optz_result.calc_hp_at_bound_struct().to_summary_string()  # which hyperparameters a bound holds
gpflash.print_multistart_report(mll_optz_result)  # every optimization, where each started and landed

gp.save_precompute("model.h5")  # the posterior, as an HDF5 file
cache_info = gpflash.peek_info("model.h5")  # the file's header, without loading it
gpflash.print_cache_info(cache_info)  # kernel, MLL, size, note, writing version
```

`save_multistart_report` writes the report to a file. `GpPosterior.post_model_info()` is the
record of the fit a posterior came from, and `calc_default_cache_path` names a file after the
kernel and the training set's shape. `GpPosterior.lin_sol_sigma_residual_vec()` is the weights of the
posterior mean, and `make_eta_result(M_mat)` the nugget GpFlash adds to a matrix, with the row that sets it.
Names that differ from C++: enum values `None` are `None_` (a Python keyword),
`to_kernel_name` is `kernel_name`, and `to_summary_string(HpAtBound)` is `HpAtBound.to_summary_string()`.

The Python package leaves out MPI: a fit runs in one process, using its cores through OpenMP. Two
calls differ from C++: `GpPosterior.condition_on_observations` conditions in place unless
`keep_base_posterior` is set, and `GpPosterior.eval_joint_post` takes its shared points last.

`GpPosterior.eval_joint_post` gives each group's joint posterior, and
`GpPosterior.condition_on_observations(obs_data)` conditions a posterior on more observations at its
hyperparameters, in place unless `keep_base_posterior=True`.
`GpPosterior.make_sample_paths` and `GpPosterior.calc_leave_one_out` are what `GaussianProcess`'s wrap, with the
points as columns.

## `gpflash.torch`

`gpflash.torch` runs GpFlash's posterior and marginal log likelihood on torch tensors, with GpFlash's
analytic gradients passed to autograd. It needs torch (`pip install torch`); `import gpflash` does
not import it.

```python
import torch
import gpflash.torch

X_post_tensor = torch.rand(100, 2, dtype=torch.float64, requires_grad=True)
mean_tensor, var_tensor = gpflash.torch.eval_post(gp.posterior(), X_post_tensor)
var_tensor.sum().backward()  # X_post_tensor.grad holds the gradient
```

`eval_joint_post` and `eval_joint_post_blocks` give each group's joint posterior, the latter with its
covariances in blocks, `eval_sample_paths_paired` each point's value on its own sample path, and `eval_mll` the
MLL at hyperparameter tensors, differentiable in each, for a fit or a sampler in torch. `eval_post`,
`eval_joint_post` and `eval_joint_post_blocks` take `include_mean_model_var`, as `predict` does, and
`eval_post(..., return_var=False)` skips the variance. All take float64 tensors, skip gradient work
under `torch.no_grad()`, refuse `create_graph=True` (so no second derivatives), and do not support
`torch.func`'s transforms.

## scikit-learn

`pip install gpflash[sklearn]` adds `gpflash.sklearn.GpFlashRegressor`, GpFlash as a scikit-learn regressor with
`GaussianProcessRegressor`'s interface, so pipelines, cross-validation, hyperparameter searches and tools that take a
scikit-learn regressor with `predict(X, return_std=True)` use GpFlash's fit and posterior. That includes the Bayesian
optimization of [scikit-optimize](https://scikit-optimize.github.io): pass it as `gp_minimize`'s or `Optimizer`'s
`base_estimator`.

```python
from sklearn.model_selection import GridSearchCV
from gpflash.sklearn import GpFlashRegressor

regressor = GpFlashRegressor(kernel="matern_5_2").fit(X_train_mat, f_val_train_vec)
mean_vec, std_vec = regressor.predict(X_post_mat, return_std=True)
search = GridSearchCV(GpFlashRegressor(), {"kernel": ["sq_exp", "matern_5_2"]}).fit(X_train_mat, f_val_train_vec)

from skopt import gp_minimize  # pip install scikit-optimize

result = gp_minimize(
    lambda x: (x[0] - 0.3) ** 2 + x[1] ** 2, [(0.0, 1.0), (-1.0, 1.0)], base_estimator=GpFlashRegressor()
)
```

- **Parameters:** `kernel`, a name or `KernelId`; `mean_model_degree`; `sig2_f_val`, the noise variance, estimated by
  default (`-1.0`), as in `GaussianProcess.fit`; `n_ind_optz`, the number of optimizations, more than 1 for a
  multistart fit; and `x_spread_method` (`"std_dev"`, `"percentile_range"`, `"mad"` or `"none"`, the default) or
  `x_scale_vec`, which search the length scales relative to each input's spread. scikit-optimize's `Optimizer` passes
  a model its points unscaled, so set one for ranges far from unit size, such as `[0, 1e6]`. Priors, bounds and
  symmetry are `GaussianProcess`'s, through `OptzOptions`, which cannot be pickled and so is not a parameter.
- **Predictions:** `predict` returns the mean, and with `return_std` its standard deviation or with `return_cov` the
  joint covariance, of the target function without the noise. `return_mean_grad` and `return_std_grad` add their
  gradients in the points, `(n_samples, n_features)` each, which scikit-optimize reads when it optimizes its
  acquisition function with L-BFGS, its default. `sample_y` draws joint samples; an int `random_state`
  is the seed.
- **The fitted model:** `gp_` is the `GaussianProcess`, for sample paths, leave-one-out and the rest; `mll_` is the
  fit's MLL. A pickled regressor keeps its data and hyperparameters and rebuilds the posterior when loaded, without
  the fit's record, `mll_optz_result()`.

## BoTorch and Ax

`pip install gpflash[botorch]` adds `gpflash.botorch`, GpFlash as a [BoTorch](https://botorch.org) model, and
`gpflash[ax]` adds [Ax](https://ax.dev). BoTorch keeps `SingleTaskGP` as its default; to use GpFlash, build one of:

| Model | Fit | Posterior | Use it when |
|---|---|---|---|
| `GpFlashBoTorchModel` | GpFlash | GpFlash, with gradients through torch's autograd | the default: no GPyTorch model to keep in step, and any GpFlash kernel, mean model or symmetry |
| `GpFlashFittedSingleTaskGP` | GpFlash | GPyTorch, from the fitted hyperparameters | you need a `SingleTaskGP` afterwards, or GPyTorch's own conditioning |

- **Arguments:** both take `SingleTaskGP`'s: `train_X`, `train_Y`, an optional `train_Yvar` of known noise variances,
  `outcome_transform` and `input_transform`, as float64 tensors on the CPU. An input transform with parameters to fit,
  such as `Warp`, is refused.
- **Fit:** BoTorch's `fit_gpytorch_mll` calls their `custom_fit`. By default both fit BoTorch's default model, with
  `SingleTaskGP`'s log-normal priors and an output scale of 1. On `GpFlashBoTorchModel`, `optz_opts` picks any kernel,
  mean model or prior GpFlash has; `GpFlashFittedSingleTaskGP` takes them from its GPyTorch modules, and reads
  `LogNormalPrior`, `GammaPrior`, `HalfCauchyPrior` and `NormalPrior`, without a `transform`.
- **Look-ahead:** `GpFlashBoTorchModel`'s `condition_on_observations` and `fantasize` use GpFlash's conditioning
  (`GpPosterior.condition_on_observations`), differentiably in the observations, so the knowledge gradient, integrated
  posterior variance, max-value entropy and multi-step look-ahead run on it, also in a `ModelListGP`. Conditioning holds
  the mean model weights fixed, as BoTorch holds a constant mean.
- **Sample paths:** BoTorch's `draw_matheron_paths` on `GpFlashBoTorchModel` returns GpFlash's sample paths
  (`GaussianProcess.make_sample_paths`), so `PathwiseThompsonSampling`, `get_optimal_samples` and joint entropy search
  run on it, for the squared exponential, Matérn and rational quadratic kernels. `torch.manual_seed` fixes the paths.
- **Leave-one-out:** GpFlash's own is `calc_leave_one_out`, on `GaussianProcess` and on the posterior.
  `GpFlashBoTorchModel.forward` is the prior, so BoTorch's `loo_cv`, and Ax's leave-one-out cross-validation through it,
  take `O(n_train^3)` without refits. With known noise variances per point, which the likelihood cannot hold, Ax fits
  one model per fold instead, and `model.gp_posterior().calc_leave_one_out()` gives GpFlash's leave-one-out in the
  transformed space.

```python
import torch
from botorch.acquisition import qLogNoisyExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood

from gpflash.botorch import GpFlashBoTorchModel

X_train_mat = torch.rand(20, 2, dtype=torch.float64)
Y_train_mat = torch.sin(3 * X_train_mat).sum(dim=-1, keepdim=True)
model = GpFlashBoTorchModel(X_train_mat, Y_train_mat)
fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
acqf = qLogNoisyExpectedImprovement(model, X_baseline=X_train_mat)
bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.float64)
X_next_mat, _ = optimize_acqf(acqf, bounds=bounds, q=2, num_restarts=8, raw_samples=128)
```

With Ax, import `gpflash.botorch.ax` once, which registers the model, and name it in the
generation strategy:

```python
import gpflash.botorch.ax  # noqa: F401
from ax.generators.torch.botorch_modular.surrogate import SurrogateSpec
from ax.generators.torch.botorch_modular.utils import ModelConfig
from gpflash.botorch import GpFlashBoTorchModel

surrogate_spec = SurrogateSpec(model_configs=[ModelConfig(botorch_model_class=GpFlashBoTorchModel)])
# Then, in the strategy: GenerationStep(generator=Generators.BOTORCH_MODULAR,
#                                      generator_kwargs={"surrogate_spec": surrogate_spec}, ...)
```

What the models cover: one output (several go in a `ModelListGP`); the squared exponential and Matérn 5/2 and 3/2
kernels with one length scale per input, and on `GpFlashBoTorchModel` any GpFlash kernel, mean model or symmetry; a
constant mean; an estimated noise variance or known ones per point; log-normal, gamma, half-Cauchy and normal priors;
and analytic and Monte Carlo acquisition functions with any `q`.

What they do not: the GPU, multi-task and multi-fidelity models, composite kernels, fully Bayesian hyperparameters, and
input transforms with parameters to fit, such as `Warp`, which both refuse. Use BoTorch's own models for those.

GpFlash's OpenMP runtime and torch's share the process; see [Threads](#threads).

## Threads

Fits and queries run in parallel with OpenMP and release the GIL, so other Python threads run
meanwhile. The cache calls (`peek_info`, `peek_kernel_id`, `load_posterior`,
`load_posterior_verified`, `GpPosterior.save_precompute` and the `GaussianProcess` methods that call
them) read and write HDF5, which is not built thread-safe, so GpFlash runs them one at a time: a
second cache call waits for the first, even on another file. Conditioning a posterior in place waits
for running queries of any posterior to finish, and queries started meanwhile wait for it.
`OMP_NUM_THREADS` sets the most threads used; except on macOS, small models and batches use fewer.
On macOS the module carries its own OpenMP runtime, linked in and hidden, so it loads beside another
library's, such as PyTorch's. Two runtimes in one process can still slow each other down when both
run threads at once; if that happens, use fewer.

`gpflash.set_num_threads(4)` sets the count from Python instead, for calls from every Python thread, and
`gpflash.set_num_threads(None)` goes back to `OMP_NUM_THREADS`. Neither reaches a BLAS that keeps its own
thread count: Accelerate on macOS, and the OpenBLAS in the Windows wheel.

`gpflash.show_config()` prints the versions, the BLAS, the CPU features in use and the thread settings.
Please include it when you report a problem; it holds no path, host or user name.

## Building from source

`pip install .` from a clone of the repository builds the module with CMake. It needs a C++14
compiler and the C++ library's dependencies; the
[C++ README](https://github.com/marchildon/gpflash#building) lists them per platform. On macOS,
point CMake at Homebrew's OpenMP:

```
CMAKE_ARGS="-DOpenMP_ROOT=$(brew --prefix libomp)" pip install ".[test]"
pytest python/tests
```

`ruff check .` and `ruff format .`, with the version `.github/workflows/ci.yml` pins, keep the Python
files and the READMEs' Python blocks in the style CI checks. After changing `python/src/bindings.cpp`, regenerate the type stubs with
`pybind11-stubgen gpflash._core -o python` (it writes `python/gpflash/_core.pyi`), then change the
`__version__` line it writes to `__version__: str`, so the stub carries no copy of the version, and the
return type of `GpPosterior.condition_on_observations` from `typing.Any` to `GpPosterior`. Also change each enum
member from `Name: typing.ClassVar[EnumName]` to `Name = ...`, so type checkers see it as a member. Then run
`ruff check --fix` and `ruff format` on it, and wrap any docstring line `ruff check` still reports as too long.

## Citing

If you use GpFlash, please cite the paper,
[arXiv:2610.16861](https://arxiv.org/abs/2610.16861):

```bibtex
@misc{marchildon2026gpflash,
  title         = {GpFlash: Maximizing Speed and Minimizing Memory for Gaussian Process Training and Prediction},
  author        = {Marchildon, Andr{\'e}},
  year          = {2026},
  eprint        = {2610.16861},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2610.16861}
}
```

## License

Apache License 2.0. The wheels also contain compiled third-party libraries under their own
licenses; `LICENSES_bundled.txt`, installed with the package metadata, reproduces them.
