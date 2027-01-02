# GpFlash for Python

Fast, exact Gaussian process regression. GpFlash fits the hyperparameters by the marginal log likelihood (MLL) and its
analytic gradient, and its posterior gives:

- the mean and variance, with their gradients in the points;
- the joint posterior of groups of points, and joint samples;
- sample paths: functions drawn from the posterior, each evaluable anywhere with its gradient;
- leave-one-out predictions at every training point, without refits;
- conditioning on new observations, without a refit.

`gpflash.torch` passes these gradients to torch's autograd, `gpflash.sklearn` makes GpFlash a scikit-learn regressor,
`gpflash.openmdao` an OpenMDAO surrogate model, and `gpflash.botorch` a model for Bayesian optimization with BoTorch and
Ax. Python bindings to the header-only C++ library [GpFlash](https://github.com/marchildon/gpflash).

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
mean and one optimization. `GaussianProcess(kernel_spec="sq_exp")` picks another kernel. Any other choice is a field of
`OptzOptions`, under its C++ name:

```python
optz_opts = gpflash.OptzOptions()
optz_opts.model_options.kernel_spec = "rat_quad"  # or gpflash.KernelId.RatQuad
optz_opts.model_options.mean_model_degree_vec = [1]  # a linear mean model; README.md has products and given weights
optz_opts.n_ind_optz = 5  # 5 optimizations, the best kept
optz_opts.n_ind_optz_at_once = 5  # all at once, on one thread each: often faster, but 5 times the memory
optz_opts.length_scale_prior = gpflash.HpPrior.log_normal(ln_mean=0.0, ln_stddev=1.0)  # none by default
optz_opts.x_spread_method = gpflash.XSpreadMethod.PercentileRange  # length scales relative to each input's spread

gp = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, sig2_f_val="estimate")  # the noise variance
```

The [kernel table](https://github.com/marchildon/gpflash#kernels) lists the kernels. `gpflash.KernelSpec`
[combines them](https://github.com/marchildon/gpflash#sums-and-products-of-kernels) with `+` and `*`, each on all of the
inputs or on those `dims` names:

```python
from gpflash import KernelSpec

kernel_spec = KernelSpec("matern_5_2", dims=[0]) + KernelSpec("sq_exp") * KernelSpec("rat_quad", dims=[1])

gp = gpflash.GaussianProcess(kernel_spec=kernel_spec).fit(X_train_mat, f_val_train_vec)
gp.kernel_name()  # 'matern_5_2[0] + sq_exp * rat_quad[1]'
gp.hp_val_struct().hp_kern_weight_vec  # the weight of each term after the first, relative to it
gpflash.calc_idx_dim_of_hp_gamma_vec(kernel_spec, 2)  # [0, 0, 1, 1], the input of each hp_gamma_vec entry
```

[`OptzOptions.hpp`](https://github.com/marchildon/gpflash/blob/main/include/gpflash/optimization/search_space/OptzOptions.hpp)
and [`ModelOptions.hpp`](https://github.com/marchildon/gpflash/blob/main/include/gpflash/inputs/ModelOptions.hpp)
list every other option with its default: bounds, tolerances, the algorithm, the conditioning
limit, symmetry. The constructor copies the options, so they are set once;
`gp.optz_opts()` returns a copy. Array fields are copied in and out too, so assign a whole array:
`optz_opts.hp_gamma.ub_vec = [100.0, 10.0]`, or a number for every input. Every points argument is
`(n_points, n_dim)`, one point per row, and must be 2-D: a 1-D problem's points are `(n_points, 1)`,
a single point is `(1, n_dim)`.

| Method | Returns |
|---|---|
| `fit(X_train_mat, f_val_train_vec, *, sig2_f_val=0.0, f_grad_train_mat=None, sig2_f_grad=0.0, idx_train_w_der_vec=None, idx_dim_w_der_vec=None, n_train_w_der=None, n_der=None, hp_val_init_struct=None, n_post_cond_obs_max=0)` | `self`. `sig2_f_val` is the noise variance on the values: `0.0` for noise-free data, a known variance, a 1-D array of known variances, one per point, or `"estimate"` for the fit to estimate one. `hp_val_init_struct`, such as a previous fit's `hp_val_struct()`, is where the first optimization starts. `n_post_cond_obs_max` reserves room for observations that `GpPosterior.condition_on_observations` adds |
| `predict(X_post_mat, *, return_mean=True, return_var=True, return_mean_grad=False, return_var_grad=False, include_mean_model_var=False, include_noise=False, check_query_finite=True)` | A `PosteriorPrediction` with `mean_post_vec`, `var_post_vec`, `d_mean_post_d_x_post_mat` and `d_var_post_d_x_post_mat`; the gradients are `(n_post, n_dim)`, and a field not asked for is `None`. `include_mean_model_var` adds the uncertainty in the mean model weights to the variance, and `include_noise` the noise variance ([below](#the-variance-of-a-new-measurement)). With `check_query_finite=False`, a NaN or infinite point is not refused and gives NaN in every field |
| `sample_post(X_post_mat, n_sample, *, seed=0, include_mean_model_var=False, include_noise=False)` | `n_sample` joint samples of the target function, or with `include_noise` of new measurements, at the points, `(n_post, n_sample)`, one column per sample |
| `make_sample_paths(n_path, *, seed=0, n_fourier_term=1024)` | A `PosteriorSamplePaths`: `n_path` functions drawn from the posterior, each evaluable anywhere. `eval(X_post_mat)` gives every path at the points, `(n_post, n_path)`, and `eval_paired(X_post_mat, idx_path_vec, return_grad=False)` point `p` on path `idx_path_vec[p]`, a `SamplePathResult` with `path_val_vec` and the gradients `d_path_val_d_x_post_npost_ndim_mat`. The paths are approximate; `sample_post` is exact at given points |
| `calc_leave_one_out()` | Each training point predicted from all the others, without refits: a `LeaveOneOutResult` with `residual_vec` (the value minus that prediction), `var_post_vec`, `nugget_noise_vec`, `standardized_residual_vec` and `log_predictive_density_vec` |
| `eval_mll(X_train_mat, f_val_train_vec, hp_val_struct, *, return_mll_grad=False, sig2_f_val=0.0, f_grad_train_mat=None, sig2_f_grad=0.0, idx_train_w_der_vec=None, idx_dim_w_der_vec=None, n_train_w_der=None, n_der=None)` | The MLL at given hyperparameters, an `MllResult`. On noise-free data it solves `hp_sig2_k` in closed form, unless `OptzOptions.hp_sig2_k.fixed_val_vec` holds it, as the fit does |
| `make_posterior(X_train_mat, f_val_train_vec, hp_val_struct, *, sig2_f_val=0.0, f_grad_train_mat=None, sig2_f_grad=0.0, idx_train_w_der_vec=None, idx_dim_w_der_vec=None, n_train_w_der=None, n_der=None, n_post_cond_obs_max=0)` | `self`, with a posterior at given hyperparameters, without fitting |
| `hp_val_struct()`, `hp_beta_vec()`, `mll()`, `kernel_spec()`, `kernel_name()`, `optz_opts()` | The hyperparameters, the mean model weights, the MLL, the kernel and the options. |
| `posterior()`, `mll_optz_result()` | The `GpPosterior` that `predict` evaluates, and the fit's `MllOptzResult`, for the C++ interface below |
| `to_summary_string()` | A short report of the fit |
| `save_precompute(path)` / `GaussianProcess.load_posterior(path)` | An HDF5 file the C++ library also reads; a loaded model predicts but holds no fit |
| `load_posterior_verified(path, X_train_mat, f_val_train_vec, hp_val_struct, *, sig2_f_val=0.0, f_grad_train_mat=None, sig2_f_grad=0.0, idx_train_w_der_vec=None, idx_dim_w_der_vec=None, n_train_w_der=None, n_der=None, n_post_cond_obs_max=0)` | `self`, loaded from a file only if these data, hyperparameters and `n_post_cond_obs_max` produced it |

The joint posterior of groups of points and conditioning on new observations are on the posterior itself,
`gp.posterior()`: `eval_joint_post` and `condition_on_observations` ([The C++ interface](#the-c-interface)).

Invalid inputs raise `gpflash.InvalidInputError`, a
`ValueError`, from either layer, except that an array of the wrong shape raises a plain `ValueError` and an argument
of the wrong type a `TypeError`. A cache file that cannot be opened, written or replaced raises its subclass
`gpflash.FileAccessError`.

A small nugget keeps every fit well conditioned (`ModelOptions.cond_max`), so a noise-free model matches its training
data closely rather than exactly.

### The variance of a new measurement

`predict` gives the variance of the target function `f(x)`. A new measurement `y = f(x) + eps` also has its own noise,
which `include_noise=True` adds, as for comparing predictions with new data:

```python
rng = np.random.default_rng(0)
y_train_vec = f_val_train_vec + 0.1 * rng.normal(size=len(f_val_train_vec))
gp = gpflash.GaussianProcess().fit(X_train_mat, y_train_vec, sig2_f_val="estimate")

var_f_vec = gp.predict(X_train_mat).var_post_vec  # of the function
var_y_vec = gp.predict(X_train_mat, include_noise=True).var_post_vec  # of a new measurement
# var_y_vec == var_f_vec + gp.hp_val_struct().hp_sig2_f_val
```

The mean and the gradients are the same for both. The option is refused with a noise variance per training point, which
does not give the noise at a new one: add your own value to `var_post_vec`.

### Fitting gradients

Where the gradients of the target function are known, `f_grad_train_mat` of shape `(n_train, n_dim)`, one gradient per
row, makes the model gradient-enhanced. `sig2_f_grad` is the noise variance on those gradients, given as `sig2_f_val`
is: `"estimate"` returns it in `hp_sig2_f_grad`, and an array has one entry per column of `f_grad_train_mat`.
`predict` and everything else are unchanged. It needs the `sq_exp`, `matern_5_2`, `rat_quad` or `periodic` kernel; the
[main README](https://github.com/marchildon/gpflash#gradient-enhanced-models) sets out the model.

```python
f_grad_train_mat = np.column_stack((3 * np.cos(3 * X_train_mat[:, 0]), 2 * X_train_mat[:, 1]))  # (n_train, n_dim)

gp = gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, f_grad_train_mat=f_grad_train_mat)
```

When only some derivatives are known, `idx_train_w_der_vec` lists the points that have them, as rows of `X_train_mat`,
and `idx_dim_w_der_vec` the inputs, as its columns, in any order; `None` means all. `f_grad_train_mat` then has one row
per point listed and one column per input listed, in the lists' order.

```python
# The derivative in the second input alone, at every other point.
idx_train_w_der_vec, idx_dim_w_der_vec = np.arange(0, len(X_train_mat), 2), [1]
gp = gpflash.GaussianProcess().fit(
    X_train_mat,
    f_val_train_vec,
    f_grad_train_mat=f_grad_train_mat[np.ix_(idx_train_w_der_vec, idx_dim_w_der_vec)],
    idx_train_w_der_vec=idx_train_w_der_vec,
    idx_dim_w_der_vec=idx_dim_w_der_vec,
)
```

For the first points or the first inputs, their number will do instead: `n_train_w_der=10`, `n_der=1`.

[`GpFlashBoTorchModel`](#botorch-and-ax) takes gradients too, as `train_Y_grad`.

## The C++ interface

The C++ library's interface is also available under its C++ names: `TrainingData`, `HpVal`,
`ModelOptions`, `OptzOptions`, `eval_mll`, `select_hp_with_max_mll`, `make_posterior`,
`GpPosterior`, `load_posterior` and the rest, so the
[C++ README](https://github.com/marchildon/gpflash#readme) documents this layer too. Only the arrays
differ: as everywhere in Python, points are rows. A matrix or cube has C++'s axes in reverse, and its
name says so: C++'s `X_ndim_ntrain_mat` is `X_ntrain_ndim_mat`, `(n_train, n_dim)`, and its
`X_ndim_njoint_ngroup_cube` is `X_ngroup_njoint_ndim_cube`. Samples have a row per point too:
`(n_post, n_sample)`, or `(n_group, n_joint, n_sample)`. A message from C++ gives the C++ name and shape.

```python
# The quick start's training data.
train_data = gpflash.TrainingData()
train_data.X_ntrain_ndim_mat = X_train_mat
train_data.f_val_train_vec = f_val_train_vec

hp_val_struct = gpflash.HpVal()
hp_val_struct.hp_gamma_vec = [1.0, 1.0]  # inverse length scales
mll_result = gpflash.eval_mll(train_data, hp_val_struct, gpflash.ModelOptions(), return_mll_grad=True)
print(mll_result.mll, mll_result.mll_hp_grad_struct.d_mll_d_hp_gamma_vec)
```

`eval_mll_with_metric_grad` adds the derivative with respect to the metric of the kernel's distance, for a search of
your own over rotated and scaled inputs, `L` being lower triangular. Before the search, divide each input by its
standard deviation, and multiply its gradients by it, so that `L = I` is a reasonable start:

```python
L_mat = np.array([[1.0, 0.0], [0.5, 2.0]])
train_data.X_ntrain_ndim_mat = X_train_mat @ L_mat
hp_val_struct.hp_gamma_vec = [1.0, 1.0]  # L_mat scales the inputs instead
model_opts = gpflash.ModelOptions()
model_opts.kmat_eig_max_ub_method = gpflash.EigMaxUbMethod.Trace

mll_result = gpflash.eval_mll_with_metric_grad(train_data, hp_val_struct, model_opts)
d_mll_d_metric_mat = mll_result.mll_hp_grad_struct.d_mll_d_metric_ndim_ndim_mat
d_mll_d_L_mat = np.tril(2.0 * np.linalg.solve(L_mat.T, d_mll_d_metric_mat))
```

Numerical failures raise `gpflash.NumericalFailureError`, an `ArithmeticError`. The enums
(`KernelId`, `OptzStopReason`, ...) are Python `enum.Enum` subclasses.

### Inspecting a fit and a saved file

```python
mll_optz_result = gp.mll_optz_result()
mll_optz_result.build_best_local_optz_result().stop_reason  # why the winning solve stopped
mll_optz_result.calc_hp_at_bound_struct().to_summary_string()  # which hyperparameters a bound holds
print(gpflash.to_multistart_report_string(mll_optz_result))  # every optimization, where each started and landed

gp.save_precompute("model.h5")  # the posterior, as an HDF5 file
cache_info = gpflash.peek_info("model.h5")  # the file's header, without loading it
print(cache_info.to_summary_string())  # kernel, MLL, size, note, writing version
```

`save_multistart_report` writes the report to a file. `GpPosterior.post_model_info()` is the
record of the fit a posterior came from, and `calc_default_cache_path` names a file after the
kernel and the training set's shape. `GpPosterior.lin_sol_sigma_residual_vec()` is the weights of the
posterior mean, and `make_eta_result(M_mat)` the nugget GpFlash adds to a matrix, with the row that sets it.
Names that differ from C++: enum values `None` are `None_` (a Python keyword),
`to_kernel_name` is `kernel_name`, and `to_summary_string(HpAtBound)` is `HpAtBound.to_summary_string()`.

The Python package leaves out MPI: a fit runs in one process, using its cores through OpenMP. One
call differs from C++: `GpPosterior.eval_joint_post` takes its shared points last.

`GpPosterior.eval_joint_post` gives each group's joint posterior, and
`GpPosterior.condition_on_observations(obs_data)` returns the posterior given more observations at its
hyperparameters; `condition_on_observations_inplace` changes the posterior itself.
`GpPosterior.make_sample_paths` and `GpPosterior.calc_leave_one_out` are what `GaussianProcess`'s wrap.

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
`eval_joint_post` and `eval_joint_post_blocks` take `include_mean_model_var` and `include_noise`, as `predict` does, and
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

- **Parameters:** `kernel`, a name, a `KernelId` or a `gpflash.KernelSpec`; `mean_model_degree`; `sig2_f_val`, the noise
  variance, `"estimate"` by default; `n_ind_optz`, the number of optimizations, more than 1 for a multistart fit, and
  `n_ind_optz_at_once`, how many of them run at once, for more memory; and `x_spread_method` (`"std_dev"`,
  `"percentile_range"`, `"mad"`, `"none"` or `"auto"`, the default, which is `"std_dev"`) or
  `x_scale_vec`, which search the length scales relative to each input's spread. Priors, bounds and symmetry are
  `GaussianProcess`'s, through `OptzOptions`, which cannot be pickled and so is not a parameter.
- **Predictions:** `predict` returns the mean, and with `return_std` its standard deviation or with `return_cov` the
  joint covariance, of the target function without the noise. `return_mean_grad` and `return_std_grad` add their
  gradients in the points, `(n_samples, n_features)` each, which scikit-optimize reads when it optimizes its
  acquisition function with L-BFGS, its default. `sample_y` draws joint samples; an int `random_state`
  is the seed.
- **The fitted model:** `gp_` is the `GaussianProcess`, for sample paths, leave-one-out and the rest; `mll_` is the
  fit's MLL. A pickled regressor keeps its data and hyperparameters and rebuilds the posterior when loaded, without
  the fit's record, `mll_optz_result()`.

## OpenMDAO

`pip install gpflash[openmdao]` adds `gpflash.openmdao.GpFlashSurrogate`, a surrogate model for
[OpenMDAO](https://openmdao.org)'s `MetaModelUnStructuredComp`. It predicts the posterior mean and gives OpenMDAO the
mean's exact gradient, so a gradient-based driver can optimize through it.

```python
import openmdao.api as om
from gpflash.openmdao import GpFlashSurrogate

comp = om.MetaModelUnStructuredComp(default_surrogate=GpFlashSurrogate())
comp.add_input("x", np.zeros(2), training_data=X_train_mat)
comp.add_output("f", 0.0, training_data=f_val_train_vec)

prob = om.Problem()
prob.model.add_subsystem("surrogate", comp, promotes=["*"])
prob.setup()
prob.set_val("x", [0.4, 0.6])
prob.run_model()
print(prob.get_val("f"), prob.compute_totals(of=["f"], wrt=["x"]))
```

- **Options:** `GpFlashRegressor`'s, except that `sig2_f_val`, the noise variance, is 0 by default, as for the data most
  simulations give. With `eval_rmse=True`, OpenMDAO also keeps the posterior standard deviation, as the output's
  `"rmse"` metadata.
- **Gradient data:** `f_grad_train`, `(n_train, n_output, n_dim)`, or `(n_train, n_dim)` for a scalar output, and its
  noise `sig2_f_grad`. OpenMDAO passes only values to a surrogate, so give the gradients to the output's own one:
  `comp.add_output("f", 0.0, training_data=f_val_train_vec, surrogate=GpFlashSurrogate(f_grad_train=f_grad_train_mat))`.
- **Several outputs** each get a fit of their own, as does each entry of an array output; `gp_list` has the fitted
  `GaussianProcess` of each entry.

## BoTorch and Ax

`pip install gpflash[botorch]` adds `gpflash.botorch`, GpFlash as a [BoTorch](https://botorch.org) model, and
`gpflash[ax]` adds [Ax](https://ax.dev). BoTorch keeps `SingleTaskGP` as its default; to use GpFlash, build one of:

| Model | Fit | Posterior | Use it when |
|---|---|---|---|
| `GpFlashBoTorchModel` | GpFlash | GpFlash, with gradients through torch's autograd | the default: no GPyTorch model to keep in step, and any GpFlash kernel, sum or product of kernels, mean model or symmetry |
| `GpFlashFittedSingleTaskGP` | GpFlash | GPyTorch, from the fitted hyperparameters | you need a `SingleTaskGP` afterwards, or GPyTorch's own conditioning |

- **Arguments:** both take `SingleTaskGP`'s: `train_X`, `train_Y`, an optional `train_Yvar` of known noise variances,
  `outcome_transform` and `input_transform`, as float64 tensors on the CPU. An input transform with parameters to fit,
  such as `Warp`, is refused.
- **Fit:** BoTorch's `fit_gpytorch_mll` calls their `custom_fit`. By default both fit BoTorch's default model, with
  `SingleTaskGP`'s log-normal priors and an output scale of 1. On `GpFlashBoTorchModel`, `optz_opts` picks any kernel,
  mean model or prior GpFlash has; `GpFlashFittedSingleTaskGP` takes them from its GPyTorch modules, and reads
  `LogNormalPrior`, `GammaPrior`, `HalfCauchyPrior` and `NormalPrior`, without a `transform`.
- **Sums and products of kernels:** `GpFlashBoTorchModel(..., optz_opts=make_botorch_default_optz_opts(n_dim,
  kernel_spec))` fits a `gpflash.KernelSpec` with BoTorch's default priors on each of its length scales and on the
  noise. Ax's feature importances then read one length scale per input, averaged over the kernels that read it.
- **Gradient data:** `GpFlashBoTorchModel(train_X, train_Y, train_Y_grad=..., train_Y_grad_var=...)` is
  gradient-enhanced. `train_Y_grad`, `(n_train_w_der, n_der)`, holds the gradients in the original units, at the
  points `idx_train_w_der_vec` in the inputs `idx_dim_w_der_vec`, as [above](#fitting-gradients), or without a list at
  the first points or in the first inputs. `train_Y_grad_var` is their known noise
  variance, one or one per input; without it the fit estimates one. The transforms must only scale and shift, as
  `Normalize` and `Standardize` do. New observations are values.
- **Look-ahead:** `condition_on_observations` and `fantasize` work on `GpFlashBoTorchModel`, also in a `ModelListGP`, so
  the knowledge gradient, integrated posterior variance, max-value entropy and multi-step look-ahead run on it. The mean
  model weights are held fixed, as BoTorch holds a constant mean.
- **Sample paths:** BoTorch's `draw_matheron_paths` on `GpFlashBoTorchModel` returns GpFlash's sample paths
  (`GaussianProcess.make_sample_paths`), so `PathwiseThompsonSampling`, `get_optimal_samples` and joint entropy search
  run on it. `torch.manual_seed` fixes the paths.
- **Leave-one-out:** BoTorch's `loo_cv`, which Ax's cross-validation uses, runs on `GpFlashBoTorchModel` without refits.
  It is refused with known noise variances per point, where Ax fits one model per fold instead, and with gradient data.
  `model.gp_posterior().calc_leave_one_out()` works for every model, in the transformed space.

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
kernels with one length scale per input, and on `GpFlashBoTorchModel` any GpFlash kernel, sum or product of kernels,
mean model or symmetry; a constant mean; an estimated noise variance or known ones per point; log-normal, gamma,
half-Cauchy and normal priors; and analytic and Monte Carlo acquisition functions with any `q`.

What they do not: the GPU, multi-task and multi-fidelity models, GPyTorch's composite kernels, fully Bayesian
hyperparameters, and input transforms with parameters to fit, such as `Warp`, which both refuse. Use BoTorch's own
models for those.

GpFlash's OpenMP runtime and torch's share the process; see [Threads](#threads).

## Threads

Fits and queries run in parallel with OpenMP and release the GIL, so other Python threads run
meanwhile. The cache calls (`peek_info`, `peek_kernel_spec`, `load_posterior`,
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

`ruff check .` and `ruff format .`, with the version `.github/workflows/ci.yml` pins, keep the Python files and the
READMEs' Python blocks in the style CI checks. After changing `python/src/bindings.cpp`, regenerate the type stubs with
`pybind11-stubgen gpflash._core -o python` (it writes `python/gpflash/_core.pyi`), then change the `__version__` line it
writes to `__version__: str`, so the stub carries no copy of the version. Also change each enum member from `Name:
typing.ClassVar[EnumName]` to `Name = ...`, so type checkers see it as a member. Then run `ruff check --fix` and `ruff
format` on it, and wrap any docstring line `ruff check` still reports as too long.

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
