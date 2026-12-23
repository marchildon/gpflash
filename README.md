# GpFlash

[![PyPI](https://img.shields.io/pypi/v/gpflash)](https://pypi.org/project/gpflash/)
[![CI](https://github.com/marchildon/gpflash/actions/workflows/ci.yml/badge.svg)](https://github.com/marchildon/gpflash/actions/workflows/ci.yml)
[![Wheels](https://github.com/marchildon/gpflash/actions/workflows/wheels.yml/badge.svg)](https://github.com/marchildon/gpflash/actions/workflows/wheels.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2610.16861-b31b1b)](https://arxiv.org/abs/2610.16861)

Header-only C++ Gaussian process library: marginal log-likelihood (MLL) and its analytic
gradient, posterior mean and variance, and hyperparameter fitting. Dense and
exact — see [Assumptions and limitations](#assumptions-and-limitations).

The algorithms are those of **"GpFlash: Maximizing Speed and Minimizing Memory for
Gaussian Process Training and Prediction"**, A. Marchildon
([arXiv:2610.16861](https://arxiv.org/abs/2610.16861)) — referred to throughout as
**the GpFlash paper**. It derives the model, the marginal log likelihood and every
gradient expression, which this README does not restate. If you use GpFlash, please cite
it; GitHub's "Cite this repository" button, from `CITATION.cff`, gives the reference.

From Python, `pip install gpflash` installs it with every dependency included:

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
```

[`python/README.md`](python/README.md) covers the Python package; the rest of this README covers the C++ library.

## Requirements

C++14, Armadillo 9.870 or later, a BLAS/LAPACK with the standard 32-bit integer interface (Accelerate on macOS and
OpenBLAS elsewhere by default; not an ILP64 build such as openblas64), OpenMP, HDF5 for the optional
[posterior cache](#posterior-caching), and [NLopt](https://github.com/stevengj/nlopt), which only the optimizer calls
([Two build configurations](#two-build-configurations)). Building the tests needs CMake 3.22 or later.
[Building](#building) shows how a consumer's CMake project links the headers.

HDF5 1.10 or later; 1.14.4 or later in the 1.14 series, since 1.14.0 to 1.14.3 crash at exit after a save that failed
part way, as on a full disk. Include `hdf5.h` after GpFlash's headers: Armadillo selects the HDF5 API it calls only when
it includes HDF5 first.

On Windows, an unpatched OpenBLAS 0.3.34 built with clang can crash or give wrong results in matrix products on CPUs
with AVX-512; use another version or build. The Python wheels bundle a 0.3.34 with the upstream fixes.

## Kernels

`ModelOptions::kernel_id` selects one; `parse_kernel_id` turns a name into a `KernelId`, in C++ and
Python. Every kernel fits `hp_gamma`, one per dimension: an inverse length scale, or
for `Periodic` an inverse period. `hp_kern_extra` holds whatever else it declares.
`ModelOptions::symmetry_spec` gives a kernel that supports it an even or odd mirror symmetry about
an axis-aligned plane. The last column is whether it can fit
[the gradients of the target function](#gradient-enhanced-models).

| `KernelId` | name | kernel | type | `hp_kern_extra` | symmetry | gradient-enhanced |
|---|---|---|---|---|---|---|
| `SqExp` | `sq_exp` | squared exponential | radial | none | yes | yes |
| `Matern52` | `matern_5_2` | Matérn 5/2, the default | radial | none | yes | yes |
| `Matern32` | `matern_3_2` | Matérn 3/2 | radial | none | yes | no |
| `RatQuad` | `rat_quad` | rational quadratic | radial | the shape `hp_rho` | yes | yes |
| `Periodic` | `periodic` | periodic | stationary | one amplitude per dimension | yes | yes |
| `Linear` | `linear` | inhomogeneous linear | inner product | none | no | no |
| `Quadratic` | `quadratic` | inhomogeneous quadratic | inner product | none | no | no |

Radial kernels are functions of the scaled distance alone. An inner-product kernel's diagonal
varies with the point. Adding a kernel means one header under `kernels/`, one entry in
`GPFLASH_KERNEL_LIST` (`inputs/KernelId.hpp`), and its include in `kernels/KernelDispatch.hpp`.

## Naming conventions

Names say what a value is and its shape: `_vec` and `_mat` suffixes, the shape in a matrix's name
(`X_ndim_ntrain_mat` is `(n_dim, n_train)`), `hp_` for a hyperparameter, `sig2_` for a variance, and `f_val`,
`f_grad` or `f_data` for what is observed of the target function. `grad` is a whole gradient and `der` one derivative of
it. The full list is in [`NAMING_CONVENTIONS.md`](NAMING_CONVENTIONS.md).

## Model conventions

```
Sigma = hp_sig2_k (K + eta W) + V
```

`W = diag(K)`, which is `I` when `K` has a unit diagonal. Where `K`'s diagonal varies, as every gradient-enhanced
model's does, or the noise differs by point, the noise is preconditioned with `K`: `W = diag(K) + V / hp_sig2_k`, so
the nugget scales the noise too.

- The prior mean is `basis(x)^T hp_beta_vec`. `ModelOptions::has_mean_model_constant` and
  `mean_model_degree_vec` choose the mean model basis `basis(x)`, defined in `mean/MeanModel.hpp`;
  the default is the constant mean model. The mean model weights `hp_beta_vec` are solved in closed
  form.
- `hp_sig2_k` is the signal variance, `sig2_f_val` the noise variance on the function
  evaluations, and `hp_sig2_f_val` the fit's estimate of `sig2_f_val` for when it is unknown.
- `V` is the noise covariance: for a gradient-free model, `sig2_f_val I`, or `diag(sig2_f_val_vec)` for noise variances
  known per point.

The sign of `sig2_f_val` decides which variances a fit searches; every gradient is analytic:

| `sig2_f_val` | noise variance | `hp_sig2_k` |
|---|---|---|
| `0` (default) | none | closed form, if the gradient data has no noise either |
| `> 0` | `sig2_f_val`, as given | searched |
| `< 0` | `hp_sig2_f_val`, searched | searched |

### Gradient-enhanced models

Where derivatives of the target function are known at the training points, a model can fit them with the values. Set
`TrainingData::f_grad_train_ndimwder_ntrainwder_mat`, `(n_dim, n_train)`, and every entry point takes it from there:

```cpp
train_data.f_grad_train_ndimwder_ntrainwder_mat = f_grad_ndim_ntrain_mat;
train_data.sig2_f_grad = 1e-4;  // the noise variance on the gradients: 0, known, or < 0 to estimate it
```

The derivatives may cover only some of the points, some of the inputs, or both. **The order matters:** in the training
data, put the points with derivatives before the others, and the inputs with derivatives before the others. Every query
must list its inputs in that same order; its points can be in any order. GpFlash cannot detect a wrong order, which fits
the wrong model without an error. Then set how many there are:

```cpp
train_data.n_train_w_der = 40;  // derivatives at the first 40 points, 0 (default) for all
train_data.n_dim_w_der = 2;     // in the first 2 inputs, 0 (default) for all
train_data.f_grad_train_ndimwder_ntrainwder_mat = f_grad_ndimwder_ntrainwder_mat;  // (2, 40)
```

- **Rows.** Each point owns its value row, followed by one derivative row per input with derivatives if it has any, so
  `Sigma` has `n_row = n_train + n_train_w_der n_dim_w_der` rows, `n_train (n_dim + 1)` with every derivative. The
  costs below are in terms of `n_row`.
- **`K`.** The block of points `i` and `j`, with `r = x_i - x_j`, holds the covariances of the value and the gradient at
  each: `[k, -d(k)/d(r)^T; d(k)/d(r), -d^2(k)/d(r)^2]`, less the rows and columns not given. The derivative rows'
  diagonal depends on `hp_gamma`, so `W` is not `I`.
- **`V`.** `sig2_f_val` on the value rows and `sig2_f_grad` on the derivative rows. `sig2_f_grad` follows the table
  above, estimated as `hp_sig2_f_grad`. `sig2_f_grad_vec` gives a known noise variance per input instead, for inputs of
  different units.
- **Mean model.** Its basis gains the derivative of each function on the derivative rows, with the same weights.
- **Fit.** `hp_sig2_f_grad` carries the units of a gradient squared, so `OptzOptions::hp_sig2_f_grad_lb`, `_ub` and
  `_init` are multiples of the mean square of the gradient data, not of the values' residual variance.
- **Posterior.** It is the posterior of the target function, so a query, the posterior gradient, the joint posterior and
  the cache all work as they do without gradient data. They cover every input, with derivatives or not.

More derivatives lower the error, and the fitting time follows `n_row`. So give every derivative when evaluating the
target function dominates the cost, and those of the inputs that matter most when the fitting time does. Medians over 20
sets of 60 noise-free points in 6 inputs, fitted with `sq_exp` on 4 threads of an M3 Pro; the error is the RMSE over the
target function's standard deviation:

| Derivatives given | `n_row` | Error, 2 inputs dominate | Error, all inputs matter | Fitting time |
|---|---|---|---|---|
| None | 60 | 0.081 | 0.39 | 1 ms |
| In the first 2 inputs, which dominate in the first function | 180 | 0.045 | 0.25 | 5 to 8 ms |
| In every input, at half the points | 240 | 0.048 | 0.19 | 7 to 11 ms |
| All | 420 | 0.027 | 0.11 | 18 to 26 ms |

### Addressing the ill-conditioning problem

A nugget `eta` on the diagonal of `K` guarantees that the matrix factorized has a condition number of at most
`cond_max` (default `1e10`), for every kernel, rather than merely improving the conditioning:
`eta = eig_max_ub / (cond_max - 1)`, where `eig_max_ub` bounds the largest eigenvalue of `K` scaled to a unit
diagonal and `ModelOptions::kmat_eig_max_ub_method` picks the bound. The default, Gershgorin's, reads the entries of
`K`, so `eta` depends on the hyperparameters, and its derivative is in the MLL gradient. The trace bound, `n_row`,
is constant and never tighter.

This is the method of
[Marchildon & Zingg, *Int. J. Numer. Methods Eng.* (2024), doi:10.1002/nme.7498](https://onlinelibrary.wiley.com/doi/10.1002/nme.7498)
([preprint](https://arxiv.org/abs/2307.05855)). A stationary `K` already has a unit diagonal;
otherwise, for a gradient-enhanced model, or where the noise differs by point, the matrix is first scaled to a unit
diagonal, the nugget is added there, and the factor is scaled back (`preconditioning/ConditionedCholesky.hpp`).
`make_eta_result(M_mat, cond_max)` (`preconditioning/EtaResult.hpp`) sizes the same nugget for a matrix built elsewhere,
and returns the row that sets Gershgorin's bound, which the nugget's derivative needs.

## Usage

[`examples/`](examples/README.md) holds complete programs in C++ and Python.

Three inputs, separated by how often they change: the **data** (`TrainingData`) is fixed for a
fit, the **hyperparameters** (`HpVal`) change every objective evaluation, and the **options**
(`ModelOptions`) are set once. All three are in `inputs/`; a fit takes its `ModelOptions` inside
`OptzOptions` (`optimization/search_space/`).

```cpp
#include "gpflash/optimization/HpOptimizer.hpp"       // select_hp_with_max_mll, make_posterior_from_fit
#include "gpflash/training/EvalMllDispatch.hpp"       // eval_mll

const int n_dim = 2, n_train = 50;

gpflash::TrainingData train_data;
train_data.X_ndim_ntrain_mat = arma::randu<arma::mat>(n_dim, n_train);  // one training point per column
train_data.f_val_train_vec = arma::randu<arma::vec>(n_train);           // values of the target function there
train_data.sig2_f_val = 0.0;                                            // noise variance; 0 = noise-free
```

### 1. Evaluate the MLL and its gradient

```cpp
gpflash::HpVal hp_val_struct;
hp_val_struct.hp_gamma_vec = arma::vec(n_dim, arma::fill::ones);  // inverse length scales

gpflash::ModelOptions model_opts;  // Matern52 and the constant mean model by default
gpflash::MllResult mll_result = gpflash::eval_mll(train_data, hp_val_struct, model_opts, /*return_mll_grad=*/true);
// mll_result.mll, mll_result.mll_hp_grad_struct.d_mll_d_hp_gamma_vec, and, with sig2_f_val = 0, mll_result.hp_sig2_k

// Another kernel. RatQuad reads its shape from hp_kern_extra_vec.
model_opts.kernel_id = gpflash::kernel::KernelId::RatQuad;
hp_val_struct.hp_kern_extra_vec = {2.0};
mll_result = gpflash::eval_mll(train_data, hp_val_struct, model_opts);
```

### 2. Fit the hyperparameters

`select_hp_with_max_mll` maximizes the MLL with the analytic gradient, in log space, within
box bounds, in one optimization by default. `OptzOptions` also sets:

- Priors: log-normal, gamma, half-Cauchy or normal, on the length scales and the variances (`hp_gamma_prior` and the
  others). The fit then maximizes the MLL plus the log prior.
- The start: `hp_val_init_struct` gives it, such as a previous fit's; `n_sampled_start_candidate` takes the best of
  that many points sampled from the bounds; `use_multistart` instead runs an optimization from each of `n_ind_optz`
  Latin-hypercube starts and keeps the best.
- Fixed hyperparameters: `hp_sig2_k_fixed`, `hp_gamma_fixed_vec` and `hp_kern_extra_fixed_vec`.
- Inputs in any units: `x_spread_method` searches each length scale relative to its dimension's spread (the standard
  deviation, or the percentile range or median absolute deviation, robust to outliers), so the `hp_gamma` bounds,
  start and prior need no tuning to the units; `x_scale_vec` gives the spread. Off by default. The data is not
  transformed, and every result stays in the inputs' units.

[`optimization/README.md`](include/gpflash/optimization/README.md) covers the fit in detail.

```cpp
gpflash::OptzOptions optz_opts;
optz_opts.model_options = model_opts;
gpflash::MllOptzResult mll_optz_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);
// mll_optz_result.hp_val_struct holds every fitted hyperparameter; to_summary_string(mll_optz_result) reports the fit
```

**Noise.** `TrainingData::sig2_f_val` is read by sign, as [Model conventions](#model-conventions)
tabulates. A negative value asks the fit to estimate the noise, returned in
`mll_optz_result.hp_val_struct.hp_sig2_f_val`. For noise variances known per point, set
`TrainingData::sig2_f_val_vec`, one entry per training point, and leave `sig2_f_val` at 0.

### 3. Evaluate the posterior

```cpp
// The fit's own options, so the posterior's kernel and nuggets match the fit's.
gpflash::GpPosterior posterior = gpflash::make_posterior_from_fit(train_data, mll_optz_result);

arma::mat X_ndim_npost_mat = arma::randu<arma::mat>(n_dim, 100);  // one query point per column
gpflash::PosteriorResult posterior_result = posterior.eval(X_ndim_npost_mat);
// posterior_result.mean_post_vec, posterior_result.var_post_vec; PosteriorOptions asks for gradients
```

`make_posterior(train_data, hp_val_struct, model_opts)` builds one from hyperparameters held
directly, and `fit_and_make_posterior(train_data, optz_opts)` fits and builds in one call.

The posterior also offers:

- `eval_joint_post(X_ndim_njoint_ngroup_cube)`, the joint posterior of each group of points, and through
  `JointPosteriorEval::calc_d_obj_d_x_post` the gradient of a scalar function of it. Points shared by every group are
  passed once and evaluated once.
- `calc_sample_post_mat(X_ndim_npost_mat, n_sample, seed)`, joint samples of the target function. The same seed
  gives the same standard normals on every platform, so the samples agree up to rounding.
- `condition_on_observations(obs_data)`, the posterior given `m` more observations at the same hyperparameters,
  which extends the factor in `O(n_row^2 m)` rather than factorizing again.
  `PosteriorBuildOptions::n_post_cond_obs_max` reserves room for them, at the cost of a slightly larger nugget, so
  the posterior differs slightly from the fitted model. The observations are values, without derivatives, also for a
  gradient-enhanced posterior.
- `make_sample_paths(n_path, seed)`, functions drawn from the posterior, each evaluable anywhere with its gradient,
  by Matheron's rule on a random Fourier feature draw of the prior. For the squared exponential, Matérn and rational
  quadratic kernels. The paths hold the mean model weights fixed. Their variance is close to the posterior's where
  that is a fair part of `sigma_k^2`, but where it is far below, as near dense data, it can be off by a large
  factor, either way: at the default 1024 Fourier features (`SamplePathOptions::n_fourier_term`), from a few
  percent to a few times the posterior's where that is 1e-4 of `sigma_k^2`.
- `calc_leave_one_out()`, each point predicted from all the others: its residual and variance, the standardized
  residual and the log predictive density, from one `O(n_row^3)` inverse rather than `n_train` refits, at the same
  hyperparameters and mean model weights. A point is left out with its derivatives.
- `eval_prior(X_ndim_npost_mat)`, the prior at a set of points.
- `lin_sol_sigma_residual_vec()`, the weights `v = Sigma^-1 (f_data_train - Basis hp_beta_vec)` of the posterior
  mean, `mean(x) = basis(x)^T hp_beta_vec + hp_sig2_k k_*^T v`, for code that works with the mean directly.

## Posterior caching

Building a posterior costs an `O(n_row^3)` Cholesky factorization and a query `O(n_row^2)` or
less, so a posterior can be saved once and reloaded where only predictions are needed.

```cpp
#include "gpflash/posterior_eval/GpPosterior.hpp"  // load_posterior; the verified load is in posterior_build/

posterior.save_precompute("model.h5", "fitted from wt_run_42.h5");  // the note is optional free text

auto posterior_loaded = gpflash::load_posterior("model.h5");  // no training data needed
auto posterior_checked = gpflash::load_posterior_verified(  // the fit's own inputs, or it refuses the file
        "model.h5", train_data, mll_optz_result.hp_val_struct, mll_optz_result.model_options);
```

[`posterior_cache/README.md`](include/gpflash/posterior_cache/README.md) covers what a file
holds, what each load checks, and when a load raises.

The cache is the only part that needs HDF5. A build can leave both out with CMake's `GPFLASH_USE_HDF5=OFF`, or
`GPFLASH_HAVE_POSTERIOR_CACHE=0` without CMake.

## Assumptions and limitations

Deliberate restrictions, not defects, collected here because most are invisible from the
signatures.

**What a kernel must satisfy.**

- `K` positive semi-definite. Load-bearing: the conditioning guarantee rests on
  `lambda_min(K) >= 0`. Any genuine kernel satisfies it; a hand-built combination need not.
- A positive diagonal, since the preconditioner divides by it. A kernel declaring a unit
  diagonal (`is_kern_diag_unity`) skips the preconditioner unless a symmetry model is on, the model is
  gradient-enhanced or the noise differs by point; `test_gpflash_kernel_contract` checks every kernel's
  declaration against its assembled diagonal.
- A kernel with a varying diagonal and extra hyperparameters must define
  `KernelBase::calc_d_kern_diag_d_hp_kern_extra_mat`, the diagonal's derivative in them, to be fitted. Without it, the
  MLL gradient raises `ErrorNotImplemented`. The built-in kernels define it where they need it.

**Model.**

- By default the posterior variance treats `hp_beta_vec` as known, so it understates the uncertainty, more so
  with more mean model basis functions and farther from the data. `PosteriorOptions::include_mean_model_var` adds
  the weights' uncertainty, as universal Kriging does.
- A mean model degree above `MEAN_MODEL_DEGREE_MAX` (`inputs/ModelOptions.hpp`), a mean model
  basis with more functions than training points, or one with a function that is zero at every
  training point, is rejected. So is a mean model basis column whose parity about the mirror plane
  differs from a symmetry model's.
- A mean model with more than one weight is solved with a nugget on the diagonal of the weights' Gram matrix, sized by
  `cond_max` from the bound `ModelOptions::mean_model_eig_max_ub_method` picks: the trace by
  default, or Gershgorin's. Where the basis is dependent or nearly dependent at the training
  points, as when a dimension's column takes one value beside the constant, the nugget splits the
  undetermined part of the weights between the dependent functions.
- Single scalar output.
- Repeated training points are accepted; the kernel nugget keeps `K` factorizable.
- **An estimated noise variance is one value for every point.** Noise variances can be given per point, but
  estimating one per point is not identifiable.
- **A gradient-enhanced model takes the same inputs' derivatives at every point that has any,** and a value at every
  point.
- **Gradient-enhanced models need `sq_exp`, `matern_5_2`, `rat_quad` or `periodic`,** with or without a symmetry
  model. Other kernels are refused with `ErrorNotImplemented`. Sample paths are not available, and conditioning takes
  values alone.
- **A symmetry model refuses a training point on its mirror plane where the model fixes what is observed there:** an odd
  model fixes the value at zero, and an even model the derivatives across the plane. Give such a point to an even model
  without derivatives.
- **An estimated `sig2_f_grad` is one value for every input.** Where the inputs' scales differ widely, so do the
  derivatives', and one variance can only be a compromise between them. Rescale the inputs to a common range first, and
  the gradient data with them, or give known variances in `sig2_f_grad_vec`.

**Numerics.**

- Dense and exact: `O(n_row^2)` memory, `O(n_row^3)` factorization. No inducing points,
  low-rank approximation, or iterative solver.
- Under the Gershgorin bound, `eta` follows the row of `K` with the largest off-diagonal sum,
  so its derivative changes where that row changes. That derivative carries the factor
  `1 / (cond_max - 1)`, so at the default `cond_max` the MLL is smooth in practice.
- With more than one mean model weight, the MLL gradient neglects one small term. It is nonzero only
  because of the mean model nugget, which keeps the weights' linear system well conditioned. It
  scales as `1 / (cond_max - 1)`, about `1e-10` of the MLL gradient at the default `cond_max` of
  `1e10`, and is larger only where the mean model basis is nearly dependent at the training points.
- The mean model basis is not centered, so a mean model with a slope, on inputs offset from zero by about `1e4` times
  their spread or more, has nearly dependent columns. The mean model nugget then pulls the weights, and the fit is
  slightly worse than on centered inputs: an MLL 0.2 lower at `1e5`, against 0.001 for the gradient term above.
  Center such inputs.
- Inputs are not transformed. A stationary kernel centers them on the training points' per-dimension median, so an
  offset shared by all the data costs the kernel no accuracy; a scale is absorbed by `hp_gamma`, whose default bounds,
  `[1e-3, 1e3]`, suit inputs of unit spread unless `x_spread_method` reads them relative to the spread.
- Points far from that center, measured in length scales, lose accuracy, since a squared distance is computed from
  squared norms. A distant cluster of nearby points is the case where this matters.
- No variance can fall below `POSITIVE_MIN` (`core/Errors.hpp`), 1e-20. Rescale a target whose values vary by less than
  about 1e-9: a fit that estimates the noise is refused when its variance bounds fall below that, but a noise-free fit
  is not, and only fits poorly.
- `cond_max` must lie in `[COND_MAX_MIN, COND_MAX_LIMIT]` (`10` and `1e13`, `inputs/ModelOptions.hpp`); outside
  that the nuggets would change the model rather than regularize it.

## Two build configurations

Being header-only, what you compile is decided by what you include:

| configuration | for | headers | calls NLopt |
|---|---|---|---|
| full | fitting a model, then predicting from it | all of `include/gpflash/` | yes |
| prediction-only | evaluating an already-fitted model, e.g. on an embedded target | `Version.hpp`, `core/`, `inputs/`, `linear_algebra/`, `preconditioning/`, `kernels/`, `mean/`, `assembly/`, `posterior_cache/`, `posterior_eval/` | no |

None of those includes `posterior_build/`, `training/` or `optimization/`, which is what makes
the second configuration possible; the `check_prediction_only_includes` test enforces it. NLopt is
reached from one header only, so it drops out with the optimizer. A model fitted offline reaches a
prediction-only build through the [posterior cache](#posterior-caching).

## Building


With plain CMake, against the dependencies under [Requirements](#requirements). The configure step refuses a BLAS
with 64-bit integers, and warns on a 32-bit target, which has not been tested.

Linux (Debian/Ubuntu):

```
sudo apt install cmake g++ libarmadillo-dev libopenblas-dev libhdf5-dev libnlopt-cxx-dev
cmake -S . -B build && cmake --build build && ctest --test-dir build
```

macOS, with Homebrew:

```
brew install cmake armadillo libomp hdf5 nlopt
cmake -S . -B build -DOpenMP_ROOT=$(brew --prefix libomp)
cmake --build build && ctest --test-dir build
```

Apple clang has no OpenMP of its own, so `OpenMP_ROOT` points FindOpenMP at Homebrew's libomp. `-DBLA_VENDOR=<name>`
picks any other BLAS that CMake's FindBLAS knows.

Windows, with MSVC Build Tools and [vcpkg](https://vcpkg.io):

```
vcpkg install armadillo openblas hdf5 nlopt --triplet x64-windows
cmake -S . -B build -G Ninja -DCMAKE_TOOLCHAIN_FILE=%VCPKG_ROOT%\scripts\buildsystems\vcpkg.cmake
cmake --build build && ctest --test-dir build
```

`check_formatting` runs under ctest when clang-format 15, the version the sources are formatted with, is found; the
`clang-format-in-place-all` target reformats the sources with it. On macOS, `brew install llvm@15` provides it;
pass `-DGPFLASH_CLANG_FORMAT=$(brew --prefix llvm@15)/bin/clang-format` to the configure step.


`-DGPFLASH_SANITIZE=ON` builds the tests with AddressSanitizer and UndefinedBehaviorSanitizer (GCC or clang), which stop
a test at a memory error or undefined behavior.

`benchmarks/` holds a program that times GpFlash on your machine and compares two versions
([its README](benchmarks/README.md)).

### Using GpFlash from CMake
Install the package, then link the target `GpFlash::GpFlash`. It carries every define, compiler flag and library the
headers need, except the optional speed flags `-funroll-loops` and `-fno-math-errno`
([Compiling the headers](#compiling-the-headers)):
```
cmake --install build --prefix <dir>
```
```cmake
find_package(GpFlash CONFIG REQUIRED)  # with <dir> on CMAKE_PREFIX_PATH
target_link_libraries(app PRIVATE GpFlash::GpFlash)
```
A program that only evaluates saved posteriors ([Two build configurations](#two-build-configurations)) can link
`GpFlash::Prediction` instead, which does not need NLopt:
```cmake
find_package(GpFlash CONFIG REQUIRED COMPONENTS Prediction)
target_link_libraries(app PRIVATE GpFlash::Prediction)
```
A parent project can instead `add_subdirectory` the package, which builds no tests, and link the same targets.
[Compiling the headers](#compiling-the-headers) is for a build that does not use CMake.

Three options change what the targets hand their consumers:

| Option | Default | Off |
|---|---|---|
| `GPFLASH_USE_HDF5` | `ON` | leaves out the [posterior cache](#posterior-caching) and HDF5; the Python module needs it on |
| `GPFLASH_USE_NLOPT` | `ON` | leaves out `GpFlash::GpFlash`, the tests, the examples and NLopt; only `GpFlash::Prediction` remains |
| `GPFLASH_ARMA_NO_DEBUG` | `ON` | leaves `ARMA_NO_DEBUG` to the consumer, so a Debug build keeps Armadillo's debug checks |

## Compiling the headers

Without the CMake target `GpFlash::GpFlash` ([Building](#building)), a build defines and links the following by hand.

Define, for every translation unit that includes a GpFlash header:

| Define | Why |
|---|---|
| `ARMA_DONT_USE_WRAPPER` | GpFlash declares the BLAS/LAPACK symbols itself and binds them to the linked library |
| `ARMA_USE_BLAS`, `ARMA_USE_LAPACK` | Armadillo's own operations call the same library |
| `ARMA_USE_HDF5` | the posterior cache's save path; `GPFLASH_HAVE_POSTERIOR_CACHE=0` leaves the cache out |
| `ARMA_64BIT_WORD` | an `n_row` by `n_row` buffer passes 2^31 elements at `n_row` ~ 46,000 |
| `ARMA_NO_DEBUG` | drops Armadillo's debug mode (in Armadillo 14 and later, its bounds checks stay) |
| `GPFLASH_BLAS_SKINNY_GEMV_IS_SLOW=1` | with Accelerate only; `core/Platform.hpp` lists every probe and its default |

Every translation unit of a program must define these alike: a class defined two ways in one program, such as
`GpPosterior` with and without the cache, is undefined behavior.

Leave Armadillo's hidden-argument and `noexcept` options at their defaults. The headers reject a missing define from
the first three rows, or an Armadillo configured otherwise, at compile time (`linear_algebra/BlasLapack.hpp`,
`posterior_cache/Hdf5Store.hpp`).

Compile as C++14 or later with OpenMP enabled, and add:

- `-funroll-loops`: faster batch posterior evaluation.
- `-fno-math-errno`: with GCC on x86-64 Linux, lets the kernels' `exp`, `log`, `pow`, `sin` and `cos` vectorize.
  GpFlash declares glibc's vector versions of these five functions, so they also apply to your own calls to them in
  any file that includes a GpFlash header. The vectorized functions can differ from the scalar ones in the last bits;
  define `GPFLASH_NO_VECTOR_MATH` to keep the scalar ones everywhere.

With GCC on x86-64 Linux, the kernel loops, which fits and queries both use, are compiled for x86-64, AVX2 and
AVX-512, and the widest the CPU has is chosen when the program loads, so they need no `-march`. Define
`GPFLASH_NO_SIMD_CLONES` for one version.

GpFlash's own parallel sums, in the MLL gradient and the nugget, add fixed chunks in a fixed order, so the number of
threads does not change how they round. Whether a whole fit repeats bit for bit, at one thread count or across
several, then depends on the BLAS.

Do not use `-ffast-math` or `-Ofast`: they fold `std::isfinite` to true, which disables the input validation, and
`core/Platform.hpp` rejects them.

Link BLAS, LAPACK, HDF5's C library when the posterior cache is built, and NLopt when `optimization/` is included.

### Threads

`OMP_NUM_THREADS` sets the most threads GpFlash uses. Small models and small batches use fewer, because on many cores
the waiting between threads costs more than they save. The limit also reaches a BLAS that takes its thread count from
OpenMP, as AOCL and an OpenBLAS built with OpenMP do. An OpenBLAS built with its own threads, such as Ubuntu's default
package, does not follow it: set `OPENBLAS_NUM_THREADS` there. With Accelerate, which chooses its own count, there is no
limit. Define `GPFLASH_LIMIT_THREADS=0` for none elsewhere.

On a machine with many cores, set `OMP_PROC_BIND=close` and `OMP_PLACES=cores`, which keep the threads on neighbouring
cores: on 192 cores with AOCL, the log marginal likelihood with its gradient then took a third to two thirds of the time at
500 to 2000 points. Leave both unset where several processes share the machine, or they may all bind to the same cores.

## License

Copyright 2026 André Marchildon, under the Apache License 2.0; see `LICENSE` and `NOTICE`. `THIRD-PARTY-NOTICES`
lists the libraries GpFlash builds against and their licenses.
