# GpFlash

[![PyPI](https://img.shields.io/pypi/v/gpflash)](https://pypi.org/project/gpflash/)
[![CI](https://github.com/marchildon/gpflash/actions/workflows/ci.yml/badge.svg)](https://github.com/marchildon/gpflash/actions/workflows/ci.yml)
[![Wheels](https://github.com/marchildon/gpflash/actions/workflows/wheels.yml/badge.svg)](https://github.com/marchildon/gpflash/actions/workflows/wheels.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2610.16861-b31b1b)](https://arxiv.org/abs/2610.16861)

Fast, exact Gaussian process regression: a header-only C++ library with a [Python package](python/README.md). It has:

- fits of the hyperparameters by the marginal log likelihood (MLL) and its analytic gradient, with bounds, priors and
  several starts;
- models of the values of a function, or of its values and [gradients](#gradient-enhanced-models);
- [seven kernels](#kernels), their sums and products, and mirror symmetries;
- the posterior mean and variance with their gradients, the joint posterior, samples, sample paths and leave-one-out;
- new observations without a refit, and [saved posteriors](#posterior-caching).

The algorithms are those of **"GpFlash: Maximizing Speed and Minimizing Memory for Gaussian Process Training and
Prediction"**, A. Marchildon ([arXiv:2610.16861](https://arxiv.org/abs/2610.16861)), **the GpFlash paper** below. If you
use GpFlash, please cite it; GitHub's "Cite this repository" button gives the reference.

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
([What to include](#what-to-include)). Building the tests needs CMake 3.22 or later.
[Building](#building) shows how a consumer's CMake project links the headers.

HDF5 1.10 or later; 1.14.4 or later in the 1.14 series, since 1.14.0 to 1.14.3 crash at exit after a save that failed
part way, as on a full disk. Include `hdf5.h` after GpFlash's headers: Armadillo selects the HDF5 API it calls only when
it includes HDF5 first.

On Windows, an unpatched OpenBLAS 0.3.34 built with clang can crash or give wrong results in matrix products on CPUs
with AVX-512; use another version or build. The Python wheels bundle a 0.3.34 with the upstream fixes.

## Kernels

`ModelOptions::kernel_spec` takes a `KernelId`, and in Python also a name. Every kernel fits `hp_gamma`, one inverse
length scale per input, or inverse period for `Periodic`, and the `hp_kern_extra` the table lists. The last two columns
say whether it can have an even or odd mirror symmetry about an axis-aligned plane (`ModelOptions::symmetry_spec`), and
whether it can fit [the gradients of the target function](#gradient-enhanced-models).

| `KernelId` | name | kernel | type | `hp_kern_extra` | symmetry | gradient-enhanced |
|---|---|---|---|---|---|---|
| `SqExp` | `sq_exp` | squared exponential | radial | none | yes | yes |
| `Matern52` | `matern_5_2` | Matérn 5/2, the default | radial | none | yes | yes |
| `Matern32` | `matern_3_2` | Matérn 3/2 | radial | none | yes | no |
| `RatQuad` | `rat_quad` | rational quadratic | radial | the shape `hp_rho` | yes | yes |
| `Periodic` | `periodic` | periodic | stationary | one amplitude per dimension | yes | yes |
| `Linear` | `linear` | inhomogeneous linear | inner product | none | no | no |
| `Quadratic` | `quadratic` | inhomogeneous quadratic | inner product | none | no | no |

To add a kernel, write one header under `kernels/`, such as `kernels/radial/Matern52.hpp`, add an entry to
`GPFLASH_KERNEL_LIST` (`inputs/KernelId.hpp`), and include the header in `kernels/KernelDispatch.hpp`.

### Sums and products of kernels

`+` and `*` combine kernels, each on all of the inputs or on some of them. In Python:

```python
from gpflash import KernelSpec

kernel_spec = KernelSpec("matern_5_2", dims=[0, 1]) + KernelSpec("sq_exp", dims=[2]) * KernelSpec("periodic")
gp = gpflash.GaussianProcess(kernel_spec=kernel_spec)
```

In C++:

```cpp
using gpflash::KernelId;
using gpflash::KernelSpec;
optz_opts.model_options.kernel_spec =
        KernelSpec(KernelId::Matern52, {0, 1}) + KernelSpec(KernelId::SqExp, {2}) * KernelId::Periodic;
```

The kernel is a weighted sum of the terms, `k = sum_t w_t k_t / sum_t w_t` with `w_1 = 1`, so `hp_sig2_k` stays the
variance of the whole model. The fit searches the length scales and extras of every kernel, and the other weights,
`hp_kern_weight_vec`.

- **Works with** gradient data, symmetry models, noise, mean models, every posterior query and the cache, where every
  kernel in it does.
- **Not supported:** a sum inside a product, so write `(A + B) * C` as `A * C + B * C`; and two `sq_exp` in one term,
  whose product is one `sq_exp`.

## Naming conventions

Names say what a value is and its shape: `_vec` and `_mat` suffixes, the shape in a matrix's name
(`X_ndim_ntrain_mat` is `(n_dim, n_train)`), `hp_` for a hyperparameter, `sig2_` for a variance, and `f_val`,
`f_grad` or `f_data` for what is observed of the target function. `grad` is a whole gradient and `der` one derivative of
it. The full list is in [`NAMING_CONVENTIONS.md`](NAMING_CONVENTIONS.md). [`NOTATION.md`](NOTATION.md) explains the
short symbols, such as `hr`, `Psi` and `rdot`, with their equations in the paper.

## Model conventions

```
Sigma = hp_sig2_k (K + eta W) + V
```

- `hp_sig2_k` is the signal variance and `K` the kernel matrix.
- `eta W` is the nugget that keeps the matrix [well conditioned](#conditioning). `W = diag(K)`, plus `V / hp_sig2_k` for
  a gradient-enhanced model or where the noise differs by point.
- `V` is the diagonal noise covariance.
- The prior mean is `basis(x)^T hp_beta_vec`, by default a constant. `ModelOptions` can add a power of each input
  (`mean_model_degree_vec`) and products of powers (`mean_model_power_ndim_nterm_mat`). The weights `hp_beta_vec` are
  solved in closed form, or given in `hp_beta_fixed_vec`. For the mean `2 x_0^2 - 0.5 x_1 x_2` of three inputs:

  ```cpp
  model_opts.has_mean_model_constant = false;
  model_opts.mean_model_power_ndim_nterm_mat = {{2, 0}, {0, 1}, {0, 1}};  // a column per product, a row per input
  model_opts.hp_beta_fixed_vec = {2.0, -0.5};                             // leave empty to solve the weights
  ```

`TrainingData::sig2_f_val` gives the noise variance on the values, and so which variances a fit searches:

| `train_data.sig2_f_val =` | noise variance | `hp_sig2_k` |
|---|---|---|
| `0.0` (default) | none | closed form, if the gradient data has no noise either |
| `1e-4` | known, the same at every point | searched |
| `sig2_vec`, `(n_train)` | known, one per point, each `>= 0` | searched, if any is positive |
| `NoiseSpec::estimated()`, in Python `"estimate"` | `hp_sig2_f_val`, one for every point, searched | searched |

### Gradient-enhanced models

A model can fit known gradients of the target function together with its values:

```cpp
train_data.f_grad_train_nder_ntrainwder_mat = f_grad_ndim_ntrain_mat;
train_data.sig2_f_grad = 1e-4;  // the noise variance on the gradients, given as sig2_f_val is
```

Where only some derivatives are known, list the points and the inputs that have them, in any order. An empty list, the
default, means all. The matrix then has one column per point listed and one row per input listed, in the lists' order:

```cpp
train_data.idx_train_w_der_vec = {4, 0, 7};  // derivatives at these points, columns of X_ndim_ntrain_mat
train_data.idx_dim_w_der_vec = {2, 0};       // in these inputs, its rows
train_data.f_grad_train_nder_ntrainwder_mat = f_grad_nder_ntrainwder_mat;  // (2, 3)
```

For the first points or the first inputs, their number will do instead: `train_data.n_train_w_der = 40`,
`train_data.n_der = 2`.

- `sig2_f_grad` takes what `sig2_f_val` does. A vector has one entry per input listed, and an estimate is returned in
  `hp_sig2_f_grad`.
- Queries, results and the cache work as they do without gradient data, for every input and in the data's own order.
- `Sigma` has a row for each value and each derivative, `n_row = n_train + n_train_w_der n_der`. Each
  derivative adds to the memory and the time that a fit takes.

### Conditioning

The nugget `eta` bounds the condition number of the matrix factorized by `ModelOptions::cond_max` (default `1e10`), for
every kernel and any training points: `eta = eig_max_ub / (cond_max - 1)`, where `eig_max_ub` bounds the largest
eigenvalue of `K` scaled to a unit diagonal. The method is that of
[Marchildon & Zingg, *Int. J. Numer. Methods Eng.* (2024), doi:10.1002/nme.7498](https://onlinelibrary.wiley.com/doi/10.1002/nme.7498)
([preprint](https://arxiv.org/abs/2307.05855)). `make_eta_result(M_mat, cond_max)` (`preconditioning/EtaResult.hpp`)
gives the same nugget for any matrix.

## Usage

[`examples/`](examples/README.md) holds complete programs in C++ and Python.

A model has three inputs, all in `inputs/`: the data (`TrainingData`), the hyperparameters (`HpVal`) and the options
(`ModelOptions`). A fit takes its `ModelOptions` inside `OptzOptions` (`optimization/search_space/`).

```cpp
#include "gpflash/GpFlash.hpp"  // the whole interface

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
// mll_result.mll, mll_result.mll_hp_grad_struct.d_mll_d_hp_gamma_vec, and mll_result.hp_sig2_k, solved for as sig2_f_val = 0

// Another kernel. RatQuad reads its shape from hp_kern_extra_vec.
model_opts.kernel_spec = gpflash::KernelId::RatQuad;
hp_val_struct.hp_kern_extra_vec = {2.0};
mll_result = gpflash::eval_mll(train_data, hp_val_struct, model_opts);
```

`eval_mll_with_metric_grad` adds the derivative with respect to the metric `M` of the kernel's distance
`(x - y)^T M (x - y)`, for a search over rotated inputs of your own: with `M = L L^T`, pass the inputs `z = L^T x` and
the gradients `L^-1 grad f`, and `2 L^-T d_mll_d_metric_ndim_ndim_mat` has the derivative in `L` in its lower triangle.
Before the search, divide each input by its standard deviation, and multiply its gradients by it, so that `L = I` is a
reasonable start.

### 2. Fit the hyperparameters

`select_hp_with_max_mll` maximizes the MLL with its analytic gradient, within bounds:

```cpp
gpflash::OptzOptions optz_opts;
optz_opts.model_options = model_opts;
gpflash::MllOptzResult mll_optz_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);
// mll_optz_result.hp_val_struct holds every fitted hyperparameter; to_summary_string(mll_optz_result) reports the fit
```

`OptzOptions` sets:

- **Each hyperparameter:** `hp_gamma`, `hp_kern_extra`, `hp_kern_weight`, `hp_sig2_k`, `hp_sig2_f_val` and
  `hp_sig2_f_grad` have the fields `lb_vec`, `ub_vec`, `init_val_vec`, `fixed_val_vec`, `idx_fixed_vec` and `prior`
  (log-normal, gamma, half-Cauchy or normal). The prior for `hp_gamma` is `length_scale_prior`, on `1 / hp_gamma`.

  ```cpp
  optz_opts.hp_gamma.ub_vec = 100.0;         // or one entry per input
  optz_opts.hp_gamma.fixed_val_vec = {2.0};  // fix a component, at this value
  optz_opts.hp_gamma.idx_fixed_vec = {0};    // the first alone; leave empty to fix them all
  optz_opts.local_optz.max_evals = 200;      // the algorithm and tolerances are here too
  ```

- **The start:** `hp_val_init_struct`, such as a previous fit's hyperparameters, or `n_sampled_start_candidate` for the
  best of that many sampled points.
- **Several optimizations:** `n_ind_optz` runs that many from different starts and keeps the best, `n_ind_optz_at_once`
  of them [at the same time](include/gpflash/optimization/README.md#on-threads).
- **Inputs in any units:** by default the fit searches `hp_gamma` relative to the standard deviation of each input. Once
  you set its bounds, its start or `length_scale_prior`, those are in the inputs' own units, unless `x_spread_method`
  or `x_scale_vec` says which spread they are relative to.

[`optimization/README.md`](include/gpflash/optimization/README.md) covers the fit in detail.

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

- `eval_joint_post(X_ndim_njoint_ngroup_cube)`: the joint posterior of each group of points, and through
  `JointPosteriorEval::calc_d_obj_d_x_post` the gradient of a scalar function of it. Points that every group shares are
  passed once.
- `calc_sample_post_mat(X_ndim_npost_mat, n_sample, seed)`: joint samples of the target function at given points.
- `make_sample_paths(n_path, seed)`: functions drawn from the posterior, each evaluable anywhere with its gradient. They
  are approximate, by random Fourier features; `calc_sample_post_mat` is exact. For every kernel but `linear` and
  `quadratic`.
- `condition_on_observations(obs_data)`: the posterior given more observed values, at the same hyperparameters, without
  factorizing again. `PosteriorBuildOptions::n_post_cond_obs_max` reserves room for them.
- `calc_leave_one_out()`: each training point predicted from all the others, without refits.
- `eval_prior(X_ndim_npost_mat)`: the prior at a set of points.
- `lin_sol_sigma_residual_vec()`: the weights `v = Sigma^-1 (f_data_train - Basis hp_beta_vec)` of the posterior mean,
  `mean(x) = basis(x)^T hp_beta_vec + hp_sig2_k k_*^T v`.

The variance is that of the target function. `include_noise`, in `PosteriorOptions` and the options of the joint
posterior and of the samples, adds the noise variance, for a new measurement `y = f(x) + eps`.

## Posterior caching

A posterior can be saved, then loaded where only predictions are needed:

```cpp
#include "gpflash/posterior_eval/GpPosterior.hpp"  // in GpFlash.hpp too; this one needs no NLopt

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

**Model.**

- One scalar output.
- Exact Gaussian processes only: `O(n_row^2)` memory and an `O(n_row^3)` factorization, on the CPU.
- An estimated noise variance is one value for every point, and one for every derivative. Known variances can differ by
  point, and by input for the derivatives.
- Gradient data needs `sq_exp`, `matern_5_2`, `rat_quad` or `periodic`. Every point has a value, and those with
  derivatives have them in the same inputs. Conditioning adds values alone.
- `include_noise` is refused with a noise variance per training point, which does not give the noise at a new one.
- The posterior variance treats the mean model weights as known. `PosteriorOptions::include_mean_model_var` adds their
  uncertainty, as universal Kriging does.
- The mean model takes powers up to `MEAN_MODEL_DEGREE_MAX` (`inputs/ModelOptions.hpp`) and, unless its weights are
  given, no more basis functions than training points.
- In a symmetry model, each basis function of the mean must have the model's parity. A training point on the mirror
  plane is refused where the model already fixes what is observed there: the value for an odd model, the derivatives
  across the plane for an even one.

**Numerics.**

- Center the inputs of a mean model with powers or products if their offset from zero is `1e4` times their spread or
  more, or `1e3` times with `cond_max` at `1e13`.
- No variance can fall below `POSITIVE_MIN` (`core/Errors.hpp`), 1e-20, so rescale values that vary by less than about
  1e-9.
- `cond_max` must be from `10` to `1e13`.

**A kernel of your own** must be positive semi-definite with a positive diagonal. If it has extras and its diagonal
varies, it must define `KernelBase::calc_d_kern_diag_d_hp_kern_extra_mat` to be fitted.

## What to include

`gpflash/GpFlash.hpp` is the whole interface. A program that needs less can include only:

| for | include from `gpflash/` | needs NLopt |
|---|---|---|
| the MLL and its gradient | `training/EvalMll.hpp` | no |
| predicting from a saved model | `posterior_eval/GpPosterior.hpp` | no |
| a posterior at given hyperparameters | `posterior_build/PosteriorBuild.hpp` | no |
| fitting | `optimization/HpOptimizer.hpp` | yes |

This makes two build configurations:

| configuration | for | headers | calls NLopt |
|---|---|---|---|
| full | fitting a model, then predicting from it | all of `include/gpflash/` | yes |
| prediction-only | evaluating an already-fitted model, e.g. on an embedded target | `Version.hpp`, `core/`, `inputs/`, `linear_algebra/`, `preconditioning/`, `kernels/`, `mean/`, `assembly/`, `posterior_cache/`, `posterior_eval/` | no |

A model fitted offline reaches a prediction-only build through the [posterior cache](#posterior-caching).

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
A program that only evaluates saved posteriors ([What to include](#what-to-include)) can link
`GpFlash::Prediction` instead, which does not need NLopt:
```cmake
find_package(GpFlash CONFIG REQUIRED COMPONENTS Prediction)
target_link_libraries(app PRIVATE GpFlash::Prediction)
```
A parent project can instead `add_subdirectory` the package, which builds no tests, and link the same targets.
[Compiling the headers](#compiling-the-headers) is for a build that does not use CMake.

These options change what the targets hand their consumers:

| Option | Default | Off |
|---|---|---|
| `GPFLASH_USE_HDF5` | `ON` | leaves out the [posterior cache](#posterior-caching) and HDF5; the Python module needs it on |
| `GPFLASH_USE_NLOPT` | `ON` | leaves out `GpFlash::GpFlash`, the tests, the examples and NLopt; only `GpFlash::Prediction` remains |
| `GPFLASH_ARMA_NO_DEBUG` | `ON` | leaves `ARMA_NO_DEBUG` to the consumer; on, every build but a Debug one defines it, so a Debug build keeps Armadillo's checks |

`GPFLASH_PERFORMANCE_CONSTANTS_HEADER` names a header with your own tuning constants
([Tuning for your hardware](#tuning-for-your-hardware)).

## Compiling the headers

Without the CMake target `GpFlash::GpFlash` ([Building](#building)), a build defines and links the following by hand.

Define, for every translation unit that includes a GpFlash header:

| Define | Why |
|---|---|
| `ARMA_DONT_USE_WRAPPER` | GpFlash declares the BLAS/LAPACK symbols itself and binds them to the linked library |
| `ARMA_USE_BLAS`, `ARMA_USE_LAPACK` | Armadillo's own operations call the same library |
| `ARMA_USE_HDF5` | the posterior cache's save path; `GPFLASH_HAVE_POSTERIOR_CACHE=0` leaves the cache out |
| `ARMA_64BIT_WORD` | an `n_row` by `n_row` buffer passes 2^31 elements at `n_row` ~ 46,000 |
| `ARMA_NO_DEBUG` | not in a Debug build; drops Armadillo's debug mode (in Armadillo 14 and later, its bounds checks stay) |
| `GPFLASH_BLAS_SKINNY_GEMV_IS_SLOW=1` | with Accelerate only; `core/Platform.hpp` lists every probe and its default |

Every translation unit of a program must define these alike: a class defined two ways in one program, such as
`GpPosterior` with and without the cache, is undefined behavior.

Leave Armadillo's hidden-argument and `noexcept` options at their defaults. The headers reject a missing define from
the first three rows, or an Armadillo configured otherwise, at compile time (`linear_algebra/BlasLapack.hpp`,
`posterior_cache/Hdf5Store.hpp`).

Compile as C++14 or later with OpenMP enabled, and add:

- `-funroll-loops`: faster batch posterior evaluation.
- `-fno-math-errno`: lets the kernels' square roots vectorize.

With GCC on x86-64 Linux, GpFlash's loops call glibc's vector versions of `exp`, `log`, `pow`, `sin` and `cos`; your own
calls are unaffected. They can differ from the scalar ones in the last bits; define `GPFLASH_NO_VECTOR_MATH` to keep
the scalar ones.

With GCC on x86-64 Linux, the kernel loops, which fits and queries both use, are compiled for x86-64, AVX2 and
AVX-512, and the widest the CPU has is chosen when the program loads, so they need no `-march`. Define
`GPFLASH_NO_SIMD_CLONES` for one version.

Do not use `-ffast-math` or `-Ofast`: they fold `std::isfinite` to true, which disables the input validation, and
`core/Platform.hpp` rejects them.

Link BLAS, LAPACK, HDF5's C library when the posterior cache is built, and NLopt when `optimization/` is included.

### Tuning for your hardware

What depends on the machine is in a few files, and none of it changes the model:

| What | Where |
|---|---|
| Tuning constants: threads per amount of work, block and chunk sizes | `core/PerformanceConstantsDefault.hpp` |
| Compiler, operating system and BLAS features, each forced on or off by a define | `core/Platform.hpp` |
| Vectorized loops: array functions, products, triangular inverse | `linear_algebra/VectorMath.hpp`, `VecLoops.hpp`, `InnerProducts.hpp`, `RecursiveInv.hpp` |
| Vectorized loops of the kernels | `kernels/ProfileLoops.hpp` |

To change the constants without editing GpFlash, copy `core/PerformanceConstantsDefault.hpp`, edit the copy, and
configure with `-DGPFLASH_PERFORMANCE_CONSTANTS_HEADER=<path>`, or for the Python package
`pip install . -C cmake.define.GPFLASH_PERFORMANCE_CONSTANTS_HEADER=<path>`. Without CMake, define the macro as the
quoted path, alike in every translation unit. [The benchmark](benchmarks/README.md) compares two sets of constants.

### Threads

`OMP_NUM_THREADS` sets the most threads GpFlash uses; small models and small batches use fewer. The limit also reaches a
BLAS that takes its thread count from OpenMP. For an OpenBLAS built with its own threads, such as Ubuntu's default
package, set `OPENBLAS_NUM_THREADS` to the same number; the Python package warns on import where the two differ.
Accelerate chooses its own count. With `GPFLASH_LIMIT_THREADS=0` defined, GpFlash does not change OpenMP's thread count.

On a machine with many cores, `OMP_PROC_BIND=close` and `OMP_PLACES=cores` make fits faster. Leave them unset where
several processes share the machine, or they may all bind to the same cores.

## License

Copyright 2026 André Marchildon, under the Apache License 2.0; see `LICENSE` and `NOTICE`. `THIRD-PARTY-NOTICES`
lists the libraries GpFlash builds against and their licenses.
