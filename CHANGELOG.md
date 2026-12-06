# Changelog

Every release of GpFlash and what it changed. Version numbers follow
[semantic versioning](https://semver.org); before 1.0, a minor release may change the interface.

## 0.4.0 (2026-12-06)

### Changed

- `TrainingData::f_train_vec` is `f_val_train_vec`. **Python:** `TrainingData.f_val_train_vec`, and the
  `f_val_train_vec` argument of `GaussianProcess.fit`, `eval_mll`, `make_posterior` and `load_posterior_verified`. The
  naming rules are in [`NAMING_CONVENTIONS.md`](NAMING_CONVENTIONS.md).
- `PosteriorOptions::check_query_points` is `check_query_finite`, since it gates only the finiteness check.
  **Python:** the same field, and the `check_query_finite` argument of `GaussianProcess.predict`.
- `MultistartResult::mll()` is replaced by `best_objective_val()`, the lowest objective, since with priors the
  objective is not the MLL. The sign flips: where `mll()` was used, use `-best_objective_val()`.
- The condition number of the matrix factorized is now at most `cond_max` for every kernel. Before, that held only
  without noise or where every `k(x, x)` is 1. Where `K`'s diagonal varies, the noise is now preconditioned with `K`,
  so `Sigma` carries `(1 + eta) V`, which changes the posterior of a noisy `Linear`, `Quadratic` or symmetry model.
- Faster fits and queries:
  - A fit reuses a value-only evaluation's factorization when the gradient is then asked for at the same point.
  - A large batch query's cross-covariance runs on every thread.
  - A batch asking for the mean without the variance no longer forms the cross-covariance.
  - With GCC on x86-64 Linux, the kernel loops, which fits and queries both use, are also compiled for AVX2 and
    AVX-512, and the widest the CPU has is chosen at load time. `GPFLASH_NO_SIMD_CLONES` keeps one version.

### Added

- **Posterior:**
  - The joint posterior of groups of query points, and the gradient of any scalar function of it:
    `GpPosterior::eval_joint_post`. Points that all groups, or a run of groups, share are evaluated once, and the
    covariances can be returned in blocks (`JointPosteriorOptions::return_cov_blocks`).
  - Joint samples: `GpPosterior::calc_sample_post_mat` and `calc_sample_post_cube`. The same seed gives the same
    standard normals on every platform, so the samples agree up to rounding.
  - The mean model variance, as in universal Kriging: `include_mean_model_var` in `PosteriorOptions` and
    `JointPosteriorOptions`.
  - Conditioning on new observations without factorizing again, in `O(n_train^2 m)`:
    `GpPosterior::condition_on_observations`. `PosteriorBuildOptions::n_post_cond_obs_max` reserves room for them.
- **Training data:** a known noise variance for each point, `TrainingData::sig2_f_val_vec`.
- **Fit:**
  - Log-normal, gamma, half-Cauchy and normal priors on the length scales and the variances
    (`OptzOptions::hp_gamma_prior` and the others).
  - A given start (`OptzOptions::hp_val_init_struct`), the best of sampled starts (`n_sampled_start_candidate`), and
    fixed hyperparameters (`hp_sig2_k_fixed`, `hp_gamma_fixed_vec`, `hp_kern_extra_fixed_vec`).
  - Fit and posterior results report the nuggets used, `kmat_eta` and `mean_model_eta`. Fit results also report
    `ln_det_sigma`, the mean model weights and the log prior.
- **Cache:** format 1.1, which stores what these features need. A file of format 1.0 still loads, except one of a noisy
  `Linear`, `Quadratic` or symmetry model: refit and save it again.
- **Python:**
  - The features above under the same names, with per-point noise as an array `sig2_f_val`, and
    `GaussianProcess.sample_post`.
  - `gpflash.torch`: the posterior and the MLL as torch tensors, with GpFlash's analytic gradients through autograd.
  - `copy.copy` and `copy.deepcopy` for every value type.
- **Build and CI:** `GPFLASH_USE_HDF5=OFF` builds without the cache and HDF5, and `GPFLASH_ARMA_NO_DEBUG=OFF` leaves
  `ARMA_NO_DEBUG` to the consumer. Continuous integration adds a Linux job for that build and one that runs the Python
  tests with torch.

### Fixed

- `save_precompute` raises when its last writes did not reach the disk, as on a full disk, and leaves the destination
  as it was; it could replace it with an unreadable file. With HDF5 1.10 the check is not available.
- A cache file whose header names no kernel, holds a count too large for an `int`, or reserves more room than can be
  allocated is refused with an error naming the field. A count past an `int` could wrap to a small one.
- **Python:** `ModelOptions.mean_model_degree_vec` refuses a fractional entry, which was truncated.

## 0.3.1 (2026-11-05)

### Fixed

- The cache calls (`peek_info`, `peek_kernel_id`, `save_precompute`, `load_posterior`, `load_posterior_verified` and
  the `load_precompute` functions) may run on several threads at once: they hold one process-wide lock, so a second
  call waits for the first, even on another file. HDF5 is not built thread-safe, and two calls that overlapped,
  as Python threads could since the bindings release the GIL, could crash or corrupt its state.
- A query checks its points' row count even with `PosteriorOptions::check_query_points` cleared, which now skips only
  the finiteness check. Before, clearing it let a point of the wrong dimension read out of bounds. A query that asks
  for nothing now raises on a wrong row count too, rather than returning an empty result.
- **Python:** the macOS wheel links the OpenMP runtime statically and exports only the module's entry point, so it
  runs in a process that has imported PyTorch, which loads its own copy of the runtime.

### Changed

- The README and `core/Platform.hpp` say that GpFlash's declarations of glibc's vector `exp`, `log`, `pow`, `sin` and
  `cos` apply to every call to them in a file that includes a GpFlash header, the caller's own included.

## 0.3.0 (2026-10-18)

### Changed

- **Python:** `GaussianProcess` now uses the C++ library's names, which breaks code written for 0.2.0:

  | 0.2.0 | Now |
  |---|---|
  | `GaussianProcess(kernel=..., mean=..., n_starts=..., seed=...)`, `from_options` | `GaussianProcess(optz_opts)`, an `OptzOptions` whose fields carry the C++ names |
  | `noise=...` in the constructor; `"estimate"` | `fit(..., sig2_f_val=...)`; a negative value estimates it |
  | `predict(X)` returns arrays; `predict_gradient(X)` | `predict(X)` returns a `PosteriorPrediction`; flags select the mean, variance and gradients, and unrequested fields are `None` |
  | `save` / `load`, `include_variance` | `save_precompute` / `load_posterior`, `include_variance_data` |
  | `summary()`, `fit_result_`, `posterior_` | `to_summary_string()`, `mll_optz_result()`, `posterior()` |
  | `hyperparameters_` (a dict), `log_marginal_likelihood_`, `kernel` | `hp_val_struct()` (an `HpVal`), `hp_beta_vec()`, `mll()`, `kernel_id()` |

- **Python:** `predict` returns the variance by default, as C++'s `PosteriorOptions` does.
- **Python:** points must be 2-D, `(n_points, n_dim)`; a 1-D array is no longer read as one point.
- **Python:** the wrapper's input checks raise `InvalidInputError`, as the C++ layer does.
- **Python:** the enums (`KernelId`, `OptzStopReason`, ...) are `enum.Enum` subclasses.

### Added

- **Python:** `GaussianProcess.eval_mll`, `make_posterior`, `load_posterior_verified` and
  `optz_opts()`. `HpVal`, `TrainingData`, `MllResult` and `PosteriorModelInfo` print their fields.
- Continuous integration: a weekly run of both workflows, and a ruff check of the Python files.

## 0.2.0 (2026-10-17)

### Added

- **Python package**, `pip install gpflash`, with wheels for Linux (x86_64, aarch64), macOS
  (arm64, x86_64) and Windows (x64) on Python 3.11 to 3.14, every dependency included. It offers
  a NumPy-style `GaussianProcess` (`fit`, `predict`, `predict_gradient`, `save`, `load`) and the
  C++ interface under its C++ names. See [`python/README.md`](python/README.md).
- CMake option `GPFLASH_BUILD_PYTHON`, off by default, to build the Python module.
- Citation information for the GpFlash paper, [arXiv:2610.16861](https://arxiv.org/abs/2610.16861):
  `CITATION.cff`, which gives the repository a "Cite this repository" button, and a BibTeX
  entry in [`python/README.md`](python/README.md).
- Continuous integration: the C++ tests on Linux and macOS, and the Python wheels on every
  platform, after each push to `main`.

### Fixed

- A cache save that fails part way, as on a full disk, no longer leaves its file open in HDF5. HDF5 1.10
  cannot close it, and the process may crash as it exits.

### Changed

- The version is set in one place, `include/gpflash/Version.hpp`; CMake and the Python package
  read it from there.

## 0.1.0 (2026-10-12)

First release: a header-only C++14 library for exact Gaussian process regression, with the
marginal log likelihood and its analytic hyperparameter gradients, hyperparameter fitting
through NLopt, posterior mean and variance with their gradients, and an HDF5 posterior cache.
