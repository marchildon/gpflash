# Changelog

Every release of GpFlash and what it changed. Version numbers follow
[semantic versioning](https://semver.org); before 1.0, a minor release may change the interface.

## 0.9.0 (2027-01-01)

### Added

- **OpenMDAO** (`pip install gpflash[openmdao]`): `gpflash.openmdao.GpFlashSurrogate`, a surrogate model for
  `MetaModelUnStructuredComp` with exact partials, which can also be fitted to gradients. See
  [`python/README.md`](python/README.md#openmdao).
- **A warning where OpenBLAS runs its own threads:** `import gpflash` warns if their number is not GpFlash's, which can
  make fits much slower. The wheels for Linux and macOS are not affected.
- **The likelihood's derivative for rotated inputs:** `eval_mll_with_metric_grad` returns the derivative with respect to
  the metric of the kernel's distance, which has the off-diagonal terms `hp_gamma` lacks. For one radial kernel, with
  or without gradients.
- **Your own tuning constants:** `core/PerformanceConstantsDefault.hpp` has every number GpFlash's speed is tuned with,
  and `GPFLASH_PERFORMANCE_CONSTANTS_HEADER` replaces it with a header of yours.

### Changed

- **Debug builds keep Armadillo's checks,** also in your own code: the CMake targets define `ARMA_NO_DEBUG` in every
  other configuration, as before. This matters with Armadillo before 14.
- **C++: `core/Platform.hpp` is split.** The tuning constants are in `core/PerformanceConstants.hpp`, and
  `ScopedThreadLimit` and the thread counts in `core/ThreadLimit.hpp`. `PERF_OMP_POST_N_THREAD_MAX` is now
  `PERF_OMP_N_THREAD_CALLING_BLAS_MAX`, as it limits fits too.
- **Faster fits with 10 inputs or more:** the likelihood's derivatives for `hp_gamma` of a radial kernel, without
  gradient data, are matrix products, which can differ from before by rounding.
- **Faster means of a few points at once:** with a BLAS that threads with OpenMP, such as AOCL's, the mean at 2 to 16
  points could take many times longer on several threads than on one. So could `calc_leave_one_out` with gradients in
  many inputs, such as 20, and a kernel matrix of fewer than 256 rows.
- **Faster fits on macOS:** with Accelerate, the likelihood with its gradient takes 5 to 20% less time between 200 and
  1000 points.
- **The default fit works for inputs in any units:** `OptzOptions::x_spread_method` is now `Auto`, which searches
  `hp_gamma` relative to the standard deviation of each input. Once you set the bounds or the start of `hp_gamma` or
  `length_scale_prior`, those stay in the inputs' own units, as before. `None` gives the fits of 0.8.0.
  `GpFlashRegressor`'s default is `"auto"` too.
- **Mean models of inputs far from zero:** the weights are solved by a QR factorization, so the powers and products
  of inputs whose offset from zero is many times their spread are no longer nearly dependent on the constant and on each
  other. The weights mean what they did. They change by about `1 / cond_max`, relative.
- **Your own `exp`, `log`, `pow`, `sin` and `cos` stay scalar:** with GCC on x86-64 Linux, including a GpFlash header no
  longer lets the compiler vectorize them, which could change their last bits. GpFlash's loops still use glibc's
  vector versions, and no longer need `-fno-math-errno` for it.

### Fixed

- **`GpFlashFittedSingleTaskGP` in Ax with several metrics,** such as an outcome constraint: Ax now builds one model per
  metric, where the class refused the batch before.
- A fit without bounds that moves a hyperparameter out of a double's range says so, instead of that the estimated noise
  was never given.
- The C++ tests compile with Armadillo releases before 10.6 again.

## 0.8.0 (2026-12-27)

### Added

- **Sums and products of kernels, each on its own inputs:** with `+` and `*`, `ModelOptions::kernel_spec` is a weighted
  sum of products of the built-in kernels, each on all of the inputs or on some, such as
  `KernelSpec("matern_5_2", dims=[0, 1]) + KernelSpec("sq_exp") * KernelSpec("periodic", dims=[0])` in Python. The fit
  searches the weights with the other hyperparameters. It works with gradients in any of the inputs, symmetry models,
  every posterior query, and the cache. In Python, `GpFlashRegressor` and `GpFlashBoTorchModel` take one
  too, the latter with the default priors `make_botorch_default_optz_opts(n_dim, kernel_spec)` puts on it.
  `GpFlashFittedSingleTaskGP` still takes one kernel.
- **Gradient data in BoTorch:** `GpFlashBoTorchModel`'s `train_Y_grad` and `train_Y_grad_var` make it
  gradient-enhanced, for all of the gradients or some.
- **Derivatives at any points, in any inputs:** `TrainingData::idx_train_w_der_vec` and `idx_dim_w_der_vec` list the
  points and the inputs that have them, also as arguments in Python and of `GpFlashBoTorchModel`, so the data no longer
  have to be reordered to put those first. Queries and results stay in the data's own order. The counts
  `n_train_w_der` and `n_der` still work, for the first ones.
- **Sample paths for more models:** gradient-enhanced models, sums and products of kernels, and the periodic kernel.
- **The variance of a new measurement:** `include_noise` in `PosteriorOptions`, `JointPosteriorOptions` and
  `PosteriorSampleOptions`, and in Python's `predict`, `sample_post` and `gpflash.torch`, adds the noise variance to the
  target function's. Off by default.
- **Several optimizations of a multistart fit at once:** `OptzOptions::n_ind_optz_at_once`, also a parameter of
  `GpFlashRegressor`, runs that many on one thread each. Off by default (1), as each further one takes an `n_row` by
  `n_row` matrix of memory. 24 optimizations on 192 cores took a quarter of the time at 1000 points, with the
  threads bound, and 8 on 8 cores a quarter at 300 points.
- **C++: one header, `gpflash/GpFlash.hpp`,** has the whole interface.
- **[`NOTATION.md`](NOTATION.md)** explains the symbols in the code, with their equations in the GpFlash paper.
- **Python: `GaussianProcess(kernel_spec="sq_exp")`** picks the kernel without an `OptzOptions`.
- **Products of the inputs in the mean model:** each column of `ModelOptions::mean_model_power_ndim_nterm_mat` adds a
  basis function, the product of every input to the power in its row, beside the constant and the powers of
  `mean_model_degree_vec`. They work with gradients, symmetry models and every query.
- **More options for each hyperparameter:** priors on the kernel's extras and on the noise of the gradients, an
  `init_val_vec` for `hp_gamma`, and one `init_val_vec` entry per component of the extras.
- **A prior in one call:** `HpPrior::log_normal(ln_mean, ln_stddev)`, `gamma(concentration, rate)`,
  `half_cauchy(scale)` and `normal(mean, stddev)`, also in Python, where `repr` shows the prior.
- **Mean model weights that are given:** `ModelOptions::hp_beta_fixed_vec` holds the weights at known values instead of
  solving them.

### Changed

- **Faster sample paths.** Their cosines and sines are taken as whole arrays, and the gradients on several threads:
  `eval` at 1000 points of a 500-point model is 2.5 times as fast on one thread and 4 times on 8.
- **Faster gradient-enhanced fits of kernel sums.** A term of one kernel costs only the inputs it reads: the likelihood
  with its gradient takes 40% less time for ten one-input kernels at 100 points, on one thread.
- **Cache format 1.4** records these. Files of formats 1.0 to 1.3 load as before.
- **`ModelOptions::kernel_spec` replaces `ModelOptions::kernel_id`.** It takes a `KernelId`, as before, in Python also a
  name, or a sum of products. `kernel_spec()` replaces `kernel_id()` on `GpPosterior` and Python's `GaussianProcess`,
  `PosteriorModelInfo::kernel_spec` replaces `PosteriorModelInfo::kernel_id`, and `peek_kernel_spec` replaces
  `peek_kernel_id`. A `KernelSpec` of one kernel compares equal to its `KernelId`.
- **`OptzOptions::use_multistart` is removed:** `n_ind_optz`, now 1 by default, is the number of optimizations, and
  above 1 the fit is a multistart one. Before, `n_ind_optz` did nothing unless `use_multistart` was set.
- **`OptzOptions` groups its fields.** Each block of hyperparameters has one `HpBlockOptions`, with the fields
  `fixed_val_vec`, `lb_vec`, `ub_vec`, `init_val_vec` and `prior`, and `local_optz` has the solver's:

  | Before | Now |
  |---|---|
  | `hp_gamma_lb_vec`, `hp_gamma_ub_vec`, `hp_gamma_fixed_vec` | `hp_gamma.lb_vec`, `hp_gamma.ub_vec`, `hp_gamma.fixed_val_vec` |
  | `hp_kern_extra_lb_vec`, `_ub_vec`, `_init`, `_fixed_vec` | `hp_kern_extra.lb_vec`, `.ub_vec`, `.init_val_vec`, `.fixed_val_vec` |
  | `hp_sig2_k_lb`, `_ub`, `_init`, `_fixed`, `_prior` | `hp_sig2_k.lb_vec`, `.ub_vec`, `.init_val_vec`, `.fixed_val_vec`, `.prior` |
  | `hp_sig2_f_val_lb`, `_ub`, `_init`, `_prior` | `hp_sig2_f_val.lb_vec`, `.ub_vec`, `.init_val_vec`, `.prior` |
  | `hp_sig2_f_grad_lb`, `_ub`, `_init` | `hp_sig2_f_grad.lb_vec`, `.ub_vec`, `.init_val_vec` |
  | `hp_gamma_prior` | `length_scale_prior`, since it is on `1 / hp_gamma` |
  | `numerical_optz_algorithm` | `local_optz.algorithm` |
  | `rel_step_tol`, `rel_obj_tol`, `max_evals` | `local_optz.rel_step_tol`, `.rel_obj_tol`, `.max_evals` |

  Python takes a number or an array for each, and writing to one entry of the array read back raises.
- **`idx_fixed_vec` says which components of a block to fix,** in place of negative entries in `fixed_val_vec`, which
  are now refused: `hp_gamma_fixed_vec = {2.0, -1.0}` becomes `hp_gamma.fixed_val_vec = {2.0}` with
  `hp_gamma.idx_fixed_vec = {0}`. Without `idx_fixed_vec`, `fixed_val_vec` holds the whole block.
- **One noise field for the values and one for the gradients.** `TrainingData::sig2_f_val` and `sig2_f_grad` each take a
  known variance, a vector of them, or a request to estimate one:

  | Before | Now |
  |---|---|
  | `sig2_f_val = 0.0` or `1e-4` | the same |
  | `sig2_f_val_vec = sig2_vec` | `sig2_f_val = sig2_vec` |
  | `sig2_f_val = -1.0` | `sig2_f_val = NoiseSpec::estimated()`, in Python `"estimate"` |

  `sig2_f_grad` and `sig2_f_grad_vec` change alike. A negative variance is refused, in `GaussianProcess` and
  `GpFlashRegressor` too, whose `sig2_f_val` is now `"estimate"` by default.
- **`n_der` replaces `n_dim_w_der`,** the number of inputs with derivatives, in `TrainingData`, `CacheInfo` and the Python
  arguments, and `TrainingData::f_grad_train_nder_ntrainwder_mat` replaces `f_grad_train_ndimwder_ntrainwder_mat`.
- **`MllResult::hp_sig2_k` is always the signal variance the MLL is at.** Before, it was 0 unless `eval_mll` solved for
  it, which `hp_sig2_k_from_closed_form` still says.
- **`eval_mll`'s argument `is_hp_sig2_k_fixed` replaces `hold_hp_sig2_k`,** the name `MllOptzResult` uses.
- **C++: `training/EvalMll.hpp` has the public `eval_mll`,** and replaces `training/EvalMllDispatch.hpp`.
- **Python: `GaussianProcess.make_sample_paths` returns the C++ interface's `PosteriorSamplePaths`.** The classes
  `SamplePaths` and `SamplePathPrediction` are removed, and with them `.sample_paths()`, which `gpflash.torch` no longer
  needs. The gradient is `d_path_val_d_x_post_npost_ndim_mat`, empty rather than `None` where it was not asked for.
- **Python: points are rows everywhere.** The C++ interface in Python took them as columns. Its matrices and cubes now
  have the reverse of C++'s axes, still without a copy, and names that say so, such as:

  | Before | Now |
  |---|---|
  | `TrainingData.X_ndim_ntrain_mat`, `(n_dim, n_train)` | `X_ntrain_ndim_mat`, `(n_train, n_dim)` |
  | `TrainingData.f_grad_train_ndimwder_ntrainwder_mat` | `f_grad_train_ntrainwder_nder_mat` |
  | `PosteriorResult.d_mean_post_d_x_post_ndim_npost_mat` | `d_mean_post_d_x_post_npost_ndim_mat` |
  | `eval_joint_post(X_ndim_njoint_ngroup_cube)` | `eval_joint_post(X_ngroup_njoint_ndim_cube)` |
  | `JointPosteriorResult.cov_shared_joint_nshared_njoint_ngroup_cube` | `cov_joint_shared_ngroup_njoint_nshared_cube` |

  `calc_sample_post_cube` gives `(n_group, n_joint, n_sample)`. The wrong order is refused unless the array is square.
- **Python: `GpPosterior.condition_on_observations` returns a new posterior,** as in C++, and
  `condition_on_observations_inplace` changes the posterior itself. Before, the first changed it in place unless
  `keep_base_posterior` was set.
- **Python: `print_multistart_report` and `print_cache_info` are removed.** Print `to_multistart_report_string(result)`
  and `CacheInfo.to_summary_string()`.
- **`OptzOptions::x_scale_vec` with an `x_spread_method` is refused.** Before, the method was ignored.
- **Python: `GaussianProcess.kernel_name()`** is new, and `repr` shows the kernel by that name rather than by its
  `KernelId`.
- **C++: `KernelId` and `KernelSpec` are in the namespace `gpflash`,** beside `ModelOptions`. `gpflash::kernel::KernelId`
  still works.
- **C++: `cache::calc_input_hash` is removed.** `cache::calc_posterior_input_hash` gives the whole hash. The hashes in
  existing cache files still match.
- **`HpVal`, `MllHpGrad`, `HpAtBound` and `OptzOptions` have new fields** for the weights, so C++ code that sets their
  fields by position must be updated.
- **Custom kernels write their formulas alone.** A radial or an inner-product kernel is a small struct of formulas, its
  profile, given to `ProfileLoops<KernelRadial, Profile>`, `KernelRadialWithExtras<Profile>` or
  `KernelInnerProduct<Profile>`, which hold the loops. `kernels/radial/Matern52.hpp` is an example.
- **Custom kernels have no `_mirrored` form of the `KernelBase::add_hp_..._contribution` methods.** Each takes a
  `mirror_sign_ptr` instead, null for no mirror. `calc_kmat_column_inplace` is no longer virtual, and
  `calc_d_kern_diag_val_d_x_post_mat` also serves one query, in place of `calc_d_kern_diag_val_d_x_post_vec`.

### Fixed

- **A fit keeps the best hyperparameters it has found when the solver breaks down numerically,** which is rare. It
  searches on from them, within `max_evals`, and returns the best point if that does not help. Before, the optimization
  failed, and with it a fit of one optimization. One that never improves on its start still fails.

## 0.7.0 (2026-12-23)

### Added

- **Partial gradients:** the derivatives may be given at some of the points and in some of the inputs. They are those
  in the first `TrainingData::n_dim_w_der` inputs at the first `n_train_w_der` points, both 0 by default for all, so
  order the points and the inputs to put them first. Training, the posterior and the cache take them. **Python:**
  `n_train_w_der` and `n_dim_w_der` on `GaussianProcess`, where `None` means all.
- **Known noise per input for the derivatives:** `TrainingData::sig2_f_grad_vec`, in place of `sig2_f_grad`. **Python:**
  `sig2_f_grad` also takes an array.
- **Gradient-enhanced models for `rat_quad` and `periodic`, and with a symmetry model** for every kernel that can fit
  gradients. An even symmetry model then refuses a training point on its mirror plane that has a derivative across the
  plane, which is zero by construction. Give such a point without derivatives.
- **Conditioning and leave-one-out for gradient-enhanced models:** `condition_on_observations` takes values, without
  derivatives, and `calc_leave_one_out` leaves a point out with its derivatives.
- **CMake target `GpFlash::Prediction`,** for a program that only evaluates saved posteriors, does not need NLopt.
  `find_package(GpFlash COMPONENTS Prediction)` finds the package without it, and `-DGPFLASH_USE_NLOPT=OFF` builds the
  package without it.
- **`ErrorFileAccess`,** in Python `FileAccessError`, for a cache file that cannot be opened, written or replaced. It
  derives from `ErrorInvalidInput`, which these raised before.
- **Python: `set_num_threads` and `get_num_threads`** set the most threads from Python, and **`show_config`** prints the
  versions, BLAS, CPU features and thread settings a bug report needs; `get_config` returns them.
- **Example programs,** in `examples/`, in C++ and Python. The tests run them.
- **Sanitizers:** `-DGPFLASH_SANITIZE=ON` builds the tests with AddressSanitizer and UndefinedBehaviorSanitizer.
- **A benchmark program,** in `benchmarks/`: it times training and posterior evaluations, and compares two versions.
- **Two scores in `LeaveOneOutResult`,** for every model: `standardized_residual_vec` and `log_predictive_density_vec`.

### Changed

- **Faster on machines with many cores.** Where the work is small, fits and queries use fewer threads than
  `OMP_NUM_THREADS` allows, and restore the count on return. On 192 cores with AOCL, the log marginal
  likelihood with its gradient went from 257 to 2.2 ms at 500 points and from 1186 to 33 ms at 2000. Builds that link
  Accelerate keep the thread count they had; define `GPFLASH_LIMIT_THREADS=0` to keep it elsewhere. A batch without the
  variance uses at most 64 threads on every platform: with more, one stalled with an OpenBLAS built for 64.
- **Faster gradient-enhanced fits and leave-one-out on several threads.** The threads that sum the MLL gradient no longer
  write to the same cache lines: with 8 threads, an evaluation at 100 points in 2 inputs takes 17% less time.
  Leave-one-out now runs in parallel throughout, up to 2.6 times as fast with 8 threads for a gradient-enhanced model.
- **Faster on one thread for small models and for `rat_quad` and `periodic`,** with GCC on x86-64 Linux: more of the
  kernel loops use the CPU's full vector width. Without Accelerate, the inverse's smallest blocks no longer call LAPACK.
- **Cache format 1.3** records which derivatives a model has and their noise per input. Files of formats 1.0 to 1.2 load
  and verify as before; earlier releases refuse a file of this one.
- **Renamed, with no alias for the old name:** `gradient` is now `grad` in every name, and the gradient data's matrix
  is named for the shape it can now have.

  | Old name | New name |
  |---|---|
  | `return_mean_gradient`, `return_var_gradient` | `return_mean_grad`, `return_var_grad` |
  | `return_mll_gradient`, `return_gradient` | `return_mll_grad`, `return_grad` |
  | `keep_gradient_data` | `keep_grad_data` |
  | `TrainingData::f_grad_train_ndim_ntrain_mat` | `f_grad_train_ndimwder_ntrainwder_mat` |
  | `KernelBase::add_hp_gradient_contribution`, `_mirrored`, `_with_f_grad` | `add_hp_grad_contribution`, same endings |
  | `KernelBase::add_hp_kern_extra_gradient_contribution`, `_mirrored` | `add_hp_kern_extra_grad_contribution`, same ending |

- **`TrainingData` has new fields** before `sig2_f_grad`, so C++ code that sets its fields by position must be updated.
- **Python: the `sklearn` extra** accepts scikit-learn 1.7.2 and later, in place of 1.9.1.
- **`Version.hpp` includes no other header.** Code that relied on it for `core/Platform.hpp` must include that itself.
- **`GpFlashFittedSingleTaskGP` refuses before the fit** what it cannot honor: `x_spread_method` or `x_scale_vec`, whose
  units differ from the length scale's constraint and prior, and bounds on the mean's constant.
- **Custom kernels that fit gradients:** the `KernelBase` methods that fill or read the rows of the kernel matrix take a
  first argument `KernMatRowLayout`, which says what each row holds, and `HpGradInputs` carries it in place of
  `has_f_grad`. A point without derivatives has its value's row alone, and the kernel factors stored for the MLL
  gradient moved (`KernelBase::calc_kmat_point_column_with_f_grad_inplace`).
  `KernelBase::add_hp_grad_contribution_with_f_grad` takes a last argument for the derivatives in the kernel's extra
  hyperparameters. A kernel that has any implements `add_hp_kern_extra_grad_contribution_with_f_grad`, and one that
  supports symmetry `add_kmat_point_column_mirrored_with_f_grad_inplace` and
  `add_hp_grad_contribution_mirrored_with_f_grad`. The posterior mean reads a new method, `fill_mean_post_b`. A kernel
  derived from `KernelRadial` inherits all of these but `add_hp_kern_extra_grad_contribution_with_f_grad`.
- **Custom kernels define one method for the posterior gradient,** `KernelBase::fill_q_Hr_prod`, for one query.
  `calc_kern_q_Hr_prod_vec` and `calc_kern_q_Hr_prod_mat` call it and are no longer virtual. A kernel derived from
  `KernelRadial` or `KernelInnerProduct` inherits it.
- **Custom kernels with a varying diagonal and extra hyperparameters** can now be fitted, by defining
  `KernelBase::calc_d_kern_diag_d_hp_kern_extra_mat`, the diagonal's derivative in them.
- **`periodic` shares `sq_exp`'s loops and the common posterior gradient,** which may change the last digits of a
  result.

### Fixed

- **A gradient-enhanced `matern_5_2` fit with points so far apart that their squared scaled distance overflows** failed
  to factorize. The pair is now uncorrelated, as in a gradient-free fit.
- **A fit whose signal variance ended at the smallest one accepted,** 1e-20, could not build its posterior.
- **`GpFlashBoTorchModel` gave the first batch the gradients of all** where every batch of the points being optimized
  started at the same training point. Each batch now gets its own.
- **`find_package(GpFlash)` failed** in a project whose C compiler has no OpenMP. Only the C++ one needs it.
- **A cache save that fails on Windows and cannot put the previous file back** now says where that file is.

### Removed

- **Python:** wheels for macOS on Intel. Building from source still works there.

## 0.6.0 (2026-12-15)

### Added

- **Gradient-enhanced models**, for `sq_exp` and `matern_5_2`: training data may carry gradients
  (`TrainingData::f_grad_train_ndim_ntrain_mat`), with a known or fitted noise variance (`sig2_f_grad`,
  `HpVal::hp_sig2_f_grad`). Fitting, `eval_mll`, the posterior, its mean model variance and the cache all support
  them; conditioning on more observations does not. A custom kernel that fits gradients implements
  `KernelBase::calc_mean_post_sum_with_f_grad` and `calc_mean_post_sum_and_grad_factors_with_f_grad_inplace`, which
  give the mean and its gradient without the cross-covariance. **Python:** `f_grad_train_mat` and `sig2_f_grad` on
  `GaussianProcess`, and `hp_sig2_f_grad` on `gpflash.torch.eval_mll`. The BoTorch models take no gradient data.
- `GpPosterior::lin_sol_sigma_residual_vec`, the weights of the posterior mean, and `make_eta_result`, the nugget
  GpFlash adds to a symmetric matrix with the row that sets it, for code that builds its own kernel matrices.
- `eval_mll`'s `hold_hp_sig2_k` and `MllOptzResult::is_hp_sig2_k_fixed()`, so the MLL of a noise-free fit with
  `hp_sig2_k_fixed` can be reproduced. **Python:** `GaussianProcess.eval_mll` passes it when its options fix
  `hp_sig2_k`.
- **Python:** `GaussianProcess.fit` warns when the values are constant, or when `hp_gamma` ends on a default bound in
  a way that points to the inputs' scale, and suggests `x_spread_method`.

### Changed

- **Cache format 1.2.** A file records whether the model is gradient-enhanced and which noise variances were
  estimated, so a posterior loaded without its data reports them, and a hash of its contents, which every load
  checks, so a file changed or damaged after the save is refused. Files of format 1.0 and 1.1 still load.
- `ModelOptions::cond_max` must be at least `COND_MAX_MIN` (10); just above 1 the nugget swamped the kernel.
- A batch query with the variance or on a symmetry model, and sample path evaluation, take their points in blocks, so
  memory no longer grows with the number of points: at 4,000 training points and 20,000 queries with the variance,
  0.03 GB rather than 0.64 GB, at the same speed.
- The MLL gradient and the nugget no longer depend on the thread count for their rounding.

### Fixed

- The C++ library builds again with Armadillo 9.870, its stated minimum; 0.5.0 needed 10.6. The Python wheels were
  not affected.
- With `check_query_finite` off, a query with a NaN or infinite coordinate gives NaN, rather than the prior's mean
  and variance.
- A non-finite MLL or MLL gradient raises `ErrorNumericalFailure`, so a fit counts that start as failed, rather than
  being returned.
- A save no longer replaces a foreign HDF5 file that happens to share the cache's header name.
- `load_posterior_verified` names an invalid input as such, rather than reporting a file built from other inputs.
- **Python:** complex arrays are refused rather than silently cast to their real part.
- The sample paths' documented accuracy: where the posterior variance is far below the prior's, their variance can be
  off by a large factor either way, not only low by up to 20%.

## 0.5.0 (2026-12-11)

### Added

- **BoTorch and Ax** (`pip install gpflash[botorch]`, `gpflash[ax]`). See
  [`python/README.md`](python/README.md#botorch-and-ax).
  - `gpflash.botorch.GpFlashBoTorchModel`, whose fit and posterior are GpFlash's, and `GpFlashFittedSingleTaskGP`, a
    `SingleTaskGP` that GpFlash fits. Both fit BoTorch's default model and priors by default.
  - `GpFlashBoTorchModel` supports analytic, Monte Carlo and look-ahead acquisition functions (knowledge gradient,
    max-value entropy, multi-step), sample paths for Thompson sampling and entropy search, and leave-one-out
    cross-validation without refits. It evaluates points shared across a batch once.
  - `gpflash.botorch.ax` registers `GpFlashBoTorchModel` with Ax.
- **scikit-learn and scikit-optimize** (`pip install gpflash[sklearn]`): `gpflash.sklearn.GpFlashRegressor`, a
  scikit-learn regressor, with the prediction gradients scikit-optimize uses, so it can serve as scikit-optimize's
  `base_estimator`. See [`python/README.md`](python/README.md#scikit-learn).
- **Inputs in any units**, off by default: `OptzOptions::x_spread_method` searches each length scale relative to its
  input's spread (the standard deviation, or the percentile range or median absolute deviation, which are robust to
  outliers), so the default bounds, start and priors suit any units. `x_scale_vec` sets the spread directly. The data
  is not transformed, and results stay in the inputs' units. Also on `GpFlashRegressor`.
- **Posterior:**
  - `GpPosterior::calc_leave_one_out`: leave-one-out at every training point from one `O(n_train^3)` inverse.
  - `GpPosterior::eval_prior`: the prior mean and covariance at a set of points.
  - `GpPosterior::make_sample_paths`: functions drawn from the posterior that can be evaluated anywhere, with their
    gradient, for the squared exponential, Matern and rational quadratic kernels. The same seed gives the same paths
    on every platform.
  - `KernelBase::draw_spectral_var`, which a kernel overrides to support sample paths.
  - All are in the Python bindings and on `GaussianProcess`.
- **CI:** the Linux Python job installs the `botorch`, `ax` and `sklearn` extras and scikit-optimize and runs their
  tests.
- `GpPosterior::model_options()`: the model options a posterior records.

### Changed

- **Python:** a flag or count of the wrong type, such as `return_var="False"`, raises `TypeError` instead of being
  converted. `gpflash.torch` refuses `create_graph=True`, so a second derivative raises instead of being wrong.
- **Odd symmetry:** points where the model is zero are refused by the same test in the build and in conditioning.

### Fixed

- Among others: a wrong MLL gradient when called inside an OpenMP parallel region, a
  symmetry that flips every dimension, `load_posterior` dropping model options, loaded files whose values were not
  checked, a failed save on Windows losing the previous file, and fits of targets in very small units.
- The wheels' OpenBLAS 0.3.34 carries three upstream fixes made after it. Without them, a large matrix product on
  Windows could crash or give wrong results on CPUs with AVX-512, such as AMD Zen 4 and 5 and Intel Ice Lake.

## 0.4.0 (2026-12-06)

### Changed

- `TrainingData::f_train_vec` is `f_val_train_vec`. **Python:** `TrainingData.f_val_train_vec`, and the
  `f_val_train_vec` argument of `GaussianProcess.fit`, `eval_mll`, `make_posterior` and `load_posterior_verified`. The
  naming rules are in [`NAMING_CONVENTIONS.md`](NAMING_CONVENTIONS.md).
- `PosteriorOptions::check_query_points` is `check_query_finite`, since it gates only the finiteness check.
  **Python:** the same field, and the `check_query_finite` argument of `GaussianProcess.predict`.
- C++ renames in `KernelBase`, `mean::build_train_basis_mat` (now `calc_train_basis_mat`) and `LocalObjective` (now
  `ObjectiveFun`); `cache::calc_input_hash` takes `sig2_f_val_vec`. The compiler flags each one.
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
