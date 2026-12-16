# Numerical optimization in GpFlash

The `optimization/` headers select kernel hyperparameters by maximizing the marginal log likelihood (MLL), or with
priors set, the MLL plus the log prior, with analytic gradients. A **fit** is one `select_hp_with_max_mll` call; it
may run several local solves. This note covers what spans several headers. The package `README.md` shows the workflow;
each struct documents its fields.

## Public API

| Entry point | Kernel from |
| --- | --- |
| `select_hp_with_max_mll(train_data, optz_opts)` | `optz_opts.model_options.kernel_id`, resolved once per fit |
| `make_posterior_from_fit(train_data, mll_optz_result)` | the result's `ModelOptions`, so the model matches the fit's |
| `fit_and_make_posterior(train_data, optz_opts)` | as the fit; the whole path in one call |

## Layout of the tier

Each directory depends only on the ones below it.

| directory | holds | tested by |
| --- | --- | --- |
| `optimization/` | `HpOptimizer`, `MllOptzObjective`, `MllOptzResult`, `MultistartReport` | `test_gpflash_optimizer`, `_optimizer_periodic`, `_optimizer_mpi`, `_multistart_report`, `_fit_controls` |
| `multistart/` | `RunMultistart`, `MultistartResult`, `OptimumClusters`, `LatinHypercube` | `test_gpflash_multistart`, `_multistart_report` |
| `local_optz/` | `LocalOptzResult` (the backend seam), `OptimizerNlopt` | `test_gpflash_local_optz` |
| `search_space/` | `HpOptzLayout`, `OptzOptions`, `OptzRegion`, `XSpread`, `ActiveBounds`, `HpAtBound`, `HpPrior` | `test_gpflash_search_space`, `_local_optz`, `_hp_prior`, `_x_spread` |

`search_space/` depends on `core/`, `inputs/` and `kernels/OptzSeeding.hpp`, which lives in `kernels/` because
`KernelBase` names it.

## What is searched

`hp_gamma` and `hp_kern_extra` are searched except for the components `OptzOptions::hp_gamma_fixed_vec` and
`hp_kern_extra_fixed_vec` fix; which variances are follows the sign of `TrainingData::sig2_f_val`, as the package
README's [Model conventions](../../../README.md#model-conventions) tabulates, or a positive entry of
`TrainingData::sig2_f_val_vec`, which is known noise, and `OptzOptions::hp_sig2_k_fixed`, which takes `hp_sig2_k` out
of the search. `TrainingData::sig2_f_grad`, the noise variance on the gradients of the target function, selects its
block (`Sig2FGrad`) by the same sign rule; its bounds and start are `OptzOptions::hp_sig2_f_grad_lb`, `_ub` and
`_init`, scaled by the mean square of the gradient data, since rescaling the inputs moves it and not the values'
residual variance. Every searched parameter is positive and is searched in log space.

**Fixed values.** `hp_sig2_k_fixed`, `hp_gamma_fixed_vec` and `hp_kern_extra_fixed_vec` hold hyperparameters at given
absolute values, such as a previous fit's, without searching them. A fixed-value vector is empty by default, which fixes
nothing; otherwise it has one entry per component, or one broadcast over the block, as the bounds do, and an entry > 0
fixes its component while one < 0 leaves it free. A fixed component takes no entry in the flat vector, so the bounds,
the start, the kernel's seeding, the Latin-hypercube samples and the priors cover the searched components only; the fit's
`hp_val_struct` carries the fixed values, and `HpAtBound` reports a fixed component as not at a bound. On noise-free
data `eval_mll` solves `hp_sig2_k` in closed form, so to reproduce a fit with `hp_sig2_k_fixed` pass it
`hold_hp_sig2_k = MllOptzResult::is_hp_sig2_k_fixed()`. A fully
fixed block's bounds and start are not read; with only some components fixed, their entries must still be valid
positive values, which are ignored. A fixed `hp_kern_extra` component is ignored for a kernel with no extras. The noise
variances have no fixed-value option, since `TrainingData::sig2_f_val > 0` or `sig2_f_val_vec`, and `sig2_f_grad > 0`,
already give them as known. A fit that would search nothing, every `hp_gamma` component fixed with no other
hyperparameter left, is refused: `eval_mll` and `make_posterior` evaluate the model at given hyperparameters directly.

`HpOptzLayout` lays the flat vector out as one contiguous block per `HpBlock`, holding a vector block's searched
components in increasing order; an unsearched block has width 0.
Append to `HpBlock`, never insert: a recorded fit is sliced back against these offsets.

`hp_kern_extra` is bounded, seeded and reported as one block of whatever width the kernel declares, so a new
kernel hyperparameter needs no optimizer change.

## Priors

`OptzOptions::hp_gamma_prior`, `hp_sig2_k_prior` and `hp_sig2_f_val_prior` each put a prior on every component of their
block; the first is on the length scale `1 / hp_gamma` (the period, for `Periodic`). `HpPrior::kind` is the
distribution, GPyTorch's four with the same parameters: `LogNormal` (`ln_mean`, `ln_stddev`), `Gamma` (`concentration`,
`rate`), `HalfCauchy` (`scale`) and `Normal` (`mean`, `stddev`), the last untruncated at 0, as GPyTorch's is. A `Gamma`
with `concentration < 1` is unbounded as the quantity goes to 0, so the fit can run to the bound where the quantity is
smallest, a variance's lower bound or `hp_gamma`'s upper bound, as GPyTorch's does.
`hp_sig2_f_grad`, the noise variance on the gradients of the target function, takes no prior, as the kernel's extras
take none. With one set on a searched block, the fit maximizes `ln p(f_data_train | hp) + ln p(hp)`, the log posterior
of the hyperparameters up to a constant. A density is that of the quantity itself, with no Jacobian term for the log-space search, and in
absolute units, never scaled by the residual variance. Priors shape only the fit; the posterior built from it does not
read them. With noise-free data `hp_sig2_k` is solved in closed form, which ignores a prior, so a prior on it is
refused there; a fixed `hp_sig2_k` (`hp_sig2_k_fixed`) is not searched, so its prior is not read either, and
`hp_gamma_prior` covers the `hp_gamma` components `hp_gamma_fixed_vec` leaves free.
`MllOptzResult::mll()` is the MLL alone; `ln_prior_val` and `mll_plus_ln_prior()` give the rest.

**Spaces.** `OptzOptions`, `OptzSeeding` and every error message speak natural space. `build_optz_region` takes the
logarithm once, after checking the bounds in natural space; from there the search is in log space, and
`MllOptzObjective` exponentiates per evaluation. `MultistartReport` exponentiates again, for display only.

**The spread of the inputs.** With `OptzOptions::x_spread_method` or `x_scale_vec`, `search_space/XSpread.hpp` gives
each input dimension a spread `s_d`, and the fit searches `hp_gamma_d` relative to it. The kernel reads the inputs only
through `hp_gamma .* (x - x_center)`, so this is a fit on inputs divided by `s` without dividing them: `OptzRegion`
reads the `hp_gamma` bounds as multiples of `1 / s_d` and starts at `1 / s_d`, `MllOptzObjective` evaluates
`hp_gamma_prior` at `ln(hp_gamma_d s_d)`, and `run_local_optz` hands NLopt `ln(hp_gamma_d) + ln(s_d)`, so its relative
step tolerance does not depend on the units. The point, the gradient, the result and every report stay in natural log
space and the inputs' units. `OptzRegion::x_spread_vec` and `ln_hp_unit_vec` record the spread; both are empty with
the option off, which leaves every step as it was.

`MllOptzObjective` builds every evaluation's factor in one buffer it owns, and with SLSQP keeps the last value-only
evaluation's factorization: SLSQP evaluates a point value-only in its line search and then asks for the gradient at
the same point, which then costs only the gradient stage. Keeping it writes the objective, so one objective serves
one thread at a time, which is how a fit uses it.

## The three steps of a fit

`select_hp_with_max_mll` validates its inputs, then:

1. builds `MllOptzObjective`, whose `HpOptzLayout` says what the vector holds (`MllOptzObjective.hpp`);
2. builds `OptzRegion` — constraint box, sampling box and start, one entry per searched hyperparameter, with the
   kernel's `OptzSeeding` applied and clamped into the box (`search_space/OptzRegion.hpp`);
3. runs the search and builds the fit from its record (`multistart/RunMultistart.hpp`, `HpOptimizer.hpp`).

`MultistartResult` carries the layout and `MllOptzResult` carries the region, so a reader can slice any
optimization's point back into named hyperparameters and derive its at-bound flags without a kernel.

## Heuristics

Every number below is a judgment, not a derivation. The user-tunable ones and their defaults are in
`OptzOptions.hpp`; the rest sit next to their use.

| what | value | where |
| --- | --- | --- |
| first start, given | `OptzOptions::hp_val_init_struct` where set, in place of the two rows below; clamped into the constraint box when the bounds are enforced | `OptzRegion.hpp` |
| first start, `hp_gamma` | `1 / stddev(X_d)`; a constant dimension gives 1; `1 / s_d` with a spread | `OptzRegion.hpp` |
| the spread `s_d` | the standard deviation, the 5th to 95th percentile range or the median absolute deviation, the last two divided by their value for a standard normal so each equals the standard deviation for normal points; where it is 0, the standard deviation, then 1 | `XSpread.hpp` |
| first start, other blocks | the `_init` options. While `scale_variance_bounds_by_residual_var` is set (the default), `hp_sig2_k` and `hp_sig2_f_val` are multiples of the residual variance of `f_val_train` about the mean model's least-squares fit, and `hp_sig2_f_grad` of the mean square of the gradient data; each is absolute where its own scale is zero | `OptzRegion.hpp`, `MeanModel.hpp` |
| remaining `n_ind_optz - 1` starts | Latin-hypercube points over the sampling box, which is the constraint box unless the kernel narrows it | `RunMultistart.hpp`, `LatinHypercube.hpp` |
| best start candidate, with `n_sampled_start_candidate` > 0 | the lowest objective, without its gradient, over the first start, the default start and `n_sampled_start_candidate` Latin-hypercube points over the sampling box; a candidate that fails numerically is passed over. Its evaluations count among the solve's | `RunMultistart.hpp` |
| a start that raises a numerical failure, in its MLL or in the backend | recorded with objective `+inf` as `OptzStopReason::Failed`; the fit stands on the rest, and only every start failing raises | `RunMultistart.hpp` |
| two solves reached the same optimum | log-space distance below `SAME_OPTIMUM_LN_DIST` and objectives within `SAME_OPTIMUM_REL_OBJECTIVE` | `OptimumClusters.hpp` |
| a hyperparameter is at a bound | within `AT_BOUND_REL_TOL` of the bound's span | `ActiveBounds.hpp` |
| kernel seeding | a kernel overrides `KernelBase::calc_optz_seeding` to move the start and narrow the sampling box; both are clamped into the constraint box | `kernels/OptzSeeding.hpp` |

`use_multistart` and `n_sampled_start_candidate` are rejected with `use_bounds = false`: the sampling box is the
constraint box, which an unconstrained fit does not enforce. They are rejected together too, since a multistart fit
samples its own starts. An unconstrained fit starts from `hp_val_init_struct` if set, otherwise the default start, and
never samples.

## The local solve

`local_optz/OptimizerNlopt.hpp` is the only optimizer-specific header. `ObjectiveFun` and `LocalOptzResult` are the
neutral half of the seam; `LocalOptzResult` carries only what the backend sees.

| `NumericalOptzAlgorithm` | NLopt algorithm | |
| --- | --- | --- |
| `Sqp` | `LD_SLSQP` | default: fewest MLL evaluations to the same optimum on a sweep over `n_dim` and `n_train` |
| `Ccsaq` | `LD_CCSAQ` | a different family, to try if `Sqp` struggles |

Both take the analytic gradient and enforce the box natively. `OptzStopReason` says why a solve stopped; only
`EvalBudgetSpent` is a reason to raise `max_evals`.

## Reading the result

`MllOptzResult` stores the fit and derives the rest through accessors:

- `optimality` — distance from the first-order conditions, bounds accounted for.
- `build_best_local_optz_result().stop_reason` — why the winning solve stopped.
- `calc_hp_at_bound_struct()` — which hyperparameters a bound is holding.
- `calc_n_failed_start()` — how many starts failed.
- `mll()`, `ln_prior_val` and `mll_plus_ln_prior()` — the MLL, the log prior (0 without priors) and their sum, at the
  winner.
- `hp_beta_vec`, `ln_det_sigma`, `kmat_eta` and `mean_model_eta` — the mean model weights, `ln|Sigma|` and the kernel
  and mean model nuggets at the winner, as `eval_mll` reports them.

`to_summary_string` is the short report. `MultistartReport.hpp` has the long one: a summary of the fit, counting
distinct optima through `OptimumClusters.hpp`, then a table each of the optimizations, where each landed and where
each started, then a glossary of the terms.

## Running the independent optimizations in parallel

The `n_ind_optz` optimizations share nothing until their results are combined, so they can run as MPI processes.

1. Compile with `-DGPFLASH_HAVE_MPI=1` and link an MPI library; without it the build has no MPI code. The program
   initializes MPI; GpFlash asks `MPI_Initialized` and runs single-process if it was not called. Initialize with
   `MPI_Init_thread` at `MPI_THREAD_FUNNELED` or above, not `MPI_Init`: GpFlash's OpenMP regions run threads
   beside the one calling MPI, which plain `MPI_Init` promises not to. Check the level it provides. `FUNNELED` holds
   when the fit is called from the thread that initialized MPI; call it from any other thread and ask for
   `MPI_THREAD_SERIALIZED`.
2. Budget the threads. Each process sizes OpenMP and BLAS to the whole machine, so under `mpirun` they
   oversubscribe and the fit gets slower as processes are added. Processes times threads should not exceed the
   cores; the `4 x 6` below assumes 24:

```sh
mpirun -n 4 -genv OMP_NUM_THREADS 6 -genv OPENBLAS_NUM_THREADS 6 ./my_fit
```

The third argument of a fit is a `ParallelContext`, which names the processes to spread over:

```cpp
select_hp_with_max_mll(train_data, optz_opts);                                  // every process the program has
select_hp_with_max_mll(train_data, optz_opts, ParallelContext(my_comm));        // a sub-communicator
select_hp_with_max_mll(train_data, optz_opts, ParallelContext(MPI_COMM_SELF));  // serial on every process
```

A fit is a collective over that context: every process must call it, none may skip it, and all must pass the same
training data and options. The training data, the model options, the three fixed-value options, the priors, the counts that size
the collectives and `hypercube_sampling_seed` are compared, and a disagreement raises on every process; the other
options are not. A process whose own inputs fail a check, or whose start raises anything but a numerical failure,
rethrows its error, and every other process raises `ErrorPeerFailure`.

The Latin-hypercube design is built from the generator's raw output, which the C++ standard fixes, so every process
builds the same start points from the seed on any platform and standard library.

`max_parallel_ind_optz` caps the processes optimizing at once, not memory: every process allocates its own `n_row`
by `n_row` buffer. The effective count is `min(n_process, max_parallel_ind_optz, n_ind_optz)`, so a
single-optimization fit
optimizes on one process while the rest join its collectives.

`MultistartResult` holds arrays with one column per optimization. Each process zeroes them, writes its own columns,
and one `MPI_Allreduce(MPI_SUM)` per array reconstructs the rest, so a new `StartField` travels automatically.
`core/ParallelContext.hpp` is the only file that names MPI; `test_gpflash_optimizer_mpi` is the only test built with
`GPFLASH_HAVE_MPI=1`.
