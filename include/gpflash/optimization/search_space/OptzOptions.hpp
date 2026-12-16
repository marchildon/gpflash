/**
 * OptzOptions.hpp -- every tunable of the hyperparameter fit, in one place.
 */
#pragma once

#include <armadillo>  // arma::vec, the per-block bound overrides
#include <string>     // std::to_string, in the messages below

#include "gpflash/core/Errors.hpp"                             // ErrorInvalidInput, the field checks below
#include "gpflash/inputs/HpVal.hpp"                            // HpVal, check_hp_val, for hp_val_init_struct
#include "gpflash/inputs/ModelOptions.hpp"                     // ModelOptions, check_model_options
#include "gpflash/optimization/search_space/HpOptzLayout.hpp"  // HpOptzLayout, which says what a run will read
#include "gpflash/optimization/search_space/HpPrior.hpp"       // HpPrior, HpPriorByBlock, check_hp_prior

namespace gpflash {

// Which algorithm the numerical optimizer drives the search with.
enum class NumericalOptzAlgorithm {
    Sqp,    // sequential quadratic programming, dense BFGS model plus a line search (default)
    Ccsaq,  // conservative convex separable approximation, quadratic form (Svanberg)
    End,    // one past the last, so the range check below needs no per-value maintenance
};

// The spread s_d of each input dimension that hp_gamma_d is searched relative to (OptzOptions::x_spread_method). Each
// equals the standard deviation for normally distributed points; they differ in how far outliers move them.
enum class XSpreadMethod {
    None,             // hp_gamma searched in the inputs' own units (default)
    StdDev,           // the standard deviation: one outlier can move it without bound
    PercentileRange,  // from the 5th to 95th percentile range: ignores up to 5% of the points at each end
    Mad,              // from the median absolute deviation: ignores up to half the points, 0 once half are tied
    End,              // one past the last, so the range check below needs no per-value maintenance
};

// The fit searches every hyperparameter except:
//   the noise variance, unless TrainingData::sig2_f_val asks for it to be estimated
//   hp_sig2_k, when hp_sig2_k_fixed sets it or noise-free data gives it in closed form
//   a component of hp_gamma or hp_kern_extra that hp_gamma_fixed_vec or hp_kern_extra_fixed_vec fixes
struct OptzOptions {
    // Which model to fit: the same struct eval_mll and make_posterior take, so one object flows from fit to
    // evaluation to posterior.
    ModelOptions model_options;

    // > 0 fixes hp_sig2_k at this absolute value instead of fitting it; < 0, the default, fits it. Only the fit reads
    // it.
    double hp_sig2_k_fixed = -1.0;

    // Components of hp_gamma and of the kernel's extras to hold fixed: empty, the default, fixes none; otherwise one
    // entry per component, or one broadcast over the block. An entry > 0 fixes its component at that absolute value,
    // and its bounds, start and prior do not affect the fit; < 0 leaves it free. Something must remain to fit. With
    // every component of a block fixed, the block's bounds and start are not read at all. With only some fixed, a
    // per-component bound or a hp_val_init_struct still needs a valid positive entry at a fixed component, which is
    // checked like the others and then ignored.
    arma::vec hp_gamma_fixed_vec;
    arma::vec hp_kern_extra_fixed_vec;

    // One solve by default, from hp_val_init_struct if set, otherwise the default start: hp_gamma_d = 1 / stddev(X_d)
    // unless the kernel seeds it, every other block from its _init option. With use_multistart, n_ind_optz (>= 1)
    // solves: the first from that start, the rest from Latin-hypercube samples.
    bool use_multistart = false;
    int n_ind_optz = 5;
    unsigned hypercube_sampling_seed = 5;  // fixed, so a multistart fit or the start candidates are deterministic

    // > 0 starts the one solve from the lowest objective among hp_val_init_struct if set, the default start, which
    // samples alone may miss on a flat MLL, and this many Latin-hypercube samples from the sampling box. The scoring
    // counts in the reported evaluations, not against max_evals. Refused with use_multistart or without use_bounds.
    int n_sampled_start_candidate = 0;

    // Independent optimizations: nothing couples them until their results are combined, so the processes of the
    // ParallelContext the fit is given run them at once, at most max_parallel_ind_optz of them. It does not cap memory:
    // every process allocates its own n_row by n_row factor buffer at setup, whether it optimizes or not.
    int max_parallel_ind_optz = 5;

    // Which algorithm drives each local solve; optimization/README.md compares them.
    NumericalOptzAlgorithm numerical_optz_algorithm = NumericalOptzAlgorithm::Sqp;

    // Stopping criteria, as generic concepts the backend translates, so this struct names no optimizer.
    double rel_step_tol = 1e-8;  // stop when the step shrinks below this fraction of ||x||
    double rel_obj_tol = 1e-10;  // stop when the objective improves by less than this fraction of |f|
    int max_evals = 500;         // cap on MLL evaluations per local solve (a safety net)

    // The box, in natural space, log-transformed internally. Clearing use_bounds is an unconstrained search, not a
    // wider box. Multistart draws its starts from the box, which that search does not enforce, so the pair is rejected.
    bool use_bounds = true;

    // One bound per hyperparameter block. A single entry is broadcast over the whole block; otherwise give one
    // entry per component.
    arma::vec hp_gamma_lb_vec = arma::vec{1e-3};  // inverse length scales, n_dim components
    arma::vec hp_gamma_ub_vec = arma::vec{1e3};
    arma::vec hp_kern_extra_lb_vec = arma::vec{1e-2};  // the kernel's extras, n_hp_kern_extra components
    arma::vec hp_kern_extra_ub_vec = arma::vec{1e2};

    // hp_gamma relative to each input dimension's spread s_d: hp_gamma_d is searched as ln(hp_gamma_d s_d), so its
    // bounds above are read as multiples of 1 / s_d, its start is 1 / s_d, and hp_gamma_prior is on the length scale in
    // units of s_d. The model and every result stay in the inputs' units. A dimension whose method gives 0 falls back
    // to its standard deviation, then to 1. None, the default, searches hp_gamma in the inputs' units, as without this
    // option. x_scale_vec gives s_d directly, one entry to broadcast or one per dimension, each > 0, such as the widths
    // of a search box, and overrides the method; empty by default.
    XSpreadMethod x_spread_method = XSpreadMethod::None;
    arma::vec x_scale_vec;

    // Variance bounds, as multiples of the residual variance: f_val_train's variance about the mean model's
    // least-squares fit, which is var(f_val_train) for the constant mean model. The noise on the gradients of the
    // target function has its own scale, in its own units: the mean square of the gradient data. Clear the flag to read
    // them all as absolute variances.
    bool scale_variance_bounds_by_residual_var = true;
    double hp_sig2_k_lb = 1e-4;      // x the residual variance
    double hp_sig2_k_ub = 1e4;       // x the residual variance
    double hp_sig2_f_val_lb = 1e-8;  // x the residual variance
    double hp_sig2_f_val_ub = 1e1;   // x the residual variance
    // The noise on the gradients of the target function, read only when it is estimated.
    double hp_sig2_f_grad_lb = 1e-8;  // x the mean square of the gradient data
    double hp_sig2_f_grad_ub = 1e1;   // x the mean square of the gradient data

    // Starting values. hp_gamma needs none: its start is 1 / stddev(X_d), from the data, or 1 / s_d with a spread
    // above.
    double hp_sig2_k_init = 1.0;        // x the residual variance (or absolute; see the flag above)
    double hp_sig2_f_val_init = 1e-2;   // x the residual variance (or absolute); read only when the noise is estimated
    double hp_sig2_f_grad_init = 1e-2;  // x the gradient data's mean square (or absolute); read only when estimated
    double hp_kern_extra_init = 1.0;    // broadcast over every component of the extras block

    // Where the first optimization starts, such as a previous fit's hyperparameters; unset by default. Give
    // hp_gamma_vec and hp_kern_extra_vec in full and each variance the fit searches, in absolute units; entries the fit
    // does not search are ignored. Clamped into the bounds when use_bounds is set.
    HpVal hp_val_init_struct;

    // Priors, each applied to every component of its block, in absolute units. With one set, the fit maximizes the MLL
    // plus the log prior (HpPrior.hpp). A prior on a block the fit does not search is checked but not read; one on
    // hp_sig2_k is refused where noise-free data gives hp_sig2_k in closed form.
    HpPrior hp_gamma_prior;  // on the length scale 1 / hp_gamma (the period, for Periodic)
    HpPrior hp_sig2_k_prior;
    HpPrior hp_sig2_f_val_prior;
};

namespace detail {

// Whether OptzOptions::hp_sig2_k_fixed fixes hp_sig2_k, which its sign decides.
inline bool is_hp_sig2_k_fixed(const OptzOptions& optz_opts) { return optz_opts.hp_sig2_k_fixed > 0.0; }

// Checks one block's fixed values (OptzOptions::hp_gamma_fixed_vec or hp_kern_extra_fixed_vec): empty, one entry,
// or one per component, each > 0 or < 0. Not read for a kernel with no extras.
inline void check_hp_fixed_vec(
        const arma::vec& hp_fixed_vec, const int n_hp_in_block, const char* field_name, const char* caller) {
    if (hp_fixed_vec.is_empty() || n_hp_in_block == 0) return;
    if (hp_fixed_vec.n_elem != 1 && static_cast<int>(hp_fixed_vec.n_elem) != n_hp_in_block)
        throw ErrorInvalidInput(
                error_prefix(caller, field_name) + " has " + std::to_string(hp_fixed_vec.n_elem)
                + " entries; give none to fix nothing, 1 to broadcast over the block, or "
                + std::to_string(n_hp_in_block) + ", one per component.");
    for (const double hp_fixed_val : hp_fixed_vec)
        if (!(hp_fixed_val < 0.0))
            check_finite_positive_val(
                    hp_fixed_val,
                    field_name,
                    caller,
                    "Give a positive entry to fix a component, or a negative one to fit it.");
}

// A block's fixed values, checked and broadcast to the block's length; empty when none are fixed.
inline arma::vec calc_hp_fixed_block_vec(
        const arma::vec& hp_fixed_vec, const int n_hp_in_block, const char* field_name, const char* caller) {
    check_hp_fixed_vec(hp_fixed_vec, n_hp_in_block, field_name, caller);
    if (hp_fixed_vec.is_empty() || n_hp_in_block == 0) return arma::vec();
    if (static_cast<int>(hp_fixed_vec.n_elem) == n_hp_in_block) return hp_fixed_vec;

    arma::vec hp_fixed_block_vec(static_cast<arma::uword>(n_hp_in_block));
    hp_fixed_block_vec.fill(hp_fixed_vec(0));

    return hp_fixed_block_vec;
}

// The priors indexed by HpBlock; the kernel's extras and hp_sig2_f_grad take none.
inline HpPriorByBlock to_hp_prior_by_block(const OptzOptions& optz_opts) {
    HpPriorByBlock hp_prior_by_block;
    hp_prior_by_block[static_cast<int>(HpBlock::Gamma)] = optz_opts.hp_gamma_prior;
    hp_prior_by_block[static_cast<int>(HpBlock::Sig2K)] = optz_opts.hp_sig2_k_prior;
    hp_prior_by_block[static_cast<int>(HpBlock::Sig2FVal)] = optz_opts.hp_sig2_f_val_prior;

    return hp_prior_by_block;
}

// Whether OptzOptions::hp_val_init_struct is set: any field differs from a default HpVal's.
inline bool is_hp_val_init_set(const OptzOptions& optz_opts) {
    const HpVal& hp_val_init_struct = optz_opts.hp_val_init_struct;
    const HpVal default_hp_val_struct;

    return !hp_val_init_struct.hp_gamma_vec.is_empty() || !hp_val_init_struct.hp_kern_extra_vec.is_empty()
            || hp_val_init_struct.hp_sig2_k != default_hp_val_struct.hp_sig2_k
            || hp_val_init_struct.hp_sig2_f_val != default_hp_val_struct.hp_sig2_f_val
            || hp_val_init_struct.hp_sig2_f_grad != default_hp_val_struct.hp_sig2_f_grad;
}

// Checks OptzOptions::hp_val_init_struct: the kernel blocks at full length (check_hp_val), and a positive value for
// each variance the fit searches, since the search runs in log space.
inline void check_hp_val_init(const HpVal& hp_val_init_struct, const HpOptzLayout& hp_optz_layout, const char* caller) {
    check_hp_val(
            hp_val_init_struct,
            hp_optz_layout.n_dim,
            hp_optz_layout.n_hp_kern_extra,
            caller,
            /*field_prefix=*/"OptzOptions::hp_val_init_struct.");
    const char* hint = "Set every hyperparameter the fit searches.";
    if (hp_optz_layout.is_searched(HpBlock::Sig2K))
        check_finite_positive_val(
                hp_val_init_struct.hp_sig2_k, "OptzOptions::hp_val_init_struct.hp_sig2_k", caller, hint);
    if (hp_optz_layout.is_searched(HpBlock::Sig2FVal))
        check_finite_positive_val(
                hp_val_init_struct.hp_sig2_f_val, "OptzOptions::hp_val_init_struct.hp_sig2_f_val", caller, hint);
    if (hp_optz_layout.is_searched(HpBlock::Sig2FGrad))
        check_finite_positive_val(
                hp_val_init_struct.hp_sig2_f_grad, "OptzOptions::hp_val_init_struct.hp_sig2_f_grad", caller, hint);
}

// Both ends of one bound pair. Positive because the search runs in log space, and ordered because an empty interval
// has no feasible point.
//
// Above 0 rather than POSITIVE_MIN: a bound scaled by a small variance scale may sit below it, and the region
// raises it to POSITIVE_MIN.
inline void check_bound_pair_val(
        const double lb,
        const double ub,
        const char* lb_field_name,
        const char* ub_field_name,
        const char* caller,
        const char* hint = nullptr) {
    check_finite_above_val(lb, 0.0, lb_field_name, caller);
    check_finite_above_val(ub, 0.0, ub_field_name, caller);
    if (!(ub > lb))
        throw ErrorInvalidInput(with_hint(
                error_prefix(caller, ub_field_name) + " of " + to_val_string(ub) + " must exceed " + lb_field_name
                        + " of " + to_val_string(lb) + ".",
                hint));
}

// One block bound: a single entry to broadcast, or one per component. Length and positivity are all one corner can
// be judged on -- ordering needs both corners, so it waits for the resolved region.
inline void check_hp_bound_vec(
        const arma::vec& bound_vec, const int n_hp_in_block, const char* field_name, const char* caller) {
    if (bound_vec.n_elem != 1 && static_cast<int>(bound_vec.n_elem) != n_hp_in_block)
        throw ErrorInvalidInput(
                error_prefix(caller, field_name) + " has " + std::to_string(bound_vec.n_elem)
                + " entries; give 1 to broadcast over the block, or " + std::to_string(n_hp_in_block)
                + ", one per component.");
    check_all_positive_vals(bound_vec, field_name, caller, "The search runs in log space.");
}

// x_spread_method and x_scale_vec. Also called where the spread is computed (XSpread.hpp), which runs before
// check_optz_options.
inline void check_x_spread_options(const OptzOptions& optz_opts, const int n_dim, const char* caller) {
    check_enum_val(optz_opts.x_spread_method, "XSpreadMethod", "OptzOptions::x_spread_method", caller);
    if (optz_opts.x_scale_vec.is_empty()) return;
    check_hp_bound_vec(optz_opts.x_scale_vec, n_dim, "OptzOptions::x_scale_vec", caller);
    check_all_finite_vals(optz_opts.x_scale_vec, "OptzOptions::x_scale_vec", caller);
}

// One pass over every option this fit will consume, the layout being what says which those are. A parameter the
// layout leaves out is not searched at all, so its settings are ignored rather than validated.
inline void check_optz_options(const OptzOptions& optz_opts, const HpOptzLayout& hp_optz_layout, const char* caller) {
    // The model the fit runs against, and hp_sig2_k_fixed unless it is negative, which leaves hp_sig2_k free.
    check_model_options(optz_opts.model_options, caller);
    if (!(optz_opts.hp_sig2_k_fixed < 0.0))
        check_finite_positive_val(
                optz_opts.hp_sig2_k_fixed,
                "OptzOptions::hp_sig2_k_fixed",
                caller,
                "Give a positive value to fix hp_sig2_k, or a negative one to fit it.");
    check_hp_fixed_vec(optz_opts.hp_gamma_fixed_vec, hp_optz_layout.n_dim, "OptzOptions::hp_gamma_fixed_vec", caller);
    check_hp_fixed_vec(
            optz_opts.hp_kern_extra_fixed_vec,
            hp_optz_layout.n_hp_kern_extra,
            "OptzOptions::hp_kern_extra_fixed_vec",
            caller);
    // Every hp_gamma component fixed is the only way to search nothing, since hp_gamma is otherwise always searched.
    if (hp_optz_layout.n_hp_optz() == 0)
        throw ErrorInvalidInput(
                error_prefix(caller, "OptzOptions::hp_gamma_fixed_vec")
                + " fixes every hp_gamma component, and with the other fixed options and the data's noise that "
                + "leaves no hyperparameter to search. Evaluate the model at these hyperparameters with eval_mll or "
                + "make_posterior instead, or leave a component free.");

    // The starts. Each count is checked even when its flag is off, so a bad value cannot surface later. The three
    // pairs below conflict.
    check_positive_count(optz_opts.n_ind_optz, "OptzOptions::n_ind_optz", caller);
    check_positive_count(optz_opts.max_parallel_ind_optz, "OptzOptions::max_parallel_ind_optz", caller);
    if (optz_opts.n_sampled_start_candidate < 0)
        throw ErrorInvalidInput(
                error_prefix(caller, "OptzOptions::n_sampled_start_candidate") + " is "
                + std::to_string(optz_opts.n_sampled_start_candidate)
                + "; give 0 to start from one point, or a positive count of start candidates to sample and score.");
    if (optz_opts.n_sampled_start_candidate > 0 && optz_opts.use_multistart)
        throw ErrorInvalidInput(
                error_prefix(caller, "OptzOptions::n_sampled_start_candidate")
                + " picks the start of a single optimization from sampled candidates, but use_multistart is true. Use one or the other: set "
                + "n_sampled_start_candidate = 0, or use_multistart = false.");
    if (optz_opts.n_sampled_start_candidate > 0 && !optz_opts.use_bounds)
        throw ErrorInvalidInput(
                error_prefix(caller, "OptzOptions::n_sampled_start_candidate")
                + " samples inside the bounds, but use_bounds is false so they are not enforced. Set use_bounds = "
                + "true, or n_sampled_start_candidate = 0 to start from one point.");
    if (optz_opts.use_multistart && !optz_opts.use_bounds)
        throw ErrorInvalidInput(
                error_prefix(caller, "OptzOptions::use_multistart")
                + " samples inside the bounds, but use_bounds is false so they are not enforced. Set use_bounds = "
                + "true, or use_multistart = false to run a single optimization.");

    // The local solve: which algorithm, and when it stops.
    check_enum_val(
            optz_opts.numerical_optz_algorithm,
            "NumericalOptzAlgorithm",
            "OptzOptions::numerical_optz_algorithm",
            caller);
    check_finite_positive_val(optz_opts.rel_step_tol, "OptzOptions::rel_step_tol", caller);
    check_x_spread_options(optz_opts, hp_optz_layout.n_dim, caller);
    check_finite_positive_val(optz_opts.rel_obj_tol, "OptzOptions::rel_obj_tol", caller);
    check_positive_count(optz_opts.max_evals, "OptzOptions::max_evals", caller);

    // Each block bound on its own. Their ordering waits for the resolved region, since a lower corner given as one
    // broadcast entry and an upper corner given per component cannot be compared in this form.
    // A block's bounds and start are not read when every component is fixed, so they are not checked either.
    const bool is_hp_gamma_searched = hp_optz_layout.is_searched(HpBlock::Gamma);
    const bool is_hp_kern_extra_searched = hp_optz_layout.is_searched(HpBlock::KernExtra);
    if (is_hp_gamma_searched) {
        check_hp_bound_vec(optz_opts.hp_gamma_lb_vec, hp_optz_layout.n_dim, "OptzOptions::hp_gamma_lb_vec", caller);
        check_hp_bound_vec(optz_opts.hp_gamma_ub_vec, hp_optz_layout.n_dim, "OptzOptions::hp_gamma_ub_vec", caller);
    }
    if (is_hp_kern_extra_searched) {
        check_hp_bound_vec(
                optz_opts.hp_kern_extra_lb_vec,
                hp_optz_layout.n_hp_kern_extra,
                "OptzOptions::hp_kern_extra_lb_vec",
                caller);
        check_hp_bound_vec(
                optz_opts.hp_kern_extra_ub_vec,
                hp_optz_layout.n_hp_kern_extra,
                "OptzOptions::hp_kern_extra_ub_vec",
                caller);
    }
    // The layout alone says which variances are searched, so nothing here can disagree with it.
    if (hp_optz_layout.is_searched(HpBlock::Sig2K))
        check_bound_pair_val(
                optz_opts.hp_sig2_k_lb,
                optz_opts.hp_sig2_k_ub,
                "OptzOptions::hp_sig2_k_lb",
                "OptzOptions::hp_sig2_k_ub",
                caller);
    if (hp_optz_layout.is_searched(HpBlock::Sig2FVal))
        check_bound_pair_val(
                optz_opts.hp_sig2_f_val_lb,
                optz_opts.hp_sig2_f_val_ub,
                "OptzOptions::hp_sig2_f_val_lb",
                "OptzOptions::hp_sig2_f_val_ub",
                caller);
    if (hp_optz_layout.is_searched(HpBlock::Sig2FGrad))
        check_bound_pair_val(
                optz_opts.hp_sig2_f_grad_lb,
                optz_opts.hp_sig2_f_grad_ub,
                "OptzOptions::hp_sig2_f_grad_lb",
                "OptzOptions::hp_sig2_f_grad_ub",
                caller);

    // The starting values, each read only where its own parameter is searched.
    if (hp_optz_layout.is_searched(HpBlock::Sig2K))
        check_finite_positive_val(optz_opts.hp_sig2_k_init, "OptzOptions::hp_sig2_k_init", caller);
    if (hp_optz_layout.is_searched(HpBlock::Sig2FVal))
        check_finite_positive_val(optz_opts.hp_sig2_f_val_init, "OptzOptions::hp_sig2_f_val_init", caller);
    if (hp_optz_layout.is_searched(HpBlock::Sig2FGrad))
        check_finite_positive_val(optz_opts.hp_sig2_f_grad_init, "OptzOptions::hp_sig2_f_grad_init", caller);
    if (is_hp_kern_extra_searched)
        check_finite_positive_val(optz_opts.hp_kern_extra_init, "OptzOptions::hp_kern_extra_init", caller);
    if (is_hp_val_init_set(optz_opts)) check_hp_val_init(optz_opts.hp_val_init_struct, hp_optz_layout, caller);

    // Every set prior is checked, searched or not, since MllOptzResult carries and checks all of them.
    check_hp_prior(optz_opts.hp_gamma_prior, "OptzOptions::hp_gamma_prior", caller);
    check_hp_prior(optz_opts.hp_sig2_k_prior, "OptzOptions::hp_sig2_k_prior", caller);
    check_hp_prior(optz_opts.hp_sig2_f_val_prior, "OptzOptions::hp_sig2_f_val_prior", caller);
    if (hp_optz_layout.is_noise_free() && !hp_optz_layout.is_hp_sig2_k_fixed
        && is_hp_prior_set(optz_opts.hp_sig2_k_prior))
        throw ErrorInvalidInput(
                error_prefix(caller, "OptzOptions::hp_sig2_k_prior")
                + " is set, but the data is noise-free, so the fit solves hp_sig2_k in closed form, which ignores a "
                + "prior. Remove the prior.");
}

}  // namespace detail

}  // namespace gpflash
