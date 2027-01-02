/**
 * OptzOptions.hpp -- every tunable of the hyperparameter fit, in one place.
 */
#pragma once

#include <armadillo>  // arma::vec, the fields of HpBlockOptions
#include <string>     // std::to_string, in the messages below
#include <vector>     // std::vector, the components idx_fixed_vec has listed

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
    Auto,             // StdDev, or None once the options give a number in length units (resolve_x_spread_method)
    None,             // hp_gamma searched in the inputs' own units
    StdDev,           // the standard deviation: one outlier can move it without bound
    PercentileRange,  // from the 5th to 95th percentile range: ignores up to 5% of the points at each end
    Mad,              // from the median absolute deviation: ignores up to half the points, 0 once half are tied
    End,              // one past the last, so the range check below needs no per-value maintenance
};

// When a local solve stops, and which algorithm drives it: generic concepts the backend translates, so this struct
// names no optimizer.
struct LocalOptzOptions {
    NumericalOptzAlgorithm algorithm = NumericalOptzAlgorithm::Sqp;  // optimization/README.md compares them
    double rel_step_tol = 1e-8;  // stop when the step shrinks below this fraction of ||x||
    double rel_obj_tol = 1e-10;  // stop when the objective improves by less than this fraction of |f|
    int max_evals = 500;         // cap on MLL evaluations per local solve (a safety net)
};

// How the fit treats one block of hyperparameters, such as hp_gamma. Each vector has one entry per component of the
// block, or a single one for all of them, which can be assigned as a number. A variance is a block of one component.
// For a sum of products of kernels (ModelOptions::kernel_spec), the components follow the order of HpVal: term by term,
// kernel by kernel, and for hp_gamma one entry per input that the kernel reads.
struct HpBlockOptions {
    HpBlockOptions(
            const arma::vec& default_lb_vec, const arma::vec& default_ub_vec, const arma::vec& default_init_val_vec)
            : lb_vec(default_lb_vec), ub_vec(default_ub_vec), init_val_vec(default_init_val_vec) {}

    // The absolute values, > 0, that the fixed components are held at instead of being searched. Empty, the default,
    // fixes none. The bounds, start and prior do not affect a fixed component.
    arma::vec fixed_val_vec;

    // Which components are fixed, counted from 0, in the order of fixed_val_vec: idx_fixed_vec = {2} with
    // fixed_val_vec = {0.5} fixes the third alone, at 0.5. Empty, the default: fixed_val_vec fixes all of them.
    arma::uvec idx_fixed_vec;

    // The bounds and the default start, > 0, in the units OptzOptions gives for the block.
    arma::vec lb_vec;
    arma::vec ub_vec;
    arma::vec init_val_vec;

    // The same prior on each component, in absolute units. With one set, the fit maximizes the MLL plus the log prior
    // (HpPrior.hpp). One on a block the fit does not search is checked but not read.
    HpPrior prior;
};

// The fit searches every hyperparameter except:
//   the noise variances, unless TrainingData::sig2_f_val or sig2_f_grad is NoiseSpec::estimated()
//   hp_sig2_k, when noise-free data gives it in closed form
//   the components that HpBlockOptions::fixed_val_vec fixes
// Something must remain to fit.
struct OptzOptions {
    // Which model to fit: the same struct eval_mll and make_posterior take, so one object flows from fit to
    // evaluation to posterior.
    ModelOptions model_options;

    // ── The hyperparameters ──────────────────────────────────────────────────
    // {lb_vec, ub_vec, init_val_vec} below. The search is over their logarithms.

    // The inverse length scales, one per input a kernel reads. An empty init_val_vec starts at 1 / stddev(X_d), or
    // where the kernel asks to. A single entry is still spread out over the repeated kernels of a sum, which could not
    // be told apart from equal starts. Its prior is length_scale_prior.
    HpBlockOptions hp_gamma{{1e-3}, {1e3}, {}};
    // On the length scales 1 / hp_gamma (the period, for Periodic), and so not hp_gamma.prior, which is refused.
    HpPrior length_scale_prior;

    HpBlockOptions hp_kern_extra{{1e-2}, {1e2}, {1.0}};   // the kernel's extras, n_hp_kern_extra components
    HpBlockOptions hp_kern_weight{{1e-3}, {1e3}, {1.0}};  // the term weights after the first, whose weight is 1

    // The variances. lb_vec, ub_vec and init_val_vec are multiples of a scale from the data: the variance of
    // f_val_train about the mean model's least-squares fit or, for hp_sig2_f_grad, the mean square of the gradient
    // data. Clear the flag to read them as absolute variances.
    //
    // The noise variances are searched only when they are estimated, and refuse fixed_val_vec: known noise is given in
    // TrainingData. A prior on hp_sig2_k is refused where noise-free data gives hp_sig2_k in closed form.
    bool scale_variance_bounds_by_residual_var = true;
    HpBlockOptions hp_sig2_k{{1e-4}, {1e4}, {1.0}};
    HpBlockOptions hp_sig2_f_val{{1e-8}, {1e1}, {1e-2}};
    HpBlockOptions hp_sig2_f_grad{{1e-8}, {1e1}, {1e-2}};

    // Whether the search keeps within lb_vec and ub_vec. A multistart fit draws its starts from them, so it is refused
    // without them.
    bool use_bounds = true;

    // Searches hp_gamma relative to each input's spread s_d: its bounds and init_val_vec are then multiples of 1 / s_d,
    // its default start is 1 / s_d, and length_scale_prior is on the length scale in units of s_d. Every result stays
    // in the inputs' units. A spread of 0 falls back to the standard deviation, then to 1. x_scale_vec gives s_d
    // itself, one positive entry per input or one for all, in place of a method. Auto leaves what you set for hp_gamma
    // or length_scale_prior in the inputs' units.
    XSpreadMethod x_spread_method = XSpreadMethod::Auto;
    arma::vec x_scale_vec;

    // ── The optimizations ────────────────────────────────────────────────────

    // The number of solves, >= 1, the best kept. The first starts from hp_val_init_struct if set, otherwise the default
    // start: each block's init_val_vec. The rest, a multistart fit, start from Latin-hypercube samples.
    int n_ind_optz = 1;
    unsigned hypercube_sampling_seed = 5;  // fixed, so a multistart fit or the start candidates are deterministic

    // Where the first optimization starts, such as a previous fit's hyperparameters; unset by default. Give
    // hp_gamma_vec, hp_kern_extra_vec and hp_kern_weight_vec in full and each variance the fit searches, in absolute
    // units; entries the fit does not search are ignored. Clamped into the bounds when use_bounds is set.
    HpVal hp_val_init_struct;

    // > 0 starts the one solve from the lowest objective among hp_val_init_struct if set, the default start, which
    // samples alone may miss on a flat MLL, and this many Latin-hypercube samples from the sampling box. The scoring
    // counts in the reported evaluations, not against max_evals. Refused with n_ind_optz > 1 or without use_bounds.
    int n_sampled_start_candidate = 0;

    // Independent optimizations: nothing couples them until their results are combined, so the processes of the
    // ParallelContext the fit is given run them at once, at most max_parallel_ind_optz of them. It does not cap memory:
    // every process allocates its own n_row by n_row factor buffer at setup, whether it optimizes or not.
    int max_parallel_ind_optz = 5;

    // How many of its optimizations each process runs at once, >= 1, on one thread each; at most as many as there are
    // threads. 1, the default, runs them one after another, each on every thread, in the least memory: each further one
    // takes its own n_row by n_row factor buffer. optimization/README.md says when more is faster.
    int n_ind_optz_at_once = 1;

    LocalOptzOptions local_optz;  // each solve's algorithm and stopping criteria
};

namespace detail {

// The options of one block.
inline const HpBlockOptions& select_hp_block_options(const OptzOptions& optz_opts, const HpBlock hp_block) {
    switch (hp_block) {
        case HpBlock::Gamma:
            return optz_opts.hp_gamma;
        case HpBlock::KernExtra:
            return optz_opts.hp_kern_extra;
        case HpBlock::Sig2K:
            return optz_opts.hp_sig2_k;
        case HpBlock::Sig2FVal:
            return optz_opts.hp_sig2_f_val;
        case HpBlock::Sig2FGrad:
            return optz_opts.hp_sig2_f_grad;
        case HpBlock::KernWeight:
            return optz_opts.hp_kern_weight;
        case HpBlock::End:
            break;
    }
    throw ErrorInvalidInput("gpflash::select_hp_block_options: HpBlock::End is not a block.");
}

// A field of a block's options, for messages: "OptzOptions::hp_gamma.lb_vec".
inline std::string to_hp_block_field_name(const HpBlock hp_block, const char* field_name) {
    return std::string("OptzOptions::") + to_hp_block_name(hp_block) + "." + field_name;
}

// Whether OptzOptions::hp_sig2_k.fixed_val_vec fixes hp_sig2_k. Read before it is checked, so it may have any length.
inline bool is_hp_sig2_k_fixed(const OptzOptions& optz_opts) { return !optz_opts.hp_sig2_k.fixed_val_vec.is_empty(); }

// One entry per component of the block, from one per component or a single one, which broadcasts.
inline arma::vec calc_hp_broadcast_vec(const arma::vec& hp_option_vec, const int n_hp_in_block) {
    if (static_cast<int>(hp_option_vec.n_elem) == n_hp_in_block) return hp_option_vec;

    return arma::vec(static_cast<arma::uword>(n_hp_in_block)).fill(hp_option_vec(0));
}

// Checks HpBlockOptions::fixed_val_vec and idx_fixed_vec, whose comments give what each may hold. Not read for a model
// without the block.
inline void check_hp_fixed(
        const HpBlockOptions& hp_block_opts, const int n_hp_in_block, const HpBlock hp_block, const char* caller) {
    if (n_hp_in_block == 0) return;
    const arma::uvec& idx_fixed_vec = hp_block_opts.idx_fixed_vec;
    const arma::vec& fixed_val_vec = hp_block_opts.fixed_val_vec;
    const std::string fixed_val_field_name = to_hp_block_field_name(hp_block, "fixed_val_vec");
    const std::string idx_fixed_field_name = to_hp_block_field_name(hp_block, "idx_fixed_vec");

    if (fixed_val_vec.is_empty()) {
        if (idx_fixed_vec.is_empty()) return;
        throw ErrorInvalidInput(
                error_prefix(caller, idx_fixed_field_name.c_str()) + " is set, but " + fixed_val_field_name
                + ", the values to fix those components at, is empty.");
    }
    std::vector<bool> is_fixed_vec(static_cast<std::size_t>(n_hp_in_block), false);
    for (const arma::uword i_hp : idx_fixed_vec) {
        if (i_hp >= static_cast<arma::uword>(n_hp_in_block))
            throw ErrorInvalidInput(
                    error_prefix(caller, idx_fixed_field_name.c_str()) + " holds " + std::to_string(i_hp)
                    + ", but the block has " + std::to_string(n_hp_in_block) + " component(s), counted from 0.");
        if (is_fixed_vec[i_hp])
            throw ErrorInvalidInput(
                    error_prefix(caller, idx_fixed_field_name.c_str()) + " holds " + std::to_string(i_hp)
                    + " more than once.");
        is_fixed_vec[i_hp] = true;
    }

    int n_hp_fixed = n_hp_in_block;
    std::string n_hp_fixed_meaning = "one per component";
    if (!idx_fixed_vec.is_empty()) {
        n_hp_fixed = static_cast<int>(idx_fixed_vec.n_elem);
        n_hp_fixed_meaning = "one per entry of idx_fixed_vec";
    }
    if (fixed_val_vec.n_elem != 1 && static_cast<int>(fixed_val_vec.n_elem) != n_hp_fixed)
        throw ErrorInvalidInput(
                error_prefix(caller, fixed_val_field_name.c_str()) + " has " + std::to_string(fixed_val_vec.n_elem)
                + " entries; give none to fix nothing, 1 for one value throughout, or " + std::to_string(n_hp_fixed)
                + ", " + n_hp_fixed_meaning + ".");
    for (const double fixed_val : fixed_val_vec)
        check_finite_positive_val(
                fixed_val,
                fixed_val_field_name.c_str(),
                caller,
                "To fix only some components, list them in idx_fixed_vec.");
}

// A block's fixed values as HpOptzLayout holds them, checked: one entry per component, -1 where it is searched. Empty
// when none are fixed.
inline arma::vec calc_hp_fixed_block_vec(
        const OptzOptions& optz_opts, const HpBlock hp_block, const int n_hp_in_block, const char* caller) {
    const HpBlockOptions& hp_block_opts = select_hp_block_options(optz_opts, hp_block);
    check_hp_fixed(hp_block_opts, n_hp_in_block, hp_block, caller);
    if (hp_block_opts.fixed_val_vec.is_empty() || n_hp_in_block == 0) return arma::vec();
    if (hp_block_opts.idx_fixed_vec.is_empty())
        return calc_hp_broadcast_vec(hp_block_opts.fixed_val_vec, n_hp_in_block);

    const int n_hp_fixed = static_cast<int>(hp_block_opts.idx_fixed_vec.n_elem);
    arma::vec hp_fixed_block_vec(static_cast<arma::uword>(n_hp_in_block));
    hp_fixed_block_vec.fill(-1.0);
    hp_fixed_block_vec.elem(hp_block_opts.idx_fixed_vec) =
            calc_hp_broadcast_vec(hp_block_opts.fixed_val_vec, n_hp_fixed);

    return hp_fixed_block_vec;
}

// The priors indexed by HpBlock, with length_scale_prior as hp_gamma's.
inline HpPriorByBlock to_hp_prior_by_block(const OptzOptions& optz_opts) {
    HpPriorByBlock hp_prior_by_block;
    for (const HpBlock hp_block : all_hp_blocks())
        hp_prior_by_block[static_cast<int>(hp_block)] = select_hp_block_options(optz_opts, hp_block).prior;
    hp_prior_by_block[static_cast<int>(HpBlock::Gamma)] = optz_opts.length_scale_prior;

    return hp_prior_by_block;
}

// Whether OptzOptions::hp_val_init_struct is set: any field differs from a default HpVal's.
inline bool is_hp_val_init_set(const OptzOptions& optz_opts) {
    const HpVal& hp_val_init_struct = optz_opts.hp_val_init_struct;
    const HpVal default_hp_val_struct;

    return !hp_val_init_struct.hp_gamma_vec.is_empty() || !hp_val_init_struct.hp_kern_extra_vec.is_empty()
            || !hp_val_init_struct.hp_kern_weight_vec.is_empty()
            || hp_val_init_struct.hp_sig2_k != default_hp_val_struct.hp_sig2_k
            || hp_val_init_struct.hp_sig2_f_val != default_hp_val_struct.hp_sig2_f_val
            || hp_val_init_struct.hp_sig2_f_grad != default_hp_val_struct.hp_sig2_f_grad;
}

// Checks OptzOptions::hp_val_init_struct: the kernel blocks at full length (check_hp_val), and a positive value for
// each variance the fit searches, since the search runs in log space.
inline void check_hp_val_init(const HpVal& hp_val_init_struct, const HpOptzLayout& hp_optz_layout, const char* caller) {
    check_hp_val(
            hp_val_init_struct,
            hp_optz_layout.kern_hp_count,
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

// Checks one vector a block is searched with, such as HpBlockOptions::lb_vec: one entry, or one per component, each
// finite and > 0. One below POSITIVE_MIN passes, as build_optz_region raises it.
inline void check_hp_option_vec(
        const arma::vec& hp_option_vec, const int n_hp_in_block, const char* field_name, const char* caller) {
    if (hp_option_vec.n_elem != 1 && static_cast<int>(hp_option_vec.n_elem) != n_hp_in_block)
        throw ErrorInvalidInput(
                error_prefix(caller, field_name) + " has " + std::to_string(hp_option_vec.n_elem)
                + " entries; give 1 to broadcast over the block, or " + std::to_string(n_hp_in_block)
                + ", one per component.");
    check_all_positive_vals(hp_option_vec, field_name, caller, "The search runs in log space.");
    check_all_finite_vals(hp_option_vec, field_name, caller);
}

// One block's options. An unsearched block's bounds and start are ignored rather than checked.
inline void check_hp_block_options(
        const HpBlockOptions& hp_block_opts,
        const HpBlock hp_block,
        const HpOptzLayout& hp_optz_layout,
        const char* caller) {
    const int n_hp_in_block = hp_optz_layout.n_hp_in_block(hp_block);

    // The two fields that another option replaces.
    if ((hp_block == HpBlock::Sig2FVal || hp_block == HpBlock::Sig2FGrad)
        && (!hp_block_opts.fixed_val_vec.is_empty() || !hp_block_opts.idx_fixed_vec.is_empty()))
        throw ErrorInvalidInput(
                error_prefix(caller, to_hp_block_field_name(hp_block, "fixed_val_vec").c_str())
                + " and idx_fixed_vec must be empty: give a known noise variance in TrainingData instead.");
    if (hp_block == HpBlock::Gamma && is_hp_prior_set(hp_block_opts.prior))
        throw ErrorInvalidInput(
                error_prefix(caller, "OptzOptions::hp_gamma.prior")
                + " must be unset: the prior is on the length scales 1 / hp_gamma. Set OptzOptions::length_scale_prior "
                  "instead.");
    check_hp_fixed(hp_block_opts, n_hp_in_block, hp_block, caller);
    // Every set prior is checked, searched or not, since MllOptzResult carries and checks all of them.
    check_hp_prior(hp_block_opts.prior, to_hp_block_field_name(hp_block, "prior").c_str(), caller);
    if (!hp_optz_layout.is_searched(hp_block)) return;

    const std::string lb_field_name = to_hp_block_field_name(hp_block, "lb_vec");
    const std::string ub_field_name = to_hp_block_field_name(hp_block, "ub_vec");
    check_hp_option_vec(hp_block_opts.lb_vec, n_hp_in_block, lb_field_name.c_str(), caller);
    check_hp_option_vec(hp_block_opts.ub_vec, n_hp_in_block, ub_field_name.c_str(), caller);
    const arma::vec lb_block_vec = calc_hp_broadcast_vec(hp_block_opts.lb_vec, n_hp_in_block);
    const arma::vec ub_block_vec = calc_hp_broadcast_vec(hp_block_opts.ub_vec, n_hp_in_block);
    for (int i_hp = 0; i_hp < n_hp_in_block; ++i_hp)
        if (!(ub_block_vec(i_hp) > lb_block_vec(i_hp)))
            throw ErrorInvalidInput(
                    error_prefix(caller, ub_field_name.c_str()) + " of " + to_val_string(ub_block_vec(i_hp))
                    + " must exceed " + lb_field_name + " of " + to_val_string(lb_block_vec(i_hp)) + ", for component "
                    + std::to_string(i_hp) + " of the block.");
    // hp_gamma alone has a start without an init_val_vec: the data's.
    if (hp_block != HpBlock::Gamma || !hp_block_opts.init_val_vec.is_empty())
        check_hp_option_vec(
                hp_block_opts.init_val_vec,
                n_hp_in_block,
                to_hp_block_field_name(hp_block, "init_val_vec").c_str(),
                caller);
}

// The method that XSpreadMethod::Auto stands for: StdDev while hp_gamma's bounds and start and length_scale_prior are
// their defaults, else None, so a number given in the inputs' units keeps its meaning. Any other method is itself.
inline XSpreadMethod resolve_x_spread_method(const OptzOptions& optz_opts) {
    if (optz_opts.x_spread_method != XSpreadMethod::Auto) return optz_opts.x_spread_method;
    const HpBlockOptions hp_gamma_default = OptzOptions().hp_gamma;
    const auto is_equal = [](const arma::vec& val_vec, const arma::vec& default_vec) {
        return val_vec.n_elem == default_vec.n_elem && arma::all(val_vec == default_vec);
    };
    const bool is_default = optz_opts.use_bounds && is_equal(optz_opts.hp_gamma.lb_vec, hp_gamma_default.lb_vec)
            && is_equal(optz_opts.hp_gamma.ub_vec, hp_gamma_default.ub_vec)
            && optz_opts.hp_gamma.init_val_vec.is_empty() && !is_hp_prior_set(optz_opts.length_scale_prior);
    return is_default ? XSpreadMethod::StdDev : XSpreadMethod::None;
}

// x_spread_method and x_scale_vec. Also called where the spread is computed (XSpread.hpp), which runs before
// check_optz_options.
inline void check_x_spread_options(const OptzOptions& optz_opts, const int n_dim, const char* caller) {
    check_enum_val(optz_opts.x_spread_method, "XSpreadMethod", "OptzOptions::x_spread_method", caller);
    if (optz_opts.x_scale_vec.is_empty()) return;
    if (optz_opts.x_spread_method != XSpreadMethod::Auto && optz_opts.x_spread_method != XSpreadMethod::None)
        throw ErrorInvalidInput(
                error_prefix(caller, "OptzOptions::x_scale_vec")
                + " gives the spread of the inputs, and x_spread_method computes it from the data. Set one of the "
                  "two.");
    check_hp_option_vec(optz_opts.x_scale_vec, n_dim, "OptzOptions::x_scale_vec", caller);
}

// Every option this fit reads, the layout saying which blocks are searched.
inline void check_optz_options(const OptzOptions& optz_opts, const HpOptzLayout& hp_optz_layout, const char* caller) {
    check_model_options(optz_opts.model_options, caller);

    // The hyperparameters.
    for (const HpBlock hp_block : all_hp_blocks()) {
        check_hp_block_options(select_hp_block_options(optz_opts, hp_block), hp_block, hp_optz_layout, caller);
    }
    check_hp_prior(optz_opts.length_scale_prior, "OptzOptions::length_scale_prior", caller);
    if (hp_optz_layout.is_noise_free() && !hp_optz_layout.is_hp_sig2_k_fixed
        && is_hp_prior_set(optz_opts.hp_sig2_k.prior))
        throw ErrorInvalidInput(
                error_prefix(caller, "OptzOptions::hp_sig2_k.prior")
                + " is set, but the data is noise-free, so the fit solves hp_sig2_k in closed form, which ignores a "
                + "prior. Remove the prior.");
    // Searching nothing takes every hp_gamma component fixed, since hp_gamma is otherwise always searched.
    if (hp_optz_layout.n_hp_optz() == 0)
        throw ErrorInvalidInput(
                error_prefix(caller, "OptzOptions::hp_gamma.fixed_val_vec")
                + " fixes every hp_gamma component, and with the other fixed options and the data's noise that "
                + "leaves no hyperparameter to search. Evaluate the model at these hyperparameters with eval_mll or "
                + "make_posterior instead, or leave a component free.");
    if (is_hp_val_init_set(optz_opts)) check_hp_val_init(optz_opts.hp_val_init_struct, hp_optz_layout, caller);

    // The starts. Each count is checked even when its flag is off, so a bad value cannot surface later. The three
    // pairs below conflict.
    check_positive_count(optz_opts.n_ind_optz, "OptzOptions::n_ind_optz", caller);
    check_positive_count(optz_opts.max_parallel_ind_optz, "OptzOptions::max_parallel_ind_optz", caller);
    check_positive_count(optz_opts.n_ind_optz_at_once, "OptzOptions::n_ind_optz_at_once", caller);
    if (optz_opts.n_sampled_start_candidate < 0)
        throw ErrorInvalidInput(
                error_prefix(caller, "OptzOptions::n_sampled_start_candidate") + " is "
                + std::to_string(optz_opts.n_sampled_start_candidate)
                + "; give 0 to start from one point, or a positive count of start candidates to sample and score.");
    if (optz_opts.n_sampled_start_candidate > 0 && optz_opts.n_ind_optz > 1)
        throw ErrorInvalidInput(
                error_prefix(caller, "OptzOptions::n_sampled_start_candidate")
                + " picks the start of a single optimization from sampled candidates, but n_ind_optz is above 1. Use one or the other: set "
                + "n_sampled_start_candidate = 0, or n_ind_optz = 1.");
    if (optz_opts.n_sampled_start_candidate > 0 && !optz_opts.use_bounds)
        throw ErrorInvalidInput(
                error_prefix(caller, "OptzOptions::n_sampled_start_candidate")
                + " samples inside the bounds, but use_bounds is false so they are not enforced. Set use_bounds = "
                + "true, or n_sampled_start_candidate = 0 to start from one point.");
    if (optz_opts.n_ind_optz > 1 && !optz_opts.use_bounds)
        throw ErrorInvalidInput(
                error_prefix(caller, "OptzOptions::n_ind_optz")
                + " above 1 samples starts inside the bounds, but use_bounds is false so they are not enforced. Set use_bounds = "
                + "true, or n_ind_optz = 1.");

    // The local solve: which algorithm, and when it stops.
    const LocalOptzOptions& local_optz_opts = optz_opts.local_optz;
    check_enum_val(local_optz_opts.algorithm, "NumericalOptzAlgorithm", "OptzOptions::local_optz.algorithm", caller);
    check_finite_positive_val(local_optz_opts.rel_step_tol, "OptzOptions::local_optz.rel_step_tol", caller);
    check_finite_positive_val(local_optz_opts.rel_obj_tol, "OptzOptions::local_optz.rel_obj_tol", caller);
    check_positive_count(local_optz_opts.max_evals, "OptzOptions::local_optz.max_evals", caller);
}

}  // namespace detail

}  // namespace gpflash
