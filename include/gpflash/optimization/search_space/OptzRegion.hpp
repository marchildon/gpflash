/**
 * OptzRegion.hpp -- where the search looks, in log space: the constraint box, the box restarts are sampled from, and
 * the start point. One entry per searched hyperparameter, in HpOptzLayout order.
 *
 * build_optz_region resolves everything in natural space from OptzOptions and the kernel's OptzSeeding, then takes
 * the logarithm. An infinite constraint bound means "no bound" (use_bounds = false). With a spread of the inputs
 * (XSpread.hpp), hp_gamma's bounds and start are read relative to it, and the region records it with the unit each
 * entry is searched in; everything else here stays in natural log space.
 */
#pragma once

#include <algorithm>  // std::max
#include <armadillo>  // arma::vec, arma::stddev, arma::log
#include <limits>     // std::numeric_limits, the infinities an unconstrained fit resolves to
#include <string>     // std::string

#include "gpflash/core/Errors.hpp"                             // check_vec_len, check_all_finite_vals, is_finite_val
#include "gpflash/inputs/TrainingData.hpp"                     // TrainingData
#include "gpflash/kernels/OptzSeeding.hpp"                     // OptzSeeding, check_optz_seeding
#include "gpflash/optimization/search_space/HpOptzLayout.hpp"  // HpOptzLayout, to_hp_optz_vec
#include "gpflash/optimization/search_space/OptzOptions.hpp"   // OptzOptions
#include "gpflash/optimization/search_space/XSpread.hpp"       // calc_ln_hp_unit_vec

namespace gpflash {

// All in log space. Public because MllOptzResult carries the region a fit was held to.
struct OptzRegion {
    arma::vec constraint_lb_vec;  // the optimizer may not leave this box; +/-inf when unconstrained
    arma::vec constraint_ub_vec;

    arma::vec sample_lb_vec;  // restart points are drawn from this box; inside the constraint box, always finite
    arma::vec sample_ub_vec;

    arma::vec start_vec;  // the first optimization's start; inside the constraint box, always finite
    // The start without hp_val_init_struct, so start_vec unless that replaced it; the start candidates include both
    // (OptzOptions::n_sampled_start_candidate). Inside the constraint box, always finite.
    arma::vec default_start_vec;

    // The spread s_d of each hp_gamma entry's input, (n_hp_gamma) (OptzOptions::x_spread_method), and the shift that
    // run_local_optz gives each searched entry: ln(s_d) for hp_gamma and 0 for the rest. Both are empty where hp_gamma
    // is searched in the inputs' units.
    arma::vec x_spread_vec;
    arma::vec ln_hp_unit_vec;
};

namespace detail {

// ── Checks ───────────────────────────────────────────────────────────────────

inline void check_ln_finite_vec(
        const arma::vec& hp_vec, const int n_hp_optz, const char* field_name, const char* caller) {
    check_vec_len(hp_vec, n_hp_optz, field_name, caller, "One entry per searched hyperparameter.");
    check_all_finite_vals(hp_vec, field_name, caller);
}

// Infinite means "no bound", so only NaN is rejected.
inline void check_ln_constraint_vec(
        const arma::vec& bound_vec, const int n_hp_optz, const char* field_name, const char* caller) {
    check_vec_len(bound_vec, n_hp_optz, field_name, caller, "One entry per searched hyperparameter.");
    if (bound_vec.has_nan()) throw ErrorInvalidInput(error_prefix(caller, field_name) + " contains NaN.");
}

// Precondition: every number traces back to OptzOptions, the data or the kernel's seeding. Widths first, since the
// loop below indexes into all six vectors.
inline void check_optz_region(const OptzRegion& optz_region, const HpOptzLayout& hp_optz_layout, const char* caller) {
    const int n_hp_optz = hp_optz_layout.n_hp_optz();
    check_ln_constraint_vec(optz_region.constraint_lb_vec, n_hp_optz, "OptzRegion::constraint_lb_vec", caller);
    check_ln_constraint_vec(optz_region.constraint_ub_vec, n_hp_optz, "OptzRegion::constraint_ub_vec", caller);
    check_ln_finite_vec(optz_region.sample_lb_vec, n_hp_optz, "OptzRegion::sample_lb_vec", caller);
    check_ln_finite_vec(optz_region.sample_ub_vec, n_hp_optz, "OptzRegion::sample_ub_vec", caller);
    check_ln_finite_vec(optz_region.start_vec, n_hp_optz, "OptzRegion::start_vec", caller);
    check_ln_finite_vec(optz_region.default_start_vec, n_hp_optz, "OptzRegion::default_start_vec", caller);
    if (!optz_region.x_spread_vec.is_empty() || !optz_region.ln_hp_unit_vec.is_empty()) {
        check_vec_len(
                optz_region.x_spread_vec, hp_optz_layout.kern_hp_count.n_hp_gamma, "OptzRegion::x_spread_vec", caller);
        check_all_positive_vals(optz_region.x_spread_vec, "OptzRegion::x_spread_vec", caller);
        check_all_finite_vals(optz_region.x_spread_vec, "OptzRegion::x_spread_vec", caller);
        check_ln_finite_vec(optz_region.ln_hp_unit_vec, n_hp_optz, "OptzRegion::ln_hp_unit_vec", caller);
    }

    // Sampling corners and start must lie inside the constraint box (closed: clamping lands on a bound).
    const char* clamp_hint =
            "Everything the region carries is clamped into it, so a value outside means a skipped "
            "clamp.";
    for (arma::uword i_hp_optz = 0; i_hp_optz < optz_region.constraint_lb_vec.n_elem; ++i_hp_optz) {
        const double constraint_lb = optz_region.constraint_lb_vec(i_hp_optz);
        const double constraint_ub = optz_region.constraint_ub_vec(i_hp_optz);
        check_finite_in_closed_range_val(
                optz_region.sample_lb_vec(i_hp_optz),
                constraint_lb,
                constraint_ub,
                "OptzRegion::sample_lb_vec",
                caller,
                clamp_hint);
        check_finite_in_closed_range_val(
                optz_region.sample_ub_vec(i_hp_optz),
                constraint_lb,
                constraint_ub,
                "OptzRegion::sample_ub_vec",
                caller,
                clamp_hint);
        check_finite_in_closed_range_val(
                optz_region.start_vec(i_hp_optz),
                constraint_lb,
                constraint_ub,
                "OptzRegion::start_vec",
                caller,
                clamp_hint);
        check_finite_in_closed_range_val(
                optz_region.default_start_vec(i_hp_optz),
                constraint_lb,
                constraint_ub,
                "OptzRegion::default_start_vec",
                caller,
                clamp_hint);
    }
}

// ── Resolving the corners in natural space ───────────────────────────────────

// The mean square of the gradient data, in its own units. No mean model is taken out: an offset in the values has no
// gradient, and this scale needs only the units.
inline double calc_f_grad_mean_sq(const TrainingData& train_data) {
    if (!has_f_grad_train(train_data)) return 0.0;
    return arma::mean(arma::vectorise(arma::square(train_data.f_grad_train_nder_ntrainwder_mat)));
}

// The variance options are multiples of a variance scale in the units of what they bound: hp_sig2_k and hp_sig2_f_val
// by what the mean model leaves in f_val_train (calc_least_squares_residual_var), and hp_sig2_f_grad by the mean square
// of the gradient data (calc_f_grad_mean_sq), since rescaling the inputs moves one and not the other.
inline double calc_variance_scale(const double train_var_scale, const OptzOptions& optz_opts) {
    if (!optz_opts.scale_variance_bounds_by_residual_var) return 1.0;
    // Nothing to scale by: use the options as absolute.
    return (train_var_scale > 0.0 && is_finite_val(train_var_scale)) ? train_var_scale : 1.0;
}

// The variance scale of each kind of data.
struct VarianceScales {
    double f_val_var_scale = 1.0;   // of hp_sig2_k and hp_sig2_f_val
    double f_grad_var_scale = 1.0;  // of hp_sig2_f_grad
};

// The unit each component of a block's bounds and init_val_vec is given in, (n_hp_in_block): 1 / s_d for hp_gamma with
// x_spread_vec, the variance scale for a variance, and 1 for the rest.
inline arma::vec calc_hp_block_unit_vec(
        const HpOptzLayout& hp_optz_layout,
        const HpBlock hp_block,
        const VarianceScales& var_scales,
        const arma::vec& x_spread_vec) {
    if (hp_block == HpBlock::Gamma && !x_spread_vec.is_empty()) return 1.0 / x_spread_vec;

    double hp_unit_val = 1.0;
    if (hp_block == HpBlock::Sig2K || hp_block == HpBlock::Sig2FVal) hp_unit_val = var_scales.f_val_var_scale;
    if (hp_block == HpBlock::Sig2FGrad) hp_unit_val = var_scales.f_grad_var_scale;

    return arma::vec(static_cast<arma::uword>(hp_optz_layout.n_hp_in_block(hp_block))).fill(hp_unit_val);
}

// Raises a variance's lower bound to POSITIVE_MIN, the smallest variance a posterior accepts. A variance whose whole
// interval lies below is refused. The floor is a little above POSITIVE_MIN, as exp(log(POSITIVE_MIN)) rounds to just
// below it.
inline void fill_variance_floor_inplace(
        const HpBlock hp_block, const double var_scale, const double ub_val, double& lb_val, const char* caller) {
    constexpr double VARIANCE_FLOOR = POSITIVE_MIN * (1.0 + 1e-12);
    if (!(ub_val > VARIANCE_FLOOR)) {
        const char* data_name = hp_block == HpBlock::Sig2FGrad ? "f_grad_train_nder_ntrainwder_mat" : "f_val_train_vec";
        throw ErrorInvalidInput(
                error_prefix(caller, to_hp_block_field_name(hp_block, "ub_vec").c_str())
                + " scaled by the data's variance " + to_val_string(var_scale) + " is " + to_val_string(ub_val)
                + ", below POSITIVE_MIN, the smallest variance GpFlash accepts. Rescale " + data_name
                + " to larger units.");
    }
    lb_val = std::max(lb_val, VARIANCE_FLOOR);
}

// hp_gamma_d = 1 / stddev(X_d); a constant dimension falls back to 1. The kernel's center is subtracted first: a
// standard deviation ignores a shift in exact arithmetic, but not the roundoff of a large one, so the start is the
// same wherever the data sits.
inline arma::vec calc_hp_gamma_start_vec(const arma::mat& X_ndim_ntrain_mat, const arma::vec& x_center_vec) {
    const int n_dim = static_cast<int>(X_ndim_ntrain_mat.n_rows);
    arma::vec hp_gamma_start_vec(n_dim);
    for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
        const double spread = arma::stddev(X_ndim_ntrain_mat.row(i_dim) - x_center_vec(i_dim));
        hp_gamma_start_vec(i_dim) = (spread > 0.0) ? 1.0 / spread : 1.0;
    }

    return hp_gamma_start_vec;
}

// OptzRegion's boxes and start while they are built: in natural space, one entry per searched hyperparameter.
struct NaturalRegion {
    arma::vec constraint_lb_vec;
    arma::vec constraint_ub_vec;
    arma::vec sample_lb_vec;
    arma::vec sample_ub_vec;
    arma::vec start_vec;
};

// Clamp every entry of hp_optz_vec into the constraint box.
inline void fill_within_constraint_inplace(const NaturalRegion& natural_region, arma::vec& hp_optz_vec) {
    hp_optz_vec = arma::min(arma::max(hp_optz_vec, natural_region.constraint_lb_vec), natural_region.constraint_ub_vec);
}

// The region before the kernel's seeding, from each searched block's lb_vec, ub_vec and init_val_vec: the sampling box
// is the whole constraint box. The start is unclamped. An hp_gamma without an init_val_vec starts at 1 / stddev(X_d),
// or at 1 / s_d with x_spread_vec.
inline NaturalRegion build_unseeded_natural_region(
        const TrainingData& train_data,
        const arma::vec& x_center_vec,
        const OptzOptions& optz_opts,
        const HpOptzLayout& hp_optz_layout,
        const VarianceScales& var_scales,
        const arma::vec& x_spread_vec,
        const arma::uvec& idx_dim_of_hp_gamma_vec,
        const char* caller) {
    NaturalRegion natural_region;
    natural_region.constraint_lb_vec.set_size(hp_optz_layout.n_hp_optz());
    natural_region.constraint_ub_vec.set_size(hp_optz_layout.n_hp_optz());
    natural_region.start_vec.set_size(hp_optz_layout.n_hp_optz());

    for (const HpBlock hp_block : all_hp_blocks()) {
        if (!hp_optz_layout.is_searched(hp_block)) continue;

        const HpBlockOptions& hp_block_opts = select_hp_block_options(optz_opts, hp_block);
        const int n_hp_in_block = hp_optz_layout.n_hp_in_block(hp_block);
        const arma::vec hp_unit_vec = calc_hp_block_unit_vec(hp_optz_layout, hp_block, var_scales, x_spread_vec);
        arma::vec lb_block_vec = calc_hp_broadcast_vec(hp_block_opts.lb_vec, n_hp_in_block) % hp_unit_vec;
        const arma::vec ub_block_vec = calc_hp_broadcast_vec(hp_block_opts.ub_vec, n_hp_in_block) % hp_unit_vec;
        if (hp_block == HpBlock::Sig2K || hp_block == HpBlock::Sig2FVal || hp_block == HpBlock::Sig2FGrad)
            fill_variance_floor_inplace(hp_block, hp_unit_vec(0), ub_block_vec(0), lb_block_vec(0), caller);

        arma::vec start_block_vec;
        if (!hp_block_opts.init_val_vec.is_empty())
            start_block_vec = calc_hp_broadcast_vec(hp_block_opts.init_val_vec, n_hp_in_block) % hp_unit_vec;
        else if (!x_spread_vec.is_empty())
            start_block_vec = hp_unit_vec;
        else
            start_block_vec =
                    calc_hp_gamma_start_vec(train_data.X_ndim_ntrain_mat, x_center_vec).elem(idx_dim_of_hp_gamma_vec);

        fill_hp_block_inplace(hp_optz_layout, hp_block, lb_block_vec, natural_region.constraint_lb_vec);
        fill_hp_block_inplace(hp_optz_layout, hp_block, ub_block_vec, natural_region.constraint_ub_vec);
        fill_hp_block_inplace(hp_optz_layout, hp_block, start_block_vec, natural_region.start_vec);
    }
    natural_region.sample_lb_vec = natural_region.constraint_lb_vec;
    natural_region.sample_ub_vec = natural_region.constraint_ub_vec;

    return natural_region;
}

// Writes the kernel's seeding over the start and sampling corners of the searched components. Where
// OptzOptions::hp_gamma.init_val_vec gives the start, a single entry keeps the kernel's start factors, and one per
// component is taken as it is.
inline void fill_seeded_natural_inplace(
        const OptzSeeding& optz_seeding,
        const OptzOptions& optz_opts,
        const HpOptzLayout& hp_optz_layout,
        NaturalRegion& natural_region,
        const char* caller) {
    // The seeded entries that are not 0, over the entries of hp_optz_vec's hp_gamma block, which comes first.
    const auto fill_seeded_hp_gamma = [&](const arma::vec& seeded_vec, const char* field_name, arma::vec& hp_optz_vec) {
        if (seeded_vec.is_empty()) return;
        check_vec_len(
                seeded_vec,
                hp_optz_layout.kern_hp_count.n_hp_gamma,
                field_name,
                caller,
                "A kernel seeds the whole hp_gamma block, or none of it.");
        const arma::vec searched_seeded_vec = to_hp_searched_block_vec(hp_optz_layout, seeded_vec, HpBlock::Gamma);
        for (arma::uword i_hp_optz = 0; i_hp_optz < searched_seeded_vec.n_elem; ++i_hp_optz)
            if (searched_seeded_vec(i_hp_optz) > 0.0) hp_optz_vec(i_hp_optz) = searched_seeded_vec(i_hp_optz);
    };
    const arma::uword n_hp_gamma_init = optz_opts.hp_gamma.init_val_vec.n_elem;
    if (n_hp_gamma_init == 0)
        fill_seeded_hp_gamma(
                optz_seeding.hp_gamma_start_vec, "OptzSeeding::hp_gamma_start_vec", natural_region.start_vec);
    fill_seeded_hp_gamma(
            optz_seeding.hp_gamma_sample_lb_vec, "OptzSeeding::hp_gamma_sample_lb_vec", natural_region.sample_lb_vec);
    fill_seeded_hp_gamma(
            optz_seeding.hp_gamma_sample_ub_vec, "OptzSeeding::hp_gamma_sample_ub_vec", natural_region.sample_ub_vec);

    if (!optz_seeding.hp_gamma_start_factor_vec.is_empty() && n_hp_gamma_init <= 1) {
        check_vec_len(
                optz_seeding.hp_gamma_start_factor_vec,
                hp_optz_layout.kern_hp_count.n_hp_gamma,
                "OptzSeeding::hp_gamma_start_factor_vec",
                caller);
        if (hp_optz_layout.is_searched(HpBlock::Gamma))
            natural_region.start_vec.head(hp_optz_layout.width(HpBlock::Gamma)) %=
                    to_hp_searched_block_vec(hp_optz_layout, optz_seeding.hp_gamma_start_factor_vec, HpBlock::Gamma);
    }

    // The extras band is [init / factor, init * factor].
    if (optz_seeding.hp_kern_extra_sample_factor != 0.0 && hp_optz_layout.is_searched(HpBlock::KernExtra)) {
        const arma::uword i_first = static_cast<arma::uword>(hp_optz_layout.offset(HpBlock::KernExtra));
        const arma::uword i_last = i_first + static_cast<arma::uword>(hp_optz_layout.width(HpBlock::KernExtra)) - 1;
        // The start still holds init_val_vec here, which a kernel seeds for hp_gamma alone.
        const arma::vec hp_kern_extra_init_val_vec = natural_region.start_vec.subvec(i_first, i_last);
        natural_region.sample_lb_vec.subvec(i_first, i_last) =
                hp_kern_extra_init_val_vec / optz_seeding.hp_kern_extra_sample_factor;
        natural_region.sample_ub_vec.subvec(i_first, i_last) =
                hp_kern_extra_init_val_vec * optz_seeding.hp_kern_extra_sample_factor;
    }
}

// ── Natural space to log space ───────────────────────────────────────────────

// Constraint box, then sampling box and start, then the kernel's seeding, each clamped into the box, then the log.
// use_bounds is applied after the log, so an unconstrained fit still starts and samples where the options say.
// OptzOptions::hp_val_init_struct, where set, replaces the seeded start, and is clamped only when use_bounds is set.
// idx_dim_of_hp_gamma_vec is the input behind each hp_gamma entry (KernelBase::calc_idx_dim_of_hp_gamma_vec), and
// x_spread_vec the spread each entry is searched relative to, or empty for the inputs' units.
inline OptzRegion build_optz_region(
        const TrainingData& train_data,
        const arma::vec& x_center_vec,
        const double f_val_train_residual_var,
        const OptzOptions& optz_opts,
        const OptzSeeding& optz_seeding,
        const HpOptzLayout& hp_optz_layout,
        const arma::uvec& idx_dim_of_hp_gamma_vec,
        const char* caller,
        const arma::vec& x_spread_vec = arma::vec()) {
    check_optz_seeding(optz_seeding, caller);
    VarianceScales var_scales;
    var_scales.f_val_var_scale = calc_variance_scale(f_val_train_residual_var, optz_opts);
    var_scales.f_grad_var_scale = calc_variance_scale(calc_f_grad_mean_sq(train_data), optz_opts);

    NaturalRegion natural_region = build_unseeded_natural_region(
            train_data,
            x_center_vec,
            optz_opts,
            hp_optz_layout,
            var_scales,
            x_spread_vec,
            idx_dim_of_hp_gamma_vec,
            caller);
    fill_seeded_natural_inplace(optz_seeding, optz_opts, hp_optz_layout, natural_region, caller);

    arma::vec default_start_natural_vec = natural_region.start_vec;
    const bool is_start_from_hp_val_init = is_hp_val_init_set(optz_opts);
    if (is_start_from_hp_val_init)
        natural_region.start_vec = to_hp_optz_vec(hp_optz_layout, optz_opts.hp_val_init_struct);

    fill_within_constraint_inplace(natural_region, natural_region.sample_lb_vec);
    fill_within_constraint_inplace(natural_region, natural_region.sample_ub_vec);
    fill_within_constraint_inplace(natural_region, default_start_natural_vec);
    if (!is_start_from_hp_val_init || optz_opts.use_bounds)
        fill_within_constraint_inplace(natural_region, natural_region.start_vec);

    OptzRegion optz_region;
    optz_region.sample_lb_vec = arma::log(natural_region.sample_lb_vec);
    optz_region.sample_ub_vec = arma::log(natural_region.sample_ub_vec);
    optz_region.start_vec = arma::log(natural_region.start_vec);
    optz_region.default_start_vec = arma::log(default_start_natural_vec);
    if (optz_opts.use_bounds) {
        optz_region.constraint_lb_vec = arma::log(natural_region.constraint_lb_vec);
        optz_region.constraint_ub_vec = arma::log(natural_region.constraint_ub_vec);
    } else {
        optz_region.constraint_lb_vec =
                arma::vec(hp_optz_layout.n_hp_optz()).fill(-std::numeric_limits<double>::infinity());
        optz_region.constraint_ub_vec =
                arma::vec(hp_optz_layout.n_hp_optz()).fill(std::numeric_limits<double>::infinity());
    }

    optz_region.x_spread_vec = x_spread_vec;
    optz_region.ln_hp_unit_vec = calc_ln_hp_unit_vec(hp_optz_layout, x_spread_vec);

    check_optz_region(optz_region, hp_optz_layout, caller);
    return optz_region;
}

}  // namespace detail
}  // namespace gpflash
