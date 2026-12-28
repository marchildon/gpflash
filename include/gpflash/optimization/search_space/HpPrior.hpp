/**
 * HpPrior.hpp -- a prior on the hyperparameters, and its log density over the vector the optimizer searches.
 *
 * With a prior set, the fit maximizes the MLL plus the log prior, ln p(f_data_train | hp) + ln p(hp), which is the log
 * posterior of the hyperparameters up to a constant. Each component of a block gets the same prior, independently of
 * the others, so the log prior is a sum over the searched entries.
 *
 * The density is that of the quantity the prior is on, such as the length scale 1 / hp_gamma (the period, for
 * Periodic); it is not changed into a density of the searched logarithm, so it has no Jacobian term.
 *
 * Four kinds, GPyTorch's LogNormalPrior, GammaPrior, HalfCauchyPrior and NormalPrior on the same quantity. A new one
 * adds an enumerator, its parameters and factory to HpPrior, and a case to check_hp_prior, calc_ln_prior_const,
 * calc_ln_prior_val, calc_d_ln_prior_d_ln_quantity and calc_hp_prior_hash in HpOptimizer.hpp; nothing else in the C++
 * library dispatches on the kind.
 */
#pragma once

#include <armadillo>  // arma::vec
#include <array>      // std::array, one prior per HpBlock
#include <cmath>      // std::exp, std::lgamma, std::log, std::log1p, std::sqrt
#include <string>     // std::string, to compose the field names in the messages

#include "gpflash/core/Errors.hpp"                             // the field checks
#include "gpflash/optimization/search_space/HpOptzLayout.hpp"  // HpOptzLayout, HpBlock

namespace gpflash {

// The distribution of a prior.
enum class HpPriorKind {
    None,       // no prior (default)
    LogNormal,  // the logarithm of the quantity is normal, with mean ln_mean and standard deviation ln_stddev
    Gamma,  // the quantity is gamma, with shape concentration and rate rate: p(q) ~ q^(concentration - 1) e^(-rate q)
    HalfCauchy,  // the quantity is half-Cauchy, with scale scale: p(q) ~ 1 / (1 + (q / scale)^2) for q > 0
    Normal,      // the quantity is normal, with mean mean and standard deviation stddev, untruncated at 0 as GPyTorch's
    End,         // one past the last, so the range check needs no per-value maintenance
};

// A prior on every component of one hyperparameter block, such as HpPrior::log_normal(0.0, 1.0). Each kind reads its
// own parameters, which its factory below takes, and the others are unread.
struct HpPrior {
    HpPriorKind kind = HpPriorKind::None;
    double ln_mean = 0.0;        // LogNormal: mean of the logarithm of the quantity
    double ln_stddev = 1.0;      // LogNormal: standard deviation of the logarithm of the quantity
    double concentration = 1.0;  // Gamma: shape
    double rate = 1.0;           // Gamma: rate, the inverse of the scale
    double scale = 1.0;          // HalfCauchy: scale
    double mean = 0.0;           // Normal: mean of the quantity
    double stddev = 1.0;         // Normal: standard deviation of the quantity

    static HpPrior log_normal(const double ln_mean, const double ln_stddev) {
        HpPrior hp_prior;
        hp_prior.kind = HpPriorKind::LogNormal;
        hp_prior.ln_mean = ln_mean;
        hp_prior.ln_stddev = ln_stddev;
        return hp_prior;
    }

    static HpPrior gamma(const double concentration, const double rate) {
        HpPrior hp_prior;
        hp_prior.kind = HpPriorKind::Gamma;
        hp_prior.concentration = concentration;
        hp_prior.rate = rate;
        return hp_prior;
    }

    static HpPrior half_cauchy(const double scale) {
        HpPrior hp_prior;
        hp_prior.kind = HpPriorKind::HalfCauchy;
        hp_prior.scale = scale;
        return hp_prior;
    }

    static HpPrior normal(const double mean, const double stddev) {
        HpPrior hp_prior;
        hp_prior.kind = HpPriorKind::Normal;
        hp_prior.mean = mean;
        hp_prior.stddev = stddev;
        return hp_prior;
    }
};

// One prior per HpBlock, indexed by the block. A block without one holds HpPriorKind::None.
using HpPriorByBlock = std::array<HpPrior, N_HP_BLOCK>;

namespace detail {

inline bool is_hp_prior_set(const HpPrior& hp_prior) { return hp_prior.kind != HpPriorKind::None; }

// Precondition. field_name names the member to fix in a message; the parameters are read only for a prior that is set.
inline void check_hp_prior(const HpPrior& hp_prior, const char* field_name, const char* caller) {
    const std::string field_name_str = field_name;
    check_enum_val(hp_prior.kind, "HpPriorKind", (field_name_str + ".kind").c_str(), caller);
    if (!is_hp_prior_set(hp_prior)) return;

    switch (hp_prior.kind) {
        case HpPriorKind::LogNormal:
            check_finite_val(hp_prior.ln_mean, (field_name_str + ".ln_mean").c_str(), caller);
            check_finite_positive_val(hp_prior.ln_stddev, (field_name_str + ".ln_stddev").c_str(), caller);
            break;
        case HpPriorKind::Gamma:
            check_finite_positive_val(hp_prior.concentration, (field_name_str + ".concentration").c_str(), caller);
            check_finite_positive_val(hp_prior.rate, (field_name_str + ".rate").c_str(), caller);
            break;
        case HpPriorKind::HalfCauchy:
            check_finite_positive_val(hp_prior.scale, (field_name_str + ".scale").c_str(), caller);
            break;
        case HpPriorKind::Normal:
            check_finite_val(hp_prior.mean, (field_name_str + ".mean").c_str(), caller);
            check_finite_positive_val(hp_prior.stddev, (field_name_str + ".stddev").c_str(), caller);
            break;
        case HpPriorKind::None:
        case HpPriorKind::End:
            break;  // None returned above, End rejected by check_enum_val
    }
}

// ── One hyperparameter ───────────────────────────────────────────────────────

// d ln(quantity) / d ln(hp), for the quantity hp_block's prior is on: -1 for hp_gamma, whose prior is on the length
// scale 1 / hp_gamma, and +1 for the others, whose prior is on hp itself.
inline double calc_d_ln_quantity_d_ln_hp(const HpBlock hp_block) { return hp_block == HpBlock::Gamma ? -1.0 : 1.0; }

// The part of ln p that does not depend on the quantity, formed once per block:
//   LogNormal  -ln(ln_stddev sqrt(2 pi))
//   Gamma      concentration ln(rate) - ln Gamma(concentration)
//   HalfCauchy ln(2 / (pi scale))
//   Normal     -ln(stddev sqrt(2 pi))
inline double calc_ln_prior_const(const HpPrior& hp_prior) {
    switch (hp_prior.kind) {
        case HpPriorKind::LogNormal:
            return -std::log(hp_prior.ln_stddev * std::sqrt(2.0 * arma::datum::pi));
        case HpPriorKind::Gamma:
            return hp_prior.concentration * std::log(hp_prior.rate) - std::lgamma(hp_prior.concentration);
        case HpPriorKind::HalfCauchy:
            return std::log(2.0 / (arma::datum::pi * hp_prior.scale));
        case HpPriorKind::Normal:
            return -std::log(hp_prior.stddev * std::sqrt(2.0 * arma::datum::pi));
        case HpPriorKind::None:
        case HpPriorKind::End:
            break;
    }
    return 0.0;
}

// ln p of a set prior at ln_quantity_val = ln q, for the quantity q it is on, given calc_ln_prior_const:
//   LogNormal  -ln q - (ln q - ln_mean)^2 / (2 ln_stddev^2)
//   Gamma      (concentration - 1) ln q - rate q
//   HalfCauchy -ln(1 + (q / scale)^2)
//   Normal     -(q - mean)^2 / (2 stddev^2)
inline double calc_ln_prior_val(const HpPrior& hp_prior, const double ln_prior_const, const double ln_quantity_val) {
    switch (hp_prior.kind) {
        case HpPriorKind::LogNormal: {
            const double ln_deviation_val = (ln_quantity_val - hp_prior.ln_mean) / hp_prior.ln_stddev;
            return ln_prior_const - ln_quantity_val - 0.5 * ln_deviation_val * ln_deviation_val;
        }
        case HpPriorKind::Gamma:
            return ln_prior_const + (hp_prior.concentration - 1.0) * ln_quantity_val
                    - hp_prior.rate * std::exp(ln_quantity_val);
        case HpPriorKind::HalfCauchy: {
            // ln(1 + r^2) = 2 ln r + ln(1 + r^-2) for r = q / scale > 1, so a huge q does not overflow r^2
            const double ln_ratio_val = ln_quantity_val - std::log(hp_prior.scale);
            if (ln_ratio_val <= 0.0) return ln_prior_const - std::log1p(std::exp(2.0 * ln_ratio_val));
            return ln_prior_const - 2.0 * ln_ratio_val - std::log1p(std::exp(-2.0 * ln_ratio_val));
        }
        case HpPriorKind::Normal: {
            const double deviation_val = (std::exp(ln_quantity_val) - hp_prior.mean) / hp_prior.stddev;
            return ln_prior_const - 0.5 * deviation_val * deviation_val;
        }
        case HpPriorKind::None:
        case HpPriorKind::End:
            break;
    }
    return 0.0;
}

// d ln(p) / d ln_quantity_val of a set prior, the chain rule through q = exp(ln q):
//   LogNormal  -1 - (ln q - ln_mean) / ln_stddev^2
//   Gamma      (concentration - 1) - rate q
//   HalfCauchy -2 q^2 / (scale^2 + q^2) = -2 / (1 + (scale / q)^2)
//   Normal     -(q - mean) q / stddev^2
inline double calc_d_ln_prior_d_ln_quantity(const HpPrior& hp_prior, const double ln_quantity_val) {
    switch (hp_prior.kind) {
        case HpPriorKind::LogNormal:
            return -1.0 - (ln_quantity_val - hp_prior.ln_mean) / (hp_prior.ln_stddev * hp_prior.ln_stddev);
        case HpPriorKind::Gamma:
            return (hp_prior.concentration - 1.0) - hp_prior.rate * std::exp(ln_quantity_val);
        case HpPriorKind::HalfCauchy: {
            // r^-2 overflows to inf for a tiny q, giving -0; r^2 never forms, so a huge q gives -2, not inf / inf
            const double ln_ratio_val = ln_quantity_val - std::log(hp_prior.scale);
            return -2.0 / (1.0 + std::exp(-2.0 * ln_ratio_val));
        }
        case HpPriorKind::Normal: {
            const double quantity_val = std::exp(ln_quantity_val);
            return -(quantity_val - hp_prior.mean) * quantity_val / (hp_prior.stddev * hp_prior.stddev);
        }
        case HpPriorKind::None:
        case HpPriorKind::End:
            break;
    }
    return 0.0;
}

// ── Over the searched vector ─────────────────────────────────────────────────

// Whether the fit reads hp_block's prior: the block is searched and has a prior set.
inline bool is_hp_prior_read(
        const HpOptzLayout& hp_optz_layout, const HpPriorByBlock& hp_prior_by_block, const HpBlock hp_block) {
    return hp_optz_layout.is_searched(hp_block) && is_hp_prior_set(hp_prior_by_block[static_cast<int>(hp_block)]);
}

// Whether the fit reads any prior: without one, it maximizes the MLL alone.
inline bool has_read_hp_prior(const HpOptzLayout& hp_optz_layout, const HpPriorByBlock& hp_prior_by_block) {
    for (const HpBlock hp_block : all_hp_blocks())
        if (is_hp_prior_read(hp_optz_layout, hp_prior_by_block, hp_block)) return true;

    return false;
}

// The log prior at ln_hp_optz_vec, summed over the searched entries, and its gradient with respect to ln_hp_optz_vec
// in d_ln_prior_d_ln_hp_vec_out when that is not nullptr.
inline double calc_ln_prior_sum(
        const HpOptzLayout& hp_optz_layout,
        const HpPriorByBlock& hp_prior_by_block,
        const arma::vec& ln_hp_optz_vec,
        arma::vec* d_ln_prior_d_ln_hp_vec_out) {
    if (d_ln_prior_d_ln_hp_vec_out) d_ln_prior_d_ln_hp_vec_out->zeros(ln_hp_optz_vec.n_elem);

    double ln_prior_sum = 0.0;
    for (const HpBlock hp_block : all_hp_blocks()) {
        if (!is_hp_prior_read(hp_optz_layout, hp_prior_by_block, hp_block)) continue;

        const HpPrior& hp_prior = hp_prior_by_block[static_cast<int>(hp_block)];
        const double ln_prior_const = calc_ln_prior_const(hp_prior);
        const double d_ln_quantity_d_ln_hp = calc_d_ln_quantity_d_ln_hp(hp_block);
        const int i_hp_optz_first = hp_optz_layout.offset(hp_block);
        const int i_hp_optz_end = i_hp_optz_first + hp_optz_layout.width(hp_block);
        for (int i_hp_optz = i_hp_optz_first; i_hp_optz < i_hp_optz_end; ++i_hp_optz) {
            const double ln_quantity_val = d_ln_quantity_d_ln_hp * ln_hp_optz_vec(i_hp_optz);
            ln_prior_sum += calc_ln_prior_val(hp_prior, ln_prior_const, ln_quantity_val);
            if (d_ln_prior_d_ln_hp_vec_out)
                (*d_ln_prior_d_ln_hp_vec_out)(i_hp_optz) =
                        d_ln_quantity_d_ln_hp * calc_d_ln_prior_d_ln_quantity(hp_prior, ln_quantity_val);
        }
    }

    return ln_prior_sum;
}

}  // namespace detail
}  // namespace gpflash
