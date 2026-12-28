/**
 * OptzSeeding.hpp -- where a kernel wants its hyperparameter fit to start and sample, in natural space.
 *
 * Every field unset (the default) means the shared default start and the whole constraint region. A kernel that seeds
 * only some entries of hp_gamma, such as one factor of a sum of products, sets the others to 0.
 * build_optz_region clamps whatever a kernel supplies into the constraint region.
 */
#pragma once

#include <armadillo>  // arma::vec
#include <string>     // std::to_string

#include "gpflash/core/Errors.hpp"  // the field checks

namespace gpflash {

struct OptzSeeding {
    arma::vec hp_gamma_start_vec;  // (n_hp_gamma), 0 for an entry's default, or empty for the default everywhere
    // (n_hp_gamma), multiplies the start, seeded or default, or empty for no factor. It sets apart the hyperparameters
    // of a kernel that a sum repeats.
    arma::vec hp_gamma_start_factor_vec;

    // Restart sampling band for hp_gamma. Both or neither; empty samples the whole constraint region, and so does an
    // entry that is 0 in both.
    arma::vec hp_gamma_sample_lb_vec;  // (n_hp_gamma)
    arma::vec hp_gamma_sample_ub_vec;  // (n_hp_gamma)

    // Extras sampled in [init / factor, init * factor] around OptzOptions::hp_kern_extra.init_val_vec. 0 = whole
    // region.
    double hp_kern_extra_sample_factor = 0.0;
};

namespace detail {

// Precondition. Widths need n_hp_gamma and are checked by build_optz_region.
inline void check_optz_seeding(const OptzSeeding& optz_seeding, const char* caller) {
    // Natural-space hyperparameters, or 0 for the default. Empty passes.
    check_all_non_negative_vals(optz_seeding.hp_gamma_start_vec, "OptzSeeding::hp_gamma_start_vec", caller);
    check_all_positive_vals(optz_seeding.hp_gamma_start_factor_vec, "OptzSeeding::hp_gamma_start_factor_vec", caller);
    check_all_non_negative_vals(optz_seeding.hp_gamma_sample_lb_vec, "OptzSeeding::hp_gamma_sample_lb_vec", caller);
    check_all_non_negative_vals(optz_seeding.hp_gamma_sample_ub_vec, "OptzSeeding::hp_gamma_sample_ub_vec", caller);

    if (optz_seeding.hp_gamma_sample_lb_vec.n_elem != optz_seeding.hp_gamma_sample_ub_vec.n_elem)
        throw ErrorInvalidInput(
                error_prefix(caller, "OptzSeeding::hp_gamma_sample_lb_vec")
                + " and hp_gamma_sample_ub_vec must have the same length: give both corners of the sampling band, or "
                  "neither.");
    // Equal corners are allowed: the band collapses to a point.
    for (arma::uword i_hp = 0; i_hp < optz_seeding.hp_gamma_sample_lb_vec.n_elem; ++i_hp) {
        const double sample_lb = optz_seeding.hp_gamma_sample_lb_vec(i_hp);
        const double sample_ub = optz_seeding.hp_gamma_sample_ub_vec(i_hp);
        if (sample_ub < sample_lb)
            throw ErrorInvalidInput(
                    error_prefix(caller, "OptzSeeding::hp_gamma_sample_lb_vec") + " exceeds hp_gamma_sample_ub_vec at ["
                    + std::to_string(i_hp) + "]: the lower corner comes first.");
        if (sample_lb == 0.0 && sample_ub > 0.0)
            throw ErrorInvalidInput(
                    error_prefix(caller, "OptzSeeding::hp_gamma_sample_lb_vec") + " is 0 at [" + std::to_string(i_hp)
                    + "] where hp_gamma_sample_ub_vec is not: give 0 in both for the default band.");
    }

    // 1 collapses the band to a point, below 1 inverts it.
    if (optz_seeding.hp_kern_extra_sample_factor != 0.0)
        check_finite_above_val(
                optz_seeding.hp_kern_extra_sample_factor, 1.0, "OptzSeeding::hp_kern_extra_sample_factor", caller);
}

}  // namespace detail
}  // namespace gpflash
