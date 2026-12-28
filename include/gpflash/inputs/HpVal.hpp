/**
 * HpVal.hpp -- the hyperparameters, named.
 */
#pragma once

#include <armadillo>
#include <string>

#include "gpflash/core/Errors.hpp"  // the field checks check_hp_val composes

namespace gpflash {

// ── The hyperparameters, named. ──────────────────────────────────────────────
// Scalars default negative: every hyperparameter is positive, so a required-but-unset one is
// rejected rather than taken as plausible. Unset vectors are empty, which fails the length check.
struct HpVal {
    // The variances, outputs of a fit.
    double hp_sig2_k = -1.0;      // signal variance, required by the posterior
    double hp_sig2_f_val = -1.0;  // noise variance, set only where TrainingData::sig2_f_val is estimated
    // Noise variance on the gradients of the target function, set only where TrainingData::sig2_f_grad is
    // estimated.
    double hp_sig2_f_grad = -1.0;

    // The kernel's own blocks.
    arma::vec hp_gamma_vec;       // (n_hp_gamma) inverse length scales, or inverse periods for Periodic, one per input
    arma::vec hp_kern_extra_vec;  // (n_hp_kern_extra) whatever the kernel declares, or empty
    // For a sum of products of kernels (ModelOptions::kernel_spec), the two above hold each factor's own entries, one
    // factor after the other, and this the weight of every term after the first, whose weight is 1. Empty otherwise.
    arma::vec hp_kern_weight_vec;
};

// How many hyperparameters of each kind a kernel has, the lengths of HpVal's three kernel vectors
// (KernelBase::calc_kern_hp_count).
struct KernHpCount {
    int n_hp_gamma = 0;
    int n_hp_kern_extra = 0;
    int n_hp_kern_weight = 0;
};

namespace detail {

// The kernel's blocks are checked separately so no split of a single combined length passes. field_prefix starts each
// field name in the errors, such as "OptzOptions::hp_val_init_struct." for an HpVal held in another struct.
inline void check_hp_val(
        const HpVal& hp_val_struct,
        const KernHpCount& kern_hp_count,
        const char* caller,
        const char* field_prefix = "HpVal::") {
    const std::string hp_gamma_field_name = std::string(field_prefix) + "hp_gamma_vec";
    const std::string hp_kern_extra_field_name = std::string(field_prefix) + "hp_kern_extra_vec";
    check_vec_len(
            hp_val_struct.hp_gamma_vec,
            kern_hp_count.n_hp_gamma,
            hp_gamma_field_name.c_str(),
            caller,
            "An empty one usually means a default-constructed HpVal was passed.");
    check_vec_len(
            hp_val_struct.hp_kern_extra_vec,
            kern_hp_count.n_hp_kern_extra,
            hp_kern_extra_field_name.c_str(),
            caller,
            "The count is what this kernel declares.");
    const std::string hp_kern_weight_field_name = std::string(field_prefix) + "hp_kern_weight_vec";
    check_vec_len(
            hp_val_struct.hp_kern_weight_vec,
            kern_hp_count.n_hp_kern_weight,
            hp_kern_weight_field_name.c_str(),
            caller,
            "One weight per term of ModelOptions::kernel_spec after the first, whose weight is 1.");
    check_all_positive_vals(hp_val_struct.hp_kern_weight_vec, hp_kern_weight_field_name.c_str(), caller);
    check_all_positive_vals(hp_val_struct.hp_gamma_vec, hp_gamma_field_name.c_str(), caller);
    check_all_positive_vals(
            hp_val_struct.hp_kern_extra_vec,
            hp_kern_extra_field_name.c_str(),
            caller,
            "Every kernel extra is a shape or amplitude, so zero usually means it was left unset.");
}

// hp_sig2_k is read only where no closed form supplies it, so this is not part of check_hp_val.
inline void check_supplied_hp_sig2_k(const HpVal& hp_val_struct, const char* caller) {
    check_finite_positive_val(
            hp_val_struct.hp_sig2_k, "HpVal::hp_sig2_k", caller, "A negative one means it was never set.");
}

// The extras block as a raw pointer for the hot loops, null where the kernel has none.
// check_hp_val pins the length to the kernel's n_hp_kern_extra, so empty means none.
inline const double* calc_hp_kern_extra_ptr(const arma::vec& hp_kern_extra_vec) {
    return hp_kern_extra_vec.is_empty() ? nullptr : hp_kern_extra_vec.memptr();
}

// Leaves hp_sig2_f_val at its sentinel, so the result carries no noise estimate.
inline HpVal build_hp_val(const arma::vec& hp_gamma_vec, const arma::vec& hp_kern_extra_vec, const double hp_sig2_k) {
    HpVal hp_val_struct;
    hp_val_struct.hp_gamma_vec = hp_gamma_vec;
    hp_val_struct.hp_kern_extra_vec = hp_kern_extra_vec;
    hp_val_struct.hp_sig2_k = hp_sig2_k;
    return hp_val_struct;
}

}  // namespace detail
}  // namespace gpflash
