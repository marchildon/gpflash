/**
 * KernTermHpGrad.hpp -- what the kernel matrix contributes to the MLL gradient.
 *
 * Returned by calc_kern_term_hp_grad. The active row travels with the derivatives because the eta term needs
 * it and would otherwise gather it a second time.
 */
#pragma once

#include <armadillo>

#include "gpflash/assembly/KernHpGrad.hpp"  // KernHpGrad, check_kern_hp_grad
#include "gpflash/core/Errors.hpp"          // the field checks below compose

namespace gpflash {
namespace detail {

struct KernTermHpGrad {
    KernHpGrad kern_hp_grad;

    // Used to calculate the derivative of eta: each point's factors with the active row's point.
    arma::vec active_row_kern_common_rdot_vec;         // (n_train)
    arma::vec active_row_kern_common_rdot_mirror_vec;  // (n_train), empty without symmetry or an active row
    arma::vec active_row_kern_common_rdot2_vec;        // (n_train), empty for a gradient-free model
    arma::vec active_row_kern_common_rdot3_vec;        // (n_train), empty for a gradient-free model
};

// Postcondition. Derivatives take either sign, so finiteness is the whole
// invariant.
inline void check_kern_term_hp_grad(const KernTermHpGrad& kern_term_hp_grad, const char* caller) {
    check_kern_hp_grad(kern_term_hp_grad.kern_hp_grad, caller);
    check_all_finite_vals(
            kern_term_hp_grad.active_row_kern_common_rdot_vec,
            "KernTermHpGrad::active_row_kern_common_rdot_vec",
            caller);
    check_all_finite_vals(
            kern_term_hp_grad.active_row_kern_common_rdot_mirror_vec,
            "KernTermHpGrad::active_row_kern_common_rdot_mirror_vec",
            caller);
    check_all_finite_vals(
            kern_term_hp_grad.active_row_kern_common_rdot2_vec,
            "KernTermHpGrad::active_row_kern_common_rdot2_vec",
            caller);
    check_all_finite_vals(
            kern_term_hp_grad.active_row_kern_common_rdot3_vec,
            "KernTermHpGrad::active_row_kern_common_rdot3_vec",
            caller);
}

}  // namespace detail
}  // namespace gpflash
