/**
 * KernHpGrad.hpp -- derivatives in every kernel hyperparameter: the whole MLL gradient's, or one term's share of it.
 */
#pragma once

#include <armadillo>

#include "gpflash/core/Errors.hpp"  // the field checks below compose

namespace gpflash {
namespace detail {

// One entry per hyperparameter, in the order of HpVal's vectors.
struct KernHpGrad {
    arma::vec d_mll_d_hp_gamma_vec;        // (n_hp_gamma)
    arma::vec d_mll_d_hp_kern_extra_vec;   // (n_hp_kern_extra), empty for kernels that have none
    arma::vec d_mll_d_hp_kern_weight_vec;  // (n_hp_kern_weight), empty for a single kernel
};

// Postcondition. Derivatives take either sign, so finiteness is the whole invariant.
inline void check_kern_hp_grad(const KernHpGrad& kern_hp_grad, const char* caller) {
    check_all_finite_vals(kern_hp_grad.d_mll_d_hp_gamma_vec, "KernHpGrad::d_mll_d_hp_gamma_vec", caller);
    check_all_finite_vals(kern_hp_grad.d_mll_d_hp_kern_extra_vec, "KernHpGrad::d_mll_d_hp_kern_extra_vec", caller);
    check_all_finite_vals(kern_hp_grad.d_mll_d_hp_kern_weight_vec, "KernHpGrad::d_mll_d_hp_kern_weight_vec", caller);
}

}  // namespace detail
}  // namespace gpflash
