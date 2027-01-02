/**
 * MllHpGrad.hpp -- the MLL's derivative with respect to each hyperparameter.
 *
 * One derivative per HpVal field. The posterior also reads HpVal, so the MLL-specific meaning belongs here
 * rather than on that shared input type. Populated only when the MLL gradient was requested.
 */
#pragma once

#include <armadillo>

#include "gpflash/core/Errors.hpp"  // the field checks below compose

namespace gpflash {

struct MllHpGrad {
    // One block per hyperparameter group, matching HpVal's layout.
    arma::vec d_mll_d_hp_gamma_vec;        // (n_hp_gamma), every kernel
    arma::vec d_mll_d_hp_kern_extra_vec;   // (n_hp_kern_extra) in the kernel's order, empty when it has none
    arma::vec d_mll_d_hp_kern_weight_vec;  // (n_term - 1) for a sum of products of kernels, empty otherwise

    // The variances. d_mll_d_hp_sig2_k is zero where hp_sig2_k takes its closed form: noise-free data without
    // OptzOptions::hp_sig2_k.fixed_val_vec. Where TrainingData::sig2_f_val gives a variance per point,
    // d_mll_d_hp_sig2_f_val is the derivative with respect to a uniform shift of every noise variance.
    double d_mll_d_hp_sig2_k = 0.0;
    double d_mll_d_hp_sig2_f_val = 0.0;
    double d_mll_d_hp_sig2_f_grad = 0.0;  // zero for a gradient-free model

    // (n_dim, n_dim) symmetric, the derivative with respect to the metric of the kernel's distance (MllMetricGrad.hpp);
    // empty but from eval_mll_with_metric_grad.
    arma::mat d_mll_d_metric_ndim_ndim_mat;
};

namespace detail {

// Postcondition. A derivative takes either sign, so finiteness is all that holds of every entry.
inline void check_mll_hp_grad(const MllHpGrad& mll_hp_grad_struct, const char* caller) {
    check_all_finite_vals(mll_hp_grad_struct.d_mll_d_hp_gamma_vec, "MllHpGrad::d_mll_d_hp_gamma_vec", caller);
    check_all_finite_vals(mll_hp_grad_struct.d_mll_d_hp_kern_extra_vec, "MllHpGrad::d_mll_d_hp_kern_extra_vec", caller);
    check_all_finite_vals(
            mll_hp_grad_struct.d_mll_d_hp_kern_weight_vec, "MllHpGrad::d_mll_d_hp_kern_weight_vec", caller);

    check_finite_val(mll_hp_grad_struct.d_mll_d_hp_sig2_k, "MllHpGrad::d_mll_d_hp_sig2_k", caller);
    check_finite_val(mll_hp_grad_struct.d_mll_d_hp_sig2_f_val, "MllHpGrad::d_mll_d_hp_sig2_f_val", caller);
    check_finite_val(mll_hp_grad_struct.d_mll_d_hp_sig2_f_grad, "MllHpGrad::d_mll_d_hp_sig2_f_grad", caller);
    check_all_finite_vals(
            mll_hp_grad_struct.d_mll_d_metric_ndim_ndim_mat, "MllHpGrad::d_mll_d_metric_ndim_ndim_mat", caller);
}

}  // namespace detail
}  // namespace gpflash
