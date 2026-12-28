/**
 * MllResult.hpp -- values returned by eval_mll.
 *
 * The MLL gradient block is populated only when requested; otherwise it stays default-empty.
 */
#pragma once

#include <armadillo>
#include <string>

#include "gpflash/core/Errors.hpp"         // the field checks below compose
#include "gpflash/training/MllHpGrad.hpp"  // MllHpGrad

namespace gpflash {

struct MllResult {
    // What every evaluation returns.
    double mll = 0.0;
    arma::vec hp_beta_vec;  // (n_basis) the mean model weights, in closed form or as given
    // ln|Sigma|, the kernel nugget included: the MLL's -ln|Sigma| / 2 term.
    double ln_det_sigma = 0.0;

    // The signal variance the MLL is at: solved in closed form on noise-free data unless it was fixed, the caller's
    // otherwise.
    double hp_sig2_k = 0.0;
    bool hp_sig2_k_from_closed_form = false;

    // The kernel nugget in Sigma = hp_sig2_k (K + kmat_eta W) + V, with W as MllFactorization.hpp states. Positive for
    // n_train > 1: it is sized from the bound on K's largest eigenvalue, not only where K needs it. 0 at n_train = 1.
    double kmat_eta = 0.0;
    // The nugget on the mean model Gram matrix Z, (Z + mean_model_eta diag(Z)) hp_beta_vec = Basis^T Sigma^-1
    // f_data_train (MeanModelWeights.hpp). 0 with one weight or none.
    double mean_model_eta = 0.0;

    // The MLL gradient, when one was asked for.
    MllHpGrad mll_hp_grad_struct;  // default-empty when no MLL gradient was requested
};

namespace detail {

// Postcondition.
inline void check_mll_result(const MllResult& mll_result, const char* caller) {
    check_finite_val(mll_result.mll, "MllResult::mll", caller);
    check_all_finite_vals(mll_result.hp_beta_vec, "MllResult::hp_beta_vec", caller);
    check_finite_val(mll_result.ln_det_sigma, "MllResult::ln_det_sigma", caller);

    check_finite_positive_val(mll_result.hp_sig2_k, "MllResult::hp_sig2_k", caller);
    check_finite_non_negative_val(mll_result.kmat_eta, "MllResult::kmat_eta", caller);
    check_finite_non_negative_val(mll_result.mean_model_eta, "MllResult::mean_model_eta", caller);

    check_mll_hp_grad(mll_result.mll_hp_grad_struct, caller);
}

// Every build, not only with GPFLASH_DEBUG_CHECKS: an MLL or MLL gradient that is not finite is a numerical failure of
// this evaluation, raised as one, so a fit counts the start as failed instead of passing a NaN to the optimizer or
// reporting an input error about the hyperparameters. A gradient not asked for is zero, so it passes.
inline void check_mll_finite(const MllResult& mll_result, const char* caller) {
    const MllHpGrad& mll_hp_grad_struct = mll_result.mll_hp_grad_struct;
    const bool is_mll_finite = is_finite_val(mll_result.mll);
    const bool is_grad_finite = mll_hp_grad_struct.d_mll_d_hp_gamma_vec.is_finite()
            && mll_hp_grad_struct.d_mll_d_hp_kern_extra_vec.is_finite()
            && mll_hp_grad_struct.d_mll_d_hp_kern_weight_vec.is_finite()
            && is_finite_val(mll_hp_grad_struct.d_mll_d_hp_sig2_k)
            && is_finite_val(mll_hp_grad_struct.d_mll_d_hp_sig2_f_val)
            && is_finite_val(mll_hp_grad_struct.d_mll_d_hp_sig2_f_grad);
    if (!is_mll_finite || !is_grad_finite)
        throw ErrorNumericalFailure(
                std::string("gpflash::") + caller + ": the " + (is_mll_finite ? "MLL gradient" : "MLL")
                + " is not finite (MLL = " + to_val_string(mll_result.mll)
                + "), so the factorization lost its precision at these inputs.");
}

}  // namespace detail
}  // namespace gpflash
