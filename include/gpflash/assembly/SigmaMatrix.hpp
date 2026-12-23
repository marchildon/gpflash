/**
 * SigmaMatrix.hpp -- where the noise V enters, on K's diagonal before preconditioning (calc_kern_diag_noise_vec) or on
 * Sigma_corr's after it, and the last assembly step when hp_sig2_k is supplied, in place on KernelAssembly's
 * Buffer_mat: K_corr becomes Sigma_corr. Only the lower triangle and the diagonal are written, so c^(rdot) survives
 * above it.
 *
 *   Sigma      = hp_sig2_k (K + eta W) + V,   W = P P
 *   Sigma_corr = P^-1 Sigma P^-1 = hp_sig2_k (K_corr + eta I) + V where P = I, and hp_sig2_k (K_corr + eta I) where V
 *                joined K_corr (calc_kern_diag_noise_vec)
 */
#pragma once

#include <armadillo>

#include "gpflash/core/Platform.hpp"  // GPFLASH_RESTRICT

namespace gpflash {
namespace detail {

// The noise on K's diagonal, in K's units: V / hp_sig2_k, or empty where V stays out of K_corr. With one noise variance
// and a unit diagonal, V is a multiple of I, which only lowers kappa(Sigma_corr), and V = 0 changes nothing. Otherwise
// V P^-2 would escape the bound on the condition number, so P scales the noise too.
// On a gradient-enhanced model's derivative rows V P^-2 grows as 1 / gamma^2.
inline arma::vec calc_kern_diag_noise_vec(
        const arma::vec& noise_var_vec, const double hp_sig2_k, const bool is_kern_diag_unity) {
    const bool is_one_noise_var = noise_var_vec.max() == noise_var_vec.min();
    if ((is_kern_diag_unity && is_one_noise_var) || noise_var_vec.max() == 0.0) return arma::vec();
    return noise_var_vec / hp_sig2_k;
}

// Multiply the lower triangle, diagonal included, by scale_factor; the strict upper triangle is not touched.
inline void scale_lower_with_diag_inplace(arma::mat& mat_to_scale, const double scale_factor) {
    const int n_row = static_cast<int>(mat_to_scale.n_rows);
    for (int i_col = 0; i_col < n_row; ++i_col) {
        double* GPFLASH_RESTRICT col_ptr = mat_to_scale.colptr(i_col);
        for (int i_row = i_col; i_row < n_row; ++i_row) col_ptr[i_row] *= scale_factor;
    }
}

// Add the diagonal of Sigma_corr = hp_sig2_k (K_corr + eta I) + V, whose off-diagonal entries must already carry
// hp_sig2_k. noise_var_vec is diag(V) (calc_noise_var_vec), which is 0 wherever P is not the identity.
inline void add_nugget_and_noise_to_diag_inplace(
        arma::mat& Sigma_corr_mat_lower, const double eta, const arma::vec& noise_var_vec, const double hp_sig2_k) {
    // The nugget is eta W with W = P P, so P^-1 (eta W) P^-1 = eta I.
    const int n_row = static_cast<int>(Sigma_corr_mat_lower.n_rows);
    const double nugget = hp_sig2_k * eta;
    for (int i_diag = 0; i_diag < n_row; ++i_diag)
        Sigma_corr_mat_lower(i_diag, i_diag) += nugget + noise_var_vec(i_diag);
}

// Sigma_corr = hp_sig2_k (K_corr + eta I), plus V where it is not already in K_corr (has_noise_in_K_corr, from
// calc_kern_diag_noise_vec).
//
// K_corr_in_Sigma_corr_out_mat_lower lower with diag memory: IN: K_corr, OUT: Sigma_corr
inline void build_sigma_corr_inplace(
        arma::mat& K_corr_in_Sigma_corr_out_mat_lower,
        const double eta,
        const arma::vec& noise_var_vec,
        const double hp_sig2_k,
        const bool has_noise_in_K_corr) {
    scale_lower_with_diag_inplace(K_corr_in_Sigma_corr_out_mat_lower, hp_sig2_k);
    if (has_noise_in_K_corr)
        K_corr_in_Sigma_corr_out_mat_lower.diag() += hp_sig2_k * eta;
    else
        add_nugget_and_noise_to_diag_inplace(K_corr_in_Sigma_corr_out_mat_lower, eta, noise_var_vec, hp_sig2_k);
}

}  // namespace detail
}  // namespace gpflash
