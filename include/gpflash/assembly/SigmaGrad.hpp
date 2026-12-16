/**
 * SigmaGrad.hpp -- the MLL gradient mirror of SigmaMatrix.hpp: Psi, the adjoint every derivative of Sigma is
 * contracted against, its trace, and the two variance derivatives that trace feeds.
 *
 *   d(MLL)/d(hp) = <Psi, d(Sigma)/d(hp)>_F
 *   Psi          = (v_res v_res^T - Sigma^-1) / 2
 *   v_res        = Sigma^-1 (f_data_train - Basis hp_beta_vec),   Basis the mean model basis at the training points
 *
 * The MLL gradient neglects the term in d(hp_beta_vec)/d(hp). It is nonzero only with more than one mean model weight,
 * because of the mean model nugget, and scales as 1 / (cond_max - 1) while the mean model basis is well conditioned.
 *
 * Psi is never formed. The kernel term takes one entry at a time, and only the diagonal is materialized, for the
 * terms that read every entry of it.
 */
#pragma once

#include <armadillo>

#include "gpflash/inputs/TrainingData.hpp"  // calc_n_row_per_point

namespace gpflash {
namespace detail {

// Psi_ij.
inline double calc_psi_val(const double lin_sol_i, const double lin_sol_j, const double sigma_inv_ij) {
    return 0.5 * (lin_sol_i * lin_sol_j - sigma_inv_ij);
}

// diag(Psi), the i == j case over the whole diagonal.
inline arma::vec calc_psi_diag_vec(const arma::vec& lin_sol_sigma_residual_vec, const arma::mat& Sigma_inv_mat_lower) {
    return 0.5 * (arma::square(lin_sol_sigma_residual_vec) - Sigma_inv_mat_lower.diag());
}

// tr(Psi) in O(n_row), reading only Sigma^-1's diagonal. calc_mll_hp_grad sums calc_psi_diag_vec instead, and for a
// gradient-enhanced model calc_psi_diag_row_sums; the tests use this.
inline double calc_trace_psi(const arma::vec& lin_sol_sigma_residual_vec, const arma::mat& Sigma_inv_mat_lower) {
    const int n_row = static_cast<int>(Sigma_inv_mat_lower.n_rows);
    double trace_sigma_inv = 0.0;
    for (int i_diag = 0; i_diag < n_row; ++i_diag) trace_sigma_inv += Sigma_inv_mat_lower(i_diag, i_diag);

    return 0.5 * (arma::dot(lin_sol_sigma_residual_vec, lin_sol_sigma_residual_vec) - trace_sigma_inv);
}

// d(MLL)/d(sigma_f^2) = <Psi, d(Sigma)/d(sigma_f^2)> for a gradient-free model. That derivative is the identity, so
// the contraction is tr(Psi) unchanged. Named rather than assigned at the call site, so the equality is stated where it
// holds. Where K_corr holds the noise, calc_mll_hp_grad scales it by (1 + eta) and adds the eta term.
inline double calc_d_mll_d_hp_sig2_f_val(const double trace_psi) { return trace_psi; }

// <Psi, Sigma> = (r^T Sigma^-1 r - n_row) / 2, from <v_res v_res^T, Sigma> = r^T Sigma^-1 r and
// <Sigma^-1, Sigma> = n_row, the order of Sigma. r^T Sigma^-1 r is lin_sol_L_residual_sq_norm, read off L_Sigma. Named
// rather than assigned at the call site, as calc_d_mll_d_hp_sig2_f_val is.
inline double calc_trace_psi_sigma(const double lin_sol_L_residual_sq_norm, const int n_row) {
    return 0.5 * (lin_sol_L_residual_sq_norm - n_row);
}

// d(MLL)/d(sigma_k^2) at fixed eta = <Psi, (Sigma - V) / hp_sig2_k>, so Sigma^-1 is not read again: the caller
// supplies <Psi, Sigma>, and <Psi, V> = diag(V) . diag(Psi). Exactly zero where hp_sig2_k was solved, the stationarity
// defining its closed form. Where K_corr holds the noise, Sigma holds (1 + eta) V, which is what the caller passes.
inline double calc_d_mll_d_hp_sig2_k(
        const double trace_psi_sigma,
        const arma::vec& psi_diag_vec,
        const arma::vec& noise_var_vec,
        const double hp_sig2_k) {
    return (trace_psi_sigma - arma::dot(noise_var_vec, psi_diag_vec)) / hp_sig2_k;
}

// diag(Psi) summed over a gradient-enhanced model's value rows and over its gradient rows. d(Sigma)/d(sigma_f^2) is
// the identity restricted to the value rows, and d(Sigma)/d(sigma_f_grad^2) the identity restricted to the gradient
// rows, so each noise derivative is diag(Psi) summed over its own rows.
struct PsiDiagRowSums {
    double f_val_row_sum = 0.0;
    double f_grad_row_sum = 0.0;
};

inline PsiDiagRowSums calc_psi_diag_row_sums(const arma::vec& psi_diag_vec, const int n_dim) {
    PsiDiagRowSums psi_diag_row_sums;
    const arma::uword n_row_per_point = static_cast<arma::uword>(calc_n_row_per_point(n_dim, /*has_f_grad=*/true));
    for (arma::uword i_row = 0; i_row < psi_diag_vec.n_elem; ++i_row) {
        if (i_row % n_row_per_point == 0) {
            psi_diag_row_sums.f_val_row_sum += psi_diag_vec(i_row);
        } else {
            psi_diag_row_sums.f_grad_row_sum += psi_diag_vec(i_row);
        }
    }
    return psi_diag_row_sums;
}

}  // namespace detail
}  // namespace gpflash
