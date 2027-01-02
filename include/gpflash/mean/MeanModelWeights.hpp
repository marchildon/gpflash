/**
 * MeanModelWeights.hpp -- the mean model weights in closed form, and the residual they leave.
 *
 * Both read forward solves against the caller's Cholesky factor L, L_K_nugget noise-free and L_Sigma noisy:
 *
 *   lin_sol_L_f_data_train_vec        L^-1 f_data_train, the data vector (f_val_train_vec for a gradient-free model)
 *   lin_sol_L_Basis_nrow_nbasis_mat   L^-1 Basis, the mean model basis, one row per row of L
 *
 * With more than one weight, each column is first made orthogonal to those before it, so that inputs far from zero do
 * not leave them nearly dependent:
 *
 *   L^-1 Basis = Q R,   R unit upper triangular
 *
 * by Gram-Schmidt, which leaves Q's columns at their own length. This changes neither the model nor what a weight
 * multiplies. The Gram matrix Z = Q^T Q, diagonal but for a column kept whole (factorize_mean_model_basis), is
 * conditioned as the kernel matrix is: scaled to unit diagonal, given the nugget mean_model_eta from the bound
 * mean_model_eig_max_ub_method selects, factorized, and scaled back. The weights then solve
 *
 *   (Z + mean_model_eta diag(Z)) R hp_beta_vec = Q^T L^-1 f_data_train
 */
#pragma once

#include <armadillo>
#include <cmath>    // std::sqrt
#include <utility>  // std::move

#include "gpflash/core/Errors.hpp"                          // ErrorNumericalFailure, error_prefix
#include "gpflash/inputs/EigMaxUbMethod.hpp"                // EigMaxUbMethod
#include "gpflash/linear_algebra/Cholesky.hpp"              // the solve_chol_*_inplace solves, factorize_chol_inplace
#include "gpflash/preconditioning/ConditionedCholesky.hpp"  // build_eta_terms and the conditioned factorization
#include "gpflash/preconditioning/EtaTerms.hpp"             // EtaTerms

namespace gpflash {
namespace mean {
namespace detail {

// The mean model weights and the nugget on their Gram matrix's diagonal, 0 with one weight or none.
struct MeanModelWeights {
    arma::vec hp_beta_vec;  // (n_basis)
    double mean_model_eta = 0.0;
};

// L^-1 Basis = Q R, as the file header defines them.
struct MeanModelBasisQR {
    arma::mat Q_nrow_nbasis_mat;
    arma::mat R_mat_upper;  // (n_basis, n_basis), unit diagonal
};

// A column that the ones before it determine, such as the power of an input that is the same at every training point,
// leaves only the roundoff of its solve against L once they are taken out: a direction with no information, whose
// weight would be huge. One that leaves less than this fraction of its length is kept whole, for the nugget to handle.
// That roundoff grows with the condition number of L, at most about sqrt(cond_max), and slowly with n_train: the factor
// 20 is 5 times what 600 points left at cond_max = 1e10 and 1e13.
inline double calc_dependent_column_rel_tol(const double cond_max) {
    return 20.0 * arma::datum::eps * std::sqrt(cond_max);
}

inline MeanModelBasisQR factorize_mean_model_basis(arma::mat lin_sol_L_Basis_nrow_nbasis_mat, const double cond_max) {
    MeanModelBasisQR basis_qr;
    basis_qr.Q_nrow_nbasis_mat = std::move(lin_sol_L_Basis_nrow_nbasis_mat);
    arma::mat& Q_nrow_nbasis_mat = basis_qr.Q_nrow_nbasis_mat;
    const arma::uword n_basis = Q_nrow_nbasis_mat.n_cols;
    basis_qr.R_mat_upper.eye(n_basis, n_basis);
    if (n_basis < 2) return basis_qr;

    const double dependent_column_rel_tol = calc_dependent_column_rel_tol(cond_max);
    // ||q_i||^2, or 0 for a column kept whole or zero, which the later ones are not made orthogonal to.
    arma::vec q_sq_norm_vec(n_basis, arma::fill::zeros);
    q_sq_norm_vec(0) = arma::dot(Q_nrow_nbasis_mat.unsafe_col(0), Q_nrow_nbasis_mat.unsafe_col(0));
    for (arma::uword i_basis = 1; i_basis < n_basis; ++i_basis) {
        arma::vec q_vec = Q_nrow_nbasis_mat.col(i_basis);
        arma::vec r_vec(i_basis, arma::fill::zeros);
        // The second pass takes out the overlap that the first leaves by roundoff.
        for (int i_pass = 0; i_pass < 2; ++i_pass) {
            for (arma::uword i_prev = 0; i_prev < i_basis; ++i_prev) {
                if (!(q_sq_norm_vec(i_prev) > 0.0)) continue;
                const arma::vec q_prev_vec = Q_nrow_nbasis_mat.unsafe_col(i_prev);
                const double r_val = arma::dot(q_prev_vec, q_vec) / q_sq_norm_vec(i_prev);
                q_vec -= r_val * q_prev_vec;
                r_vec(i_prev) += r_val;
            }
        }
        const double norm_ratio = arma::norm(q_vec) / arma::norm(Q_nrow_nbasis_mat.unsafe_col(i_basis));
        if (!(norm_ratio > dependent_column_rel_tol)) continue;
        Q_nrow_nbasis_mat.col(i_basis) = q_vec;
        basis_qr.R_mat_upper(arma::span(0, i_basis - 1), i_basis) = r_vec;
        q_sq_norm_vec(i_basis) = arma::dot(q_vec, q_vec);
    }
    return basis_qr;
}

// The mean model weights and their nugget, by the steps the file header states.
//
// Each argument carries one L^-1, so every inner product below is (L^-1 a)^T (L^-1 b) = a^T (L L^T)^-1 b. A column is
// read through unsafe_col, a read-only alias measured faster than col() inside arma::dot at small n_train.
inline MeanModelWeights calc_mean_model_weights(
        const arma::vec& lin_sol_L_f_data_train_vec,
        const arma::mat& lin_sol_L_Basis_nrow_nbasis_mat,
        const double cond_max,
        const EigMaxUbMethod mean_model_eig_max_ub_method) {
    const arma::uword n_basis = lin_sol_L_Basis_nrow_nbasis_mat.n_cols;
    MeanModelWeights mean_model_weights;

    if (n_basis == 0) {
        // The zero mean model has no weights.
        return mean_model_weights;
    } else if (n_basis == 1) {
        // One weight: the mean model Gram matrix is a scalar, so a division replaces the solve.
        const arma::vec lin_sol_L_basis_vec = lin_sol_L_Basis_nrow_nbasis_mat.unsafe_col(0);
        const double lin_sol_L_basis_f_data_train_inner_prod_val =
                arma::dot(lin_sol_L_f_data_train_vec, lin_sol_L_basis_vec);
        const double mean_model_gram_val = arma::dot(lin_sol_L_basis_vec, lin_sol_L_basis_vec);
        // A nonzero basis this small underflows to zero here; more weights meet the same check in the preconditioner.
        if (!(mean_model_gram_val > 0.0))
            throw gpflash::ErrorNumericalFailure(
                    gpflash::detail::error_prefix("calc_mean_model_weights", "the mean model Gram matrix")
                    + " is zero, so the weight cannot be solved for.");
        mean_model_weights.hp_beta_vec = {lin_sol_L_basis_f_data_train_inner_prod_val / mean_model_gram_val};
    } else {
        const MeanModelBasisQR basis_qr = factorize_mean_model_basis(lin_sol_L_Basis_nrow_nbasis_mat, cond_max);
        const arma::mat& Q_nrow_nbasis_mat = basis_qr.Q_nrow_nbasis_mat;
        // The lower triangle of Z and the right-hand side, one dot per entry: for a basis this narrow, measured faster
        // than DSYRK plus DGEMV.
        arma::mat mean_model_gram_mat_lower(n_basis, n_basis, arma::fill::zeros);
        arma::vec Q_f_data_train_inner_prod_vec(n_basis);
        for (arma::uword i_basis = 0; i_basis < n_basis; ++i_basis) {
            const arma::vec q_vec = Q_nrow_nbasis_mat.unsafe_col(i_basis);
            Q_f_data_train_inner_prod_vec(i_basis) = arma::dot(lin_sol_L_f_data_train_vec, q_vec);
            for (arma::uword i_other_basis = 0; i_other_basis <= i_basis; ++i_other_basis) {
                const arma::vec q_other_vec = Q_nrow_nbasis_mat.unsafe_col(i_other_basis);
                mean_model_gram_mat_lower(i_basis, i_other_basis) = arma::dot(q_vec, q_other_vec);
            }
        }

        // mean_model_gram_mat_lower memory: IN Z, then Z_precon, Z_precon + mean_model_eta I,
        // OUT L_Z_nugget = chol(Z + mean_model_eta diag(Z)).
        const gpflash::detail::EtaTerms mean_model_eta_terms = gpflash::detail::build_eta_terms(
                /*is_unit_diag=*/false,
                mean_model_gram_mat_lower,
                cond_max,
                mean_model_eig_max_ub_method,
                /*eig_max_ub_margin=*/0.0,
                /*want_active_row=*/false);
        gpflash::detail::add_nugget_to_diag_inplace(mean_model_gram_mat_lower, mean_model_eta_terms.eta);
        gpflash::detail::factorize_M_precon_to_L_M_inplace(
                mean_model_gram_mat_lower, mean_model_eta_terms.precon_scales, "calc_mean_model_weights/dpotrf");

        mean_model_weights.mean_model_eta = mean_model_eta_terms.eta;
        mean_model_weights.hp_beta_vec = Q_f_data_train_inner_prod_vec;
        gpflash::detail::solve_chol_forward_vec_inplace(mean_model_gram_mat_lower, mean_model_weights.hp_beta_vec);
        gpflash::detail::solve_chol_transpose_vec_inplace(mean_model_gram_mat_lower, mean_model_weights.hp_beta_vec);
        // R hp_beta_vec = the solution above, from the last weight back.
        for (arma::uword i_basis = n_basis - 1; i_basis > 0; --i_basis)
            mean_model_weights.hp_beta_vec.head(i_basis) -=
                    mean_model_weights.hp_beta_vec(i_basis) * basis_qr.R_mat_upper.col(i_basis).head(i_basis);
    }

    return mean_model_weights;
}

// L^-1 (f_data_train - Basis hp_beta_vec), the GpFlash paper's v_res^(1/2): the solve is linear, so it is a
// combination of the solves already run rather than another.
inline arma::vec calc_lin_sol_L_residual_vec(
        const arma::vec& lin_sol_L_f_data_train_vec,
        const arma::mat& lin_sol_L_Basis_nrow_nbasis_mat,
        const arma::vec& hp_beta_vec) {
    arma::vec lin_sol_L_residual_vec;

    if (hp_beta_vec.n_elem == 1) {
        // One weight: a scaled column, which skips the matrix-vector product.
        const arma::vec lin_sol_L_basis_vec = lin_sol_L_Basis_nrow_nbasis_mat.unsafe_col(0);
        lin_sol_L_residual_vec = lin_sol_L_f_data_train_vec - hp_beta_vec(0) * lin_sol_L_basis_vec;
    } else {
        // Any other count: one DGEMV. With no weights the (n_row, 0) product is zero, leaving L^-1 f_data_train.
        lin_sol_L_residual_vec = lin_sol_L_f_data_train_vec - lin_sol_L_Basis_nrow_nbasis_mat * hp_beta_vec;
    }

    return lin_sol_L_residual_vec;
}

// chol(R^T (Z + mean_model_eta diag(Z)) R) = R^T chol(Z + mean_model_eta diag(Z)), lower: the factor, in the basis'
// own columns, of the matrix the weights above were solved against, what the mean model variance reads
// (PosteriorEval.hpp). Formed from L^-1 Basis, and the cond_max and nugget the weights were solved with, so a build and
// a cache load form it the same way. The preconditioning the weights' factorization applies is a symmetric diagonal
// scaling, which Cholesky carries through exactly, so factorizing the unscaled matrix gives the same factor. (0, 0)
// with no weights.
inline arma::mat calc_L_mean_model_gram_mat_lower(
        const arma::mat& lin_sol_L_Basis_nrow_nbasis_mat, const double cond_max, const double mean_model_eta) {
    const MeanModelBasisQR basis_qr = factorize_mean_model_basis(lin_sol_L_Basis_nrow_nbasis_mat, cond_max);
    arma::mat L_mean_model_gram_mat_lower = basis_qr.Q_nrow_nbasis_mat.t() * basis_qr.Q_nrow_nbasis_mat;
    if (L_mean_model_gram_mat_lower.is_empty()) return L_mean_model_gram_mat_lower;

    // The same refusal calc_mean_model_weights makes, for a file whose stored solve is zero.
    if (!(L_mean_model_gram_mat_lower.diag().min() > 0.0))
        throw gpflash::ErrorNumericalFailure(
                gpflash::detail::error_prefix("calc_L_mean_model_gram_mat_lower", "the mean model Gram matrix")
                + " has a zero diagonal entry, so it cannot be factorized.");
    L_mean_model_gram_mat_lower.diag() *= 1.0 + mean_model_eta;
    gpflash::detail::factorize_chol_inplace(L_mean_model_gram_mat_lower, "calc_L_mean_model_gram_mat_lower/dpotrf");
    // A product of two lower triangles, so a lower triangle.
    L_mean_model_gram_mat_lower = basis_qr.R_mat_upper.t() * L_mean_model_gram_mat_lower;

    return L_mean_model_gram_mat_lower;
}

}  // namespace detail
}  // namespace mean
}  // namespace gpflash
