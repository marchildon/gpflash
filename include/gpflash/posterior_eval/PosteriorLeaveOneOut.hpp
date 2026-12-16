/**
 * PosteriorLeaveOneOut.hpp -- leave-one-out at every row of the posterior, and the prior the posterior was built on.
 *
 * Leaving row i out of Sigma gives, at the same hyperparameters and mean model weights,
 *
 *     f_val_train_i - mean_i = [Sigma^-1 r]_i / [Sigma^-1]_ii,   r = f_val_train - Basis hp_beta_vec
 *     var_i + D_i            = 1 / [Sigma^-1]_ii
 *
 * where mean_i and var_i are the posterior mean and variance at x_i given the other rows, and
 * D_i = Sigma_ii - sigma_k^2 k(x_i, x_i) is what Sigma's diagonal adds to the signal's: the noise variance and the
 * nugget. The second line is the Schur complement of Sigma's other rows, whose off-diagonal entries are sigma_k^2
 * K's, so var_i is the variance of the target function at x_i given the other rows, as the posterior variance is.
 * Sigma^-1 r is stored, and [Sigma^-1]_ii comes from one inverse of the factor, O(n_train^3 / 3), rather than n_train
 * refits. The mean model weights are held fixed, as conditioning holds them (PosteriorCondition.hpp), so this is not
 * universal Kriging's leave-one-out, which solves them again without the row.
 *
 * Every row counts: the training points, and the observations conditioned on since the build.
 */
#pragma once

#include <algorithm>  // std::max
#include <armadillo>

#include "gpflash/core/Errors.hpp"                          // the checks
#include "gpflash/inputs/HpVal.hpp"                         // calc_hp_kern_extra_ptr
#include "gpflash/kernels/KernelBase.hpp"                   // kernel::KernelBase
#include "gpflash/linear_algebra/RecursiveInv.hpp"          // recursive_trtri_lower
#include "gpflash/posterior_cache/PosteriorPrecompute.hpp"  // PosteriorPrecompute
#include "gpflash/posterior_eval/PosteriorEval.hpp"         // calc_kern_diag_post_val_vec, calc_scaled_post_points_mat
#include "gpflash/posterior_eval/PosteriorQuery.hpp"        // check_post_points, check_has_variance_data, the prior

namespace gpflash {

// Leave-one-out at every row: what the posterior of the other rows gives there.
struct LeaveOneOutResult {
    arma::vec residual_vec;  // (n_train) the row's value minus the mean the other rows give at its point
    arma::vec var_post_vec;  // (n_train) the target function's variance there, given the other rows
    // (n_train) what Sigma's diagonal adds to the signal's at the row: its noise variance and the nugget. var_post_vec
    // plus this is the variance of a new observation there.
    arma::vec nugget_noise_vec;
};

// The prior at a set of points: the mean model, and sigma_k^2 times the kernel, a symmetry model's included.
struct PriorResult {
    arma::vec mean_prior_vec;  // (n_post)
    arma::mat cov_prior_mat;   // (n_post, n_post)
};

namespace detail {

// D (n_train), Sigma's diagonal less the signal's: the squared row norms of the factor, less sigma_k^2 k(x_i, x_i).
// At least 0, which rounding could otherwise break where D is the nugget alone.
inline arma::vec calc_train_nugget_noise_vec(
        const kernel::KernelBase& kern_fun, const PosteriorPrecompute& post_precompute) {
    const arma::uword n_train = static_cast<arma::uword>(post_precompute.n_train);
    const arma::mat& buffer_mat = post_precompute.L_Sigma_factor.buffer_mat;
    arma::vec sigma_diag_vec(n_train, arma::fill::zeros);
    for (arma::uword i_col = 0; i_col < n_train; ++i_col)
        for (arma::uword i_row = i_col; i_row < n_train; ++i_row)
            sigma_diag_vec(i_row) += buffer_mat(i_row, i_col) * buffer_mat(i_row, i_col);
    const arma::vec kern_diag_val_vec = calc_kern_diag_post_val_vec(
            kern_fun,
            post_precompute,
            post_precompute.Ydot_nfeature_ntrain_mat,
            post_precompute.ydot_train_sq_norm_vec,
            calc_hp_kern_extra_ptr(post_precompute.hp_kern_extra_vec));
    return arma::clamp(sigma_diag_vec - post_precompute.hp_sig2_k * kern_diag_val_vec, 0.0, arma::datum::inf);
}

inline LeaveOneOutResult calc_leave_one_out_precompute(
        const kernel::KernelBase& kern_fun, const PosteriorPrecompute& post_precompute) {
    if (post_precompute.has_f_grad)
        throw ErrorInvalidInput(
                error_prefix("GpPosterior::calc_leave_one_out", "the posterior")
                + " is gradient-enhanced, whose points each own n_dim + 1 rows; leave-one-out of a gradient-enhanced "
                  "posterior is not supported.");
    check_has_variance_data(
            post_precompute,
            "GpPosterior::calc_leave_one_out",
            "Leave-one-out needs the factor: load a cache file saved with its variance data.");
    const arma::uword n_train = static_cast<arma::uword>(post_precompute.n_train);

    // Sigma^-1 = W^T W with W = L^-1 lower, so [Sigma^-1]_ii is the squared norm of W's column i, rows i on: one
    // triangular inverse, without the product that would form the rest of Sigma^-1.
    // W_mat_lower memory: IN a copy of the factor L, OUT W in the lower triangle.
    arma::mat W_mat_lower = post_precompute.L_Sigma_factor.buffer_mat.submat(0, 0, n_train - 1, n_train - 1);
    recursive_trtri_lower(
            W_mat_lower.memptr(),
            static_cast<arma::blas_int>(n_train),
            static_cast<int>(n_train),
            PERF_RECURSIVE_INV_BLOCK_SIZE);
    arma::vec sigma_inv_diag_vec(n_train, arma::fill::none);
    for (arma::uword i_col = 0; i_col < n_train; ++i_col) {
        const double* W_col_ptr = W_mat_lower.colptr(i_col);
        double sq_norm_val = 0.0;
        for (arma::uword i_row = i_col; i_row < n_train; ++i_row) sq_norm_val += W_col_ptr[i_row] * W_col_ptr[i_row];
        sigma_inv_diag_vec(i_col) = sq_norm_val;
    }

    LeaveOneOutResult leave_one_out_result;
    leave_one_out_result.residual_vec = post_precompute.lin_sol_sigma_residual_vec / sigma_inv_diag_vec;
    leave_one_out_result.nugget_noise_vec = calc_train_nugget_noise_vec(kern_fun, post_precompute);
    // At least 0, as the posterior variance is clamped (PosteriorEval.hpp): where the noise dominates, the difference
    // is rounding.
    leave_one_out_result.var_post_vec =
            arma::clamp(1.0 / sigma_inv_diag_vec - leave_one_out_result.nugget_noise_vec, 0.0, arma::datum::inf);
    check_all_finite_vals(leave_one_out_result.residual_vec, "LeaveOneOutResult::residual_vec", "calc_leave_one_out");
    check_all_non_negative_vals(
            leave_one_out_result.var_post_vec, "LeaveOneOutResult::var_post_vec", "calc_leave_one_out");
    return leave_one_out_result;
}

inline PriorResult eval_prior_precompute(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::mat& X_ndim_npost_mat) {
    check_post_points(X_ndim_npost_mat, post_precompute, /*check_finite=*/true, "X_ndim_npost_mat", "eval_prior");
    // No points, an empty result, as GpPosterior::eval gives; BLAS refuses the empty products below.
    if (X_ndim_npost_mat.n_cols == 0) return PriorResult{arma::vec(), arma::mat()};
    const double* hp_kern_extra_ptr = calc_hp_kern_extra_ptr(post_precompute.hp_kern_extra_vec);
    arma::vec ydot_post_sq_norm_vec;
    const arma::mat Ydot_nfeature_npost_mat =
            calc_scaled_post_points_mat(kern_fun, post_precompute, X_ndim_npost_mat, ydot_post_sq_norm_vec);

    PriorResult prior_result;
    arma::mat& cov_prior_mat = prior_result.cov_prior_mat;
    cov_prior_mat = calc_prior_block_mat(
            kern_fun,
            post_precompute,
            Ydot_nfeature_npost_mat,
            ydot_post_sq_norm_vec,
            Ydot_nfeature_npost_mat,
            ydot_post_sq_norm_vec,
            nullptr,
            nullptr);
    // The mirrored term's two halves round apart, so the mean of the matrix and its transpose makes it exactly
    // symmetric; the diagonal is the caller's to set (calc_prior_block_mat).
    cov_prior_mat = 0.5 * (cov_prior_mat + cov_prior_mat.t());
    cov_prior_mat.diag() = calc_kern_diag_post_val_vec(
            kern_fun, post_precompute, Ydot_nfeature_npost_mat, ydot_post_sq_norm_vec, hp_kern_extra_ptr);
    cov_prior_mat *= post_precompute.hp_sig2_k;
    prior_result.mean_prior_vec =
            post_precompute.mean_model.calc_prior_mean_val_vec(X_ndim_npost_mat, post_precompute.hp_beta_vec);
    return prior_result;
}

}  // namespace detail
}  // namespace gpflash
