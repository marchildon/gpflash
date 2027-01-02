/**
 * PosteriorLeaveOneOut.hpp -- leave-one-out at every point of the posterior, and the prior the posterior was built on.
 *
 * A point is left out whole, its value and its derivatives, since its own derivatives would otherwise predict its
 * value. With i its rows of Sigma, r = f_data_train - Basis hp_beta_vec, and P = [Sigma^-1]_ii, leaving them out
 * gives, at the same hyperparameters and mean model weights,
 *
 *     r_i - mean_i = P^-1 [Sigma^-1 r]_i
 *     cov_i + D_i  = P^-1
 *
 * where mean_i and cov_i are the posterior mean of the residual and the posterior covariance at those rows given the
 * others, and D_i is what Sigma's diagonal adds to the signal's: the noise variance and the nugget. The second line is
 * the Schur complement of Sigma's other rows, whose off-diagonal entries are sigma_k^2 K's. The results are the value
 * row's: with z the first column of P^-1, the residual is z^T [Sigma^-1 r]_i and the variance plus D is z_0. A point
 * without derivatives has one row, so P is a scalar.
 *
 * Sigma^-1 r is stored, and every P comes from one inverse of the factor, O(n_row^3 / 3), rather than n_train refits.
 * The mean model weights are held fixed, as conditioning holds them (PosteriorCondition.hpp), so this is not universal
 * Kriging's leave-one-out, which solves them again without the point.
 *
 * Every point counts: the training points, in TrainingData's order, then the observations conditioned on since the
 * build.
 */
#pragma once

#include <algorithm>  // std::fill_n, std::max, std::min
#include <armadillo>

#include "gpflash/core/Errors.hpp"                   // the checks
#include "gpflash/core/PerformanceConstants.hpp"     // PERF_*
#include "gpflash/core/Platform.hpp"                 // GPFLASH_SIMD_CLONES
#include "gpflash/core/ThreadLimit.hpp"              // ScopedThreadLimit, calc_n_thread_train, calc_n_thread_post_var
#include "gpflash/kernels/KernelBase.hpp"            // kernel::KernelBase
#include "gpflash/linear_algebra/BlasLapack.hpp"     // gpflash::blas
#include "gpflash/linear_algebra/Cholesky.hpp"       // factorize_chol_inplace and its solves
#include "gpflash/linear_algebra/InnerProducts.hpp"  // calc_dot_prod_simd
#include "gpflash/linear_algebra/RecursiveInv.hpp"   // recursive_trtri_lower
#include "gpflash/posterior_cache/PosteriorPrecompute.hpp"  // PosteriorPrecompute
#include "gpflash/posterior_eval/PosteriorEval.hpp"         // calc_kern_diag_post_val_vec, calc_scaled_post_points_mat
#include "gpflash/posterior_eval/PosteriorQuery.hpp"        // check_post_points, check_has_variance_data, the prior

namespace gpflash {

// Leave-one-out at every point: what the posterior of the other points gives there.
struct LeaveOneOutResult {
    arma::vec residual_vec;  // (n_train) the point's value minus the mean the other points give there
    arma::vec var_post_vec;  // (n_train) the target function's variance there, given the other points
    // (n_train) the value's noise variance and nugget, so s^2 = var_post_vec + nugget_noise_vec is the variance of a
    // new observation there.
    arma::vec nugget_noise_vec;

    // Two scores of the prediction, against s^2.
    arma::vec standardized_residual_vec;   // (n_train) residual / s, a standard normal draw where the model is right
    arma::vec log_predictive_density_vec;  // (n_train) log N(residual; 0, s^2), higher for a better prediction
};

// The prior at a set of points: the mean model, and sigma_k^2 times the kernel, a symmetry model's included.
struct PriorResult {
    arma::vec mean_prior_vec;  // (n_post)
    arma::mat cov_prior_mat;   // (n_post, n_post)
};

namespace detail {

// Adds the squares of x_ptr's entries idx_begin to idx_end - 1 to sum_ptr's.
GPFLASH_SIMD_CLONES inline void add_squares_inplace(
        const double* GPFLASH_RESTRICT x_ptr,
        const arma::uword idx_begin,
        const arma::uword idx_end,
        double* GPFLASH_RESTRICT sum_ptr) {
    GPFLASH_OMP_SIMD
    for (arma::uword i = idx_begin; i < idx_end; ++i) sum_ptr[i] += x_ptr[i] * x_ptr[i];
}

// Sigma's diagonal (n_row), the squared row norms of its factor.
inline arma::vec calc_sigma_diag_vec(const PosteriorPrecompute& post_precompute) {
    const arma::uword n_row = static_cast<arma::uword>(post_precompute.kern_mat_row_layout.n_row());
    const arma::mat& buffer_mat = post_precompute.L_Sigma_factor.buffer_mat;
    arma::vec sigma_diag_nrow_vec(n_row, arma::fill::zeros);
    // Each thread sums its own chunk of rows, column by column, so the sums round alike at any thread count.
    double* sigma_diag_ptr = sigma_diag_nrow_vec.memptr();
    const int n_row_chunk = static_cast<int>((n_row + PERF_LOO_ROW_CHUNK - 1) / PERF_LOO_ROW_CHUNK);
#pragma omp parallel for schedule(dynamic, 1) if (n_row >= static_cast <arma::uword>(PERF_OMP_MIN_N_POINT))
    for (int i_row_chunk = 0; i_row_chunk < n_row_chunk; ++i_row_chunk) {
        const arma::uword idx_row_begin = static_cast<arma::uword>(i_row_chunk) * PERF_LOO_ROW_CHUNK;
        const arma::uword idx_row_end = std::min<arma::uword>(n_row, idx_row_begin + PERF_LOO_ROW_CHUNK);
        for (arma::uword i_col = 0; i_col < idx_row_end; ++i_col)
            add_squares_inplace(buffer_mat.colptr(i_col), std::max(i_col, idx_row_begin), idx_row_end, sigma_diag_ptr);
    }
    return sigma_diag_nrow_vec;
}

// D (n_train) at the value rows, Sigma's diagonal less the signal's, sigma_k^2 k(x_i, x_i). At least 0, which rounding
// could otherwise break where D is the nugget alone.
inline arma::vec calc_train_nugget_noise_vec(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::vec& sigma_diag_nrow_vec) {
    const KernMatRowLayout& kern_mat_row_layout = post_precompute.kern_mat_row_layout;
    arma::vec sigma_diag_vec(kern_mat_row_layout.n_train, arma::fill::none);
    for (int i_train = 0; i_train < kern_mat_row_layout.n_train; ++i_train)
        sigma_diag_vec(i_train) = sigma_diag_nrow_vec(kern_mat_row_layout.idx_val_row(i_train));
    const arma::vec kern_diag_val_vec = calc_kern_diag_post_val_vec(
            kern_fun,
            post_precompute,
            post_precompute.Ydot_nfeature_ntrain_mat,
            post_precompute.ydot_train_sq_norm_vec);
    return arma::clamp(sigma_diag_vec - post_precompute.hp_sig2_k * kern_diag_val_vec, 0.0, arma::datum::inf);
}

inline LeaveOneOutResult calc_leave_one_out_precompute(
        const kernel::KernelBase& kern_fun, const PosteriorPrecompute& post_precompute) {
    check_has_variance_data(
            post_precompute,
            "GpPosterior::calc_leave_one_out",
            "Leave-one-out needs the factor: load a cache file saved with its variance data.");
    const KernMatRowLayout& kern_mat_row_layout = post_precompute.kern_mat_row_layout;
    const arma::uword n_train = static_cast<arma::uword>(kern_mat_row_layout.n_train);
    const arma::uword n_row = static_cast<arma::uword>(kern_mat_row_layout.n_row());
    const ScopedThreadLimit thread_limit(calc_n_thread_train(kern_mat_row_layout.n_row()));

    // Sigma^-1 = W^T W with W = L^-1 lower, so an entry of Sigma^-1 is the dot product of two columns of W from the
    // later one's diagonal on: one triangular inverse, without the product that would form the rest of Sigma^-1.
    // W_mat_lower memory: IN a copy of the factor L, OUT W in the lower triangle.
    arma::mat W_mat_lower = post_precompute.L_Sigma_factor.buffer_mat.submat(0, 0, n_row - 1, n_row - 1);
    recursive_trtri_lower(
            W_mat_lower.memptr(),
            static_cast<arma::blas_int>(n_row),
            static_cast<int>(n_row),
            PERF_RECURSIVE_INV_BLOCK_SIZE);
    LeaveOneOutResult leave_one_out_result;
    leave_one_out_result.residual_vec.set_size(n_train);
    arma::vec var_obs_vec(n_train, arma::fill::none);  // s^2, z_0 in the file header
    const arma::vec& lin_sol_vec = post_precompute.lin_sol_sigma_residual_vec;
    const arma::uword n_row_blk = static_cast<arma::uword>(kern_mat_row_layout.n_row_per_point_w_der());
    // Every point's diagonal block of Sigma^-1, P = W_blk^T W_blk with W_blk its columns of W from its first row on.
    // Formed in parallel, then factorized one after the other, since that can raise.
    const int n_train_w_der = kern_mat_row_layout.n_train_w_der;
    arma::cube P_cube(n_row_blk, n_row_blk, static_cast<arma::uword>(n_train_w_der), arma::fill::none);
    arma::vec sigma_inv_diag_vec(n_train, arma::fill::none);  // at the value rows of the points without derivatives
    const int n_thread = (n_row >= static_cast<arma::uword>(PERF_OMP_MIN_N_POINT)) ? calc_n_thread_calling_blas() : 1;
    // One thread per BLAS call, as in calc_mean_post_val_vec_in_blocks.
    const ScopedThreadLimit thread_limit_blk(n_thread);
#pragma omp parallel for schedule(guided) if (n_thread > 1) num_threads(n_thread)
    for (int i_train = 0; i_train < static_cast<int>(n_train); ++i_train) {
        const arma::uword idx_val_row = static_cast<arma::uword>(kern_mat_row_layout.idx_val_row(i_train));
        double* W_blk_ptr = W_mat_lower.colptr(idx_val_row) + idx_val_row;
        if (i_train >= n_train_w_der) {
            const std::ptrdiff_t n_below = static_cast<std::ptrdiff_t>(n_row - idx_val_row);
            sigma_inv_diag_vec(i_train) = calc_dot_prod_simd(W_blk_ptr, W_blk_ptr, n_below);
            continue;
        }
        // A small block costs less by its entries than by the call to DSYRK.
        if (n_row_blk <= PERF_LOO_BLK_ENTRY_MAX) {
            for (arma::uword i_col = 0; i_col < n_row_blk; ++i_col)
                for (arma::uword i_row = i_col; i_row < n_row_blk; ++i_row)
                    P_cube(i_row, i_col, static_cast<arma::uword>(i_train)) = calc_dot_prod_simd(
                            W_blk_ptr + i_col * n_row + i_row,
                            W_blk_ptr + i_row * n_row + i_row,
                            static_cast<std::ptrdiff_t>(n_row - idx_val_row - i_row));
            continue;
        }
        // The block's strict upper triangle still holds the factor's buffer, which DSYRK would read as W's.
        for (arma::uword i_col = 1; i_col < n_row_blk; ++i_col) std::fill_n(W_blk_ptr + i_col * n_row, i_col, 0.0);
        const char uplo = 'L', trans = 'T';
        const arma::blas_int N = static_cast<arma::blas_int>(n_row_blk);
        const arma::blas_int K = static_cast<arma::blas_int>(n_row - idx_val_row);
        const arma::blas_int LDA = static_cast<arma::blas_int>(n_row);
        gpflash::blas::syrk(uplo, trans, N, K, 1.0, W_blk_ptr, LDA, 0.0, P_cube.slice_memptr(i_train), N);
    }

    arma::vec z_vec(n_row_blk, arma::fill::none);  // P^-1 e_0
    for (arma::uword i_train = 0; i_train < n_train; ++i_train) {
        const int idx_point = static_cast<int>(i_train);
        const arma::uword idx_val_row = static_cast<arma::uword>(kern_mat_row_layout.idx_val_row(idx_point));
        if (!kern_mat_row_layout.is_point_w_der(idx_point)) {
            leave_one_out_result.residual_vec(i_train) = lin_sol_vec(idx_val_row) / sigma_inv_diag_vec(i_train);
            var_obs_vec(i_train) = 1.0 / sigma_inv_diag_vec(i_train);
            continue;
        }
        // P_mat_lower memory: IN P's lower triangle, OUT its Cholesky factor.
        arma::mat P_mat_lower(P_cube.slice_memptr(i_train), n_row_blk, n_row_blk, /*copy_aux_mem=*/false, true);
        factorize_chol_inplace(P_mat_lower, "GpPosterior::calc_leave_one_out/dpotrf");
        z_vec.zeros();
        z_vec(0) = 1.0;
        solve_chol_forward_vec_inplace(P_mat_lower, z_vec);
        solve_chol_transpose_vec_inplace(P_mat_lower, z_vec);
        leave_one_out_result.residual_vec(i_train) =
                arma::dot(z_vec, lin_sol_vec.subvec(idx_val_row, arma::size(z_vec)));
        var_obs_vec(i_train) = z_vec(0);
    }

    leave_one_out_result.nugget_noise_vec =
            calc_train_nugget_noise_vec(kern_fun, post_precompute, calc_sigma_diag_vec(post_precompute));
    // At least 0, as the posterior variance is clamped (PosteriorEval.hpp): where the noise dominates, the difference
    // is rounding.
    leave_one_out_result.var_post_vec =
            arma::clamp(var_obs_vec - leave_one_out_result.nugget_noise_vec, 0.0, arma::datum::inf);
    leave_one_out_result.standardized_residual_vec = leave_one_out_result.residual_vec / arma::sqrt(var_obs_vec);
    leave_one_out_result.log_predictive_density_vec = -0.5
            * (arma::log(2.0 * arma::datum::pi * var_obs_vec)
               + arma::square(leave_one_out_result.standardized_residual_vec));
    if (kern_mat_row_layout.idx_point_given_ptr) {
        for (arma::vec* result_vec_ptr :
             {&leave_one_out_result.residual_vec,
              &leave_one_out_result.var_post_vec,
              &leave_one_out_result.nugget_noise_vec,
              &leave_one_out_result.standardized_residual_vec,
              &leave_one_out_result.log_predictive_density_vec}) {
            const arma::vec row_order_vec = *result_vec_ptr;
            for (arma::uword i_train = 0; i_train < n_train; ++i_train)
                (*result_vec_ptr)(kern_mat_row_layout.idx_point_given(i_train)) = row_order_vec(i_train);
        }
    }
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
    const ScopedThreadLimit thread_limit(
            calc_n_thread_post_var(static_cast<std::ptrdiff_t>(X_ndim_npost_mat.n_cols * X_ndim_npost_mat.n_cols)));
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
            /*kern_common_rdot_na_nc_mat_out=*/nullptr,
            /*kern_common_rdot_mirror_na_nc_mat_out=*/nullptr);
    // The mirrored term's two halves round apart, so the mean of the matrix and its transpose makes it exactly
    // symmetric; the diagonal is the caller's to set (calc_prior_block_mat).
    cov_prior_mat = 0.5 * (cov_prior_mat + cov_prior_mat.t());
    cov_prior_mat.diag() =
            calc_kern_diag_post_val_vec(kern_fun, post_precompute, Ydot_nfeature_npost_mat, ydot_post_sq_norm_vec);
    cov_prior_mat *= post_precompute.hp_sig2_k;
    prior_result.mean_prior_vec =
            post_precompute.mean_model.calc_prior_mean_val_vec(X_ndim_npost_mat, post_precompute.hp_beta_vec);
    return prior_result;
}

}  // namespace detail
}  // namespace gpflash
