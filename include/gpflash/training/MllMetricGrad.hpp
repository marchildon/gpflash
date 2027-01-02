/**
 * MllMetricGrad.hpp -- the MLL's derivative with respect to the metric M of a radial kernel's distance,
 *
 *   ||rdot_vec||^2 = r_vec^T M r_vec,   r_vec = x_i - x_j
 *
 * at M = I, which is hp_gamma_vec = 1. It is what a search over rotated and scaled inputs reads: with M = L L^T, L
 * lower triangular, the model of x is this one of z = L^T x and grad_z f = L^-1 grad_x f, and the n_f_grad points with
 * gradients add -n_f_grad ln|det L| to the MLL. Its derivative in L is then the lower triangle of
 * 2 L^-T d_mll_d_metric.
 *
 * d(MLL) = sum_lm d_mll_d_metric_lm dM_lm for a symmetric dM, with the data in z held. The noise on the gradients and
 * the nugget move with M as K's diagonal does: a point's gradient has the noise covariance sig2_f_grad M.
 *
 * Split the block Psi_blk(i, j) of a pair, Psi as in SigmaGrad.hpp, into its value-value entry p, its gradient-value
 * column a_vec, its value-gradient row b_vec^T and its gradient-gradient block Q_mat, each zero where a point has no
 * gradient. With c_1, c_2 and c_3 for c^(rdot), c^(rdot2) and c^(rdot3), the pair's share is hp_sig2_k times the
 * symmetric part of
 *
 *   (A r_vec / 2 + h_vec) r_vec^T - c_1 Q_mat
 *   A     = c_1 p + c_2 (a_vec - b_vec)^T r_vec - c_3 r_vec^T Q_mat r_vec - c_2 tr(Q_mat)
 *   h_vec = c_1 (a_vec - b_vec) - c_2 (Q_mat + Q_mat^T) r_vec
 *
 * The pairs' vectors g_ij = A r_vec / 2 + h_vec are summed per point, which leaves one matrix product with X:
 *
 *   sum_{i > j} g_ij (x_i - x_j)^T = H X^T,   column k of H: sum_{j < k} g_kj - sum_{i > k} g_ik
 *
 * and a point's own share is, with Q_mat from Psi_blk(i, i) and K's gradient-gradient diagonal block kern_diag_scale I,
 *
 *   (1 + eta) (hp_sig2_k kern_diag_scale + sig2_f_grad) Q_mat
 *
 * Between points without gradients only (A / 2) r_vec r_vec^T remains, and the pairs are summed by matrix products, in
 * O(n_train^2 n_dim) rather than O(n_train^2 n_dim^2). With w_ij = A / 2, W its strict lower triangle and X the points:
 *
 *   sum_{i > j} w_ij r_vec r_vec^T = X diag(w_sum_vec) X^T - (X W) X^T - X (X W)^T,   w_sum_i = sum_{j != i} w_ij
 */
#pragma once

#include <algorithm>  // std::min
#include <armadillo>
#include <cstddef>  // std::ptrdiff_t

#include "gpflash/assembly/SigmaGrad.hpp"         // calc_psi_val
#include "gpflash/core/Errors.hpp"                // ErrorNotImplemented, error_prefix
#include "gpflash/core/PerformanceConstants.hpp"  // PERF_*
#include "gpflash/core/Platform.hpp"              // GPFLASH_OMP_SIMD(_REDUCTION)
#include "gpflash/inputs/EigMaxUbMethod.hpp"      // EigMaxUbMethod
#include "gpflash/inputs/HpVal.hpp"               // HpVal
#include "gpflash/inputs/KernMatRowLayout.hpp"    // KernMatRowLayout
#include "gpflash/inputs/ModelOptions.hpp"        // ModelOptions
#include "gpflash/inputs/TrainingData.hpp"        // TrainingData
#include "gpflash/kernels/KernelBase.hpp"         // kernel::KernelBase

namespace gpflash {
namespace detail {

// Refuses a model whose metric derivative is not implemented.
inline void check_metric_grad_applies(
        const kernel::KernelBase& kern_fun,
        const HpVal& hp_val_struct,
        const ModelOptions& model_opts,
        const TrainingData& train_data,
        const KernMatRowLayout& kern_mat_row_layout,
        const char* caller) {
    const auto refuse_unless = [caller](const bool is_supported, const char* requirement) {
        if (!is_supported)
            throw ErrorNotImplemented(
                    error_prefix(caller, "the derivative with respect to the metric") + " needs " + requirement + ".");
    };
    refuse_unless(kern_fun.is_radial(), "one radial kernel: sq_exp, matern_5_2, matern_3_2 or rat_quad");
    refuse_unless(!model_opts.symmetry_spec.is_on(), "a model without symmetry");
    refuse_unless(arma::all(hp_val_struct.hp_gamma_vec == 1.0), "every hp_gamma_vec entry to be 1; scale the inputs");
    refuse_unless(
            model_opts.kmat_eig_max_ub_method == EigMaxUbMethod::Trace,
            "ModelOptions::kmat_eig_max_ub_method = Trace, whose nugget does not depend on the metric");
    refuse_unless(
            arma::all(model_opts.mean_model_degree_vec == 0) && model_opts.mean_model_power_ndim_nterm_mat.is_empty(),
            "a constant or zero mean model");
    if (!kern_mat_row_layout.has_f_grad()) return;

    refuse_unless(
            kern_mat_row_layout.n_der == kern_mat_row_layout.n_dim && kern_mat_row_layout.der_input_map().is_identity(),
            "the gradient in every input, in their order, at each point that has one");
    refuse_unless(!train_data.sig2_f_grad.has_sig2_vec(), "one noise variance for the whole gradient");
}

// Reads one point pair's Psi block and the factors between the two points from the memory add_mll_hp_grad_inplace
// leaves: Sigma^-1 lower with diag, the kernel's factors strict upper.
struct MetricGradPairs {
    const KernMatRowLayout& kern_mat_row_layout;
    const arma::vec& lin_sol_sigma_residual_vec;
    const arma::mat& Sigma_inv_mat_lower;

    // Psi's entry at rows idx_row >= idx_col.
    double calc_psi(const int idx_row, const int idx_col) const {
        return calc_psi_val(
                lin_sol_sigma_residual_vec(idx_row),
                lin_sol_sigma_residual_vec(idx_col),
                Sigma_inv_mat_lower(idx_row, idx_col));
    }

    // Adds the share of the points idx_point_i > idx_point_j, of which j has a gradient, before the symmetric part is
    // taken and without hp_sig2_k: g_ij to H_mat (file header), and -c_1 Q_mat to G_mat. The scratch vectors have n_dim
    // entries.
    void add_pair(
            const int idx_point_i,
            const int idx_point_j,
            const arma::vec& r_vec,
            arma::vec& ab_diff_vec,
            arma::vec& Q_sym_r_vec,
            arma::mat& G_mat,
            arma::mat& H_mat) const {
        const int n_dim = kern_mat_row_layout.n_dim;
        const int n_below = kern_mat_row_layout.n_train - 1 - idx_point_j;
        const int i_below = idx_point_i - idx_point_j - 1;
        const int idx_col_factor = kern_mat_row_layout.idx_col_factor(idx_point_j);
        const int idx_row_i = kern_mat_row_layout.idx_val_row(idx_point_i);
        const int idx_row_j = kern_mat_row_layout.idx_val_row(idx_point_j);
        const double c_1 = Sigma_inv_mat_lower(i_below, idx_col_factor);
        double A_val = c_1 * calc_psi(idx_row_i, idx_row_j);
        const double c_2 = Sigma_inv_mat_lower(i_below, idx_col_factor + 1);
        const bool has_both = kern_mat_row_layout.is_point_w_der(idx_point_i);
        for (int i_dim = 0; i_dim < n_dim; ++i_dim)
            ab_diff_vec(i_dim) = (has_both ? calc_psi(idx_row_i + 1 + i_dim, idx_row_j) : 0.0)
                    - calc_psi(idx_row_i, idx_row_j + 1 + i_dim);
        A_val += c_2 * arma::dot(ab_diff_vec, r_vec);
        Q_sym_r_vec.zeros();
        if (has_both) {
            const double c_3 = Sigma_inv_mat_lower(n_below + i_below, idx_col_factor);
            double trace_Q = 0.0;
            const double* r_ptr = r_vec.memptr();
            const double* lin_sol_ptr = lin_sol_sigma_residual_vec.memptr() + idx_row_i + 1;
            double* Q_sym_r_ptr = Q_sym_r_vec.memptr();
            for (int i_col = 0; i_col < n_dim; ++i_col) {
                const double* Sigma_inv_ptr = Sigma_inv_mat_lower.colptr(idx_row_j + 1 + i_col) + idx_row_i + 1;
                const double lin_sol_col = lin_sol_sigma_residual_vec(idx_row_j + 1 + i_col);
                const double r_col = r_ptr[i_col];
                double* G_col_ptr = G_mat.colptr(i_col);
                double Q_col_r_val = 0.0;
                GPFLASH_OMP_SIMD_REDUCTION(+ : Q_col_r_val)
                for (int i_row = 0; i_row < n_dim; ++i_row) {
                    const double Q_val = calc_psi_val(lin_sol_ptr[i_row], lin_sol_col, Sigma_inv_ptr[i_row]);
                    Q_sym_r_ptr[i_row] += Q_val * r_col;
                    Q_col_r_val += Q_val * r_ptr[i_row];
                    G_col_ptr[i_row] -= c_1 * Q_val;
                }
                Q_sym_r_ptr[i_col] += Q_col_r_val;
                trace_Q += calc_psi_val(lin_sol_ptr[i_col], lin_sol_col, Sigma_inv_ptr[i_col]);
            }
            // r^T Q r is half of r^T (Q + Q^T) r.
            A_val -= 0.5 * c_3 * arma::dot(r_vec, Q_sym_r_vec) + c_2 * trace_Q;
        }
        double* H_col_i_ptr = H_mat.colptr(idx_point_i);
        double* H_col_j_ptr = H_mat.colptr(idx_point_j);
        GPFLASH_OMP_SIMD
        for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
            const double g_val = 0.5 * A_val * r_vec[i_dim] + c_1 * ab_diff_vec[i_dim] - c_2 * Q_sym_r_vec[i_dim];
            H_col_i_ptr[i_dim] += g_val;
            H_col_j_ptr[i_dim] -= g_val;
        }
    }

    // The shares of every pair of points without gradients, summed as the file header states: symmetric, without
    // hp_sig2_k. The points come last in the row order, each with its one row. W is formed a few columns at a time.
    arma::mat calc_f_val_pair_sum_mat(const arma::mat& X_ndim_ntrain_mat) const {
        const int n_train = kern_mat_row_layout.n_train;
        const int idx_point_begin = kern_mat_row_layout.n_train_w_der;
        const int n_point = n_train - idx_point_begin;
        const int n_dim = kern_mat_row_layout.n_dim;
        if (n_point < 2) return arma::mat(n_dim, n_dim, arma::fill::zeros);

        // Only differences of points enter; about their mean, the terms that cancel stay as small as they can be.
        arma::mat X_mat = X_ndim_ntrain_mat.tail_cols(n_point);
        X_mat.each_col() -= arma::vec(arma::mean(X_mat, 1));
        arma::mat XW_mat(n_dim, n_point, arma::fill::none);
        arma::vec w_sum_vec(n_point, arma::fill::zeros);
        arma::mat W_mat(n_point, std::min(n_point, PERF_GRAD_COL_BLOCK), arma::fill::none);

        for (int idx_begin = 0; idx_begin < n_point; idx_begin += PERF_GRAD_COL_BLOCK) {
            const int n_col = std::min(PERF_GRAD_COL_BLOCK, n_point - idx_begin);
            const int n_row = n_point - idx_begin;
            arma::mat W_blk_mat(W_mat.memptr(), n_row, n_col, /*copy_aux_mem=*/false, /*strict=*/true);
            for (int i_col = 0; i_col < n_col; ++i_col) {
                const int idx_point_j = idx_point_begin + idx_begin + i_col;
                const int idx_row_j = kern_mat_row_layout.idx_val_row(idx_point_j);
                const int n_below = n_train - 1 - idx_point_j;
                const double* c_1_ptr = Sigma_inv_mat_lower.colptr(kern_mat_row_layout.idx_col_factor(idx_point_j));
                const double* Sigma_inv_ptr = Sigma_inv_mat_lower.colptr(idx_row_j) + idx_row_j + 1;
                const double* lin_sol_ptr = lin_sol_sigma_residual_vec.memptr() + idx_row_j + 1;
                const double lin_sol_j = lin_sol_sigma_residual_vec(idx_row_j);
                double* w_ptr = W_blk_mat.colptr(i_col);
                std::fill(w_ptr, w_ptr + i_col + 1, 0.0);
                w_ptr += i_col + 1;
                double* w_sum_ptr = w_sum_vec.memptr() + idx_begin + i_col + 1;
                double w_col_sum = 0.0;
                GPFLASH_OMP_SIMD_REDUCTION(+ : w_col_sum)
                for (int i_below = 0; i_below < n_below; ++i_below) {
                    const double w_val = 0.5 * c_1_ptr[i_below]
                            * calc_psi_val(lin_sol_ptr[i_below], lin_sol_j, Sigma_inv_ptr[i_below]);
                    w_ptr[i_below] = w_val;
                    w_sum_ptr[i_below] += w_val;
                    w_col_sum += w_val;
                }
                w_sum_vec(idx_begin + i_col) += w_col_sum;
            }
            XW_mat.cols(idx_begin, idx_begin + n_col - 1) = X_mat.tail_cols(n_row) * W_blk_mat;
        }
        // (X diag(w_sum_vec) / 2 - X W) X^T plus its transpose.
        XW_mat = 0.5 * (X_mat.each_row() % w_sum_vec.t()) - XW_mat;
        const arma::mat half_sum_mat = XW_mat * X_mat.t();
        return half_sum_mat + half_sum_mat.t();
    }
};

// d_mll_d_metric_ndim_ndim_mat (file header), for a model check_metric_grad_applies accepts. X_ndim_ntrain_mat is in
// the rows' order. Chunks of the columns of the points with gradients run in parallel, each with its own sum, added in
// chunk order so that this part is the same at any thread count.
inline arma::mat calc_d_mll_d_metric_mat(
        const kernel::KernelBase& kern_fun,
        const arma::mat& X_ndim_ntrain_mat,
        const KernMatRowLayout& kern_mat_row_layout,
        const arma::vec& lin_sol_sigma_residual_vec,
        const arma::mat& Sigma_inv_mat_lower,
        const arma::vec& noise_var_vec,
        const double kmat_eta,
        const double hp_sig2_k) {
    const int n_dim = kern_mat_row_layout.n_dim;
    const int n_train = kern_mat_row_layout.n_train;
    const MetricGradPairs pairs{kern_mat_row_layout, lin_sol_sigma_residual_vec, Sigma_inv_mat_lower};
    // The points with gradients, against every later point.
    const int n_point_col = std::min(kern_mat_row_layout.n_train_w_der, n_train - 1);
    // A chunk of at least PERF_OMP_POINT_COL_CHUNK columns keeps the sums below smaller than Sigma^-1.
    const int n_col_per_chunk = std::max(
            PERF_OMP_POINT_COL_CHUNK, (n_point_col + PERF_METRIC_GRAD_N_CHUNK_MAX - 1) / PERF_METRIC_GRAD_N_CHUNK_MAX);
    const int n_chunk = (n_point_col + n_col_per_chunk - 1) / n_col_per_chunk;
    // Allocated before the region opens, since an exception escaping an OpenMP block terminates.
    arma::cube G_ndim_ndim_nchunk_cube(n_dim, n_dim, n_chunk, arma::fill::zeros);
    arma::cube H_ndim_ntrain_nchunk_cube(n_dim, n_train, n_chunk, arma::fill::zeros);
    arma::cube scratch_ndim_3_nchunk_cube(n_dim, 3, n_chunk, arma::fill::none);

#pragma omp parallel for schedule(dynamic, 1) if (kern_mat_row_layout.n_row() >= gpflash::PERF_OMP_MIN_N_POINT)
    for (int i_chunk = 0; i_chunk < n_chunk; ++i_chunk) {
        const auto make_scratch_vec = [&](const int i_col) {
            return arma::vec(
                    scratch_ndim_3_nchunk_cube.slice_memptr(i_chunk) + static_cast<std::ptrdiff_t>(i_col) * n_dim,
                    n_dim,
                    /*copy_aux_mem=*/false,
                    /*strict=*/true);
        };
        arma::vec r_vec = make_scratch_vec(0), ab_diff_vec = make_scratch_vec(1), Q_sym_r_vec = make_scratch_vec(2);
        arma::mat G_mat(
                G_ndim_ndim_nchunk_cube.slice_memptr(i_chunk), n_dim, n_dim, /*copy_aux_mem=*/false, /*strict=*/true);
        arma::mat H_mat(
                H_ndim_ntrain_nchunk_cube.slice_memptr(i_chunk),
                n_dim,
                n_train,
                /*copy_aux_mem=*/false,
                /*strict=*/true);
        const int idx_point_end = std::min(n_point_col, (i_chunk + 1) * n_col_per_chunk);
        for (int idx_point_j = i_chunk * n_col_per_chunk; idx_point_j < idx_point_end; ++idx_point_j) {
            for (int idx_point_i = idx_point_j + 1; idx_point_i < n_train; ++idx_point_i) {
                for (int i_dim = 0; i_dim < n_dim; ++i_dim)
                    r_vec(i_dim) = X_ndim_ntrain_mat(i_dim, idx_point_i) - X_ndim_ntrain_mat(i_dim, idx_point_j);
                pairs.add_pair(idx_point_i, idx_point_j, r_vec, ab_diff_vec, Q_sym_r_vec, G_mat, H_mat);
            }
        }
    }
    arma::mat G_mat(n_dim, n_dim, arma::fill::zeros);
    if (n_chunk > 0) {
        for (int i_chunk = 0; i_chunk < n_chunk; ++i_chunk) G_mat += G_ndim_ndim_nchunk_cube.slice(i_chunk);
        for (int i_chunk = 1; i_chunk < n_chunk; ++i_chunk)
            H_ndim_ntrain_nchunk_cube.slice(0) += H_ndim_ntrain_nchunk_cube.slice(i_chunk);
        // H's columns sum to zero, so X may be taken about its mean, which keeps the terms that cancel small.
        arma::mat X_centered_mat = X_ndim_ntrain_mat;
        X_centered_mat.each_col() -= arma::vec(arma::mean(X_centered_mat, 1));
        G_mat += H_ndim_ntrain_nchunk_cube.slice(0) * X_centered_mat.t();
    }
    // The pair (j, i) gives the transpose of what (i, j) does, so the two add up to twice the symmetric part.
    arma::mat d_mll_d_metric_mat = hp_sig2_k * (G_mat + G_mat.t());
    d_mll_d_metric_mat += (2.0 * hp_sig2_k) * pairs.calc_f_val_pair_sum_mat(X_ndim_ntrain_mat);

    const double kern_diag_var = kern_mat_row_layout.has_f_grad() ? hp_sig2_k * kern_fun.calc_f_grad_diag_scale() : 0.0;
    for (int idx_point = 0; idx_point < kern_mat_row_layout.n_train_w_der; ++idx_point) {
        const int idx_row = kern_mat_row_layout.idx_val_row(idx_point) + 1;
        const double diag_scale = (1.0 + kmat_eta) * (kern_diag_var + noise_var_vec(idx_row));
        for (int i_col = 0; i_col < n_dim; ++i_col) {
            for (int i_row = i_col; i_row < n_dim; ++i_row) {
                const double diag_blk_val = diag_scale * pairs.calc_psi(idx_row + i_row, idx_row + i_col);
                d_mll_d_metric_mat(i_row, i_col) += diag_blk_val;
                if (i_row != i_col) d_mll_d_metric_mat(i_col, i_row) += diag_blk_val;
            }
        }
    }
    return d_mll_d_metric_mat;
}

}  // namespace detail
}  // namespace gpflash
