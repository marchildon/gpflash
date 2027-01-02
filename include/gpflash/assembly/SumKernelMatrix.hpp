/**
 * SumKernelMatrix.hpp -- the kernel matrix of a sum of products of kernels, gradient-free or gradient-enhanced, with
 * or without symmetry.
 *
 * K is filled a point column at a time, each evaluated term adding scale_e times its own blocks (PairRun.hpp):
 *
 *     K_blk(i, j) = k [ 1   -g^T ] [ 1    ]
 *                     [ g   -H   ] [    S ]
 *
 * with S the mirror's signs for a mirrored term and I otherwise. Only the derivatives that are given have rows and
 * columns.
 */
#pragma once

#include <algorithm>  // std::copy_n, std::fill_n
#include <armadillo>
#include <cstddef>  // std::ptrdiff_t
#include <vector>

#include "gpflash/core/PerformanceConstants.hpp"  // PERF_*
#include "gpflash/core/Platform.hpp"              // the OpenMP helpers
#include "gpflash/kernels/sum_of_products/BoundSumOfProducts.hpp"
#include "gpflash/kernels/sum_of_products/PairRun.hpp"

namespace gpflash {
namespace detail {

// prod_stationary of every evaluated term at every pair of training points, kept so that the MLL gradient evaluates no
// exponential again. The first term's pairs below the diagonal are in the strict upper triangle of K's buffer, which
// the factorization leaves alone.
struct SumTermValues {
    arma::mat diag_ntrain_nevalterm_mat;  // the pairs (j, j)
    arma::mat below_npair_nfurther_mat;   // the terms after the first, column after column of the lower triangle

    bool is_empty() const { return diag_ntrain_nevalterm_mat.is_empty(); }

    void set_size(const int n_train, const int n_eval_term) {
        const arma::uword n_train_uword = static_cast<arma::uword>(n_train);
        diag_ntrain_nevalterm_mat.set_size(n_train_uword, n_eval_term);
        below_npair_nfurther_mat.set_size(n_train_uword * (n_train_uword - 1) / 2, n_eval_term - 1);
    }

    // The n_train - 1 - idx_col values of the pairs (i, idx_col), i > idx_col.
    double* calc_below_diag_ptr(arma::mat& Buffer_mat, const int idx_eval_term, const int idx_col) {
        return const_cast<double*>(
                static_cast<const SumTermValues*>(this)->calc_below_diag_ptr(Buffer_mat, idx_eval_term, idx_col));
    }
    const double* calc_below_diag_ptr(const arma::mat& Buffer_mat, const int idx_eval_term, const int idx_col) const {
        if (idx_eval_term == 0) return Buffer_mat.colptr(Buffer_mat.n_cols - 1 - idx_col);
        const std::ptrdiff_t n_train = static_cast<std::ptrdiff_t>(diag_ntrain_nevalterm_mat.n_rows);
        const std::ptrdiff_t n_earlier_col = idx_col;
        return below_npair_nfurther_mat.colptr(idx_eval_term - 1) + n_earlier_col * (n_train - 1)
                - n_earlier_col * (n_earlier_col - 1) / 2;
    }
};

// Adds scale k [1, -g^T; g, -H] diag(1, S) for each pair (i, j) of the run to point column j, whose value column starts
// at the diagonal entry blk_col_ptr. The run starts at i = j, whose block fills its lower triangle alone.
// prod_stationary is the whole term: a gradient-enhanced model has no inner-product factors.
class SumBlockFill {
   public:
    explicit SumBlockFill(const int n_der)
            : g_vec_(n_der), hessian_nder_nder_mat_(n_der, n_der), sign_vec_(n_der, arma::fill::ones) {}

    GPFLASH_SIMD_CLONES void add_blocks(
            const kernel::BoundSumOfProducts& bound,
            const kernel::EvalTerm& eval_term,
            const kernel::PairRun& pair_run,
            const double* prod_stationary_ptr,
            const int idx_point_col,
            double* blk_col_ptr) {
        const KernMatRowLayout& layout = bound.kern_mat_row_layout;
        const std::ptrdiff_t n_row = layout.n_row();
        const int n_der = layout.n_der;
        sign_vec_.ones();
        if (eval_term.is_mirrored)
            for (int i_der = 0; i_der < n_der; ++i_der)
                sign_vec_(i_der) = bound.mirror_sign_vec(layout.idx_dim_of_der(i_der));

        std::ptrdiff_t idx_row = 0;
        for (std::ptrdiff_t i_pair = 0; i_pair < pair_run.n_pair(); ++i_pair) {
            const bool is_row_w_der = layout.is_point_w_der(idx_point_col + static_cast<int>(i_pair));
            const bool is_diag_blk = i_pair == 0;
            const double scaled_kern_val = eval_term.scale * prod_stationary_ptr[i_pair];
            // A pair so far apart that its value is 0 adds nothing, and its H may overflow.
            if (scaled_kern_val != 0.0 && eval_term.n_factor() == 1) {
                add_one_factor_block(
                        eval_term,
                        pair_run,
                        i_pair,
                        scaled_kern_val,
                        is_row_w_der,
                        is_diag_blk,
                        n_row,
                        blk_col_ptr + idx_row);
            } else if (scaled_kern_val != 0.0) {
                fill_g_and_hessian(eval_term, pair_run, i_pair, is_row_w_der);
                double* val_col_ptr = blk_col_ptr + idx_row;
                val_col_ptr[0] += scaled_kern_val;
                if (!is_diag_blk)
                    for (int i_der = 0; i_der < n_der; ++i_der)
                        val_col_ptr[(1 + i_der) * n_row] -= scaled_kern_val * g_vec_(i_der) * sign_vec_(i_der);
                if (is_row_w_der) {
                    for (int i_der = 0; i_der < n_der; ++i_der)
                        val_col_ptr[1 + i_der] += scaled_kern_val * g_vec_(i_der);
                    for (int i_der_col = 0; i_der_col < n_der; ++i_der_col) {
                        const double signed_kern_val = scaled_kern_val * sign_vec_(i_der_col);
                        const double* GPFLASH_RESTRICT hessian_col_ptr = hessian_nder_nder_mat_.colptr(i_der_col);
                        double* GPFLASH_RESTRICT der_col_ptr = val_col_ptr + (1 + i_der_col) * n_row + 1;
                        const int i_der_first = is_diag_blk ? i_der_col : 0;
                        for (int i_der = i_der_first; i_der < n_der; ++i_der)
                            der_col_ptr[i_der] -= signed_kern_val * hessian_col_ptr[i_der];
                    }
                }
            }
            idx_row += is_row_w_der ? layout.n_row_per_point_w_der() : 1;
        }
    }

   private:
    // The same for a term of one factor, k [1, -a hr^T; a hr, -(b hr hr^T + a diag(d_hr))], which is zero outside the
    // inputs the factor reads. The blocks fill K's lower triangle, as idx_der_vec ascends.
    void add_one_factor_block(
            const kernel::EvalTerm& eval_term,
            const kernel::PairRun& pair_run,
            const std::ptrdiff_t i_pair,
            const double scaled_kern_val,
            const bool is_row_w_der,
            const bool is_diag_blk,
            const std::ptrdiff_t n_row,
            double* val_col_ptr) const {
        const kernel::FactorRun& run = pair_run.factor_run(eval_term.idx_factor_begin);
        const kernel::BoundFactor& factor = pair_run.factor(eval_term.idx_factor_begin);
        const arma::uword* idx_der_ptr = factor.idx_der_vec.memptr();
        const double* hr_ptr = run.hr_ptr(i_pair);
        const double* d_hr_d_r_ptr = run.d_hr_d_r_ptr(i_pair);
        const double kern_common_rdot = scaled_kern_val * run.ratio_rdot_vec(i_pair);
        const double kern_common_rdot2 = scaled_kern_val * run.ratio_rdot2_vec(i_pair);
        val_col_ptr[0] += scaled_kern_val;
        if (is_row_w_der)
            for (int i_entry = 0; i_entry < run.n_dim_hr; ++i_entry)
                val_col_ptr[1 + idx_der_ptr[i_entry]] += kern_common_rdot * hr_ptr[i_entry];
        for (int i_col = 0; i_col < run.n_dim_hr; ++i_col) {
            const arma::uword idx_der_col = idx_der_ptr[i_col];
            const double sign = sign_vec_(idx_der_col);
            double* der_col_ptr = val_col_ptr + (1 + static_cast<std::ptrdiff_t>(idx_der_col)) * n_row;
            if (!is_diag_blk) der_col_ptr[0] -= sign * kern_common_rdot * hr_ptr[i_col];
            if (!is_row_w_der) continue;
            const double kern_common_rdot2_hr_col = sign * kern_common_rdot2 * hr_ptr[i_col];
            const int i_entry_first = is_diag_blk ? i_col : 0;
            if (factor.has_identity_der_order) {
                GPFLASH_OMP_SIMD
                for (int i_entry = i_entry_first; i_entry < run.n_dim_hr; ++i_entry)
                    der_col_ptr[1 + i_entry] -= kern_common_rdot2_hr_col * hr_ptr[i_entry];
            } else {
                for (int i_entry = i_entry_first; i_entry < run.n_dim_hr; ++i_entry)
                    der_col_ptr[1 + idx_der_ptr[i_entry]] -= kern_common_rdot2_hr_col * hr_ptr[i_entry];
            }
            der_col_ptr[1 + idx_der_col] -= sign * kern_common_rdot * d_hr_d_r_ptr[i_col];
        }
    }

    void fill_g_and_hessian(
            const kernel::EvalTerm& eval_term,
            const kernel::PairRun& pair_run,
            const std::ptrdiff_t i_pair,
            const bool want_hessian) {
        const int n_der = static_cast<int>(g_vec_.n_elem);
        g_vec_.zeros();
        if (want_hessian) hessian_nder_nder_mat_.zeros();
        for (int i_factor = eval_term.idx_factor_begin; i_factor < eval_term.idx_factor_end; ++i_factor) {
            const kernel::FactorRun& run = pair_run.factor_run(i_factor);
            const arma::uword* idx_der_ptr = pair_run.factor(i_factor).idx_der_vec.memptr();
            const double* hr_ptr = run.hr_ptr(i_pair);
            const double ratio_rdot = run.ratio_rdot_vec(i_pair);
            for (int i_entry = 0; i_entry < run.n_dim_hr; ++i_entry)
                g_vec_(idx_der_ptr[i_entry]) += ratio_rdot * hr_ptr[i_entry];
            if (!want_hessian) continue;

            const double* d_hr_d_r_ptr = run.d_hr_d_r_ptr(i_pair);
            const double ratio_curvature = run.calc_ratio_curvature(i_pair);
            for (int i_col = 0; i_col < run.n_dim_hr; ++i_col) {
                double* hessian_col_ptr = hessian_nder_nder_mat_.colptr(idx_der_ptr[i_col]);
                const double curvature_hr_col = ratio_curvature * hr_ptr[i_col];
                for (int i_entry = 0; i_entry < run.n_dim_hr; ++i_entry)
                    hessian_col_ptr[idx_der_ptr[i_entry]] += curvature_hr_col * hr_ptr[i_entry];
                hessian_col_ptr[idx_der_ptr[i_col]] += ratio_rdot * d_hr_d_r_ptr[i_col];
            }
        }
        if (!want_hessian) return;
        for (int i_col = 0; i_col < n_der; ++i_col) {
            const double g_col = g_vec_(i_col);
            double* GPFLASH_RESTRICT hessian_col_ptr = hessian_nder_nder_mat_.colptr(i_col);
            const double* GPFLASH_RESTRICT g_ptr = g_vec_.memptr();
            for (int i_der = 0; i_der < n_der; ++i_der) hessian_col_ptr[i_der] += g_col * g_ptr[i_der];
        }
    }

    arma::vec g_vec_;
    arma::mat hessian_nder_nder_mat_;
    arma::vec sign_vec_;
};

// Fills the lower triangle of K, and the terms' values where term_vals_out is not null. Returns the diagonal without
// the mirrored terms, for find_sum_point_on_mirror_plane.
//
// Buffer_mat memory: OUT: K in the lower triangle, the first term's values in the strict upper one if they are kept
inline arma::vec fill_sum_kmat_lower_tri(
        const kernel::BoundSumOfProducts& bound, arma::mat& Buffer_mat, SumTermValues* term_vals_out) {
    const KernMatRowLayout& layout = bound.kern_mat_row_layout;
    const int n_train = layout.n_train;
    const int n_row = layout.n_row();
    const int n_eval_term = bound.n_eval_term();
    Buffer_mat.set_size(n_row, n_row);
    if (term_vals_out) term_vals_out->set_size(n_train, n_eval_term);
    arma::vec unmirrored_diag_vec(n_row, arma::fill::zeros);

    const kernel::HrInputs hr_inputs_max = kernel::calc_kmat_hr_inputs(layout.has_f_grad());
    const int col_chunk = layout.has_f_grad() ? PERF_OMP_POINT_COL_CHUNK : PERF_OMP_COL_CHUNK;
    const int n_thread = (n_row >= PERF_OMP_MIN_N_POINT) ? GPFLASH_OMP_MAX_THREADS() : 1;
    std::vector<kernel::PairRun> pair_run_vec(n_thread, kernel::PairRun(bound, hr_inputs_max));
    std::vector<SumBlockFill> blk_fill_vec(n_thread, SumBlockFill(layout.n_der));
    arma::mat prod_stationary_ntrain_nthread_mat(n_train, n_thread);

#pragma omp parallel for schedule(dynamic, col_chunk) if (n_row >= PERF_OMP_MIN_N_POINT) num_threads(n_thread)
    for (int i_col = 0; i_col < n_train; ++i_col) {
        const int i_thread = GPFLASH_OMP_THREAD_NUM();
        kernel::PairRun& pair_run = pair_run_vec[i_thread];
        double* prod_stationary_ptr = prod_stationary_ntrain_nthread_mat.colptr(i_thread);
        const bool is_col_w_der = layout.is_point_w_der(i_col);
        const int idx_row_col = layout.idx_val_row(i_col);
        for (int i_blk_col = 0; i_blk_col < layout.n_row_of_point(i_col); ++i_blk_col) {
            const int idx_diag = idx_row_col + i_blk_col;
            std::fill_n(Buffer_mat.colptr(idx_diag) + idx_diag, n_row - idx_diag, 0.0);
        }
        double* const diag_ptr = Buffer_mat.colptr(idx_row_col) + idx_row_col;

        // The terms come before their mirrored forms.
        for (int i_eval = 0; i_eval < n_eval_term; ++i_eval) {
            const kernel::EvalTerm& eval_term = bound.eval_term_vec[i_eval];
            pair_run.set_pairs(
                    eval_term,
                    kernel::SharedPoint::make_train(i_col),
                    i_col,
                    kernel::calc_kmat_hr_inputs(is_col_w_der));
            pair_run.fill_prod_stationary(eval_term, prod_stationary_ptr);
            if (term_vals_out) {
                term_vals_out->diag_ntrain_nevalterm_mat(i_col, i_eval) = prod_stationary_ptr[0];
                std::copy_n(
                        prod_stationary_ptr + 1,
                        n_train - 1 - i_col,
                        term_vals_out->calc_below_diag_ptr(Buffer_mat, i_eval, i_col));
            }

            if (is_col_w_der) {
                pair_run.fill_ratios(eval_term, /*n_ratio=*/2);
                blk_fill_vec[i_thread].add_blocks(bound, eval_term, pair_run, prod_stationary_ptr, i_col, diag_ptr);
            } else {
                pair_run.multiply_by_prod_inner(eval_term, /*idx_factor_skip=*/-1, prod_stationary_ptr);
                const double scale = eval_term.scale;
                GPFLASH_OMP_SIMD
                for (int i_pair = 0; i_pair < n_train - i_col; ++i_pair)
                    diag_ptr[i_pair] += scale * prod_stationary_ptr[i_pair];
            }
            const bool is_last_unmirrored =
                    !eval_term.is_mirrored && eval_term.idx_term == static_cast<int>(bound.weight_share_vec.n_elem) - 1;
            if (is_last_unmirrored)
                for (int i_blk_col = 0; i_blk_col < layout.n_row_of_point(i_col); ++i_blk_col)
                    unmirrored_diag_vec(idx_row_col + i_blk_col) =
                            Buffer_mat(idx_row_col + i_blk_col, idx_row_col + i_blk_col);
        }
    }
    return unmirrored_diag_vec;
}

// The first point with a row of K that the mirror cancels to within rounding, or -1.
inline arma::sword find_sum_point_on_mirror_plane(
        const KernMatRowLayout& kern_mat_row_layout,
        const arma::vec& kern_diag_vec,
        const arma::vec& unmirrored_diag_vec) {
    const double mirror_plane_rel_tol = 16.0 * arma::datum::eps;
    for (arma::uword i_row = 0; i_row < kern_diag_vec.n_elem; ++i_row)
        if (!(kern_diag_vec(i_row) > mirror_plane_rel_tol * unmirrored_diag_vec(i_row)))
            return kern_mat_row_layout.idx_point(static_cast<int>(i_row));
    return -1;
}

}  // namespace detail
}  // namespace gpflash
