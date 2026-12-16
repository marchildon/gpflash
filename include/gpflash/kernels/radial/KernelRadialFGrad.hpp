/**
 * KernelRadialFGrad.hpp -- the chain rules of a gradient-enhanced model, shared by every radial kernel, as the
 * KernelBase methods a radial kernel does not write.
 *
 * KernelBase.hpp defines K_blk(i, j) and gamma_sq_r_vec. K_blk is built from the factors c^(rdot), c^(rdot2) and
 * c^(rdot3), which a kernel writes in calc_kern_val_and_common_rdot_with_f_grad_inplace; c^(rdot2) and c^(rdot3) are
 * the gradient-enhanced notes' c^(rr) and c^(rrr). KernelRadial.hpp defines the h terms and the methods
 * calc_kern_q_Hr_prod_vec and calc_kern_q_Hr_prod_mat, which the posterior gradient below calls.
 */
#pragma once

#include <algorithm>  // std::fill_n
#include <armadillo>  // arma::mat, arma::vec, arma::rowvec
#include <cstddef>    // std::ptrdiff_t
#include <utility>    // std::move

#include "gpflash/core/Platform.hpp"             // GPFLASH_RESTRICT, GPFLASH_OMP_SIMD, PERF_OMP_POST_ENTRY_PER_THREAD
#include "gpflash/kernels/HpGradInputs.hpp"      // HpGradInputs
#include "gpflash/kernels/KernelStationary.hpp"  // KernelStationary

namespace gpflash {
namespace kernel {

class KernelRadialFGrad : public KernelStationary {
   public:
    // The fill takes direct differences of the scaled points, not the polarization identity: the blocks need rdot_vec
    // itself, so the differences are free, and they lose no digits to cancellation.
    //
    // buffer_ptr is unqualified since K and the factor runs share it, and so are the pointers to the runs. Only a
    // pointer into a part of the buffer or of scratch_ptr that no other pointer here reaches is qualified.
    void calc_kmat_point_column_with_f_grad_inplace(
            const arma::mat& Xdot_ntrain_ndim_mat,
            const arma::vec& hp_gamma_vec,
            const int idx_point_col,
            const double* hp_kern_extra_ptr,
            double* buffer_ptr,
            double* scratch_ptr,
            const bool store_hp_grad_factors) const final {
        const std::ptrdiff_t n_train = static_cast<std::ptrdiff_t>(Xdot_ntrain_ndim_mat.n_rows);
        const std::ptrdiff_t n_dim = static_cast<std::ptrdiff_t>(Xdot_ntrain_ndim_mat.n_cols);
        const std::ptrdiff_t n_row_per_point = n_dim + 1;
        const std::ptrdiff_t n_row = n_train * n_row_per_point;
        const std::ptrdiff_t n_below = n_train - 1 - idx_point_col;
        const std::ptrdiff_t idx_row_point_col = idx_point_col * n_row_per_point;
        const double* GPFLASH_RESTRICT hp_gamma_ptr = hp_gamma_vec.memptr();

        // The diagonal block's lower triangle: k(x, x) = 1, then each gradient row's variance, zero elsewhere.
        const double f_grad_diag_scale = calc_f_grad_diag_scale();
        double* point_col_ptr = buffer_ptr + idx_row_point_col * n_row;
        double* GPFLASH_RESTRICT diag_val_col_ptr = point_col_ptr + idx_row_point_col;
        diag_val_col_ptr[0] = 1.0;
        std::fill_n(diag_val_col_ptr + 1, n_dim, 0.0);
        for (std::ptrdiff_t i_dim = 0; i_dim < n_dim; ++i_dim) {
            double* GPFLASH_RESTRICT diag_grad_col_ptr = point_col_ptr + (1 + i_dim) * n_row + idx_row_point_col;
            diag_grad_col_ptr[1 + i_dim] = f_grad_diag_scale * hp_gamma_ptr[i_dim] * hp_gamma_ptr[i_dim];
            std::fill_n(diag_grad_col_ptr + 2 + i_dim, n_dim - 1 - i_dim, 0.0);
        }
        if (n_below == 0) return;

        // gamma_sq_r_vec per pair, then the squared scaled distance and the factors. Stored factors are written where
        // the MLL gradient reads them.
        double* GPFLASH_RESTRICT gamma_sq_r_ptr = scratch_ptr;
        double* GPFLASH_RESTRICT kern_val_ptr = scratch_ptr + n_dim * n_below;
        double* kern_common_rdot_ptr = scratch_ptr + (n_dim + 1) * n_below;
        double* kern_common_rdot2_ptr = scratch_ptr + (n_dim + 2) * n_below;
        double* kern_common_rdot3_ptr = nullptr;
        if (store_hp_grad_factors) {
            const std::ptrdiff_t idx_col_factor = n_below * n_row_per_point;
            kern_common_rdot_ptr = buffer_ptr + idx_col_factor * n_row;
            kern_common_rdot2_ptr = buffer_ptr + idx_col_factor * n_row + n_below;
            kern_common_rdot3_ptr = buffer_ptr + (idx_col_factor + 1) * n_row;
        }

        std::fill_n(kern_val_ptr, n_below, 0.0);
        for (std::ptrdiff_t i_dim = 0; i_dim < n_dim; ++i_dim) {
            const double* GPFLASH_RESTRICT xdot_below_ptr = Xdot_ntrain_ndim_mat.colptr(i_dim) + idx_point_col + 1;
            const double xdot_col = Xdot_ntrain_ndim_mat(idx_point_col, i_dim);
            const double hp_gamma = hp_gamma_ptr[i_dim];
            GPFLASH_OMP_SIMD
            for (std::ptrdiff_t i_below = 0; i_below < n_below; ++i_below) {
                const double rdot_dim = xdot_below_ptr[i_below] - xdot_col;
                kern_val_ptr[i_below] += rdot_dim * rdot_dim;
                gamma_sq_r_ptr[i_below * n_dim + i_dim] = hp_gamma * rdot_dim;
            }
        }
        calc_kern_val_and_common_rdot_with_f_grad_inplace(
                kern_val_ptr,
                n_below,
                hp_kern_extra_ptr,
                kern_common_rdot_ptr,
                kern_common_rdot2_ptr,
                kern_common_rdot3_ptr);

        // The blocks below, one buffer column at a time, so the stores stream down each column. The value column:
        double* GPFLASH_RESTRICT val_col_ptr = point_col_ptr + idx_row_point_col + n_row_per_point;
        for (std::ptrdiff_t i_below = 0; i_below < n_below; ++i_below) {
            const double* GPFLASH_RESTRICT gamma_sq_r_pair_ptr = gamma_sq_r_ptr + i_below * n_dim;
            const double kern_common_rdot = kern_common_rdot_ptr[i_below];
            val_col_ptr[0] = kern_val_ptr[i_below];
            GPFLASH_OMP_SIMD
            for (std::ptrdiff_t i_dim = 0; i_dim < n_dim; ++i_dim)
                val_col_ptr[1 + i_dim] = kern_common_rdot * gamma_sq_r_pair_ptr[i_dim];
            val_col_ptr += n_row_per_point;
        }

        // The gradient column of each dimension.
        for (std::ptrdiff_t i_dim_col = 0; i_dim_col < n_dim; ++i_dim_col) {
            const double gamma_sq = hp_gamma_ptr[i_dim_col] * hp_gamma_ptr[i_dim_col];
            double* GPFLASH_RESTRICT grad_col_ptr =
                    point_col_ptr + (1 + i_dim_col) * n_row + idx_row_point_col + n_row_per_point;
            for (std::ptrdiff_t i_below = 0; i_below < n_below; ++i_below) {
                const double* GPFLASH_RESTRICT gamma_sq_r_pair_ptr = gamma_sq_r_ptr + i_below * n_dim;
                const double gamma_sq_r_col = gamma_sq_r_pair_ptr[i_dim_col];
                const double kern_common_rdot = kern_common_rdot_ptr[i_below];
                const double minus_rdot2_gamma_sq_r_col = -kern_common_rdot2_ptr[i_below] * gamma_sq_r_col;
                grad_col_ptr[0] = -kern_common_rdot * gamma_sq_r_col;
                GPFLASH_OMP_SIMD
                for (std::ptrdiff_t i_dim = 0; i_dim < n_dim; ++i_dim)
                    grad_col_ptr[1 + i_dim] = minus_rdot2_gamma_sq_r_col * gamma_sq_r_pair_ptr[i_dim];
                grad_col_ptr[1 + i_dim_col] -= kern_common_rdot * gamma_sq;
                grad_col_ptr += n_row_per_point;
            }
        }
    }

    // Adds <adjoint_blk, d(K_blk)/d(gamma_l)>_F, every l formed at once in O(n_dim^2). K_blk depends on gamma_l
    // through its factors, gamma_sq_r_vec and diag(gamma^2), and the chain rule moves each factor one step along its
    // series:
    //
    //     d(k)/d(gamma_l)                 = h^(gamma,l) c^(rdot)
    //     d(c^(rdot))/d(gamma_l)          = h^(gamma,l) c^(rdot2)
    //     d(c^(rdot2))/d(gamma_l)         = h^(gamma,l) c^(rdot3)
    //     d(gamma_sq_r_vec(l))/d(gamma_l) = 2 gamma_l r_l
    //     d(gamma_l^2)/d(gamma_l)         = 2 gamma_l
    //
    // A_val gathers the terms on h^(gamma,l). It is the A of add_hp_gradient_contribution, adjoint_val_val c^(rdot)
    // with no gradient rows. adjoint_diff_vec = adjoint_grad_val_vec - adjoint_val_grad_vec and adjoint_sym_prod_vec =
    // (Adjoint_grad_grad_mat + Adjoint_grad_grad_mat^T) gamma_sq_r_vec are what the remaining terms share.
    // The adjoint block is not symmetric for i != j, so nothing here assumes it. Each factor multiplies one entry of
    // gamma_sq_r_vec before a second one does: the factor is zero for a far pair, whose squares would overflow.
    void add_hp_gradient_contribution_with_f_grad(
            const HpGradInputs& hp_grad_inputs,
            const int idx_point_i,
            const int idx_point_j,
            const double* GPFLASH_RESTRICT adjoint_blk_ptr,
            const double kern_common_rdot,
            const double kern_common_rdot2,
            const double kern_common_rdot3,
            double* scratch_ptr,
            double* GPFLASH_RESTRICT d_mll_d_hp_gamma_ptr) const final {
        const arma::mat& X_ndim_ntrain_mat = *hp_grad_inputs.X_ndim_ntrain_mat_ptr;
        const int n_dim = static_cast<int>(X_ndim_ntrain_mat.n_rows);
        const int n_row_per_point = n_dim + 1;
        const double* GPFLASH_RESTRICT x_i_ptr = X_ndim_ntrain_mat.colptr(idx_point_i);
        const double* GPFLASH_RESTRICT x_j_ptr = X_ndim_ntrain_mat.colptr(idx_point_j);
        const double* GPFLASH_RESTRICT hp_gamma_ptr = hp_grad_inputs.hp_gamma_vec.memptr();
        double* GPFLASH_RESTRICT r_ptr = scratch_ptr;
        double* GPFLASH_RESTRICT gamma_sq_r_ptr = scratch_ptr + n_dim;
        double* GPFLASH_RESTRICT adjoint_sym_prod_ptr = scratch_ptr + 2 * n_dim;

        GPFLASH_OMP_SIMD
        for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
            const double r_dim = x_i_ptr[i_dim] - x_j_ptr[i_dim];
            r_ptr[i_dim] = r_dim;
            gamma_sq_r_ptr[i_dim] = hp_gamma_ptr[i_dim] * hp_gamma_ptr[i_dim] * r_dim;
            adjoint_sym_prod_ptr[i_dim] = 0.0;
        }

        // adjoint_sym_prod_vec, a column of Adjoint_grad_grad_mat at a time: column l adds its product with
        // gamma_sq_r_vec(l) to the whole sum, and its inner product with gamma_sq_r_vec to entry l.
        for (int i_dim_col = 0; i_dim_col < n_dim; ++i_dim_col) {
            const double* GPFLASH_RESTRICT adjoint_grad_grad_col_ptr =
                    adjoint_blk_ptr + (1 + i_dim_col) * n_row_per_point + 1;
            const double gamma_sq_r_col = gamma_sq_r_ptr[i_dim_col];
            double adjoint_col_gamma_sq_r_prod = 0.0;
            GPFLASH_OMP_SIMD_REDUCTION(+ : adjoint_col_gamma_sq_r_prod)
            for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
                adjoint_sym_prod_ptr[i_dim] += adjoint_grad_grad_col_ptr[i_dim] * gamma_sq_r_col;
                adjoint_col_gamma_sq_r_prod += adjoint_grad_grad_col_ptr[i_dim] * gamma_sq_r_ptr[i_dim];
            }
            adjoint_sym_prod_ptr[i_dim_col] += adjoint_col_gamma_sq_r_prod;
        }

        // The parts of A_val, with gamma_sq_r_vec^T Adjoint_grad_grad_mat gamma_sq_r_vec = half of
        // gamma_sq_r_vec . adjoint_sym_prod_vec.
        double adjoint_diff_gamma_sq_r_prod = 0.0;
        double rdot3_gamma_sq_r_adjoint_sym_prod = 0.0;
        double gamma_sq_adjoint_trace = 0.0;
        for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
            const double adjoint_grad_val = adjoint_blk_ptr[1 + i_dim];
            const double adjoint_val_grad = adjoint_blk_ptr[(1 + i_dim) * n_row_per_point];
            const double adjoint_grad_grad_diag = adjoint_blk_ptr[(1 + i_dim) * n_row_per_point + 1 + i_dim];
            adjoint_diff_gamma_sq_r_prod += (adjoint_grad_val - adjoint_val_grad) * gamma_sq_r_ptr[i_dim];
            rdot3_gamma_sq_r_adjoint_sym_prod +=
                    (kern_common_rdot3 * gamma_sq_r_ptr[i_dim]) * adjoint_sym_prod_ptr[i_dim];
            gamma_sq_adjoint_trace += hp_gamma_ptr[i_dim] * hp_gamma_ptr[i_dim] * adjoint_grad_grad_diag;
        }
        const double A_val = adjoint_blk_ptr[0] * kern_common_rdot + kern_common_rdot2 * adjoint_diff_gamma_sq_r_prod
                - 0.5 * rdot3_gamma_sq_r_adjoint_sym_prod - kern_common_rdot2 * gamma_sq_adjoint_trace;

        for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
            const double r_dim = r_ptr[i_dim];
            const double adjoint_grad_val = adjoint_blk_ptr[1 + i_dim];
            const double adjoint_val_grad = adjoint_blk_ptr[(1 + i_dim) * n_row_per_point];
            const double adjoint_grad_grad_diag = adjoint_blk_ptr[(1 + i_dim) * n_row_per_point + 1 + i_dim];
            d_mll_d_hp_gamma_ptr[i_dim] += hp_gamma_ptr[i_dim]
                    * ((A_val * r_dim) * r_dim
                       + 2.0 * r_dim
                               * (kern_common_rdot * (adjoint_grad_val - adjoint_val_grad)
                                  - kern_common_rdot2 * adjoint_sym_prod_ptr[i_dim])
                       - 2.0 * kern_common_rdot * adjoint_grad_grad_diag);
        }
    }

    // One exponential per training point, and direct differences for the reason the fill takes them.
    arma::vec calc_cross_kern_with_f_grad_vec(
            const arma::mat& Xdot_ntrain_ndim_mat,
            const arma::vec& xdot_post_vec,
            const arma::vec& hp_gamma_vec,
            const double* hp_kern_extra_ptr,
            arma::vec* kern_common_rdot_post_vec_out,
            arma::vec* kern_common_rdot2_post_vec_out) const final {
        const arma::uword n_train = Xdot_ntrain_ndim_mat.n_rows;
        arma::vec kern_post_vec(n_train * (Xdot_ntrain_ndim_mat.n_cols + 1), arma::fill::none);
        arma::vec kern_val_vec(n_train, arma::fill::none);
        arma::vec kern_common_rdot_post_vec(n_train, arma::fill::none);
        arma::vec kern_common_rdot2_post_vec(n_train, arma::fill::none);
        fill_post_col_with_f_grad(
                Xdot_ntrain_ndim_mat,
                xdot_post_vec.memptr(),
                hp_gamma_vec.memptr(),
                hp_kern_extra_ptr,
                kern_val_vec.memptr(),
                kern_common_rdot_post_vec.memptr(),
                kern_common_rdot2_post_vec.memptr(),
                kern_post_vec.memptr());
        if (kern_common_rdot_post_vec_out) *kern_common_rdot_post_vec_out = std::move(kern_common_rdot_post_vec);
        if (kern_common_rdot2_post_vec_out) *kern_common_rdot2_post_vec_out = std::move(kern_common_rdot2_post_vec);
        return kern_post_vec;
    }

    arma::mat calc_cross_kern_with_f_grad_mat(
            const arma::mat& Xdot_ntrain_ndim_mat,
            const arma::mat& Xdot_ndim_npost_mat,
            const arma::vec& hp_gamma_vec,
            const double* hp_kern_extra_ptr,
            arma::mat* kern_common_rdot_ntrain_npost_mat_out,
            arma::mat* kern_common_rdot2_ntrain_npost_mat_out) const final {
        // The factors would throw inside the region below, and an exception escaping an OpenMP block terminates.
        if (!is_f_grad_capable()) throw_f_grad_not_implemented("calc_cross_kern_with_f_grad_mat");

        const arma::uword n_train = Xdot_ntrain_ndim_mat.n_rows;
        const arma::uword n_post = Xdot_ndim_npost_mat.n_cols;
        const arma::uword n_row = n_train * (Xdot_ntrain_ndim_mat.n_cols + 1);
        arma::mat K_nrow_npost_mat(n_row, n_post, arma::fill::none);
        if (kern_common_rdot_ntrain_npost_mat_out) kern_common_rdot_ntrain_npost_mat_out->set_size(n_train, n_post);
        if (kern_common_rdot2_ntrain_npost_mat_out) kern_common_rdot2_ntrain_npost_mat_out->set_size(n_train, n_post);

        // Each thread's scratch, three columns: kern_val, then the factors no caller asked for.
        const int n_thread = calc_n_thread_post_batch(
                static_cast<std::ptrdiff_t>(n_row),
                static_cast<std::ptrdiff_t>(n_post),
                PERF_OMP_POST_ENTRY_PER_THREAD);
        arma::mat scratch_ntrain_nslice_mat(n_train, static_cast<arma::uword>(3 * n_thread), arma::fill::none);

        // Guided: cores of unequal speed leave equal queries unequal, and it needs no chunk constant.
#pragma omp parallel for schedule(guided) if (n_thread > 1) num_threads(n_thread)
        for (int i_post = 0; i_post < static_cast<int>(n_post); ++i_post) {
            const arma::uword idx_post = static_cast<arma::uword>(i_post);
            const arma::uword idx_scratch = static_cast<arma::uword>(3 * GPFLASH_OMP_THREAD_NUM());
            double* kern_common_rdot_ptr = scratch_ntrain_nslice_mat.colptr(idx_scratch + 1);
            double* kern_common_rdot2_ptr = scratch_ntrain_nslice_mat.colptr(idx_scratch + 2);
            if (kern_common_rdot_ntrain_npost_mat_out)
                kern_common_rdot_ptr = kern_common_rdot_ntrain_npost_mat_out->colptr(idx_post);
            if (kern_common_rdot2_ntrain_npost_mat_out)
                kern_common_rdot2_ptr = kern_common_rdot2_ntrain_npost_mat_out->colptr(idx_post);
            fill_post_col_with_f_grad(
                    Xdot_ntrain_ndim_mat,
                    Xdot_ndim_npost_mat.colptr(idx_post),
                    hp_gamma_vec.memptr(),
                    hp_kern_extra_ptr,
                    scratch_ntrain_nslice_mat.colptr(idx_scratch),
                    kern_common_rdot_ptr,
                    kern_common_rdot2_ptr,
                    K_nrow_npost_mat.colptr(idx_post));
        }
        return K_nrow_npost_mat;
    }

    // With r_vec = x' - x_i, k_* holds k and -d_kern_d_r_vec for point i, so its derivative in x' holds d_kern_d_r_vec
    // and -d2_kern_d_r_d_r_mat. With lin_sol_val_vec(i) the value entry of point i in lin_sol_vec and
    // lin_sol_grad_ndim_ntrain_mat.col(i) its gradient entries:
    //
    //     d_kern_sum_vec = sum_i ( lin_sol_val_vec(i) d_kern_d_r_vec
    //                              - d2_kern_d_r_d_r_mat lin_sol_grad_ndim_ntrain_mat.col(i) )
    //
    // q_vec(i) gathers the terms on gamma_sq_r_vec, whose entries are the h^(r,l). It is the q of
    // calc_kern_q_Hr_prod_vec, lin_sol_val_vec .* c^(rdot) with no gradient rows, so that method takes those terms. The
    // diag(gamma^2) part of d2_kern_d_r_d_r_mat is what is left.
    arma::vec calc_d_kern_sum_d_x_post_with_f_grad(
            const arma::mat& Xdot_ntrain_ndim_mat,
            const arma::vec& xdot_post_vec,
            const arma::vec& hp_gamma_vec,
            const arma::vec& kern_common_rdot_post_vec,
            const arma::vec& kern_common_rdot2_post_vec,
            const arma::vec& lin_sol_vec) const final {
        arma::vec q_vec(Xdot_ntrain_ndim_mat.n_rows, arma::fill::none);
        fill_post_q_with_f_grad(
                Xdot_ntrain_ndim_mat,
                xdot_post_vec.memptr(),
                hp_gamma_vec.memptr(),
                kern_common_rdot_post_vec.memptr(),
                kern_common_rdot2_post_vec.memptr(),
                lin_sol_vec.memptr(),
                q_vec.memptr());

        arma::vec d_kern_sum_vec = calc_kern_q_Hr_prod_vec(Xdot_ntrain_ndim_mat, xdot_post_vec, hp_gamma_vec, q_vec);
        add_lin_sol_grad_term_with_f_grad_inplace(
                Xdot_ntrain_ndim_mat.n_rows,
                Xdot_ntrain_ndim_mat.n_cols,
                hp_gamma_vec.memptr(),
                kern_common_rdot_post_vec.memptr(),
                lin_sol_vec.memptr(),
                d_kern_sum_vec.memptr());
        return d_kern_sum_vec;
    }

    // calc_kern_q_Hr_prod_mat takes the first term; the sum over the training points is the one DGEMM below.
    arma::mat calc_d_kern_sum_d_x_post_with_f_grad_batch(
            const arma::mat& Xdot_ntrain_ndim_mat,
            const arma::mat& Xdot_ndim_ntrain_mat,
            const arma::mat& Xdot_ndim_npost_mat,
            const arma::vec& hp_gamma_vec,
            const arma::mat& kern_common_rdot_ntrain_npost_mat,
            const arma::mat& kern_common_rdot2_ntrain_npost_mat,
            const arma::mat& lin_sol_nrow_npost_mat) const final {
        const arma::uword n_post = Xdot_ndim_npost_mat.n_cols;
        // A single column is every query's, so it is read in place rather than replicated n_post times.
        const arma::uword lin_sol_col_step = lin_sol_nrow_npost_mat.n_cols == 1 ? 0 : 1;
        const int n_thread = calc_n_thread_post_batch(
                static_cast<std::ptrdiff_t>(lin_sol_nrow_npost_mat.n_rows),
                static_cast<std::ptrdiff_t>(n_post),
                PERF_OMP_POST_ENTRY_PER_THREAD);
        arma::mat q_ntrain_npost_mat(Xdot_ntrain_ndim_mat.n_rows, n_post, arma::fill::none);

        // Guided: cores of unequal speed leave equal queries unequal, and it needs no chunk constant.
#pragma omp parallel for schedule(guided) if (n_thread > 1) num_threads(n_thread)
        for (int i_post = 0; i_post < static_cast<int>(n_post); ++i_post) {
            const arma::uword idx_post = static_cast<arma::uword>(i_post);
            fill_post_q_with_f_grad(
                    Xdot_ntrain_ndim_mat,
                    Xdot_ndim_npost_mat.colptr(idx_post),
                    hp_gamma_vec.memptr(),
                    kern_common_rdot_ntrain_npost_mat.colptr(idx_post),
                    kern_common_rdot2_ntrain_npost_mat.colptr(idx_post),
                    lin_sol_nrow_npost_mat.colptr(idx_post * lin_sol_col_step),
                    q_ntrain_npost_mat.colptr(idx_post));
        }

        const arma::mat q_xdot_sum_ndim_npost_mat = Xdot_ndim_ntrain_mat * q_ntrain_npost_mat;
        const arma::rowvec q_sum_row = arma::sum(q_ntrain_npost_mat, 0);
        arma::mat d_kern_sum_ndim_npost_mat =
                calc_kern_q_Hr_prod_mat(Xdot_ndim_npost_mat, q_xdot_sum_ndim_npost_mat, q_sum_row, hp_gamma_vec);

        // Guided: cores of unequal speed leave equal queries unequal, and it needs no chunk constant.
#pragma omp parallel for schedule(guided) if (n_thread > 1) num_threads(n_thread)
        for (int i_post = 0; i_post < static_cast<int>(n_post); ++i_post) {
            const arma::uword idx_post = static_cast<arma::uword>(i_post);
            add_lin_sol_grad_term_with_f_grad_inplace(
                    Xdot_ntrain_ndim_mat.n_rows,
                    Xdot_ntrain_ndim_mat.n_cols,
                    hp_gamma_vec.memptr(),
                    kern_common_rdot_ntrain_npost_mat.colptr(idx_post),
                    lin_sol_nrow_npost_mat.colptr(idx_post * lin_sol_col_step),
                    d_kern_sum_ndim_npost_mat.colptr(idx_post));
        }
        return d_kern_sum_ndim_npost_mat;
    }

   protected:
    KernelRadialFGrad() = default;

   private:
    // One query's column of the cross-covariance, kern_post_col_ptr (n_row), and its factors, each (n_train).
    // kern_val_ptr is scratch, (n_train).
    void fill_post_col_with_f_grad(
            const arma::mat& Xdot_ntrain_ndim_mat,
            const double* GPFLASH_RESTRICT xdot_post_ptr,
            const double* GPFLASH_RESTRICT hp_gamma_ptr,
            const double* hp_kern_extra_ptr,
            double* GPFLASH_RESTRICT kern_val_ptr,
            double* GPFLASH_RESTRICT kern_common_rdot_ptr,
            double* GPFLASH_RESTRICT kern_common_rdot2_ptr,
            double* GPFLASH_RESTRICT kern_post_col_ptr) const {
        const std::ptrdiff_t n_train = static_cast<std::ptrdiff_t>(Xdot_ntrain_ndim_mat.n_rows);
        const std::ptrdiff_t n_dim = static_cast<std::ptrdiff_t>(Xdot_ntrain_ndim_mat.n_cols);
        const std::ptrdiff_t n_row_per_point = n_dim + 1;

        std::fill_n(kern_val_ptr, n_train, 0.0);
        for (std::ptrdiff_t i_dim = 0; i_dim < n_dim; ++i_dim) {
            const double* GPFLASH_RESTRICT xdot_train_dim_ptr = Xdot_ntrain_ndim_mat.colptr(i_dim);
            const double xdot_post_dim = xdot_post_ptr[i_dim];
            GPFLASH_OMP_SIMD
            for (std::ptrdiff_t i_train = 0; i_train < n_train; ++i_train) {
                const double rdot_dim = xdot_post_dim - xdot_train_dim_ptr[i_train];
                kern_val_ptr[i_train] += rdot_dim * rdot_dim;
            }
        }
        calc_kern_val_and_common_rdot_with_f_grad_inplace(
                kern_val_ptr, n_train, hp_kern_extra_ptr, kern_common_rdot_ptr, kern_common_rdot2_ptr, nullptr);

        for (std::ptrdiff_t i_train = 0; i_train < n_train; ++i_train)
            kern_post_col_ptr[i_train * n_row_per_point] = kern_val_ptr[i_train];
        for (std::ptrdiff_t i_dim = 0; i_dim < n_dim; ++i_dim) {
            const double* GPFLASH_RESTRICT xdot_train_dim_ptr = Xdot_ntrain_ndim_mat.colptr(i_dim);
            const double xdot_post_dim = xdot_post_ptr[i_dim];
            const double hp_gamma = hp_gamma_ptr[i_dim];
            for (std::ptrdiff_t i_train = 0; i_train < n_train; ++i_train)
                kern_post_col_ptr[i_train * n_row_per_point + 1 + i_dim] =
                        -kern_common_rdot_ptr[i_train] * hp_gamma * (xdot_post_dim - xdot_train_dim_ptr[i_train]);
        }
    }

    // q_vec of calc_d_kern_sum_d_x_post_with_f_grad, q_ptr (n_train). lin_sol_ptr is (n_row).
    static void fill_post_q_with_f_grad(
            const arma::mat& Xdot_ntrain_ndim_mat,
            const double* GPFLASH_RESTRICT xdot_post_ptr,
            const double* GPFLASH_RESTRICT hp_gamma_ptr,
            const double* GPFLASH_RESTRICT kern_common_rdot_ptr,
            const double* GPFLASH_RESTRICT kern_common_rdot2_ptr,
            const double* GPFLASH_RESTRICT lin_sol_ptr,
            double* GPFLASH_RESTRICT q_ptr) {
        const std::ptrdiff_t n_train = static_cast<std::ptrdiff_t>(Xdot_ntrain_ndim_mat.n_rows);
        const std::ptrdiff_t n_dim = static_cast<std::ptrdiff_t>(Xdot_ntrain_ndim_mat.n_cols);
        const std::ptrdiff_t n_row_per_point = n_dim + 1;

        // q_ptr first holds gamma_sq_r_vec . lin_sol_grad_ndim_ntrain_mat.col(i), a dimension at a time.
        std::fill_n(q_ptr, n_train, 0.0);
        for (std::ptrdiff_t i_dim = 0; i_dim < n_dim; ++i_dim) {
            const double* GPFLASH_RESTRICT xdot_train_dim_ptr = Xdot_ntrain_ndim_mat.colptr(i_dim);
            const double* GPFLASH_RESTRICT lin_sol_grad_dim_ptr = lin_sol_ptr + 1 + i_dim;
            const double xdot_post_dim = xdot_post_ptr[i_dim];
            const double hp_gamma = hp_gamma_ptr[i_dim];
            for (std::ptrdiff_t i_train = 0; i_train < n_train; ++i_train)
                q_ptr[i_train] += hp_gamma * (xdot_post_dim - xdot_train_dim_ptr[i_train])
                        * lin_sol_grad_dim_ptr[i_train * n_row_per_point];
        }
        for (std::ptrdiff_t i_train = 0; i_train < n_train; ++i_train)
            q_ptr[i_train] = lin_sol_ptr[i_train * n_row_per_point] * kern_common_rdot_ptr[i_train]
                    - kern_common_rdot2_ptr[i_train] * q_ptr[i_train];
    }

    // The term of d_kern_sum_vec beyond q^T H^(r), from the diag(gamma^2) part of d2_kern_d_r_d_r_mat.
    static void add_lin_sol_grad_term_with_f_grad_inplace(
            const arma::uword n_train,
            const arma::uword n_dim,
            const double* GPFLASH_RESTRICT hp_gamma_ptr,
            const double* GPFLASH_RESTRICT kern_common_rdot_ptr,
            const double* GPFLASH_RESTRICT lin_sol_ptr,
            double* GPFLASH_RESTRICT d_kern_sum_ptr) {
        const arma::uword n_row_per_point = n_dim + 1;
        for (arma::uword i_dim = 0; i_dim < n_dim; ++i_dim) {
            const double* GPFLASH_RESTRICT lin_sol_grad_dim_ptr = lin_sol_ptr + 1 + i_dim;
            double rdot_lin_sol_grad_sum = 0.0;
            for (arma::uword i_train = 0; i_train < n_train; ++i_train)
                rdot_lin_sol_grad_sum +=
                        kern_common_rdot_ptr[i_train] * lin_sol_grad_dim_ptr[i_train * n_row_per_point];
            d_kern_sum_ptr[i_dim] -= hp_gamma_ptr[i_dim] * hp_gamma_ptr[i_dim] * rdot_lin_sol_grad_sum;
        }
    }
};

}  // namespace kernel
}  // namespace gpflash
