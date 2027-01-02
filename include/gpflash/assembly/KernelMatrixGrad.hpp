/**
 * KernelMatrixGrad.hpp -- the MLL gradient counterpart of KernelMatrix.hpp:
 *
 *   <Psi, d(K)/d(gamma_l)> = 2 sum_{i>j} Psi_ij d(K_ij)/d(gamma_l) + sum_i Psi_ii d(K_ii)/d(gamma_l)
 *
 * One function per term, because a strictly-lower pair loop cannot reach the diagonal. The pair term reads
 * c^(rdot) out of the strict upper triangle build_kern_assembly left there, so it evaluates no kernel of its own
 * and forms no second n_train by n_train matrix.
 *
 * A gradient-enhanced model's pair term is a sum over blocks, Psi_blk against d(K_blk), with its three factors in the
 * strict upper triangle as KernelBase.hpp lays them out. calc_kern_term_hp_grad_with_f_grad is that sum.
 */
#pragma once

#include <algorithm>
#include <armadillo>
#include <cstddef>

#include "gpflash/assembly/KernTermHpGrad.hpp"       // KernTermHpGrad, check_kern_term_hp_grad
#include "gpflash/assembly/SigmaGrad.hpp"            // calc_psi_val
#include "gpflash/assembly/SymmetryMatrix.hpp"       // calc_packed_lower_offset, gather_active_row_packed_vec
#include "gpflash/core/PerformanceConstants.hpp"     // PERF_*
#include "gpflash/core/Platform.hpp"                 // GPFLASH_RESTRICT
#include "gpflash/core/ThreadLimit.hpp"              // calc_n_elem_unshared, calc_n_thread_calling_blas
#include "gpflash/inputs/KernMatRowLayout.hpp"       // KernMatRowLayout
#include "gpflash/inputs/SymmetrySpec.hpp"           // SymmetrySpec
#include "gpflash/kernels/HpGradInputs.hpp"          // kernel::HpGradInputs
#include "gpflash/kernels/KernelBase.hpp"            // kernel::KernelBase
#include "gpflash/linear_algebra/BlasLapack.hpp"     // blas::gemm
#include "gpflash/linear_algebra/InnerProducts.hpp"  // calc_dot_prod_simd

namespace gpflash {
namespace detail {

// The diagonal term, sum_i Psi_ii d(K_ii)/d(gamma_l).
//
// An empty d_kern_diag_d_hp_gamma_nrow_ndim_mat is a constant diagonal, whose derivative is zero; the caller gets a
// zero vector of the length it asked for, so it can add the result unconditionally.
inline arma::vec calc_kern_diag_hp_grad_vec(
        const arma::mat& d_kern_diag_d_hp_gamma_nrow_ndim_mat, const arma::vec& psi_diag_vec, const int n_dim) {
    if (d_kern_diag_d_hp_gamma_nrow_ndim_mat.is_empty())
        return arma::vec(n_dim, arma::fill::zeros);
    else
        return d_kern_diag_d_hp_gamma_nrow_ndim_mat.t() * psi_diag_vec;
}

// One column of the adjoint A_ij = sign Psi_ij c^(rdot)_ij, over the n_below pairs below the diagonal, one value each.
// A function of its own since a closure's pointers lose the qualifier the loop needs.
GPFLASH_SIMD_CLONES inline void fill_signed_A_col(
        const int n_below,
        const double* GPFLASH_RESTRICT lin_sol_below_ptr,
        const double lin_sol_col,
        const double* GPFLASH_RESTRICT sigma_inv_col_ptr,
        const double* GPFLASH_RESTRICT kern_common_rdot_col_ptr,
        const double sign,
        double* GPFLASH_RESTRICT A_col_ptr_out) {
    GPFLASH_OMP_SIMD
    for (int i_below = 0; i_below < n_below; ++i_below)
        A_col_ptr_out[i_below] = sign
                * calc_psi_val(lin_sol_below_ptr[i_below], lin_sol_col, sigma_inv_col_ptr[i_below])
                * kern_common_rdot_col_ptr[i_below];
}

// row_sum_ptr += A_col_ptr. Returns the column's sum.
GPFLASH_SIMD_CLONES inline double add_col_to_row_sums(
        const int n_below, const double* GPFLASH_RESTRICT A_col_ptr, double* GPFLASH_RESTRICT row_sum_ptr) {
    double col_sum = 0.0;
    GPFLASH_OMP_SIMD_REDUCTION(+ : col_sum)
    for (int i_below = 0; i_below < n_below; ++i_below) {
        row_sum_ptr[i_below] += A_col_ptr[i_below];
        col_sum += A_col_ptr[i_below];
    }
    return col_sum;
}

// sum_i weight_i x_i^2
GPFLASH_SIMD_CLONES inline double calc_weighted_sq_sum(
        const int n_elem, const double* GPFLASH_RESTRICT weight_ptr, const double* GPFLASH_RESTRICT x_ptr) {
    double sq_sum = 0.0;
    GPFLASH_OMP_SIMD_REDUCTION(+ : sq_sum)
    for (int i_elem = 0; i_elem < n_elem; ++i_elem) sq_sum += (weight_ptr[i_elem] * x_ptr[i_elem]) * x_ptr[i_elem];
    return sq_sum;
}

// sum_{i>j} A_ij h^(alpha,l)_ij with A = Psi .* C^(rdot), for any kernel, one column of A at a time in a thread-local
// buffer. The arguments are calc_kern_term_hp_grad's.
inline KernHpGrad calc_pair_sum_by_col(
        const kernel::KernelBase& kern_fun,
        const kernel::HpGradInputs& hp_grad_inputs,
        const arma::vec& lin_sol_sigma_residual_vec,
        const arma::mat& Sigma_inv_mat_lower,
        const SymmetrySpec& symmetry_spec,
        const arma::vec& kern_common_rdot_mirror_packed_vec) {
    const int n_dim = static_cast<int>(hp_grad_inputs.hp_gamma_vec.n_elem);
    const int n_hp_kern_extra = kern_fun.n_hp_kern_extra(n_dim);
    const int n_train = static_cast<int>(lin_sol_sigma_residual_vec.n_elem);
    const bool has_symmetry = symmetry_spec.is_on();
    const double parity_sign = symmetry_spec.parity_sign();

    KernHpGrad pair_sum;
    arma::vec& d_mll_d_hp_gamma_vec = pair_sum.d_mll_d_hp_gamma_vec;
    arma::vec& d_mll_d_hp_kern_extra_vec = pair_sum.d_mll_d_hp_kern_extra_vec;
    d_mll_d_hp_gamma_vec.zeros(n_dim);
    d_mll_d_hp_kern_extra_vec.zeros(n_hp_kern_extra);

    const double* kern_common_rdot_mirror_packed_ptr =
            has_symmetry ? kern_common_rdot_mirror_packed_vec.memptr() : nullptr;

    const double* GPFLASH_RESTRICT lin_sol_ptr = lin_sol_sigma_residual_vec.memptr();
    // Sigma^-1 and c^(rdot) share this buffer, so they share one unqualified base pointer: two
    // restrict-qualified aliases of the same memory are undefined behavior as soon as either is written. The
    // per-column pointers below address disjoint elements and so keep the qualifier the inner loops need.
    const double* sigma_inv_and_rdot_ptr = Sigma_inv_mat_lower.memptr();

    // Each chunk of columns sums into a column of its own, and the chunks are added in order after the sweep, so the
    // gradient is the same whichever thread takes which chunk, and at any thread count. Allocated before the region
    // opens, since an exception escaping an OpenMP block terminates. The sweep always runs in a region of its own, one
    // thread wide for a small problem: an omp for outside one would bind to a caller's parallel region and give each of
    // its threads only a share of the columns.
    const int n_col_chunk = (n_train + PERF_OMP_COL_CHUNK - 1) / PERF_OMP_COL_CHUNK;
    // Each column is padded so that no two threads write one cache line.
    arma::mat d_mll_d_hp_gamma_ncolstride_ncolchunk_mat(calc_n_elem_unshared(n_dim), n_col_chunk, arma::fill::zeros);
    arma::mat d_mll_d_hp_kern_extra_ncolstride_ncolchunk_mat(
            n_hp_kern_extra > 0 ? calc_n_elem_unshared(n_hp_kern_extra) : 0, n_col_chunk, arma::fill::zeros);
    const auto sweep_columns = [&]() {
        arma::vec A_col_vec(n_train, arma::fill::none);
        double* GPFLASH_RESTRICT A_col_ptr = A_col_vec.memptr();
        // The mirrored term's adjoint column. Sized only where symmetry is on.
        arma::vec A_mirror_col_vec(has_symmetry ? n_train : 0, arma::fill::none);
        double* GPFLASH_RESTRICT A_mirror_col_ptr = A_mirror_col_vec.memptr();

#pragma omp for schedule(dynamic, 1) nowait
        for (int i_col_chunk = 0; i_col_chunk < n_col_chunk; ++i_col_chunk) {
            double* d_mll_d_hp_gamma_local_ptr = d_mll_d_hp_gamma_ncolstride_ncolchunk_mat.colptr(i_col_chunk);
            // Null asks the kernel for no extras term.
            double* d_mll_d_hp_kern_extra_local_ptr = (n_hp_kern_extra > 0)
                    ? d_mll_d_hp_kern_extra_ncolstride_ncolchunk_mat.colptr(i_col_chunk)
                    : nullptr;
            const int i_col_end = std::min(n_train, (i_col_chunk + 1) * PERF_OMP_COL_CHUNK);
            for (int i_col = i_col_chunk * PERF_OMP_COL_CHUNK; i_col < i_col_end; ++i_col) {
                if (i_col + 1 >= n_train) continue;  // the last column has nothing below the diagonal
                const double lin_sol_col = lin_sol_ptr[i_col];
                const double* GPFLASH_RESTRICT sigma_inv_col_ptr =
                        sigma_inv_and_rdot_ptr + static_cast<std::ptrdiff_t>(i_col) * n_train;
                // Column i_col's c^(rdot) is contiguous in upper column n_train - 1 - i_col. It and A_col_ptr are both
                // based at the first row below the diagonal, so both take i_below where full-length vectors take i_row.
                const double* GPFLASH_RESTRICT kern_common_rdot_col_ptr =
                        sigma_inv_and_rdot_ptr + static_cast<std::ptrdiff_t>(n_train - 1 - i_col) * n_train;
                // A_ij = Psi_ij c^(rdot)_ij, as the GpFlash paper writes it. Psi is what the two terms share, so a
                // symmetry model forms both adjoints from one pass over it, and parity_sign is folded into the mirrored
                // one so both terms accumulate into the same running sum.
                const int n_below = n_train - i_col - 1;
                const double* lin_sol_below_ptr = lin_sol_ptr + i_col + 1;
                fill_signed_A_col(
                        n_below,
                        lin_sol_below_ptr,
                        lin_sol_col,
                        sigma_inv_col_ptr + i_col + 1,
                        kern_common_rdot_col_ptr,
                        1.0,
                        A_col_ptr);
                if (has_symmetry)
                    fill_signed_A_col(
                            n_below,
                            lin_sol_below_ptr,
                            lin_sol_col,
                            sigma_inv_col_ptr + i_col + 1,
                            kern_common_rdot_mirror_packed_ptr + calc_packed_lower_offset(i_col, n_train) + 1,
                            parity_sign,
                            A_mirror_col_ptr);
                // Point i_col against every point below it in the column, in the kernel's own int indices.
                kern_fun.add_hp_grad_contribution(
                        hp_grad_inputs,
                        i_col,
                        i_col + 1,
                        n_train,
                        A_col_ptr,
                        /*mirror_sign_ptr=*/nullptr,
                        d_mll_d_hp_gamma_local_ptr,
                        d_mll_d_hp_kern_extra_local_ptr);
                if (has_symmetry)
                    kern_fun.add_hp_grad_contribution(
                            hp_grad_inputs,
                            i_col,
                            i_col + 1,
                            n_train,
                            A_mirror_col_ptr,
                            symmetry_spec.mirror_sign_vec.memptr(),
                            d_mll_d_hp_gamma_local_ptr,
                            d_mll_d_hp_kern_extra_local_ptr);
            }
        }
    };

#pragma omp parallel if (n_train >= PERF_OMP_MIN_N_POINT)
    sweep_columns();

    for (int i_col_chunk = 0; i_col_chunk < n_col_chunk; ++i_col_chunk) {
        d_mll_d_hp_gamma_vec += d_mll_d_hp_gamma_ncolstride_ncolchunk_mat.col(i_col_chunk).head(n_dim);
        if (n_hp_kern_extra > 0)
            d_mll_d_hp_kern_extra_vec +=
                    d_mll_d_hp_kern_extra_ncolstride_ncolchunk_mat.col(i_col_chunk).head(n_hp_kern_extra);
    }

    return pair_sum;
}

// calc_pair_sum_by_col for a radial kernel, whose h^(gamma,l)_ij = gamma_l (x_il - x_jl)^2 makes the sums for hp_gamma
// matrix products, the adjoint of the products that give the distances:
//
//     sum_{i>j} A_ij (x_il - x_jl)^2 = sum_i a_i x_il^2 - 2 sum_j x_jl (W^T X)_jl
//
// where W is the strict lower triangle of A and a_i = sum_{j != i} A_ij. The mirrored term's separation s_l x_il - x_jl
// multiplies its W^T X by s_l. X is taken about its mean, except in a dimension the mirror flips, which keeps the terms
// that cancel small. W is formed a block of columns at a time, each block with sums of its own, added in order after
// the sweep so that the gradient is the same at any thread count.
inline KernHpGrad calc_pair_sum_radial(
        const kernel::KernelBase& kern_fun,
        const kernel::HpGradInputs& hp_grad_inputs,
        const arma::vec& lin_sol_sigma_residual_vec,
        const arma::mat& Sigma_inv_mat_lower,
        const SymmetrySpec& symmetry_spec,
        const arma::vec& kern_common_rdot_mirror_packed_vec) {
    const int n_dim = static_cast<int>(hp_grad_inputs.hp_gamma_vec.n_elem);
    const int n_hp_kern_extra = kern_fun.n_hp_kern_extra(n_dim);
    const int n_train = static_cast<int>(lin_sol_sigma_residual_vec.n_elem);
    const int n_col_blk = (n_train + PERF_GRAD_COL_BLOCK - 1) / PERF_GRAD_COL_BLOCK;
    const int n_term = symmetry_spec.is_on() ? 2 : 1;  // the kernel and, in a symmetry model, its mirrored term

    arma::mat X_centered_ntrain_ndim_mat = hp_grad_inputs.X_ntrain_ndim_mat;
    arma::rowvec x_center_row_vec = arma::mean(X_centered_ntrain_ndim_mat, 0);
    if (symmetry_spec.is_on()) x_center_row_vec.elem(arma::find(symmetry_spec.mirror_sign_vec < 0.0)).zeros();
    X_centered_ntrain_ndim_mat.each_row() -= x_center_row_vec;

    // Each column is padded so that no two threads write one cache line.
    arma::mat A_row_sum_ntrainstride_ncolblk_mat(calc_n_elem_unshared(n_train), n_col_blk, arma::fill::zeros);
    arma::mat cross_sum_ndimstride_ncolblk_mat(calc_n_elem_unshared(n_dim), n_col_blk, arma::fill::zeros);
    arma::mat d_mll_d_hp_kern_extra_ncolstride_ncolblk_mat(
            n_hp_kern_extra > 0 ? calc_n_elem_unshared(n_hp_kern_extra) : 0, n_col_blk, arma::fill::zeros);

    // A thread needs two blocks to be worth starting.
    const int n_thread =
            n_train >= PERF_OMP_MIN_N_POINT ? std::max(1, std::min(calc_n_thread_calling_blas(), n_col_blk / 2)) : 1;
    // Where the region runs on one thread, so does each BLAS call in it: a team started inside such a region is made
    // of new threads every time, which costs more than the work.
    const ScopedThreadLimit thread_limit(n_thread);
    // Each thread's slice holds its block's W and W^T X. Allocated before the region opens, since an exception escaping
    // an OpenMP block terminates.
    const int n_col_max = std::min(n_train, PERF_GRAD_COL_BLOCK);
    arma::cube W_ntrain_ncolmax_nthread_cube(n_train, n_col_max, n_thread, arma::fill::none);
    arma::cube WtX_ncolmax_ndim_nthread_cube(n_col_max, n_dim, n_thread, arma::fill::none);

#pragma omp parallel for schedule(dynamic, 1) num_threads(n_thread) if (n_thread > 1)
    for (int i_col_blk = 0; i_col_blk < n_col_blk; ++i_col_blk) {
        double* W_ptr = W_ntrain_ncolmax_nthread_cube.slice_memptr(GPFLASH_OMP_THREAD_NUM());
        double* WtX_ptr = WtX_ncolmax_ndim_nthread_cube.slice_memptr(GPFLASH_OMP_THREAD_NUM());
        const int idx_col_begin = i_col_blk * PERF_GRAD_COL_BLOCK;
        const int n_col = std::min(PERF_GRAD_COL_BLOCK, n_train - idx_col_begin);
        const int n_row = n_train - idx_col_begin;  // the rows above are zero in all of the block's columns
        double* A_row_sum_ptr = A_row_sum_ntrainstride_ncolblk_mat.colptr(i_col_blk) + idx_col_begin;
        double* cross_sum_ptr = cross_sum_ndimstride_ncolblk_mat.colptr(i_col_blk);

        for (int i_term = 0; i_term < n_term; ++i_term) {
            const bool is_mirrored = (i_term == 1);
            const double* mirror_sign_ptr = is_mirrored ? symmetry_spec.mirror_sign_vec.memptr() : nullptr;
            const double sign = is_mirrored ? symmetry_spec.parity_sign() : 1.0;
            for (int i_col = 0; i_col < n_col; ++i_col) {
                const int idx_col = idx_col_begin + i_col;
                const int n_below = n_train - 1 - idx_col;
                // The layouts of c^(rdot) calc_pair_sum_by_col reads.
                const double* kern_common_rdot_col_ptr = is_mirrored
                        ? kern_common_rdot_mirror_packed_vec.memptr() + calc_packed_lower_offset(idx_col, n_train) + 1
                        : Sigma_inv_mat_lower.colptr(n_train - 1 - idx_col);
                double* W_col_ptr = W_ptr + static_cast<std::ptrdiff_t>(i_col) * n_row;
                std::fill_n(W_col_ptr, i_col + 1, 0.0);
                double* A_col_ptr = W_col_ptr + i_col + 1;
                fill_signed_A_col(
                        n_below,
                        lin_sol_sigma_residual_vec.memptr() + idx_col + 1,
                        lin_sol_sigma_residual_vec(idx_col),
                        Sigma_inv_mat_lower.colptr(idx_col) + idx_col + 1,
                        kern_common_rdot_col_ptr,
                        sign,
                        A_col_ptr);
                A_row_sum_ptr[i_col] += add_col_to_row_sums(n_below, A_col_ptr, A_row_sum_ptr + i_col + 1);
                if (n_hp_kern_extra > 0 && n_below > 0)
                    kern_fun.add_hp_kern_extra_grad_contribution(
                            hp_grad_inputs,
                            idx_col,
                            idx_col + 1,
                            n_train,
                            A_col_ptr,
                            mirror_sign_ptr,
                            d_mll_d_hp_kern_extra_ncolstride_ncolblk_mat.colptr(i_col_blk));
            }
            gpflash::blas::gemm(
                    /*transa=*/'T',
                    /*transb=*/'N',
                    n_col,
                    n_dim,
                    n_row,
                    /*blas_alpha=*/1.0,
                    W_ptr,
                    n_row,
                    X_centered_ntrain_ndim_mat.memptr() + idx_col_begin,
                    n_train,
                    /*blas_beta=*/0.0,
                    WtX_ptr,
                    n_col_max);
            for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
                const double cross_sum = calc_dot_prod_simd(
                        WtX_ptr + static_cast<std::ptrdiff_t>(i_dim) * n_col_max,
                        X_centered_ntrain_ndim_mat.colptr(i_dim) + idx_col_begin,
                        n_col);
                cross_sum_ptr[i_dim] += is_mirrored ? mirror_sign_ptr[i_dim] * cross_sum : cross_sum;
            }
        }
    }

    KernHpGrad pair_sum;
    const arma::vec A_row_sum_vec = arma::sum(A_row_sum_ntrainstride_ncolblk_mat.head_rows(n_train), 1);
    const arma::vec cross_sum_vec = arma::sum(cross_sum_ndimstride_ncolblk_mat.head_rows(n_dim), 1);
    pair_sum.d_mll_d_hp_gamma_vec.set_size(n_dim);
    for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
        const double sq_sum =
                calc_weighted_sq_sum(n_train, A_row_sum_vec.memptr(), X_centered_ntrain_ndim_mat.colptr(i_dim));
        pair_sum.d_mll_d_hp_gamma_vec(i_dim) =
                hp_grad_inputs.hp_gamma_vec(i_dim) * (sq_sum - 2.0 * cross_sum_vec(i_dim));
    }
    pair_sum.d_mll_d_hp_kern_extra_vec.zeros(n_hp_kern_extra);
    if (n_hp_kern_extra > 0)
        pair_sum.d_mll_d_hp_kern_extra_vec =
                arma::sum(d_mll_d_hp_kern_extra_ncolstride_ncolblk_mat.head_rows(n_hp_kern_extra), 1);
    return pair_sum;
}

// c^(rdot) between the active row's point and every other point, zero at the point itself.
inline arma::vec gather_active_row_kern_common_rdot(
        const arma::mat& Sigma_inv_mat_lower, const int idx_K_corr_max_abs_row_sum) {
    const int n_train = static_cast<int>(Sigma_inv_mat_lower.n_rows);
    arma::vec active_row_kern_common_rdot_vec(n_train, arma::fill::zeros);
    for (int i_train = 0; i_train < n_train; ++i_train) {
        if (i_train == idx_K_corr_max_abs_row_sum) continue;
        const int idx_col = std::min(i_train, idx_K_corr_max_abs_row_sum);
        const int i_below = std::max(i_train, idx_K_corr_max_abs_row_sum) - idx_col - 1;
        active_row_kern_common_rdot_vec(i_train) = Sigma_inv_mat_lower(i_below, n_train - 1 - idx_col);
    }
    return active_row_kern_common_rdot_vec;
}

// The pair term of a model without gradient data, 2 sum_{i>j} A_ij h^(alpha,l)_ij. The outer sigma_k^2 is the caller's.
// idx_K_corr_max_abs_row_sum of -1 asks for no active row, and it comes back zero.
//
// Sigma_inv_mat_lower is read only: Psi's Sigma^-1 (SigmaGrad.hpp) lower with diag, c^(rdot) strict upper.
inline KernTermHpGrad calc_kern_term_hp_grad(
        const kernel::KernelBase& kern_fun,
        const kernel::HpGradInputs& hp_grad_inputs,
        const arma::vec& lin_sol_sigma_residual_vec,
        const arma::mat& Sigma_inv_mat_lower,
        const int idx_K_corr_max_abs_row_sum,
        const SymmetrySpec& symmetry_spec,
        const arma::vec& kern_common_rdot_mirror_packed_vec) {
    KernTermHpGrad kern_term_hp_grad;
    const int n_dim = static_cast<int>(hp_grad_inputs.hp_gamma_vec.n_elem);
    const bool use_matrix_products = kern_fun.is_radial() && n_dim >= PERF_GRAD_BLAS_MIN_N_DIM;
    const auto calc_pair_sum = use_matrix_products ? calc_pair_sum_radial : calc_pair_sum_by_col;
    kern_term_hp_grad.kern_hp_grad = calc_pair_sum(
            kern_fun,
            hp_grad_inputs,
            lin_sol_sigma_residual_vec,
            Sigma_inv_mat_lower,
            symmetry_spec,
            kern_common_rdot_mirror_packed_vec);
    // A and H are both symmetric, so the strict lower triangle stands for both halves.
    kern_term_hp_grad.kern_hp_grad.d_mll_d_hp_gamma_vec *= 2.0;
    kern_term_hp_grad.kern_hp_grad.d_mll_d_hp_kern_extra_vec *= 2.0;

    const bool has_active_row = (idx_K_corr_max_abs_row_sum != -1);
    const int n_train = static_cast<int>(lin_sol_sigma_residual_vec.n_elem);
    if (has_active_row)
        kern_term_hp_grad.active_row_kern_common_rdot_vec =
                gather_active_row_kern_common_rdot(Sigma_inv_mat_lower, idx_K_corr_max_abs_row_sum);
    else
        kern_term_hp_grad.active_row_kern_common_rdot_vec.zeros(n_train);
    // The mirrored term's active row, which the eta gradient needs, from the packed triangle that holds it.
    if (symmetry_spec.is_on() && has_active_row)
        kern_term_hp_grad.active_row_kern_common_rdot_mirror_vec =
                gather_active_row_packed_vec(kern_common_rdot_mirror_packed_vec, idx_K_corr_max_abs_row_sum, n_train);

    GPFLASH_CHECK(check_kern_term_hp_grad(kern_term_hp_grad, "calc_kern_term_hp_grad"));
    return kern_term_hp_grad;
}

// The three factors between the active row's point and every other point, read straight off the runs the fill left in
// the strict upper triangle. A factor the fill did not store, since the pair's block does not need it, is zero, and so
// are all of them where idx_K_corr_max_abs_row_sum is -1.
inline void gather_active_row_factors_with_f_grad(
        const arma::mat& Sigma_inv_mat_lower,
        const int idx_K_corr_max_abs_row_sum,
        const KernMatRowLayout& kern_mat_row_layout,
        KernTermHpGrad& kern_term_hp_grad_out) {
    const int n_train = kern_mat_row_layout.n_train;
    kern_term_hp_grad_out.active_row_kern_common_rdot_vec.zeros(n_train);
    kern_term_hp_grad_out.active_row_kern_common_rdot2_vec.zeros(n_train);
    kern_term_hp_grad_out.active_row_kern_common_rdot3_vec.zeros(n_train);
    if (idx_K_corr_max_abs_row_sum == -1) return;

    const int idx_active_point = kern_mat_row_layout.idx_point(idx_K_corr_max_abs_row_sum);
    for (int i_train = 0; i_train < n_train; ++i_train) {
        if (i_train == idx_active_point) continue;
        const int idx_point_col = std::min(i_train, idx_active_point);
        const int n_below = n_train - 1 - idx_point_col;
        const int i_below = std::max(i_train, idx_active_point) - idx_point_col - 1;
        const int idx_col_factor = kern_mat_row_layout.idx_col_factor(idx_point_col);
        kern_term_hp_grad_out.active_row_kern_common_rdot_vec(i_train) = Sigma_inv_mat_lower(i_below, idx_col_factor);
        if (kern_mat_row_layout.is_point_w_der(idx_point_col))
            kern_term_hp_grad_out.active_row_kern_common_rdot2_vec(i_train) =
                    Sigma_inv_mat_lower(i_below, idx_col_factor + 1);
        if (kern_mat_row_layout.is_point_w_der(std::max(i_train, idx_active_point)))
            kern_term_hp_grad_out.active_row_kern_common_rdot3_vec(i_train) =
                    Sigma_inv_mat_lower(n_below + i_below, idx_col_factor);
    }
}

// The pair term of a gradient-enhanced model, 2 sum_{i>j} <Psi_blk(i, j), d(K_blk(i, j))/d(hp)>. K's diagonal enters
// through calc_kern_diag_hp_grad_vec alone. The other entries of a diagonal block are identically zero, except in a
// symmetry model, where the sweep adds the strict lower triangle of each mirrored one. The columns of the points
// without derivatives hold one value per pair, and take calc_kern_term_hp_grad's sum.
//
// Chunks of point columns run in parallel, each thread with its own scratch and each chunk with its own sum, added in
// chunk order after the sweep so the gradient is the same at any thread count. Both are allocated before the region,
// because an exception escaping an OpenMP block terminates. The outer sigma_k^2 is the caller's.
//
// Sigma_inv_mat_lower is read only: Psi's Sigma^-1 (SigmaGrad.hpp) lower with diag, the three factors strict upper.
inline KernTermHpGrad calc_kern_term_hp_grad_with_f_grad(
        const kernel::KernelBase& kern_fun,
        const kernel::HpGradInputs& hp_grad_inputs,
        const arma::vec& lin_sol_sigma_residual_vec,
        const arma::mat& Sigma_inv_mat_lower,
        const int idx_K_corr_max_abs_row_sum,
        const SymmetrySpec& symmetry_spec,
        const arma::vec& kern_common_mirror_packed_vec) {
    const bool has_symmetry = symmetry_spec.is_on();
    const double parity_sign = symmetry_spec.parity_sign();
    const int n_dim = static_cast<int>(hp_grad_inputs.hp_gamma_vec.n_elem);
    const int n_hp_kern_extra = kern_fun.n_hp_kern_extra(n_dim);
    const int n_train = static_cast<int>(hp_grad_inputs.X_ntrain_ndim_mat.n_rows);
    const KernMatRowLayout& kern_mat_row_layout = hp_grad_inputs.kern_mat_row_layout;
    const int n_row_per_point_w_der = kern_mat_row_layout.n_row_per_point_w_der();
    const int n_row = static_cast<int>(lin_sol_sigma_residual_vec.n_elem);

    // Each thread's slice: its adjoint block, then the contraction's scratch. A point without derivatives uses it for
    // its adjoint column, one entry per point below.
    const std::ptrdiff_t n_adjoint_blk = static_cast<std::ptrdiff_t>(n_row_per_point_w_der) * n_row_per_point_w_der;
    const std::ptrdiff_t n_slice = calc_n_elem_unshared(std::max(
            n_adjoint_blk + 3 * static_cast<std::ptrdiff_t>(n_dim),
            static_cast<std::ptrdiff_t>(n_train - kern_mat_row_layout.n_train_w_der)));
    const int n_thread = (n_row >= PERF_OMP_MIN_N_POINT) ? GPFLASH_OMP_MAX_THREADS() : 1;
    arma::vec slice_thread_vec(static_cast<arma::uword>(n_thread * n_slice), arma::fill::zeros);
    double* slice_thread_ptr = slice_thread_vec.memptr();
    // The last point column has no block below the diagonal.
    const int n_point_col = has_symmetry ? n_train : n_train - 1;
    const int n_point_col_chunk = (n_point_col + PERF_OMP_POINT_COL_CHUNK - 1) / PERF_OMP_POINT_COL_CHUNK;
    // Each column is padded so that no two threads write one cache line.
    arma::mat d_mll_d_hp_gamma_ncolstride_npointcolchunk_mat(
            calc_n_elem_unshared(n_dim), n_point_col_chunk, arma::fill::zeros);
    arma::mat d_mll_d_hp_kern_extra_ncolstride_npointcolchunk_mat(
            n_hp_kern_extra > 0 ? calc_n_elem_unshared(n_hp_kern_extra) : 0, n_point_col_chunk, arma::fill::zeros);
    const double* GPFLASH_RESTRICT lin_sol_ptr = lin_sol_sigma_residual_vec.memptr();
    // Sigma^-1 and the factors share this buffer, so they share one unqualified base pointer (calc_kern_term_hp_grad).
    const double* sigma_inv_and_factor_ptr = Sigma_inv_mat_lower.memptr();

#pragma omp parallel for schedule(dynamic, 1) if (n_row >= gpflash::PERF_OMP_MIN_N_POINT) num_threads(n_thread)
    for (int i_point_col_chunk = 0; i_point_col_chunk < n_point_col_chunk; ++i_point_col_chunk) {
        double* d_mll_d_hp_gamma_local_ptr = d_mll_d_hp_gamma_ncolstride_npointcolchunk_mat.colptr(i_point_col_chunk);
        // Null asks the kernel for no extras term.
        double* d_mll_d_hp_kern_extra_local_ptr = (n_hp_kern_extra > 0)
                ? d_mll_d_hp_kern_extra_ncolstride_npointcolchunk_mat.colptr(i_point_col_chunk)
                : nullptr;
        double* GPFLASH_RESTRICT adjoint_blk_ptr =
                slice_thread_ptr + static_cast<std::ptrdiff_t>(GPFLASH_OMP_THREAD_NUM()) * n_slice;
        double* contraction_scratch_ptr = adjoint_blk_ptr + n_adjoint_blk;
        // The mirrored term's share of the pair (i, j), against the same adjoint block.
        const auto add_mirrored_blk = [&](const std::ptrdiff_t idx_point_i, const std::ptrdiff_t idx_point_j) {
            const MirrorFactors factors = make_signed_mirror_factors(
                    kern_common_mirror_packed_vec,
                    parity_sign,
                    static_cast<int>(idx_point_i),
                    static_cast<int>(idx_point_j),
                    kern_mat_row_layout);
            kern_fun.add_hp_grad_contribution_with_f_grad(
                    hp_grad_inputs,
                    static_cast<int>(idx_point_i),
                    static_cast<int>(idx_point_j),
                    adjoint_blk_ptr,
                    factors.kern_common_rdot,
                    factors.kern_common_rdot2,
                    factors.kern_common_rdot3,
                    symmetry_spec.mirror_sign_vec.memptr(),
                    contraction_scratch_ptr,
                    d_mll_d_hp_gamma_local_ptr,
                    d_mll_d_hp_kern_extra_local_ptr);
        };
        // Every pair of a point without derivatives, which is one value: A_ij = Psi_ij c^(rdot)_ij, then the mirrored
        // term's.
        const auto add_val_only_col = [&](const int idx_point_col) {
            const int n_below = n_train - 1 - idx_point_col;
            if (n_below == 0) return;
            const std::ptrdiff_t idx_row_col = kern_mat_row_layout.idx_val_row(idx_point_col);
            const double lin_sol_col = lin_sol_ptr[idx_row_col];
            const double* lin_sol_below_ptr = lin_sol_ptr + idx_row_col + 1;
            const double* sigma_inv_col_ptr = sigma_inv_and_factor_ptr + idx_row_col * n_row + idx_row_col + 1;
            double* A_col_ptr = adjoint_blk_ptr;
            const auto fill_A_col = [&](const double sign, const double* kern_common_rdot_col_ptr) {
                fill_signed_A_col(
                        n_below,
                        lin_sol_below_ptr,
                        lin_sol_col,
                        sigma_inv_col_ptr,
                        kern_common_rdot_col_ptr,
                        sign,
                        A_col_ptr);
            };
            const std::ptrdiff_t idx_col_factor = kern_mat_row_layout.idx_col_factor(idx_point_col);
            fill_A_col(1.0, sigma_inv_and_factor_ptr + idx_col_factor * n_row);
            kern_fun.add_hp_grad_contribution(
                    hp_grad_inputs,
                    idx_point_col,
                    idx_point_col + 1,
                    n_train,
                    A_col_ptr,
                    /*mirror_sign_ptr=*/nullptr,
                    d_mll_d_hp_gamma_local_ptr,
                    d_mll_d_hp_kern_extra_local_ptr);
            if (!has_symmetry) return;
            fill_A_col(
                    parity_sign,
                    kern_common_mirror_packed_vec.memptr() + calc_packed_lower_offset(idx_point_col, n_train) + 1);
            kern_fun.add_hp_grad_contribution(
                    hp_grad_inputs,
                    idx_point_col,
                    idx_point_col + 1,
                    n_train,
                    A_col_ptr,
                    symmetry_spec.mirror_sign_vec.memptr(),
                    d_mll_d_hp_gamma_local_ptr,
                    d_mll_d_hp_kern_extra_local_ptr);
        };
        const int idx_point_col_end = std::min(n_point_col, (i_point_col_chunk + 1) * PERF_OMP_POINT_COL_CHUNK);
        for (int idx_point_col = i_point_col_chunk * PERF_OMP_POINT_COL_CHUNK; idx_point_col < idx_point_col_end;
             ++idx_point_col) {
            if (!kern_mat_row_layout.is_point_w_der(idx_point_col)) {
                add_val_only_col(idx_point_col);
                continue;
            }
            const std::ptrdiff_t n_below = n_train - 1 - idx_point_col;
            const std::ptrdiff_t idx_row_point_col = kern_mat_row_layout.idx_val_row(idx_point_col);
            const std::ptrdiff_t idx_col_factor = kern_mat_row_layout.idx_col_factor(idx_point_col);
            const double* kern_common_rdot_ptr = sigma_inv_and_factor_ptr + idx_col_factor * n_row;
            const double* kern_common_rdot2_ptr = kern_common_rdot_ptr + n_row;
            const double* kern_common_rdot3_ptr = kern_common_rdot_ptr + n_below;

            // The diagonal block is symmetric, so its strict lower triangle stands for both halves, as the blocks below
            // the diagonal do.
            if (has_symmetry) {
                for (std::ptrdiff_t i_blk_col = 0; i_blk_col < n_row_per_point_w_der; ++i_blk_col) {
                    const std::ptrdiff_t idx_row_col = idx_row_point_col + i_blk_col;
                    const double* sigma_inv_blk_col_ptr =
                            sigma_inv_and_factor_ptr + idx_row_col * n_row + idx_row_point_col;
                    double* adjoint_blk_col_ptr = adjoint_blk_ptr + i_blk_col * n_row_per_point_w_der;
                    std::fill_n(adjoint_blk_col_ptr, i_blk_col + 1, 0.0);
                    for (std::ptrdiff_t i_blk_row = i_blk_col + 1; i_blk_row < n_row_per_point_w_der; ++i_blk_row)
                        adjoint_blk_col_ptr[i_blk_row] = calc_psi_val(
                                lin_sol_ptr[idx_row_point_col + i_blk_row],
                                lin_sol_ptr[idx_row_col],
                                sigma_inv_blk_col_ptr[i_blk_row]);
                }
                add_mirrored_blk(idx_point_col, idx_point_col);
            }

            for (std::ptrdiff_t i_below = 0; i_below < n_below; ++i_below) {
                const std::ptrdiff_t idx_point_row = idx_point_col + 1 + i_below;
                const std::ptrdiff_t idx_row_point_row =
                        kern_mat_row_layout.idx_val_row(static_cast<int>(idx_point_row));
                const bool is_row_w_der = kern_mat_row_layout.is_point_w_der(static_cast<int>(idx_point_row));
                for (std::ptrdiff_t i_blk_col = 0; i_blk_col < n_row_per_point_w_der; ++i_blk_col) {
                    const std::ptrdiff_t idx_row_col = idx_row_point_col + i_blk_col;
                    const double lin_sol_col = lin_sol_ptr[idx_row_col];
                    const double* GPFLASH_RESTRICT sigma_inv_blk_col_ptr =
                            sigma_inv_and_factor_ptr + idx_row_col * n_row + idx_row_point_row;
                    double* GPFLASH_RESTRICT adjoint_blk_col_ptr = adjoint_blk_ptr + i_blk_col * n_row_per_point_w_der;
                    if (!is_row_w_der) {
                        adjoint_blk_col_ptr[0] =
                                calc_psi_val(lin_sol_ptr[idx_row_point_row], lin_sol_col, sigma_inv_blk_col_ptr[0]);
                        continue;
                    }
                    GPFLASH_OMP_SIMD
                    for (std::ptrdiff_t i_blk_row = 0; i_blk_row < n_row_per_point_w_der; ++i_blk_row)
                        adjoint_blk_col_ptr[i_blk_row] = calc_psi_val(
                                lin_sol_ptr[idx_row_point_row + i_blk_row],
                                lin_sol_col,
                                sigma_inv_blk_col_ptr[i_blk_row]);
                }
                // c^(rdot3) is stored only for a pair of points that both have derivatives.
                const double kern_common_rdot3 = is_row_w_der ? kern_common_rdot3_ptr[i_below] : 0.0;
                kern_fun.add_hp_grad_contribution_with_f_grad(
                        hp_grad_inputs,
                        static_cast<int>(idx_point_row),
                        idx_point_col,
                        adjoint_blk_ptr,
                        kern_common_rdot_ptr[i_below],
                        kern_common_rdot2_ptr[i_below],
                        kern_common_rdot3,
                        /*mirror_sign_ptr=*/nullptr,
                        contraction_scratch_ptr,
                        d_mll_d_hp_gamma_local_ptr,
                        d_mll_d_hp_kern_extra_local_ptr);
                if (has_symmetry) add_mirrored_blk(idx_point_row, idx_point_col);
            }
        }
    }

    KernTermHpGrad kern_term_hp_grad;
    kern_term_hp_grad.kern_hp_grad.d_mll_d_hp_gamma_vec.zeros(n_dim);
    kern_term_hp_grad.kern_hp_grad.d_mll_d_hp_kern_extra_vec.zeros(n_hp_kern_extra);
    for (int i_point_col_chunk = 0; i_point_col_chunk < n_point_col_chunk; ++i_point_col_chunk) {
        kern_term_hp_grad.kern_hp_grad.d_mll_d_hp_gamma_vec +=
                d_mll_d_hp_gamma_ncolstride_npointcolchunk_mat.col(i_point_col_chunk).head(n_dim);
        if (n_hp_kern_extra > 0)
            kern_term_hp_grad.kern_hp_grad.d_mll_d_hp_kern_extra_vec +=
                    d_mll_d_hp_kern_extra_ncolstride_npointcolchunk_mat.col(i_point_col_chunk).head(n_hp_kern_extra);
    }
    // The sweep covered the blocks below the diagonal, and the transposed block above contracts to the same value.
    kern_term_hp_grad.kern_hp_grad.d_mll_d_hp_gamma_vec *= 2.0;
    kern_term_hp_grad.kern_hp_grad.d_mll_d_hp_kern_extra_vec *= 2.0;

    gather_active_row_factors_with_f_grad(
            Sigma_inv_mat_lower, idx_K_corr_max_abs_row_sum, kern_mat_row_layout, kern_term_hp_grad);
    GPFLASH_CHECK(check_kern_term_hp_grad(kern_term_hp_grad, "calc_kern_term_hp_grad_with_f_grad"));
    return kern_term_hp_grad;
}

}  // namespace detail
}  // namespace gpflash
