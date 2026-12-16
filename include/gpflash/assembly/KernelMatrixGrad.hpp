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

#include "gpflash/assembly/KernTermHpGrad.hpp"  // KernTermHpGrad, check_kern_term_hp_grad
#include "gpflash/assembly/SigmaGrad.hpp"       // calc_psi_val
#include "gpflash/assembly/SymmetryMatrix.hpp"  // calc_packed_lower_offset, gather_active_row_packed_vec
#include "gpflash/core/Platform.hpp"            // GPFLASH_RESTRICT, OMP constants
#include "gpflash/inputs/SymmetrySpec.hpp"      // SymmetrySpec
#include "gpflash/inputs/TrainingData.hpp"      // calc_n_row_per_point
#include "gpflash/kernels/HpGradInputs.hpp"     // kernel::HpGradInputs
#include "gpflash/kernels/KernelBase.hpp"       // kernel::KernelBase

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

// The pair term, 2 sum_{i>j} A_ij h^(alpha,l)_ij with A = Psi .* C^(rdot), one column of A at a time in a
// thread-local buffer. The factor of two is applied here; the outer sigma_k^2 is the caller's.
//
// The active row's c^(rdot) is scattered one entry per column, so the sweep gathers it as it passes rather than
// in a second pass. idx_K_corr_max_abs_row_sum of -1 asks for none, and it comes back zero.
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
    const int n_dim = static_cast<int>(hp_grad_inputs.hp_gamma_vec.n_elem);
    const int n_hp_kern_extra = kern_fun.n_hp_kern_extra(n_dim);
    const int n_train = static_cast<int>(lin_sol_sigma_residual_vec.n_elem);
    const bool has_active_row = (idx_K_corr_max_abs_row_sum != -1);
    const bool has_symmetry = symmetry_spec.is_on();
    const double parity_sign = symmetry_spec.parity_sign();

    KernTermHpGrad kern_term_hp_grad;
    arma::vec& d_mll_d_hp_gamma_vec = kern_term_hp_grad.d_mll_d_hp_gamma_vec;
    arma::vec& d_mll_d_hp_kern_extra_vec = kern_term_hp_grad.d_mll_d_hp_kern_extra_vec;
    d_mll_d_hp_gamma_vec.zeros(n_dim);
    d_mll_d_hp_kern_extra_vec.zeros(n_hp_kern_extra);

    const double* kern_common_rdot_mirror_packed_ptr =
            has_symmetry ? kern_common_rdot_mirror_packed_vec.memptr() : nullptr;

    kern_term_hp_grad.active_row_kern_common_rdot_vec.zeros(n_train);
    double* GPFLASH_RESTRICT active_row_kern_common_rdot_ptr =
            kern_term_hp_grad.active_row_kern_common_rdot_vec.memptr();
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
    arma::mat d_mll_d_hp_gamma_ndim_ncolchunk_mat(n_dim, n_col_chunk, arma::fill::zeros);
    arma::mat d_mll_d_hp_kern_extra_nhpkernextra_ncolchunk_mat(n_hp_kern_extra, n_col_chunk, arma::fill::zeros);
    const auto sweep_columns = [&]() {
        arma::vec A_col_vec(n_train, arma::fill::none);
        double* GPFLASH_RESTRICT A_col_ptr = A_col_vec.memptr();
        // The mirrored term's adjoint column. Sized only where symmetry is on.
        arma::vec A_mirror_col_vec(has_symmetry ? n_train : 0, arma::fill::none);
        double* GPFLASH_RESTRICT A_mirror_col_ptr = A_mirror_col_vec.memptr();

#pragma omp for schedule(dynamic, 1) nowait
        for (int i_col_chunk = 0; i_col_chunk < n_col_chunk; ++i_col_chunk) {
            double* d_mll_d_hp_gamma_local_ptr = d_mll_d_hp_gamma_ndim_ncolchunk_mat.colptr(i_col_chunk);
            // Null asks the kernel for no extras term.
            double* d_mll_d_hp_kern_extra_local_ptr = (n_hp_kern_extra > 0)
                    ? d_mll_d_hp_kern_extra_nhpkernextra_ncolchunk_mat.colptr(i_col_chunk)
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
                // Columns left of the active row hold one of its entries each, its own column holds the rest, so no
                // entry is written twice.
                if (has_active_row) {
                    if (i_col < idx_K_corr_max_abs_row_sum)
                        active_row_kern_common_rdot_ptr[i_col] =
                                kern_common_rdot_col_ptr[idx_K_corr_max_abs_row_sum - i_col - 1];
                    else if (i_col == idx_K_corr_max_abs_row_sum)
                        for (int i_row = i_col + 1; i_row < n_train; ++i_row)
                            active_row_kern_common_rdot_ptr[i_row] = kern_common_rdot_col_ptr[i_row - i_col - 1];
                }
                // A_ij = Psi_ij c^(rdot)_ij, as the GpFlash paper writes it. Psi is what the two terms share, so a
                // symmetry model forms both adjoints from one pass over it, and parity_sign is folded into the mirrored
                // one so both terms accumulate into the same running sum.
                //
                // Two loops rather than one with a test inside: the condition is invariant over the sweep, and this
                // is the MLL gradient's hottest loop.
                if (has_symmetry) {
                    const double* GPFLASH_RESTRICT kern_common_rdot_mirror_col_ptr =
                            kern_common_rdot_mirror_packed_ptr + calc_packed_lower_offset(i_col, n_train) + 1;
                    for (int i_row = i_col + 1; i_row < n_train; ++i_row) {
                        const int i_below = i_row - i_col - 1;
                        const double psi_val = calc_psi_val(lin_sol_col, lin_sol_ptr[i_row], sigma_inv_col_ptr[i_row]);
                        A_col_ptr[i_below] = psi_val * kern_common_rdot_col_ptr[i_below];
                        A_mirror_col_ptr[i_below] = parity_sign * psi_val * kern_common_rdot_mirror_col_ptr[i_below];
                    }
                } else {
                    for (int i_row = i_col + 1; i_row < n_train; ++i_row) {
                        const int i_below = i_row - i_col - 1;
                        const double psi_val = calc_psi_val(lin_sol_col, lin_sol_ptr[i_row], sigma_inv_col_ptr[i_row]);
                        A_col_ptr[i_below] = psi_val * kern_common_rdot_col_ptr[i_below];
                    }
                }
                // Point i_col against every point below it in the column, in the kernel's own int indices.
                kern_fun.add_hp_gradient_contribution(
                        hp_grad_inputs,
                        i_col,
                        i_col + 1,
                        n_train,
                        A_col_ptr,
                        d_mll_d_hp_gamma_local_ptr,
                        d_mll_d_hp_kern_extra_local_ptr);
                if (has_symmetry)
                    kern_fun.add_hp_gradient_contribution_mirrored(
                            hp_grad_inputs,
                            i_col,
                            i_col + 1,
                            n_train,
                            A_mirror_col_ptr,
                            symmetry_spec.mirror_sign_vec,
                            d_mll_d_hp_gamma_local_ptr,
                            d_mll_d_hp_kern_extra_local_ptr);
            }
        }
    };

#pragma omp parallel if (n_train >= PERF_OMP_MIN_N_POINT)
    sweep_columns();

    for (int i_col_chunk = 0; i_col_chunk < n_col_chunk; ++i_col_chunk) {
        d_mll_d_hp_gamma_vec += d_mll_d_hp_gamma_ndim_ncolchunk_mat.col(i_col_chunk);
        d_mll_d_hp_kern_extra_vec += d_mll_d_hp_kern_extra_nhpkernextra_ncolchunk_mat.col(i_col_chunk);
    }

    // A and H are both symmetric, so the strict lower triangle the sweep covered stands for both halves.
    d_mll_d_hp_gamma_vec *= 2.0;
    d_mll_d_hp_kern_extra_vec *= 2.0;

    // The mirrored term's active row, which the eta gradient needs, from the packed triangle that holds it.
    if (has_symmetry && has_active_row)
        kern_term_hp_grad.active_row_kern_common_rdot_mirror_vec =
                gather_active_row_packed_vec(kern_common_rdot_mirror_packed_vec, idx_K_corr_max_abs_row_sum, n_train);

    GPFLASH_CHECK(check_kern_term_hp_grad(kern_term_hp_grad, "calc_kern_term_hp_grad"));
    return kern_term_hp_grad;
}

// The three factors between the active row's point and every other point, read straight off the runs the fill left in
// the strict upper triangle. idx_K_corr_max_abs_row_sum of -1 asks for none, and they come back zero.
inline void gather_active_row_factors_with_f_grad(
        const arma::mat& Sigma_inv_mat_lower,
        const int idx_K_corr_max_abs_row_sum,
        const int n_train,
        const int n_row_per_point,
        KernTermHpGrad& kern_term_hp_grad_out) {
    kern_term_hp_grad_out.active_row_kern_common_rdot_vec.zeros(n_train);
    kern_term_hp_grad_out.active_row_kern_common_rdot2_vec.zeros(n_train);
    kern_term_hp_grad_out.active_row_kern_common_rdot3_vec.zeros(n_train);
    if (idx_K_corr_max_abs_row_sum == -1) return;

    const int idx_active_point = idx_K_corr_max_abs_row_sum / n_row_per_point;
    for (int i_train = 0; i_train < n_train; ++i_train) {
        if (i_train == idx_active_point) continue;
        const int idx_point_col = std::min(i_train, idx_active_point);
        const int n_below = n_train - 1 - idx_point_col;
        const int i_below = std::max(i_train, idx_active_point) - idx_point_col - 1;
        const int idx_col_factor = n_below * n_row_per_point;
        kern_term_hp_grad_out.active_row_kern_common_rdot_vec(i_train) = Sigma_inv_mat_lower(i_below, idx_col_factor);
        kern_term_hp_grad_out.active_row_kern_common_rdot2_vec(i_train) =
                Sigma_inv_mat_lower(n_below + i_below, idx_col_factor);
        kern_term_hp_grad_out.active_row_kern_common_rdot3_vec(i_train) =
                Sigma_inv_mat_lower(i_below, idx_col_factor + 1);
    }
}

// The pair term of a gradient-enhanced model, 2 sum_{i>j} <Psi_blk(i, j), d(K_blk(i, j))/d(gamma_l)>. The diagonal
// blocks enter only through calc_kern_diag_hp_grad_vec, their off-diagonal entries being identically zero. Chunks of
// point columns run in parallel, each thread with its own scratch and each chunk with its own sum, added in chunk order
// after the sweep so the gradient is the same at any thread count. Both are allocated before the region, because an
// exception escaping an OpenMP block terminates. The outer sigma_k^2 is the caller's.
//
// Sigma_inv_mat_lower is read only: Psi's Sigma^-1 (SigmaGrad.hpp) lower with diag, the three factors strict upper.
inline KernTermHpGrad calc_kern_term_hp_grad_with_f_grad(
        const kernel::KernelBase& kern_fun,
        const kernel::HpGradInputs& hp_grad_inputs,
        const arma::vec& lin_sol_sigma_residual_vec,
        const arma::mat& Sigma_inv_mat_lower,
        const int idx_K_corr_max_abs_row_sum) {
    const int n_dim = static_cast<int>(hp_grad_inputs.hp_gamma_vec.n_elem);
    const int n_train = static_cast<int>(hp_grad_inputs.X_ntrain_ndim_mat.n_rows);
    const int n_row_per_point = calc_n_row_per_point(n_dim, /*has_f_grad=*/true);
    const int n_row = static_cast<int>(lin_sol_sigma_residual_vec.n_elem);

    // Each thread's slice: its adjoint block, then the contraction's scratch.
    const std::ptrdiff_t n_adjoint_blk = static_cast<std::ptrdiff_t>(n_row_per_point) * n_row_per_point;
    const std::ptrdiff_t n_slice = n_adjoint_blk + 3 * static_cast<std::ptrdiff_t>(n_dim);
    const int n_thread = (n_row >= PERF_OMP_MIN_N_POINT) ? GPFLASH_OMP_MAX_THREADS() : 1;
    arma::vec slice_thread_vec(static_cast<arma::uword>(n_thread * n_slice), arma::fill::zeros);
    double* slice_thread_ptr = slice_thread_vec.memptr();
    const int n_point_col = n_train - 1;  // the last point column has no block below the diagonal
    const int n_point_col_chunk = (n_point_col + PERF_OMP_POINT_COL_CHUNK - 1) / PERF_OMP_POINT_COL_CHUNK;
    arma::mat d_mll_d_hp_gamma_ndim_npointcolchunk_mat(n_dim, n_point_col_chunk, arma::fill::zeros);
    const double* GPFLASH_RESTRICT lin_sol_ptr = lin_sol_sigma_residual_vec.memptr();
    // Sigma^-1 and the factors share this buffer, so they share one unqualified base pointer (calc_kern_term_hp_grad).
    const double* sigma_inv_and_factor_ptr = Sigma_inv_mat_lower.memptr();

#pragma omp parallel for schedule(dynamic, 1) if (n_row >= gpflash::PERF_OMP_MIN_N_POINT) num_threads(n_thread)
    for (int i_point_col_chunk = 0; i_point_col_chunk < n_point_col_chunk; ++i_point_col_chunk) {
        double* d_mll_d_hp_gamma_local_ptr = d_mll_d_hp_gamma_ndim_npointcolchunk_mat.colptr(i_point_col_chunk);
        double* GPFLASH_RESTRICT adjoint_blk_ptr =
                slice_thread_ptr + static_cast<std::ptrdiff_t>(GPFLASH_OMP_THREAD_NUM()) * n_slice;
        double* contraction_scratch_ptr = adjoint_blk_ptr + n_adjoint_blk;
        const int idx_point_col_end = std::min(n_point_col, (i_point_col_chunk + 1) * PERF_OMP_POINT_COL_CHUNK);
        for (int idx_point_col = i_point_col_chunk * PERF_OMP_POINT_COL_CHUNK; idx_point_col < idx_point_col_end;
             ++idx_point_col) {
            const std::ptrdiff_t n_below = n_train - 1 - idx_point_col;
            const std::ptrdiff_t idx_row_point_col = static_cast<std::ptrdiff_t>(idx_point_col) * n_row_per_point;
            const std::ptrdiff_t idx_col_factor = n_below * n_row_per_point;
            const double* kern_common_rdot_ptr = sigma_inv_and_factor_ptr + idx_col_factor * n_row;
            const double* kern_common_rdot2_ptr = kern_common_rdot_ptr + n_below;
            const double* kern_common_rdot3_ptr = sigma_inv_and_factor_ptr + (idx_col_factor + 1) * n_row;

            for (std::ptrdiff_t i_below = 0; i_below < n_below; ++i_below) {
                const std::ptrdiff_t idx_point_row = idx_point_col + 1 + i_below;
                const std::ptrdiff_t idx_row_point_row = idx_point_row * n_row_per_point;
                for (std::ptrdiff_t i_blk_col = 0; i_blk_col < n_row_per_point; ++i_blk_col) {
                    const std::ptrdiff_t idx_row_col = idx_row_point_col + i_blk_col;
                    const double lin_sol_col = lin_sol_ptr[idx_row_col];
                    const double* GPFLASH_RESTRICT sigma_inv_blk_col_ptr =
                            sigma_inv_and_factor_ptr + idx_row_col * n_row + idx_row_point_row;
                    double* GPFLASH_RESTRICT adjoint_blk_col_ptr = adjoint_blk_ptr + i_blk_col * n_row_per_point;
                    GPFLASH_OMP_SIMD
                    for (std::ptrdiff_t i_blk_row = 0; i_blk_row < n_row_per_point; ++i_blk_row)
                        adjoint_blk_col_ptr[i_blk_row] = calc_psi_val(
                                lin_sol_ptr[idx_row_point_row + i_blk_row],
                                lin_sol_col,
                                sigma_inv_blk_col_ptr[i_blk_row]);
                }
                kern_fun.add_hp_gradient_contribution_with_f_grad(
                        hp_grad_inputs,
                        static_cast<int>(idx_point_row),
                        idx_point_col,
                        adjoint_blk_ptr,
                        kern_common_rdot_ptr[i_below],
                        kern_common_rdot2_ptr[i_below],
                        kern_common_rdot3_ptr[i_below],
                        contraction_scratch_ptr,
                        d_mll_d_hp_gamma_local_ptr);
            }
        }
    }

    KernTermHpGrad kern_term_hp_grad;
    kern_term_hp_grad.d_mll_d_hp_gamma_vec.zeros(n_dim);
    kern_term_hp_grad.d_mll_d_hp_kern_extra_vec.zeros(kern_fun.n_hp_kern_extra(n_dim));
    for (int i_point_col_chunk = 0; i_point_col_chunk < n_point_col_chunk; ++i_point_col_chunk)
        kern_term_hp_grad.d_mll_d_hp_gamma_vec += d_mll_d_hp_gamma_ndim_npointcolchunk_mat.col(i_point_col_chunk);
    // The sweep covered the blocks below the diagonal, and the mirrored block above contracts to the same value.
    kern_term_hp_grad.d_mll_d_hp_gamma_vec *= 2.0;

    gather_active_row_factors_with_f_grad(
            Sigma_inv_mat_lower, idx_K_corr_max_abs_row_sum, n_train, n_row_per_point, kern_term_hp_grad);
    GPFLASH_CHECK(check_kern_term_hp_grad(kern_term_hp_grad, "calc_kern_term_hp_grad_with_f_grad"));
    return kern_term_hp_grad;
}

}  // namespace detail
}  // namespace gpflash
