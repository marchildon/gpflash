/**
 * InnerProducts.hpp -- lhs^T rhs, for column-major operands.
 *
 * Free of GP vocabulary: these are BLAS wrappers, so lhs/rhs name each operand's position in the
 * product, not what a caller puts there. The operands share their row count, the contracted dimension, and each
 * has its own column count. Callers here pass scaled feature points one per column, but nothing depends on that.
 *
 * scale_factor is BLAS's alpha.
 *
 * Two shapes, one BLAS call each: a matrix against another matrix (DGEMM), and against itself (DSYRK, which fills
 * one triangle because the result is symmetric). Then the products of a tall matrix with a vector or a few.
 */
#pragma once

#include <algorithm>  // std::max, std::min
#include <cstddef>

#include <armadillo>
#include "gpflash/core/PerformanceConstants.hpp"  // PERF_*
#include "gpflash/core/Platform.hpp"              // GPFLASH_RESTRICT, GPFLASH_OMP_SIMD_REDUCTION, GPFLASH_SIMD_CLONES
#include "gpflash/linear_algebra/BlasLapack.hpp"  // gpflash::blas and gpflash::lapack

namespace gpflash {
namespace detail {

// A leading dimension as BLAS requires it, at least 1 even for a matrix with no rows: with 0 it refuses the call and
// writes nothing.
inline arma::blas_int to_blas_ld(const arma::blas_int n_row) { return n_row > 1 ? n_row : 1; }

// inner_prod_mat_lower_out with diag = lhs^T lhs
//
// One DSYRK over the lower triangle and the diagonal. The diagonal comes out holding ||lhs_i||^2, which a
// caller gathers as the squared norms.
inline void fill_inner_prod_self_lower_tri(const arma::mat& lhs_mat, arma::mat& inner_prod_mat_lower_out) {
    const char uplo = 'L', trans = 'T';
    const arma::blas_int N = static_cast<arma::blas_int>(lhs_mat.n_cols);
    const arma::blas_int K_dim = static_cast<arma::blas_int>(lhs_mat.n_rows);
    const double blas_alpha = 1.0, blas_beta = 0.0;
    const arma::blas_int lda = to_blas_ld(K_dim), ldc = to_blas_ld(N);

    inner_prod_mat_lower_out.set_size(lhs_mat.n_cols, lhs_mat.n_cols);
    // No rows, such as a mirror that flips every feature: the product is zero, which beta = 0 writes.
    gpflash::blas::syrk(
            uplo,
            trans,
            N,
            K_dim,
            blas_alpha,
            lhs_mat.memptr(),
            lda,
            blas_beta,
            inner_prod_mat_lower_out.memptr(),
            ldc);
}

// inner_prod_mat_out = scale_factor * lhs^T rhs
inline void fill_inner_prod_mat(
        const arma::mat& lhs_mat, const arma::mat& rhs_mat, const double scale_factor, arma::mat& inner_prod_mat_out) {
    const char trans_a = 'T', trans_b = 'N';
    const arma::blas_int M = static_cast<arma::blas_int>(lhs_mat.n_cols);
    const arma::blas_int N = static_cast<arma::blas_int>(rhs_mat.n_cols);
    const arma::blas_int K_dim = static_cast<arma::blas_int>(lhs_mat.n_rows);
    const arma::blas_int lda = to_blas_ld(K_dim), ldb = to_blas_ld(K_dim), ldc = to_blas_ld(M);
    const double blas_alpha = scale_factor, blas_beta = 0.0;

    inner_prod_mat_out.set_size(lhs_mat.n_cols, rhs_mat.n_cols);
    gpflash::blas::gemm(
            trans_a,
            trans_b,
            M,
            N,
            K_dim,
            blas_alpha,
            lhs_mat.memptr(),
            lda,
            rhs_mat.memptr(),
            ldb,
            blas_beta,
            inner_prod_mat_out.memptr(),
            ldc);
}

// ── A tall matrix against a vector or a few ──────────────────────────────────────────────────────────────────────
// For a single query's k_* and the blocked batch mean. Each calls the BLAS, except under
// GPFLASH_BLAS_SKINNY_GEMV_IS_SLOW below the PERF_ACCELERATE_* sizes, where a loop over four columns at a time is
// faster. The outputs are pointers into the caller's scratch.

// lhs^T rhs for two arrays of n_elem entries: the blocked batch mean's k_*^T v_res.
GPFLASH_SIMD_CLONES inline double calc_dot_prod_simd(
        const double* GPFLASH_RESTRICT lhs_ptr, const double* GPFLASH_RESTRICT rhs_ptr, const std::ptrdiff_t n_elem) {
    double dot_prod = 0.0;
    GPFLASH_OMP_SIMD_REDUCTION(+ : dot_prod)
    for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) dot_prod += lhs_ptr[i_elem] * rhs_ptr[i_elem];
    return dot_prod;
}

// prod_ptr (n_row) = mat vec, four columns per pass over the rows.
inline void fill_mat_vec_prod_simd(
        const arma::mat& mat, const double* GPFLASH_RESTRICT vec_ptr, double* GPFLASH_RESTRICT prod_ptr) {
    const std::ptrdiff_t n_row = static_cast<std::ptrdiff_t>(mat.n_rows);
    const arma::uword n_col = mat.n_cols;
    std::fill_n(prod_ptr, n_row, 0.0);
    arma::uword i_col = 0;
    for (; i_col + 4 <= n_col; i_col += 4) {
        const double* GPFLASH_RESTRICT col_0_ptr = mat.colptr(i_col);
        const double* GPFLASH_RESTRICT col_1_ptr = mat.colptr(i_col + 1);
        const double* GPFLASH_RESTRICT col_2_ptr = mat.colptr(i_col + 2);
        const double* GPFLASH_RESTRICT col_3_ptr = mat.colptr(i_col + 3);
        const double vec_0 = vec_ptr[i_col], vec_1 = vec_ptr[i_col + 1];
        const double vec_2 = vec_ptr[i_col + 2], vec_3 = vec_ptr[i_col + 3];
        GPFLASH_OMP_SIMD
        for (std::ptrdiff_t i_row = 0; i_row < n_row; ++i_row)
            prod_ptr[i_row] += col_0_ptr[i_row] * vec_0 + col_1_ptr[i_row] * vec_1 + col_2_ptr[i_row] * vec_2
                    + col_3_ptr[i_row] * vec_3;
    }
    for (; i_col < n_col; ++i_col) {
        const double* GPFLASH_RESTRICT col_ptr = mat.colptr(i_col);
        const double vec_val = vec_ptr[i_col];
        GPFLASH_OMP_SIMD
        for (std::ptrdiff_t i_row = 0; i_row < n_row; ++i_row) prod_ptr[i_row] += col_ptr[i_row] * vec_val;
    }
}

// prod_ptr (n_col) = mat^T vec, four columns per pass over the rows.
inline void fill_mat_transpose_vec_prod_simd(
        const arma::mat& mat, const double* GPFLASH_RESTRICT vec_ptr, double* GPFLASH_RESTRICT prod_ptr) {
    const std::ptrdiff_t n_row = static_cast<std::ptrdiff_t>(mat.n_rows);
    const arma::uword n_col = mat.n_cols;
    arma::uword i_col = 0;
    for (; i_col + 4 <= n_col; i_col += 4) {
        const double* GPFLASH_RESTRICT col_0_ptr = mat.colptr(i_col);
        const double* GPFLASH_RESTRICT col_1_ptr = mat.colptr(i_col + 1);
        const double* GPFLASH_RESTRICT col_2_ptr = mat.colptr(i_col + 2);
        const double* GPFLASH_RESTRICT col_3_ptr = mat.colptr(i_col + 3);
        double prod_0 = 0.0, prod_1 = 0.0, prod_2 = 0.0, prod_3 = 0.0;
        GPFLASH_OMP_SIMD_REDUCTION(+ : prod_0, prod_1, prod_2, prod_3)
        for (std::ptrdiff_t i_row = 0; i_row < n_row; ++i_row) {
            const double vec_val = vec_ptr[i_row];
            prod_0 += col_0_ptr[i_row] * vec_val;
            prod_1 += col_1_ptr[i_row] * vec_val;
            prod_2 += col_2_ptr[i_row] * vec_val;
            prod_3 += col_3_ptr[i_row] * vec_val;
        }
        prod_ptr[i_col] = prod_0;
        prod_ptr[i_col + 1] = prod_1;
        prod_ptr[i_col + 2] = prod_2;
        prod_ptr[i_col + 3] = prod_3;
    }
    for (; i_col < n_col; ++i_col) {
        const double* GPFLASH_RESTRICT col_ptr = mat.colptr(i_col);
        double prod_val = 0.0;
        GPFLASH_OMP_SIMD_REDUCTION(+ : prod_val)
        for (std::ptrdiff_t i_row = 0; i_row < n_row; ++i_row) prod_val += col_ptr[i_row] * vec_ptr[i_row];
        prod_ptr[i_col] = prod_val;
    }
}

// prod_ptr (n_row) = mat vec.
inline void fill_mat_vec_prod(const arma::mat& mat, const double* vec_ptr, double* prod_ptr) {
#if GPFLASH_BLAS_SKINNY_GEMV_IS_SLOW
    if (static_cast<std::ptrdiff_t>(mat.n_rows) < PERF_ACCELERATE_GEMV_MIN_N_ROW
        && static_cast<std::ptrdiff_t>(mat.n_elem) < PERF_ACCELERATE_GEMV_MAX_N_ELEM) {
        fill_mat_vec_prod_simd(mat, vec_ptr, prod_ptr);
        return;
    }
#endif
    const arma::blas_int M = static_cast<arma::blas_int>(mat.n_rows);
    const arma::blas_int N = static_cast<arma::blas_int>(mat.n_cols);
    gpflash::blas::gemv('N', M, N, 1.0, mat.memptr(), to_blas_ld(M), vec_ptr, 1, 0.0, prod_ptr, 1);
}

// prod_ptr (n_col) = mat^T vec.
inline void fill_mat_transpose_vec_prod(const arma::mat& mat, const double* vec_ptr, double* prod_ptr) {
#if GPFLASH_BLAS_SKINNY_GEMV_IS_SLOW
    if (static_cast<std::ptrdiff_t>(mat.n_elem) < PERF_ACCELERATE_GEMV_TRANSPOSE_MIN_N_ELEM) {
        fill_mat_transpose_vec_prod_simd(mat, vec_ptr, prod_ptr);
        return;
    }
#endif
    const arma::blas_int M = static_cast<arma::blas_int>(mat.n_rows);
    const arma::blas_int N = static_cast<arma::blas_int>(mat.n_cols);
    gpflash::blas::gemv('T', M, N, 1.0, mat.memptr(), to_blas_ld(M), vec_ptr, 1, 0.0, prod_ptr, 1);
}

// prod_ptr (n_row, n_rhs) = mat rhs, rhs_ptr (n_col, n_rhs), both contiguous column-major.
inline void fill_mat_mat_prod(
        const arma::mat& mat, const double* rhs_ptr, const std::ptrdiff_t n_rhs, double* prod_ptr) {
    const std::ptrdiff_t n_row = static_cast<std::ptrdiff_t>(mat.n_rows);
    const std::ptrdiff_t n_col = static_cast<std::ptrdiff_t>(mat.n_cols);
#if GPFLASH_BLAS_SKINNY_GEMV_IS_SLOW
    if (n_rhs < PERF_ACCELERATE_GEMM_MIN_N_RHS) {
        for (std::ptrdiff_t i_rhs = 0; i_rhs < n_rhs; ++i_rhs)
            fill_mat_vec_prod(mat, rhs_ptr + i_rhs * n_col, prod_ptr + i_rhs * n_row);
        return;
    }
#endif
    const arma::blas_int M = static_cast<arma::blas_int>(n_row);
    const arma::blas_int K_dim = static_cast<arma::blas_int>(n_col);
    gpflash::blas::gemm(
            'N',
            'N',
            M,
            static_cast<arma::blas_int>(n_rhs),
            K_dim,
            1.0,
            mat.memptr(),
            to_blas_ld(M),
            rhs_ptr,
            to_blas_ld(K_dim),
            0.0,
            prod_ptr,
            to_blas_ld(M));
}

// prod_ptr (n_col, n_rhs) = mat^T rhs, rhs_ptr (n_row, n_rhs), both contiguous column-major.
inline void fill_mat_transpose_mat_prod(
        const arma::mat& mat, const double* rhs_ptr, const std::ptrdiff_t n_rhs, double* prod_ptr) {
    const std::ptrdiff_t n_row = static_cast<std::ptrdiff_t>(mat.n_rows);
    const std::ptrdiff_t n_col = static_cast<std::ptrdiff_t>(mat.n_cols);
#if GPFLASH_BLAS_SKINNY_GEMV_IS_SLOW
    if (n_rhs < PERF_ACCELERATE_GEMM_MIN_N_RHS) {
        for (std::ptrdiff_t i_rhs = 0; i_rhs < n_rhs; ++i_rhs)
            fill_mat_transpose_vec_prod(mat, rhs_ptr + i_rhs * n_row, prod_ptr + i_rhs * n_col);
        return;
    }
#endif
    const arma::blas_int M = static_cast<arma::blas_int>(n_col);
    const arma::blas_int K_dim = static_cast<arma::blas_int>(n_row);
    gpflash::blas::gemm(
            'T',
            'N',
            M,
            static_cast<arma::blas_int>(n_rhs),
            K_dim,
            1.0,
            mat.memptr(),
            to_blas_ld(K_dim),
            rhs_ptr,
            to_blas_ld(K_dim),
            0.0,
            prod_ptr,
            to_blas_ld(M));
}

// A scaled squared distance at which the exponential kernels are 0 and every kernel's arithmetic stays finite.
constexpr double SQ_DIST_MAX = 1e200;

// A scaled squared distance from the polarization identity, held to [0, SQ_DIST_MAX]:
// 1. below 0, where cancellation takes coincident points and a kernel's sqrt would return NaN;
// 2. above SQ_DIST_MAX, including a norm that overflowed to inf, or to inf - inf = NaN. std::min returns its first
//    argument when the comparison fails, so a NaN maps to SQ_DIST_MAX.
inline double clamp_sq_dist(const double sq_dist) { return std::max(0.0, std::min(SQ_DIST_MAX, sq_dist)); }

}  // namespace detail
}  // namespace gpflash
