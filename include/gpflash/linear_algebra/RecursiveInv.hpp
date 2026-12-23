/**
 * RecursiveInv.hpp -- DPOTRI's two halves as divide-and-conquer over the tuned BLAS-3 panels
 * DTRSM, DTRMM and DSYRK, which is the recursive case the GpFlash paper prescribes. Same operation count as the
 * vendor DPOTRI.
 *
 *   recursive_trtri_lower:  A(lower) holds L on entry, W = L^-1 on exit.
 *   recursive_lauum_lower:  A(lower) holds W on entry, W^T W on exit.
 *
 * Both touch only the lower triangle and the subdiagonal blocks; the training pipeline keeps C^(rdot) in
 * the strict upper triangle.
 *
 * Naming here follows the LAPACK convention (A, A11, A21, ld, n, nb, alpha, beta) rather than the
 * package's descriptive style, so the blocks read against the DTRTRI/DLAUUM documentation they mirror.
 */
#pragma once

#include <cstddef>

#include <armadillo>

#include "gpflash/core/Errors.hpp"                // check_lapack_info
#include "gpflash/core/Platform.hpp"              // the SIMD macros, GPFLASH_LAPACK_SMALL_INV_IS_SLOW
#include "gpflash/linear_algebra/BlasLapack.hpp"  // gpflash::blas and gpflash::lapack

// info < 0 is the status worth guarding: it means a sub-block dimension was computed wrongly in this file, so
// check_lapack_info raises logic_error rather than ErrorNumericalFailure.

namespace gpflash {
namespace detail {

// Measured recursion block size, for the base case the platform takes; kept with the algorithm it tunes.
#if GPFLASH_LAPACK_SMALL_INV_IS_SLOW
constexpr int PERF_RECURSIVE_INV_BLOCK_SIZE = 32;
#else
constexpr int PERF_RECURSIVE_INV_BLOCK_SIZE = 128;
#endif

// ── The base case, one diagonal block ────────────────────────────────────────
// LAPACK's DTRTRI and DLAUUM, or the same as plain loops, which GPFLASH_LAPACK_SMALL_INV_IS_SLOW selects.

// info > 0 is a zero diagonal in the block, which makes it singular.
inline void check_trtri_info(const arma::blas_int info, const int n) {
    check_lapack_info(
            info,
            "recursive_trtri_lower/dtrtri",
            n,
            "a diagonal element of the triangular block is exactly "
            "zero, so it is singular and was not inverted");
}

// A lower with diag memory: IN: L, OUT: L^-1
inline void lapack_trtri_lower_block(double* A, const arma::blas_int ld, const int n) {
    const char uplo = 'L', diag = 'N';
    const arma::blas_int N = n, LDA = ld;
    arma::blas_int info = 0;
    gpflash::lapack::trtri(uplo, diag, N, A, LDA, &info);
    check_trtri_info(info, n);
}

// A lower with diag memory: IN: W, OUT: W^T W
inline void lapack_lauum_lower_block(double* A, const arma::blas_int ld, const int n) {
    const char uplo = 'L';
    const arma::blas_int N = n, LDA = ld;
    arma::blas_int info = 0;
    gpflash::lapack::lauum(uplo, N, A, LDA, &info);
    check_lapack_info(info, "recursive_lauum_lower/dlauum", n, "unexpected non-zero status from a triangular product");
}

// The loops of loop_trtri_lower_block, which checks the diagonal.
GPFLASH_SIMD_CLONES inline void trtri_lower_block_loops(double* A, const std::ptrdiff_t ld, const int n) {
    for (int j = n - 1; j >= 0; --j) {
        double* A_j = A + j * ld;
        const double inv_diag = 1.0 / A_j[j];
        A_j[j] = inv_diag;
        // A(j+1:n, j) := -W22 A(j+1:n, j) inv_diag, with W22 the inverse already formed to the right.
        for (int k = n - 1; k > j; --k) {
            const double A_kj = A_j[k];
            const double* W_k = A + k * ld;
            GPFLASH_OMP_SIMD
            for (int i = k + 1; i < n; ++i) A_j[i] += A_kj * W_k[i];
            A_j[k] = A_kj * W_k[k];
        }
        GPFLASH_OMP_SIMD
        for (int i = j + 1; i < n; ++i) A_j[i] *= -inv_diag;
    }
}

// A lower with diag memory: IN: L, OUT: L^-1
inline void loop_trtri_lower_block(double* A, const arma::blas_int ld, const int n) {
    // The status DTRTRI returns: the 1-based index of the first zero on the diagonal.
    for (int j = 0; j < n; ++j)
        if (A[static_cast<std::ptrdiff_t>(j) * ld + j] == 0.0) check_trtri_info(j + 1, n);
    trtri_lower_block_loops(A, static_cast<std::ptrdiff_t>(ld), n);
}

// A lower with diag memory: IN: W, OUT: W^T W. Row i of the product reads rows i and below of W, so it can overwrite
// row i.
GPFLASH_SIMD_CLONES inline void loop_lauum_lower_block(double* A, const std::ptrdiff_t ld, const int n) {
    for (int i = 0; i < n; ++i) {
        const double* A_i = A + i * ld;
        for (int j = 0; j <= i; ++j) {
            double* A_j = A + j * ld;
            double prod = 0.0;
            GPFLASH_OMP_SIMD_REDUCTION(+ : prod)
            for (int k = i; k < n; ++k) prod += A_j[k] * A_i[k];
            A_j[i] = prod;
        }
    }
}

// Recursion split point: half of n rounded up to a multiple of nb. The guard falls back to n/2 for n <= nb,
// which the recursion never passes, so both sub-blocks stay non-empty.
inline int recursive_split(const int n, const int nb) {
    int n1 = ((n / 2 + nb - 1) / nb) * nb;  // half, rounded up to nb multiple
    if (n1 >= n) n1 = n / 2;                // n <= nb
    return n1;
}

// Invert a lower-triangular block by divide-and-conquer: recurse on the diagonal blocks A11, A22, then
// W21 = -W22 A21 W11 via two DTRMMs.
//
// A lower with diag memory: IN: L, OUT: W = L^-1
inline void recursive_trtri_lower(double* A, const arma::blas_int ld, const int n, const int nb) {
    if (n <= nb) {
#if GPFLASH_LAPACK_SMALL_INV_IS_SLOW
        loop_trtri_lower_block(A, ld, n);
#else
        lapack_trtri_lower_block(A, ld, n);
#endif
        return;
    }
    const int n1 = recursive_split(n, nb);
    const int n2 = n - n1;
    double* A11 = A;
    double* A21 = A + n1;
    double* A22 = A + static_cast<std::ptrdiff_t>(n1) * ld + n1;

    recursive_trtri_lower(A11, ld, n1, nb);  // A11 -> W11
    recursive_trtri_lower(A22, ld, n2, nb);  // A22 -> W22

    // Both DTRMMs below differ only in side, the triangular block and the sign of alpha; everything else is shared.
    const char uplo = 'L', trans = 'N', diag = 'N';
    const arma::blas_int M = n2, N1 = n1, LDA = ld, LDB = ld;
    {  // A21 := A21 * W11
        const char side = 'R';
        const double blas_alpha = 1.0;
        gpflash::blas::trmm(side, uplo, trans, diag, M, N1, blas_alpha, A11, LDA, A21, LDB);
    }
    {  // A21 := -W22 * A21
        const char side = 'L';
        const double blas_alpha = -1.0;
        gpflash::blas::trmm(side, uplo, trans, diag, M, N1, blas_alpha, A22, LDA, A21, LDB);
    }
}

// Form the lower triangle of W^T W from W, the DLAUUM half: recurse on A11, fold in A11 += W21^T W21
// (DSYRK), set A21 = W22^T A21 (DTRMM), recurse on A22.
//
// A lower with diag memory: IN: W, OUT: W^T W
inline void recursive_lauum_lower(double* A, const arma::blas_int ld, const int n, const int nb) {
    if (n <= nb) {
#if GPFLASH_LAPACK_SMALL_INV_IS_SLOW
        loop_lauum_lower_block(A, ld, n);
#else
        lapack_lauum_lower_block(A, ld, n);
#endif
        return;
    }
    const int n1 = recursive_split(n, nb);
    const int n2 = n - n1;
    double* A11 = A;
    double* A21 = A + n1;
    double* A22 = A + static_cast<std::ptrdiff_t>(n1) * ld + n1;

    recursive_lauum_lower(A11, ld, n1, nb);  // A11 -> W11^T W11
    {                                        // A11 += W21^T W21   (A21 still holds W21)
        const char uplo = 'L', trans = 'T';
        const arma::blas_int N1 = n1, K = n2, LDA = ld, LDC = ld;
        const double blas_alpha = 1.0, blas_beta = 1.0;  // beta of 1 accumulates into A11
        gpflash::blas::syrk(uplo, trans, N1, K, blas_alpha, A21, LDA, blas_beta, A11, LDC);
    }
    {  // A21 := W22^T * A21  (A22 still holds W22)
        const char side = 'L', uplo = 'L', trans = 'T', diag = 'N';
        const arma::blas_int M = n2, N1 = n1, LDA = ld, LDB = ld;
        const double blas_alpha = 1.0;
        gpflash::blas::trmm(side, uplo, trans, diag, M, N1, blas_alpha, A22, LDA, A21, LDB);
    }
    recursive_lauum_lower(A22, ld, n2, nb);  // A22 -> W22^T W22
}

// Form the lower triangle of Sigma^-1 from its Cholesky factor. Equivalent to LAPACK dpotri(UPLO='L')
// but routed through the recursive BLAS-3 panels.
//
// A lower with diag memory: IN: L from dpotrf(UPLO='L'), OUT: Sigma^-1
inline void recursive_dpotri_lower(double* A, const int n) {
    const int nb = PERF_RECURSIVE_INV_BLOCK_SIZE;
    recursive_trtri_lower(A, n, n, nb);  // L      -> W = L^-1
    recursive_lauum_lower(A, n, n, nb);  // W      -> W^T W = Sigma^-1 (lower)
}

}  // namespace detail
}  // namespace gpflash
