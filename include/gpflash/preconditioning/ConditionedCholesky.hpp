/**
 * ConditionedCholesky.hpp -- conditioning a symmetric positive-semidefinite matrix M with positive diagonal before
 * its Cholesky factorization: scale it to unit diagonal, add a nugget sized to bound the condition number, factorize,
 * and scale the factor back.
 *
 *   P          = diag(sqrt(diag(M)))
 *   M_precon   = P^-1 M P^-1
 *   eta        = (eig_max_ub_M_precon + eig_max_ub_margin) / (cond_max - 1),   eig_max_ub_M_precon an upper bound on
 *                lambda_max(M_precon), eig_max_ub_margin the rows to be added (EtaTerms.hpp)
 *   L_M_nugget = P chol(M_precon + eta I),      so L_M_nugget L_M_nugget^T = M + eta P P
 *
 * M_precon's unit diagonal is what makes a cheap bound on lambda_max available, and lambda_min(M_precon + eta I) >=
 * eta then gives kappa(M_precon + eta I) <= cond_max. Nothing here knows what M is. build_eta_terms returns
 * everything in EtaTerms, with the bound the caller's EigMaxUbMethod selects: Gershgorin's, or the trace n_row.
 */
#pragma once

#include <algorithm>  // std::min
#include <armadillo>
#include <cmath>

#include "gpflash/core/Errors.hpp"                   // ErrorNumericalFailure, ErrorInvalidInput, check_enum_val
#include "gpflash/core/PerformanceConstants.hpp"     // PERF_OMP_MIN_N_POINT, PERF_OMP_ROW_SUM_CHUNK
#include "gpflash/core/Platform.hpp"                 // GPFLASH_RESTRICT, the OMP macros, GPFLASH_CHECK
#include "gpflash/inputs/EigMaxUbMethod.hpp"         // EigMaxUbMethod
#include "gpflash/linear_algebra/Cholesky.hpp"       // factorize_chol_inplace
#include "gpflash/preconditioning/EtaTerms.hpp"      // EtaTerms
#include "gpflash/preconditioning/PreconScales.hpp"  // PreconScales

namespace gpflash {
namespace detail {

// ── The preconditioner P ────────────────────────────────────────────────────

// diag(P) for the preconditioner P = diag(sqrt(diag(M))), which is all of P that is ever needed.
inline arma::vec calc_precon_scale_vec(const arma::mat& M_mat_lower, const char* caller) {
    const int n_row = static_cast<int>(M_mat_lower.n_rows);
    arma::vec precon_scale_vec(n_row, arma::fill::none);
    for (int i_diag = 0; i_diag < n_row; ++i_diag) {
        const double diag_val = M_mat_lower(i_diag, i_diag);
        if (!(diag_val > 0.0))
            throw gpflash::ErrorNumericalFailure(
                    error_prefix(caller, "the matrix to precondition")
                    + " has a diagonal entry <= 0, so the preconditioner is singular.");
        precon_scale_vec(i_diag) = std::sqrt(diag_val);
    }
    return precon_scale_vec;
}

// Scale M to unit diagonal, which the bound on lambda_max relies on.
//
// M_mat_lower lower with diag memory: IN: M, OUT: M_precon = P^-1 M P^-1
inline void scale_to_unit_diag_inplace(arma::mat& M_mat_lower, const arma::vec& inv_precon_scale_vec) {
    if (inv_precon_scale_vec.is_empty()) return;
    const double* GPFLASH_RESTRICT inv_precon_scale_ptr = inv_precon_scale_vec.memptr();

    const int n_row = static_cast<int>(M_mat_lower.n_rows);
    for (int i_col = 0; i_col < n_row; ++i_col) {
        double* GPFLASH_RESTRICT col_ptr = M_mat_lower.colptr(i_col);
        const double inv_precon_scale_col = inv_precon_scale_ptr[i_col];
        col_ptr[i_col] = 1.0;
        GPFLASH_OMP_SIMD
        for (int i_row = i_col + 1; i_row < n_row; ++i_row)
            col_ptr[i_row] *= inv_precon_scale_col * inv_precon_scale_ptr[i_row];
    }
}

// Scale M to unit diagonal in place, and return the scales used.
//
// M_mat_lower lower with diag memory: IN: M, OUT: M_precon
inline PreconScales precondition_to_unit_diag_inplace(arma::mat& M_mat_lower, const char* caller) {
    PreconScales precon_scales;
    precon_scales.M_diag_vec = M_mat_lower.diag();  // W, read before the rescale assigns the diagonal 1
    precon_scales.precon_scale_vec = calc_precon_scale_vec(M_mat_lower, caller);
    precon_scales.inv_precon_scale_vec = 1.0 / precon_scales.precon_scale_vec;  // once, so consumers multiply
    scale_to_unit_diag_inplace(M_mat_lower, precon_scales.inv_precon_scale_vec);

    GPFLASH_CHECK(check_precon_scales(precon_scales, caller));
    return precon_scales;
}

// Exact: a unit diagonal is assigned 1.0, never computed near it.
inline void check_unit_diag(const arma::mat& M_mat_lower, const char* caller) {
    if (!arma::all(M_mat_lower.diag() == 1.0))
        throw gpflash::ErrorInvalidInput(
                error_prefix(caller, "the matrix declared unit-diagonal") + " has a diagonal entry other than 1.");
}

// Scale M to unit diagonal in place unless it already has one, and return the scales used.
//
// M_mat_lower lower with diag memory: IN: M, OUT: M_precon
inline PreconScales precondition_unless_unit_diag_inplace(
        const bool is_unit_diag, arma::mat& M_mat_lower, const char* caller) {
    if (is_unit_diag) {
        // A unit diagonal is already M_precon, so M is untouched and the scales come back empty.
        GPFLASH_CHECK(check_unit_diag(M_mat_lower, caller));
        return PreconScales{};
    } else {
        return precondition_to_unit_diag_inplace(M_mat_lower, caller);
    }
}

// ── The Gershgorin bound and its active row ─────────────────────────────────

// Row idx_M_precon_max_abs_row_sum of a symmetric matrix, gathered from the lower triangle that stores it.
inline arma::vec gather_active_row_vec(const arma::mat& M_precon_mat_lower, const int idx_M_precon_max_abs_row_sum) {
    const int n_row = static_cast<int>(M_precon_mat_lower.n_rows);
    arma::vec active_row_M_precon_vec(n_row, arma::fill::zeros);
    if (idx_M_precon_max_abs_row_sum == -1) return active_row_M_precon_vec;

    for (int i_col = 0; i_col < idx_M_precon_max_abs_row_sum; ++i_col)
        active_row_M_precon_vec(i_col) = M_precon_mat_lower(idx_M_precon_max_abs_row_sum, i_col);
    for (int i_row = idx_M_precon_max_abs_row_sum + 1; i_row < n_row; ++i_row)
        active_row_M_precon_vec(i_row) = M_precon_mat_lower(i_row, idx_M_precon_max_abs_row_sum);

    return active_row_M_precon_vec;
}

// Gershgorin's bound on lambda_max(M_precon), its row index and, where asked, the active row, read before M_precon is
// overwritten. build_eta_terms fills the rest.
inline void fill_eta_bound_data(
        const arma::mat& M_precon_mat_lower, const bool want_active_row, EtaTerms& eta_terms_out) {
    const int n_row = static_cast<int>(M_precon_mat_lower.n_rows);
    if (n_row <= 1) return;  // already perfectly conditioned: no nugget, no active row

    // Each row's off-diagonal absolute sum, one block of rows at a time: row i's entries left of the diagonal, read as
    // the block's contiguous segment of each column j < i, then its column below the diagonal. A row's sum is formed
    // by one thread in a fixed order, straight into its entry, so the sums, and with them eta, are the same at any
    // thread count, with no scratch. The lower triangle is read twice, an O(n_row^2) cost beside the factorization's
    // O(n_row^3). Every block reads about n_row times its width, so a static schedule balances them.
    const int n_thread = (n_row >= PERF_OMP_MIN_N_POINT) ? GPFLASH_OMP_MAX_THREADS() : 1;
    const int n_row_sum_chunk = (n_row + PERF_OMP_ROW_SUM_CHUNK - 1) / PERF_OMP_ROW_SUM_CHUNK;
    arma::vec abs_row_sum_M_precon_vec(n_row, arma::fill::zeros);
    double* abs_row_sum_M_precon_ptr = abs_row_sum_M_precon_vec.memptr();
#pragma omp parallel for schedule(static) if (n_row >= PERF_OMP_MIN_N_POINT) num_threads(n_thread)
    for (int i_row_sum_chunk = 0; i_row_sum_chunk < n_row_sum_chunk; ++i_row_sum_chunk) {
        const int i_row_begin = i_row_sum_chunk * PERF_OMP_ROW_SUM_CHUNK;
        const int i_row_end = std::min(n_row, i_row_begin + PERF_OMP_ROW_SUM_CHUNK);
        double* GPFLASH_RESTRICT chunk_sum_ptr = abs_row_sum_M_precon_ptr + i_row_begin;
        // Left of the diagonal: column j holds rows max(j + 1, i_row_begin) to i_row_end - 1 of this block.
        for (int i_col = 0; i_col + 1 < i_row_end; ++i_col) {
            const double* GPFLASH_RESTRICT col_ptr = M_precon_mat_lower.colptr(i_col);
            const int i_row_first = std::max(i_col + 1, i_row_begin);
            GPFLASH_OMP_SIMD
            for (int i_row = i_row_first; i_row < i_row_end; ++i_row)
                chunk_sum_ptr[i_row - i_row_begin] += std::fabs(col_ptr[i_row]);
        }
        // Below the diagonal: row i's entries right of it are column i's below it.
        for (int i_row = i_row_begin; i_row < i_row_end; ++i_row) {
            const double* GPFLASH_RESTRICT col_ptr = M_precon_mat_lower.colptr(i_row);
            double col_sum = 0.0;
            GPFLASH_OMP_SIMD_REDUCTION(+ : col_sum)
            for (int i_below = i_row + 1; i_below < n_row; ++i_below) col_sum += std::fabs(col_ptr[i_below]);
            chunk_sum_ptr[i_row - i_row_begin] += col_sum;
        }
    }

    // The bound is max_i (M_ii + sum_{j != i} |M_ij|). Every M_ii of M_precon is 1, so it factors out of the
    // max and the sums above skip the diagonal.
    constexpr double M_PRECON_DIAG = 1.0;
    const int idx_M_precon_max_abs_row_sum = static_cast<int>(abs_row_sum_M_precon_vec.index_max());
    eta_terms_out.idx_M_precon_max_abs_row_sum = idx_M_precon_max_abs_row_sum;
    eta_terms_out.eig_max_ub_M_precon = M_PRECON_DIAG + abs_row_sum_M_precon_vec(idx_M_precon_max_abs_row_sum);

    // One gather, for the MLL gradient alone.
    if (want_active_row)
        eta_terms_out.active_row_M_precon_vec = gather_active_row_vec(M_precon_mat_lower, idx_M_precon_max_abs_row_sum);
}

// ── The nugget ───────────────────────────────────────────────────────────────

// The nugget from an upper bound on lambda_max(M_precon).
inline double calc_eta(const double eig_max_ub_M_precon, const double cond_max) {
    return eig_max_ub_M_precon / (cond_max - 1.0);
}

// M_precon_mat_lower lower with diag memory: IN: M_precon, OUT: M_precon + eta I
inline void add_nugget_to_diag_inplace(arma::mat& M_precon_mat_lower, const double eta) {
    M_precon_mat_lower.diag() += eta;
}

// Everything needed to use and differentiate eta for this evaluation.
// Returns the eta data but also preconditions its argument, so the parameter name carries the mutation:
// M_in_M_precon_out_mat_lower, lower with diag, IN M, OUT M_precon.
inline EtaTerms build_eta_terms(
        const bool is_unit_diag,
        arma::mat& M_in_M_precon_out_mat_lower,
        const double cond_max,
        const EigMaxUbMethod eig_max_ub_method,
        const double eig_max_ub_margin,
        const bool want_active_row) {
    // Before M is preconditioned, so a rejected method leaves it untouched.
    check_enum_val(eig_max_ub_method, "EigMaxUbMethod", "eig_max_ub_method", "build_eta_terms");

    EtaTerms eta_terms;
    eta_terms.precon_scales =
            precondition_unless_unit_diag_inplace(is_unit_diag, M_in_M_precon_out_mat_lower, "build_eta_terms");

    // The bound on lambda_max(M_precon). Only Gershgorin's reads the matrix and has an active row.
    switch (eig_max_ub_method) {
        case EigMaxUbMethod::Gershgorin:
            fill_eta_bound_data(M_in_M_precon_out_mat_lower, want_active_row, eta_terms);
            break;
        case EigMaxUbMethod::Trace: {
            // tr(M_precon) = n_row, constant, so no row attains it. n_row <= 1 is already perfectly conditioned.
            const int n_row = static_cast<int>(M_in_M_precon_out_mat_lower.n_rows);
            if (n_row > 1) eta_terms.eig_max_ub_M_precon = static_cast<double>(n_row);
            break;
        }
        case EigMaxUbMethod::End:
            break;  // rejected by check_enum_val above
    }

    // One row needs no nugget, so both bounds leave 0; with rows to come, its lambda_max of 1 counts.
    if (eig_max_ub_margin > 0.0 && M_in_M_precon_out_mat_lower.n_rows == 1) eta_terms.eig_max_ub_M_precon = 1.0;
    eta_terms.eig_max_ub_margin = eig_max_ub_margin;
    eta_terms.cond_max = cond_max;
    eta_terms.eta = calc_eta(eta_terms.eig_max_ub_M_precon + eig_max_ub_margin, cond_max);

    GPFLASH_CHECK(check_eta_terms(eta_terms, "build_eta_terms"));
    return eta_terms;
}

// ── Undoing the preconditioning in the factor ───────────────────────────────

// Scale row i of chol(A) by diag(P)_i, giving chol(P A P). A is M_precon as the caller left it: with the nugget on its
// diagonal and, where hp_sig2_k is supplied, scaled by it, plus the noise V where V did not join K_corr. An empty scale
// is P = I.
//
// L_M_precon_in_L_M_out_mat_lower with diag memory: IN chol(A), OUT P chol(A).
inline void calc_L_M_precon_to_L_M_inplace(
        arma::mat& L_M_precon_in_L_M_out_mat_lower, const arma::vec& precon_scale_vec) {
    if (precon_scale_vec.is_empty()) return;
    const double* GPFLASH_RESTRICT precon_scale_ptr = precon_scale_vec.memptr();
    const int n_row = static_cast<int>(L_M_precon_in_L_M_out_mat_lower.n_rows);
    for (int i_col = 0; i_col < n_row; ++i_col) {
        double* GPFLASH_RESTRICT col_ptr = L_M_precon_in_L_M_out_mat_lower.colptr(i_col);
        for (int i_row = i_col; i_row < n_row; ++i_row) col_ptr[i_row] *= precon_scale_ptr[i_row];
    }
}

// Factorize, then undo the preconditioning the factor inherited.
//
// M_precon_in_L_M_out_mat_lower with diag memory: IN the matrix to factorize, in M_precon's coordinates, OUT its factor
// scaled back by P.
inline void factorize_M_precon_to_L_M_inplace(
        arma::mat& M_precon_in_L_M_out_mat_lower, const PreconScales& precon_scales, const char* blas_call_site) {
    factorize_chol_inplace(M_precon_in_L_M_out_mat_lower, blas_call_site);
    calc_L_M_precon_to_L_M_inplace(M_precon_in_L_M_out_mat_lower, precon_scales.precon_scale_vec);
}

}  // namespace detail
}  // namespace gpflash
