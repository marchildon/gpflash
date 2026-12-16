/**
 * EtaResult.hpp -- the nugget GpFlash adds to a symmetric matrix M, by the rule a fit and a posterior use
 * (ConditionedCholesky.hpp), for code that builds its own matrix and needs the same nugget and its derivative.
 *
 *   P        = diag(sqrt(diag(M))),   M_precon = P^-1 M P^-1
 *   eta      = (eig_max_ub_M_precon + eig_max_ub_margin) / (cond_max - 1)
 *   M_nugget = M + eta P P
 *
 * With Gershgorin's bound, eig_max_ub_M_precon = 1 + sum_j |M_precon_ij| at the active row i, so
 * d(eta)/d(theta) = sum_j sign(M_precon_ij) d(M_precon_ij)/d(theta) / (cond_max - 1) while that row stays the largest.
 */
#pragma once

#include <armadillo>

#include "gpflash/core/Errors.hpp"                          // check_mat_is_square, check_all_finite_vals, ...
#include "gpflash/inputs/EigMaxUbMethod.hpp"                // EigMaxUbMethod
#include "gpflash/inputs/ModelOptions.hpp"                  // COND_MAX_DEFAULT
#include "gpflash/preconditioning/ConditionedCholesky.hpp"  // build_eta_terms

namespace gpflash {

struct EtaResult {
    double eta = 0.0;  // the nugget, on M_precon's diagonal: M + eta P P
    // The bound on lambda_max(M_precon) eta was sized from, before the margin.
    double eig_max_ub_M_precon = 0.0;
    // The row that sets Gershgorin's bound, and M_precon along it, zero at its own entry. -1 and empty for the trace
    // bound, which no row sets, and for a matrix of one row.
    int idx_M_precon_max_abs_row_sum = -1;
    arma::vec active_row_M_precon_vec;  // (n_row)
    arma::vec precon_scale_vec;         // (n_row) diag(P) = sqrt(diag(M))
};

// M_mat is symmetric, (n_row, n_row), with a positive diagonal; only its lower triangle is read. eig_max_ub_margin
// leaves room for that many rows to be added later, as PosteriorBuildOptions::n_post_cond_obs_max does.
inline EtaResult make_eta_result(
        const arma::mat& M_mat,
        const double cond_max = COND_MAX_DEFAULT,
        const EigMaxUbMethod eig_max_ub_method = EigMaxUbMethod::Gershgorin,
        const double eig_max_ub_margin = 0.0) {
    constexpr const char* caller = "make_eta_result";
    detail::check_mat_not_empty(M_mat, "M_mat", caller);
    detail::check_mat_is_square(M_mat, "M_mat", caller);
    // The strict upper triangle is never read, so it may hold anything, NaN included.
    arma::mat M_precon_mat_lower = arma::trimatl(M_mat);
    detail::check_all_finite_vals(M_precon_mat_lower, "M_mat", caller);
    detail::check_finite_above_val(cond_max, 1.0, "cond_max", caller);
    detail::check_finite_non_negative_val(eig_max_ub_margin, "eig_max_ub_margin", caller);
    if (!arma::all(M_mat.diag() > 0.0))
        throw ErrorInvalidInput(detail::error_prefix(caller, "M_mat") + " has a diagonal entry <= 0.");

    const detail::EtaTerms eta_terms = detail::build_eta_terms(
            /*is_unit_diag=*/false,
            M_precon_mat_lower,
            cond_max,
            eig_max_ub_method,
            eig_max_ub_margin,
            /*want_active_row=*/true);

    EtaResult eta_result;
    eta_result.eta = eta_terms.eta;
    eta_result.eig_max_ub_M_precon = eta_terms.eig_max_ub_M_precon;
    eta_result.idx_M_precon_max_abs_row_sum = eta_terms.idx_M_precon_max_abs_row_sum;
    eta_result.active_row_M_precon_vec = eta_terms.active_row_M_precon_vec;  // empty where no row is active
    eta_result.precon_scale_vec = eta_terms.precon_scales.precon_scale_vec;
    return eta_result;
}

}  // namespace gpflash
