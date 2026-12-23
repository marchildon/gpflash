/**
 * PreconScales.hpp -- the preconditioner P = diag(sqrt(diag(M))) of a symmetric positive-semidefinite matrix M with
 * positive diagonal, and its derived quantities.
 *
 * Every vector is empty where the caller skips preconditioning because M is already unit-diagonal, so P = I. Each
 * scaling reads that as "nothing to apply."
 */
#pragma once

#include <armadillo>

#include "gpflash/core/Errors.hpp"  // the field checks below compose

namespace gpflash {
namespace detail {

struct PreconScales {
    // All (n_row), the order of M, or all empty where P = I.
    arma::vec M_diag_vec;            // W = diag(M) = P P, read before the nugget
    arma::vec precon_scale_vec;      // diag(P) = sqrt(W)
    arma::vec inv_precon_scale_vec;  // 1 / diag(P)

    // Whether the caller declared M unit-diagonal, so no scaling was applied and P = I.
    bool is_identity() const { return M_diag_vec.is_empty(); }
};

// Postcondition.
inline void check_precon_scales(const PreconScales& precon_scales, const char* caller) {
    // Diagonals of a positive-definite matrix and their square roots, so strictly positive where present. POSITIVE_MIN
    // does not apply: a derivative row's gamma_d^2 can sit far below it. Empty passes.
    const auto check_scale_vec = [caller](const arma::vec& scale_vec, const char* field_name) {
        check_all_finite_vals(scale_vec, field_name, caller);
        if (arma::any(scale_vec <= 0.0))
            throw ErrorInvalidInput(error_prefix(caller, field_name) + " has an entry <= 0.");
    };
    check_scale_vec(precon_scales.M_diag_vec, "PreconScales::M_diag_vec");
    check_scale_vec(precon_scales.precon_scale_vec, "PreconScales::precon_scale_vec");
    check_scale_vec(precon_scales.inv_precon_scale_vec, "PreconScales::inv_precon_scale_vec");
}

}  // namespace detail
}  // namespace gpflash
