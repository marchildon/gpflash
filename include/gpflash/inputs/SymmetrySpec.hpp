/**
 * SymmetrySpec.hpp -- the mirror a symmetry kernel is built around.
 *
 * k_sym(x, y) = k(x, y) + parity_sign k(x, S y), for a stationary base kernel k and an axis-aligned mirror S.
 * S is its own inverse and preserves norms, so the mirrored term is symmetric and assembly keeps it to one
 * triangle. The parity selects which function the model carries: even about the mirror plane, or odd. The mean
 * model basis must have the same parity. The constant is even, so an odd model needs
 * ModelOptions::has_mean_model_constant = false; check_mean_model_fits_symmetry enforces both.
 */
#pragma once

#include <armadillo>
#include <cmath>   // std::sqrt
#include <string>  // std::to_string

#include "gpflash/core/Errors.hpp"              // the field checks check_symmetry_spec composes
#include "gpflash/inputs/KernMatRowLayout.hpp"  // KernMatRowLayout

namespace gpflash {

struct SymmetrySpec {
    arma::vec mirror_sign_vec;     // (n_dim) diagonal of S, each +1 or -1; empty means no symmetry
    bool is_even_symmetry = true;  // read only where the mirror is set

    bool is_on() const { return !mirror_sign_vec.is_empty(); }

    // The weight the mirrored term enters K with.
    double parity_sign() const { return is_even_symmetry ? 1.0 : -1.0; }

    bool is_odd_symmetry() const { return is_on() && !is_even_symmetry; }
};

namespace detail {

// Length against n_dim needs the training data, so check_symmetry_applies checks it.
inline void check_symmetry_spec(const SymmetrySpec& symmetry_spec, const char* caller) {
    if (!symmetry_spec.is_on()) return;

    bool has_flipped_dim = false;
    for (arma::uword i_dim = 0; i_dim < symmetry_spec.mirror_sign_vec.n_elem; ++i_dim) {
        const double mirror_sign = symmetry_spec.mirror_sign_vec(i_dim);
        if (mirror_sign != 1.0 && mirror_sign != -1.0)
            throw ErrorInvalidInput(
                    error_prefix(caller, "SymmetrySpec::mirror_sign_vec")
                    + " entries must be +1 or -1, the diagonal of an axis-aligned mirror.");
        if (mirror_sign == -1.0) has_flipped_dim = true;
    }

    // Every sign +1 makes S the identity, so k_sym collapses to a rescaled base kernel for an even parity and to
    // zero for an odd one.
    if (!has_flipped_dim)
        throw ErrorInvalidInput(
                error_prefix(caller, "SymmetrySpec::mirror_sign_vec") + " flips no dimension, so it is not a mirror.");
}

// How many of the first training points may not lie on the mirror plane, where every flipped coordinate is 0. There
// some rows of K vanish, for every kernel and hyperparameter: in an odd model every point's value row, and in an even
// one the rows of the derivatives across the plane.
inline int calc_n_point_off_mirror_plane(
        const SymmetrySpec& symmetry_spec, const KernMatRowLayout& kern_mat_row_layout) {
    if (!symmetry_spec.is_on()) return 0;
    if (symmetry_spec.is_odd_symmetry()) return kern_mat_row_layout.n_train;
    for (int i_der = 0; i_der < kern_mat_row_layout.n_der; ++i_der)
        if (symmetry_spec.mirror_sign_vec(kern_mat_row_layout.idx_dim_of_der(i_der)) < 0.0)
            return kern_mat_row_layout.n_train_w_der;
    return 0;
}

// The end of the message that refuses such a point, after "on the mirror plane of an ".
inline std::string make_mirror_plane_reason(const SymmetrySpec& symmetry_spec, const char* at_hp_text) {
    if (symmetry_spec.is_odd_symmetry())
        return std::string("odd symmetry model") + at_hp_text
                + ", where the model is zero by construction. Drop the point.";
    return std::string("even symmetry model") + at_hp_text
            + ", where the derivatives across the plane are zero by construction. Give the point without derivatives "
              "(TrainingData::idx_train_w_der_vec), or drop it.";
}

// Rejects a training point on the mirror plane where it may not be there.
// A point near the plane, or one a kernel zeroes elsewhere, depends on the hyperparameters, so the posterior build
// refuses it at the fitted ones (find_point_on_mirror_plane), as conditioning does.
inline void check_training_points_off_mirror_plane(
        const SymmetrySpec& symmetry_spec,
        const arma::mat& X_ndim_ntrain_mat,
        const KernMatRowLayout& kern_mat_row_layout,
        const char* caller) {
    const int n_point_off_plane = calc_n_point_off_mirror_plane(symmetry_spec, kern_mat_row_layout);
    if (n_point_off_plane > 0) {
        const arma::uvec idx_flipped_vec = arma::find(symmetry_spec.mirror_sign_vec < 0.0);
        const arma::mat X_flipped_mat = X_ndim_ntrain_mat.rows(idx_flipped_vec);

        for (arma::uword i_point = 0; i_point < static_cast<arma::uword>(n_point_off_plane); ++i_point) {
            const arma::uword i_train = kern_mat_row_layout.idx_point_given(i_point);
            const bool is_on_mirror_plane = arma::all(X_flipped_mat.col(i_train) == 0.0);
            if (is_on_mirror_plane)
                throw ErrorInvalidInput(
                        error_prefix(caller, "TrainingData::X_ndim_ntrain_mat") + " has training point "
                        + std::to_string(i_train) + " on the mirror plane of an "
                        + make_mirror_plane_reason(symmetry_spec, ""));
        }
    }
}

// What the spec cannot know: the dimension it must match, whether this base kernel can carry a mirror, and whether
// the training points sit where the model is fixed. The kernel's own facts arrive as values so the input tier names
// no kernel.
inline void check_symmetry_applies(
        const SymmetrySpec& symmetry_spec,
        const arma::mat& X_ndim_ntrain_mat,
        const KernMatRowLayout& kern_mat_row_layout,
        const bool is_symmetrizable,
        const char* kernel_name,
        const char* caller) {
    if (!symmetry_spec.is_on()) return;

    check_vec_len(
            symmetry_spec.mirror_sign_vec,
            X_ndim_ntrain_mat.n_rows,
            "SymmetrySpec::mirror_sign_vec",
            caller,
            "One sign per input dimension, matching hp_gamma.");

    if (!is_symmetrizable)
        throw ErrorInvalidInput(
                error_prefix(caller, "ModelOptions::symmetry_spec") + " cannot wrap " + kernel_name
                + ": a symmetry model needs a stationary base kernel.");

    check_training_points_off_mirror_plane(symmetry_spec, X_ndim_ntrain_mat, kern_mat_row_layout, caller);
}

}  // namespace detail
}  // namespace gpflash
