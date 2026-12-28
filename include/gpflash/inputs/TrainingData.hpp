/**
 * TrainingData.hpp -- what was measured. Fixed for the duration of a fit.
 */
#pragma once

#include <armadillo>
#include <string>

#include "gpflash/core/Errors.hpp"              // the field checks check_training_data composes
#include "gpflash/inputs/KernMatRowLayout.hpp"  // KernMatRowLayout, make_kern_mat_row_layout
#include "gpflash/inputs/NoiseSpec.hpp"         // NoiseSpec, its check and select_sig2_noise

namespace gpflash {

// ── What was measured. Fixed for the duration of a fit. ──────────────────────
struct TrainingData {
    // The points and what was measured at them.
    arma::mat X_ndim_ntrain_mat;  // one training point per column
    arma::vec f_val_train_vec;    // (n_train) values of the target function at those points

    // The noise variance on those values: 0, a known variance, one known variance per point (n_train), or
    // NoiseSpec::estimated() for the fit to estimate one, returned in HpVal::hp_sig2_f_val.
    NoiseSpec sig2_f_val{};  // {} quiets -Wmissing-field-initializers where the fields above are brace-initialized

    // The gradients of the target function, (n_der, n_train_w_der), one point per column like X. Empty, the
    // default, for a gradient-free model; present, the values and derivatives are fitted together (gradient-enhanced).
    arma::mat f_grad_train_nder_ntrainwder_mat;

    // Which derivatives the matrix holds. Its column j is the gradient at point idx_train_w_der_vec(j), a column of X,
    // and its row l the derivative in input idx_dim_w_der_vec(l), a row of X. Any order, each index once; empty means
    // every point, or every input, in X's order. Every point with derivatives has them in the same inputs.
    arma::uvec idx_train_w_der_vec;  // (n_train_w_der)
    arma::uvec idx_dim_w_der_vec;    // (n_der)

    // In place of a list, how many of X's first points or inputs have derivatives. 0, the default, for all of them;
    // leave it at 0 beside a list.
    int n_train_w_der = 0;
    int n_der = 0;

    // The same for the gradients: a known variance per input is (n_der), one per row of the gradient matrix, and an
    // estimate, one variance for every derivative, is returned in HpVal::hp_sig2_f_grad. Must be left at 0 without
    // gradient data.
    NoiseSpec sig2_f_grad{};
};

// Whether the data carries the gradients of the target function, which makes the model gradient-enhanced.
inline bool has_f_grad_train(const TrainingData& train_data) {
    return !train_data.f_grad_train_nder_ntrainwder_mat.is_empty();
}

namespace detail {

// The counts in force: the lists' lengths, or TrainingData's counts with 0 resolved to all. The layout does not have
// the lists yet.
inline KernMatRowLayout make_row_layout_without_lists(const TrainingData& train_data) {
    KernMatRowLayout kern_mat_row_layout =
            make_kern_mat_row_layout(train_data.X_ndim_ntrain_mat, has_f_grad_train(train_data));
    const auto fill_n_w_der = [](const arma::uvec& idx_vec, const int n_first_w_der, int& n_w_der_out) {
        if (!idx_vec.is_empty())
            n_w_der_out = static_cast<int>(idx_vec.n_elem);
        else if (n_first_w_der > 0)
            n_w_der_out = n_first_w_der;
    };
    fill_n_w_der(train_data.idx_train_w_der_vec, train_data.n_train_w_der, kern_mat_row_layout.n_train_w_der);
    fill_n_w_der(train_data.idx_dim_w_der_vec, train_data.n_der, kern_mat_row_layout.n_der);
    return kern_mat_row_layout;
}

// The rows of Sigma for this data, which must already be checked.
inline KernMatRowLayout make_kern_mat_row_layout(const TrainingData& train_data) {
    KernMatRowLayout kern_mat_row_layout = make_row_layout_without_lists(train_data);
    kern_mat_row_layout.der_inputs_ptr = make_der_inputs_ptr(kern_mat_row_layout.n_dim, train_data.idx_dim_w_der_vec);
    kern_mat_row_layout.idx_point_given_ptr =
            make_idx_point_given_ptr(kern_mat_row_layout.n_train, train_data.idx_train_w_der_vec);
    return kern_mat_row_layout;
}

// Checks sig2_f_val of training data, or of the observations a conditioning takes; field_name names it in an error.
inline void check_sig2_f_val(const TrainingData& train_data, const char* field_name, const char* caller) {
    check_noise_spec(
            train_data.sig2_f_val,
            train_data.X_ndim_ntrain_mat.n_cols,
            field_name,
            caller,
            "One noise variance per point.");
}

// A list of the points or inputs with derivatives, against how many X has.
inline void check_idx_w_der_vec(
        const arma::uvec& idx_w_der_vec,
        const arma::uword n_point_or_dim,
        const int n_first_w_der,
        const char* field_name,
        const char* count_field_name,
        const char* caller) {
    if (idx_w_der_vec.is_empty()) return;
    if (n_first_w_der != 0)
        throw ErrorInvalidInput(
                error_prefix(caller, field_name) + " and " + count_field_name
                + " are both set: give the list, or the count where the first ones have derivatives.");
    arma::uvec is_listed_vec(n_point_or_dim, arma::fill::zeros);
    for (const arma::uword idx : idx_w_der_vec) {
        if (idx >= n_point_or_dim)
            throw ErrorInvalidInput(
                    error_prefix(caller, field_name) + " holds the index " + std::to_string(idx) + "; expected 0 to "
                    + std::to_string(n_point_or_dim - 1) + ".");
        if (is_listed_vec(idx))
            throw ErrorInvalidInput(
                    error_prefix(caller, field_name) + " holds the index " + std::to_string(idx) + " more than once.");
        is_listed_vec(idx) = 1;
    }
}

// The gradient data against its lists or counts, and its noise. X must already be checked.
inline void check_f_grad_train_fields(const TrainingData& train_data, const char* caller) {
    if (!has_f_grad_train(train_data)) {
        const auto refuse_without_f_grad = [caller](const char* field_name) {
            throw ErrorInvalidInput(
                    error_prefix(caller, field_name)
                    + " is set, but TrainingData::f_grad_train_nder_ntrainwder_mat is empty: it describes the "
                      "gradients of the target function, so it must be left unset without them.");
        };
        if (!train_data.sig2_f_grad.is_default()) refuse_without_f_grad("TrainingData::sig2_f_grad");
        if (!train_data.idx_train_w_der_vec.is_empty()) refuse_without_f_grad("TrainingData::idx_train_w_der_vec");
        if (!train_data.idx_dim_w_der_vec.is_empty()) refuse_without_f_grad("TrainingData::idx_dim_w_der_vec");
        if (train_data.n_train_w_der != 0) refuse_without_f_grad("TrainingData::n_train_w_der");
        if (train_data.n_der != 0) refuse_without_f_grad("TrainingData::n_der");
        return;
    }

    const auto check_count_w_der = [caller](const int count, const arma::uword count_max, const char* field_name) {
        if (count < 0 || static_cast<arma::uword>(count) > count_max)
            throw ErrorInvalidInput(
                    error_prefix(caller, field_name) + " is " + std::to_string(count) + "; expected 1 to "
                    + std::to_string(count_max) + ", or 0 for all.");
    };
    check_count_w_der(train_data.n_train_w_der, train_data.X_ndim_ntrain_mat.n_cols, "TrainingData::n_train_w_der");
    check_count_w_der(train_data.n_der, train_data.X_ndim_ntrain_mat.n_rows, "TrainingData::n_der");
    check_idx_w_der_vec(
            train_data.idx_train_w_der_vec,
            train_data.X_ndim_ntrain_mat.n_cols,
            train_data.n_train_w_der,
            "TrainingData::idx_train_w_der_vec",
            "n_train_w_der",
            caller);
    check_idx_w_der_vec(
            train_data.idx_dim_w_der_vec,
            train_data.X_ndim_ntrain_mat.n_rows,
            train_data.n_der,
            "TrainingData::idx_dim_w_der_vec",
            "n_der",
            caller);
    const KernMatRowLayout kern_mat_row_layout = make_row_layout_without_lists(train_data);
    check_mat_n_rows(
            train_data.f_grad_train_nder_ntrainwder_mat,
            static_cast<arma::uword>(kern_mat_row_layout.n_der),
            "TrainingData::f_grad_train_nder_ntrainwder_mat",
            caller,
            "One row per input with derivatives: every input, unless idx_dim_w_der_vec or n_der is set.");
    check_mat_n_cols(
            train_data.f_grad_train_nder_ntrainwder_mat,
            static_cast<arma::uword>(kern_mat_row_layout.n_train_w_der),
            "TrainingData::f_grad_train_nder_ntrainwder_mat",
            caller,
            "One column per point with derivatives: every point, unless idx_train_w_der_vec or n_train_w_der is set.");
    check_all_finite_vals(
            train_data.f_grad_train_nder_ntrainwder_mat, "TrainingData::f_grad_train_nder_ntrainwder_mat", caller);

    check_noise_spec(
            train_data.sig2_f_grad,
            static_cast<arma::uword>(kern_mat_row_layout.n_der),
            "TrainingData::sig2_f_grad",
            caller,
            "One noise variance per input with derivatives.");
}

inline void check_training_data(const TrainingData& train_data, const char* caller) {
    check_mat_not_empty(
            train_data.X_ndim_ntrain_mat,
            "TrainingData::X_ndim_ntrain_mat",
            caller,
            "Expected (n_dim, n_train), one training point per column.");
    check_vec_len(
            train_data.f_val_train_vec,
            train_data.X_ndim_ntrain_mat.n_cols,
            "TrainingData::f_val_train_vec",
            caller,
            "One evaluation per column of X.");
    check_all_finite_vals(train_data.X_ndim_ntrain_mat, "TrainingData::X_ndim_ntrain_mat", caller);
    check_all_finite_vals(train_data.f_val_train_vec, "TrainingData::f_val_train_vec", caller);
    check_sig2_f_val(train_data, "TrainingData::sig2_f_val", caller);

    check_f_grad_train_fields(train_data, caller);
}

// The one noise variance on the values in force, 0 where they have one per point. hp_sig2_f_val_estimated is
// HpVal::hp_sig2_f_val.
inline double select_sig2_f_val(
        const TrainingData& train_data, const double hp_sig2_f_val_estimated, const char* caller) {
    return select_sig2_noise(
            train_data.sig2_f_val, hp_sig2_f_val_estimated, "TrainingData::sig2_f_val", "HpVal::hp_sig2_f_val", caller);
}

// The same for the gradients of the target function, with HpVal::hp_sig2_f_grad. Without gradient data it is 0, and
// neither field may carry a variance.
inline double select_sig2_f_grad(
        const TrainingData& train_data, const double hp_sig2_f_grad_estimated, const char* caller) {
    if (!has_f_grad_train(train_data) && (!train_data.sig2_f_grad.is_default() || hp_sig2_f_grad_estimated > 0.0))
        throw ErrorInvalidInput(
                std::string("gpflash::") + caller
                + ": a gradient noise variance is set (TrainingData::sig2_f_grad or "
                  "HpVal::hp_sig2_f_grad), but TrainingData::f_grad_train_nder_ntrainwder_mat is empty.");
    return select_sig2_noise(
            train_data.sig2_f_grad,
            hp_sig2_f_grad_estimated,
            "TrainingData::sig2_f_grad",
            "HpVal::hp_sig2_f_grad",
            caller);
}

// The noise variance of each row of Sigma, (n_row), the diagonal of the noise covariance V. A value row takes its
// point's entry of sig2_f_val_vec, (n_train) in the caller's order, and a derivative row its own entry of
// sig2_f_grad_vec, (n_der); where a vector is empty, the one variance beside it.
inline arma::vec build_noise_var_vec(
        const KernMatRowLayout& kern_mat_row_layout,
        const double sig2_f_val,
        const arma::vec& sig2_f_val_vec,
        const double sig2_f_grad,
        const arma::vec& sig2_f_grad_vec) {
    arma::vec noise_var_vec(kern_mat_row_layout.n_row(), arma::fill::none);
    for (int i_train = 0; i_train < kern_mat_row_layout.n_train; ++i_train) {
        const int idx_val_row = kern_mat_row_layout.idx_val_row(i_train);
        noise_var_vec(idx_val_row) = sig2_f_val_vec.is_empty()
                ? sig2_f_val
                : sig2_f_val_vec(kern_mat_row_layout.idx_point_given(static_cast<arma::uword>(i_train)));
        if (!kern_mat_row_layout.is_point_w_der(i_train)) continue;
        for (int i_der = 0; i_der < kern_mat_row_layout.n_der; ++i_der)
            noise_var_vec(idx_val_row + 1 + i_der) = sig2_f_grad_vec.is_empty() ? sig2_f_grad : sig2_f_grad_vec(i_der);
    }
    return noise_var_vec;
}

// The same for training data, with the variances select_sig2_f_val and select_sig2_f_grad resolved.
inline arma::vec calc_noise_var_vec(const TrainingData& train_data, const double sig2_f_val, const double sig2_f_grad) {
    return build_noise_var_vec(
            make_kern_mat_row_layout(train_data),
            sig2_f_val,
            train_data.sig2_f_val.sig2_vec(),
            sig2_f_grad,
            train_data.sig2_f_grad.sig2_vec());
}

}  // namespace detail
}  // namespace gpflash
