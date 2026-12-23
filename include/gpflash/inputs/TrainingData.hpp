/**
 * TrainingData.hpp -- what was measured. Fixed for the duration of a fit.
 */
#pragma once

#include <armadillo>
#include <string>

#include "gpflash/core/Errors.hpp"              // the field checks check_training_data composes
#include "gpflash/core/NoiseModel.hpp"          // NoiseRequest, classify_noise_request
#include "gpflash/inputs/KernMatRowLayout.hpp"  // KernMatRowLayout, make_kern_mat_row_layout

namespace gpflash {

// ── What was measured. Fixed for the duration of a fit. ──────────────────────
struct TrainingData {
    // The points and what was measured at them.
    arma::mat X_ndim_ntrain_mat;  // one training point per column
    arma::vec f_val_train_vec;    // (n_train) values of the target function at those points

    // Noise variance on the f evaluations. Its sign says whether that variance is zero, known, or unknown:
    //   sig2_f_val = 0    zero     noise-free data; sigma_k^2 gets its closed form
    //   sig2_f_val > 0    known    this variance, held fixed through the fit
    //   sig2_f_val < 0    unknown  fit estimates it; read it back from the fit's HpVal::hp_sig2_f_val
    double sig2_f_val = 0.0;

    // (n_train) a known noise variance per evaluation, each >= 0, in place of sig2_f_val, which must then be 0.
    // Empty, the default, uses sig2_f_val; all zeros is noise-free data.
    arma::vec sig2_f_val_vec{};  // {} quiets -Wmissing-field-initializers where the fields above are brace-initialized

    // The gradients of the target function, (n_dim_w_der, n_train_w_der), one point per column like X. Empty, the
    // default, for a gradient-free model; present, the values and derivatives are fitted together (gradient-enhanced).
    arma::mat f_grad_train_ndimwder_ntrainwder_mat;

    // Which derivatives the matrix holds: those in the first n_dim_w_der inputs, at the first n_train_w_der points. 0
    // means all of them. The inputs and points with derivatives must come first in X, which cannot be checked: a wrong
    // order fits the wrong model without an error.
    int n_train_w_der = 0;
    int n_dim_w_der = 0;

    // Noise variance on the gradients of the target function, one value for every derivative, read by sig2_f_val's sign
    // rule. Must be 0 without gradient data.
    double sig2_f_grad = 0.0;

    // (n_dim_w_der) a known noise variance per input, each >= 0, in place of sig2_f_grad, which must then be 0. Empty,
    // the default, uses sig2_f_grad.
    arma::vec sig2_f_grad_vec{};
};

// Whether the data carries the gradients of the target function, which makes the model gradient-enhanced.
inline bool has_f_grad_train(const TrainingData& train_data) {
    return !train_data.f_grad_train_ndimwder_ntrainwder_mat.is_empty();
}

namespace detail {

// The counts in force, with TrainingData's 0 for "all" resolved. The data must already be checked.
inline KernMatRowLayout make_kern_mat_row_layout(const TrainingData& train_data) {
    KernMatRowLayout kern_mat_row_layout =
            make_kern_mat_row_layout(train_data.X_ndim_ntrain_mat, has_f_grad_train(train_data));
    if (train_data.n_train_w_der > 0) kern_mat_row_layout.n_train_w_der = train_data.n_train_w_der;
    if (train_data.n_dim_w_der > 0) kern_mat_row_layout.n_dim_w_der = train_data.n_dim_w_der;
    return kern_mat_row_layout;
}

// The noise fields, which the observations a conditioning takes (PosteriorCondition.hpp) share: sig2_f_val finite,
// any sign, since negative requests an estimate; and where sig2_f_val_vec is set, one finite entry >= 0 per column
// of X, with sig2_f_val at 0. struct_name prefixes the field names in an error.
inline void check_noise_var_fields(const TrainingData& train_data, const char* struct_name, const char* caller) {
    const std::string sig2_f_val_name = std::string(struct_name) + "sig2_f_val";
    const std::string sig2_f_val_vec_name = sig2_f_val_name + "_vec";
    check_finite_val(train_data.sig2_f_val, sig2_f_val_name.c_str(), caller);
    if (train_data.sig2_f_val_vec.is_empty()) return;
    check_vec_len(
            train_data.sig2_f_val_vec,
            train_data.X_ndim_ntrain_mat.n_cols,
            sig2_f_val_vec_name.c_str(),
            caller,
            "One noise variance per column of X.");
    check_all_non_negative_vals(train_data.sig2_f_val_vec, sig2_f_val_vec_name.c_str(), caller);
    if (train_data.sig2_f_val != 0.0)
        throw ErrorInvalidInput(
                error_prefix(caller, sig2_f_val_name.c_str()) + " is " + to_val_string(train_data.sig2_f_val) + ", but "
                + sig2_f_val_vec_name + " gives the noise variances; it must be 0 when they are set.");
}

// The gradient data against its counts, and its noise. X must already be checked.
inline void check_f_grad_train_fields(const TrainingData& train_data, const char* caller) {
    check_finite_val(train_data.sig2_f_grad, "TrainingData::sig2_f_grad", caller);
    if (!has_f_grad_train(train_data)) {
        const auto refuse_without_f_grad = [caller](const char* field_name) {
            throw ErrorInvalidInput(
                    error_prefix(caller, field_name)
                    + " is set, but TrainingData::f_grad_train_ndimwder_ntrainwder_mat is empty: it describes the "
                      "gradients of the target function, so it must be left unset without them.");
        };
        if (train_data.sig2_f_grad != 0.0) refuse_without_f_grad("TrainingData::sig2_f_grad");
        if (!train_data.sig2_f_grad_vec.is_empty()) refuse_without_f_grad("TrainingData::sig2_f_grad_vec");
        if (train_data.n_train_w_der != 0) refuse_without_f_grad("TrainingData::n_train_w_der");
        if (train_data.n_dim_w_der != 0) refuse_without_f_grad("TrainingData::n_dim_w_der");
        return;
    }

    const auto check_count_w_der = [caller](const int count, const arma::uword count_max, const char* field_name) {
        if (count < 0 || static_cast<arma::uword>(count) > count_max)
            throw ErrorInvalidInput(
                    error_prefix(caller, field_name) + " is " + std::to_string(count) + "; expected 1 to "
                    + std::to_string(count_max) + ", or 0 for all.");
    };
    check_count_w_der(train_data.n_train_w_der, train_data.X_ndim_ntrain_mat.n_cols, "TrainingData::n_train_w_der");
    check_count_w_der(train_data.n_dim_w_der, train_data.X_ndim_ntrain_mat.n_rows, "TrainingData::n_dim_w_der");
    const KernMatRowLayout kern_mat_row_layout = make_kern_mat_row_layout(train_data);
    check_mat_n_rows(
            train_data.f_grad_train_ndimwder_ntrainwder_mat,
            static_cast<arma::uword>(kern_mat_row_layout.n_dim_w_der),
            "TrainingData::f_grad_train_ndimwder_ntrainwder_mat",
            caller,
            "One row per input with derivatives: every input, unless n_dim_w_der is set.");
    check_mat_n_cols(
            train_data.f_grad_train_ndimwder_ntrainwder_mat,
            static_cast<arma::uword>(kern_mat_row_layout.n_train_w_der),
            "TrainingData::f_grad_train_ndimwder_ntrainwder_mat",
            caller,
            "One column per point with derivatives: every point, unless n_train_w_der is set.");
    check_all_finite_vals(
            train_data.f_grad_train_ndimwder_ntrainwder_mat,
            "TrainingData::f_grad_train_ndimwder_ntrainwder_mat",
            caller);

    if (train_data.sig2_f_grad_vec.is_empty()) return;
    check_vec_len(
            train_data.sig2_f_grad_vec,
            static_cast<arma::uword>(kern_mat_row_layout.n_dim_w_der),
            "TrainingData::sig2_f_grad_vec",
            caller,
            "One noise variance per input with derivatives.");
    check_all_non_negative_vals(train_data.sig2_f_grad_vec, "TrainingData::sig2_f_grad_vec", caller);
    if (train_data.sig2_f_grad != 0.0)
        throw ErrorInvalidInput(
                error_prefix(caller, "TrainingData::sig2_f_grad") + " is " + to_val_string(train_data.sig2_f_grad)
                + ", but TrainingData::sig2_f_grad_vec gives the noise variances; it must be 0 when they are set.");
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
    check_noise_var_fields(train_data, "TrainingData::", caller);

    check_f_grad_train_fields(train_data, caller);
}

// The noise case (NoiseRequest) the values ask for: sig2_f_val's sign rule, or, where sig2_f_val_vec is set, Fixed
// when any of its variances is positive and NoiseFree when all are zero.
inline NoiseRequest classify_f_val_noise_request(const TrainingData& train_data) {
    if (train_data.sig2_f_val_vec.is_empty()) return classify_noise_request(train_data.sig2_f_val);
    return arma::any(train_data.sig2_f_val_vec > 0.0) ? NoiseRequest::Fixed : NoiseRequest::NoiseFree;
}

// The same for the gradients of the target function, from sig2_f_grad and sig2_f_grad_vec: NoiseFree without gradient
// data.
inline NoiseRequest classify_f_grad_noise_request(const TrainingData& train_data) {
    if (train_data.sig2_f_grad_vec.is_empty()) return classify_noise_request(train_data.sig2_f_grad);
    return arma::any(train_data.sig2_f_grad_vec > 0.0) ? NoiseRequest::Fixed : NoiseRequest::NoiseFree;
}

// Decodes a noise variance's sign rule (see TrainingData::sig2_f_val), returning the variance that is used, finite
// and >= 0. sig2_noise_request is the data's field, sig2_f_val or sig2_f_grad, and hp_sig2_noise_estimated the matching
// HpVal field, hp_sig2_f_val or hp_sig2_f_grad; the two name arguments name them in any error. It rejects a known
// variance on the data alongside an estimate in the hyperparameters.
inline double select_sig2_noise(
        const double sig2_noise_request,
        const double hp_sig2_noise_estimated,
        const char* sig2_noise_request_name,
        const char* hp_sig2_noise_name,
        const char* caller) {
    check_finite_val(sig2_noise_request, sig2_noise_request_name, caller);
    check_finite_val(hp_sig2_noise_estimated, hp_sig2_noise_name, caller);

    // An estimate was requested, so one must be present.
    if (classify_noise_request(sig2_noise_request) == NoiseRequest::Estimate) {
        if (hp_sig2_noise_estimated > 0.0) return hp_sig2_noise_estimated;
        throw ErrorInvalidInput(
                std::string("gpflash::") + caller + ": " + sig2_noise_request_name + " = "
                + to_val_string(sig2_noise_request) + " asks for an estimated noise, but " + hp_sig2_noise_name
                + " holds none. Pass the hyperparameters from select_hp_with_max_mll.");
    }

    // NoiseFree or Fixed: the data supplies the noise, so the hyperparameters must not also carry one.
    if (hp_sig2_noise_estimated > 0.0)
        throw ErrorInvalidInput(
                std::string("gpflash::") + caller + ": " + sig2_noise_request_name + " = "
                + to_val_string(sig2_noise_request) + " supplies the noise, but " + hp_sig2_noise_name + " = "
                + to_val_string(hp_sig2_noise_estimated)
                + " also holds an estimate. It is one or the other, never both.");
    return sig2_noise_request;
}

// The noise variance on the values in force. hp_sig2_f_val_estimated is HpVal::hp_sig2_f_val, taken loose so this
// header need not depend on that peer struct. It is read only where sig2_f_val asked for an estimate.
inline double select_sig2_f_val(
        const TrainingData& train_data, const double hp_sig2_f_val_estimated, const char* caller) {
    // Per-point noise is known noise, so named here: the sign rule below reads only sig2_f_val.
    if (!train_data.sig2_f_val_vec.is_empty() && hp_sig2_f_val_estimated > 0.0)
        throw ErrorInvalidInput(
                std::string("gpflash::") + caller
                + ": TrainingData::sig2_f_val_vec supplies the noise, but HpVal::hp_sig2_f_val = "
                + to_val_string(hp_sig2_f_val_estimated)
                + " also holds an estimate. It is one or the other, never both.");
    return select_sig2_noise(
            train_data.sig2_f_val, hp_sig2_f_val_estimated, "TrainingData::sig2_f_val", "HpVal::hp_sig2_f_val", caller);
}

// The noise variance on the gradients of the target function in force, by the same rule; 0 without gradient data, where
// neither field may carry one. hp_sig2_f_grad_estimated is HpVal::hp_sig2_f_grad.
inline double select_sig2_f_grad(
        const TrainingData& train_data, const double hp_sig2_f_grad_estimated, const char* caller) {
    if (!has_f_grad_train(train_data)) {
        check_finite_val(train_data.sig2_f_grad, "TrainingData::sig2_f_grad", caller);
        check_finite_val(hp_sig2_f_grad_estimated, "HpVal::hp_sig2_f_grad", caller);
        if (train_data.sig2_f_grad != 0.0 || hp_sig2_f_grad_estimated > 0.0)
            throw ErrorInvalidInput(
                    std::string("gpflash::") + caller
                    + ": a gradient noise variance is set (TrainingData::sig2_f_grad or "
                      "HpVal::hp_sig2_f_grad), but TrainingData::f_grad_train_ndimwder_ntrainwder_mat is empty.");
        return 0.0;
    }
    // Known noise per input, named here as select_sig2_f_val names its own.
    if (!train_data.sig2_f_grad_vec.is_empty() && hp_sig2_f_grad_estimated > 0.0)
        throw ErrorInvalidInput(
                std::string("gpflash::") + caller
                + ": TrainingData::sig2_f_grad_vec supplies the noise, but HpVal::hp_sig2_f_grad = "
                + to_val_string(hp_sig2_f_grad_estimated)
                + " also holds an estimate. It is one or the other, never both.");
    return select_sig2_noise(
            train_data.sig2_f_grad,
            hp_sig2_f_grad_estimated,
            "TrainingData::sig2_f_grad",
            "HpVal::hp_sig2_f_grad",
            caller);
}

// The noise variance of each row of Sigma, (n_row), the diagonal of the noise covariance V. A value row takes its
// point's entry of sig2_f_val_vec, (n_train), and a derivative row its input's entry of sig2_f_grad_vec, (n_dim_w_der);
// where a vector is empty, the one variance beside it.
inline arma::vec build_noise_var_vec(
        const KernMatRowLayout& kern_mat_row_layout,
        const double sig2_f_val,
        const arma::vec& sig2_f_val_vec,
        const double sig2_f_grad,
        const arma::vec& sig2_f_grad_vec) {
    arma::vec noise_var_vec(kern_mat_row_layout.n_row(), arma::fill::none);
    for (int i_train = 0; i_train < kern_mat_row_layout.n_train; ++i_train) {
        const int idx_val_row = kern_mat_row_layout.idx_val_row(i_train);
        noise_var_vec(idx_val_row) = sig2_f_val_vec.is_empty() ? sig2_f_val : sig2_f_val_vec(i_train);
        if (!kern_mat_row_layout.is_point_w_der(i_train)) continue;
        for (int i_dim = 0; i_dim < kern_mat_row_layout.n_dim_w_der; ++i_dim)
            noise_var_vec(idx_val_row + 1 + i_dim) = sig2_f_grad_vec.is_empty() ? sig2_f_grad : sig2_f_grad_vec(i_dim);
    }
    return noise_var_vec;
}

// The same for training data, with the variances select_sig2_f_val and select_sig2_f_grad resolved.
inline arma::vec calc_noise_var_vec(const TrainingData& train_data, const double sig2_f_val, const double sig2_f_grad) {
    return build_noise_var_vec(
            make_kern_mat_row_layout(train_data),
            sig2_f_val,
            train_data.sig2_f_val_vec,
            sig2_f_grad,
            train_data.sig2_f_grad_vec);
}

}  // namespace detail
}  // namespace gpflash
