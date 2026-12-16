/**
 * TrainingData.hpp -- what was measured. Fixed for the duration of a fit.
 */
#pragma once

#include <armadillo>
#include <string>

#include "gpflash/core/Errors.hpp"      // the field checks check_training_data composes
#include "gpflash/core/NoiseModel.hpp"  // NoiseRequest, classify_noise_request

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

    // The gradient of the target function at each training point, (n_dim, n_train) like X. Empty, the default, for a
    // gradient-free model; present, each point's value and gradient are fitted together (gradient-enhanced).
    arma::mat f_grad_train_ndim_ntrain_mat;

    // Noise variance on the gradients of the target function, one value for every dimension, read by sig2_f_val's sign
    // rule. Must be 0 without gradient data.
    double sig2_f_grad = 0.0;
};

// Whether the data carries the gradients of the target function, which makes the model gradient-enhanced.
inline bool has_f_grad_train(const TrainingData& train_data) {
    return !train_data.f_grad_train_ndim_ntrain_mat.is_empty();
}

namespace detail {

// Rows of Sigma, of the data vector and of the mean model basis per training point: the value row, then, for a
// gradient-enhanced model, one row per derivative. Point i_train's value row is i_train * n_row_per_point and its
// derivative in dimension i_dim is the row 1 + i_dim after it.
inline int calc_n_row_per_point(const int n_dim, const bool has_f_grad) { return has_f_grad ? n_dim + 1 : 1; }

// The order of Sigma: n_train for a gradient-free model, n_train (n_dim + 1) for a gradient-enhanced one.
inline int calc_n_row(const int n_train, const int n_dim, const bool has_f_grad) {
    return n_train * calc_n_row_per_point(n_dim, has_f_grad);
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

    check_finite_val(train_data.sig2_f_grad, "TrainingData::sig2_f_grad", caller);
    if (!has_f_grad_train(train_data)) {
        if (train_data.sig2_f_grad != 0.0)
            throw ErrorInvalidInput(
                    error_prefix(caller, "TrainingData::sig2_f_grad") + " is "
                    + to_val_string(train_data.sig2_f_grad)
                    + ", but TrainingData::f_grad_train_ndim_ntrain_mat is empty: it is the noise on the "
                      "gradients of the target function, so it must be 0 without them.");
    } else {
        check_mat_n_rows(
                train_data.f_grad_train_ndim_ntrain_mat,
                train_data.X_ndim_ntrain_mat.n_rows,
                "TrainingData::f_grad_train_ndim_ntrain_mat",
                caller,
                "One row per input dimension, as X has.");
        check_mat_n_cols(
                train_data.f_grad_train_ndim_ntrain_mat,
                train_data.X_ndim_ntrain_mat.n_cols,
                "TrainingData::f_grad_train_ndim_ntrain_mat",
                caller,
                "One column per training point, as X has.");
        check_all_finite_vals(
                train_data.f_grad_train_ndim_ntrain_mat, "TrainingData::f_grad_train_ndim_ntrain_mat", caller);
    }
}

// The noise case (NoiseRequest) the values ask for: sig2_f_val's sign rule, or, where sig2_f_val_vec is set, Fixed
// when any of its variances is positive and NoiseFree when all are zero.
inline NoiseRequest classify_f_val_noise_request(const TrainingData& train_data) {
    if (train_data.sig2_f_val_vec.is_empty()) return classify_noise_request(train_data.sig2_f_val);
    return arma::any(train_data.sig2_f_val_vec > 0.0) ? NoiseRequest::Fixed : NoiseRequest::NoiseFree;
}

// The noise case of the gradients of the target function: sig2_f_grad's sign rule, NoiseFree without gradient data.
inline NoiseRequest classify_f_grad_noise_request(const TrainingData& train_data) {
    return classify_noise_request(train_data.sig2_f_grad);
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
                      "HpVal::hp_sig2_f_grad), but TrainingData::f_grad_train_ndim_ntrain_mat is empty.");
        return 0.0;
    }
    return select_sig2_noise(
            train_data.sig2_f_grad,
            hp_sig2_f_grad_estimated,
            "TrainingData::sig2_f_grad",
            "HpVal::hp_sig2_f_grad",
            caller);
}

// The noise variance of each row of Sigma, (n_row), the diagonal of the noise covariance V. A value row carries its
// point's entry of sig2_f_val_vec where that is set, otherwise sig2_f_val, the variance select_sig2_f_val resolved;
// a gradient row carries sig2_f_grad.
inline arma::vec calc_noise_var_vec(const TrainingData& train_data, const double sig2_f_val, const double sig2_f_grad) {
    const bool has_per_point_noise = !train_data.sig2_f_val_vec.is_empty();
    const arma::uword n_train = train_data.X_ndim_ntrain_mat.n_cols;
    if (!has_f_grad_train(train_data)) {
        if (has_per_point_noise) return train_data.sig2_f_val_vec;
        return arma::vec(sig2_f_val * arma::ones<arma::vec>(n_train));
    }

    const arma::uword n_row_per_point = static_cast<arma::uword>(
            calc_n_row_per_point(static_cast<int>(train_data.X_ndim_ntrain_mat.n_rows), /*has_f_grad=*/true));
    arma::vec noise_var_vec(n_train * n_row_per_point);
    noise_var_vec.fill(sig2_f_grad);
    for (arma::uword i_train = 0; i_train < n_train; ++i_train)
        noise_var_vec(i_train * n_row_per_point) =
                has_per_point_noise ? train_data.sig2_f_val_vec(i_train) : sig2_f_val;

    return noise_var_vec;
}

}  // namespace detail
}  // namespace gpflash
