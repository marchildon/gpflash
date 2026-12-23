/**
 * EvalVariances.hpp -- the variances an MLL evaluation reads: the two noise variances, already resolved, and the
 * signal variance.
 */
#pragma once

#include "gpflash/core/Errors.hpp"          // the field checks check_eval_variances composes
#include "gpflash/inputs/TrainingData.hpp"  // TrainingData

namespace gpflash {
namespace detail {

// The variances of Sigma = hp_sig2_k (K + eta W) + V for one MLL evaluation.
struct EvalVariances {
    // The noise variance in force, always >= 0. select_sig2_f_val reads the sign-encoded request on
    // TrainingData::sig2_f_val and returns the value here; this is a separate field, not a rewrite of that one.
    double sig2_f_val = 0.0;

    // The noise variance on the gradients of the target function in force, always >= 0: select_sig2_f_grad's result, 0
    // for a gradient-free model.
    double sig2_f_grad = 0.0;

    // Signal variance, from a fit.
    //   closed form (is_hp_sig2_k_closed_form): not read -- the evaluation solves it
    //   otherwise:                              the optimizer's trial value, a fixed one, or a known one
    double hp_sig2_k = -1.0;

    // Whether hp_sig2_k is fixed (OptzOptions::hp_sig2_k_fixed), which makes it read even for noise-free data.
    bool is_hp_sig2_k_fixed = false;
};

// The noise variances' invariant. hp_sig2_k is checked where the noise case is known, in check_eval_mll_inputs.
inline void check_eval_variances(const EvalVariances& eval_variances, const char* caller) {
    // A resolved variance, so non-negative. This is what rejects a raw TrainingData::sig2_f_val copied in
    // without going through select_sig2_f_val, since a request for an estimate is negative.
    check_finite_non_negative_val(eval_variances.sig2_f_val, "EvalVariances::sig2_f_val", caller);
    check_finite_non_negative_val(eval_variances.sig2_f_grad, "EvalVariances::sig2_f_grad", caller);
}

// Whether the noise covariance V is zero: no noise variance in force on the values or the gradients, and no positive
// one per point or per input. Then hp_sig2_k has a closed form unless it is fixed.
inline bool is_noise_free(const TrainingData& train_data, const EvalVariances& eval_variances) {
    return eval_variances.sig2_f_val == 0.0 && eval_variances.sig2_f_grad == 0.0
            && !arma::any(train_data.sig2_f_val_vec > 0.0) && !arma::any(train_data.sig2_f_grad_vec > 0.0);
}

// Whether the evaluation solves hp_sig2_k in closed form rather than reading it: noise-free data, hp_sig2_k not fixed.
inline bool is_hp_sig2_k_closed_form(const TrainingData& train_data, const EvalVariances& eval_variances) {
    return is_noise_free(train_data, eval_variances) && !eval_variances.is_hp_sig2_k_fixed;
}

}  // namespace detail
}  // namespace gpflash
