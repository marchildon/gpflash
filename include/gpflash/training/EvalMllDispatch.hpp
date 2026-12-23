/**
 * EvalMllDispatch.hpp -- every entry point onto EvalMll.hpp's evaluation, and the input validation they run:
 *
 *   check_eval_mll_inputs   every check the evaluation depends on except the mean model's
 *   detail::eval_mll        checked, kernel given as an instance
 *   gpflash::eval_mll       the public one, which resolves model_opts.kernel_id to that instance
 *
 * No arithmetic here: each validates, names the kernel and forwards. The public form resolves the kernel once
 * per call, outside every loop, so the switch costs one branch per evaluation.
 */
#pragma once

#include "gpflash/inputs/HpVal.hpp"             // HpVal, check_supplied_hp_sig2_k
#include "gpflash/inputs/ModelOptions.hpp"      // ModelOptions
#include "gpflash/inputs/SymmetrySpec.hpp"      // check_symmetry_applies
#include "gpflash/inputs/TrainingData.hpp"      // TrainingData, select_sig2_f_val, select_sig2_f_grad
#include "gpflash/kernels/KernelBase.hpp"       // kernel::KernelBase
#include "gpflash/kernels/KernelDispatch.hpp"   // kernel_by_id
#include "gpflash/training/EvalMll.hpp"         // eval_mll_inputs_unchecked
#include "gpflash/training/EvalVariances.hpp"   // EvalVariances, check_eval_variances, is_hp_sig2_k_closed_form
#include "gpflash/training/MllResult.hpp"       // MllResult
#include "gpflash/training/MllTrainInputs.hpp"  // build_mll_train_inputs

namespace gpflash {
namespace detail {

// ── Input validation ─────────────────────────────────────────────────────────

// Every input the evaluation reads except the mean model, which build_mll_train_inputs checks, and the training data,
// which eval_mll checks first. Load-bearing rather than defensive: with Armadillo's bounds checks off, a mispacked
// hyperparameter block reads past its allocation.
inline void check_eval_mll_inputs(
        const kernel::KernelBase& kern_fun,
        const TrainingData& train_data,
        const HpVal& hp_val_struct,
        const ModelOptions& model_opts,
        const EvalVariances& eval_variances) {
    const int n_dim = static_cast<int>(train_data.X_ndim_ntrain_mat.n_rows);

    check_hp_val(hp_val_struct, n_dim, kern_fun.n_hp_kern_extra(n_dim), "eval_mll");
    check_model_options(model_opts, "eval_mll");
    check_symmetry_applies(
            model_opts.symmetry_spec,
            train_data.X_ndim_ntrain_mat,
            make_kern_mat_row_layout(train_data),
            kern_fun.is_symmetrizable(),
            kern_fun.kernel_name(),
            "eval_mll");
    check_eval_variances(eval_variances, "eval_mll");
    // An evaluation that solves hp_sig2_k in closed form needs none; every other one reads the caller's.
    if (!is_hp_sig2_k_closed_form(train_data, eval_variances)) check_supplied_hp_sig2_k(hp_val_struct, "eval_mll");
}

// ── Checked evaluation ───────────────────────────────────────────────────────

// Checks every input, then runs the unchecked evaluation. The form to call unless you are the
// optimizer's inner loop.
inline MllResult eval_mll(
        const kernel::KernelBase& kern_fun,
        const TrainingData& train_data,
        const HpVal& hp_val_struct,
        const ModelOptions& model_opts,
        const bool eval_grad,
        const bool hold_hp_sig2_k = false) {
    // The training data first, so a fault in it is named as that rather than as a noise that cannot be resolved.
    check_training_data(train_data, "eval_mll");
    EvalVariances eval_variances;
    eval_variances.is_hp_sig2_k_fixed = hold_hp_sig2_k;
    eval_variances.sig2_f_val = select_sig2_f_val(train_data, hp_val_struct.hp_sig2_f_val, "eval_mll");
    eval_variances.sig2_f_grad = select_sig2_f_grad(train_data, hp_val_struct.hp_sig2_f_grad, "eval_mll");
    eval_variances.hp_sig2_k = hp_val_struct.hp_sig2_k;

    check_eval_mll_inputs(kern_fun, train_data, hp_val_struct, model_opts, eval_variances);

    // The row layout, the kernel's center, the mean model and its basis at the training points.
    const MllTrainInputs mll_train_inputs = build_mll_train_inputs(kern_fun, train_data, model_opts, "eval_mll");

    return eval_mll_inputs_unchecked(
            kern_fun, mll_train_inputs, train_data, hp_val_struct, eval_variances, model_opts, eval_grad);
}

}  // namespace detail

// ── Public interface: the named-hyperparameter entry point ───────────────────
// The hyperparameters arrive named and reach the kernel as its two blocks.
//
// return_mll_grad is an argument and not a model_opts field: it says what is asked of the model, not which
// model it is. False leaves MllResult::mll_hp_grad_struct unset and never forms Sigma^-1.
//
// On noise-free data hp_sig2_k has a closed form, which is used unless hold_hp_sig2_k is set; then hp_val_struct's
// hp_sig2_k is read, as a fit with OptzOptions::hp_sig2_k_fixed does (MllOptzResult::is_hp_sig2_k_fixed). With noise
// it is always read, and hold_hp_sig2_k changes nothing.
inline MllResult eval_mll(
        const TrainingData& train_data,
        const HpVal& hp_val_struct,
        const ModelOptions& model_opts,
        const bool return_mll_grad = false,
        const bool hold_hp_sig2_k = false) {
    return detail::eval_mll(
            kernel::kernel_by_id(model_opts.kernel_id),
            train_data,
            hp_val_struct,
            model_opts,
            return_mll_grad,
            hold_hp_sig2_k);
}

}  // namespace gpflash
