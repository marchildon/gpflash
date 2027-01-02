/**
 * EvalMll.hpp -- the MLL and its gradient (MllFactorization.hpp) with the inputs checked:
 *
 *   check_eval_mll_inputs   every check the evaluation depends on except the mean model's
 *   detail::eval_mll        checked, kernel given as an instance
 *   gpflash::eval_mll       the public one, which makes the kernel of model_opts
 *   gpflash::eval_mll_with_metric_grad
 *                           the same with the MLL gradient and the derivative with respect to the kernel's metric
 *
 * Every caller but the optimizer's inner loop uses these.
 */
#pragma once

#include "gpflash/inputs/HpVal.hpp"               // HpVal, check_supplied_hp_sig2_k
#include "gpflash/inputs/ModelOptions.hpp"        // ModelOptions
#include "gpflash/inputs/SymmetrySpec.hpp"        // check_symmetry_applies
#include "gpflash/inputs/TrainingData.hpp"        // TrainingData, select_sig2_f_val, select_sig2_f_grad
#include "gpflash/kernels/KernelBase.hpp"         // kernel::KernelBase
#include "gpflash/kernels/ModelKernel.hpp"        // make_model_kernel
#include "gpflash/training/EvalVariances.hpp"     // EvalVariances, check_eval_variances, is_hp_sig2_k_closed_form
#include "gpflash/training/MllFactorization.hpp"  // eval_mll_inputs_unchecked
#include "gpflash/training/MllMetricGrad.hpp"     // check_metric_grad_applies
#include "gpflash/training/MllResult.hpp"         // MllResult
#include "gpflash/training/MllTrainInputs.hpp"    // build_mll_train_inputs

namespace gpflash {
namespace detail {

// ── Input validation ─────────────────────────────────────────────────────────

// Every input the evaluation reads except the mean model, which build_mll_train_inputs checks, and the training data,
// which eval_mll checks first. With Armadillo's bounds checks off, a vector of the wrong length would be read past its
// end.
inline void check_eval_mll_inputs(
        const kernel::KernelBase& kern_fun,
        const TrainingData& train_data,
        const HpVal& hp_val_struct,
        const ModelOptions& model_opts,
        const EvalVariances& eval_variances) {
    const int n_dim = static_cast<int>(train_data.X_ndim_ntrain_mat.n_rows);

    check_hp_val(hp_val_struct, kern_fun.calc_kern_hp_count(n_dim), "eval_mll");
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

// Checks every input, then runs the unchecked evaluation. has_metric_grad, which needs eval_grad, adds
// MllHpGrad::d_mll_d_metric_ndim_ndim_mat.
inline MllResult eval_mll(
        const kernel::KernelBase& kern_fun,
        const TrainingData& train_data,
        const HpVal& hp_val_struct,
        const ModelOptions& model_opts,
        const bool eval_grad,
        const bool is_hp_sig2_k_fixed = false,
        const bool has_metric_grad = false) {
    // The training data first, so a fault in it is named as that rather than as a noise that cannot be resolved.
    check_training_data(train_data, "eval_mll");
    EvalVariances eval_variances;
    eval_variances.is_hp_sig2_k_fixed = is_hp_sig2_k_fixed;
    eval_variances.sig2_f_val = select_sig2_f_val(train_data, hp_val_struct.hp_sig2_f_val, "eval_mll");
    eval_variances.sig2_f_grad = select_sig2_f_grad(train_data, hp_val_struct.hp_sig2_f_grad, "eval_mll");
    eval_variances.hp_sig2_k = hp_val_struct.hp_sig2_k;

    check_eval_mll_inputs(kern_fun, train_data, hp_val_struct, model_opts, eval_variances);

    // The row layout, the kernel's center, the mean model and its basis at the training points.
    const MllTrainInputs mll_train_inputs = build_mll_train_inputs(kern_fun, train_data, model_opts, "eval_mll");

    if (has_metric_grad)
        check_metric_grad_applies(
                kern_fun,
                hp_val_struct,
                model_opts,
                train_data,
                mll_train_inputs.kern_mat_row_layout,
                "eval_mll_with_metric_grad");

    return eval_mll_inputs_unchecked(
            kern_fun,
            mll_train_inputs,
            train_data,
            hp_val_struct,
            eval_variances,
            model_opts,
            eval_grad,
            has_metric_grad);
}

}  // namespace detail

// ── Public interface: the named-hyperparameter entry point ───────────────────
// The MLL at given hyperparameters.
//
// Without return_mll_grad, MllResult::mll_hp_grad_struct stays unset and Sigma^-1 is never formed.
//
// On noise-free data hp_sig2_k is solved in closed form, unless is_hp_sig2_k_fixed is set, as for a fit with
// OptzOptions::hp_sig2_k.fixed_val_vec (MllOptzResult::is_hp_sig2_k_fixed). Otherwise hp_val_struct's is read.
inline MllResult eval_mll(
        const TrainingData& train_data,
        const HpVal& hp_val_struct,
        const ModelOptions& model_opts,
        const bool return_mll_grad = false,
        const bool is_hp_sig2_k_fixed = false) {
    detail::check_model_options(model_opts, "eval_mll");
    const int n_dim = static_cast<int>(train_data.X_ndim_ntrain_mat.n_rows);
    return detail::eval_mll(
            *kernel::make_model_kernel(model_opts.kernel_spec, n_dim),
            train_data,
            hp_val_struct,
            model_opts,
            return_mll_grad,
            is_hp_sig2_k_fixed);
}

// eval_mll with the MLL gradient and MllHpGrad::d_mll_d_metric_ndim_ndim_mat, for a search over rotated and scaled
// inputs: MllMetricGrad.hpp defines it and check_metric_grad_applies lists the models that have it. Every hp_gamma_vec
// entry is 1, the inputs and gradients being in the coordinates where the metric is the identity.
inline MllResult eval_mll_with_metric_grad(
        const TrainingData& train_data,
        const HpVal& hp_val_struct,
        const ModelOptions& model_opts,
        const bool is_hp_sig2_k_fixed = false) {
    detail::check_model_options(model_opts, "eval_mll_with_metric_grad");
    const int n_dim = static_cast<int>(train_data.X_ndim_ntrain_mat.n_rows);
    return detail::eval_mll(
            *kernel::make_model_kernel(model_opts.kernel_spec, n_dim),
            train_data,
            hp_val_struct,
            model_opts,
            /*eval_grad=*/true,
            is_hp_sig2_k_fixed,
            /*has_metric_grad=*/true);
}

}  // namespace gpflash
