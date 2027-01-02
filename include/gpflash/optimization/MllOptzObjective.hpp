/**
 * MllOptzObjective.hpp -- the objective the optimizer minimizes, as a function of the log-hyperparameter vector it
 * searches: the negative MLL, or with priors set, the negative of the MLL plus the log prior.
 *
 * Exponentiates the searched vector once per evaluation. Every evaluation builds its factor in one (n_train, n_train)
 * buffer the objective owns, and with SLSQP the last value-only evaluation's factorization is kept: SLSQP evaluates a
 * point value-only in its line search, then asks for the gradient at the same point, which then costs only the gradient
 * stage (MllFactorization.hpp). An evaluation writes that state, so one objective serves one thread at a time.
 */
#pragma once

#include <algorithm>  // std::equal
#include <armadillo>  // arma::vec
#include <memory>     // std::unique_ptr for the kept factorization, std::shared_ptr for the kernel
#include <utility>    // std::move

#include "gpflash/core/Errors.hpp"                              // ErrorNumericalFailure, is_finite_val, to_val_string
#include "gpflash/inputs/HpVal.hpp"                             // HpVal
#include "gpflash/inputs/ModelOptions.hpp"                      // ModelOptions
#include "gpflash/inputs/TrainingData.hpp"                      // TrainingData, the noise selectors and classifiers
#include "gpflash/kernels/KernelBase.hpp"                       // kernel::KernelBase, the kernel it holds
#include "gpflash/kernels/ModelKernel.hpp"                      // make_model_kernel
#include "gpflash/optimization/local_optz/LocalOptzResult.hpp"  // ObjectiveFun
#include "gpflash/optimization/search_space/HpOptzLayout.hpp"   // HpOptzLayout, check_hp_optz_layout, the codec
#include "gpflash/optimization/search_space/HpPrior.hpp"        // HpPriorByBlock, calc_ln_prior_sum
#include "gpflash/optimization/search_space/OptzOptions.hpp"    // OptzOptions, to_hp_prior_by_block
#include "gpflash/optimization/search_space/XSpread.hpp"        // calc_x_spread_vec, calc_ln_hp_unit_vec
#include "gpflash/training/EvalVariances.hpp"                   // EvalVariances
#include "gpflash/training/MllFactorization.hpp"                // build_mll_factorization, add_mll_hp_grad_inplace
#include "gpflash/training/MllHpGrad.hpp"                       // MllHpGrad, read off ObjectiveEval's mll_result
#include "gpflash/training/MllResult.hpp"                       // MllResult
#include "gpflash/training/MllTrainInputs.hpp"                  // MllTrainInputs, build_mll_train_inputs

namespace gpflash {
namespace detail {

// The spread of the input behind each hp_gamma entry, (n_hp_gamma), or empty for the inputs' units (calc_x_spread_vec).
inline arma::vec calc_x_spread_of_hp_gamma_vec(
        const kernel::KernelBase& kern_fun,
        const arma::mat& X_ndim_ntrain_mat,
        const arma::vec& x_center_vec,
        const OptzOptions& optz_opts,
        const char* caller) {
    const arma::vec x_spread_ndim_vec = calc_x_spread_vec(X_ndim_ntrain_mat, x_center_vec, optz_opts, caller);
    if (x_spread_ndim_vec.is_empty()) return arma::vec();

    return x_spread_ndim_vec.elem(kern_fun.calc_idx_dim_of_hp_gamma_vec(static_cast<int>(X_ndim_ntrain_mat.n_rows)));
}

// Refuses a point whose hyperparameters exp(ln_hp) leave a double's range, which only an unbounded search reaches. The
// variances would otherwise read as ones the caller never set.
inline void check_hp_optz_vec_in_range(
        const arma::vec& hp_optz_vec, const arma::vec& ln_hp_optz_vec, const HpOptzLayout& hp_optz_layout) {
    for (arma::uword i_hp_optz = 0; i_hp_optz < hp_optz_vec.n_elem; ++i_hp_optz) {
        if (hp_optz_vec(i_hp_optz) > 0.0 && is_finite_val(hp_optz_vec(i_hp_optz))) continue;

        throw ErrorNumericalFailure(
                "gpflash: the hyperparameter search moved ln(" + to_hp_entry_name(hp_optz_layout, i_hp_optz) + ") to "
                + to_val_string(ln_hp_optz_vec(i_hp_optz))
                + ", outside the range of a double. Set OptzOptions::use_bounds = true, or a prior on it.");
    }
}

// The layout of a fit of this kernel to this data. Checks the fixed values, which it broadcasts.
inline HpOptzLayout build_model_hp_optz_layout(
        const kernel::KernelBase& kern_fun,
        const TrainingData& train_data,
        const OptzOptions& optz_opts,
        const char* caller) {
    const int n_dim = static_cast<int>(train_data.X_ndim_ntrain_mat.n_rows);
    HpOptzLayout hp_optz_layout;
    hp_optz_layout.kern_hp_count = kern_fun.calc_kern_hp_count(n_dim);
    hp_optz_layout.f_val_noise_request = train_data.sig2_f_val.noise_request();
    hp_optz_layout.f_grad_noise_request = train_data.sig2_f_grad.noise_request();
    hp_optz_layout.is_hp_sig2_k_fixed = is_hp_sig2_k_fixed(optz_opts);
    const auto calc_fixed_block_vec = [&](const HpBlock hp_block) {
        return calc_hp_fixed_block_vec(optz_opts, hp_block, hp_optz_layout.n_hp_in_block(hp_block), caller);
    };
    hp_optz_layout.hp_gamma_fixed_vec = calc_fixed_block_vec(HpBlock::Gamma);
    hp_optz_layout.hp_kern_extra_fixed_vec = calc_fixed_block_vec(HpBlock::KernExtra);
    hp_optz_layout.hp_kern_weight_fixed_vec = calc_fixed_block_vec(HpBlock::KernWeight);

    check_hp_optz_layout(hp_optz_layout, caller);
    return hp_optz_layout;
}

// The MLL gradient in the flat vector's layout. An entry is the derivative in the hyperparameter itself, not in its
// logarithm.
inline arma::vec to_hp_optz_grad_vec(const HpOptzLayout& hp_optz_layout, const MllHpGrad& mll_hp_grad_struct) {
    arma::vec grad_vec(hp_optz_layout.n_hp_optz(), arma::fill::zeros);
    fill_hp_block_inplace(hp_optz_layout, HpBlock::Gamma, mll_hp_grad_struct.d_mll_d_hp_gamma_vec, grad_vec);
    fill_hp_block_inplace(hp_optz_layout, HpBlock::KernExtra, mll_hp_grad_struct.d_mll_d_hp_kern_extra_vec, grad_vec);
    fill_hp_block_inplace(hp_optz_layout, HpBlock::Sig2K, {mll_hp_grad_struct.d_mll_d_hp_sig2_k}, grad_vec);
    fill_hp_block_inplace(hp_optz_layout, HpBlock::Sig2FVal, {mll_hp_grad_struct.d_mll_d_hp_sig2_f_val}, grad_vec);
    fill_hp_block_inplace(hp_optz_layout, HpBlock::Sig2FGrad, {mll_hp_grad_struct.d_mll_d_hp_sig2_f_grad}, grad_vec);
    fill_hp_block_inplace(hp_optz_layout, HpBlock::KernWeight, mll_hp_grad_struct.d_mll_d_hp_kern_weight_vec, grad_vec);
    return grad_vec;
}

class MllOptzObjective {
   public:
    // The kernel and the MLL's training inputs (the row layout, the kernel's center, the mean model and its basis at
    // the training points), resolved once here from optz_opts.model_options and read by every call below, so the
    // objective cannot disagree with the options it reports. train_data must outlive this object;
    // optz_opts.model_options, the fixed values, the priors and local_optz.algorithm are the only parts read, and
    // they are copied. caller names the entry point in any error raised here, including one for a malformed fixed-value
    // vector, which is checked here since the layout is built before check_optz_options runs.
    MllOptzObjective(const TrainingData& train_data, const OptzOptions& optz_opts, const char* caller)
            : kern_fun_ptr_(kernel::make_model_kernel(
                    optz_opts.model_options.kernel_spec, static_cast<int>(train_data.X_ndim_ntrain_mat.n_rows))),
              kern_fun_(*kern_fun_ptr_),
              mll_train_inputs_(build_mll_train_inputs(kern_fun_, train_data, optz_opts.model_options, caller)),
              x_spread_vec_(calc_x_spread_of_hp_gamma_vec(
                      kern_fun_, train_data.X_ndim_ntrain_mat, mll_train_inputs_.x_center_vec, optz_opts, caller)),
              train_data_(train_data),
              model_options_(optz_opts.model_options),
              hp_sig2_k_fixed_val_vec_(optz_opts.hp_sig2_k.fixed_val_vec),
              hp_optz_layout_(build_model_hp_optz_layout(kern_fun_, train_data, optz_opts, caller)),
              ln_hp_unit_vec_(calc_ln_hp_unit_vec(hp_optz_layout_, x_spread_vec_)),
              hp_prior_by_block_(to_hp_prior_by_block(optz_opts)),
              has_hp_prior_(has_read_hp_prior(hp_optz_layout_, hp_prior_by_block_)),
              // Only SLSQP asks for a gradient where it just evaluated the value; CCSAQ asks for both at once.
              keeps_value_only_factorization_(optz_opts.local_optz.algorithm == NumericalOptzAlgorithm::Sqp),
              Buffer_mat_(
                      static_cast<arma::uword>(mll_train_inputs_.kern_mat_row_layout.n_row()),
                      static_cast<arma::uword>(mll_train_inputs_.kern_mat_row_layout.n_row()),
                      arma::fill::none) {}

    // The model's kernel: one kernel, or a sum of products.
    const kernel::KernelBase& kern_fun() const { return kern_fun_; }
    const HpOptzLayout& hp_optz_layout() const { return hp_optz_layout_; }

    // The options every evaluation runs with.
    const ModelOptions& model_options() const { return model_options_; }

    const MllTrainInputs& mll_train_inputs() const { return mll_train_inputs_; }
    // The spread each hp_gamma entry is searched relative to, empty for the inputs' units
    // (OptzOptions::x_spread_method).
    const arma::vec& x_spread_vec() const { return x_spread_vec_; }

    // The priors every evaluation runs with, and whether any is read, which adds the log prior to the objective.
    const HpPriorByBlock& hp_prior_by_block() const { return hp_prior_by_block_; }
    bool has_hp_prior() const { return has_hp_prior_; }

    // The objective at ln_hp_optz_vec, with its gradient when grad_vec_out != nullptr. The hot path.
    double calc_objective(const arma::vec& ln_hp_optz_vec, arma::vec* grad_vec_out) const {
        ObjectiveEval objective_eval = calc_objective_eval(ln_hp_optz_vec, /*eval_grad=*/grad_vec_out != nullptr);
        if (grad_vec_out) *grad_vec_out = std::move(objective_eval.grad_vec);

        return objective_eval.objective_val;
    }

    // calc_objective as the backend seam takes it. Captures this.
    ObjectiveFun objective_fun() const {
        return [this](const arma::vec& ln_hp_optz_vec, arma::vec* grad_vec_out) {
            return calc_objective(ln_hp_optz_vec, grad_vec_out);
        };
    }

    // Everything one evaluation of the objective produces.
    struct ObjectiveEval {
        double objective_val = 0.0;  // neg_mll - ln_prior_val, which the optimizer minimizes
        double neg_mll = 0.0;
        double ln_prior_val = 0.0;  // 0 without a prior
        arma::vec grad_vec;         // of objective_val, in log space; empty unless requested
        HpVal hp_val_struct;  // every hyperparameter: searched from the vector, fixed from the options, or closed-form
        MllResult mll_result;
    };

    // One evaluation at ln_hp_optz_vec, with the log-space gradient when eval_grad. A gradient at the point of the last
    // evaluation, value-only, reads its kept factorization; the result is the same either way.
    ObjectiveEval calc_objective_eval(const arma::vec& ln_hp_optz_vec, const bool eval_grad) const {
        const arma::vec hp_optz_vec = arma::exp(ln_hp_optz_vec);
        check_hp_optz_vec_in_range(hp_optz_vec, ln_hp_optz_vec, hp_optz_layout_);

        ObjectiveEval objective_eval;
        objective_eval.hp_val_struct = to_hp_val(hp_optz_layout_, hp_optz_vec);
        if (hp_optz_layout_.is_hp_sig2_k_fixed) objective_eval.hp_val_struct.hp_sig2_k = hp_sig2_k_fixed_val_vec_(0);

        // An unsearched sigma_f^2 is at HpVal's sentinel, so select_sig2_f_val takes the data's value.
        EvalVariances eval_variances;
        eval_variances.sig2_f_val = select_sig2_f_val(
                train_data_, objective_eval.hp_val_struct.hp_sig2_f_val, "MllOptzObjective::calc_objective_eval");
        eval_variances.sig2_f_grad = select_sig2_f_grad(
                train_data_, objective_eval.hp_val_struct.hp_sig2_f_grad, "MllOptzObjective::calc_objective_eval");
        eval_variances.hp_sig2_k = objective_eval.hp_val_struct.hp_sig2_k;
        eval_variances.is_hp_sig2_k_fixed = hp_optz_layout_.is_hp_sig2_k_fixed;

        // The kept factorization if it is at this point, else a new one in the objective's buffer. Dropped first, so
        // a build that raises leaves none; one whose gradient follows is consumed by it, so it is not kept either.
        const bool is_kept_point = eval_grad && mll_factorization_ptr_ != nullptr
                && ln_hp_optz_vec.n_elem == kept_ln_hp_optz_vec_.n_elem
                && std::equal(ln_hp_optz_vec.begin(), ln_hp_optz_vec.end(), kept_ln_hp_optz_vec_.begin());
        if (!is_kept_point) {
            mll_factorization_ptr_.reset();
            mll_factorization_ptr_ = std::make_unique<MllFactorization>(build_mll_factorization(
                    kern_fun_,
                    mll_train_inputs_,
                    train_data_,
                    objective_eval.hp_val_struct,
                    eval_variances,
                    model_options_,
                    /*keep_grad_data=*/eval_grad || keeps_value_only_factorization_,
                    Buffer_mat_.memptr()));
            kept_ln_hp_optz_vec_ = ln_hp_optz_vec;
        }
        MllFactorization& mll_factorization = *mll_factorization_ptr_;
        if (eval_grad)
            add_mll_hp_grad_inplace(
                    kern_fun_,
                    mll_train_inputs_,
                    train_data_,
                    objective_eval.hp_val_struct,
                    model_options_,
                    mll_factorization);
        objective_eval.mll_result = mll_factorization.mll_result;
        if (!mll_factorization.has_grad_data) mll_factorization_ptr_.reset();
        objective_eval.neg_mll = -objective_eval.mll_result.mll;
        // The closed-form hp_sig2_k where the evaluation solved it, and the value it was given otherwise.
        objective_eval.hp_val_struct.hp_sig2_k = objective_eval.mll_result.hp_sig2_k;

        // Chain rule into log space: d(-MLL)/d(ln hp) = -hp * dMLL/d(hp).
        if (eval_grad) {
            objective_eval.grad_vec =
                    -hp_optz_vec % to_hp_optz_grad_vec(hp_optz_layout_, objective_eval.mll_result.mll_hp_grad_struct);
        }

        // Skipped without a prior, so that objective is exactly -MLL.
        objective_eval.objective_val = objective_eval.neg_mll;
        // With a spread, hp_gamma's prior reads gamma_d * s_d, so ln(s_d) is added; the gradient in log space is the
        // same.
        if (has_hp_prior_) {
            arma::vec d_ln_prior_d_ln_hp_vec;
            objective_eval.ln_prior_val = calc_ln_prior_sum(
                    hp_optz_layout_,
                    hp_prior_by_block_,
                    ln_hp_unit_vec_.is_empty() ? ln_hp_optz_vec : arma::vec(ln_hp_optz_vec + ln_hp_unit_vec_),
                    eval_grad ? &d_ln_prior_d_ln_hp_vec : nullptr);
            objective_eval.objective_val -= objective_eval.ln_prior_val;
            if (eval_grad) objective_eval.grad_vec -= d_ln_prior_d_ln_hp_vec;
        }

        return objective_eval;
    }

   private:
    const std::shared_ptr<const kernel::KernelBase> kern_fun_ptr_;
    const kernel::KernelBase& kern_fun_;  // *kern_fun_ptr_
    // The row layout, the kernel's center and the mean model basis at the training points, fixed through a fit.
    const MllTrainInputs mll_train_inputs_;
    // The spread s_d of the inputs hp_gamma is searched relative to, empty for none; declared after
    // mll_train_inputs_, whose center it reads.
    const arma::vec x_spread_vec_;
    const TrainingData& train_data_;
    const ModelOptions model_options_;
    // OptzOptions::hp_sig2_k.fixed_val_vec, read only where the layout says hp_sig2_k is fixed.
    const arma::vec hp_sig2_k_fixed_val_vec_;
    const HpOptzLayout hp_optz_layout_;
    // ln(s_d) at each searched hp_gamma component, 0 elsewhere; empty without a spread. After the layout.
    const arma::vec ln_hp_unit_vec_;
    const HpPriorByBlock hp_prior_by_block_;
    const bool has_hp_prior_;  // declared after the two members it is built from
    // Whether a value-only evaluation keeps the gradient's extras, so its factorization can serve a gradient after it.
    const bool keeps_value_only_factorization_;

    // The (n_row, n_row) buffer every evaluation's factor is built in, and the last value-only evaluation's
    // factorization, which views it, with its point. Null when none is kept.
    mutable arma::mat Buffer_mat_;
    mutable std::unique_ptr<MllFactorization> mll_factorization_ptr_;
    mutable arma::vec kept_ln_hp_optz_vec_;
};

}  // namespace detail
}  // namespace gpflash
