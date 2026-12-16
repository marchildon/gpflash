/**
 * MllOptzObjective.hpp -- the objective the optimizer minimizes, as a function of the log-hyperparameter vector it
 * searches: the negative MLL, or with priors set, the negative of the MLL plus the log prior.
 *
 * Exponentiates the searched vector once per evaluation. Every evaluation builds its factor in one (n_train, n_train)
 * buffer the objective owns, and with SLSQP the last value-only evaluation's factorization is kept: SLSQP evaluates a
 * point value-only in its line search, then asks for the gradient at the same point, which then costs only the gradient
 * stage (EvalMll.hpp). An evaluation writes that state, so one objective serves one thread at a time.
 */
#pragma once

#include <algorithm>  // std::equal
#include <armadillo>  // arma::vec
#include <memory>     // std::unique_ptr, the kept factorization
#include <utility>    // std::move

#include "gpflash/inputs/HpVal.hpp"                             // HpVal
#include "gpflash/inputs/ModelOptions.hpp"                      // ModelOptions
#include "gpflash/inputs/TrainingData.hpp"                      // TrainingData, the noise selectors and classifiers
#include "gpflash/kernels/KernelBase.hpp"                       // kernel::KernelBase, the kernel it holds
#include "gpflash/kernels/KernelDispatch.hpp"                   // kernel_by_id
#include "gpflash/optimization/local_optz/LocalOptzResult.hpp"  // ObjectiveFun
#include "gpflash/optimization/search_space/HpOptzLayout.hpp"   // HpOptzLayout, build_hp_optz_layout, the codec
#include "gpflash/optimization/search_space/HpPrior.hpp"        // HpPriorByBlock, calc_ln_prior_sum
#include "gpflash/optimization/search_space/OptzOptions.hpp"    // OptzOptions, to_hp_prior_by_block
#include "gpflash/optimization/search_space/XSpread.hpp"        // calc_x_spread_vec, calc_ln_hp_unit_vec
#include "gpflash/training/EvalMll.hpp"                         // build_mll_factorization, add_mll_hp_grad_inplace
#include "gpflash/training/EvalVariances.hpp"                   // EvalVariances
#include "gpflash/training/MllHpGrad.hpp"                       // MllHpGrad, read off ObjectiveEval's mll_result
#include "gpflash/training/MllResult.hpp"                       // MllResult, fill_closed_form_hp_inplace
#include "gpflash/training/MllTrainInputs.hpp"                  // MllTrainInputs, build_mll_train_inputs

namespace gpflash {
namespace detail {

class MllOptzObjective {
   public:
    // The kernel and the MLL's training inputs (the counts and has_f_grad, the kernel's center, the mean model and its
    // basis at the training points), resolved once here from optz_opts.model_options and read by every call below, so
    // the objective cannot disagree with the options it reports. train_data must outlive this object;
    // optz_opts.model_options, the fixed values, the priors and numerical_optz_algorithm are the only parts read, and
    // they are copied. caller names the entry point in any error raised here, including one for a malformed fixed-value
    // vector, which is checked here since the layout is built before check_optz_options runs.
    MllOptzObjective(const TrainingData& train_data, const OptzOptions& optz_opts, const char* caller)
            : kern_fun_(kernel::kernel_by_id(optz_opts.model_options.kernel_id)),
              mll_train_inputs_(build_mll_train_inputs(kern_fun_, train_data, optz_opts.model_options, caller)),
              x_spread_vec_(calc_x_spread_vec(
                      train_data.X_ndim_ntrain_mat, mll_train_inputs_.x_center_vec, optz_opts, caller)),
              train_data_(train_data),
              model_options_(optz_opts.model_options),
              hp_sig2_k_fixed_(optz_opts.hp_sig2_k_fixed),
              hp_optz_layout_(build_hp_optz_layout(
                      static_cast<int>(train_data.X_ndim_ntrain_mat.n_rows),
                      kern_fun_.n_hp_kern_extra(static_cast<int>(train_data.X_ndim_ntrain_mat.n_rows)),
                      classify_f_val_noise_request(train_data),
                      classify_f_grad_noise_request(train_data),
                      is_hp_sig2_k_fixed(optz_opts),
                      calc_hp_fixed_block_vec(
                              optz_opts.hp_gamma_fixed_vec,
                              static_cast<int>(train_data.X_ndim_ntrain_mat.n_rows),
                              "OptzOptions::hp_gamma_fixed_vec",
                              caller),
                      calc_hp_fixed_block_vec(
                              optz_opts.hp_kern_extra_fixed_vec,
                              kern_fun_.n_hp_kern_extra(static_cast<int>(train_data.X_ndim_ntrain_mat.n_rows)),
                              "OptzOptions::hp_kern_extra_fixed_vec",
                              caller),
                      caller)),
              ln_hp_unit_vec_(calc_ln_hp_unit_vec(hp_optz_layout_, x_spread_vec_)),
              hp_prior_by_block_(to_hp_prior_by_block(optz_opts)),
              has_hp_prior_(has_read_hp_prior(hp_optz_layout_, hp_prior_by_block_)),
              // Only SLSQP asks for a gradient where it just evaluated the value; CCSAQ asks for both at once.
              keeps_value_only_factorization_(optz_opts.numerical_optz_algorithm == NumericalOptzAlgorithm::Sqp),
              Buffer_mat_(
                      static_cast<arma::uword>(calc_n_row(
                              mll_train_inputs_.n_train, mll_train_inputs_.n_dim, mll_train_inputs_.has_f_grad)),
                      static_cast<arma::uword>(calc_n_row(
                              mll_train_inputs_.n_train, mll_train_inputs_.n_dim, mll_train_inputs_.has_f_grad)),
                      arma::fill::none) {}

    const HpOptzLayout& hp_optz_layout() const { return hp_optz_layout_; }

    // The options every evaluation runs with.
    const ModelOptions& model_options() const { return model_options_; }

    const MllTrainInputs& mll_train_inputs() const { return mll_train_inputs_; }
    // The spread hp_gamma is searched relative to, empty for the inputs' units (OptzOptions::x_spread_method).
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

        ObjectiveEval objective_eval;
        objective_eval.hp_val_struct = to_hp_val(hp_optz_layout_, hp_optz_vec);
        if (hp_optz_layout_.is_hp_sig2_k_fixed) objective_eval.hp_val_struct.hp_sig2_k = hp_sig2_k_fixed_;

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
        // After the evaluation, which reads no closed-form hyperparameter.
        fill_closed_form_hp_inplace(objective_eval.mll_result, objective_eval.hp_val_struct);

        // Chain rule into log space: d(-MLL)/d(ln hp) = -hp * dMLL/d(hp). MllHpGrad has HpVal's blocks, so
        // the layout packs it the same way, dropping a fixed component's entry.
        if (eval_grad) {
            const MllHpGrad& mll_hp_grad_struct = objective_eval.mll_result.mll_hp_grad_struct;
            objective_eval.grad_vec = -hp_optz_vec
                    % to_hp_optz_vec_from_blocks(
                            hp_optz_layout_,
                            mll_hp_grad_struct.d_mll_d_hp_gamma_vec,
                            mll_hp_grad_struct.d_mll_d_hp_kern_extra_vec,
                            mll_hp_grad_struct.d_mll_d_hp_sig2_k,
                            mll_hp_grad_struct.d_mll_d_hp_sig2_f_val,
                            mll_hp_grad_struct.d_mll_d_hp_sig2_f_grad);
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
    const kernel::KernelBase& kern_fun_;
    // The counts and has_f_grad, the kernel's center and the mean model basis at the training points, fixed through a
    // fit.
    const MllTrainInputs mll_train_inputs_;
    // The spread s_d of the inputs hp_gamma is searched relative to, empty for none; declared after
    // mll_train_inputs_, whose center it reads.
    const arma::vec x_spread_vec_;
    const TrainingData& train_data_;
    const ModelOptions model_options_;
    // OptzOptions::hp_sig2_k_fixed, read only where the layout says hp_sig2_k is fixed.
    const double hp_sig2_k_fixed_;
    const HpOptzLayout hp_optz_layout_;
    // ln(s_d) at each searched hp_gamma component, 0 elsewhere; empty without a spread. After the layout.
    const arma::vec ln_hp_unit_vec_;
    const HpPriorByBlock hp_prior_by_block_;
    const bool has_hp_prior_;  // declared after the two members it is built from
    // Whether a value-only evaluation keeps the gradient's extras, so its factorization can serve a gradient after it.
    const bool keeps_value_only_factorization_;

    // The (n_train, n_train) buffer every evaluation's factor is built in, and the last value-only evaluation's
    // factorization, which views it, with its point. Null when none is kept.
    mutable arma::mat Buffer_mat_;
    mutable std::unique_ptr<MllFactorization> mll_factorization_ptr_;
    mutable arma::vec kept_ln_hp_optz_vec_;
};

}  // namespace detail
}  // namespace gpflash
