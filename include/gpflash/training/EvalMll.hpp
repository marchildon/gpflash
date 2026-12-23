/**
 * EvalMll.hpp -- the marginal log-likelihood, for any kernel implementing kernel::KernelBase.
 *
 * O(n_row^3) in a single (n_row, n_row) buffer, which arrives from assembly holding K_corr and is then
 * overwritten in place by every later stage. Its lower triangle and diagonal carry that chain while, when the MLL
 * gradient follows, its strict upper holds the kernel's factors -- written once by assembly, read once by the MLL
 * gradient, untouched between:
 *
 *   lower with diag memory: IN: K_corr, OUT: K_corr + eta I where hp_sig2_k is in closed form, Sigma_corr
 *                           otherwise, then its Cholesky factor, then Sigma^-1
 *
 * The inverse is the GpFlash paper's recursive one, not the vendor DPOTRI.
 *
 * Two stages, a factorization and a gradient on it, each serving both cases ("The two cases" below), built from
 * the shared steps here and in EvalMllGrad.hpp. Validation and every checked entry point are EvalMllDispatch.hpp's,
 * including the public one: gpflash::MllResult mll_result = gpflash::eval_mll(train_data, hp_val_struct, model_opts,
 * return_mll_grad);
 */
#pragma once

#include <algorithm>
#include <armadillo>
#include <cmath>
#include <string>
#include <utility>  // std::move

#include "gpflash/assembly/CholTerms.hpp"                   // CholTerms, calc_chol_terms
#include "gpflash/assembly/KernelAssembly.hpp"              // KernelAssembly, build_kern_assembly
#include "gpflash/assembly/SigmaGrad.hpp"                   // calc_trace_psi_sigma
#include "gpflash/assembly/SigmaMatrix.hpp"                 // build_sigma_corr_inplace, scale_lower_with_diag_inplace
#include "gpflash/core/Errors.hpp"                          // ErrorNumericalFailure, is_finite_val, POSITIVE_MIN
#include "gpflash/core/Platform.hpp"                        // GPFLASH_CHECK
#include "gpflash/inputs/HpVal.hpp"                         // HpVal
#include "gpflash/inputs/ModelOptions.hpp"                  // ModelOptions
#include "gpflash/inputs/TrainingData.hpp"                  // TrainingData, calc_noise_var_vec
#include "gpflash/kernels/HpGradInputs.hpp"                 // make_hp_grad_inputs
#include "gpflash/kernels/KernelBase.hpp"                   // kernel::KernelBase
#include "gpflash/linear_algebra/Cholesky.hpp"              // solve_chol_transpose_vec_inplace
#include "gpflash/linear_algebra/RecursiveInv.hpp"          // recursive_dpotri_lower
#include "gpflash/preconditioning/ConditionedCholesky.hpp"  // the nugget and the conditioned factorization
#include "gpflash/preconditioning/EtaTerms.hpp"             // EtaTerms
#include "gpflash/training/EvalMllGrad.hpp"                 // calc_mll_hp_grad
#include "gpflash/training/EvalVariances.hpp"               // EvalVariances, is_hp_sig2_k_closed_form
#include "gpflash/training/MllResult.hpp"                   // MllResult
#include "gpflash/training/MllTrainInputs.hpp"              // MllTrainInputs
#include "gpflash/training/StageTiming.hpp"                 // GPFLASH_STAGE_BEGIN, GPFLASH_STAGE_MARK

namespace gpflash {
namespace detail {

// ── The two cases ────────────────────────────────────────────────────────────
// They differ in whether hp_sig2_k is solved in closed form, which leaves it outside the matrix:
//
//   noise-free  V == 0:  Sigma = hp_sig2_k (K + eta W)
//   noisy       V != 0:  Sigma = hp_sig2_k (K + eta W) + V
//
// with W = diag(K), plus V / hp_sig2_k where the noise is preconditioned with K (calc_kern_diag_noise_vec), as it
// always is for a gradient-enhanced model: Sigma = hp_sig2_k (K + eta diag(K)) + (1 + eta) V. V is diagonal, one noise
// variance per row (calc_noise_var_vec): sig2_f_val, or the point's entry of TrainingData::sig2_f_val_vec, on a value
// row, and sig2_f_grad on a derivative row. Every matrix order and data length below is n_row, the rows of Sigma:
// n_train for a gradient-free model, and one more per derivative for a gradient-enhanced one.
//
// Noise-free: the factor is L_K_nugget, the MLL solves hp_sig2_k in closed form, and the MLL gradient's inputs need
// a rescale into absolute coordinates. Noisy, or noise-free with hp_sig2_k fixed: the factor is L_Sigma, hp_sig2_k is
// the caller's, nothing rescales.

// ── The likelihood, read off the Cholesky factor ─────────────────────────────

// The hp_sig2_k that maximizes the MLL, for L_K_nugget, which leaves it outside the matrix. One division on a
// norm calc_chol_terms already took.
inline double calc_closed_form_hp_sig2_k(const CholTerms& chol_terms, const int n_row) {
    const double hp_sig2_k = chol_terms.lin_sol_L_residual_sq_norm / n_row;
    if (!is_finite_val(hp_sig2_k))
        throw ErrorNumericalFailure(
                "gpflash::eval_mll: the closed-form signal variance is not finite (hp_sig2_k = "
                + to_val_string(hp_sig2_k) + "), so the triangular solves failed at these inputs.");
    return std::max(hp_sig2_k, POSITIVE_MIN);
}

// Off L_Sigma: every variance is inside the matrix, so the determinant and the quadratic form stand as read,
// and hp_sig2_k is not read again here.
inline double calc_mll_from_L_Sigma(const CholTerms& chol_terms, const int n_row) {
    return -0.5 * (chol_terms.lin_sol_L_residual_sq_norm + chol_terms.ln_det) - n_row * arma::datum::log_sqrt2pi;
}

// Off L_K_nugget: Sigma = hp_sig2_k (K + eta W), so ln|Sigma| = ln|K + eta W| + n_row ln(hp_sig2_k).
inline double calc_ln_det_sigma_from_L_K_nugget(const CholTerms& chol_terms, const double hp_sig2_k, const int n_row) {
    return chol_terms.ln_det + n_row * std::log(hp_sig2_k);
}

// Off L_K_nugget, at the hp_sig2_k above: hp_sig2_k was outside the matrix, so substituting it makes the
// quadratic form exactly n_row.
inline double calc_mll_from_L_K_nugget(const double ln_det_sigma, const int n_row) {
    return -0.5 * (n_row + ln_det_sigma) - n_row * arma::datum::log_sqrt2pi;
}

// ── The evaluation, in two stages ────────────────────────────────────────────
// build_mll_factorization assembles, factorizes and reads the MLL off the factor; add_mll_hp_grad_inplace forms
// Sigma^-1 on that factor and the MLL gradient from it. Both cases share both stages and differ in three places: the
// matrix factorized, how the MLL is read off its factor, and the gradient inputs' rescale to absolute coordinates.
// A caller that may want the gradient later, at the same hyperparameters, keeps the factorization in between
// (MllOptzObjective), so the gradient costs no second factorization.

// What an evaluation holds after its factorization: the MLL, and, with has_grad_data, what its gradient reads.
struct MllFactorization {
    MllResult mll_result;  // every field but mll_hp_grad_struct, which add_mll_hp_grad_inplace fills
    // Buffer_mat holds the factor in its lower triangle: L_K_nugget = chol(Sigma / hp_sig2_k) where hp_sig2_k is in
    // closed form, L_Sigma otherwise. With has_grad_data, its strict upper holds c^(rdot).
    KernelAssembly kern_assembly;
    CholTerms chol_terms;
    arma::vec noise_var_vec;  // diag(V)
    bool has_noise_in_K_corr = false;
    double hp_sig2_k = 0.0;  // closed-form or supplied, whichever the evaluation used
    // Assembled with the extras only the gradient reads (build_kern_assembly's eval_grad), and the factor not yet
    // consumed, so add_mll_hp_grad_inplace may run.
    bool has_grad_data = false;
};

// The MLL at these inputs, and with keep_grad_data what its gradient reads. buffer_ptr, if set, is at least
// n_row * n_row doubles the factor is built in rather than a buffer of its own; the result views it.
inline MllFactorization build_mll_factorization(
        const kernel::KernelBase& kern_fun,
        const MllTrainInputs& mll_train_inputs,
        const TrainingData& train_data,
        const HpVal& hp_val_struct,
        const EvalVariances& eval_variances,
        const ModelOptions& model_opts,
        const bool keep_grad_data,
        double* const buffer_ptr = nullptr) {
    const ScopedThreadLimit thread_limit(calc_n_thread_train(mll_train_inputs.kern_mat_row_layout.n_row()));
    GPFLASH_STAGE_BEGIN();
    MllFactorization mll_factorization;
    const bool is_closed_form = is_hp_sig2_k_closed_form(train_data, eval_variances);
    // One noise variance per row of Sigma, zero where hp_sig2_k is in closed form, which needs noise-free data, so
    // K_corr then holds no noise.
    mll_factorization.noise_var_vec =
            calc_noise_var_vec(train_data, eval_variances.sig2_f_val, eval_variances.sig2_f_grad);
    const arma::vec kern_diag_noise_vec = calc_model_kern_diag_noise_vec(
            kern_fun,
            model_opts.symmetry_spec,
            mll_train_inputs.kern_mat_row_layout.has_f_grad(),
            mll_factorization.noise_var_vec,
            eval_variances.hp_sig2_k);
    mll_factorization.has_noise_in_K_corr = !kern_diag_noise_vec.is_empty();
    mll_factorization.kern_assembly = build_kern_assembly(
            kern_fun,
            train_data.X_ndim_ntrain_mat,
            mll_train_inputs.x_center_vec,
            hp_val_struct.hp_gamma_vec,
            hp_val_struct.hp_kern_extra_vec,
            model_opts.symmetry_spec,
            model_opts.cond_max,
            model_opts.kmat_eig_max_ub_method,
            /*n_post_cond_obs_max=*/0,
            mll_train_inputs.kern_mat_row_layout,
            keep_grad_data,
            kern_diag_noise_vec,
            buffer_ptr);
    KernelAssembly& kern_assembly = mll_factorization.kern_assembly;
    // Training never reads the scaled points again; only a posterior build does. Freed here so they do not sit
    // beside the MLL gradient's own copy of X.
    kern_assembly.Ydot_nfeature_ntrain_mat.reset();
    GPFLASH_STAGE_MARK(kern_assembly_s);

    // Buffer_mat memory: IN K_corr, OUT the factor of K_corr + eta I where hp_sig2_k is in closed form, outside the
    // matrix, or of Sigma_corr otherwise.
    const EtaTerms& kmat_eta_terms = kern_assembly.kmat_eta_terms;
    if (is_closed_form)
        add_nugget_to_diag_inplace(kern_assembly.Buffer_mat, kmat_eta_terms.eta);
    else
        build_sigma_corr_inplace(
                kern_assembly.Buffer_mat,
                kmat_eta_terms.eta,
                mll_factorization.noise_var_vec,
                eval_variances.hp_sig2_k,
                mll_factorization.has_noise_in_K_corr);
    factorize_M_precon_to_L_M_inplace(kern_assembly.Buffer_mat, kmat_eta_terms.precon_scales, "eval_mll/dpotrf");
    GPFLASH_STAGE_MARK(chol_s);

    mll_factorization.chol_terms = calc_chol_terms(
            kern_assembly.Buffer_mat,
            mll_train_inputs.f_data_train_vec,
            mll_train_inputs.Basis_nrow_nbasis_mat,
            model_opts.cond_max,
            model_opts.mean_model_eig_max_ub_method);
    const CholTerms& chol_terms = mll_factorization.chol_terms;
    const int n_row = static_cast<int>(mll_train_inputs.f_data_train_vec.n_elem);
    GPFLASH_STAGE_MARK(lin_sol_s);

    MllResult& mll_result = mll_factorization.mll_result;
    if (is_closed_form) {
        // Off L_K_nugget: hp_sig2_k is solved here and reported back.
        mll_factorization.hp_sig2_k = calc_closed_form_hp_sig2_k(chol_terms, n_row);
        mll_result.ln_det_sigma = calc_ln_det_sigma_from_L_K_nugget(chol_terms, mll_factorization.hp_sig2_k, n_row);
        mll_result.mll = calc_mll_from_L_K_nugget(mll_result.ln_det_sigma, n_row);
        mll_result.hp_sig2_k_from_closed_form = true;
        mll_result.hp_sig2_k = mll_factorization.hp_sig2_k;
    } else {
        // Off L_Sigma: every variance is inside the matrix, and hp_sig2_k is the caller's, not reported back.
        mll_factorization.hp_sig2_k = eval_variances.hp_sig2_k;
        mll_result.mll = calc_mll_from_L_Sigma(chol_terms, n_row);
        mll_result.ln_det_sigma = chol_terms.ln_det;
    }
    mll_result.hp_beta_vec = chol_terms.hp_beta_vec;
    mll_result.kmat_eta = kmat_eta_terms.eta;
    mll_result.mean_model_eta = chol_terms.mean_model_eta;
    mll_factorization.has_grad_data = keep_grad_data;
    check_mll_finite(mll_result, "eval_mll");
    GPFLASH_CHECK(check_mll_result(mll_result, "build_mll_factorization"));

    return mll_factorization;
}

// The MLL gradient, into mll_factorization.mll_result.mll_hp_grad_struct. Needs has_grad_data, and consumes it: the
// factor is overwritten with Sigma^-1, so has_grad_data ends false. mll_train_inputs, train_data, hp_val_struct and
// model_opts are the ones the factorization was built from.
inline void add_mll_hp_grad_inplace(
        const kernel::KernelBase& kern_fun,
        const MllTrainInputs& mll_train_inputs,
        const TrainingData& train_data,
        const HpVal& hp_val_struct,
        const ModelOptions& model_opts,
        MllFactorization& mll_factorization) {
    if (!mll_factorization.has_grad_data)
        throw ErrorInvalidInput(
                "gpflash::add_mll_hp_grad_inplace: the factorization kept no gradient data, or a gradient already "
                "consumed it.");
    const ScopedThreadLimit thread_limit(calc_n_thread_train(mll_train_inputs.kern_mat_row_layout.n_row()));
    // The clock restarts here, as a kept factorization may have waited between the two stages.
    GPFLASH_STAGE_BEGIN();
    KernelAssembly& kern_assembly = mll_factorization.kern_assembly;
    const CholTerms& chol_terms = mll_factorization.chol_terms;
    const bool is_closed_form = mll_factorization.mll_result.hp_sig2_k_from_closed_form;
    const double hp_sig2_k = mll_factorization.hp_sig2_k;
    const int n_row = static_cast<int>(mll_train_inputs.f_data_train_vec.n_elem);

    // lin_sol_sigma_residual_vec memory: IN the half solve calc_chol_terms left behind, OUT Sigma^-1 residual. Named
    // for the OUT state, as Sigma_inv_mat_lower is.
    arma::vec lin_sol_sigma_residual_vec = chol_terms.lin_sol_L_residual_vec;
    solve_chol_transpose_vec_inplace(kern_assembly.Buffer_mat, lin_sol_sigma_residual_vec);
    // Last read of the factor was the transpose solve above; dpotri overwrites it, so no read of it may follow.
    recursive_dpotri_lower(kern_assembly.Buffer_mat.memptr(), n_row);
    mll_factorization.has_grad_data = false;

    // Final contents, so this name cannot go stale. Lower only: the strict upper holds the kernel's factors.
    arma::mat& Sigma_inv_mat_lower = kern_assembly.Buffer_mat;

    double trace_psi_sigma = 0.0;
    if (is_closed_form) {
        // Both came off L_K_nugget, so both are short the hp_sig2_k it left outside the matrix. <Psi, Sigma> is
        // exactly zero: the closed-form hp_sig2_k makes r^T Sigma^-1 r = n_row.
        lin_sol_sigma_residual_vec /= hp_sig2_k;
        scale_lower_with_diag_inplace(Sigma_inv_mat_lower, 1.0 / hp_sig2_k);
    } else {
        trace_psi_sigma = calc_trace_psi_sigma(chol_terms.lin_sol_L_residual_sq_norm, n_row);
    }
    const kernel::HpGradInputs hp_grad_inputs = kernel::make_hp_grad_inputs(
            train_data.X_ndim_ntrain_mat,
            kern_assembly.Y_nfeature_ntrain_mat,
            hp_val_struct.hp_gamma_vec,
            hp_val_struct.hp_kern_extra_vec,
            mll_train_inputs.kern_mat_row_layout);
    mll_factorization.mll_result.mll_hp_grad_struct = calc_mll_hp_grad(
            kern_fun,
            hp_grad_inputs,
            kern_assembly.kmat_eta_terms,
            lin_sol_sigma_residual_vec,
            Sigma_inv_mat_lower,
            trace_psi_sigma,
            mll_factorization.noise_var_vec,
            mll_factorization.has_noise_in_K_corr,
            hp_sig2_k,
            model_opts.symmetry_spec,
            kern_assembly.kern_common_mirror_packed_vec);
    check_mll_finite(mll_factorization.mll_result, "eval_mll");
    GPFLASH_CHECK(check_mll_result(mll_factorization.mll_result, "add_mll_hp_grad_inplace"));
}

// Checks nothing: the caller guarantees every input. EvalMllDispatch.hpp's eval_mll is the same evaluation
// with the checks, and is what every caller outside optimization/ should use.
//
// mll_train_inputs is build_mll_train_inputs' for this training data and model_opts: fixed through a fit.
inline MllResult eval_mll_inputs_unchecked(
        const kernel::KernelBase& kern_fun,
        const MllTrainInputs& mll_train_inputs,
        const TrainingData& train_data,
        const HpVal& hp_val_struct,
        const EvalVariances& eval_variances,
        const ModelOptions& model_opts,
        const bool eval_grad) {
    MllFactorization mll_factorization = build_mll_factorization(
            kern_fun,
            mll_train_inputs,
            train_data,
            hp_val_struct,
            eval_variances,
            model_opts,
            /*keep_grad_data=*/eval_grad);
    if (eval_grad)
        add_mll_hp_grad_inplace(kern_fun, mll_train_inputs, train_data, hp_val_struct, model_opts, mll_factorization);

    return std::move(mll_factorization.mll_result);
}

}  // namespace detail
}  // namespace gpflash
