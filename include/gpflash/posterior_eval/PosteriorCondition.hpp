/**
 * PosteriorCondition.hpp -- condition a posterior on more observations at its hyperparameters by extending its
 * Cholesky factor.
 *
 * For m observations at X_new with values f_new and noise variances v_new, and the posterior's n_row rows,
 *
 *     Sigma_nm = sigma_k^2 K(X_train, X_new)
 *     Sigma_mm = sigma_k^2 K(X_new, X_new) + D,   D_i = eta (sigma_k^2 k(x_i, x_i) + [P] v_i) + v_i
 *
 * so each new row has a training row's diagonal: the nugget eta, which also scales the noise where it was
 * preconditioned with K ([P], PosteriorPrecompute::has_noise_in_K_corr). The factor gains B = L^-1 Sigma_nm and
 * C = chol(Sigma_mm - B^T B), O(n_row^2 m), in the rows the build reserved or in a larger copy.
 *
 * The mean model weights beta stay the build's, so only the GP part is updated: L^-1 r gains
 * C^-1 (r_new - B^T L^-1 r), r_new = f_new - Basis_new beta, and Sigma^-1 r is solved again, O(n_row^2). The mean
 * model variance (PosteriorOptions::include_mean_model_var) assumes estimated weights, so a conditioned posterior
 * refuses it.
 *
 * Up to PosteriorBuildOptions::n_post_cond_obs_max observations since the build, the nugget keeps kappa <= cond_max
 * when the noise is preconditioned with K ([P]) or each observation has the training's one noise variance; otherwise,
 * or past that count, the factor is still exact but kappa is not bounded.
 *
 * An observation is a value alone, also on a gradient-enhanced posterior: its row comes after every row of Sigma, as a
 * point without derivatives (KernMatRowLayout.hpp), and Sigma_nm covers the derivative rows. Observations with
 * derivatives, which would have to come before those points, are refused.
 */
#pragma once

#include <armadillo>
#include <cmath>   // std::sqrt
#include <memory>  // std::shared_ptr
#include <string>
#include <utility>  // std::move
#include <vector>

#include "gpflash/assembly/SumKernelMatrix.hpp"             // find_sum_point_on_mirror_plane
#include "gpflash/core/Errors.hpp"                          // ErrorInvalidInput, the checks
#include "gpflash/core/ThreadLimit.hpp"                     // ScopedThreadLimit, calc_n_thread_post_var
#include "gpflash/inputs/HpVal.hpp"                         // calc_hp_kern_extra_ptr
#include "gpflash/inputs/TrainingData.hpp"                  // TrainingData and its checks, has_f_grad_train
#include "gpflash/kernels/KernelBase.hpp"                   // kernel::KernelBase
#include "gpflash/linear_algebra/Cholesky.hpp"              // factorize_chol_inplace, the dense solves on C
#include "gpflash/linear_algebra/ReservedCholFactor.hpp"    // ReservedCholFactor and its solves
#include "gpflash/posterior_cache/PosteriorModelInfo.hpp"   // PosteriorModelInfo
#include "gpflash/posterior_cache/PosteriorPrecompute.hpp"  // PosteriorPrecompute, build_mean_post_operands
#include "gpflash/posterior_eval/PosteriorEval.hpp"         // calc_kern_diag_post_val_vec, calc_scaled_post_points_mat
#include "gpflash/posterior_eval/PosteriorQuery.hpp"        // check_post_points, the cross-covariances

namespace gpflash {
namespace detail {

// The observations' noise variances (n_obs), under the training data's rules but known, never estimated: a conditioning
// fits no hyperparameter.
inline arma::vec calc_obs_noise_var_vec(const TrainingData& obs_data, const arma::uword n_obs, const char* caller) {
    check_sig2_f_val(obs_data, "obs_data.sig2_f_val", caller);
    if (obs_data.sig2_f_val.is_estimated())
        throw ErrorInvalidInput(
                error_prefix(caller, "obs_data.sig2_f_val")
                + " asks for an estimated noise, but conditioning fits nothing: give the variance, such as the "
                  "HpVal::hp_sig2_f_val of the fit.");
    if (obs_data.sig2_f_val.has_sig2_vec()) return obs_data.sig2_f_val.sig2_vec();
    return arma::vec(obs_data.sig2_f_val.sig2() * arma::ones<arma::vec>(n_obs));
}

// D (n_obs), what conditioning adds to each observation's diagonal (see the file header).
inline arma::vec calc_obs_nugget_noise_vec(
        const PosteriorPrecompute& post_precompute,
        const double kmat_eta,
        const arma::vec& kern_diag_obs_vec,
        const arma::vec& noise_var_vec) {
    arma::vec nugget_vec = post_precompute.hp_sig2_k * kern_diag_obs_vec;
    if (post_precompute.has_noise_in_K_corr) nugget_vec += noise_var_vec;
    return kmat_eta * nugget_vec + noise_var_vec;
}

// Refuses a posterior whose kernel nugget was not recorded: eta > 0 for n_train > 1, so 0 there means a cache file of
// format 1.0, and new rows would get no nugget.
inline void check_kmat_eta_recorded(
        const PosteriorPrecompute& post_precompute,
        const cache::PosteriorModelInfo& post_model_info,
        const char* caller) {
    if (post_precompute.kern_mat_row_layout.n_train > 1 && !(post_model_info.kmat_eta > 0.0))
        throw ErrorInvalidInput(
                error_prefix(caller, "the posterior")
                + " has no recorded kernel nugget, as a posterior loaded from a cache file of format 1.0 has, so new "
                  "rows would get none. Build it again, or load a file saved by this version.");
}

// Refuses observations where an odd symmetry model is zero by construction, by the test the build applies to its
// training points (find_point_on_mirror_plane).
inline void check_obs_off_mirror_plane(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::mat& X_ndim_nobs_mat,
        const char* caller) {
    if (!post_precompute.symmetry_spec.is_odd_symmetry()) return;
    arma::vec ydot_obs_sq_norm_vec;
    const arma::mat Ydot_nfeature_nobs_mat =
            calc_scaled_post_points_mat(kern_fun, post_precompute, X_ndim_nobs_mat, ydot_obs_sq_norm_vec);
    const KernMatRowLayout obs_layout = make_kern_mat_row_layout(X_ndim_nobs_mat, /*has_f_grad=*/false);
    arma::sword i_obs = -1;
    if (post_precompute.bound_sum_ptr)
        i_obs = find_sum_point_on_mirror_plane(
                obs_layout,
                calc_kern_diag_post_val_vec(kern_fun, post_precompute, Ydot_nfeature_nobs_mat, ydot_obs_sq_norm_vec),
                calc_kern_base_diag_post_val_vec(
                        kern_fun, post_precompute, Ydot_nfeature_nobs_mat, ydot_obs_sq_norm_vec));
    else
        i_obs = find_point_on_mirror_plane(
                kern_fun,
                Ydot_nfeature_nobs_mat,
                ydot_obs_sq_norm_vec,
                post_precompute.symmetry_spec,
                obs_layout,
                calc_hp_kern_extra_ptr(post_precompute.hp_kern_extra_vec));
    if (i_obs >= 0)
        throw ErrorInvalidInput(
                error_prefix(caller, "obs_data.X_ndim_ntrain_mat") + " has observation " + std::to_string(i_obs)
                + " on the mirror plane of an odd symmetry model, where the model is zero by construction. Drop the "
                  "observation.");
}

// D from the observations' points, for a caller that conditions the joint posterior itself.
inline arma::vec calc_obs_nugget_noise_vec(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const cache::PosteriorModelInfo& post_model_info,
        const arma::mat& X_ndim_nobs_mat,
        const arma::vec& noise_var_vec) {
    const char* caller = "GpPosterior::calc_obs_nugget_noise_vec";
    check_kmat_eta_recorded(post_precompute, post_model_info, caller);
    check_post_points(X_ndim_nobs_mat, post_precompute, /*check_finite=*/true, "X_ndim_nobs_mat", caller);
    check_vec_len(noise_var_vec, X_ndim_nobs_mat.n_cols, "noise_var_vec", caller);
    check_all_non_negative_vals(noise_var_vec, "noise_var_vec", caller);
    arma::vec ydot_obs_sq_norm_vec;
    const arma::mat Ydot_nfeature_nobs_mat =
            calc_scaled_post_points_mat(kern_fun, post_precompute, X_ndim_nobs_mat, ydot_obs_sq_norm_vec);
    const arma::vec kern_diag_obs_vec =
            calc_kern_diag_post_val_vec(kern_fun, post_precompute, Ydot_nfeature_nobs_mat, ydot_obs_sq_norm_vec);
    return calc_obs_nugget_noise_vec(post_precompute, post_model_info.kmat_eta, kern_diag_obs_vec, noise_var_vec);
}

// Refuses what conditioning cannot take, before any work; returns the observations' noise variances.
inline arma::vec check_conditioning_inputs(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const cache::PosteriorModelInfo& post_model_info,
        const TrainingData& obs_data,
        const char* caller) {
    check_has_variance_data(post_precompute, caller, "Build it again, or load a file saved with its variance data.");
    check_kmat_eta_recorded(post_precompute, post_model_info, caller);
    if (has_f_grad_train(obs_data))
        throw ErrorInvalidInput(
                error_prefix(caller, "obs_data.f_grad_train_nder_ntrainwder_mat")
                + " is set, but conditioning takes values alone. Leave the gradients out, or build the posterior again "
                  "from the enlarged data.");
    check_f_grad_train_fields(obs_data, caller);  // nor what describes gradients: their noise and counts

    const arma::uword n_obs = obs_data.X_ndim_ntrain_mat.n_cols;
    check_positive_count(static_cast<int>(n_obs), "obs_data.X_ndim_ntrain_mat's columns", caller);
    check_post_points(
            obs_data.X_ndim_ntrain_mat, post_precompute, /*check_finite=*/true, "obs_data.X_ndim_ntrain_mat", caller);
    check_vec_len(obs_data.f_val_train_vec, n_obs, "obs_data.f_val_train_vec", caller);
    check_all_finite_vals(obs_data.f_val_train_vec, "obs_data.f_val_train_vec", caller);
    check_obs_off_mirror_plane(kern_fun, post_precompute, obs_data.X_ndim_ntrain_mat, caller);
    return calc_obs_noise_var_vec(obs_data, n_obs, caller);
}

// Conditions post_precompute, and the noise record in post_model_info, on obs_data in place. Every step that can fail
// runs before either changes, so a refusal or failed factorization leaves both as they were. The record's mll and
// input_hash stay the build's.
inline void condition_precompute_inplace(
        const kernel::KernelBase& kern_fun,
        PosteriorPrecompute& post_precompute,
        cache::PosteriorModelInfo& post_model_info,
        const TrainingData& obs_data) {
    const char* caller = "GpPosterior::condition_on_observations";
    const arma::vec noise_var_vec =
            check_conditioning_inputs(kern_fun, post_precompute, post_model_info, obs_data, caller);
    const arma::mat& X_new_ndim_nobs_mat = obs_data.X_ndim_ntrain_mat;
    const arma::uword n_obs = X_new_ndim_nobs_mat.n_cols;

    const arma::uword n_row = static_cast<arma::uword>(post_precompute.kern_mat_row_layout.n_row());
    const ScopedThreadLimit thread_limit(calc_n_thread_post_var(static_cast<std::ptrdiff_t>((n_row + n_obs) * n_obs)));

    ReservedCholFactor& L_factor = post_precompute.L_Sigma_factor;  // read until the commit below
    const double hp_sig2_k = post_precompute.hp_sig2_k;
    const double kmat_eta = post_model_info.kmat_eta;

    // 1. B = L^-1 Sigma_nm.
    PostCrossCovBatch post_cross_cov =
            build_post_cross_cov_batch(kern_fun, post_precompute, X_new_ndim_nobs_mat, /*keep_cross_factors=*/false);
    arma::mat B_nrow_nobs_mat = std::move(post_cross_cov.K_nrow_npost_mat);
    solve_chol_forward_mat_inplace(L_factor, B_nrow_nobs_mat);
    B_nrow_nobs_mat *= hp_sig2_k;

    // 2. C = chol(Sigma_mm - B^T B).
    const arma::mat& Ydot_nfeature_nobs_mat = post_cross_cov.Ydot_nfeature_npost_mat;
    const arma::vec& ydot_obs_sq_norm_vec = post_cross_cov.ydot_post_sq_norm_vec;
    arma::mat K_nobs_nobs_mat = calc_prior_block_mat(
            kern_fun,
            post_precompute,
            Ydot_nfeature_nobs_mat,
            ydot_obs_sq_norm_vec,
            Ydot_nfeature_nobs_mat,
            ydot_obs_sq_norm_vec,
            /*kern_common_rdot_na_nc_mat_out=*/nullptr,
            /*kern_common_rdot_mirror_na_nc_mat_out=*/nullptr);
    const arma::vec kern_diag_obs_vec =
            calc_kern_diag_post_val_vec(kern_fun, post_precompute, Ydot_nfeature_nobs_mat, ydot_obs_sq_norm_vec);
    K_nobs_nobs_mat.diag() = kern_diag_obs_vec;

    arma::mat C_nobs_nobs_mat = hp_sig2_k * K_nobs_nobs_mat - B_nrow_nobs_mat.t() * B_nrow_nobs_mat;
    C_nobs_nobs_mat.diag() += calc_obs_nugget_noise_vec(post_precompute, kmat_eta, kern_diag_obs_vec, noise_var_vec);
    // dpotrf leaves the strict upper triangle as it was; no reader of a factor looks at it.
    factorize_chol_inplace(C_nobs_nobs_mat, "GpPosterior::condition_on_observations/dpotrf");

    // 3. The extended half solve [L^-1 r; C^-1 (r_new - B^T L^-1 r)]. A posterior loaded from a file does not store
    // L^-1 r, so it is formed as L^T Sigma^-1 r.
    arma::vec lin_sol_L_residual_vec(n_row + n_obs);
    if (post_precompute.lin_sol_L_residual_vec.n_elem == n_row)
        lin_sol_L_residual_vec.head(n_row) = post_precompute.lin_sol_L_residual_vec;
    else
        lin_sol_L_residual_vec.head(n_row) =
                calc_chol_transpose_prod_vec(L_factor, post_precompute.lin_sol_sigma_residual_vec);
    arma::vec lin_sol_L_residual_new_vec(
            lin_sol_L_residual_vec.memptr() + n_row, n_obs, /*copy_aux_mem=*/false, /*strict=*/true);
    lin_sol_L_residual_new_vec = obs_data.f_val_train_vec
            - post_precompute.mean_model.calc_prior_mean_val_vec(X_new_ndim_nobs_mat, post_precompute.hp_beta_vec)
            - B_nrow_nobs_mat.t() * lin_sol_L_residual_vec.head(n_row);
    solve_chol_forward_vec_inplace(C_nobs_nobs_mat, lin_sol_L_residual_new_vec);

    // 4. Every new field, formed before any is changed. A failed reserve keeps the factor; the new rows lie past its
    // n_row, unread until the commit.
    L_factor.reserve(n_row + n_obs);
    L_factor.buffer_mat.submat(n_row, 0, n_row + n_obs - 1, n_row - 1) = B_nrow_nobs_mat.t();
    L_factor.buffer_mat.submat(n_row, n_row, n_row + n_obs - 1, n_row + n_obs - 1) = C_nobs_nobs_mat;
    // Sigma^-1 r through the extended factor, of order n_row + n_obs.
    arma::vec lin_sol_sigma_residual_vec = lin_sol_L_residual_vec;
    solve_chol_blas_in_buffer_inplace(
            L_factor.buffer_mat.memptr(),
            static_cast<int>(n_row + n_obs),
            static_cast<int>(L_factor.n_capacity()),
            lin_sol_sigma_residual_vec.memptr(),
            1,
            'T');
    arma::mat Ydot_nfeature_ntrain_mat =
            arma::join_horiz(post_precompute.Ydot_nfeature_ntrain_mat, Ydot_nfeature_nobs_mat);
    arma::vec ydot_train_sq_norm_vec = arma::join_cols(post_precompute.ydot_train_sq_norm_vec, ydot_obs_sq_norm_vec);
    // The fields fill_derived_fields sets.
    KernMatRowLayout kern_mat_row_layout = post_precompute.kern_mat_row_layout;
    kern_mat_row_layout.n_train += static_cast<int>(n_obs);
    arma::mat Ydot_ntrain_nfeature_mat;
    MeanPostOperands mean_post_operands;
    std::shared_ptr<const kernel::BoundSumOfProducts> bound_sum_ptr;
    std::vector<SumFactorMeanOperands> sum_factor_mean_operands_vec;
    if (const kernel::KernelSumOfProducts* kern_sum = kern_fun.sum_of_products()) {
        bound_sum_ptr = std::make_shared<const kernel::BoundSumOfProducts>(
                bind_post_sum_of_products(*kern_sum, post_precompute, Ydot_nfeature_ntrain_mat, kern_mat_row_layout));
        sum_factor_mean_operands_vec = build_sum_factor_mean_operands_vec(*bound_sum_ptr, lin_sol_sigma_residual_vec);
    } else {
        Ydot_ntrain_nfeature_mat = Ydot_nfeature_ntrain_mat.t();
        if (post_precompute.kern_mat_row_layout.has_f_grad())
            mean_post_operands = build_mean_post_operands(
                    kern_fun,
                    kern_mat_row_layout,
                    Ydot_ntrain_nfeature_mat,
                    post_precompute.hp_gamma_vec,
                    lin_sol_sigma_residual_vec);
    }
    // The noise record turns per point once an observation's noise differs from the training's single value.
    const bool has_sig2_f_val_vec =
            !post_model_info.sig2_f_val_vec.is_empty() || arma::any(noise_var_vec != post_model_info.sig2_f_val);
    arma::vec sig2_f_val_vec;
    if (has_sig2_f_val_vec) {
        arma::vec sig2_f_val_train_vec = post_model_info.sig2_f_val_vec;
        if (sig2_f_val_train_vec.is_empty())
            sig2_f_val_train_vec =
                    post_model_info.sig2_f_val * arma::ones<arma::vec>(post_precompute.kern_mat_row_layout.n_train);
        sig2_f_val_vec = arma::join_cols(sig2_f_val_train_vec, noise_var_vec);
    }

    // 5. Commit by moves alone, which cannot fail.
    L_factor.n_row = n_row + n_obs;
    post_precompute.lin_sol_L_residual_vec = std::move(lin_sol_L_residual_vec);
    post_precompute.lin_sol_sigma_residual_vec = std::move(lin_sol_sigma_residual_vec);
    post_precompute.Ydot_nfeature_ntrain_mat = std::move(Ydot_nfeature_ntrain_mat);
    post_precompute.ydot_train_sq_norm_vec = std::move(ydot_train_sq_norm_vec);
    post_precompute.Ydot_ntrain_nfeature_mat = std::move(Ydot_ntrain_nfeature_mat);
    post_precompute.mean_post_operands = std::move(mean_post_operands);
    post_precompute.bound_sum_ptr = std::move(bound_sum_ptr);
    post_precompute.sum_factor_mean_operands_vec = std::move(sum_factor_mean_operands_vec);
    post_precompute.kern_mat_row_layout.n_train += static_cast<int>(n_obs);
    post_precompute.n_cond_obs += static_cast<int>(n_obs);
    if (has_sig2_f_val_vec) post_model_info.sig2_f_val_vec = std::move(sig2_f_val_vec);
    // The weights stay the build's, so the mean model variance, which assumes they were estimated from every
    // observation, no longer describes this posterior; its data is dropped, and a query asking for it is refused.
    post_precompute.lin_sol_L_Basis_nrow_nbasis_mat.reset();
    post_precompute.lin_sol_sigma_Basis_nrow_nbasis_mat.reset();
    post_precompute.L_mean_model_gram_mat_lower.reset();
}

}  // namespace detail
}  // namespace gpflash
