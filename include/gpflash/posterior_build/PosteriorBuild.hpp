/**
 * PosteriorBuild.hpp -- build a queryable posterior from training data and hyperparameters.
 *
 * make_posterior near the bottom is the entry point, followed by load_posterior_verified, which checks a file
 * against these same inputs. Above both is the O(n_row^3) work a build runs once:
 *
 *   1) Validate the inputs.
 *   2) The kernel's center, then Ydot, its per-point squared norms, K_corr and the conditioning data.
 *   3) Open the precompute: the shapes, the hyperparameters, mirror and mean model a query re-reads, and Ydot.
 *   4) Build Sigma_corr (build_sigma_corr_inplace) from K_corr and the noise, in the buffer step 2 returned.
 *   5) Factorize it, then take the factor back to absolute coordinates.
 *   6) Read the mean model weights and the likelihood off that factor, and record the fit and its input hash.
 *   7) One back solve finishing lin_sol_sigma_residual = Sigma^-1 (f_data_train - Basis hp_beta_vec), with Basis
 *      the mean model basis at the training points.
 *   8) Keep L_Sigma^-1 Basis from step 6 and factorize the mean model Gram matrix, for the mean model variance.
 *
 * Everything a query needs lands in a PosteriorPrecompute, and nothing a query does not.
 */
#pragma once

#include <armadillo>
#include <limits>  // std::numeric_limits
#include <memory>  // std::shared_ptr
#include <string>
#include <utility>  // std::move

#include "gpflash/assembly/CholTerms.hpp"                     // CholTerms, calc_chol_terms
#include "gpflash/assembly/KernelAssembly.hpp"                // KernelAssembly, build_kern_assembly
#include "gpflash/assembly/SigmaMatrix.hpp"                   // build_sigma_corr_inplace
#include "gpflash/core/Platform.hpp"                          // GPFLASH_CHECK
#include "gpflash/core/ThreadLimit.hpp"                       // ScopedThreadLimit, calc_n_thread_train
#include "gpflash/inputs/HpVal.hpp"                           // HpVal
#include "gpflash/inputs/ModelOptions.hpp"                    // ModelOptions
#include "gpflash/inputs/TrainingData.hpp"                    // TrainingData, the noise selectors, calc_noise_var_vec
#include "gpflash/kernels/ModelKernel.hpp"                    // make_model_kernel
#include "gpflash/linear_algebra/Cholesky.hpp"                // the triangular solves
#include "gpflash/mean/MeanModel.hpp"                         // mean::MeanModel, make_mean_model
#include "gpflash/posterior_build/PosteriorBuildOptions.hpp"  // PosteriorBuildOptions
#include "gpflash/posterior_cache/CacheInputHash.hpp"         // cache::calc_posterior_input_hash
#include "gpflash/posterior_cache/PosteriorContents.hpp"      // cache::PosteriorContents, check_posterior_contents
#include "gpflash/posterior_cache/PosteriorModelInfo.hpp"     // gpflash::cache::PosteriorModelInfo
#include "gpflash/posterior_cache/PosteriorPrecompute.hpp"    // gpflash::detail::PosteriorPrecompute
#include "gpflash/posterior_eval/GpPosterior.hpp"             // GpPosterior
#include "gpflash/preconditioning/ConditionedCholesky.hpp"    // factorize_M_precon_to_L_M_inplace
#include "gpflash/training/MllFactorization.hpp"              // calc_mll_from_L_Sigma
#include "gpflash/training/MllTrainInputs.hpp"                // MllTrainInputs, build_mll_train_inputs
#if GPFLASH_HAVE_POSTERIOR_CACHE
#include "gpflash/posterior_cache/PosteriorCache.hpp"  // cache::load_precompute_for_kernel
#endif

namespace gpflash {
namespace detail {

// Every check on make_posterior's inputs that needs no kernel assembly, shared with load_posterior_verified so that an
// invalid input is named as that there too, never reported as a file built from other inputs.
inline void check_posterior_inputs(
        const kernel::KernelBase& kern_fun,
        const TrainingData& train_data,
        const HpVal& hp_val_struct,
        const ModelOptions& model_opts,
        const PosteriorBuildOptions& post_build_opts,
        const char* caller) {
    const int n_dim = static_cast<int>(train_data.X_ndim_ntrain_mat.n_rows);
    check_training_data(train_data, caller);
    check_hp_val(hp_val_struct, kern_fun.calc_kern_hp_count(n_dim), caller);
    check_model_options(model_opts, caller);
    check_posterior_build_options(post_build_opts, caller);
    check_symmetry_applies(
            model_opts.symmetry_spec,
            train_data.X_ndim_ntrain_mat,
            make_kern_mat_row_layout(train_data),
            kern_fun.is_symmetrizable(),
            kern_fun.kernel_name(),
            caller);
    // For their checks of the noise variances; see select_sig2_f_val.
    select_sig2_f_val(train_data, hp_val_struct.hp_sig2_f_val, caller);
    select_sig2_f_grad(train_data, hp_val_struct.hp_sig2_f_grad, caller);
    // Not in check_hp_val: a noise-free fit may leave hp_sig2_k unset, a posterior always carries one.
    check_supplied_hp_sig2_k(hp_val_struct, caller);
}

inline cache::PosteriorContents build_posterior_precompute(
        const kernel::KernelBase& kern_fun,
        const TrainingData& train_data,
        const HpVal& hp_val_struct,
        const ModelOptions& model_opts,
        const PosteriorBuildOptions& post_build_opts = PosteriorBuildOptions()) {
    // Step 1: validated before the kernel assembly.
    check_posterior_inputs(
            kern_fun, train_data, hp_val_struct, model_opts, post_build_opts, "build_posterior_precompute");
    const double sig2_f_val = select_sig2_f_val(train_data, hp_val_struct.hp_sig2_f_val, "build_posterior_precompute");
    const double sig2_f_grad =
            select_sig2_f_grad(train_data, hp_val_struct.hp_sig2_f_grad, "build_posterior_precompute");
    // The row layout, the kernel's center, the mean model and its training basis.
    MllTrainInputs mll_train_inputs =
            build_mll_train_inputs(kern_fun, train_data, model_opts, "build_posterior_precompute");
    const KernMatRowLayout& kern_mat_row_layout = mll_train_inputs.kern_mat_row_layout;
    const ScopedThreadLimit thread_limit(calc_n_thread_train(kern_mat_row_layout.n_row()));

    const arma::vec noise_var_vec = calc_noise_var_vec(train_data, sig2_f_val, sig2_f_grad);
    const arma::vec kern_diag_noise_vec = calc_model_kern_diag_noise_vec(
            kern_fun,
            model_opts.symmetry_spec,
            kern_mat_row_layout.has_f_grad(),
            noise_var_vec,
            hp_val_struct.hp_sig2_k);

    // The buffer the factor ends in, with n_post_cond_obs_max rows of room. K_corr is built and factorized in its
    // leading entries, so the build never holds a second n_row^2 buffer.
    const arma::uword n_row = static_cast<arma::uword>(kern_mat_row_layout.n_row());
    const arma::uword n_capacity = n_row + static_cast<arma::uword>(post_build_opts.n_post_cond_obs_max);
    if (n_capacity > static_cast<arma::uword>(std::numeric_limits<arma::blas_int>::max()))
        throw ErrorInvalidInput(
                error_prefix("build_posterior_precompute", "PosteriorBuildOptions::n_post_cond_obs_max") + " = "
                + std::to_string(post_build_opts.n_post_cond_obs_max)
                + " gives a factor beyond the largest order BLAS can index.");
    arma::mat L_Sigma_buffer_mat(n_capacity, n_capacity, arma::fill::none);

    // A training point whose rows of K vanish by construction at these hyperparameters, refused as an input by the test
    // conditioning applies to an observation, before the assembly would fail on it. The data screen above refuses only
    // a point exactly on the plane. A sum of products of kernels leaves it to the assembly, which forms the rows' sums.
    if (!kern_fun.sum_of_products()
        && calc_n_point_off_mirror_plane(model_opts.symmetry_spec, kern_mat_row_layout) > 0) {
        const arma::mat Ydot_nfeature_ntrain_mat = kern_fun.calc_scaled_feature_points_mat(
                mll_train_inputs.select_X_mat(train_data),
                mll_train_inputs.x_center_vec,
                hp_val_struct.hp_gamma_vec,
                hp_val_struct.hp_kern_extra_vec);
        const arma::sword i_on_plane = find_point_on_mirror_plane(
                kern_fun,
                Ydot_nfeature_ntrain_mat,
                arma::sum(arma::square(Ydot_nfeature_ntrain_mat), 0).t(),
                model_opts.symmetry_spec,
                kern_mat_row_layout,
                calc_hp_kern_extra_ptr(hp_val_struct.hp_kern_extra_vec));
        if (i_on_plane >= 0) {
            const arma::uword i_train = kern_mat_row_layout.idx_point_given(static_cast<arma::uword>(i_on_plane));
            throw ErrorInvalidInput(
                    error_prefix("build_posterior_precompute", "TrainingData::X_ndim_ntrain_mat")
                    + " has training point " + std::to_string(i_train) + " on the mirror plane of an "
                    + make_mirror_plane_reason(model_opts.symmetry_spec, " at these hyperparameters"));
        }
    }

    // Step 2: Ydot, K_corr and the conditioning data. eval_grad is false: a posterior never differentiates by a
    // hyperparameter, so neither the c^(rdot) factors nor the eta active row is kept.
    KernelAssembly kern_assembly = build_kern_assembly(
            kern_fun,
            mll_train_inputs.select_X_mat(train_data),
            mll_train_inputs.x_center_vec,
            hp_val_struct,
            model_opts,
            post_build_opts.n_post_cond_obs_max,
            kern_mat_row_layout,
            /*eval_grad=*/false,
            kern_diag_noise_vec,
            L_Sigma_buffer_mat.memptr());
    const EtaTerms& kmat_eta_terms = kern_assembly.kmat_eta_terms;

    // Step 3: everything a query reads back that the factorization below does not produce. Ydot and its norms move
    // out of the assembly, which is done with them, and the precompute owns both from here.
    PosteriorPrecompute post_precompute;
    post_precompute.kern_mat_row_layout = kern_mat_row_layout;
    post_precompute.hp_sig2_k = hp_val_struct.hp_sig2_k;
    // The center and hyperparameters a query needs to map its own point the same way.
    post_precompute.x_center_vec = std::move(mll_train_inputs.x_center_vec);
    post_precompute.hp_gamma_vec = hp_val_struct.hp_gamma_vec;
    post_precompute.hp_kern_extra_vec = hp_val_struct.hp_kern_extra_vec;
    post_precompute.hp_kern_weight_vec = hp_val_struct.hp_kern_weight_vec;
    // The same mirror the two terms of K were built from.
    post_precompute.symmetry_spec = model_opts.symmetry_spec;
    // The mean model a query evaluates its prior mean with.
    post_precompute.mean_model = mll_train_inputs.mean_model;

    post_precompute.Ydot_nfeature_ntrain_mat = std::move(kern_assembly.Ydot_nfeature_ntrain_mat);
    post_precompute.ydot_train_sq_norm_vec = std::move(kern_assembly.ydot_train_sq_norm_vec);
    post_precompute.n_feature = static_cast<int>(post_precompute.Ydot_nfeature_ntrain_mat.n_rows);

    // Step 4: the buffer arrives holding K_corr and leaves holding L_Sigma, so it is named for that. It views
    // L_Sigma_buffer_mat's leading entries, except under an Armadillo whose move copies a matrix viewing external
    // memory (older releases); the factor is then copied into the buffer at the end.
    arma::mat& L_Sigma_mat_lower = kern_assembly.Buffer_mat;
    post_precompute.has_noise_in_K_corr = !kern_diag_noise_vec.is_empty();
    build_sigma_corr_inplace(
            L_Sigma_mat_lower,
            kmat_eta_terms.eta,
            noise_var_vec,
            post_precompute.hp_sig2_k,
            post_precompute.has_noise_in_K_corr);

    // Step 5: hp_sig2_k is always supplied here, so Sigma_corr carries both variances and the factor is L_Sigma itself,
    // with no variance factor to restore.
    factorize_M_precon_to_L_M_inplace(
            L_Sigma_mat_lower, kmat_eta_terms.precon_scales, "build_posterior_precompute/dpotrf");

    // Step 6: the mean model weights, the half solve L_Sigma^-1 r, the MLL's quadratic form and ln|Sigma|, all off
    // L_Sigma.
    CholTerms chol_terms = calc_chol_terms(
            L_Sigma_mat_lower,
            mll_train_inputs.f_data_train_vec,
            mll_train_inputs.Basis_nrow_nbasis_mat,
            model_opts.cond_max,
            model_opts.mean_model_eig_max_ub_method);
    post_precompute.hp_beta_vec = mll_train_inputs.select_hp_beta_vec(chol_terms.mean_model_weights.hp_beta_vec);
    cache::PosteriorModelInfo post_model_info;
    post_model_info.kernel_spec = kernel::make_kernel_spec(kern_fun);
    // The factor is L_Sigma, so this form holds at any noise, zero included.
    post_model_info.mll = calc_mll_from_L_Sigma(chol_terms, post_precompute.kern_mat_row_layout.n_row());
    post_model_info.sig2_f_val = sig2_f_val;
    post_model_info.sig2_f_val_vec = train_data.sig2_f_val.sig2_vec();
    post_model_info.sig2_f_grad = sig2_f_grad;
    post_model_info.sig2_f_grad_vec = train_data.sig2_f_grad.sig2_vec();
    post_model_info.is_sig2_f_val_estimated = train_data.sig2_f_val.is_estimated();
    post_model_info.is_sig2_f_grad_estimated = train_data.sig2_f_grad.is_estimated();
    post_model_info.cond_max = model_opts.cond_max;
    post_model_info.kmat_eta = kmat_eta_terms.eta;
    post_model_info.mean_model_eta = chol_terms.mean_model_weights.mean_model_eta;
    post_model_info.kmat_eig_max_ub_method = model_opts.kmat_eig_max_ub_method;
    post_model_info.n_post_cond_obs_max = post_build_opts.n_post_cond_obs_max;
    post_model_info.mean_model_eig_max_ub_method = model_opts.mean_model_eig_max_ub_method;
    post_model_info.input_hash = cache::calc_posterior_input_hash(
            post_model_info.kernel_spec,
            post_precompute.mean_model,
            train_data,
            hp_val_struct,
            model_opts,
            post_build_opts.n_post_cond_obs_max,
            sig2_f_val,
            sig2_f_grad);

    // Step 7: the half solve L_Sigma^-1 r, kept for conditioning, then finished by the back solve to Sigma^-1 r.
    post_precompute.lin_sol_L_residual_vec = chol_terms.lin_sol_L_residual_vec;
    post_precompute.lin_sol_sigma_residual_vec = std::move(chol_terms.lin_sol_L_residual_vec);
    solve_chol_transpose_vec_inplace(L_Sigma_mat_lower, post_precompute.lin_sol_sigma_residual_vec);

    // Step 8: what the mean model variance reads, off solves step 6 already ran: L_Sigma^-1 Basis, and the factor of
    // the Gram matrix the weights were solved against, O(n_train n_basis^2). Its back solve, Sigma^-1 Basis, is what
    // the joint posterior's gradient reads, O(n_train^2 n_basis) once here rather than per evaluation.
    post_precompute.L_mean_model_gram_mat_lower = mean::detail::calc_L_mean_model_gram_mat_lower(
            chol_terms.lin_sol_L_Basis_nrow_nbasis_mat,
            model_opts.cond_max,
            chol_terms.mean_model_weights.mean_model_eta);
    post_precompute.lin_sol_sigma_Basis_nrow_nbasis_mat = chol_terms.lin_sol_L_Basis_nrow_nbasis_mat;
    solve_chol_transpose_mat_inplace(L_Sigma_mat_lower, post_precompute.lin_sol_sigma_Basis_nrow_nbasis_mat);
    post_precompute.lin_sol_L_Basis_nrow_nbasis_mat = std::move(chol_terms.lin_sol_L_Basis_nrow_nbasis_mat);

    // The factor moves to the buffer's own leading dimension, in place; the view is not read again.
    if (L_Sigma_mat_lower.memptr() != L_Sigma_buffer_mat.memptr())
        view_leading_entries(L_Sigma_buffer_mat, n_row) = L_Sigma_mat_lower;
    post_precompute.L_Sigma_factor = make_reserved_chol_factor_in_buffer(std::move(L_Sigma_buffer_mat), n_row);
    // Last, since the gradient-enhanced mean's operands read that solve.
    fill_derived_fields(kern_fun, post_precompute);

    cache::PosteriorContents post_contents{std::move(post_precompute), std::move(post_model_info)};
    GPFLASH_CHECK(cache::check_posterior_contents(kern_fun, post_contents, "build_posterior_precompute"));

    return post_contents;
}

}  // namespace detail

// ── The entry points ─────────────────────────────────────────────────────────
// The kernel is that of ModelOptions.
//
// Points crossing this boundary are raw input points; a kernel's feature map is applied inside.

inline GpPosterior make_posterior(
        const TrainingData& train_data,
        const HpVal& hp_val_struct,
        const ModelOptions& model_opts,
        const PosteriorBuildOptions& post_build_opts = PosteriorBuildOptions()) {
    const std::shared_ptr<const kernel::KernelBase> kern_fun_ptr =
            kernel::make_model_kernel(model_opts.kernel_spec, static_cast<int>(train_data.X_ndim_ntrain_mat.n_rows));
    cache::PosteriorContents post_contents =
            detail::build_posterior_precompute(*kern_fun_ptr, train_data, hp_val_struct, model_opts, post_build_opts);

    return GpPosterior(std::move(post_contents));
}

#if GPFLASH_HAVE_POSTERIOR_CACHE
// ── Loading a file these inputs produced ─────────────────────────────────────
// load_posterior in GpPosterior.hpp checks the file; this also recomputes the input hash and throws unless
// it matches, so a file fitted to other data cannot serve predictions. It needs the training data, which is why
// it lives here and not beside load_posterior. The hash covers the kernel.
inline GpPosterior load_posterior_verified(
        const std::string& path,
        const TrainingData& train_data,
        const HpVal& hp_val_struct,
        const ModelOptions& model_opts,
        const PosteriorBuildOptions& post_build_opts = PosteriorBuildOptions()) {
    // The checks make_posterior makes, so an invalid input is named as that, not as a file built from other inputs.
    const char* caller = "load_posterior_verified";
    detail::check_model_options(model_opts, caller);
    const int n_dim = static_cast<int>(train_data.X_ndim_ntrain_mat.n_rows);
    const std::shared_ptr<const kernel::KernelBase> kern_fun_ptr =
            kernel::make_model_kernel(model_opts.kernel_spec, n_dim);
    const kernel::KernelBase& kern_fun = *kern_fun_ptr;
    detail::check_posterior_inputs(kern_fun, train_data, hp_val_struct, model_opts, post_build_opts, caller);
    const mean::MeanModel mean_model = mean::make_mean_model(model_opts, n_dim, caller);
    const arma::u64 expected_input_hash = cache::calc_posterior_input_hash(
            kernel::make_kernel_spec(kern_fun),
            mean_model,
            train_data,
            hp_val_struct,
            model_opts,
            post_build_opts.n_post_cond_obs_max,
            detail::select_sig2_f_val(train_data, hp_val_struct.hp_sig2_f_val, "load_posterior_verified"),
            detail::select_sig2_f_grad(train_data, hp_val_struct.hp_sig2_f_grad, "load_posterior_verified"));
    cache::PosteriorContents post_contents = cache::load_precompute_for_kernel(
            kern_fun, path, "load_posterior_verified", &expected_input_hash, &post_build_opts.n_post_cond_obs_max);

    return GpPosterior(std::move(post_contents));
}
#endif  // GPFLASH_HAVE_POSTERIOR_CACHE

}  // namespace gpflash
