/**
 * PosteriorQuery.hpp -- the two query drivers, one per operand shape.
 *
 * x_post_vec (length n_dim) for a single query, X_ndim_npost_mat (n_dim, n_post) for a batch. Both run the same
 * four stages, numbered in each body so the two read side by side:
 *
 *   1) cross-covariance   k_* / K_*  against the training points
 *   2) mean               the prior mean, plus one dot, a product per block of queries, or one DGEMV with the variance
 *   3) variance           one forward triangular solve, plus a back solve only where its gradient is wanted; the
 *                         mean model variance, where asked for, adds solves against the (n_basis, n_basis) L_Zt only
 *   4) gradients          one call per quantity
 *
 * They differ only in BLAS level, and are separate implementations rather than one forwarding to the other:
 * routing a single query through the batch path's dgemm/dtrsm is slower than its own level-2 path. The resulting
 * _vec/_mat pair in each stage is intentional and must not be merged.
 *
 * post_opts selects the fields to fill; the work behind an unselected one is skipped, not computed and dropped. The
 * mean and its gradient, without the variance, form no k_* in a gradient-enhanced model, nor in a batch for a sum of
 * products of kernels; any other batch then forms K_* one block of queries at a time (PosteriorEval.hpp,
 * SumPosteriorMean.hpp).
 */
#pragma once

#include <algorithm>  // std::max, std::min
#include <armadillo>
#include <limits>   // quiet_NaN
#include <utility>  // std::move
#include <vector>

#include "gpflash/assembly/PosteriorCovariance.hpp"         // calc_cross_kern_vec, calc_cross_kern_mat
#include "gpflash/assembly/SymmetryMatrix.hpp"              // calc_mirrored_point_vec, calc_mirrored_points_mat
#include "gpflash/core/Errors.hpp"                          // ErrorInvalidInput
#include "gpflash/core/PerformanceConstants.hpp"            // PERF_POST_VAR_BLOCK_N_ELEM, PERF_POST_VAR_QUERY_BLOCK_MIN
#include "gpflash/core/Platform.hpp"                        // GPFLASH_CHECK
#include "gpflash/core/ThreadLimit.hpp"                     // ScopedThreadLimit, calc_n_thread_post_var
#include "gpflash/inputs/HpVal.hpp"                         // calc_hp_kern_extra_ptr
#include "gpflash/kernels/KernelBase.hpp"                   // kernel::KernelBase
#include "gpflash/linear_algebra/Cholesky.hpp"              // the solve_chol_* triangular solves
#include "gpflash/posterior_cache/PosteriorModelInfo.hpp"   // cache::PosteriorModelInfo
#include "gpflash/posterior_cache/PosteriorPrecompute.hpp"  // PosteriorPrecompute
#include "gpflash/posterior_eval/PosteriorEval.hpp"         // the mean and variance, single and batch
#include "gpflash/posterior_eval/PosteriorGrad.hpp"         // the input-space gradients
#include "gpflash/posterior_eval/PosteriorOptions.hpp"      // PosteriorOptions, is_empty_request
#include "gpflash/posterior_eval/PosteriorResult.hpp"       // PosteriorResult, check_posterior_result
#include "gpflash/posterior_eval/SumPosteriorMean.hpp"      // the mean of a sum of products of kernels

namespace gpflash {
namespace detail {

// ── Validation ───────────────────────────────────────────────────────────────

// The query points, before any of them reaches the kernel. A point of another dimension would read past the training
// features, so its row count is always checked; a non-finite one has no distance to them, so a stationary kernel would
// return its far-field answer, and that scan runs only with check_finite.
inline void check_post_points(
        const arma::mat& X_ndim_npost_mat,
        const PosteriorPrecompute& post_precompute,
        const bool check_finite,
        const char* field_name,
        const char* caller) {
    check_mat_n_rows(
            X_ndim_npost_mat,
            static_cast<arma::uword>(post_precompute.kern_mat_row_layout.n_dim),
            field_name,
            caller,
            "One row per input dimension the posterior was built with.");
    if (check_finite) check_all_finite_vals(X_ndim_npost_mat, field_name, caller);
}

// Raises unless this precompute can serve a variance: a mean-only cache file stores no Cholesky factor.
inline void check_has_variance_data(const PosteriorPrecompute& post_precompute, const char* caller, const char* hint) {
    if (!post_precompute.has_variance_data())
        throw ErrorInvalidInput(with_hint(
                error_prefix(caller, "the posterior")
                        + " came from a mean-only cache file, which does not store the Cholesky factor the variance "
                          "needs.",
                hint));
}

// Raises unless this precompute can serve the mean model variance. Called after check_has_variance_data, so the
// variance itself is there; what can be missing is the mean model variance's own data.
inline void check_has_mean_model_var_data(
        const PosteriorPrecompute& post_precompute, const char* option_name, const char* caller) {
    if (post_precompute.has_mean_model_var_data()) return;
    if (post_precompute.n_cond_obs > 0)
        throw ErrorInvalidInput(
                error_prefix(caller, option_name)
                + " is set, but the posterior was conditioned on observations since its build, which keeps the build's "
                  "mean model weights rather than estimating them again; build a posterior from the enlarged data.");
    throw ErrorInvalidInput(
            error_prefix(caller, option_name)
            + " is set, but the posterior came from a cache file of format 1.0, or one saved again from such a file, "
              "which does not store the solve the mean model variance needs; build it again from the training data "
              "and save that. Saving a loaded posterior again cannot add it.");
}

// The noise variance of a new measurement, for the include_noise options.
inline double calc_new_measurement_noise_var(
        const cache::PosteriorModelInfo& post_model_info, const char* option_name, const char* caller) {
    if (!post_model_info.sig2_f_val_vec.is_empty())
        throw ErrorInvalidInput(
                error_prefix(caller, option_name)
                + " is set, but the training values have a noise variance per point, which does not give one for a new "
                  "point; clear it, and add the noise variance at each query point to the variance.");
    return post_model_info.sig2_f_val;
}

// What the options alone cannot say: whether this precompute can serve them.
inline void check_posterior_request(const PosteriorOptions& post_opts, const PosteriorPrecompute& post_precompute) {
    if (!post_opts.return_var && !post_opts.return_var_grad) return;
    check_has_variance_data(
            post_precompute,
            "GpPosterior::eval",
            "Clear PosteriorOptions::return_var and return_var_grad to query the mean and its gradient, or "
            "save the file again with save_precompute's include_variance_data set.");
    if (post_opts.include_mean_model_var)
        check_has_mean_model_var_data(post_precompute, "PosteriorOptions::include_mean_model_var", "GpPosterior::eval");
}

// Whether a variance query adds the mean model variance: asked for, and a mean model with solved weights to carry it.
inline bool has_mean_model_var_term(const PosteriorOptions& post_opts, const PosteriorPrecompute& post_precompute) {
    return post_opts.include_mean_model_var && post_precompute.mean_model.n_weight_solved() > 0;
}

// ── The cross-covariance against the training points ───────────────────────

// The base kernel's k_*, (n_row), for one scaled query and either kind of model. The two factors go to the out-params
// that are not null; a gradient-free model has no c^(rdot2) and leaves that one unwritten.
inline arma::vec calc_post_cross_kern_vec(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::vec& ydot_post_vec,
        const double ydot_post_sq_norm,
        const double* hp_kern_extra_ptr,
        arma::vec* kern_common_rdot_post_vec_out,
        arma::vec* kern_common_rdot2_post_vec_out) {
    if (post_precompute.kern_mat_row_layout.has_f_grad())
        return kern_fun.calc_cross_kern_with_f_grad_vec(
                post_precompute.kern_mat_row_layout,
                post_precompute.Ydot_ntrain_nfeature_mat,
                ydot_post_vec,
                post_precompute.hp_gamma_vec,
                hp_kern_extra_ptr,
                kern_common_rdot_post_vec_out,
                kern_common_rdot2_post_vec_out);
    return calc_cross_kern_vec(
            kern_fun,
            post_precompute.Ydot_ntrain_nfeature_mat,
            post_precompute.ydot_train_sq_norm_vec,
            ydot_post_vec,
            ydot_post_sq_norm,
            hp_kern_extra_ptr,
            kern_common_rdot_post_vec_out);
}

// The same for many queries, (n_row, n_post).
inline arma::mat calc_post_cross_kern_mat(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::mat& Ydot_nfeature_npost_mat,
        const arma::vec& ydot_post_sq_norm_vec,
        const double* hp_kern_extra_ptr,
        arma::mat* kern_common_rdot_ntrain_npost_mat_out,
        arma::mat* kern_common_rdot2_ntrain_npost_mat_out) {
    if (post_precompute.kern_mat_row_layout.has_f_grad())
        return kern_fun.calc_cross_kern_with_f_grad_mat(
                post_precompute.kern_mat_row_layout,
                post_precompute.Ydot_ntrain_nfeature_mat,
                Ydot_nfeature_npost_mat,
                post_precompute.hp_gamma_vec,
                hp_kern_extra_ptr,
                kern_common_rdot_ntrain_npost_mat_out,
                kern_common_rdot2_ntrain_npost_mat_out);
    return calc_cross_kern_mat(
            kern_fun,
            post_precompute.Ydot_nfeature_ntrain_mat,
            post_precompute.ydot_train_sq_norm_vec,
            Ydot_nfeature_npost_mat,
            ydot_post_sq_norm_vec,
            hp_kern_extra_ptr,
            kern_common_rdot_ntrain_npost_mat_out);
}

// ── The batch cross-covariance, which the joint posterior shares ────────────

// The first stage of a batch query: the scaled query points, their squared norms, and the cross-covariance K_* against
// the training points, whose factors are kept only with keep_cross_factors.
struct PostCrossCovBatch {
    arma::mat Ydot_nfeature_npost_mat;
    arma::vec ydot_post_sq_norm_vec;  // (n_post)
    arma::mat K_nrow_npost_mat;
    PostCrossFactors post_cross_factors;
};

inline PostCrossCovBatch build_post_cross_cov_batch(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::mat& X_ndim_npost_mat,
        const bool keep_cross_factors) {
    const double* hp_kern_extra_ptr = calc_hp_kern_extra_ptr(post_precompute.hp_kern_extra_vec);
    PostCrossCovBatch post_cross_cov;

    // The squared norms are formed once: the gradient-free cross-covariance reads them, and the variance reads them
    // again as the prior variance.
    post_cross_cov.Ydot_nfeature_npost_mat = calc_scaled_post_points_mat(
            kern_fun, post_precompute, X_ndim_npost_mat, post_cross_cov.ydot_post_sq_norm_vec);

    // A sum of products of kernels adds up its terms and their mirrored forms itself.
    if (post_precompute.bound_sum_ptr) {
        arma::cube* prod_stationary_out = nullptr;
        if (keep_cross_factors)
            prod_stationary_out = &post_cross_cov.post_cross_factors.prod_stationary_ntrain_npost_nevalterm_cube;
        post_cross_cov.K_nrow_npost_mat = calc_sum_cross_kern_mat(
                *post_precompute.bound_sum_ptr, post_cross_cov.Ydot_nfeature_npost_mat, prod_stationary_out);
        return post_cross_cov;
    }

    // Null leaves a factor out.
    arma::mat* kern_common_rdot_out = nullptr;
    arma::mat* kern_common_rdot2_out = nullptr;
    arma::mat* kern_common_rdot_mirror_out = nullptr;
    arma::mat* kern_common_rdot2_mirror_out = nullptr;
    if (keep_cross_factors) {
        PostCrossFactors& factors = post_cross_cov.post_cross_factors;
        kern_common_rdot_out = &factors.kern_common_rdot_ntrain_npost_mat;
        kern_common_rdot2_out = &factors.kern_common_rdot2_ntrain_npost_mat;
        kern_common_rdot_mirror_out = &factors.kern_common_rdot_mirror_ntrain_npost_mat;
        kern_common_rdot2_mirror_out = &factors.kern_common_rdot2_mirror_ntrain_npost_mat;
    }

    post_cross_cov.K_nrow_npost_mat = calc_post_cross_kern_mat(
            kern_fun,
            post_precompute,
            post_cross_cov.Ydot_nfeature_npost_mat,
            post_cross_cov.ydot_post_sq_norm_vec,
            hp_kern_extra_ptr,
            kern_common_rdot_out,
            kern_common_rdot2_out);

    // The mirrored term, against the query points' mirror images, whose squared norms are unchanged.
    if (post_precompute.symmetry_spec.is_on()) {
        const arma::vec feature_mirror_sign_vec =
                kern_fun.calc_feature_mirror_sign_vec(post_precompute.symmetry_spec.mirror_sign_vec);
        const arma::mat Ydot_mirror_nfeature_npost_mat =
                calc_mirrored_points_mat(post_cross_cov.Ydot_nfeature_npost_mat, feature_mirror_sign_vec);
        const arma::mat K_mirror_nrow_npost_mat = calc_post_cross_kern_mat(
                kern_fun,
                post_precompute,
                Ydot_mirror_nfeature_npost_mat,
                post_cross_cov.ydot_post_sq_norm_vec,
                hp_kern_extra_ptr,
                kern_common_rdot_mirror_out,
                kern_common_rdot2_mirror_out);
        post_cross_cov.K_nrow_npost_mat += post_precompute.symmetry_spec.parity_sign() * K_mirror_nrow_npost_mat;
    }

    return post_cross_cov;
}

// A sum of products of kernels at scaled query points, for a covariance among those.
inline kernel::BoundSumOfProducts bind_prior_block_points(
        const kernel::KernelSumOfProducts& kern_sum,
        const PosteriorPrecompute& post_precompute,
        const arma::mat& Ydot_nfeature_npoint_mat) {
    const KernMatRowLayout kern_mat_row_layout = make_kern_mat_row_layout(
            static_cast<int>(Ydot_nfeature_npoint_mat.n_cols),
            post_precompute.kern_mat_row_layout.n_dim,
            /*n_train_w_der=*/0,
            /*n_der=*/0);
    return bind_post_sum_of_products(kern_sum, post_precompute, Ydot_nfeature_npoint_mat, kern_mat_row_layout);
}

// The kernel k(a, c) between two sets of scaled query points, (n_a, n_c): under a symmetry model
// k_base(a, c) + parity_sign k_base(S a, c), S its mirror. c^(rdot) and its mirrored counterpart go to the out-params
// that are not null, each sized (n_a, n_c) here or already so as a view of a caller's buffer. The diagonal of a block
// of a set against itself is the caller's to set to k(x, x). A sum of products of kernels leaves the out-params as they
// are: calc_d_sum_prior_block_d_x_post_mat evaluates its terms again.
inline arma::mat calc_prior_block_mat(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::mat& Ydot_nfeature_na_mat,
        const arma::vec& ydot_a_sq_norm_vec,
        const arma::mat& Ydot_nfeature_nc_mat,
        const arma::vec& ydot_c_sq_norm_vec,
        arma::mat* kern_common_rdot_na_nc_mat_out,
        arma::mat* kern_common_rdot_mirror_na_nc_mat_out) {
    if (const kernel::KernelSumOfProducts* kern_sum = kern_fun.sum_of_products()) {
        const kernel::BoundSumOfProducts bound_a =
                bind_prior_block_points(*kern_sum, post_precompute, Ydot_nfeature_na_mat);
        return calc_sum_cross_kern_mat(bound_a, Ydot_nfeature_nc_mat);
    }

    const double* hp_kern_extra_ptr = calc_hp_kern_extra_ptr(post_precompute.hp_kern_extra_vec);
    arma::mat K_na_nc_mat = calc_cross_kern_mat(
            kern_fun,
            Ydot_nfeature_na_mat,
            ydot_a_sq_norm_vec,
            Ydot_nfeature_nc_mat,
            ydot_c_sq_norm_vec,
            hp_kern_extra_ptr,
            kern_common_rdot_na_nc_mat_out);

    // The mirrored term. Mirroring leaves the squared norms unchanged, so the same norms serve.
    if (post_precompute.symmetry_spec.is_on()) {
        const arma::mat K_mirror_na_nc_mat = calc_cross_kern_mat(
                kern_fun,
                calc_mirrored_points_mat(
                        Ydot_nfeature_na_mat,
                        kern_fun.calc_feature_mirror_sign_vec(post_precompute.symmetry_spec.mirror_sign_vec)),
                ydot_a_sq_norm_vec,
                Ydot_nfeature_nc_mat,
                ydot_c_sq_norm_vec,
                hp_kern_extra_ptr,
                kern_common_rdot_mirror_na_nc_mat_out);
        K_na_nc_mat += post_precompute.symmetry_spec.parity_sign() * K_mirror_na_nc_mat;
    }
    return K_na_nc_mat;
}

// sum_a lin_sol_ac d(k(x_a, x_c))/d(x_c) for every point c, (n_dim, n_c), with k(a, c) as calc_prior_block_mat gives it
// for a sum of products of kernels. The block is small beside K_*, so its terms are evaluated again, not kept.
inline arma::mat calc_d_sum_prior_block_d_x_post_mat(
        const kernel::KernelSumOfProducts& kern_sum,
        const PosteriorPrecompute& post_precompute,
        const arma::mat& Ydot_nfeature_na_mat,
        const arma::mat& Ydot_nfeature_nc_mat,
        const arma::mat& lin_sol_na_nc_mat) {
    const kernel::BoundSumOfProducts bound_a = bind_prior_block_points(kern_sum, post_precompute, Ydot_nfeature_na_mat);
    arma::cube prod_stationary_na_nc_nevalterm_cube;
    calc_sum_cross_kern_mat(bound_a, Ydot_nfeature_nc_mat, &prod_stationary_na_nc_nevalterm_cube);
    return calc_d_sum_cross_kern_d_x_post_mat(
            bound_a, Ydot_nfeature_nc_mat, prod_stationary_na_nc_nevalterm_cube, lin_sol_na_nc_mat);
}

// ── The two query entry points ───────────────────────────────────────────────

inline PosteriorResult eval_precompute_batch(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::mat& X_ndim_npost_mat,
        const PosteriorOptions& post_opts);

inline PosteriorResult eval_precompute(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::vec& x_post_vec,
        const PosteriorOptions& post_opts) {
    check_post_points(x_post_vec, post_precompute, post_opts.check_query_finite, "x_post_vec", "GpPosterior::eval");
    // Nothing asked for, nothing to build.
    if (is_empty_request(post_opts)) return PosteriorResult{};
    check_posterior_request(post_opts, post_precompute);
    // A sum of products of kernels has the batch's form alone.
    if (post_precompute.bound_sum_ptr)
        return eval_precompute_batch(kern_fun, post_precompute, arma::mat(x_post_vec), post_opts);

    const bool needs_grad = post_opts.return_mean_grad || post_opts.return_var_grad;
    const bool needs_solve = post_opts.return_var || post_opts.return_var_grad;
    const double* hp_kern_extra_ptr = calc_hp_kern_extra_ptr(post_precompute.hp_kern_extra_vec);

    // 1. cross-covariance k_* between the training points and this query, measured from the same center.
    const arma::vec ydot_post_vec = kern_fun.calc_scaled_feature_point_vec(
            x_post_vec, post_precompute.x_center_vec, post_precompute.hp_gamma_vec, post_precompute.hp_kern_extra_vec);
    // Formed once: the gradient-free cross-covariance reads it, and stage 3 reads it as the prior variance.
    const double ydot_post_sq_norm = arma::dot(ydot_post_vec, ydot_post_vec);
    PosteriorResult post_result;
    // A gradient-enhanced mean and its gradient, without the variance, form no k_* (PosteriorEval.hpp).
    if (post_precompute.kern_mat_row_layout.has_f_grad() && !needs_solve) {
        arma::vec d_mean_post_d_x_post_vec;
        arma::vec* d_mean_post_out = post_opts.return_mean_grad ? &d_mean_post_d_x_post_vec : nullptr;
        const double mean_post_val = calc_mean_post_val_with_f_grad(
                kern_fun,
                post_precompute,
                x_post_vec,
                ydot_post_vec,
                ydot_post_sq_norm,
                hp_kern_extra_ptr,
                d_mean_post_out);
        if (post_opts.return_mean) post_result.mean_post_vec = arma::vec{mean_post_val};
        if (post_opts.return_mean_grad) post_result.d_mean_post_d_x_post_ndim_npost_mat = d_mean_post_d_x_post_vec;
        GPFLASH_CHECK(check_posterior_result(post_result, "eval_precompute"));
        return post_result;
    }
    // The factors only a gradient reads; c^(rdot2) is a gradient-enhanced model's. Null leaves a factor out.
    PostPointCrossFactors post_cross_factors;
    arma::vec* kern_common_rdot_out = nullptr;
    arma::vec* kern_common_rdot2_out = nullptr;
    arma::vec* kern_common_rdot_mirror_out = nullptr;
    arma::vec* kern_common_rdot2_mirror_out = nullptr;
    if (needs_grad) {
        kern_common_rdot_out = &post_cross_factors.kern_common_rdot_vec;
        kern_common_rdot2_out = &post_cross_factors.kern_common_rdot2_vec;
        kern_common_rdot_mirror_out = &post_cross_factors.kern_common_rdot_mirror_vec;
        kern_common_rdot2_mirror_out = &post_cross_factors.kern_common_rdot2_mirror_vec;
    }

    arma::vec k_post_vec = calc_post_cross_kern_vec(
            kern_fun,
            post_precompute,
            ydot_post_vec,
            ydot_post_sq_norm,
            hp_kern_extra_ptr,
            kern_common_rdot_out,
            kern_common_rdot2_out);
    // The mirrored term, against the query point's mirror image, whose squared norm is unchanged.
    if (post_precompute.symmetry_spec.is_on()) {
        const arma::vec feature_mirror_sign_vec =
                kern_fun.calc_feature_mirror_sign_vec(post_precompute.symmetry_spec.mirror_sign_vec);
        const arma::vec ydot_mirror_post_vec = calc_mirrored_point_vec(ydot_post_vec, feature_mirror_sign_vec);
        const arma::vec k_mirror_post_vec = calc_post_cross_kern_vec(
                kern_fun,
                post_precompute,
                ydot_mirror_post_vec,
                ydot_post_sq_norm,
                hp_kern_extra_ptr,
                kern_common_rdot_mirror_out,
                kern_common_rdot2_mirror_out);
        k_post_vec += post_precompute.symmetry_spec.parity_sign() * k_mirror_post_vec;
    }

    // 2. mean: the prior mean at this query, plus one dot against the fit-time residual solve.
    if (post_opts.return_mean)
        post_result.mean_post_vec = arma::vec{calc_mean_post_val(post_precompute, x_post_vec, k_post_vec)};

    // 3. variance: one forward triangular solve, plus a back solve when its gradient is wanted, since that
    //    needs Sigma^-1 k_* rather than L_Sigma^-1 k_*.
    arma::vec lin_sol_sigma_k_post_vec;
    // mean_model_var_coef_vec memory: IN L_Zt^-1 u, OUT s = Zt^-1 u, which the mean model variance's gradient reads.
    arma::vec mean_model_var_coef_vec;
    if (needs_solve) {
        // k_post_vec is dead once the mean has read it, so it becomes the solve's buffer.
        arma::vec lin_sol_L_k_post_vec = std::move(k_post_vec);
        solve_chol_forward_vec_inplace(post_precompute.L_Sigma_factor, lin_sol_L_k_post_vec);
        // The mean model variance, ||L_Zt^-1 u||^2, off the forward solve (PosteriorEval.hpp).
        double mean_model_var_post_val = 0.0;
        if (has_mean_model_var_term(post_opts, post_precompute)) {
            mean_model_var_coef_vec = calc_lin_sol_L_mean_model_gram_basis_residual_vec(
                    post_precompute, x_post_vec, lin_sol_L_k_post_vec);
            mean_model_var_post_val = arma::dot(mean_model_var_coef_vec, mean_model_var_coef_vec);
            solve_chol_transpose_vec_inplace(post_precompute.L_mean_model_gram_mat_lower, mean_model_var_coef_vec);
        }
        if (post_opts.return_var) {
            const double kern_diag_val = calc_kern_diag_post_val(
                    kern_fun, post_precompute, ydot_post_vec, ydot_post_sq_norm, hp_kern_extra_ptr);
            post_result.var_post_vec = arma::vec{
                    calc_var_post_val(post_precompute, kern_diag_val, lin_sol_L_k_post_vec, mean_model_var_post_val)};
        }
        if (post_opts.return_var_grad) {
            // The mean model variance's training-point term, -2 sigma_k^2 (Sigma^-1 Basis s)^T d(k_*)/d(x'), s = Zt^-1
            // u, joins q_sigma's solve: it becomes Sigma^-1 (k_* + Basis s / sigma_k^2), so the back solve below serves
            // both.
            if (!mean_model_var_coef_vec.is_empty())
                lin_sol_L_k_post_vec += (1.0 / post_precompute.hp_sig2_k)
                        * (post_precompute.lin_sol_L_Basis_nrow_nbasis_mat * mean_model_var_coef_vec);
            // Dead after the variance dot, so the back solve runs in place: no second buffer.
            solve_chol_transpose_vec_inplace(post_precompute.L_Sigma_factor, lin_sol_L_k_post_vec);
            lin_sol_sigma_k_post_vec = std::move(lin_sol_L_k_post_vec);
        }
    }

    // 4. gradients, one quantity per call. Each comes back (n_dim), the n_post == 1 case of the field.
    if (post_opts.return_mean_grad)
        post_result.d_mean_post_d_x_post_ndim_npost_mat =
                calc_d_mean_post_d_x_post_vec(kern_fun, post_precompute, x_post_vec, ydot_post_vec, post_cross_factors);
    if (post_opts.return_var_grad) {
        post_result.d_var_post_d_x_post_ndim_npost_mat = calc_d_var_post_d_x_post_vec(
                kern_fun, post_precompute, ydot_post_vec, post_cross_factors, lin_sol_sigma_k_post_vec);
        // The mean model variance's basis term, 2 d(basis(x')^T s)/d(x').
        if (!mean_model_var_coef_vec.is_empty())
            post_precompute.mean_model.add_d_mean_model_var_basis_term_d_x_post_inplace(
                    x_post_vec, 2.0 * mean_model_var_coef_vec, post_result.d_var_post_d_x_post_ndim_npost_mat);
    }

    GPFLASH_CHECK(check_posterior_result(post_result, "eval_precompute"));
    return post_result;
}

// Whether a batch forms K_* and other (n_row, n_post) matrices. A mean-only request takes a path that does not
// (PosteriorEval.hpp, SumPosteriorMean.hpp), except in a gradient-free symmetry model of one kernel.
inline bool forms_cross_cov_batch(const PosteriorOptions& post_opts, const PosteriorPrecompute& post_precompute) {
    const bool needs_solve = post_opts.return_var || post_opts.return_var_grad;
    if (needs_solve) return true;
    if (post_precompute.bound_sum_ptr) return false;
    return !post_precompute.kern_mat_row_layout.has_f_grad() && post_precompute.symmetry_spec.is_on();
}

// Batch counterpart, on DGEMM and DTRSM, for checked points, all at once.
inline PosteriorResult eval_precompute_batch(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::mat& X_ndim_npost_mat,
        const PosteriorOptions& post_opts) {
    const bool needs_grad = post_opts.return_mean_grad || post_opts.return_var_grad;
    const bool needs_solve = post_opts.return_var || post_opts.return_var_grad;
    const double* hp_kern_extra_ptr = calc_hp_kern_extra_ptr(post_precompute.hp_kern_extra_vec);

    PosteriorResult post_result;
    arma::mat* d_mean_post_out =
            post_opts.return_mean_grad ? &post_result.d_mean_post_d_x_post_ndim_npost_mat : nullptr;
    // The mean-only paths, in blocks of queries: a sum of products of kernels, and a model of one kernel with and
    // without derivatives in its data.
    if (!forms_cross_cov_batch(post_opts, post_precompute)) {
        arma::vec mean_post_vec;
        if (post_precompute.bound_sum_ptr)
            mean_post_vec = calc_sum_mean_post_val_vec(kern_fun, post_precompute, X_ndim_npost_mat, d_mean_post_out);
        else if (post_precompute.kern_mat_row_layout.has_f_grad())
            mean_post_vec = calc_mean_post_val_vec_with_f_grad(
                    kern_fun, post_precompute, X_ndim_npost_mat, hp_kern_extra_ptr, d_mean_post_out);
        else
            mean_post_vec = calc_mean_post_val_vec_in_blocks(
                    kern_fun, post_precompute, X_ndim_npost_mat, hp_kern_extra_ptr, d_mean_post_out);
        if (post_opts.return_mean) post_result.mean_post_vec = std::move(mean_post_vec);
        GPFLASH_CHECK(check_posterior_result(post_result, "eval_precompute"));
        return post_result;
    }

    // 1. cross-covariance K_* for every query at once, with its factors when the posterior gradient will read them.
    PostCrossCovBatch post_cross_cov =
            build_post_cross_cov_batch(kern_fun, post_precompute, X_ndim_npost_mat, needs_grad);
    const arma::mat& Ydot_nfeature_npost_mat = post_cross_cov.Ydot_nfeature_npost_mat;
    const arma::vec& ydot_post_sq_norm_vec = post_cross_cov.ydot_post_sq_norm_vec;
    const PostCrossFactors& post_cross_factors = post_cross_cov.post_cross_factors;
    arma::mat& K_nrow_npost_mat = post_cross_cov.K_nrow_npost_mat;

    // 2. means: the prior mean at every query, plus one DGEMV.
    if (post_opts.return_mean)
        post_result.mean_post_vec = calc_mean_post_val_vec(post_precompute, X_ndim_npost_mat, K_nrow_npost_mat);

    // 3. variances, one triangular solve over all the columns.
    arma::mat lin_sol_sigma_K_nrow_npost_mat;
    // mean_model_var_coef_nbasis_npost_mat memory: IN L_Zt^-1 u, OUT s = Zt^-1 u, one column per query.
    arma::mat mean_model_var_coef_nbasis_npost_mat;
    if (needs_solve) {
        // K_nrow_npost_mat is dead once the means have read it, so it becomes the solve's buffer.
        arma::mat lin_sol_L_K_nrow_npost_mat = std::move(K_nrow_npost_mat);
        solve_chol_forward_mat_inplace(post_precompute.L_Sigma_factor, lin_sol_L_K_nrow_npost_mat);
        // The mean model variances, as in the single query.
        arma::vec mean_model_var_post_vec;
        if (has_mean_model_var_term(post_opts, post_precompute)) {
            mean_model_var_coef_nbasis_npost_mat = calc_lin_sol_L_mean_model_gram_basis_residual_mat(
                    post_precompute, X_ndim_npost_mat, lin_sol_L_K_nrow_npost_mat);
            mean_model_var_post_vec = arma::sum(arma::square(mean_model_var_coef_nbasis_npost_mat), 0).t();
            solve_chol_transpose_mat_inplace(
                    post_precompute.L_mean_model_gram_mat_lower, mean_model_var_coef_nbasis_npost_mat);
        }
        if (post_opts.return_var) {
            const arma::vec kern_diag_val_vec = calc_kern_diag_post_val_vec(
                    kern_fun, post_precompute, Ydot_nfeature_npost_mat, ydot_post_sq_norm_vec);
            post_result.var_post_vec = calc_var_post_val_vec(
                    post_precompute, kern_diag_val_vec, lin_sol_L_K_nrow_npost_mat, mean_model_var_post_vec);
        }
        if (post_opts.return_var_grad) {
            // The mean model variance's training-point term joins the solve, as in the single query.
            if (!mean_model_var_coef_nbasis_npost_mat.is_empty())
                lin_sol_L_K_nrow_npost_mat += (1.0 / post_precompute.hp_sig2_k)
                        * (post_precompute.lin_sol_L_Basis_nrow_nbasis_mat * mean_model_var_coef_nbasis_npost_mat);
            // In place: the forward half is dead once the variance above has read it.
            solve_chol_transpose_mat_inplace(post_precompute.L_Sigma_factor, lin_sol_L_K_nrow_npost_mat);
            lin_sol_sigma_K_nrow_npost_mat = std::move(lin_sol_L_K_nrow_npost_mat);
        }
    }

    // 4. gradients, one quantity per call.
    if (post_opts.return_mean_grad)
        post_result.d_mean_post_d_x_post_ndim_npost_mat = calc_d_mean_post_d_x_post_batch_mat(
                kern_fun, post_precompute, X_ndim_npost_mat, Ydot_nfeature_npost_mat, post_cross_factors);
    if (post_opts.return_var_grad) {
        post_result.d_var_post_d_x_post_ndim_npost_mat = calc_d_var_post_d_x_post_batch_mat(
                kern_fun,
                post_precompute,
                Ydot_nfeature_npost_mat,
                post_cross_factors,
                std::move(lin_sol_sigma_K_nrow_npost_mat));
        // The mean model variance's basis term, as in the single query.
        if (!mean_model_var_coef_nbasis_npost_mat.is_empty())
            post_precompute.mean_model.add_d_mean_model_var_basis_term_d_x_post_inplace(
                    X_ndim_npost_mat,
                    2.0 * mean_model_var_coef_nbasis_npost_mat,
                    post_result.d_var_post_d_x_post_ndim_npost_mat);
    }

    GPFLASH_CHECK(check_posterior_result(post_result, "eval_precompute"));
    return post_result;
}

// Queries per block for a batch that forms (n_row_max, n_post) matrices, so each stays near PERF_POST_VAR_BLOCK_N_ELEM
// entries rather than growing with n_post.
inline arma::uword calc_n_post_block(const arma::uword n_row_max) {
    return std::max<arma::uword>(
            PERF_POST_VAR_QUERY_BLOCK_MIN,
            static_cast<arma::uword>(PERF_POST_VAR_BLOCK_N_ELEM) / std::max<arma::uword>(n_row_max, 1));
}

// block_fn(idx_begin, idx_last) for each block of n_post_block queries in turn, the last one possibly shorter.
template <class BlockFn>
inline void for_each_post_block(const arma::uword n_post, const arma::uword n_post_block, BlockFn&& block_fn) {
    for (arma::uword idx_begin = 0; idx_begin < n_post; idx_begin += n_post_block)
        block_fn(idx_begin, std::min(idx_begin + n_post_block, n_post) - 1);
}

// The batch query on checked points, n_post_block queries at a time, each block by eval_precompute_batch.
inline PosteriorResult eval_precompute_in_blocks(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::mat& X_ndim_npost_mat,
        const PosteriorOptions& post_opts,
        arma::uword n_post_block) {
    const arma::uword n_post = X_ndim_npost_mat.n_cols;
    PosteriorResult post_result;
    const arma::uword n_dim = X_ndim_npost_mat.n_rows;
    if (post_opts.return_mean) post_result.mean_post_vec.set_size(n_post);
    if (post_opts.return_var) post_result.var_post_vec.set_size(n_post);
    if (post_opts.return_mean_grad) post_result.d_mean_post_d_x_post_ndim_npost_mat.set_size(n_dim, n_post);
    if (post_opts.return_var_grad) post_result.d_var_post_d_x_post_ndim_npost_mat.set_size(n_dim, n_post);
    for_each_post_block(n_post, n_post_block, [&](const arma::uword idx_begin, const arma::uword idx_last) {
        const PosteriorResult block_result = eval_precompute_batch(
                kern_fun, post_precompute, arma::mat(X_ndim_npost_mat.cols(idx_begin, idx_last)), post_opts);
        if (post_opts.return_mean) post_result.mean_post_vec.subvec(idx_begin, idx_last) = block_result.mean_post_vec;
        if (post_opts.return_var) post_result.var_post_vec.subvec(idx_begin, idx_last) = block_result.var_post_vec;
        if (post_opts.return_mean_grad)
            post_result.d_mean_post_d_x_post_ndim_npost_mat.cols(idx_begin, idx_last) =
                    block_result.d_mean_post_d_x_post_ndim_npost_mat;
        if (post_opts.return_var_grad)
            post_result.d_var_post_d_x_post_ndim_npost_mat.cols(idx_begin, idx_last) =
                    block_result.d_var_post_d_x_post_ndim_npost_mat;
    });
    return post_result;
}

inline PosteriorResult eval_precompute(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::mat& X_ndim_npost_mat,
        const PosteriorOptions& post_opts) {
    check_post_points(
            X_ndim_npost_mat, post_precompute, post_opts.check_query_finite, "X_ndim_npost_mat", "GpPosterior::eval");
    // Nothing asked for, nothing to build.
    if (is_empty_request(post_opts)) return PosteriorResult{};
    check_posterior_request(post_opts, post_precompute);

    const arma::uword n_post = X_ndim_npost_mat.n_cols;
    const arma::uword n_post_block =
            calc_n_post_block(static_cast<arma::uword>(post_precompute.kern_mat_row_layout.n_row()));
    if (!forms_cross_cov_batch(post_opts, post_precompute))
        return eval_precompute_batch(kern_fun, post_precompute, X_ndim_npost_mat, post_opts);
    const ScopedThreadLimit thread_limit(calc_n_thread_post_var(
            static_cast<std::ptrdiff_t>(post_precompute.kern_mat_row_layout.n_row() * std::min(n_post, n_post_block))));
    if (n_post <= n_post_block) return eval_precompute_batch(kern_fun, post_precompute, X_ndim_npost_mat, post_opts);
    return eval_precompute_in_blocks(kern_fun, post_precompute, X_ndim_npost_mat, post_opts, n_post_block);
}

// The query with PosteriorOptions::check_query_finite cleared. A point that is not finite is evaluated at the kernel's
// center, so no NaN reaches the arithmetic or the postcondition, then its fields are overwritten with NaN: evaluated
// as it is, a stationary kernel would give it the prior, which passes for a prediction. The points are copied only
// when one is not finite.
inline PosteriorResult eval_precompute_non_finite_as_nan(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::mat& X_ndim_npost_mat,
        const PosteriorOptions& post_opts) {
    std::vector<arma::uword> non_finite_idx_list;
    for (arma::uword idx_post = 0; idx_post < X_ndim_npost_mat.n_cols; ++idx_post)
        if (!X_ndim_npost_mat.col(idx_post).is_finite()) non_finite_idx_list.push_back(idx_post);
    if (non_finite_idx_list.empty()) return eval_precompute(kern_fun, post_precompute, X_ndim_npost_mat, post_opts);

    // The center has n_dim entries, so a query of the wrong width still reaches eval_precompute's own check.
    arma::mat X_finite_ndim_npost_mat = X_ndim_npost_mat;
    if (X_ndim_npost_mat.n_rows == post_precompute.x_center_vec.n_elem)
        for (const arma::uword idx_post : non_finite_idx_list)
            X_finite_ndim_npost_mat.col(idx_post) = post_precompute.x_center_vec;
    // A single column goes through the single-query path, as the caller's vector would have.
    PosteriorResult post_result = X_ndim_npost_mat.n_cols == 1
            ? eval_precompute(kern_fun, post_precompute, arma::vec(X_finite_ndim_npost_mat.col(0)), post_opts)
            : eval_precompute(kern_fun, post_precompute, X_finite_ndim_npost_mat, post_opts);

    constexpr double nan_val = std::numeric_limits<double>::quiet_NaN();
    for (const arma::uword idx_post : non_finite_idx_list) {
        if (!post_result.mean_post_vec.is_empty()) post_result.mean_post_vec(idx_post) = nan_val;
        if (!post_result.var_post_vec.is_empty()) post_result.var_post_vec(idx_post) = nan_val;
        if (!post_result.d_mean_post_d_x_post_ndim_npost_mat.is_empty())
            post_result.d_mean_post_d_x_post_ndim_npost_mat.col(idx_post).fill(nan_val);
        if (!post_result.d_var_post_d_x_post_ndim_npost_mat.is_empty())
            post_result.d_var_post_d_x_post_ndim_npost_mat.col(idx_post).fill(nan_val);
    }
    return post_result;
}

}  // namespace detail
}  // namespace gpflash
