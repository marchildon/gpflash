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
 * post_opts selects the fields to fill; the work behind an unselected one is skipped, not computed and dropped.
 */
#pragma once

#include <armadillo>
#include <utility>  // std::move

#include "gpflash/assembly/PosteriorCovariance.hpp"         // calc_cross_kern_vec, calc_cross_kern_mat
#include "gpflash/assembly/SymmetryMatrix.hpp"              // calc_mirrored_point_vec, calc_mirrored_points_mat
#include "gpflash/core/Errors.hpp"                          // ErrorInvalidInput
#include "gpflash/core/Platform.hpp"                        // GPFLASH_CHECK
#include "gpflash/inputs/HpVal.hpp"                         // calc_hp_kern_extra_ptr
#include "gpflash/kernels/KernelBase.hpp"                   // kernel::KernelBase
#include "gpflash/linear_algebra/Cholesky.hpp"              // the solve_chol_* triangular solves
#include "gpflash/posterior_cache/PosteriorPrecompute.hpp"  // PosteriorPrecompute
#include "gpflash/posterior_eval/PosteriorEval.hpp"         // the mean and variance, single and batch
#include "gpflash/posterior_eval/PosteriorGrad.hpp"         // the input-space gradients
#include "gpflash/posterior_eval/PosteriorOptions.hpp"      // PosteriorOptions, is_empty_request
#include "gpflash/posterior_eval/PosteriorResult.hpp"       // PosteriorResult, check_posterior_result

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
            static_cast<arma::uword>(post_precompute.n_dim),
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

// What the options alone cannot say: whether this precompute can serve them.
inline void check_posterior_request(const PosteriorOptions& post_opts, const PosteriorPrecompute& post_precompute) {
    if (!post_opts.return_var && !post_opts.return_var_gradient) return;
    check_has_variance_data(
            post_precompute,
            "GpPosterior::eval",
            "Clear PosteriorOptions::return_var and return_var_gradient to query the mean and its gradient, or "
            "save the file again with save_precompute's include_variance_data set.");
    if (post_opts.include_mean_model_var)
        check_has_mean_model_var_data(post_precompute, "PosteriorOptions::include_mean_model_var", "GpPosterior::eval");
}

// Whether a variance query adds the mean model variance: asked for, and a mean model with weights to carry it.
inline bool has_mean_model_var_term(const PosteriorOptions& post_opts, const PosteriorPrecompute& post_precompute) {
    return post_opts.include_mean_model_var && post_precompute.mean_model.n_basis() > 0;
}

// ── The batch cross-covariance, which the joint posterior shares ────────────

// The first stage of a batch query: the scaled query points, their squared norms, and the cross-covariance K_* against
// the training points. c^(rdot), which only the posterior gradient reads, is formed only with keep_kern_common_rdot.
struct PostCrossCovBatch {
    arma::mat Ydot_nfeature_npost_mat;
    arma::vec ydot_post_sq_norm_vec;  // (n_post)
    arma::mat K_ntrain_npost_mat;
    arma::mat kern_common_rdot_ntrain_npost_mat;         // empty without keep_kern_common_rdot
    arma::mat kern_common_rdot_mirror_ntrain_npost_mat;  // empty also without a symmetry model
};

inline PostCrossCovBatch build_post_cross_cov_batch(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::mat& X_ndim_npost_mat,
        const bool keep_kern_common_rdot) {
    const double* hp_kern_extra_ptr = calc_hp_kern_extra_ptr(post_precompute.hp_kern_extra_vec);
    PostCrossCovBatch post_cross_cov;

    // The squared norms are formed once: the cross-covariance reads them, and the variance again as the prior variance.
    post_cross_cov.Ydot_nfeature_npost_mat = calc_scaled_post_points_mat(
            kern_fun, post_precompute, X_ndim_npost_mat, post_cross_cov.ydot_post_sq_norm_vec);

    // The cross-covariance against the training points, with c^(rdot) where asked for.
    post_cross_cov.K_ntrain_npost_mat = calc_cross_kern_mat(
            kern_fun,
            post_precompute.Ydot_nfeature_ntrain_mat,
            post_precompute.ydot_train_sq_norm_vec,
            post_cross_cov.Ydot_nfeature_npost_mat,
            post_cross_cov.ydot_post_sq_norm_vec,
            hp_kern_extra_ptr,
            keep_kern_common_rdot ? &post_cross_cov.kern_common_rdot_ntrain_npost_mat : nullptr);

    // The mirrored term, against the query points' mirror images, whose squared norms are unchanged.
    if (post_precompute.symmetry_spec.is_on()) {
        const arma::mat K_mirror_ntrain_npost_mat = calc_cross_kern_mat(
                kern_fun,
                post_precompute.Ydot_nfeature_ntrain_mat,
                post_precompute.ydot_train_sq_norm_vec,
                calc_mirrored_points_mat(
                        post_cross_cov.Ydot_nfeature_npost_mat,
                        kern_fun.calc_feature_mirror_sign_vec(post_precompute.symmetry_spec.mirror_sign_vec)),
                post_cross_cov.ydot_post_sq_norm_vec,
                hp_kern_extra_ptr,
                keep_kern_common_rdot ? &post_cross_cov.kern_common_rdot_mirror_ntrain_npost_mat : nullptr);
        post_cross_cov.K_ntrain_npost_mat += post_precompute.symmetry_spec.parity_sign() * K_mirror_ntrain_npost_mat;
    }

    return post_cross_cov;
}

// The kernel k(a, c) between two sets of scaled query points, (n_a, n_c): under a symmetry model
// k_base(a, c) + parity_sign k_base(S a, c), S its mirror. c^(rdot) and its mirrored counterpart go to the out-params
// that are not null, each sized (n_a, n_c) here or already so as a view of a caller's buffer. The diagonal of a block
// of a set against itself is the caller's to set to k(x, x).
inline arma::mat calc_prior_block_mat(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::mat& Ydot_nfeature_na_mat,
        const arma::vec& ydot_a_sq_norm_vec,
        const arma::mat& Ydot_nfeature_nc_mat,
        const arma::vec& ydot_c_sq_norm_vec,
        arma::mat* kern_common_rdot_na_nc_mat_out,
        arma::mat* kern_common_rdot_mirror_na_nc_mat_out) {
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

// ── The two query entry points ───────────────────────────────────────────────

inline PosteriorResult eval_precompute(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::vec& x_post_vec,
        const PosteriorOptions& post_opts) {
    check_post_points(x_post_vec, post_precompute, post_opts.check_query_finite, "x_post_vec", "GpPosterior::eval");
    // Nothing asked for, nothing to build.
    if (is_empty_request(post_opts)) return PosteriorResult{};
    check_posterior_request(post_opts, post_precompute);

    const bool needs_gradient = post_opts.return_mean_gradient || post_opts.return_var_gradient;
    const bool needs_solve = post_opts.return_var || post_opts.return_var_gradient;
    const double* hp_kern_extra_ptr = calc_hp_kern_extra_ptr(post_precompute.hp_kern_extra_vec);

    // 1. cross-covariance k_* between the training points and this query, measured from the same center.
    const arma::vec ydot_post_vec = kern_fun.calc_scaled_feature_point_vec(
            x_post_vec, post_precompute.x_center_vec, post_precompute.hp_gamma_vec, post_precompute.hp_kern_extra_vec);
    // Formed once: the cross-covariance reads it, and stage 3 reads it again as the prior variance.
    const double ydot_post_sq_norm = arma::dot(ydot_post_vec, ydot_post_vec);
    arma::vec kern_common_rdot_post_vec;
    // Null skips c^(rdot), which only the posterior gradient reads.
    arma::vec* kern_common_rdot_post_vec_out = needs_gradient ? &kern_common_rdot_post_vec : nullptr;
    arma::vec k_post_vec = calc_cross_kern_vec(
            kern_fun,
            post_precompute.Ydot_ntrain_nfeature_mat,
            post_precompute.ydot_train_sq_norm_vec,
            ydot_post_vec,
            ydot_post_sq_norm,
            hp_kern_extra_ptr,
            kern_common_rdot_post_vec_out);
    // The mirrored term, against the query point's mirror image, whose squared norm is unchanged.
    arma::vec kern_common_rdot_mirror_post_vec;
    if (post_precompute.symmetry_spec.is_on()) {
        const arma::vec k_mirror_post_vec = calc_cross_kern_vec(
                kern_fun,
                post_precompute.Ydot_ntrain_nfeature_mat,
                post_precompute.ydot_train_sq_norm_vec,
                calc_mirrored_point_vec(
                        ydot_post_vec,
                        kern_fun.calc_feature_mirror_sign_vec(post_precompute.symmetry_spec.mirror_sign_vec)),
                ydot_post_sq_norm,
                hp_kern_extra_ptr,
                needs_gradient ? &kern_common_rdot_mirror_post_vec : nullptr);
        k_post_vec += post_precompute.symmetry_spec.parity_sign() * k_mirror_post_vec;
    }

    // 2. mean: the prior mean at this query, plus one dot against the fit-time residual solve.
    PosteriorResult post_result;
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
        if (post_opts.return_var_gradient) {
            // The mean model variance's training-point term, -2 sigma_k^2 (Sigma^-1 Basis s)^T d(k_*)/d(x'), s = Zt^-1
            // u, joins q_sigma's solve: it becomes Sigma^-1 (k_* + Basis s / sigma_k^2), so the back solve below serves
            // both.
            if (!mean_model_var_coef_vec.is_empty())
                lin_sol_L_k_post_vec += (1.0 / post_precompute.hp_sig2_k)
                        * (post_precompute.lin_sol_L_Basis_ntrain_nbasis_mat * mean_model_var_coef_vec);
            // Dead after the variance dot, so the back solve runs in place: no second buffer.
            solve_chol_transpose_vec_inplace(post_precompute.L_Sigma_factor, lin_sol_L_k_post_vec);
            lin_sol_sigma_k_post_vec = std::move(lin_sol_L_k_post_vec);
        }
    }

    // 4. gradients, one quantity per call. Each comes back (n_dim), the n_post == 1 case of the field.
    if (post_opts.return_mean_gradient)
        post_result.d_mean_post_d_x_post_ndim_npost_mat = calc_d_mean_post_d_x_post_vec(
                kern_fun,
                post_precompute,
                x_post_vec,
                ydot_post_vec,
                kern_common_rdot_post_vec,
                kern_common_rdot_mirror_post_vec);
    if (post_opts.return_var_gradient) {
        post_result.d_var_post_d_x_post_ndim_npost_mat = calc_d_var_post_d_x_post_vec(
                kern_fun,
                post_precompute,
                ydot_post_vec,
                kern_common_rdot_post_vec,
                kern_common_rdot_mirror_post_vec,
                lin_sol_sigma_k_post_vec);
        // The mean model variance's basis term, 2 d(basis(x')^T s)/d(x').
        if (!mean_model_var_coef_vec.is_empty())
            post_precompute.mean_model.add_d_mean_model_var_basis_term_d_x_post_inplace(
                    x_post_vec, 2.0 * mean_model_var_coef_vec, post_result.d_var_post_d_x_post_ndim_npost_mat);
    }

    GPFLASH_CHECK(check_posterior_result(post_result, "eval_precompute"));
    return post_result;
}

// Batch counterpart, on DGEMM and DTRSM.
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

    const bool needs_gradient = post_opts.return_mean_gradient || post_opts.return_var_gradient;
    const bool needs_solve = post_opts.return_var || post_opts.return_var_gradient;
    const double* hp_kern_extra_ptr = calc_hp_kern_extra_ptr(post_precompute.hp_kern_extra_vec);

    // Without the variance, the queries go in blocks (PosteriorEval.hpp), except for a symmetry model.
    if (!needs_solve && !post_precompute.symmetry_spec.is_on()) {
        PosteriorResult post_result;
        arma::vec mean_post_vec = calc_mean_post_val_vec_in_blocks(
                kern_fun,
                post_precompute,
                X_ndim_npost_mat,
                hp_kern_extra_ptr,
                post_opts.return_mean_gradient ? &post_result.d_mean_post_d_x_post_ndim_npost_mat : nullptr);
        if (post_opts.return_mean) post_result.mean_post_vec = std::move(mean_post_vec);
        GPFLASH_CHECK(check_posterior_result(post_result, "eval_precompute"));
        return post_result;
    }

    // 1. cross-covariance K_* for every query at once, with c^(rdot) when the posterior gradient will read it.
    PostCrossCovBatch post_cross_cov =
            build_post_cross_cov_batch(kern_fun, post_precompute, X_ndim_npost_mat, needs_gradient);
    const arma::mat& Ydot_nfeature_npost_mat = post_cross_cov.Ydot_nfeature_npost_mat;
    const arma::vec& ydot_post_sq_norm_vec = post_cross_cov.ydot_post_sq_norm_vec;
    const arma::mat& kern_common_rdot_ntrain_npost_mat = post_cross_cov.kern_common_rdot_ntrain_npost_mat;
    const arma::mat& kern_common_rdot_mirror_ntrain_npost_mat = post_cross_cov.kern_common_rdot_mirror_ntrain_npost_mat;
    arma::mat& K_ntrain_npost_mat = post_cross_cov.K_ntrain_npost_mat;

    // 2. means: the prior mean at every query, plus one DGEMV.
    PosteriorResult post_result;
    if (post_opts.return_mean)
        post_result.mean_post_vec = calc_mean_post_val_vec(post_precompute, X_ndim_npost_mat, K_ntrain_npost_mat);

    // 3. variances, one triangular solve over all the columns.
    arma::mat lin_sol_sigma_K_ntrain_npost_mat;
    // mean_model_var_coef_nbasis_npost_mat memory: IN L_Zt^-1 u, OUT s = Zt^-1 u, one column per query.
    arma::mat mean_model_var_coef_nbasis_npost_mat;
    if (needs_solve) {
        // K_ntrain_npost_mat is dead once the means have read it, so it becomes the solve's buffer.
        arma::mat lin_sol_L_K_ntrain_npost_mat = std::move(K_ntrain_npost_mat);
        solve_chol_forward_mat_inplace(post_precompute.L_Sigma_factor, lin_sol_L_K_ntrain_npost_mat);
        // The mean model variances, as in the single query.
        arma::vec mean_model_var_post_vec;
        if (has_mean_model_var_term(post_opts, post_precompute)) {
            mean_model_var_coef_nbasis_npost_mat = calc_lin_sol_L_mean_model_gram_basis_residual_mat(
                    post_precompute, X_ndim_npost_mat, lin_sol_L_K_ntrain_npost_mat);
            mean_model_var_post_vec = arma::sum(arma::square(mean_model_var_coef_nbasis_npost_mat), 0).t();
            solve_chol_transpose_mat_inplace(
                    post_precompute.L_mean_model_gram_mat_lower, mean_model_var_coef_nbasis_npost_mat);
        }
        if (post_opts.return_var) {
            const arma::vec kern_diag_val_vec = calc_kern_diag_post_val_vec(
                    kern_fun, post_precompute, Ydot_nfeature_npost_mat, ydot_post_sq_norm_vec, hp_kern_extra_ptr);
            post_result.var_post_vec = calc_var_post_val_vec(
                    post_precompute, kern_diag_val_vec, lin_sol_L_K_ntrain_npost_mat, mean_model_var_post_vec);
        }
        if (post_opts.return_var_gradient) {
            // The mean model variance's training-point term joins the solve, as in the single query.
            if (!mean_model_var_coef_nbasis_npost_mat.is_empty())
                lin_sol_L_K_ntrain_npost_mat += (1.0 / post_precompute.hp_sig2_k)
                        * (post_precompute.lin_sol_L_Basis_ntrain_nbasis_mat * mean_model_var_coef_nbasis_npost_mat);
            // In place: the forward half is dead once the variance above has read it.
            solve_chol_transpose_mat_inplace(post_precompute.L_Sigma_factor, lin_sol_L_K_ntrain_npost_mat);
            lin_sol_sigma_K_ntrain_npost_mat = std::move(lin_sol_L_K_ntrain_npost_mat);
        }
    }

    // 4. gradients, one quantity per call.
    if (post_opts.return_mean_gradient)
        post_result.d_mean_post_d_x_post_ndim_npost_mat = calc_d_mean_post_d_x_post_batch_mat(
                kern_fun,
                post_precompute,
                X_ndim_npost_mat,
                Ydot_nfeature_npost_mat,
                kern_common_rdot_ntrain_npost_mat,
                kern_common_rdot_mirror_ntrain_npost_mat);
    if (post_opts.return_var_gradient) {
        post_result.d_var_post_d_x_post_ndim_npost_mat = calc_d_var_post_d_x_post_batch_mat(
                kern_fun,
                post_precompute,
                Ydot_nfeature_npost_mat,
                kern_common_rdot_ntrain_npost_mat,
                kern_common_rdot_mirror_ntrain_npost_mat,
                std::move(lin_sol_sigma_K_ntrain_npost_mat));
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

}  // namespace detail
}  // namespace gpflash
