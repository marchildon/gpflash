/**
 * JointPosterior.hpp -- the joint posterior of groups of query points, and its gradient with respect to them.
 *
 * The points come as an (n_dim, n_joint, n_group) cube of groups, each group's posterior joint; a matrix is one group.
 * Shared points lead every group: one set, or an (n_dim, n_shared, n_set) cube of sets, group g reading set
 * g / (n_group / n_set). For points a and c of one group, with k_a = k(X_train, x_a), v_res = Sigma^-1 (f_data_train -
 * Basis hp_beta_vec), and k the symmetry model's kernel where one is on:
 *
 *     mean_a = basis(x_a)^T hp_beta_vec + sigma_k^2 k_a^T v_res
 *     cov_ac = sigma_k^2 ( k(x_a, x_c) - sigma_k^2 (L_Sigma^-1 k_a)^T (L_Sigma^-1 k_c) ) + eta_g [a == c]
 *     eta_g  = sigma_k^2 sum_a b(x_a) / (cond_max - 1)
 *
 * with b(x) = k(x, x), or k_base(x, x) + |k_base(S x, x)| under a symmetry model with mirror S. Since b(x) >= k(x, x)
 * and b > 0, eta_g bounds the covariance's condition number by cond_max, also for coincident points or points on an
 * odd model's mirror plane. JointPosteriorOptions::add_cov_nugget turns it off.
 *
 * The gradient. Given an objective's derivatives g with respect to the means and G with respect to the covariances, Gs
 * the symmetric part of G, its derivative with respect to point a of a group is
 *
 *     g_a d(basis(x_a)^T hp_beta_vec)/d(x_a)
 *       + sigma_k^2 sum_i u_ia d(k(x_i, x_a))/d(x_a)       over the training points i
 *       + sigma_k^2 sum_c 2 Gs_ca d(k(x_c, x_a))/d(x_a)    over the group's points c, a included
 *       + tr(G) sigma_k^2 / (cond_max - 1) d(b(x_a))/d(x_a)
 *
 * with u_a = g_a v_res - 2 sigma_k^2 (Sigma^-1 K_* Gs)_a. Both sums are q^T H^(r) products (PosteriorGrad.hpp).
 *
 * In a gradient-enhanced model k_a has its n_row rows, so the sum over the training points is the kernel's
 * (d(k_a)/d(x_a))^T u_a, as in PosteriorGrad.hpp. The query points carry no derivative rows, so k(x_c, x_a) and the sum
 * over the group's points stay on values.
 *
 * With JointPosteriorOptions::include_mean_model_var, and v_a = L_Zt^-1 (basis(x_a) - sigma_k^2 Basis^T Sigma^-1 k_a)
 * as in PosteriorEval.hpp,
 *
 *     cov_ac += v_a^T v_c,   sum_a b(x_a) += sum_a ||v_a||^2 / sigma_k^2
 *
 * and the gradient adds 2 d(basis(x_a)^T s_a)/d(x_a) and u_a -= 2 Sigma^-1 Basis s_a, with s_a = L_Zt^-T w_a and
 * w_a = sum_c Gs_ac v_c + tr(G) v_a / (cond_max - 1), summed over the groups that read a.
 */
#pragma once

#include <algorithm>  // std::copy
#include <armadillo>
#include <string>
#include <utility>  // std::move
#include <vector>

#include "gpflash/assembly/SymmetryMatrix.hpp"              // the mirrored points and diagonal
#include "gpflash/core/Errors.hpp"                          // ErrorInvalidInput, the checks
#include "gpflash/core/Platform.hpp"                        // ScopedThreadLimit
#include "gpflash/inputs/HpVal.hpp"                         // calc_hp_kern_extra_ptr
#include "gpflash/kernels/KernelBase.hpp"                   // kernel::KernelBase
#include "gpflash/linear_algebra/Cholesky.hpp"              // the solve_chol_* triangular solves
#include "gpflash/posterior_cache/PosteriorPrecompute.hpp"  // PosteriorPrecompute
#include "gpflash/posterior_eval/PosteriorEval.hpp"         // calc_mean_post_val_vec, calc_kern_diag_post_val_vec
#include "gpflash/posterior_eval/PosteriorGrad.hpp"         // the q^T H^(r) products and the kernel's
#include "gpflash/posterior_eval/PosteriorQuery.hpp"        // the query checks, the cross-covariances

namespace gpflash {

struct JointPosteriorOptions {
    bool keep_grad_data = true;  // keep what the gradient reads; clear it if no gradient will follow
    bool add_cov_nugget = true;  // add eta_g to each covariance's diagonal; clear it for the exact covariance
    // Return each covariance in blocks, the shared block once rather than in every group, with eta_g in cov_eta_vec
    // rather than added. Only with one set of shared points.
    bool return_cov_blocks = false;
    // Add the mean model variance, the uncertainty in the mean model weights (file header, and
    // PosteriorOptions::include_mean_model_var, which it matches). Off by default.
    bool include_mean_model_var = false;
};

// A group's n_group_point = n_shared + n_joint points are the shared points, which lead every group, then its joint
// points, the n_joint X_ndim_njoint_ngroup_cube gives it. Its posterior is joint over all of them.
struct JointPosteriorResult {
    arma::mat mean_ngrouppoint_ngroup_mat;               // (n_group_point, n_group), column g the means of group g
    arma::cube cov_ngrouppoint_ngrouppoint_ngroup_cube;  // (n_group_point, n_group_point, n_group), slice g group g's
    arma::vec cov_eta_vec;                               // (n_group) group g's nugget eta_g; 0 without add_cov_nugget

    // With return_cov_blocks, the covariances in blocks; cov_ngrouppoint_ngrouppoint_ngroup_cube is then empty.
    arma::mat cov_shared_nshared_nshared_mat;                // (n_shared, n_shared), the same in every group
    arma::cube cov_shared_joint_nshared_njoint_ngroup_cube;  // (n_shared, n_joint, n_group)
    arma::cube cov_joint_njoint_njoint_ngroup_cube;          // (n_joint, n_joint, n_group)
};

// An objective's derivative with respect to the query points. Each shared set's sums over the groups that read it.
struct JointPosteriorGrad {
    arma::mat d_obj_d_x_shared_ndim_nshared_mat;        // (n_dim, n_shared n_set), set s's columns from s n_shared on
    arma::cube d_obj_d_x_post_ndim_njoint_ngroup_cube;  // (n_dim, n_joint, n_group)
};

// One joint posterior evaluation. It points into the posterior that built it, so it must not outlive it.
//
// The unique points, every shared set then every group's joint points, are held once each. The cross-covariance and its
// triangular solve are computed once, and each shared set's block once; per group, only the blocks with its joint
// points.
class JointPosteriorEval {
   public:
    // GpPosterior::eval_joint_post builds this, with the cond_max the posterior was fitted with. The shared sets'
    // cube may have no columns; n_set must divide n_group.
    JointPosteriorEval(
            const kernel::KernelBase& kern_fun,
            const detail::PosteriorPrecompute& post_precompute,
            const arma::cube& X_shared_ndim_nshared_nset_cube,
            const arma::cube& X_ndim_njoint_ngroup_cube,
            double cond_max,
            const JointPosteriorOptions& joint_post_opts);

    // One set of shared points, which every group reads, viewed as a one-set cube without a copy.
    // X_shared_ndim_nshared_mat may have no columns.
    JointPosteriorEval(
            const kernel::KernelBase& kern_fun,
            const detail::PosteriorPrecompute& post_precompute,
            const arma::mat& X_shared_ndim_nshared_mat,
            const arma::cube& X_ndim_njoint_ngroup_cube,
            const double cond_max,
            const JointPosteriorOptions& joint_post_opts)
            : JointPosteriorEval(
                    kern_fun,
                    post_precompute,
                    arma::cube(
                            const_cast<double*>(X_shared_ndim_nshared_mat.memptr()),
                            X_shared_ndim_nshared_mat.n_rows,
                            X_shared_ndim_nshared_mat.n_cols,
                            /*n_slices=*/1,
                            /*copy_aux_mem=*/false,
                            /*strict=*/true),
                    X_ndim_njoint_ngroup_cube,
                    cond_max,
                    joint_post_opts) {}

    // Without shared points.
    JointPosteriorEval(
            const kernel::KernelBase& kern_fun,
            const detail::PosteriorPrecompute& post_precompute,
            const arma::cube& X_ndim_njoint_ngroup_cube,
            const double cond_max,
            const JointPosteriorOptions& joint_post_opts)
            : JointPosteriorEval(
                    kern_fun,
                    post_precompute,
                    arma::cube(X_ndim_njoint_ngroup_cube.n_rows, 0, 1),
                    X_ndim_njoint_ngroup_cube,
                    cond_max,
                    joint_post_opts) {}

    const JointPosteriorResult& result() const { return joint_post_result_; }

    // The result moved out, without a copy, for a caller done with the evaluation:
    // std::move(joint_post_eval).to_result().
    JointPosteriorResult to_result() && { return std::move(joint_post_result_); }

    // The objective's derivative with respect to every query point, from its derivatives with respect to the means,
    // (n_shared + n_joint, n_group), and the covariances, (n_shared + n_joint, n_shared + n_joint, n_group).
    JointPosteriorGrad calc_d_obj_d_x_post(
            const arma::mat& d_obj_d_mean_ngrouppoint_ngroup_mat,
            const arma::cube& d_obj_d_cov_ngrouppoint_ngrouppoint_ngroup_cube) const;

    // The same for an evaluation with return_cov_blocks, from the derivatives with respect to its returned blocks: the
    // shared block, each shared-by-joint block (standing for its transpose too), each joint block, and the nuggets
    // (n_group).
    JointPosteriorGrad calc_d_obj_d_x_post_blocks(
            const arma::mat& d_obj_d_mean_ngrouppoint_ngroup_mat,
            const arma::mat& d_obj_d_cov_shared_nshared_nshared_mat,
            const arma::cube& d_obj_d_cov_shared_joint_nshared_njoint_ngroup_cube,
            const arma::cube& d_obj_d_cov_joint_njoint_njoint_ngroup_cube,
            const arma::vec& d_obj_d_cov_eta_vec) const;

   private:
    // The checks every gradient form opens with: the kept data, the form matching the evaluation's, and a posterior not
    // conditioned since.
    void check_grad_call(const char* caller, bool is_blocks_form) const;

    // Both gradient forms' core, from the symmetric parts of the derivatives with respect to each block (each shared
    // set's summed over its groups, (n_shared, n_shared, n_set)) and the derivatives with respect to the nuggets.
    JointPosteriorGrad calc_d_obj_d_x_post_from_sym_blocks(
            const arma::mat& d_obj_d_mean_ngrouppoint_ngroup_mat,
            const arma::cube& d_obj_d_cov_sym_nshared_nshared_nset_sum_cube,
            const arma::cube& d_obj_d_cov_sym_nshared_njoint_ngroup_cube,
            const arma::cube& d_obj_d_cov_sym_njoint_njoint_ngroup_cube,
            const arma::vec& d_obj_d_cov_eta_vec) const;

    // The coefficients w (file header) for every unique point, (n_basis, n_unique): v contracted with the symmetric
    // blocks, summed over the groups that read each point, plus the nugget's tr(G) v / (cond_max - 1).
    arma::mat calc_mean_model_var_coef_mat(
            const arma::cube& d_obj_d_cov_sym_nshared_nshared_nset_sum_cube,
            const arma::cube& d_obj_d_cov_sym_nshared_njoint_ngroup_cube,
            const arma::cube& d_obj_d_cov_sym_njoint_njoint_ngroup_cube,
            const arma::rowvec& d_obj_d_cov_eta_unique_row) const;

    // detail::calc_prior_block_mat between two spans of the unique points, its c^(rdot) and its mirrored term's
    // written to the out buffers that are not null. The mirror is taken of the a points.
    arma::mat calc_prior_block_mat(
            const arma::span& a_span,
            const arma::span& c_span,
            double* kern_common_rdot_na_nc_ptr_out,
            double* kern_common_rdot_mirror_na_nc_ptr_out) const;

    // The unique points of a span with the signs of the mirror's flipped dimensions reversed.
    arma::mat calc_mirrored_points_mat(const arma::span& col_span) const;

    // A span of a matrix's columns, or of a vector, as a matrix or vector of its own without a copy: what the kernel's
    // batch routines take, since an Armadillo subview passed as a matrix is copied.
    static arma::mat cols_view(const arma::mat& mat, const arma::span& col_span) {
        return arma::mat(
                const_cast<double*>(mat.colptr(col_span.a)),
                mat.n_rows,
                col_span.b - col_span.a + 1,
                /*copy_aux_mem=*/false,
                /*strict=*/true);
    }
    // A cube as an (n_rows, n_cols n_slices) matrix without a copy, the same memory: slice g is its columns from
    // g n_cols on.
    static arma::mat cube_as_mat(const arma::cube& cube) {
        return arma::mat(
                const_cast<double*>(cube.memptr()),
                cube.n_rows,
                cube.n_cols * cube.n_slices,
                /*copy_aux_mem=*/false,
                /*strict=*/true);
    }
    static arma::vec subvec_view(const arma::vec& vec, const arma::span& span) {
        return arma::vec(
                const_cast<double*>(vec.memptr() + span.a),
                span.b - span.a + 1,
                /*copy_aux_mem=*/false,
                /*strict=*/true);
    }

    // Spans of the unique points: shared set i_set's, group i_group's joint points, and the joint points of all set
    // i_set's groups. Within each group's (n_shared + n_joint) block, block_shared_span is the shared points' rows or
    // columns and block_joint_span the group's joint points. Empty spans are never formed.
    arma::span shared_span(const arma::uword i_set) const {
        return arma::span(i_set * n_shared_, (i_set + 1) * n_shared_ - 1);
    }
    arma::span joint_span(const int i_group) const {
        const arma::uword first_col = n_shared_ * n_set_ + static_cast<arma::uword>(i_group) * n_joint_;
        return arma::span(first_col, first_col + n_joint_ - 1);
    }
    arma::span set_joint_span(const arma::uword i_set) const {
        const auto first_group = static_cast<int>(i_set * n_group_per_set_);
        return arma::span(
                joint_span(first_group).a, joint_span(first_group + static_cast<int>(n_group_per_set_) - 1).b);
    }
    arma::uword set_of_group(const int i_group) const { return static_cast<arma::uword>(i_group) / n_group_per_set_; }
    arma::span block_shared_span() const { return arma::span(0, n_shared_ - 1); }
    arma::span block_joint_span() const { return arma::span(n_shared_, n_shared_ + n_joint_ - 1); }

    const kernel::KernelBase* kern_fun_ptr_;
    const detail::PosteriorPrecompute* post_precompute_ptr_;
    arma::uword n_shared_ = 0;  // per set
    arma::uword n_set_ = 1;
    arma::uword n_joint_ = 0;
    int n_group_ = 0;
    arma::uword n_group_per_set_ = 0;
    double cond_max_ = 0.0;
    JointPosteriorOptions joint_post_opts_;
    JointPosteriorResult joint_post_result_;

    // Over the unique points, kept for the posterior gradient, only with keep_grad_data. The mirrored factors
    // are empty without a symmetry model.
    arma::mat X_ndim_nunique_mat_;
    arma::mat Ydot_nfeature_nunique_mat_;
    arma::vec ydot_unique_sq_norm_vec_;
    arma::mat lin_sol_sigma_K_nrow_nunique_mat_;  // Sigma^-1 K_*
    // With the mean model variance: v (file header) per unique point. Empty without it.
    arma::mat lin_sol_L_mean_model_gram_basis_residual_nbasis_nunique_mat_;
    arma::mat kern_common_rdot_ntrain_nunique_mat_;
    arma::mat kern_common_rdot_mirror_ntrain_nunique_mat_;
    // Empty for a gradient-free model.
    arma::mat kern_common_rdot2_ntrain_nunique_mat_;
    arma::mat kern_common_rdot2_mirror_ntrain_nunique_mat_;
    // Among the query points: each set's shared block, each group's shared-by-joint block and each group's joint block.
    arma::cube kern_common_rdot_nshared_nshared_nset_cube_;
    arma::cube kern_common_rdot_mirror_nshared_nshared_nset_cube_;
    arma::cube kern_common_rdot_nshared_njoint_ngroup_cube_;
    arma::cube kern_common_rdot_mirror_nshared_njoint_ngroup_cube_;
    arma::cube kern_common_rdot_njoint_njoint_ngroup_cube_;
    arma::cube kern_common_rdot_mirror_njoint_njoint_ngroup_cube_;
};

inline JointPosteriorEval::JointPosteriorEval(
        const kernel::KernelBase& kern_fun,
        const detail::PosteriorPrecompute& post_precompute,
        const arma::cube& X_shared_ndim_nshared_nset_cube,
        const arma::cube& X_ndim_njoint_ngroup_cube,
        const double cond_max,
        const JointPosteriorOptions& joint_post_opts)
        : kern_fun_ptr_(&kern_fun),
          post_precompute_ptr_(&post_precompute),
          n_shared_(X_shared_ndim_nshared_nset_cube.n_cols),
          n_set_(X_shared_ndim_nshared_nset_cube.n_cols > 0 ? X_shared_ndim_nshared_nset_cube.n_slices : 1),
          n_joint_(X_ndim_njoint_ngroup_cube.n_cols),
          n_group_(static_cast<int>(X_ndim_njoint_ngroup_cube.n_slices)),
          cond_max_(cond_max),
          joint_post_opts_(joint_post_opts) {
    const char* caller = "GpPosterior::eval_joint_post";
    if (n_group_ == 0 || n_shared_ + n_joint_ == 0)
        throw ErrorInvalidInput(detail::error_prefix(caller, "X_ndim_njoint_ngroup_cube") + " has no points.");
    if (n_shared_ > 0 && X_shared_ndim_nshared_nset_cube.n_rows != X_ndim_njoint_ngroup_cube.n_rows)
        throw ErrorInvalidInput(
                detail::error_prefix(caller, "X_shared_ndim_nshared_nset_cube") + " has "
                + std::to_string(X_shared_ndim_nshared_nset_cube.n_rows) + " rows, but the groups' points have "
                + std::to_string(X_ndim_njoint_ngroup_cube.n_rows) + ".");
    const auto n_group = static_cast<arma::uword>(n_group_);
    if (n_set_ == 0 || n_group % n_set_ != 0)
        throw ErrorInvalidInput(
                detail::error_prefix(caller, "X_shared_ndim_nshared_nset_cube") + " has " + std::to_string(n_set_)
                + " sets, which must divide the " + std::to_string(n_group) + " groups.");
    if (n_set_ > 1 && joint_post_opts.return_cov_blocks)
        throw ErrorInvalidInput(
                detail::error_prefix(caller, "X_shared_ndim_nshared_nset_cube")
                + " has several sets; return_cov_blocks takes one.");
    n_group_per_set_ = n_group / n_set_;

    // The unique points: every shared set's, then the cube's, group after group. Without shared points, the cube's
    // alone, whatever the empty shared cube's row count.
    const arma::mat X_joint_ndim_nalljoint_mat = cube_as_mat(X_ndim_njoint_ngroup_cube);
    arma::mat X_shared_joint_ndim_nunique_mat;
    if (n_shared_ > 0)
        X_shared_joint_ndim_nunique_mat =
                arma::join_horiz(cube_as_mat(X_shared_ndim_nshared_nset_cube), X_joint_ndim_nalljoint_mat);
    const arma::mat& X_ndim_nunique_mat = n_shared_ > 0 ? X_shared_joint_ndim_nunique_mat : X_joint_ndim_nalljoint_mat;
    // As in eval's batch query, so the two round alike.
    const ScopedThreadLimit thread_limit(
            calc_n_thread_post_var(static_cast<std::ptrdiff_t>(post_precompute.n_row() * X_ndim_nunique_mat.n_cols)));
    // Each input under its own name, so a bad point is reported where the caller passed it.
    if (n_shared_ > 0)
        detail::check_post_points(
                cube_as_mat(X_shared_ndim_nshared_nset_cube),
                post_precompute,
                /*check_finite=*/true,
                "X_shared_ndim_nshared_nset_cube",
                caller);
    detail::check_post_points(
            X_joint_ndim_nalljoint_mat, post_precompute, /*check_finite=*/true, "X_ndim_njoint_ngroup_cube", caller);
    detail::check_has_variance_data(
            post_precompute, caller, "Save the file again with save_precompute's include_variance_data set.");
    if (joint_post_opts.include_mean_model_var)
        detail::check_has_mean_model_var_data(post_precompute, "JointPosteriorOptions::include_mean_model_var", caller);
    if (joint_post_opts.add_cov_nugget) detail::check_finite_above_val(cond_max, 1.0, "cond_max", caller);
    const bool has_mean_model_var_term =
            joint_post_opts.include_mean_model_var && post_precompute.mean_model.n_basis() > 0;

    const bool keep_grad_data = joint_post_opts.keep_grad_data;
    const bool keep_kern_common_rdot_mirror = keep_grad_data && post_precompute.symmetry_spec.is_on();
    const double hp_sig2_k = post_precompute.hp_sig2_k;
    const arma::uword n_group_point = n_shared_ + n_joint_;

    // 1. The cross-covariance against the training points, and the means, over the unique points.
    detail::PostCrossCovBatch post_cross_cov =
            detail::build_post_cross_cov_batch(kern_fun, post_precompute, X_ndim_nunique_mat, keep_grad_data);
    const arma::vec mean_unique_vec =
            detail::calc_mean_post_val_vec(post_precompute, X_ndim_nunique_mat, post_cross_cov.K_nrow_npost_mat);
    joint_post_result_.mean_ngrouppoint_ngroup_mat.set_size(n_group_point, n_group);
    for (int i_group = 0; i_group < n_group_; ++i_group) {
        if (n_shared_ > 0)
            joint_post_result_.mean_ngrouppoint_ngroup_mat(block_shared_span(), i_group) =
                    mean_unique_vec(shared_span(set_of_group(i_group)));
        if (n_joint_ > 0)
            joint_post_result_.mean_ngrouppoint_ngroup_mat(block_joint_span(), i_group) =
                    mean_unique_vec(joint_span(i_group));
    }

    // 2. One forward solve over the unique points, in place of K_*.
    arma::mat lin_sol_L_K_nrow_nunique_mat = std::move(post_cross_cov.K_nrow_npost_mat);
    detail::solve_chol_forward_mat_inplace(post_precompute.L_Sigma_factor, lin_sol_L_K_nrow_nunique_mat);

    // The mean model variance's v (file header) over the unique points, off that solve.
    arma::mat lin_sol_L_mean_model_gram_basis_residual_nbasis_nunique_mat;
    if (has_mean_model_var_term)
        lin_sol_L_mean_model_gram_basis_residual_nbasis_nunique_mat =
                detail::calc_lin_sol_L_mean_model_gram_basis_residual_mat(
                        post_precompute, X_ndim_nunique_mat, lin_sol_L_K_nrow_nunique_mat);

    // The scaled points stay with the evaluation: every prior block reads them, and so does the gradient.
    Ydot_nfeature_nunique_mat_ = std::move(post_cross_cov.Ydot_nfeature_npost_mat);
    ydot_unique_sq_norm_vec_ = std::move(post_cross_cov.ydot_post_sq_norm_vec);

    // k(x, x), and b(x), the nugget's bound on it. Under a symmetry model they are k_base(x, x) plus the mirrored
    // diagonal k_base(S x, x), signed by the parity for k and in absolute value for b.
    const double* hp_kern_extra_ptr = detail::calc_hp_kern_extra_ptr(post_precompute.hp_kern_extra_vec);
    arma::vec kern_diag_unique_vec = kern_fun.calc_kern_diag_val_vec(ydot_unique_sq_norm_vec_, hp_kern_extra_ptr);
    arma::vec cov_eta_bound_unique_vec;
    if (joint_post_opts.add_cov_nugget) cov_eta_bound_unique_vec = kern_diag_unique_vec;
    if (post_precompute.symmetry_spec.is_on()) {
        const arma::vec kern_mirror_diag_unique_vec = detail::calc_symmetry_kern_mirror_diag_val_vec(
                kern_fun, Ydot_nfeature_nunique_mat_, post_precompute.symmetry_spec, hp_kern_extra_ptr);
        kern_diag_unique_vec += post_precompute.symmetry_spec.parity_sign() * kern_mirror_diag_unique_vec;
        if (joint_post_opts.add_cov_nugget) cov_eta_bound_unique_vec += arma::abs(kern_mirror_diag_unique_vec);
    }
    // The mean model variance's share of b, ||v_a||^2 / sigma_k^2, as eta_g multiplies the sum by sigma_k^2.
    if (joint_post_opts.add_cov_nugget && has_mean_model_var_term)
        cov_eta_bound_unique_vec +=
                arma::sum(arma::square(lin_sol_L_mean_model_gram_basis_residual_nbasis_nunique_mat), 0).t() / hp_sig2_k;

    // 3. The covariances, block by block: sigma_k^2 (k(a, c) - sigma_k^2 (L^-1 k_a)^T (L^-1 k_c)), in place of k(a, c),
    // plus v_a^T v_c with the mean model variance.
    const auto calc_cov_block = [&](arma::mat&& K_na_nc_mat, const arma::span& a_span, const arma::span& c_span) {
        K_na_nc_mat -=
                hp_sig2_k * (lin_sol_L_K_nrow_nunique_mat.cols(a_span).t() * lin_sol_L_K_nrow_nunique_mat.cols(c_span));
        K_na_nc_mat *= hp_sig2_k;
        if (has_mean_model_var_term)
            K_na_nc_mat += lin_sol_L_mean_model_gram_basis_residual_nbasis_nunique_mat.cols(a_span).t()
                    * lin_sol_L_mean_model_gram_basis_residual_nbasis_nunique_mat.cols(c_span);
        return std::move(K_na_nc_mat);
    };

    // Each set's shared block, once. Made exactly symmetric, for a caller's Cholesky.
    std::vector<arma::mat> cov_nshared_nshared_set_mat_vec(n_set_);
    arma::vec cov_eta_bound_shared_sum_vec(n_set_, arma::fill::zeros);
    if (keep_grad_data) kern_common_rdot_nshared_nshared_nset_cube_.set_size(n_shared_, n_shared_, n_set_);
    if (keep_kern_common_rdot_mirror)
        kern_common_rdot_mirror_nshared_nshared_nset_cube_.set_size(n_shared_, n_shared_, n_set_);
    for (arma::uword i_set = 0; n_shared_ > 0 && i_set < n_set_; ++i_set) {
        const arma::span shared_cols = shared_span(i_set);
        double* kern_common_rdot_ptr = nullptr;
        double* kern_common_rdot_mirror_ptr = nullptr;
        if (keep_grad_data) kern_common_rdot_ptr = kern_common_rdot_nshared_nshared_nset_cube_.slice_memptr(i_set);
        if (keep_kern_common_rdot_mirror)
            kern_common_rdot_mirror_ptr = kern_common_rdot_mirror_nshared_nshared_nset_cube_.slice_memptr(i_set);
        arma::mat K_nshared_nshared_mat =
                calc_prior_block_mat(shared_cols, shared_cols, kern_common_rdot_ptr, kern_common_rdot_mirror_ptr);
        K_nshared_nshared_mat.diag() = kern_diag_unique_vec(shared_cols);
        arma::mat& cov_nshared_nshared_mat = cov_nshared_nshared_set_mat_vec[i_set];
        cov_nshared_nshared_mat = calc_cov_block(std::move(K_nshared_nshared_mat), shared_cols, shared_cols);
        cov_nshared_nshared_mat = 0.5 * (cov_nshared_nshared_mat + cov_nshared_nshared_mat.t());
        if (joint_post_opts.add_cov_nugget)
            cov_eta_bound_shared_sum_vec(i_set) = arma::accu(cov_eta_bound_unique_vec(shared_cols));
    }

    const bool is_blocks = joint_post_opts.return_cov_blocks;
    if (is_blocks) {
        joint_post_result_.cov_shared_nshared_nshared_mat = std::move(cov_nshared_nshared_set_mat_vec[0]);
        joint_post_result_.cov_shared_joint_nshared_njoint_ngroup_cube.set_size(n_shared_, n_joint_, n_group);
        joint_post_result_.cov_joint_njoint_njoint_ngroup_cube.set_size(n_joint_, n_joint_, n_group);
    } else {
        joint_post_result_.cov_ngrouppoint_ngrouppoint_ngroup_cube.set_size(n_group_point, n_group_point, n_group);
    }
    joint_post_result_.cov_eta_vec.zeros(n_group);
    if (keep_grad_data) {
        kern_common_rdot_nshared_njoint_ngroup_cube_.set_size(n_shared_, n_joint_, n_group);
        kern_common_rdot_njoint_njoint_ngroup_cube_.set_size(n_joint_, n_joint_, n_group);
    }
    if (keep_kern_common_rdot_mirror) {
        kern_common_rdot_mirror_nshared_njoint_ngroup_cube_.set_size(n_shared_, n_joint_, n_group);
        kern_common_rdot_mirror_njoint_njoint_ngroup_cube_.set_size(n_joint_, n_joint_, n_group);
    }

    // Each set's shared-by-joint blocks in one call, against the joint points of all its groups: (n_shared, n_joint
    // n_group) is the cubes' layout, so its c^(rdot) is written straight into the kept cubes. Group g's block is
    // columns g n_joint to (g + 1) n_joint - 1. One set's block is all of it, so it is moved rather than copied.
    arma::mat cov_nshared_nalljoint_mat;
    if (n_set_ > 1) cov_nshared_nalljoint_mat.set_size(n_shared_, n_joint_ * n_group);
    for (arma::uword i_set = 0; n_shared_ > 0 && n_joint_ > 0 && i_set < n_set_; ++i_set) {
        const arma::span set_joint_cols = set_joint_span(i_set);
        const arma::uword first_slice = i_set * n_group_per_set_;
        double* kern_common_rdot_ptr = nullptr;
        double* kern_common_rdot_mirror_ptr = nullptr;
        if (keep_grad_data)
            kern_common_rdot_ptr = kern_common_rdot_nshared_njoint_ngroup_cube_.slice_memptr(first_slice);
        if (keep_kern_common_rdot_mirror)
            kern_common_rdot_mirror_ptr = kern_common_rdot_mirror_nshared_njoint_ngroup_cube_.slice_memptr(first_slice);
        arma::mat K_nshared_nsetjoint_mat = calc_prior_block_mat(
                shared_span(i_set), set_joint_cols, kern_common_rdot_ptr, kern_common_rdot_mirror_ptr);
        arma::mat cov_nshared_nsetjoint_mat =
                calc_cov_block(std::move(K_nshared_nsetjoint_mat), shared_span(i_set), set_joint_cols);
        if (n_set_ == 1)
            cov_nshared_nalljoint_mat = std::move(cov_nshared_nsetjoint_mat);
        else
            cov_nshared_nalljoint_mat.cols(
                    set_joint_cols.a - n_shared_ * n_set_, set_joint_cols.b - n_shared_ * n_set_) =
                    cov_nshared_nsetjoint_mat;
    }
    if (is_blocks && n_shared_ > 0 && n_joint_ > 0)
        joint_post_result_.cov_shared_joint_nshared_njoint_ngroup_cube =
                arma::cube(cov_nshared_nalljoint_mat.memptr(), n_shared_, n_joint_, n_group);

    for (int i_group = 0; i_group < n_group_; ++i_group) {
        const arma::uword i_set = set_of_group(i_group);
        // In full, the group's covariance; in blocks, an empty placeholder, the blocks written below.
        arma::mat cov_placeholder_mat;
        arma::mat& cov_mat = is_blocks ? cov_placeholder_mat
                                       : joint_post_result_.cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(i_group);
        if (n_shared_ > 0 && !is_blocks)
            cov_mat(block_shared_span(), block_shared_span()) = cov_nshared_nshared_set_mat_vec[i_set];
        double cov_eta_bound_sum = cov_eta_bound_shared_sum_vec(i_set);
        if (n_joint_ > 0) {
            const arma::span joint_cols = joint_span(i_group);
            // Its c^(rdot) is written straight into the kept cubes.
            double* kern_common_rdot_ptr = nullptr;
            double* kern_common_rdot_mirror_ptr = nullptr;
            if (keep_grad_data)
                kern_common_rdot_ptr = kern_common_rdot_njoint_njoint_ngroup_cube_.slice_memptr(i_group);
            if (keep_kern_common_rdot_mirror)
                kern_common_rdot_mirror_ptr = kern_common_rdot_mirror_njoint_njoint_ngroup_cube_.slice_memptr(i_group);
            arma::mat K_njoint_njoint_mat =
                    calc_prior_block_mat(joint_cols, joint_cols, kern_common_rdot_ptr, kern_common_rdot_mirror_ptr);
            K_njoint_njoint_mat.diag() = kern_diag_unique_vec(joint_cols);
            arma::mat cov_njoint_njoint_mat = calc_cov_block(std::move(K_njoint_njoint_mat), joint_cols, joint_cols);
            if (is_blocks)
                joint_post_result_.cov_joint_njoint_njoint_ngroup_cube.slice(i_group) =
                        0.5 * (cov_njoint_njoint_mat + cov_njoint_njoint_mat.t());
            else
                cov_mat(block_joint_span(), block_joint_span()) =
                        0.5 * (cov_njoint_njoint_mat + cov_njoint_njoint_mat.t());
            if (joint_post_opts.add_cov_nugget) cov_eta_bound_sum += arma::accu(cov_eta_bound_unique_vec(joint_cols));

            if (n_shared_ > 0 && !is_blocks) {
                const arma::uword col_first = static_cast<arma::uword>(i_group) * n_joint_;
                const auto cov_nshared_njoint_view =
                        cov_nshared_nalljoint_mat.cols(col_first, col_first + n_joint_ - 1);
                cov_mat(block_shared_span(), block_joint_span()) = cov_nshared_njoint_view;
                cov_mat(block_joint_span(), block_shared_span()) = cov_nshared_njoint_view.t();
            }
        }

        if (joint_post_opts.add_cov_nugget) {
            const double cov_eta = hp_sig2_k * cov_eta_bound_sum / (cond_max - 1.0);
            if (!is_blocks) cov_mat.diag() += cov_eta;
            joint_post_result_.cov_eta_vec(i_group) = cov_eta;
        }
    }

    // 4. For the posterior gradient, the back half of the solve, in place, giving Sigma^-1 K_*.
    if (keep_grad_data) {
        detail::solve_chol_transpose_mat_inplace(post_precompute.L_Sigma_factor, lin_sol_L_K_nrow_nunique_mat);
        lin_sol_sigma_K_nrow_nunique_mat_ = std::move(lin_sol_L_K_nrow_nunique_mat);
        // With shared points the joined copy is the evaluation's own, so it is moved.
        if (n_shared_ > 0)
            X_ndim_nunique_mat_ = std::move(X_shared_joint_ndim_nunique_mat);
        else
            X_ndim_nunique_mat_ = X_joint_ndim_nalljoint_mat;
        kern_common_rdot_ntrain_nunique_mat_ = std::move(post_cross_cov.kern_common_rdot_ntrain_npost_mat);
        kern_common_rdot_mirror_ntrain_nunique_mat_ =
                std::move(post_cross_cov.kern_common_rdot_mirror_ntrain_npost_mat);
        kern_common_rdot2_ntrain_nunique_mat_ = std::move(post_cross_cov.kern_common_rdot2_ntrain_npost_mat);
        kern_common_rdot2_mirror_ntrain_nunique_mat_ =
                std::move(post_cross_cov.kern_common_rdot2_mirror_ntrain_npost_mat);
        // The mean model variance's v.
        if (has_mean_model_var_term)
            lin_sol_L_mean_model_gram_basis_residual_nbasis_nunique_mat_ =
                    std::move(lin_sol_L_mean_model_gram_basis_residual_nbasis_nunique_mat);
    } else {
        // Nothing will be differentiated, so the scaled points are freed.
        Ydot_nfeature_nunique_mat_.reset();
        ydot_unique_sq_norm_vec_.reset();
    }
}

inline arma::mat JointPosteriorEval::calc_mirrored_points_mat(const arma::span& col_span) const {
    return detail::calc_mirrored_points_mat(
            cols_view(Ydot_nfeature_nunique_mat_, col_span),
            kern_fun_ptr_->calc_feature_mirror_sign_vec(post_precompute_ptr_->symmetry_spec.mirror_sign_vec));
}

inline arma::mat JointPosteriorEval::calc_prior_block_mat(
        const arma::span& a_span,
        const arma::span& c_span,
        double* kern_common_rdot_na_nc_ptr_out,
        double* kern_common_rdot_mirror_na_nc_ptr_out) const {
    // Views of the out buffers, empty where a buffer is null, which the kernel fills in place.
    const arma::uword n_a = a_span.b - a_span.a + 1;
    const arma::uword n_c = c_span.b - c_span.a + 1;
    const auto make_out_view_mat = [&](double* ptr_out) {
        const arma::uword n_view_row = ptr_out ? n_a : 0;
        const arma::uword n_view_col = ptr_out ? n_c : 0;
        return arma::mat(ptr_out, n_view_row, n_view_col, /*copy_aux_mem=*/false, /*strict=*/true);
    };
    arma::mat kern_common_rdot_na_nc_mat = make_out_view_mat(kern_common_rdot_na_nc_ptr_out);
    arma::mat kern_common_rdot_mirror_na_nc_mat = make_out_view_mat(kern_common_rdot_mirror_na_nc_ptr_out);
    arma::mat* kern_common_rdot_mat_ptr = kern_common_rdot_na_nc_ptr_out ? &kern_common_rdot_na_nc_mat : nullptr;
    arma::mat* kern_common_rdot_mirror_mat_ptr =
            kern_common_rdot_mirror_na_nc_ptr_out ? &kern_common_rdot_mirror_na_nc_mat : nullptr;

    return detail::calc_prior_block_mat(
            *kern_fun_ptr_,
            *post_precompute_ptr_,
            cols_view(Ydot_nfeature_nunique_mat_, a_span),
            subvec_view(ydot_unique_sq_norm_vec_, a_span),
            cols_view(Ydot_nfeature_nunique_mat_, c_span),
            subvec_view(ydot_unique_sq_norm_vec_, c_span),
            kern_common_rdot_mat_ptr,
            kern_common_rdot_mirror_mat_ptr);
}

inline void JointPosteriorEval::check_grad_call(const char* caller, const bool is_blocks_form) const {
    if (!joint_post_opts_.keep_grad_data)
        throw ErrorInvalidInput(
                detail::error_prefix(caller, "this evaluation")
                + " was built with keep_grad_data = false, so it kept nothing to differentiate.");
    if (joint_post_opts_.return_cov_blocks && !is_blocks_form)
        throw ErrorInvalidInput(
                detail::error_prefix(caller, "this evaluation")
                + " returned its covariances in blocks; use calc_d_obj_d_x_post_blocks.");
    if (!joint_post_opts_.return_cov_blocks && is_blocks_form)
        throw ErrorInvalidInput(
                detail::error_prefix(caller, "this evaluation")
                + " returned its covariances in full; use calc_d_obj_d_x_post.");
    // Conditioning in place adds rows to the posterior this evaluation reads, and its kept data is of the old size.
    if (static_cast<arma::uword>(post_precompute_ptr_->n_row()) != lin_sol_sigma_K_nrow_nunique_mat_.n_rows)
        throw ErrorInvalidInput(
                detail::error_prefix(caller, "this evaluation")
                + "'s posterior was conditioned on more observations since; evaluate the joint posterior again.");
}

inline JointPosteriorGrad JointPosteriorEval::calc_d_obj_d_x_post(
        const arma::mat& d_obj_d_mean_ngrouppoint_ngroup_mat,
        const arma::cube& d_obj_d_cov_ngrouppoint_ngrouppoint_ngroup_cube) const {
    const char* caller = "JointPosteriorEval::calc_d_obj_d_x_post";
    check_grad_call(caller, /*is_blocks_form=*/false);
    const arma::uword n_group_point = n_shared_ + n_joint_;
    const auto n_group = static_cast<arma::uword>(n_group_);
    detail::check_mat_n_rows(
            d_obj_d_mean_ngrouppoint_ngroup_mat, n_group_point, "d_obj_d_mean_ngrouppoint_ngroup_mat", caller);
    detail::check_mat_n_cols(
            d_obj_d_mean_ngrouppoint_ngroup_mat, n_group, "d_obj_d_mean_ngrouppoint_ngroup_mat", caller);
    detail::check_cube_size(
            d_obj_d_cov_ngrouppoint_ngrouppoint_ngroup_cube,
            n_group_point,
            n_group_point,
            n_group,
            "d_obj_d_cov_ngrouppoint_ngrouppoint_ngroup_cube",
            caller,
            "It is (n_shared + n_joint, n_shared + n_joint, n_group).");

    detail::check_all_finite_vals(d_obj_d_mean_ngrouppoint_ngroup_mat, "d_obj_d_mean_ngrouppoint_ngroup_mat", caller);
    detail::check_all_finite_vals(
            d_obj_d_cov_ngrouppoint_ngrouppoint_ngroup_cube, "d_obj_d_cov_ngrouppoint_ngrouppoint_ngroup_cube", caller);

    // Each covariance's symmetric part, in blocks: each shared set's summed over the groups that read it, then each
    // group's shared-by-joint and joint blocks. A covariance's nugget derivative is its trace, as eta_g I adds to it.
    arma::cube d_obj_d_cov_sym_nshared_nshared_nset_sum_cube(n_shared_, n_shared_, n_set_, arma::fill::zeros);
    arma::cube d_obj_d_cov_sym_nshared_njoint_ngroup_cube(n_shared_, n_joint_, n_group);
    arma::cube d_obj_d_cov_sym_njoint_njoint_ngroup_cube(n_joint_, n_joint_, n_group);
    arma::vec d_obj_d_cov_eta_vec(n_group);
    for (arma::uword i_group = 0; i_group < n_group; ++i_group) {
        const arma::mat& d_obj_d_cov_mat = d_obj_d_cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(i_group);
        const arma::mat d_obj_d_cov_sym_mat = 0.5 * (d_obj_d_cov_mat + d_obj_d_cov_mat.t());
        d_obj_d_cov_eta_vec(i_group) = arma::trace(d_obj_d_cov_mat);
        if (n_shared_ > 0)
            d_obj_d_cov_sym_nshared_nshared_nset_sum_cube.slice(set_of_group(static_cast<int>(i_group))) +=
                    d_obj_d_cov_sym_mat(block_shared_span(), block_shared_span());
        if (n_joint_ == 0) continue;
        d_obj_d_cov_sym_njoint_njoint_ngroup_cube.slice(i_group) =
                d_obj_d_cov_sym_mat(block_joint_span(), block_joint_span());
        if (n_shared_ > 0)
            d_obj_d_cov_sym_nshared_njoint_ngroup_cube.slice(i_group) =
                    d_obj_d_cov_sym_mat(block_shared_span(), block_joint_span());
    }
    return calc_d_obj_d_x_post_from_sym_blocks(
            d_obj_d_mean_ngrouppoint_ngroup_mat,
            d_obj_d_cov_sym_nshared_nshared_nset_sum_cube,
            d_obj_d_cov_sym_nshared_njoint_ngroup_cube,
            d_obj_d_cov_sym_njoint_njoint_ngroup_cube,
            d_obj_d_cov_eta_vec);
}

inline JointPosteriorGrad JointPosteriorEval::calc_d_obj_d_x_post_blocks(
        const arma::mat& d_obj_d_mean_ngrouppoint_ngroup_mat,
        const arma::mat& d_obj_d_cov_shared_nshared_nshared_mat,
        const arma::cube& d_obj_d_cov_shared_joint_nshared_njoint_ngroup_cube,
        const arma::cube& d_obj_d_cov_joint_njoint_njoint_ngroup_cube,
        const arma::vec& d_obj_d_cov_eta_vec) const {
    const char* caller = "JointPosteriorEval::calc_d_obj_d_x_post_blocks";
    check_grad_call(caller, /*is_blocks_form=*/true);
    const arma::uword n_group_point = n_shared_ + n_joint_;
    const auto n_group = static_cast<arma::uword>(n_group_);
    detail::check_mat_n_rows(
            d_obj_d_mean_ngrouppoint_ngroup_mat, n_group_point, "d_obj_d_mean_ngrouppoint_ngroup_mat", caller);
    detail::check_mat_n_cols(
            d_obj_d_mean_ngrouppoint_ngroup_mat, n_group, "d_obj_d_mean_ngrouppoint_ngroup_mat", caller);
    detail::check_mat_n_rows(
            d_obj_d_cov_shared_nshared_nshared_mat, n_shared_, "d_obj_d_cov_shared_nshared_nshared_mat", caller);
    detail::check_mat_n_cols(
            d_obj_d_cov_shared_nshared_nshared_mat, n_shared_, "d_obj_d_cov_shared_nshared_nshared_mat", caller);
    detail::check_cube_size(
            d_obj_d_cov_shared_joint_nshared_njoint_ngroup_cube,
            n_shared_,
            n_joint_,
            n_group,
            "d_obj_d_cov_shared_joint_nshared_njoint_ngroup_cube",
            caller);
    detail::check_cube_size(
            d_obj_d_cov_joint_njoint_njoint_ngroup_cube,
            n_joint_,
            n_joint_,
            n_group,
            "d_obj_d_cov_joint_njoint_njoint_ngroup_cube",
            caller);
    detail::check_vec_len(d_obj_d_cov_eta_vec, n_group, "d_obj_d_cov_eta_vec", caller);
    detail::check_all_finite_vals(d_obj_d_mean_ngrouppoint_ngroup_mat, "d_obj_d_mean_ngrouppoint_ngroup_mat", caller);
    detail::check_all_finite_vals(
            d_obj_d_cov_shared_nshared_nshared_mat, "d_obj_d_cov_shared_nshared_nshared_mat", caller);
    detail::check_all_finite_vals(
            d_obj_d_cov_shared_joint_nshared_njoint_ngroup_cube,
            "d_obj_d_cov_shared_joint_nshared_njoint_ngroup_cube",
            caller);
    detail::check_all_finite_vals(
            d_obj_d_cov_joint_njoint_njoint_ngroup_cube, "d_obj_d_cov_joint_njoint_njoint_ngroup_cube", caller);
    detail::check_all_finite_vals(d_obj_d_cov_eta_vec, "d_obj_d_cov_eta_vec", caller);

    // The symmetric parts. A shared-by-joint block stands for itself and its transpose, so its derivative already
    // counts both, and half of it is the symmetric part's block.
    arma::cube d_obj_d_cov_sym_njoint_njoint_ngroup_cube(n_joint_, n_joint_, n_group);
    for (arma::uword i_group = 0; i_group < n_group; ++i_group) {
        const arma::mat& d_obj_d_cov_joint_mat = d_obj_d_cov_joint_njoint_njoint_ngroup_cube.slice(i_group);
        d_obj_d_cov_sym_njoint_njoint_ngroup_cube.slice(i_group) =
                0.5 * (d_obj_d_cov_joint_mat + d_obj_d_cov_joint_mat.t());
    }
    arma::cube d_obj_d_cov_sym_nshared_nshared_1_cube(n_shared_, n_shared_, 1);  // the one shared set's
    d_obj_d_cov_sym_nshared_nshared_1_cube.slice(0) =
            0.5 * (d_obj_d_cov_shared_nshared_nshared_mat + d_obj_d_cov_shared_nshared_nshared_mat.t());
    return calc_d_obj_d_x_post_from_sym_blocks(
            d_obj_d_mean_ngrouppoint_ngroup_mat,
            d_obj_d_cov_sym_nshared_nshared_1_cube,
            0.5 * d_obj_d_cov_shared_joint_nshared_njoint_ngroup_cube,
            d_obj_d_cov_sym_njoint_njoint_ngroup_cube,
            d_obj_d_cov_eta_vec);
}

inline arma::mat JointPosteriorEval::calc_mean_model_var_coef_mat(
        const arma::cube& d_obj_d_cov_sym_nshared_nshared_nset_sum_cube,
        const arma::cube& d_obj_d_cov_sym_nshared_njoint_ngroup_cube,
        const arma::cube& d_obj_d_cov_sym_njoint_njoint_ngroup_cube,
        const arma::rowvec& d_obj_d_cov_eta_unique_row) const {
    const arma::mat& v_nbasis_nunique_mat = lin_sol_L_mean_model_gram_basis_residual_nbasis_nunique_mat_;
    const arma::uword n_shared_unique = n_shared_ * n_set_;
    arma::mat w_nbasis_nunique_mat(arma::size(v_nbasis_nunique_mat), arma::fill::zeros);

    // Each set's shared block, and its shared-by-joint blocks from both sides, all its groups' at once. Gs is
    // symmetric, so v_S Gs_SS has column a equal to sum_c Gs_ac v_c.
    for (arma::uword i_set = 0; n_shared_ > 0 && i_set < n_set_; ++i_set) {
        const arma::span shared_cols = shared_span(i_set);
        w_nbasis_nunique_mat.cols(shared_cols) +=
                v_nbasis_nunique_mat.cols(shared_cols) * d_obj_d_cov_sym_nshared_nshared_nset_sum_cube.slice(i_set);
        if (n_joint_ == 0) continue;
        const arma::span set_joint_cols = set_joint_span(i_set);
        const arma::mat d_obj_d_cov_sym_nshared_nsetjoint_mat = cols_view(
                cube_as_mat(d_obj_d_cov_sym_nshared_njoint_ngroup_cube),
                arma::span(set_joint_cols.a - n_shared_unique, set_joint_cols.b - n_shared_unique));
        w_nbasis_nunique_mat.cols(shared_cols) +=
                v_nbasis_nunique_mat.cols(set_joint_cols) * d_obj_d_cov_sym_nshared_nsetjoint_mat.t();
        w_nbasis_nunique_mat.cols(set_joint_cols) +=
                v_nbasis_nunique_mat.cols(shared_cols) * d_obj_d_cov_sym_nshared_nsetjoint_mat;
    }

    // Each group's joint block.
    for (int i_group = 0; n_joint_ > 0 && i_group < n_group_; ++i_group) {
        const arma::span joint_cols = joint_span(i_group);
        w_nbasis_nunique_mat.cols(joint_cols) +=
                v_nbasis_nunique_mat.cols(joint_cols) * d_obj_d_cov_sym_njoint_njoint_ngroup_cube.slice(i_group);
    }

    // The nugget's, through ||v_a||^2 in its bound.
    if (joint_post_opts_.add_cov_nugget) {
        arma::mat v_eta_nbasis_nunique_mat = v_nbasis_nunique_mat;
        v_eta_nbasis_nunique_mat.each_row() %= d_obj_d_cov_eta_unique_row / (cond_max_ - 1.0);
        w_nbasis_nunique_mat += v_eta_nbasis_nunique_mat;
    }

    return w_nbasis_nunique_mat;
}

inline JointPosteriorGrad JointPosteriorEval::calc_d_obj_d_x_post_from_sym_blocks(
        const arma::mat& d_obj_d_mean_ngrouppoint_ngroup_mat,
        const arma::cube& d_obj_d_cov_sym_nshared_nshared_nset_sum_cube,
        const arma::cube& d_obj_d_cov_sym_nshared_njoint_ngroup_cube,
        const arma::cube& d_obj_d_cov_sym_njoint_njoint_ngroup_cube,
        const arma::vec& d_obj_d_cov_eta_vec) const {
    const auto n_group = static_cast<arma::uword>(n_group_);
    const kernel::KernelBase& kern_fun = *kern_fun_ptr_;
    const detail::PosteriorPrecompute& post_precompute = *post_precompute_ptr_;
    const bool is_symmetry_on = post_precompute.symmetry_spec.is_on();
    const double hp_sig2_k = post_precompute.hp_sig2_k;
    const double parity_sign = is_symmetry_on ? post_precompute.symmetry_spec.parity_sign() : 0.0;
    const arma::uword n_row = lin_sol_sigma_K_nrow_nunique_mat_.n_rows;
    const arma::uword n_dim = X_ndim_nunique_mat_.n_rows;
    const arma::uword n_unique = X_ndim_nunique_mat_.n_cols;
    const ScopedThreadLimit thread_limit(calc_n_thread_post_var(static_cast<std::ptrdiff_t>(n_row * n_unique)));
    const arma::uword n_shared_unique = n_shared_ * n_set_;
    const arma::vec& hp_gamma_vec = post_precompute.hp_gamma_vec;
    const arma::vec& lin_sol_sigma_residual_vec = post_precompute.lin_sol_sigma_residual_vec;

    // The derivative with respect to every unique point, and each point's g and tr(G), summed over its groups.
    arma::mat d_obj_d_x_ndim_nunique_mat(n_dim, n_unique, arma::fill::zeros);
    arma::mat u_nrow_nunique_mat(n_row, n_unique);
    arma::rowvec d_obj_d_mean_unique_row(n_unique, arma::fill::zeros);
    arma::rowvec d_obj_d_cov_eta_unique_row(n_unique, arma::fill::zeros);

    // Adds sum_a 2 Gs_ac d(k(x_a, x_c))/d(x_c), with its mirrored term, to the c points' derivative: q = 2 Gs (.)
    // c^(rdot) of one block.
    const auto add_block_term = [&](const arma::span& a_span,
                                    const arma::span& c_span,
                                    const arma::mat& d_obj_d_cov_sym_na_nc_mat,
                                    const arma::mat& kern_common_rdot_na_nc_mat,
                                    const arma::mat& kern_common_rdot_mirror_na_nc_mat) {
        const arma::mat Ydot_nfeature_nc_mat = cols_view(Ydot_nfeature_nunique_mat_, c_span);
        d_obj_d_x_ndim_nunique_mat.cols(c_span) += detail::calc_q_Hr_prod_batch_mat(
                kern_fun,
                cols_view(Ydot_nfeature_nunique_mat_, a_span),
                Ydot_nfeature_nc_mat,
                2.0 * d_obj_d_cov_sym_na_nc_mat % kern_common_rdot_na_nc_mat,
                hp_gamma_vec);
        if (is_symmetry_on)
            d_obj_d_x_ndim_nunique_mat.cols(c_span) += detail::calc_q_Hr_prod_batch_mat(
                    kern_fun,
                    calc_mirrored_points_mat(a_span),
                    Ydot_nfeature_nc_mat,
                    (2.0 * parity_sign) * d_obj_d_cov_sym_na_nc_mat % kern_common_rdot_mirror_na_nc_mat,
                    hp_gamma_vec);
    };

    // 1. Each set's shared-by-joint blocks at once, the cubes' slices of its groups as an (n_shared, n_joint
    // n_group_per_set) matrix, from both sides: the joint points' derivative over the shared ones, and the shared
    // points' over the joint ones, summed over the set's groups. The kept c^(rdot) serves transposed, as k(a, c) = k(c,
    // a) and k(S a, c) = k(S c, a). Each set's products are written straight into their columns, through views of them.
    arma::mat lin_sol_sigma_K_d_obj_d_cov_nrow_nshared_sum_mat(n_row, n_shared_unique);
    if (n_joint_ == 0) lin_sol_sigma_K_d_obj_d_cov_nrow_nshared_sum_mat.zeros();
    arma::mat lin_sol_sigma_K_shared_d_obj_d_cov_nrow_nalljoint_mat;  // Sigma^-1 K_shared Gs_shared_joint, for u
    if (n_shared_ > 0 && n_joint_ > 0)
        lin_sol_sigma_K_shared_d_obj_d_cov_nrow_nalljoint_mat.set_size(n_row, n_unique - n_shared_unique);
    for (arma::uword i_set = 0; n_shared_ > 0 && n_joint_ > 0 && i_set < n_set_; ++i_set) {
        const arma::span set_joint_cols = set_joint_span(i_set);
        const arma::span set_cube_cols(set_joint_cols.a - n_shared_unique, set_joint_cols.b - n_shared_unique);
        const auto set_cols_view = [&](const arma::cube& cube) { return cols_view(cube_as_mat(cube), set_cube_cols); };
        const arma::mat d_obj_d_cov_sym_nshared_nsetjoint_mat =
                set_cols_view(d_obj_d_cov_sym_nshared_njoint_ngroup_cube);
        const arma::mat kern_common_rdot_nshared_nsetjoint_mat =
                set_cols_view(kern_common_rdot_nshared_njoint_ngroup_cube_);
        const arma::mat kern_common_rdot_mirror_nshared_nsetjoint_mat =
                is_symmetry_on ? set_cols_view(kern_common_rdot_mirror_nshared_njoint_ngroup_cube_) : arma::mat();
        arma::mat shared_joint_view_mat =
                cols_view(lin_sol_sigma_K_shared_d_obj_d_cov_nrow_nalljoint_mat, set_cube_cols);
        shared_joint_view_mat = cols_view(lin_sol_sigma_K_nrow_nunique_mat_, shared_span(i_set))
                * d_obj_d_cov_sym_nshared_nsetjoint_mat;
        arma::mat shared_sum_view_mat = cols_view(lin_sol_sigma_K_d_obj_d_cov_nrow_nshared_sum_mat, shared_span(i_set));
        shared_sum_view_mat = cols_view(lin_sol_sigma_K_nrow_nunique_mat_, set_joint_cols)
                * d_obj_d_cov_sym_nshared_nsetjoint_mat.t();
        add_block_term(
                shared_span(i_set),
                set_joint_cols,
                d_obj_d_cov_sym_nshared_nsetjoint_mat,
                kern_common_rdot_nshared_nsetjoint_mat,
                kern_common_rdot_mirror_nshared_nsetjoint_mat);
        add_block_term(
                set_joint_cols,
                shared_span(i_set),
                d_obj_d_cov_sym_nshared_nsetjoint_mat.t(),
                kern_common_rdot_nshared_nsetjoint_mat.t(),
                kern_common_rdot_mirror_nshared_nsetjoint_mat.t());
    }

    // 2. The joint blocks, group by group. The shared points' share is summed over each set's groups and applied once,
    // after.
    const arma::mat no_mirror_mat;  // what the mirrored c^(rdot) stands in for without a symmetry model
    for (int i_group = 0; i_group < n_group_; ++i_group) {
        const double d_obj_d_cov_eta = d_obj_d_cov_eta_vec(static_cast<arma::uword>(i_group));
        if (n_shared_ > 0) {
            const arma::span shared_cols = shared_span(set_of_group(i_group));
            d_obj_d_mean_unique_row(shared_cols) +=
                    d_obj_d_mean_ngrouppoint_ngroup_mat(block_shared_span(), arma::uword(i_group)).t();
            d_obj_d_cov_eta_unique_row(shared_cols) += d_obj_d_cov_eta;
        }
        if (n_joint_ == 0) continue;

        const arma::span joint_cols = joint_span(i_group);
        d_obj_d_mean_unique_row(joint_cols) =
                d_obj_d_mean_ngrouppoint_ngroup_mat(block_joint_span(), arma::uword(i_group)).t();
        d_obj_d_cov_eta_unique_row(joint_cols).fill(d_obj_d_cov_eta);

        // u = g v_res - 2 sigma_k^2 Sigma^-1 K_* Gs for the group's joint points, over all its points.
        const arma::mat& d_obj_d_cov_sym_njoint_njoint_mat = d_obj_d_cov_sym_njoint_njoint_ngroup_cube.slice(i_group);
        arma::mat lin_sol_sigma_K_d_obj_d_cov_nrow_njoint_mat =
                cols_view(lin_sol_sigma_K_nrow_nunique_mat_, joint_cols) * d_obj_d_cov_sym_njoint_njoint_mat;
        if (n_shared_ > 0)
            lin_sol_sigma_K_d_obj_d_cov_nrow_njoint_mat += lin_sol_sigma_K_shared_d_obj_d_cov_nrow_nalljoint_mat.cols(
                    arma::span(joint_cols.a - n_shared_unique, joint_cols.b - n_shared_unique));
        u_nrow_nunique_mat.cols(joint_cols) = lin_sol_sigma_residual_vec * d_obj_d_mean_unique_row(joint_cols)
                - (2.0 * hp_sig2_k) * lin_sol_sigma_K_d_obj_d_cov_nrow_njoint_mat;

        // The joint block.
        const arma::mat* kern_common_rdot_mirror_mat_ptr = &no_mirror_mat;
        if (is_symmetry_on)
            kern_common_rdot_mirror_mat_ptr = &kern_common_rdot_mirror_njoint_njoint_ngroup_cube_.slice(i_group);
        add_block_term(
                joint_cols,
                joint_cols,
                d_obj_d_cov_sym_njoint_njoint_mat,
                kern_common_rdot_njoint_njoint_ngroup_cube_.slice(i_group),
                *kern_common_rdot_mirror_mat_ptr);
    }

    // Each set's shared points' u and block, from the sums over its groups.
    for (arma::uword i_set = 0; n_shared_ > 0 && i_set < n_set_; ++i_set) {
        const arma::span shared_cols = shared_span(i_set);
        const arma::mat& d_obj_d_cov_sym_nshared_nshared_sum_mat =
                d_obj_d_cov_sym_nshared_nshared_nset_sum_cube.slice(i_set);
        u_nrow_nunique_mat.cols(shared_cols) = lin_sol_sigma_residual_vec * d_obj_d_mean_unique_row(shared_cols)
                - (2.0 * hp_sig2_k)
                        * (cols_view(lin_sol_sigma_K_nrow_nunique_mat_, shared_cols)
                                   * d_obj_d_cov_sym_nshared_nshared_sum_mat
                           + cols_view(lin_sol_sigma_K_d_obj_d_cov_nrow_nshared_sum_mat, shared_cols));
        const arma::mat* kern_common_rdot_mirror_mat_ptr = &no_mirror_mat;
        if (is_symmetry_on)
            kern_common_rdot_mirror_mat_ptr = &kern_common_rdot_mirror_nshared_nshared_nset_cube_.slice(i_set);
        add_block_term(
                shared_cols,
                shared_cols,
                d_obj_d_cov_sym_nshared_nshared_sum_mat,
                kern_common_rdot_nshared_nshared_nset_cube_.slice(i_set),
                *kern_common_rdot_mirror_mat_ptr);
    }

    // The mean model variance's terms (file header): w, then s = L_Zt^-T w, whose Sigma^-1 Basis s joins u here and
    // whose basis term is added after the scaling below.
    // mean_model_var_coef_nbasis_nunique_mat memory: IN w, OUT s = L_Zt^-T w, one column per unique point.
    arma::mat mean_model_var_coef_nbasis_nunique_mat;
    if (!lin_sol_L_mean_model_gram_basis_residual_nbasis_nunique_mat_.is_empty()) {
        mean_model_var_coef_nbasis_nunique_mat = calc_mean_model_var_coef_mat(
                d_obj_d_cov_sym_nshared_nshared_nset_sum_cube,
                d_obj_d_cov_sym_nshared_njoint_ngroup_cube,
                d_obj_d_cov_sym_njoint_njoint_ngroup_cube,
                d_obj_d_cov_eta_unique_row);
        detail::solve_chol_transpose_mat_inplace(
                post_precompute.L_mean_model_gram_mat_lower, mean_model_var_coef_nbasis_nunique_mat);
        u_nrow_nunique_mat -=
                2.0 * (post_precompute.lin_sol_sigma_Basis_nrow_nbasis_mat * mean_model_var_coef_nbasis_nunique_mat);
    }

    // 3. The training-point term, one contraction over every unique point. A gradient-enhanced model takes the
    // kernel's (d(k_a)/d(x_a))^T u_a, which includes the mirrored term. Otherwise q = u (.) c^(rdot); u is dead after,
    // so the mirrored q comes off it first and the base q is formed in place on it.
    if (post_precompute.has_f_grad()) {
        d_obj_d_x_ndim_nunique_mat += detail::calc_d_kern_sum_with_f_grad_batch_mat(
                kern_fun,
                post_precompute,
                Ydot_nfeature_nunique_mat_,
                kern_common_rdot_ntrain_nunique_mat_,
                kern_common_rdot_mirror_ntrain_nunique_mat_,
                kern_common_rdot2_ntrain_nunique_mat_,
                kern_common_rdot2_mirror_ntrain_nunique_mat_,
                u_nrow_nunique_mat);
    } else {
        arma::mat q_mirror_ntrain_nunique_mat;
        if (is_symmetry_on)
            q_mirror_ntrain_nunique_mat = u_nrow_nunique_mat % kern_common_rdot_mirror_ntrain_nunique_mat_;
        u_nrow_nunique_mat %= kern_common_rdot_ntrain_nunique_mat_;  // now q
        d_obj_d_x_ndim_nunique_mat += detail::calc_q_Hr_prod_batch_mat(
                kern_fun, post_precompute, Ydot_nfeature_nunique_mat_, u_nrow_nunique_mat);
        if (is_symmetry_on)
            d_obj_d_x_ndim_nunique_mat += detail::calc_q_Hr_prod_mirror_batch_mat(
                    kern_fun, post_precompute, Ydot_nfeature_nunique_mat_, q_mirror_ntrain_nunique_mat);
    }

    d_obj_d_x_ndim_nunique_mat *= hp_sig2_k;

    // 4. The nugget's term, tr(G) sigma_k^2 / (cond_max - 1) d(b(x_a))/d(x_a). The derivative is empty where b is
    // constant. Under a symmetry model it comes as parity_sign d(k_base(S x, x))/dx, so its columns are scaled by
    // parity_sign sign(k_base(S x, x)), the sign +1 at 0.
    if (joint_post_opts_.add_cov_nugget) {
        arma::mat d_kern_diag_val_ndim_nunique_mat =
                detail::calc_d_kern_diag_post_val_d_x_post_mat(kern_fun, post_precompute, Ydot_nfeature_nunique_mat_);
        if (is_symmetry_on && !d_kern_diag_val_ndim_nunique_mat.is_empty()) {
            const arma::vec kern_mirror_diag_vec = detail::calc_symmetry_kern_mirror_diag_val_vec(
                    kern_fun,
                    Ydot_nfeature_nunique_mat_,
                    post_precompute.symmetry_spec,
                    detail::calc_hp_kern_extra_ptr(post_precompute.hp_kern_extra_vec));
            arma::rowvec bound_sign_row(n_unique);
            for (arma::uword i_unique = 0; i_unique < n_unique; ++i_unique)
                bound_sign_row(i_unique) = parity_sign * (kern_mirror_diag_vec(i_unique) >= 0.0 ? 1.0 : -1.0);
            d_kern_diag_val_ndim_nunique_mat.each_row() %= bound_sign_row;
        }
        if (!d_kern_diag_val_ndim_nunique_mat.is_empty()) {
            d_kern_diag_val_ndim_nunique_mat.each_row() %= d_obj_d_cov_eta_unique_row;
            d_obj_d_x_ndim_nunique_mat += (hp_sig2_k / (cond_max_ - 1.0)) * d_kern_diag_val_ndim_nunique_mat;
        }
    }

    // 5. The prior mean's term, g_a d(basis(x_a)^T hp_beta_vec)/d(x_a). A constant mean has none.
    if (arma::any(post_precompute.mean_model.degree_vec > 0)) {
        arma::mat d_prior_mean_d_x_ndim_nunique_mat(n_dim, n_unique, arma::fill::zeros);
        post_precompute.mean_model.add_d_prior_mean_d_x_post_inplace(
                X_ndim_nunique_mat_, post_precompute.hp_beta_vec, d_prior_mean_d_x_ndim_nunique_mat);
        d_prior_mean_d_x_ndim_nunique_mat.each_row() %= d_obj_d_mean_unique_row;
        d_obj_d_x_ndim_nunique_mat += d_prior_mean_d_x_ndim_nunique_mat;
    }

    // 6. The mean model variance's basis term, 2 d(basis(x_a)^T s_a)/d(x_a).
    if (!mean_model_var_coef_nbasis_nunique_mat.is_empty())
        post_precompute.mean_model.add_d_mean_model_var_basis_term_d_x_post_inplace(
                X_ndim_nunique_mat_, 2.0 * mean_model_var_coef_nbasis_nunique_mat, d_obj_d_x_ndim_nunique_mat);

    JointPosteriorGrad joint_post_grad;
    joint_post_grad.d_obj_d_x_shared_ndim_nshared_mat =
            n_shared_ > 0 ? arma::mat(d_obj_d_x_ndim_nunique_mat.cols(0, n_shared_unique - 1)) : arma::mat(n_dim, 0);
    joint_post_grad.d_obj_d_x_post_ndim_njoint_ngroup_cube.set_size(n_dim, n_joint_, n_group);
    if (n_joint_ > 0)
        std::copy(
                d_obj_d_x_ndim_nunique_mat.colptr(n_shared_unique),
                d_obj_d_x_ndim_nunique_mat.memptr() + d_obj_d_x_ndim_nunique_mat.n_elem,
                joint_post_grad.d_obj_d_x_post_ndim_njoint_ngroup_cube.memptr());
    return joint_post_grad;
}

}  // namespace gpflash
