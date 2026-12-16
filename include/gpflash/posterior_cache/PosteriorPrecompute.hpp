/**
 * PosteriorPrecompute.hpp -- the fitted model a posterior query reads, built by build_posterior_precompute or read back
 * from a cache file.
 *
 * Internal, not supported API: the fit's derived quantities and the mean model they were fit with. The cache format
 * versions this layout.
 */
#pragma once

#include <armadillo>
#include <string>

#include "gpflash/core/Errors.hpp"                        // ErrorInvalidInput, for check_posterior_precompute below
#include "gpflash/inputs/SymmetrySpec.hpp"                // SymmetrySpec
#include "gpflash/inputs/TrainingData.hpp"                // calc_n_row
#include "gpflash/kernels/KernelBase.hpp"                 // kernel::KernelBase, whose feature map the checker reads
#include "gpflash/linear_algebra/ReservedCholFactor.hpp"  // ReservedCholFactor
#include "gpflash/mean/MeanModel.hpp"                     // mean::MeanModel

namespace gpflash {
namespace detail {

// What a gradient-enhanced mean and its gradient read instead of k_*, derived from PosteriorPrecompute's stored fields
// (fill_derived_fields). With rdot_vec_i = ydot' - ydot_i = hp_gamma_vec .* (x' - x_i), lin_sol_val_i the value entry
// of point i in lin_sol_sigma_residual_vec and b_i = hp_gamma_vec .* its gradient entries, the mean's sum is
//
//     k_*^T lin_sol_sigma_residual_vec = sum_i ( k_i lin_sol_val_i - c^(rdot)_i t_i ),   t_i = rdot_vec_i . b_i
//
// and its gradient in x' is, entry l,
//
//     hp_gamma_l ( ydot'_l sum_i q_i - sum_i ( q_i ydot_il + c^(rdot)_i b_il ) ),
//     q_i = lin_sol_val_i c^(rdot)_i - c^(rdot2)_i t_i
//
// One matrix serves both, Ydot_B, whose row i is ydot_i^T and row n_train + i is b_i^T:
//
//     p = Ydot_B ydot'               gives  ||rdot_vec_i||^2 = ||ydot'||^2 + ||ydot_i||^2 - 2 p_i
//                                    and    t_i = p_(n_train + i) - ydot_i . b_i
//     Ydot_B^T [q; c^(rdot)]         gives  the gradient's inner sum
//
// so a query costs the two products and one exponential per training point between them
// (KernelBase::calc_mean_post_sum_with_f_grad and its _and_grad_factors form).
struct MeanPostOperands {
    arma::vec lin_sol_val_vec;          // (n_train)
    arma::vec ydot_b_inner_prod_vec;    // (n_train) ydot_i . b_i
    arma::mat Ydot_B_2ntrain_ndim_mat;  // (2 n_train, n_dim)
};

struct PosteriorPrecompute {
    // Shapes every field below is dimensioned by.
    int n_dim = 0;      // the query point's dimension
    int n_feature = 0;  // rows the kernel evaluates on, which a feature map raises above n_dim
    int n_train = 0;
    bool has_f_grad = false;  // whether the model is gradient-enhanced, so each point owns n_dim + 1 rows of Sigma

    // The order of Sigma, from the three fields above.
    int n_row() const { return calc_n_row(n_train, n_dim, has_f_grad); }

    // The factorization a query solves against, with room for PosteriorBuildOptions::n_post_cond_obs_max more rows.
    ReservedCholFactor L_Sigma_factor;     // (n_row, n_row) Cholesky factor of Sigma
    arma::vec lin_sol_sigma_residual_vec;  // (n_row) Sigma^-1 (f_data_train - Basis hp_beta_vec)

    // What conditioning reads (PosteriorCondition.hpp); not stored in a file.
    arma::vec lin_sol_L_residual_vec;  // L^-1 r; empty when loaded, then formed as L^T Sigma^-1 r
    // Whether the noise variances joined K_corr's diagonal, so the nugget scales them too (calc_kern_diag_noise_vec).
    // Set from the training noise by a build or a load, and kept for every row conditioning adds.
    bool has_noise_in_K_corr = false;
    int n_cond_obs = 0;  // observations conditioned on since the build

    // The points the kernel evaluates on, not the caller's inputs: a feature-map kernel stores its mapped
    // features here, so the leading dimension is n_feature, not n_dim. The two coincide for a kernel that
    // evaluates on raw points.
    arma::mat Ydot_nfeature_ntrain_mat;  // the gamma-scaled points the kernel evaluates on
    // Its transpose, one point per row: the single-query k_*, the blocked batch mean, the gradient sums and a
    // gradient-enhanced k_* read it.
    arma::mat Ydot_ntrain_nfeature_mat;
    arma::vec ydot_train_sq_norm_vec;     // (n_train) squared column norms of Ydot, see KernelMatrix.hpp
    MeanPostOperands mean_post_operands;  // a gradient-enhanced model's, empty otherwise; derived, not stored

    // The mirror the fit was built around, so a query mirrors its own point the same way.
    SymmetrySpec symmetry_spec;

    // The center and hyperparameters the fit used, so a query centers, maps and scales its own point the same way.
    arma::vec x_center_vec;       // (n_dim) subtracted from every point the kernel sees
    arma::vec hp_gamma_vec;       // (n_dim)
    arma::vec hp_kern_extra_vec;  // (n_hp_kern_extra)
    double hp_sig2_k = 1.0;       // signal variance, scales the query's kernel values in the mean and the variance

    // The mean model, whose basis a query evaluates at its own point, and the mean model weights the fit solved.
    mean::MeanModel mean_model;
    arma::vec hp_beta_vec;  // (n_basis)

    // What the mean model variance reads (PosteriorEval.hpp), with Z = Basis^T Sigma^-1 Basis. All empty where the
    // posterior cannot serve it: loaded from a file without them, or conditioned on observations since the build.
    arma::mat lin_sol_L_Basis_nrow_nbasis_mat;      // (n_row, n_basis) L_Sigma^-1 Basis
    arma::mat lin_sol_sigma_Basis_nrow_nbasis_mat;  // (n_row, n_basis) Sigma^-1 Basis, for the joint gradient
    arma::mat L_mean_model_gram_mat_lower;          // (n_basis, n_basis) chol(Z + mean_model_eta diag(Z))

    // Whether the variance is available: it needs L_Sigma, the mean and its gradient do not.
    // False for a precompute loaded from a mean-only cache file.
    bool has_variance_data() const { return !L_Sigma_factor.is_empty(); }

    // Whether the mean model variance is available: the variance, and the two fields above unless there are no mean
    // model weights, which leave that variance zero.
    bool has_mean_model_var_data() const {
        return has_variance_data() && (mean_model.n_basis() == 0 || !L_mean_model_gram_mat_lower.is_empty());
    }
};

// Catches a file saved for a different kernel whose id happens to match: the hyperparameter widths are the
// kernel's, so they disagree even where the id does not.
inline void check_posterior_precompute(
        const kernel::KernelBase& kern_fun, const PosteriorPrecompute& post_precompute, const char* caller) {
    const int n_dim = post_precompute.n_dim;
    const char* kernel_hint = "The file was probably saved for a different kernel.";

    check_positive_count(n_dim, "PosteriorPrecompute::n_dim", caller);
    check_vec_len(post_precompute.x_center_vec, n_dim, "PosteriorPrecompute::x_center_vec", caller);
    check_all_finite_vals(post_precompute.x_center_vec, "PosteriorPrecompute::x_center_vec", caller);
    check_vec_len(post_precompute.hp_gamma_vec, n_dim, "PosteriorPrecompute::hp_gamma_vec", caller, kernel_hint);
    check_vec_len(
            post_precompute.hp_kern_extra_vec,
            kern_fun.n_hp_kern_extra(n_dim),
            "PosteriorPrecompute::hp_kern_extra_vec",
            caller,
            kernel_hint);

    // The mean model sizes the weights, so it is checked first.
    mean::check_mean_model(post_precompute.mean_model, n_dim, caller);
    check_vec_len(
            post_precompute.hp_beta_vec,
            post_precompute.mean_model.n_basis(),
            "PosteriorPrecompute::hp_beta_vec",
            caller);
    check_all_finite_vals(post_precompute.hp_beta_vec, "PosteriorPrecompute::hp_beta_vec", caller);
    // The mean model variance's data, where present: one row per row of Sigma, one column per weight.
    if (!post_precompute.L_mean_model_gram_mat_lower.is_empty()) {
        const auto n_basis = static_cast<arma::uword>(post_precompute.mean_model.n_basis());
        check_mat_n_rows(
                post_precompute.lin_sol_L_Basis_nrow_nbasis_mat,
                static_cast<arma::uword>(post_precompute.n_row()),
                "PosteriorPrecompute::lin_sol_L_Basis_nrow_nbasis_mat",
                caller);
        check_mat_n_cols(
                post_precompute.lin_sol_L_Basis_nrow_nbasis_mat,
                n_basis,
                "PosteriorPrecompute::lin_sol_L_Basis_nrow_nbasis_mat",
                caller);
        check_mat_n_rows(
                post_precompute.L_mean_model_gram_mat_lower,
                n_basis,
                "PosteriorPrecompute::L_mean_model_gram_mat_lower",
                caller);
        check_mat_n_cols(
                post_precompute.L_mean_model_gram_mat_lower,
                n_basis,
                "PosteriorPrecompute::L_mean_model_gram_mat_lower",
                caller);
    }

    if (kern_fun.calc_n_dim_input(post_precompute.n_feature) != n_dim)
        throw ErrorInvalidInput(
                error_prefix(caller, "PosteriorPrecompute::n_feature") + " of "
                + std::to_string(post_precompute.n_feature) + " does not map back to n_dim of " + std::to_string(n_dim)
                + " for " + kern_fun.kernel_name() + ".");

    // A fit cannot produce either of these, so only a hand-edited file holds one. A query on such a file would reach a
    // kernel method that throws, or add an n_train-row mirrored term to an n_row-row k_*.
    if (post_precompute.has_f_grad && !kern_fun.is_f_grad_capable())
        throw ErrorInvalidInput(
                error_prefix(caller, "PosteriorPrecompute::has_f_grad") + " is set on " + kern_fun.kernel_name()
                + ", which cannot fit the gradients of the target function.");
    if (post_precompute.has_f_grad && post_precompute.symmetry_spec.is_on())
        throw ErrorInvalidInput(
                error_prefix(caller, "PosteriorPrecompute::has_f_grad")
                + " is set with a symmetry mirror, and a symmetry model cannot fit the gradients of the target "
                  "function.");

    // Derived, not stored, so a construction path that skipped fill_derived_fields fails here, not inside a product.
    if (post_precompute.has_f_grad) {
        const int n_train = post_precompute.n_train;
        const MeanPostOperands& operands = post_precompute.mean_post_operands;
        check_vec_len(
                operands.lin_sol_val_vec, n_train, "PosteriorPrecompute::mean_post_operands.lin_sol_val_vec", caller);
        check_vec_len(
                operands.ydot_b_inner_prod_vec,
                n_train,
                "PosteriorPrecompute::mean_post_operands.ydot_b_inner_prod_vec",
                caller);
        check_mat_n_rows(
                operands.Ydot_B_2ntrain_ndim_mat,
                2 * static_cast<arma::uword>(n_train),
                "PosteriorPrecompute::mean_post_operands.Ydot_B_2ntrain_ndim_mat",
                caller);
        check_mat_n_cols(
                operands.Ydot_B_2ntrain_ndim_mat,
                static_cast<arma::uword>(n_dim),
                "PosteriorPrecompute::mean_post_operands.Ydot_B_2ntrain_ndim_mat",
                caller);
    }

    check_symmetry_spec(post_precompute.symmetry_spec, caller);
    if (post_precompute.symmetry_spec.is_on()) {
        check_vec_len(
                post_precompute.symmetry_spec.mirror_sign_vec,
                n_dim,
                "PosteriorPrecompute::symmetry_spec.mirror_sign_vec",
                caller,
                kernel_hint);
        // A fit cannot produce either of these, so only a hand-edited file holds one.
        if (!kern_fun.is_symmetrizable())
            throw ErrorInvalidInput(
                    error_prefix(caller, "PosteriorPrecompute::symmetry_spec") + " sets a mirror on "
                    + kern_fun.kernel_name() + ", which does not admit one.");
        mean::check_mean_model_fits_symmetry(post_precompute.mean_model, post_precompute.symmetry_spec, caller);
    }
}

// A copy of post_precompute whose factor is copied once into a buffer at least n_capacity_min square, not copied and
// then grown. Lists every field, so a field added to PosteriorPrecompute is added here.
inline PosteriorPrecompute copy_with_factor_capacity(
        const PosteriorPrecompute& post_precompute, const arma::uword n_capacity_min) {
    PosteriorPrecompute copy_precompute;
    copy_precompute.n_dim = post_precompute.n_dim;
    copy_precompute.n_feature = post_precompute.n_feature;
    copy_precompute.n_train = post_precompute.n_train;
    copy_precompute.has_f_grad = post_precompute.has_f_grad;
    copy_precompute.L_Sigma_factor = post_precompute.L_Sigma_factor.copy_with_capacity(n_capacity_min);
    copy_precompute.lin_sol_sigma_residual_vec = post_precompute.lin_sol_sigma_residual_vec;
    copy_precompute.lin_sol_L_residual_vec = post_precompute.lin_sol_L_residual_vec;
    copy_precompute.has_noise_in_K_corr = post_precompute.has_noise_in_K_corr;
    copy_precompute.n_cond_obs = post_precompute.n_cond_obs;
    copy_precompute.Ydot_nfeature_ntrain_mat = post_precompute.Ydot_nfeature_ntrain_mat;
    copy_precompute.Ydot_ntrain_nfeature_mat = post_precompute.Ydot_ntrain_nfeature_mat;
    copy_precompute.ydot_train_sq_norm_vec = post_precompute.ydot_train_sq_norm_vec;
    copy_precompute.mean_post_operands = post_precompute.mean_post_operands;
    copy_precompute.symmetry_spec = post_precompute.symmetry_spec;
    copy_precompute.x_center_vec = post_precompute.x_center_vec;
    copy_precompute.hp_gamma_vec = post_precompute.hp_gamma_vec;
    copy_precompute.hp_kern_extra_vec = post_precompute.hp_kern_extra_vec;
    copy_precompute.hp_sig2_k = post_precompute.hp_sig2_k;
    copy_precompute.mean_model = post_precompute.mean_model;
    copy_precompute.hp_beta_vec = post_precompute.hp_beta_vec;
    copy_precompute.lin_sol_L_Basis_nrow_nbasis_mat = post_precompute.lin_sol_L_Basis_nrow_nbasis_mat;
    copy_precompute.lin_sol_sigma_Basis_nrow_nbasis_mat = post_precompute.lin_sol_sigma_Basis_nrow_nbasis_mat;
    copy_precompute.L_mean_model_gram_mat_lower = post_precompute.L_mean_model_gram_mat_lower;
    return copy_precompute;
}

// The one place Ydot_ntrain_nfeature_mat and mean_post_operands are derived, since no file stores them. Every
// construction path must call this once the stored fields are complete: skipping it fails check_posterior_precompute
// for a gradient-enhanced model, and leaves a single query and the blocked batch mean reading an empty matrix for any
// other.
inline void fill_derived_fields(PosteriorPrecompute& post_precompute) {
    post_precompute.Ydot_ntrain_nfeature_mat = post_precompute.Ydot_nfeature_ntrain_mat.t();
    if (!post_precompute.has_f_grad) return;

    const arma::uword n_train = static_cast<arma::uword>(post_precompute.n_train);
    const arma::uword n_dim = static_cast<arma::uword>(post_precompute.n_dim);
    const arma::uword n_row_per_point = n_dim + 1;
    MeanPostOperands& operands = post_precompute.mean_post_operands;
    operands.lin_sol_val_vec.set_size(n_train);
    operands.ydot_b_inner_prod_vec.set_size(n_train);
    operands.Ydot_B_2ntrain_ndim_mat.set_size(2 * n_train, n_dim);
    for (arma::uword i_train = 0; i_train < n_train; ++i_train) {
        const arma::uword idx_row = i_train * n_row_per_point;
        const arma::vec ydot_vec = post_precompute.Ydot_nfeature_ntrain_mat.col(i_train);
        const arma::vec b_vec = post_precompute.hp_gamma_vec
                % post_precompute.lin_sol_sigma_residual_vec.subvec(idx_row + 1, arma::size(n_dim, 1));
        operands.lin_sol_val_vec(i_train) = post_precompute.lin_sol_sigma_residual_vec(idx_row);
        operands.ydot_b_inner_prod_vec(i_train) = arma::dot(ydot_vec, b_vec);
        operands.Ydot_B_2ntrain_ndim_mat.row(i_train) = ydot_vec.t();
        operands.Ydot_B_2ntrain_ndim_mat.row(n_train + i_train) = b_vec.t();
    }
}

}  // namespace detail
}  // namespace gpflash
