/**
 * PosteriorPrecompute.hpp -- the fitted model a posterior query reads, built by build_posterior_precompute or read back
 * from a cache file.
 *
 * Internal, not supported API: the fit's derived quantities and the mean model they were fit with. The cache format
 * versions this layout.
 */
#pragma once

#include <armadillo>
#include <memory>  // std::shared_ptr
#include <string>
#include <utility>  // std::move
#include <vector>

#include "gpflash/core/Errors.hpp"              // ErrorInvalidInput, for check_posterior_precompute below
#include "gpflash/inputs/KernMatRowLayout.hpp"  // KernMatRowLayout, make_kern_mat_row_layout
#include "gpflash/inputs/SymmetrySpec.hpp"      // SymmetrySpec
#include "gpflash/kernels/KernelBase.hpp"       // kernel::KernelBase, whose feature map the checker reads
#include "gpflash/kernels/sum_of_products/BoundSumOfProducts.hpp"  // BoundSumOfProducts, bind_sum_of_products
#include "gpflash/linear_algebra/ReservedCholFactor.hpp"           // ReservedCholFactor
#include "gpflash/mean/MeanModel.hpp"                              // mean::MeanModel

namespace gpflash {
namespace detail {

// What a gradient-enhanced mean and its gradient read instead of k_*, derived from PosteriorPrecompute's stored fields
// (fill_derived_fields). With lin_sol_val_i the value entry of point i in lin_sol_sigma_residual_vec and b_i the
// kernel's combination of its derivative entries (KernelBase::fill_mean_post_b), the mean's sum is
//
//     k_*^T lin_sol_sigma_residual_vec = sum_i ( k_i lin_sol_val_i - c^(rdot)_i t_i ),   t_i = (ydot' - ydot_i) . b_i
//
// and its gradient in the scaled query, which KernelBase::fill_q_Hr_prod takes to x', is
//
//     ydot' sum_i q_i - sum_i ( q_i ydot_i + c^(rdot)_i b_i ),   q_i = lin_sol_val_i c^(rdot)_i - c^(rdot2)_i t_i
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
    arma::vec lin_sol_val_vec;              // (n_train)
    arma::vec ydot_b_inner_prod_vec;        // (n_train) ydot_i . b_i
    arma::mat Ydot_B_2ntrain_nfeature_mat;  // (2 n_train, n_feature)
};

// The same for one factor of a sum of products of kernels, over the factor's own features and inputs
// (SumPosteriorMean.hpp).
struct SumFactorMeanOperands {
    arma::vec ydot_train_sq_norm_vec;     // (n_train) squared norms of the factor's scaled points
    MeanPostOperands mean_post_operands;  // a gradient-enhanced model's, empty otherwise
};

struct PosteriorPrecompute {
    // The rows of Sigma, and the counts of points and inputs that size the fields below. Conditioning raises n_train.
    KernMatRowLayout kern_mat_row_layout;
    int n_feature = 0;  // rows the kernel evaluates on, as GpPosterior::n_feature

    // The factorization a query solves against, with room for PosteriorBuildOptions::n_post_cond_obs_max more rows.
    ReservedCholFactor L_Sigma_factor;     // (n_row, n_row) Cholesky factor of Sigma
    arma::vec lin_sol_sigma_residual_vec;  // (n_row) Sigma^-1 (f_data_train - Basis hp_beta_vec)

    // What conditioning reads (PosteriorCondition.hpp); not stored in a file.
    arma::vec lin_sol_L_residual_vec;  // L^-1 r; empty when loaded, then formed as L^T Sigma^-1 r
    // Whether the noise variances joined K_corr's diagonal, so the nugget scales them too (calc_kern_diag_noise_vec).
    // Set from the training noise by a build or a load, and kept for every row conditioning adds.
    bool has_noise_in_K_corr = false;
    int n_cond_obs = 0;  // observations conditioned on since the build

    // The points the kernel evaluates on, not the caller's inputs: a feature-map kernel stores its mapped features
    // here, so the leading dimension is n_feature, not n_dim. The two coincide for a single kernel without a feature
    // map.
    arma::mat Ydot_nfeature_ntrain_mat;  // the gamma-scaled points the kernel evaluates on
    // Its transpose, one point per row: the single-query k_*, the blocked batch mean, the gradient sums and a
    // gradient-enhanced k_* read it.
    arma::mat Ydot_ntrain_nfeature_mat;
    arma::vec ydot_train_sq_norm_vec;     // (n_train) squared column norms of Ydot, see KernelMatrix.hpp
    MeanPostOperands mean_post_operands;  // a gradient-enhanced model's, empty otherwise; derived, not stored
    // A sum of products of kernels at the training points, which its queries read in place of the two fields above;
    // null for one kernel. Derived, not stored, and never changed, so copies of the precompute share it.
    std::shared_ptr<const kernel::BoundSumOfProducts> bound_sum_ptr;
    std::vector<SumFactorMeanOperands> sum_factor_mean_operands_vec;  // one per factor of the sum; derived

    // The mirror the fit was built around, so a query mirrors its own point the same way.
    SymmetrySpec symmetry_spec;

    // The center and hyperparameters the fit used, so a query centers, maps and scales its own point the same way.
    arma::vec x_center_vec;        // (n_dim) subtracted from every point the kernel sees
    arma::vec hp_gamma_vec;        // (n_hp_gamma)
    arma::vec hp_kern_extra_vec;   // (n_hp_kern_extra)
    arma::vec hp_kern_weight_vec;  // (n_hp_kern_weight)
    double hp_sig2_k = 1.0;        // signal variance, scales the query's kernel values in the mean and the variance

    // The mean model, whose basis a query evaluates at its own point, and the mean model weights, solved or given.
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

    // Whether the mean model variance is available: the variance, and the two fields above unless there are no solved
    // mean model weights, which leave that variance zero.
    bool has_mean_model_var_data() const {
        return has_variance_data() && (mean_model.n_weight_solved() == 0 || !L_mean_model_gram_mat_lower.is_empty());
    }
};

// Catches a file saved for a different kernel whose id happens to match: the hyperparameter widths are the
// kernel's, so they disagree even where the id does not.
inline void check_posterior_precompute(
        const kernel::KernelBase& kern_fun, const PosteriorPrecompute& post_precompute, const char* caller) {
    const int n_dim = post_precompute.kern_mat_row_layout.n_dim;
    const char* kernel_hint = "The file was probably saved for a different kernel.";

    check_positive_count(n_dim, "PosteriorPrecompute::kern_mat_row_layout.n_dim", caller);
    check_vec_len(post_precompute.x_center_vec, n_dim, "PosteriorPrecompute::x_center_vec", caller);
    check_all_finite_vals(post_precompute.x_center_vec, "PosteriorPrecompute::x_center_vec", caller);
    check_vec_len(
            post_precompute.hp_gamma_vec,
            kern_fun.n_hp_gamma(n_dim),
            "PosteriorPrecompute::hp_gamma_vec",
            caller,
            kernel_hint);
    check_vec_len(
            post_precompute.hp_kern_extra_vec,
            kern_fun.n_hp_kern_extra(n_dim),
            "PosteriorPrecompute::hp_kern_extra_vec",
            caller,
            kernel_hint);
    check_vec_len(
            post_precompute.hp_kern_weight_vec,
            kern_fun.n_hp_kern_weight(),
            "PosteriorPrecompute::hp_kern_weight_vec",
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
                static_cast<arma::uword>(post_precompute.kern_mat_row_layout.n_row()),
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

    if (post_precompute.n_feature != kern_fun.calc_n_feature(n_dim))
        throw ErrorInvalidInput(
                error_prefix(caller, "PosteriorPrecompute::n_feature") + " is "
                + std::to_string(post_precompute.n_feature) + ", but " + kern_fun.kernel_name() + " has "
                + std::to_string(kern_fun.calc_n_feature(n_dim)) + " for n_dim of " + std::to_string(n_dim) + ".");

    // A fit cannot produce this, so only a hand-edited file holds it. A query on such a file would reach a kernel
    // method that throws.
    if (post_precompute.kern_mat_row_layout.has_f_grad() && !kern_fun.is_f_grad_capable())
        throw ErrorInvalidInput(
                error_prefix(caller, "PosteriorPrecompute::kern_mat_row_layout.n_train_w_der") + " is set on "
                + kern_fun.kernel_name() + ", which cannot fit the gradients of the target function.");

    // Derived, not stored, so a construction path that skipped fill_derived_fields fails here, not inside a product.
    if (kern_fun.sum_of_products()) {
        if (!post_precompute.bound_sum_ptr
            || post_precompute.bound_sum_ptr->n_point() != post_precompute.kern_mat_row_layout.n_train)
            throw ErrorInvalidInput(
                    error_prefix(caller, "PosteriorPrecompute::bound_sum_ptr")
                    + " does not hold the training points of the sum of products of kernels.");
        if (post_precompute.sum_factor_mean_operands_vec.size() != post_precompute.bound_sum_ptr->factor_vec.size())
            throw ErrorInvalidInput(
                    error_prefix(caller, "PosteriorPrecompute::sum_factor_mean_operands_vec")
                    + " does not hold one entry per factor of the sum of products of kernels.");
    } else if (post_precompute.kern_mat_row_layout.has_f_grad()) {
        const int n_train = post_precompute.kern_mat_row_layout.n_train;
        const MeanPostOperands& operands = post_precompute.mean_post_operands;
        check_vec_len(
                operands.lin_sol_val_vec, n_train, "PosteriorPrecompute::mean_post_operands.lin_sol_val_vec", caller);
        check_vec_len(
                operands.ydot_b_inner_prod_vec,
                n_train,
                "PosteriorPrecompute::mean_post_operands.ydot_b_inner_prod_vec",
                caller);
        check_mat_n_rows(
                operands.Ydot_B_2ntrain_nfeature_mat,
                2 * static_cast<arma::uword>(n_train),
                "PosteriorPrecompute::mean_post_operands.Ydot_B_2ntrain_nfeature_mat",
                caller);
        check_mat_n_cols(
                operands.Ydot_B_2ntrain_nfeature_mat,
                static_cast<arma::uword>(post_precompute.n_feature),
                "PosteriorPrecompute::mean_post_operands.Ydot_B_2ntrain_nfeature_mat",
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
    copy_precompute.kern_mat_row_layout = post_precompute.kern_mat_row_layout;
    copy_precompute.n_feature = post_precompute.n_feature;
    copy_precompute.L_Sigma_factor = post_precompute.L_Sigma_factor.copy_with_capacity(n_capacity_min);
    copy_precompute.lin_sol_sigma_residual_vec = post_precompute.lin_sol_sigma_residual_vec;
    copy_precompute.lin_sol_L_residual_vec = post_precompute.lin_sol_L_residual_vec;
    copy_precompute.has_noise_in_K_corr = post_precompute.has_noise_in_K_corr;
    copy_precompute.n_cond_obs = post_precompute.n_cond_obs;
    copy_precompute.Ydot_nfeature_ntrain_mat = post_precompute.Ydot_nfeature_ntrain_mat;
    copy_precompute.Ydot_ntrain_nfeature_mat = post_precompute.Ydot_ntrain_nfeature_mat;
    copy_precompute.ydot_train_sq_norm_vec = post_precompute.ydot_train_sq_norm_vec;
    copy_precompute.mean_post_operands = post_precompute.mean_post_operands;
    copy_precompute.bound_sum_ptr = post_precompute.bound_sum_ptr;
    copy_precompute.sum_factor_mean_operands_vec = post_precompute.sum_factor_mean_operands_vec;
    copy_precompute.symmetry_spec = post_precompute.symmetry_spec;
    copy_precompute.x_center_vec = post_precompute.x_center_vec;
    copy_precompute.hp_gamma_vec = post_precompute.hp_gamma_vec;
    copy_precompute.hp_kern_extra_vec = post_precompute.hp_kern_extra_vec;
    copy_precompute.hp_kern_weight_vec = post_precompute.hp_kern_weight_vec;
    copy_precompute.hp_sig2_k = post_precompute.hp_sig2_k;
    copy_precompute.mean_model = post_precompute.mean_model;
    copy_precompute.hp_beta_vec = post_precompute.hp_beta_vec;
    copy_precompute.lin_sol_L_Basis_nrow_nbasis_mat = post_precompute.lin_sol_L_Basis_nrow_nbasis_mat;
    copy_precompute.lin_sol_sigma_Basis_nrow_nbasis_mat = post_precompute.lin_sol_sigma_Basis_nrow_nbasis_mat;
    copy_precompute.L_mean_model_gram_mat_lower = post_precompute.L_mean_model_gram_mat_lower;
    return copy_precompute;
}

// Overwrites b_i^T (KernelBase::fill_mean_post_b) in the lower n_train rows of Ydot_B_2ntrain_nfeature_mat, whose upper
// ones hold the scaled points, for one column of a solve, (n_row). der_input_map says which of the kernel's inputs have
// derivatives, and its derivative i_entry is the model's idx_der_vec(i_entry). The rows of a point without derivatives
// and the columns of an input without them must hold zero.
inline void fill_mean_post_b_rows(
        const kernel::KernelBase& kern_fun,
        const KernMatRowLayout& kern_mat_row_layout,
        const arma::vec& hp_gamma_vec,
        const DerInputMap& der_input_map,
        const arma::uvec& idx_der_vec,
        const double* lin_sol_ptr,
        arma::mat& Ydot_B_2ntrain_nfeature_mat) {
    for (int i_entry = 0; i_entry < der_input_map.n_der(); ++i_entry)
        kern_fun.fill_mean_post_b(
                Ydot_B_2ntrain_nfeature_mat,
                hp_gamma_vec,
                der_input_map.idx_dim(i_entry),
                lin_sol_ptr + 1 + idx_der_vec(static_cast<arma::uword>(i_entry)),
                kern_mat_row_layout.n_row_per_point_w_der(),
                kern_mat_row_layout.n_train_w_der,
                Ydot_B_2ntrain_nfeature_mat.memptr() + kern_mat_row_layout.n_train,
                static_cast<std::ptrdiff_t>(Ydot_B_2ntrain_nfeature_mat.n_rows));
}

// The value entry of every point, (n_train), in one column of a solve, (n_row).
inline void copy_lin_sol_val(
        const KernMatRowLayout& kern_mat_row_layout, const double* lin_sol_ptr, double* lin_sol_val_ptr_out) {
    for (int i_train = 0; i_train < kern_mat_row_layout.n_train; ++i_train)
        lin_sol_val_ptr_out[i_train] = lin_sol_ptr[kern_mat_row_layout.idx_val_row(i_train)];
}

// A gradient-enhanced model's MeanPostOperands for one kernel, from its scaled points and Sigma^-1 r, (n_row).
// der_input_map and idx_der_vec are fill_mean_post_b_rows'.
inline MeanPostOperands build_mean_post_operands(
        const kernel::KernelBase& kern_fun,
        const KernMatRowLayout& kern_mat_row_layout,
        const arma::mat& Ydot_ntrain_nfeature_mat,
        const arma::vec& hp_gamma_vec,
        const DerInputMap& der_input_map,
        const arma::uvec& idx_der_vec,
        const arma::vec& lin_sol_sigma_residual_vec) {
    const arma::uword n_train = Ydot_ntrain_nfeature_mat.n_rows;
    MeanPostOperands operands;
    operands.lin_sol_val_vec.set_size(n_train);
    copy_lin_sol_val(kern_mat_row_layout, lin_sol_sigma_residual_vec.memptr(), operands.lin_sol_val_vec.memptr());

    arma::mat& Ydot_B_2ntrain_nfeature_mat = operands.Ydot_B_2ntrain_nfeature_mat;
    Ydot_B_2ntrain_nfeature_mat.zeros(2 * n_train, Ydot_ntrain_nfeature_mat.n_cols);
    Ydot_B_2ntrain_nfeature_mat.head_rows(n_train) = Ydot_ntrain_nfeature_mat;
    fill_mean_post_b_rows(
            kern_fun,
            kern_mat_row_layout,
            hp_gamma_vec,
            der_input_map,
            idx_der_vec,
            lin_sol_sigma_residual_vec.memptr(),
            Ydot_B_2ntrain_nfeature_mat);
    operands.ydot_b_inner_prod_vec =
            arma::sum(Ydot_ntrain_nfeature_mat % Ydot_B_2ntrain_nfeature_mat.tail_rows(n_train), 1);
    return operands;
}

// The same for a model of one kernel, whose derivatives are the model's.
inline MeanPostOperands build_mean_post_operands(
        const kernel::KernelBase& kern_fun,
        const KernMatRowLayout& kern_mat_row_layout,
        const arma::mat& Ydot_ntrain_nfeature_mat,
        const arma::vec& hp_gamma_vec,
        const arma::vec& lin_sol_sigma_residual_vec) {
    const arma::uvec idx_der_vec = arma::regspace<arma::uvec>(0, kern_mat_row_layout.n_der - 1);
    return build_mean_post_operands(
            kern_fun,
            kern_mat_row_layout,
            Ydot_ntrain_nfeature_mat,
            hp_gamma_vec,
            kern_mat_row_layout.der_input_map(),
            idx_der_vec,
            lin_sol_sigma_residual_vec);
}

// The posterior's sum of products of kernels at these scaled points, whose rows kern_mat_row_layout describes. The
// posterior's stored fields must be complete.
inline kernel::BoundSumOfProducts bind_post_sum_of_products(
        const kernel::KernelSumOfProducts& kern_sum,
        const PosteriorPrecompute& post_precompute,
        const arma::mat& Ydot_nfeature_npoint_mat,
        const KernMatRowLayout& kern_mat_row_layout) {
    HpVal hp_val_struct;
    hp_val_struct.hp_gamma_vec = post_precompute.hp_gamma_vec;
    hp_val_struct.hp_kern_extra_vec = post_precompute.hp_kern_extra_vec;
    hp_val_struct.hp_kern_weight_vec = post_precompute.hp_kern_weight_vec;
    return kernel::bind_sum_of_products(
            kern_sum, Ydot_nfeature_npoint_mat, hp_val_struct, post_precompute.symmetry_spec, kern_mat_row_layout);
}

// Each factor's SumFactorMeanOperands at bound's points.
inline std::vector<SumFactorMeanOperands> build_sum_factor_mean_operands_vec(
        const kernel::BoundSumOfProducts& bound, const arma::vec& lin_sol_sigma_residual_vec) {
    std::vector<SumFactorMeanOperands> operands_vec;
    for (const kernel::BoundFactor& factor : bound.factor_vec) {
        SumFactorMeanOperands operands;
        operands.ydot_train_sq_norm_vec = arma::sum(arma::square(factor.Ydot_npoint_nfeature_mat), 1);
        if (bound.kern_mat_row_layout.has_f_grad())
            operands.mean_post_operands = build_mean_post_operands(
                    factor.kern_fun(),
                    bound.kern_mat_row_layout,
                    factor.Ydot_npoint_nfeature_mat,
                    factor.hp_gamma_vec,
                    factor.kern_mat_row_layout.der_input_map(),
                    factor.idx_der_vec,
                    lin_sol_sigma_residual_vec);
        operands_vec.push_back(std::move(operands));
    }
    return operands_vec;
}

// Derives the fields that no file stores: bound_sum_ptr and sum_factor_mean_operands_vec for a sum of products of
// kernels, else Ydot_ntrain_nfeature_mat and mean_post_operands. Every path that makes a posterior must call this once
// the stored fields are complete.
inline void fill_derived_fields(const kernel::KernelBase& kern_fun, PosteriorPrecompute& post_precompute) {
    if (const kernel::KernelSumOfProducts* kern_sum = kern_fun.sum_of_products()) {
        post_precompute.bound_sum_ptr = std::make_shared<const kernel::BoundSumOfProducts>(bind_post_sum_of_products(
                *kern_sum,
                post_precompute,
                post_precompute.Ydot_nfeature_ntrain_mat,
                post_precompute.kern_mat_row_layout));
        post_precompute.sum_factor_mean_operands_vec = build_sum_factor_mean_operands_vec(
                *post_precompute.bound_sum_ptr, post_precompute.lin_sol_sigma_residual_vec);
        return;
    }
    post_precompute.Ydot_ntrain_nfeature_mat = post_precompute.Ydot_nfeature_ntrain_mat.t();
    if (!post_precompute.kern_mat_row_layout.has_f_grad()) return;
    post_precompute.mean_post_operands = build_mean_post_operands(
            kern_fun,
            post_precompute.kern_mat_row_layout,
            post_precompute.Ydot_ntrain_nfeature_mat,
            post_precompute.hp_gamma_vec,
            post_precompute.lin_sol_sigma_residual_vec);
}

}  // namespace detail
}  // namespace gpflash
