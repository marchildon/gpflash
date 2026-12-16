/**
 * PosteriorEval.hpp -- the posterior mean and variance:
 *
 *     mean(x')     = basis(x')^T hp_beta_vec + sigma_k^2 k_*^T v,   v = Sigma^-1 (f_data_train - Basis hp_beta_vec)
 *     variance(x') = sigma_k^2 ( k(x', x') - sigma_k^2 ||L_Sigma^-1 k_*||^2 )
 *
 * v is solved when the posterior is built, and again on conditioning, and stored, so a mean costs the prior mean plus
 * one dot product against it. basis(x') is the mean model basis at the query point, Basis the mean model basis at the
 * training points, and hp_beta_vec the mean model weights the fit solved in closed form.
 *
 * With PosteriorOptions::include_mean_model_var, the variance adds the mean model variance, the uncertainty the fit
 * left in hp_beta_vec, which universal Kriging's variance carries:
 *
 *     mean_model_var(x') = u^T Zt^-1 u = ||L_Zt^-1 u||^2,   u = basis(x') - sigma_k^2 Basis^T Sigma^-1 k_*
 *
 * Zt = Z + mean_model_eta diag(Z), Z = Basis^T Sigma^-1 Basis, is the matrix the weights were solved against, and L_Zt
 * its factor. Basis^T Sigma^-1 k_* = (L_Sigma^-1 Basis)^T (L_Sigma^-1 k_*) reuses the variance's forward solve, so the
 * term costs O(n_train n_basis) per query. The mean is already universal Kriging's.
 *
 * Each quantity has a single-point form and a batch counterpart, differing only in BLAS level.
 *
 * A gradient-enhanced model asked for the mean, its gradient or both, and no variance, forms no k_*: its (n_row)
 * entries share one c^(k) per training point, so the mean is a sum over the points of one affine product each, and its
 * gradient one more product (MeanPostOperands in PosteriorPrecompute.hpp). The forms at the end take that path.
 */
#pragma once

#include <algorithm>  // std::max, std::min
#include <armadillo>
#include <cstddef>  // std::ptrdiff_t

#include "gpflash/assembly/SymmetryMatrix.hpp"              // calc_symmetry_kern_diag_val_vec
#include "gpflash/core/Platform.hpp"                        // PERF_POST_MEAN_*, calc_n_thread_post_batch, OpenMP
#include "gpflash/kernels/KernelBase.hpp"                   // kernel::KernelBase
#include "gpflash/linear_algebra/Cholesky.hpp"              // the mean model variance's solves against L_Zt
#include "gpflash/linear_algebra/InnerProducts.hpp"         // fill_mat_*_prod, calc_dot_prod_simd, clamp_sq_dist
#include "gpflash/posterior_cache/PosteriorPrecompute.hpp"  // PosteriorPrecompute

namespace gpflash {
namespace detail {

// The query points as the kernel sees them, (n_feature, n_post), centered and scaled as the training points were, and
// their squared column norms in ydot_post_sq_norm_vec_out. The unscaled features are not formed: only an MLL gradient
// reads those, and a query never differentiates by one.
inline arma::mat calc_scaled_post_points_mat(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::mat& X_ndim_npost_mat,
        arma::vec& ydot_post_sq_norm_vec_out) {
    arma::mat Ydot_nfeature_npost_mat = kern_fun.calc_scaled_feature_points_mat(
            X_ndim_npost_mat,
            post_precompute.x_center_vec,
            post_precompute.hp_gamma_vec,
            post_precompute.hp_kern_extra_vec);
    ydot_post_sq_norm_vec_out = arma::sum(arma::square(Ydot_nfeature_npost_mat), 0).t();
    return Ydot_nfeature_npost_mat;
}

// ── Mean ─────────────────────────────────────────────────────────────────────

// One query: the prior mean at x_post_vec, plus one dot against the fit-time residual solve.
inline double calc_mean_post_val(
        const PosteriorPrecompute& post_precompute, const arma::vec& x_post_vec, const arma::vec& k_post_vec) {
    const double prior_mean_post_val =
            post_precompute.mean_model.calc_prior_mean_val(x_post_vec, post_precompute.hp_beta_vec);

    return prior_mean_post_val
            + post_precompute.hp_sig2_k * arma::dot(k_post_vec, post_precompute.lin_sol_sigma_residual_vec);
}

// Batch counterpart: the prior mean at every query, plus one DGEMV.
inline arma::vec calc_mean_post_val_vec(
        const PosteriorPrecompute& post_precompute,
        const arma::mat& X_ndim_npost_mat,
        const arma::mat& K_nrow_npost_mat) {
    arma::vec mean_post_vec =
            post_precompute.hp_sig2_k * (K_nrow_npost_mat.t() * post_precompute.lin_sol_sigma_residual_vec);
    mean_post_vec += post_precompute.mean_model.calc_prior_mean_val_vec(X_ndim_npost_mat, post_precompute.hp_beta_vec);

    return mean_post_vec;
}

// ── The mean and its gradient, in blocks of queries ──────────────────────────
// Without the variance, each k_* is used once, so the queries go in blocks whose k_* stays in cache instead of forming
// the (n_train, n_post) K_*. Per block: k_* from one product with Ydot_ntrain_nfeature and the kernel pass, the mean
// k_*^T v_res, and for the gradient q = v_res .* c^(rdot), Ydot^T Q and Q's column sums, which
// calc_kern_q_Hr_prod_mat finishes. A symmetry model's mirrored term is not handled here.

// The mean at every query and, if d_mean_post_d_x_post_ndim_npost_mat_out is non-null, its gradient (n_dim, n_post).
inline arma::vec calc_mean_post_val_vec_in_blocks(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::mat& X_ndim_npost_mat,
        const double* hp_kern_extra_ptr,
        arma::mat* d_mean_post_d_x_post_ndim_npost_mat_out = nullptr) {
    const arma::uword n_train = static_cast<arma::uword>(post_precompute.n_train);
    const arma::uword n_post = X_ndim_npost_mat.n_cols;
    const bool needs_mean_gradient = d_mean_post_d_x_post_ndim_npost_mat_out != nullptr;
    const arma::mat& Ydot_ntrain_nfeature_mat = post_precompute.Ydot_ntrain_nfeature_mat;
    const double* lin_sol_sigma_residual_ptr = post_precompute.lin_sol_sigma_residual_vec.memptr();

    arma::vec ydot_post_sq_norm_vec;
    const arma::mat Ydot_nfeature_npost_mat =
            calc_scaled_post_points_mat(kern_fun, post_precompute, X_ndim_npost_mat, ydot_post_sq_norm_vec);
    const arma::uword n_feature = Ydot_nfeature_npost_mat.n_rows;

    // Threads by each query's work (Platform.hpp), and blocks small enough that every thread gets one.
    const std::ptrdiff_t n_term_per_post = static_cast<std::ptrdiff_t>(n_train)
            * ((needs_mean_gradient ? 4 : 2) * static_cast<std::ptrdiff_t>(n_feature) + PERF_POST_MEAN_KERN_PASS_TERMS);
    const int n_thread = calc_n_thread_post_batch(
            n_term_per_post, static_cast<std::ptrdiff_t>(n_post), PERF_OMP_POST_MEAN_WORK_PER_THREAD);
    const arma::uword n_post_block_max = std::max<arma::uword>(
            1,
            std::min<arma::uword>(
                    static_cast<arma::uword>(PERF_POST_MEAN_QUERY_BLOCK),
                    (n_post + static_cast<arma::uword>(n_thread) - 1) / static_cast<arma::uword>(n_thread)));
    const arma::uword n_block = (n_post + n_post_block_max - 1) / n_post_block_max;

    // Per-thread scratch for a block's k_* and, with the gradient, its q. Allocated outside the parallel region, where
    // an allocation may throw.
    const arma::uword n_elem_scratch_per_thread = n_train * n_post_block_max * (needs_mean_gradient ? 2 : 1);
    arma::vec scratch_vec(n_elem_scratch_per_thread * static_cast<arma::uword>(n_thread), arma::fill::none);
    arma::vec mean_post_vec(n_post, arma::fill::none);
    if (needs_mean_gradient) d_mean_post_d_x_post_ndim_npost_mat_out->set_size(post_precompute.n_dim, n_post);

#pragma omp parallel for schedule(dynamic, 1) if (n_thread > 1) num_threads(n_thread)
    for (int i_block = 0; i_block < static_cast<int>(n_block); ++i_block) {
        const arma::uword idx_post_first = static_cast<arma::uword>(i_block) * n_post_block_max;
        const arma::uword n_post_block = std::min(n_post_block_max, n_post - idx_post_first);
        double* k_post_block_ptr =
                scratch_vec.memptr() + static_cast<arma::uword>(GPFLASH_OMP_THREAD_NUM()) * n_elem_scratch_per_thread;
        double* q_block_ptr = k_post_block_ptr + n_train * n_post_block_max;

        // The block's queries are consecutive columns, so the product reads them in place.
        fill_mat_mat_prod(
                Ydot_ntrain_nfeature_mat,
                Ydot_nfeature_npost_mat.colptr(idx_post_first),
                static_cast<std::ptrdiff_t>(n_post_block),
                k_post_block_ptr);
        for (arma::uword i_post_block = 0; i_post_block < n_post_block; ++i_post_block) {
            const arma::uword idx_post = idx_post_first + i_post_block;
            // k_post_ptr memory: IN the inner products, then the kernel's input, OUT k_*.
            double* GPFLASH_RESTRICT k_post_ptr = k_post_block_ptr + i_post_block * n_train;
            kern_fun.calc_kern_input_inplace(
                    k_post_ptr,
                    static_cast<int>(n_train),
                    post_precompute.ydot_train_sq_norm_vec.memptr(),
                    ydot_post_sq_norm_vec(idx_post));
            double* GPFLASH_RESTRICT q_ptr = q_block_ptr + i_post_block * n_train;
            if (needs_mean_gradient)
                kern_fun.calc_kern_val_and_common_rdot_inplace(
                        k_post_ptr, static_cast<std::ptrdiff_t>(n_train), hp_kern_extra_ptr, q_ptr);
            else
                kern_fun.calc_kern_val_inplace(k_post_ptr, static_cast<std::ptrdiff_t>(n_train), hp_kern_extra_ptr);
            mean_post_vec(idx_post) = post_precompute.hp_sig2_k
                    * calc_dot_prod_simd(k_post_ptr, lin_sol_sigma_residual_ptr, static_cast<std::ptrdiff_t>(n_train));
            if (!needs_mean_gradient) continue;
            // q_ptr memory: IN c^(rdot), OUT q = v_res .* c^(rdot).
            GPFLASH_OMP_SIMD
            for (arma::uword i_train = 0; i_train < n_train; ++i_train)
                q_ptr[i_train] *= lin_sol_sigma_residual_ptr[i_train];
        }
        if (!needs_mean_gradient) continue;

        // q^T H^(r) for the block, from Ydot^T Q and Q's column sums, as calc_q_Hr_prod_batch_mat forms it.
        const arma::mat q_ntrain_npostblock_mat(
                q_block_ptr, n_train, n_post_block, /*copy_aux_mem=*/false, /*strict=*/true);
        arma::mat q_ydot_sum_nfeature_npostblock_mat(n_feature, n_post_block, arma::fill::none);
        fill_mat_transpose_mat_prod(
                Ydot_ntrain_nfeature_mat,
                q_block_ptr,
                static_cast<std::ptrdiff_t>(n_post_block),
                q_ydot_sum_nfeature_npostblock_mat.memptr());
        const arma::mat Ydot_nfeature_npostblock_mat(
                const_cast<double*>(Ydot_nfeature_npost_mat.colptr(idx_post_first)),
                n_feature,
                n_post_block,
                /*copy_aux_mem=*/false,
                /*strict=*/true);
        d_mean_post_d_x_post_ndim_npost_mat_out->cols(idx_post_first, idx_post_first + n_post_block - 1) =
                kern_fun.calc_kern_q_Hr_prod_mat(
                        Ydot_nfeature_npostblock_mat,
                        q_ydot_sum_nfeature_npostblock_mat,
                        arma::sum(q_ntrain_npostblock_mat, 0),
                        post_precompute.hp_gamma_vec);
    }
    mean_post_vec += post_precompute.mean_model.calc_prior_mean_val_vec(X_ndim_npost_mat, post_precompute.hp_beta_vec);
    if (needs_mean_gradient) {
        arma::mat& d_mean_post_d_x_post_ndim_npost_mat = *d_mean_post_d_x_post_ndim_npost_mat_out;
        d_mean_post_d_x_post_ndim_npost_mat *= post_precompute.hp_sig2_k;
        post_precompute.mean_model.add_d_prior_mean_d_x_post_inplace(
                X_ndim_npost_mat, post_precompute.hp_beta_vec, d_mean_post_d_x_post_ndim_npost_mat);
    }

    return mean_post_vec;
}

// ── The prior variance, k(x', x') ────────────────────────────────────────────
// What the posterior variance starts from. A symmetry model's is the two terms summed, which the kernel alone
// cannot report, so the model is asked rather than the kernel.

inline arma::vec calc_kern_diag_post_val_vec(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::mat& Ydot_nfeature_npost_mat,
        const arma::vec& ydot_post_sq_norm_vec,
        const double* hp_kern_extra_ptr) {
    if (post_precompute.symmetry_spec.is_on())
        return calc_symmetry_kern_diag_val_vec(
                kern_fun,
                Ydot_nfeature_npost_mat,
                ydot_post_sq_norm_vec,
                post_precompute.symmetry_spec,
                hp_kern_extra_ptr);

    return kern_fun.calc_kern_diag_val_vec(ydot_post_sq_norm_vec, hp_kern_extra_ptr);
}

// The single-query counterpart, which reuses the batch form over a one-column matrix where symmetry is on: the
// mirrored diagonal needs the point's flipped-dimension norm, which the scalar interface does not carry.
inline double calc_kern_diag_post_val(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::vec& ydot_post_vec,
        const double ydot_post_sq_norm,
        const double* hp_kern_extra_ptr) {
    if (post_precompute.symmetry_spec.is_on())
        return calc_kern_diag_post_val_vec(
                kern_fun, post_precompute, arma::mat(ydot_post_vec), arma::vec{ydot_post_sq_norm}, hp_kern_extra_ptr)(
                0);

    return kern_fun.calc_kern_diag_val(ydot_post_sq_norm, hp_kern_extra_ptr);
}

// ── Variance ─────────────────────────────────────────────────────────────────

// One query, against the prior variance the caller resolved above, plus mean_model_var_post_val where the caller asked
// for the mean model variance.
inline double calc_var_post_val(
        const PosteriorPrecompute& post_precompute,
        const double kern_diag_val,
        const arma::vec& lin_sol_L_k_post_vec,
        const double mean_model_var_post_val = 0.0) {
    const double var_post_val = post_precompute.hp_sig2_k
                    * (kern_diag_val
                       - post_precompute.hp_sig2_k * arma::dot(lin_sol_L_k_post_vec, lin_sol_L_k_post_vec))
            + mean_model_var_post_val;

    // Clamped because the two terms cancel at a training point and may leave a small negative value. A NaN passes
    // through, as in the batch clamp: std::max returns its first argument when the comparison fails.
    return std::max(var_post_val, 0.0);
}

// Batch counterpart. lin_sol_L_K_nrow_npost_mat holds the forward half solves as columns; mean_model_var_post_vec is
// empty or one mean model variance per query.
inline arma::vec calc_var_post_val_vec(
        const PosteriorPrecompute& post_precompute,
        const arma::vec& kern_diag_val_vec,
        const arma::mat& lin_sol_L_K_nrow_npost_mat,
        const arma::vec& mean_model_var_post_vec = arma::vec()) {
    const arma::vec quad_form_vec = arma::sum(arma::square(lin_sol_L_K_nrow_npost_mat), 0).t();
    arma::vec var_post_vec =
            post_precompute.hp_sig2_k * (kern_diag_val_vec - post_precompute.hp_sig2_k * quad_form_vec);
    if (!mean_model_var_post_vec.is_empty()) var_post_vec += mean_model_var_post_vec;

    // Clamped for the same reason as the single-query form above.
    return arma::clamp(var_post_vec, 0.0, arma::datum::inf);
}

// ── The mean model variance ──────────────────────────────────────────────────

// L_Zt^-1 u for every query (n_basis, n_post), whose column squared norms are the mean model variances (file header).
// lin_sol_L_K_nrow_npost_mat holds the forward half solves L_Sigma^-1 k_* as columns.
inline arma::mat calc_lin_sol_L_mean_model_gram_basis_residual_mat(
        const PosteriorPrecompute& post_precompute,
        const arma::mat& X_ndim_npost_mat,
        const arma::mat& lin_sol_L_K_nrow_npost_mat) {
    // u = basis(x') - sigma_k^2 (L_Sigma^-1 Basis)^T (L_Sigma^-1 k_*), then the forward solve against L_Zt in place.
    arma::mat lin_sol_L_mean_model_gram_basis_residual_nbasis_npost_mat =
            post_precompute.mean_model.calc_basis_mat(X_ndim_npost_mat).t();
    lin_sol_L_mean_model_gram_basis_residual_nbasis_npost_mat -= post_precompute.hp_sig2_k
            * (post_precompute.lin_sol_L_Basis_nrow_nbasis_mat.t() * lin_sol_L_K_nrow_npost_mat);
    solve_chol_forward_mat_inplace(
            post_precompute.L_mean_model_gram_mat_lower, lin_sol_L_mean_model_gram_basis_residual_nbasis_npost_mat);

    return lin_sol_L_mean_model_gram_basis_residual_nbasis_npost_mat;
}

// One query's L_Zt^-1 u, (n_basis).
inline arma::vec calc_lin_sol_L_mean_model_gram_basis_residual_vec(
        const PosteriorPrecompute& post_precompute,
        const arma::vec& x_post_vec,
        const arma::vec& lin_sol_L_k_post_vec) {
    arma::vec lin_sol_L_mean_model_gram_basis_residual_vec = post_precompute.mean_model.calc_basis_mat(x_post_vec).t();
    lin_sol_L_mean_model_gram_basis_residual_vec -=
            post_precompute.hp_sig2_k * (post_precompute.lin_sol_L_Basis_nrow_nbasis_mat.t() * lin_sol_L_k_post_vec);
    solve_chol_forward_vec_inplace(
            post_precompute.L_mean_model_gram_mat_lower, lin_sol_L_mean_model_gram_basis_residual_vec);

    return lin_sol_L_mean_model_gram_basis_residual_vec;
}

// ── A gradient-enhanced mean and its gradient, without k_* ───────────────────
// Per query, by MeanPostOperands (PosteriorPrecompute.hpp): the product p = Ydot_B ydot', one pass over the training
// points with one exponential each, and for the gradient the product Ydot_B^T [q; c^(rdot)], whose operand that pass
// leaves where p was. A single query takes each product as one matrix-vector product, a batch as one matrix-matrix
// product per block of queries.

// The calling thread's scratch for a single query, at least n_elem doubles, 4 n_train, kept between queries: a fresh
// allocation is paged in again on every query, which at a few thousand training points costs as much as the query.
// Resized when too small or more than SCRATCH_SLACK times too large, so a thread holds at most that multiple of its
// latest need. A batch allocates its own, which it amortizes.
inline double* get_mean_post_scratch_ptr(const arma::uword n_elem) {
    constexpr arma::uword SCRATCH_SLACK = 4;
    thread_local arma::vec scratch_vec;
    if (scratch_vec.n_elem < n_elem || scratch_vec.n_elem > SCRATCH_SLACK * n_elem) {
        scratch_vec.reset();  // set_size alone keeps a larger buffer when it shrinks
        scratch_vec.set_size(n_elem);
    }
    return scratch_vec.memptr();
}

// One query's sum from its product p, prod_ptr (2 n_train), with kern_scratch_ptr (2 n_train) for the kernel's pass.
// With has_grad, also leaves [q; c^(rdot)] in prod_ptr and the sum of q in q_sum_out. prod_ptr memory: IN p, then the
// squared distances, held to the kernel's range as the gradient-free k_* holds them, and t; OUT with has_grad,
// [q; c^(rdot)].
inline double calc_mean_post_sum_from_prod_with_f_grad(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const double ydot_post_sq_norm,
        const double* hp_kern_extra_ptr,
        double* GPFLASH_RESTRICT prod_ptr,
        double* GPFLASH_RESTRICT kern_scratch_ptr,
        const bool has_grad,
        double& q_sum_out) {
    const std::ptrdiff_t n_train = post_precompute.n_train;
    const MeanPostOperands& operands = post_precompute.mean_post_operands;
    const double* GPFLASH_RESTRICT ydot_train_sq_norm_ptr = post_precompute.ydot_train_sq_norm_vec.memptr();
    const double* GPFLASH_RESTRICT ydot_b_inner_prod_ptr = operands.ydot_b_inner_prod_vec.memptr();
    double* GPFLASH_RESTRICT rdot_sq_norm_ptr = prod_ptr;
    double* GPFLASH_RESTRICT t_ptr = prod_ptr + n_train;
    GPFLASH_OMP_SIMD
    for (std::ptrdiff_t i_train = 0; i_train < n_train; ++i_train) {
        rdot_sq_norm_ptr[i_train] =
                clamp_sq_dist(ydot_post_sq_norm + ydot_train_sq_norm_ptr[i_train] - 2.0 * rdot_sq_norm_ptr[i_train]);
        t_ptr[i_train] -= ydot_b_inner_prod_ptr[i_train];
    }
    const double* lin_sol_val_ptr = operands.lin_sol_val_vec.memptr();
    if (!has_grad)
        return kern_fun.calc_mean_post_sum_with_f_grad(
                rdot_sq_norm_ptr, t_ptr, n_train, hp_kern_extra_ptr, lin_sol_val_ptr, kern_scratch_ptr);
    return kern_fun.calc_mean_post_sum_and_grad_factors_with_f_grad_inplace(
            rdot_sq_norm_ptr, t_ptr, n_train, hp_kern_extra_ptr, lin_sol_val_ptr, kern_scratch_ptr, q_sum_out);
}

// The gradient of one query's sum, d_mean_post_sum_ptr (n_dim), entry l hp_gamma_l (ydot'_l q_sum - grad_prod_l),
// from grad_prod_ptr (n_dim), the product Ydot_B^T [q; c^(rdot)] of that query. The two may be the same array.
inline void fill_d_mean_post_sum_with_f_grad(
        const PosteriorPrecompute& post_precompute,
        const double* ydot_post_ptr,
        const double q_sum,
        const double* grad_prod_ptr,
        double* d_mean_post_sum_ptr) {
    const double* hp_gamma_ptr = post_precompute.hp_gamma_vec.memptr();
    for (int i_dim = 0; i_dim < post_precompute.n_dim; ++i_dim)
        d_mean_post_sum_ptr[i_dim] = hp_gamma_ptr[i_dim] * (ydot_post_ptr[i_dim] * q_sum - grad_prod_ptr[i_dim]);
}

// One query: the mean, and with d_mean_post_d_x_post_vec_out non-null its gradient, (n_dim).
inline double calc_mean_post_val_with_f_grad(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::vec& x_post_vec,
        const arma::vec& ydot_post_vec,
        const double ydot_post_sq_norm,
        const double* hp_kern_extra_ptr,
        arma::vec* d_mean_post_d_x_post_vec_out = nullptr) {
    const MeanPostOperands& operands = post_precompute.mean_post_operands;
    const arma::uword n_train = static_cast<arma::uword>(post_precompute.n_train);
    const bool has_grad = d_mean_post_d_x_post_vec_out != nullptr;

    // The product, then the kernel's scratch.
    double* prod_ptr = get_mean_post_scratch_ptr(4 * n_train);
    fill_mat_vec_prod(operands.Ydot_B_2ntrain_ndim_mat, ydot_post_vec.memptr(), prod_ptr);
    double q_sum = 0.0;
    const double mean_post_sum = calc_mean_post_sum_from_prod_with_f_grad(
            kern_fun,
            post_precompute,
            ydot_post_sq_norm,
            hp_kern_extra_ptr,
            prod_ptr,
            prod_ptr + 2 * n_train,
            has_grad,
            q_sum);

    if (has_grad) {
        // prod_ptr now holds [q; c^(rdot)]. The gradient's product is written to the output, then finished in place.
        arma::vec& d_mean_post_d_x_post_vec = *d_mean_post_d_x_post_vec_out;
        d_mean_post_d_x_post_vec.set_size(ydot_post_vec.n_elem);
        double* d_mean_post_ptr = d_mean_post_d_x_post_vec.memptr();
        fill_mat_transpose_vec_prod(operands.Ydot_B_2ntrain_ndim_mat, prod_ptr, d_mean_post_ptr);
        fill_d_mean_post_sum_with_f_grad(
                post_precompute, ydot_post_vec.memptr(), q_sum, d_mean_post_ptr, d_mean_post_ptr);
        d_mean_post_d_x_post_vec *= post_precompute.hp_sig2_k;
        post_precompute.mean_model.add_d_prior_mean_d_x_post_inplace(
                x_post_vec, post_precompute.hp_beta_vec, d_mean_post_d_x_post_vec);
    }
    return post_precompute.mean_model.calc_prior_mean_val(x_post_vec, post_precompute.hp_beta_vec)
            + post_precompute.hp_sig2_k * mean_post_sum;
}

// Batch counterpart, in blocks of queries: per block one matrix-matrix product, one kernel pass per query and, for the
// gradient, one more product, a block at a time on the threads its work earns. Each thread owns one slice of scratch,
// so no block allocates. Returns the means; with d_mean_post_d_x_post_ndim_npost_mat_out non-null, also writes their
// gradients, (n_dim, n_post).
inline arma::vec calc_mean_post_val_vec_with_f_grad(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::mat& X_ndim_npost_mat,
        const double* hp_kern_extra_ptr,
        arma::mat* d_mean_post_d_x_post_ndim_npost_mat_out = nullptr) {
    const arma::uword n_train = static_cast<arma::uword>(post_precompute.n_train);
    const arma::uword n_dim = static_cast<arma::uword>(post_precompute.n_dim);
    const arma::uword n_post = X_ndim_npost_mat.n_cols;
    const MeanPostOperands& operands = post_precompute.mean_post_operands;
    const bool has_grad = d_mean_post_d_x_post_ndim_npost_mat_out != nullptr;

    // As build_post_cross_cov_batch forms them, for the only consumer on this path.
    const arma::mat Ydot_nfeature_npost_mat = kern_fun.calc_scaled_feature_points_mat(
            X_ndim_npost_mat,
            post_precompute.x_center_vec,
            post_precompute.hp_gamma_vec,
            post_precompute.hp_kern_extra_vec);
    const arma::vec ydot_post_sq_norm_vec = arma::sum(arma::square(Ydot_nfeature_npost_mat), 0).t();

    // At most PERF_POST_MEAN_QUERY_BLOCK queries per block, and fewer where every thread would not get one. At least
    // one, so an empty batch makes no block. The gradient's product costs what the first one does.
    const std::ptrdiff_t n_term_per_post = static_cast<std::ptrdiff_t>(n_train)
            * ((has_grad ? 4 : 2) * static_cast<std::ptrdiff_t>(n_dim) + PERF_POST_MEAN_KERN_PASS_TERMS);
    const int n_thread = calc_n_thread_post_batch(
            n_term_per_post, static_cast<std::ptrdiff_t>(n_post), PERF_OMP_POST_MEAN_WORK_PER_THREAD);
    const arma::uword n_post_per_block = std::max<arma::uword>(
            1,
            std::min<arma::uword>(
                    static_cast<arma::uword>(PERF_POST_MEAN_QUERY_BLOCK),
                    (n_post + static_cast<arma::uword>(n_thread) - 1) / static_cast<arma::uword>(n_thread)));
    const arma::uword n_block = (n_post + n_post_per_block - 1) / n_post_per_block;

    // Each thread's slice of the scratch: its block's products, a column per query, the kernel's scratch, and the sums
    // of q. Allocated here, outside the parallel region, where an allocation may raise.
    const arma::uword n_scratch_per_thread = 2 * n_train * (n_post_per_block + 1) + n_post_per_block;
    arma::vec scratch_vec(n_scratch_per_thread * static_cast<arma::uword>(n_thread), arma::fill::none);
    double* scratch_ptr = scratch_vec.memptr();
    arma::vec mean_post_vec(n_post, arma::fill::none);
    if (has_grad) d_mean_post_d_x_post_ndim_npost_mat_out->set_size(n_dim, n_post);

#pragma omp parallel for schedule(dynamic, 1) if (n_thread > 1) num_threads(n_thread)
    for (int i_block = 0; i_block < static_cast<int>(n_block); ++i_block) {
        const arma::uword idx_post_first = static_cast<arma::uword>(i_block) * n_post_per_block;
        const std::ptrdiff_t n_post_block =
                static_cast<std::ptrdiff_t>(std::min(n_post_per_block, n_post - idx_post_first));
        double* prod_ptr = scratch_ptr + static_cast<arma::uword>(GPFLASH_OMP_THREAD_NUM()) * n_scratch_per_thread;
        double* kern_scratch_ptr = prod_ptr + 2 * n_train * n_post_per_block;
        double* q_sum_ptr = kern_scratch_ptr + 2 * n_train;

        // The block's queries are consecutive columns, so the products read and write them in place.
        fill_mat_mat_prod(
                operands.Ydot_B_2ntrain_ndim_mat,
                Ydot_nfeature_npost_mat.colptr(idx_post_first),
                n_post_block,
                prod_ptr);
        for (std::ptrdiff_t i_post_block = 0; i_post_block < n_post_block; ++i_post_block) {
            const arma::uword idx_post = idx_post_first + static_cast<arma::uword>(i_post_block);
            mean_post_vec(idx_post) = post_precompute.hp_sig2_k
                    * calc_mean_post_sum_from_prod_with_f_grad(
                                              kern_fun,
                                              post_precompute,
                                              ydot_post_sq_norm_vec(idx_post),
                                              hp_kern_extra_ptr,
                                              prod_ptr + i_post_block * 2 * static_cast<std::ptrdiff_t>(n_train),
                                              kern_scratch_ptr,
                                              has_grad,
                                              q_sum_ptr[i_post_block]);
        }
        if (!has_grad) continue;

        // prod_ptr now holds [q; c^(rdot)] per query. The gradient's product is written to the output's columns, then
        // finished in place.
        double* d_mean_post_ptr = d_mean_post_d_x_post_ndim_npost_mat_out->colptr(idx_post_first);
        fill_mat_transpose_mat_prod(operands.Ydot_B_2ntrain_ndim_mat, prod_ptr, n_post_block, d_mean_post_ptr);
        for (std::ptrdiff_t i_post_block = 0; i_post_block < n_post_block; ++i_post_block) {
            const arma::uword idx_post = idx_post_first + static_cast<arma::uword>(i_post_block);
            double* d_mean_post_col_ptr = d_mean_post_ptr + i_post_block * static_cast<std::ptrdiff_t>(n_dim);
            fill_d_mean_post_sum_with_f_grad(
                    post_precompute,
                    Ydot_nfeature_npost_mat.colptr(idx_post),
                    q_sum_ptr[i_post_block],
                    d_mean_post_col_ptr,
                    d_mean_post_col_ptr);
        }
    }
    mean_post_vec += post_precompute.mean_model.calc_prior_mean_val_vec(X_ndim_npost_mat, post_precompute.hp_beta_vec);
    if (has_grad) {
        arma::mat& d_mean_post_d_x_post_ndim_npost_mat = *d_mean_post_d_x_post_ndim_npost_mat_out;
        d_mean_post_d_x_post_ndim_npost_mat *= post_precompute.hp_sig2_k;
        post_precompute.mean_model.add_d_prior_mean_d_x_post_inplace(
                X_ndim_npost_mat, post_precompute.hp_beta_vec, d_mean_post_d_x_post_ndim_npost_mat);
    }

    return mean_post_vec;
}

}  // namespace detail
}  // namespace gpflash
