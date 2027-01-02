/**
 * SumPosteriorMean.hpp -- the posterior mean of a sum of products of kernels and its gradient, for queries that ask for
 * no variance. It forms no K_*, as the same mean of one kernel does not (PosteriorEval.hpp).
 *
 * The equations are SumPosteriorKernel.hpp's for the column lin_sol_sigma_residual_vec, whose vectors b the posterior
 * keeps (MeanPostOperands). So each factor costs what one kernel does: a product with its points that gives the
 * distances and s_f, one exponential per point, and for the gradient the transposed product.
 */
#pragma once

#include <algorithm>  // std::copy_n, std::max, std::min
#include <armadillo>
#include <cstddef>  // std::ptrdiff_t
#include <vector>

#include "gpflash/core/Platform.hpp"     // the OpenMP helpers
#include "gpflash/core/ThreadLimit.hpp"  // ScopedThreadLimit
#include "gpflash/kernels/sum_of_products/BoundSumOfProducts.hpp"
#include "gpflash/kernels/sum_of_products/PairRun.hpp"
#include "gpflash/linear_algebra/InnerProducts.hpp"  // fill_mat_*_prod, calc_dot_prod_simd
#include "gpflash/linear_algebra/VecLoops.hpp"
#include "gpflash/posterior_cache/PosteriorPrecompute.hpp"  // PosteriorPrecompute, SumFactorMeanOperands
#include "gpflash/posterior_eval/PosteriorEval.hpp"         // make_mean_post_blocks, scale_and_add_prior_mean_inplace
#include "gpflash/posterior_eval/SumPosteriorKernel.hpp"    // fill_factor_query, add_factor_grad, fill_q_and_c

namespace gpflash {
namespace detail {

// One thread's work on a block of queries. Everything is allocated in the constructor.
class SumMeanSweep {
   public:
    SumMeanSweep(const PosteriorPrecompute& post_precompute, const arma::uword n_post_block_max, const bool has_grad)
            : bound_(*post_precompute.bound_sum_ptr),
              operands_vec_(post_precompute.sum_factor_mean_operands_vec),
              lin_sol_val_ptr_(post_precompute.lin_sol_sigma_residual_vec.memptr()),
              has_f_grad_(post_precompute.kern_mat_row_layout.has_f_grad()),
              has_grad_(has_grad),
              n_train_(post_precompute.kern_mat_row_layout.n_train),
              pair_run_(bound_, kernel::HrInputs::None),
              term_val_vec_(n_train_, arma::fill::none),
              d_factor_d_x_vec_(post_precompute.kern_mat_row_layout.n_dim, arma::fill::none) {
        if (has_f_grad_) {
            lin_sol_val_ptr_ = operands_vec_.front().mean_post_operands.lin_sol_val_vec.memptr();
            v_plus_u_vec_.set_size(n_train_);
        }

        // The factors of a term use the blocks in turn, so each block fits the largest of them.
        const int n_feature_max = calc_n_feature_max(bound_);
        int n_factor_max = 0;
        for (const kernel::EvalTerm& eval_term : bound_.eval_term_vec)
            n_factor_max = std::max(n_factor_max, eval_term.n_factor());
        factor_block_vec_.resize(n_factor_max);
        for (FactorBlock& block : factor_block_vec_) {
            block.ydot_post_vec.set_size(n_feature_max * n_post_block_max);
            block.prod_vec.set_size(select_points_mat(0).n_rows * n_post_block_max);
            if (!has_grad) continue;
            block.q_sum_vec.set_size(n_post_block_max);
            block.q_ydot_sum_vec.set_size(n_feature_max * n_post_block_max);
        }
    }

    // Adds the block's sums over the training points to mean_post_sum_ptr, (n_post_block), and with the gradient their
    // derivatives to d_x_post_ptr, (n_dim, n_post_block). ydot_post_ptr is the block's (n_feature, n_post_block).
    void add_mean_post_sum_block(
            const double* ydot_post_ptr,
            const std::ptrdiff_t n_post_block,
            double* mean_post_sum_ptr,
            double* d_x_post_ptr) {
        for (const kernel::EvalTerm& eval_term : bound_.eval_term_vec) {
            for (int i_factor = eval_term.idx_factor_begin; i_factor < eval_term.idx_factor_end; ++i_factor)
                fill_factor_block_prod(eval_term, i_factor, ydot_post_ptr, n_post_block);
            for (std::ptrdiff_t i_post = 0; i_post < n_post_block; ++i_post)
                mean_post_sum_ptr[i_post] += calc_term_sum(eval_term, i_post);
            if (!has_grad_) continue;
            for (int i_factor = eval_term.idx_factor_begin; i_factor < eval_term.idx_factor_end; ++i_factor)
                add_factor_block_grad(eval_term, i_factor, n_post_block, d_x_post_ptr);
        }
    }

   private:
    // One factor over the block of queries. n_row is n_train, or 2 n_train in a gradient-enhanced model.
    struct FactorBlock {
        arma::vec ydot_post_vec;  // (n_feature, n_post_block) its part of the queries, mirrored for a mirrored term
        // (n_row, n_post_block) IN the products with its points, OUT with the gradient q_f, then c_f
        arma::vec prod_vec;
        arma::vec q_sum_vec;       // (n_post_block) sum_i q_f,i
        arma::vec q_ydot_sum_vec;  // (n_feature, n_post_block) the transposed products
    };

    FactorBlock& factor_block(const kernel::EvalTerm& eval_term, const int idx_factor) {
        return factor_block_vec_[idx_factor - eval_term.idx_factor_begin];
    }

    // The factor's points, one per row, and below them its vectors b in a gradient-enhanced model.
    const arma::mat& select_points_mat(const int idx_factor) const {
        if (has_f_grad_) return operands_vec_[idx_factor].mean_post_operands.Ydot_B_2ntrain_nfeature_mat;
        return bound_.factor_vec[idx_factor].Ydot_npoint_nfeature_mat;
    }

    double* prod_ptr(const kernel::EvalTerm& eval_term, const int idx_factor, const std::ptrdiff_t i_post) {
        const std::ptrdiff_t n_row = static_cast<std::ptrdiff_t>(select_points_mat(idx_factor).n_rows);
        return factor_block(eval_term, idx_factor).prod_vec.memptr() + i_post * n_row;
    }

    void fill_factor_block_prod(
            const kernel::EvalTerm& eval_term,
            const int idx_factor,
            const double* ydot_post_ptr,
            const std::ptrdiff_t n_post_block) {
        const kernel::BoundFactor& factor = bound_.factor_vec[idx_factor];
        FactorBlock& block = factor_block(eval_term, idx_factor);
        for (std::ptrdiff_t i_post = 0; i_post < n_post_block; ++i_post)
            fill_factor_query(
                    factor,
                    eval_term.is_mirrored,
                    ydot_post_ptr + i_post * bound_.n_feature(),
                    block.ydot_post_vec.memptr() + i_post * factor.placed.n_feature);
        fill_mat_mat_prod(
                select_points_mat(idx_factor), block.ydot_post_vec.memptr(), n_post_block, block.prod_vec.memptr());
    }

    // The term's sum over the training points at one query. With the gradient, leaves q_f and c_f where the products
    // were.
    double calc_term_sum(const kernel::EvalTerm& eval_term, const std::ptrdiff_t i_post) {
        for (int i_factor = eval_term.idx_factor_begin; i_factor < eval_term.idx_factor_end; ++i_factor) {
            const std::ptrdiff_t n_feature = bound_.factor_vec[i_factor].placed.n_feature;
            const double* ydot_ptr = factor_block(eval_term, i_factor).ydot_post_vec.memptr() + i_post * n_feature;
            pair_run_.set_factor_pairs_from_inner_prod(
                    i_factor,
                    prod_ptr(eval_term, i_factor, i_post),
                    operands_vec_[i_factor].ydot_train_sq_norm_vec.memptr(),
                    calc_dot_prod_simd(ydot_ptr, ydot_ptr, n_feature));
        }
        pair_run_.fill_prod_stationary(eval_term, term_val_vec_.memptr());
        if (has_f_grad_) return calc_term_sum_with_f_grad(eval_term, i_post);

        if (has_grad_) {
            pair_run_.fill_ratios(eval_term, /*n_ratio=*/1);
            for (int i_factor = eval_term.idx_factor_begin; i_factor < eval_term.idx_factor_end; ++i_factor) {
                double* q_ptr = prod_ptr(eval_term, i_factor, i_post);
                pair_run_.fill_weighted_common_rdot(
                        eval_term, i_factor, term_val_vec_.memptr(), lin_sol_val_ptr_, q_ptr);
                factor_block(eval_term, i_factor).q_sum_vec(i_post) = calc_sum_simd(q_ptr, n_train_);
            }
        }
        pair_run_.multiply_by_prod_inner(eval_term, /*idx_factor_skip=*/-1, term_val_vec_.memptr());
        return eval_term.scale * calc_dot_prod_simd(term_val_vec_.memptr(), lin_sol_val_ptr_, n_train_);
    }

    // The same with derivatives in the data, where every factor is stationary.
    double calc_term_sum_with_f_grad(const kernel::EvalTerm& eval_term, const std::ptrdiff_t i_post) {
        int n_ratio = 1;
        if (has_grad_) n_ratio = 2;
        pair_run_.fill_ratios(eval_term, n_ratio);
        term_val_vec_ *= eval_term.scale;

        std::copy_n(lin_sol_val_ptr_, n_train_, v_plus_u_vec_.memptr());
        for (int i_factor = eval_term.idx_factor_begin; i_factor < eval_term.idx_factor_end; ++i_factor) {
            // s_ptr memory: IN ydot'_f . b_f, OUT s_f.
            double* s_ptr = prod_ptr(eval_term, i_factor, i_post) + n_train_;
            subtract_from_inplace(
                    operands_vec_[i_factor].mean_post_operands.ydot_b_inner_prod_vec.memptr(), n_train_, s_ptr);
            add_prod_inplace(
                    pair_run_.factor_run(i_factor).ratio_rdot_vec.memptr(), s_ptr, n_train_, v_plus_u_vec_.memptr());
        }

        if (has_grad_)
            for (int i_factor = eval_term.idx_factor_begin; i_factor < eval_term.idx_factor_end; ++i_factor) {
                const kernel::FactorRun& run = pair_run_.factor_run(i_factor);
                factor_block(eval_term, i_factor).q_sum_vec(i_post) = fill_q_and_c(
                        term_val_vec_.memptr(),
                        v_plus_u_vec_.memptr(),
                        run.ratio_rdot_vec.memptr(),
                        run.ratio_rdot2_vec.memptr(),
                        n_train_,
                        prod_ptr(eval_term, i_factor, i_post));
            }
        return calc_dot_prod_simd(term_val_vec_.memptr(), v_plus_u_vec_.memptr(), n_train_);
    }

    void add_factor_block_grad(
            const kernel::EvalTerm& eval_term,
            const int idx_factor,
            const std::ptrdiff_t n_post_block,
            double* d_x_post_ptr) {
        const kernel::BoundFactor& factor = bound_.factor_vec[idx_factor];
        FactorBlock& block = factor_block(eval_term, idx_factor);
        fill_mat_transpose_mat_prod(
                select_points_mat(idx_factor), block.prod_vec.memptr(), n_post_block, block.q_ydot_sum_vec.memptr());
        for (std::ptrdiff_t i_post = 0; i_post < n_post_block; ++i_post)
            add_factor_grad(
                    factor,
                    eval_term.is_mirrored,
                    block.ydot_post_vec.memptr() + i_post * factor.placed.n_feature,
                    block.q_sum_vec(i_post),
                    block.q_ydot_sum_vec.memptr() + i_post * factor.placed.n_feature,
                    d_factor_d_x_vec_.memptr(),
                    d_x_post_ptr + i_post * bound_.kern_mat_row_layout.n_dim);
    }

    const kernel::BoundSumOfProducts& bound_;
    const std::vector<SumFactorMeanOperands>& operands_vec_;
    const double* lin_sol_val_ptr_;  // (n_train) v
    bool has_f_grad_;                // whether the data has derivatives
    bool has_grad_;                  // whether the queries ask for the mean's gradient
    std::ptrdiff_t n_train_;
    kernel::PairRun pair_run_;
    arma::vec term_val_vec_;                     // (n_train) k_t
    arma::vec v_plus_u_vec_;                     // (n_train) v + u, in a gradient-enhanced model
    std::vector<FactorBlock> factor_block_vec_;  // one per factor of the largest term
    arma::vec d_factor_d_x_vec_;                 // (n_dim) at most, one factor's
};

// The mean at every query and, with d_mean_post_d_x_post_ndim_npost_mat_out non-null, its gradient, (n_dim, n_post).
inline arma::vec calc_sum_mean_post_val_vec(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const arma::mat& X_ndim_npost_mat,
        arma::mat* d_mean_post_d_x_post_ndim_npost_mat_out = nullptr) {
    const kernel::BoundSumOfProducts& bound = *post_precompute.bound_sum_ptr;
    const arma::uword n_post = X_ndim_npost_mat.n_cols;
    const bool has_grad = d_mean_post_d_x_post_ndim_npost_mat_out != nullptr;
    const arma::mat Ydot_nfeature_npost_mat = kern_fun.calc_scaled_feature_points_mat(
            X_ndim_npost_mat,
            post_precompute.x_center_vec,
            post_precompute.hp_gamma_vec,
            post_precompute.hp_kern_extra_vec);

    // Every factor of every evaluated term is one pass of a kernel over its own features.
    int n_factor_pass = 0, n_feature_pass = 0;
    for (const kernel::EvalTerm& eval_term : bound.eval_term_vec)
        for (int i_factor = eval_term.idx_factor_begin; i_factor < eval_term.idx_factor_end; ++i_factor) {
            ++n_factor_pass;
            n_feature_pass += bound.factor_vec[i_factor].placed.n_feature;
        }
    const MeanPostBlocks blocks = make_mean_post_blocks(
            static_cast<arma::uword>(post_precompute.kern_mat_row_layout.n_train),
            static_cast<arma::uword>(n_feature_pass),
            n_post,
            has_grad,
            n_factor_pass);
    // Allocated outside the parallel region, where an allocation may throw.
    std::vector<SumMeanSweep> sweep_vec;
    sweep_vec.reserve(static_cast<std::size_t>(blocks.n_thread));
    for (int i_thread = 0; i_thread < blocks.n_thread; ++i_thread)
        sweep_vec.emplace_back(post_precompute, blocks.n_post_block_max, has_grad);

    // mean_post_vec memory: IN the sums over the training points, OUT the means. The gradient's likewise.
    arma::vec mean_post_vec(n_post, arma::fill::zeros);
    if (has_grad) d_mean_post_d_x_post_ndim_npost_mat_out->zeros(X_ndim_npost_mat.n_rows, n_post);
    // One thread per BLAS call, as in calc_mean_post_val_vec_in_blocks.
    const ScopedThreadLimit thread_limit(blocks.n_thread);
#pragma omp parallel for schedule(dynamic, 1) if (blocks.n_thread > 1) num_threads(blocks.n_thread)
    for (int i_block = 0; i_block < static_cast<int>(blocks.n_block); ++i_block) {
        const arma::uword idx_post_first = static_cast<arma::uword>(i_block) * blocks.n_post_block_max;
        double* d_x_post_ptr = nullptr;
        if (has_grad) d_x_post_ptr = d_mean_post_d_x_post_ndim_npost_mat_out->colptr(idx_post_first);
        sweep_vec[GPFLASH_OMP_THREAD_NUM()].add_mean_post_sum_block(
                Ydot_nfeature_npost_mat.colptr(idx_post_first),
                static_cast<std::ptrdiff_t>(std::min(blocks.n_post_block_max, n_post - idx_post_first)),
                mean_post_vec.memptr() + idx_post_first,
                d_x_post_ptr);
    }
    scale_and_add_prior_mean_inplace(
            post_precompute, X_ndim_npost_mat, mean_post_vec, d_mean_post_d_x_post_ndim_npost_mat_out);
    return mean_post_vec;
}

}  // namespace detail
}  // namespace gpflash
