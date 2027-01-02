/**
 * SumPosteriorKernel.hpp -- what the posterior reads of a sum of products of kernels: the cross-covariance K_* between
 * the points of a BoundSumOfProducts and the queries, its derivative in the queries, and k(x', x').
 *
 * The points are the training points, or some of the query points where a covariance among those is formed. With
 * k_t = prod_f k_tf a term of the sum, r = x_i - S x' (S = I unless the term is mirrored), and a_f, b_f, hr_f, g and H
 * as in PairRun.hpp (the symbols are in NOTATION.md), point i's rows of K_* are the sum over the terms of k_t [1; g].
 * For one column lin_sol, with v_i its value entry at point i and b_f,i the vector its derivative entries make for
 * factor f (KernelBase::fill_mean_post_b), a term's part of K_*^T lin_sol and its gradient in the factor's scaled query
 * ydot'_f, taken at S x' for a mirrored term, are
 *
 *     s_f,i = (ydot_f,i - ydot'_f) . b_f,i,   u_i = sum_f a_f,i s_f,i
 *     sum_i k_t,i (v_i + u_i)
 *     ydot'_f sum_i q_f,i - sum_i ( q_f,i ydot_f,i + c_f,i b_f,i ),
 *     q_f = k_t ((v + u) a_f + (b_f - a_f^2) s_f),   c_f = k_t a_f
 *
 * and s = u = 0 without derivatives in the data. Each line is a loop over the points for one factor or one feature, so
 * all of them run at the CPU's vector width. The exponentials are in k_t alone, whose values calc_sum_cross_kern_mat
 * can keep for the derivative.
 *
 * A query of the mean and its gradient alone forms no K_* (SumPosteriorMean.hpp).
 */
#pragma once

#include <algorithm>  // std::copy_n, std::max
#include <armadillo>
#include <cstddef>  // std::ptrdiff_t
#include <utility>  // std::move
#include <vector>

#include "gpflash/assembly/SymmetryMatrix.hpp"    // the mirrored diagonal of one factor
#include "gpflash/core/PerformanceConstants.hpp"  // PERF_OMP_POST_MEAN_WORK_PER_THREAD, PERF_POST_MEAN_KERN_PASS_TERMS
#include "gpflash/core/Platform.hpp"              // the OpenMP helpers
#include "gpflash/core/ThreadLimit.hpp"           // ScopedThreadLimit, calc_n_thread_post_batch
#include "gpflash/inputs/SymmetrySpec.hpp"        // SymmetrySpec
#include "gpflash/kernels/sum_of_products/BoundSumOfProducts.hpp"
#include "gpflash/kernels/sum_of_products/PairRun.hpp"
#include "gpflash/linear_algebra/InnerProducts.hpp"  // fill_mat_transpose_vec_prod
#include "gpflash/linear_algebra/VecLoops.hpp"
#include "gpflash/posterior_cache/PosteriorPrecompute.hpp"  // copy_lin_sol_val, fill_mean_post_b_rows

namespace gpflash {
namespace detail {

// ── Shared with the mean (SumPosteriorMean.hpp) ──────────────────────────────

// The factor's part of a scaled query, (n_feature) of the factor, at S x' for a mirrored term.
inline void fill_factor_query(
        const kernel::BoundFactor& factor,
        const bool is_mirrored,
        const double* ydot_post_ptr,
        double* ydot_factor_ptr_out) {
    std::copy_n(ydot_post_ptr + factor.placed.idx_feature, factor.placed.n_feature, ydot_factor_ptr_out);
    if (!is_mirrored) return;
    for (int i_feature = 0; i_feature < factor.placed.n_feature; ++i_feature)
        ydot_factor_ptr_out[i_feature] *= factor.feature_mirror_sign_vec(i_feature);
}

// The most features any factor has.
inline int calc_n_feature_max(const kernel::BoundSumOfProducts& bound) {
    int n_feature_max = 0;
    for (const kernel::BoundFactor& factor : bound.factor_vec)
        n_feature_max = std::max(n_feature_max, factor.placed.n_feature);
    return n_feature_max;
}

// q_c_ptr memory: IN s_f in the second n_point entries, OUT q_f, then c_f. Returns the sum of q_f. term_val_ptr holds
// scale k_t.
GPFLASH_SIMD_CLONES inline double fill_q_and_c(
        const double* GPFLASH_RESTRICT term_val_ptr,
        const double* GPFLASH_RESTRICT v_plus_u_ptr,
        const double* GPFLASH_RESTRICT ratio_rdot_ptr,
        const double* GPFLASH_RESTRICT ratio_rdot2_ptr,
        const std::ptrdiff_t n_point,
        double* q_c_ptr) {
    double* GPFLASH_RESTRICT q_ptr = q_c_ptr;
    double* GPFLASH_RESTRICT s_c_ptr = q_c_ptr + n_point;
    double q_sum = 0.0;
    GPFLASH_OMP_SIMD_REDUCTION(+ : q_sum)
    for (std::ptrdiff_t i_point = 0; i_point < n_point; ++i_point) {
        const double ratio_rdot = ratio_rdot_ptr[i_point];
        const double ratio_curvature = ratio_rdot2_ptr[i_point] - ratio_rdot * ratio_rdot;
        const double q_val =
                term_val_ptr[i_point] * (v_plus_u_ptr[i_point] * ratio_rdot + ratio_curvature * s_c_ptr[i_point]);
        q_ptr[i_point] = q_val;
        s_c_ptr[i_point] = term_val_ptr[i_point] * ratio_rdot;
        q_sum += q_val;
    }
    return q_sum;
}

// ── The cross-covariance ─────────────────────────────────────────────────────

// Threads for one pass over the queries, by the work of the kernel's features and exponentials at each point.
inline int calc_n_thread_sum_post(const kernel::BoundSumOfProducts& bound, const arma::uword n_post) {
    std::ptrdiff_t n_work_per_pair = 0;
    for (const kernel::EvalTerm& eval_term : bound.eval_term_vec)
        for (int i_factor = eval_term.idx_factor_begin; i_factor < eval_term.idx_factor_end; ++i_factor)
            n_work_per_pair += 2 * bound.factor_vec[i_factor].placed.n_feature + PERF_POST_MEAN_KERN_PASS_TERMS;
    return calc_n_thread_post_batch(
            n_work_per_pair * bound.n_point(), static_cast<std::ptrdiff_t>(n_post), PERF_OMP_POST_MEAN_WORK_PER_THREAD);
}

// One thread's work on K_*. Everything is allocated in the constructor.
class SumCrossKernSweep {
   public:
    explicit SumCrossKernSweep(const kernel::BoundSumOfProducts& bound)
            : bound_(bound), pair_run_(bound, kernel::HrInputs::None), term_val_vec_(bound.n_point()) {
        if (!bound.kern_mat_row_layout.has_f_grad()) return;
        weight_vec_.set_size(bound.n_point());
        hr_vec_.set_size(bound.kern_mat_row_layout.n_train_w_der);
        ydot_factor_vec_.set_size(calc_n_feature_max(bound));
    }

    // Adds one evaluated term's k_t [1; g] at every point to a query's column of K_*, (n_row). With
    // prod_stationary_ptr_out not null, also keeps the product of the term's stationary factors, (n_point).
    void add_term_cross_kern(
            const kernel::EvalTerm& eval_term,
            const double* ydot_post_ptr,
            double* prod_stationary_ptr_out,
            double* k_post_ptr) {
        const std::ptrdiff_t n_point = bound_.n_point();
        const KernMatRowLayout& kern_mat_row_layout = bound_.kern_mat_row_layout;
        double* term_val_ptr = term_val_vec_.memptr();
        pair_run_.set_pairs(
                eval_term,
                kernel::SharedPoint::make_query(ydot_post_ptr),
                /*idx_point_first=*/0,
                kernel::HrInputs::None);
        pair_run_.fill_prod_stationary(eval_term, term_val_ptr);
        if (prod_stationary_ptr_out) std::copy_n(term_val_ptr, n_point, prod_stationary_ptr_out);
        pair_run_.multiply_by_prod_inner(eval_term, /*idx_factor_skip=*/-1, term_val_ptr);
        if (!kern_mat_row_layout.has_f_grad()) {
            add_scaled_inplace(eval_term.scale, term_val_ptr, n_point, k_post_ptr);
            return;
        }
        for (int i_point = 0; i_point < static_cast<int>(n_point); ++i_point)
            k_post_ptr[kern_mat_row_layout.idx_val_row(i_point)] += eval_term.scale * term_val_ptr[i_point];
        add_derivative_rows(eval_term, ydot_post_ptr, k_post_ptr);
    }

   private:
    // k_t a_f hr_f, one input of one factor at a time.
    void add_derivative_rows(const kernel::EvalTerm& eval_term, const double* ydot_post_ptr, double* k_post_ptr) {
        const KernMatRowLayout& kern_mat_row_layout = bound_.kern_mat_row_layout;
        const std::ptrdiff_t n_point_w_der = kern_mat_row_layout.n_train_w_der;
        pair_run_.fill_ratios(eval_term, /*n_ratio=*/1);
        for (int i_factor = eval_term.idx_factor_begin; i_factor < eval_term.idx_factor_end; ++i_factor) {
            const kernel::BoundFactor& factor = bound_.factor_vec[i_factor];
            fill_scaled_prod(
                    eval_term.scale,
                    term_val_vec_.memptr(),
                    pair_run_.factor_run(i_factor).ratio_rdot_vec.memptr(),
                    n_point_w_der,
                    weight_vec_.memptr());
            fill_factor_query(factor, eval_term.is_mirrored, ydot_post_ptr, ydot_factor_vec_.memptr());
            const DerInputMap der_input_map = factor.kern_mat_row_layout.der_input_map();
            for (int i_entry = 0; i_entry < factor.n_der(); ++i_entry) {
                factor.kern_fun().fill_hr_run(
                        factor.Ydot_npoint_nfeature_mat,
                        factor.hp_gamma_vec,
                        ydot_factor_vec_.memptr(),
                        der_input_map.idx_dim(i_entry),
                        n_point_w_der,
                        hr_vec_.memptr());
                add_prod_strided_inplace(
                        weight_vec_.memptr(),
                        hr_vec_.memptr(),
                        n_point_w_der,
                        kern_mat_row_layout.n_row_per_point_w_der(),
                        k_post_ptr + 1 + factor.idx_der_vec(i_entry));
            }
        }
    }

    const kernel::BoundSumOfProducts& bound_;
    kernel::PairRun pair_run_;
    arma::vec term_val_vec_;                  // (n_point) k_t
    arma::vec weight_vec_, ydot_factor_vec_;  // (n_point) k_t a_f, and (n_feature) at most, one factor's
    arma::vec hr_vec_;                        // (n_point_w_der) one input's
};

// K_*, (n_row, n_post), at the scaled queries. With prod_stationary_npoint_npost_nevalterm_cube_out not null, also
// keeps the product of each evaluated term's stationary factors, which calc_d_sum_cross_kern_d_x_post_mat reads.
inline arma::mat calc_sum_cross_kern_mat(
        const kernel::BoundSumOfProducts& bound,
        const arma::mat& Ydot_nfeature_npost_mat,
        arma::cube* prod_stationary_npoint_npost_nevalterm_cube_out = nullptr) {
    const KernMatRowLayout& kern_mat_row_layout = bound.kern_mat_row_layout;
    const arma::uword n_point = static_cast<arma::uword>(bound.n_point());
    const arma::uword n_post = Ydot_nfeature_npost_mat.n_cols;
    const int n_eval_term = bound.n_eval_term();
    arma::mat K_nrow_npost_mat(kern_mat_row_layout.n_row(), n_post, arma::fill::zeros);
    if (prod_stationary_npoint_npost_nevalterm_cube_out)
        prod_stationary_npoint_npost_nevalterm_cube_out->set_size(n_point, n_post, n_eval_term);

    const int n_thread = calc_n_thread_sum_post(bound, n_post);
    std::vector<SumCrossKernSweep> sweep_vec(n_thread, SumCrossKernSweep(bound));

#pragma omp parallel for schedule(static) if (n_thread > 1) num_threads(n_thread)
    for (int i_post = 0; i_post < static_cast<int>(n_post); ++i_post) {
        const arma::uword idx_post = static_cast<arma::uword>(i_post);
        for (int i_eval = 0; i_eval < n_eval_term; ++i_eval) {
            double* prod_stationary_ptr = nullptr;
            if (prod_stationary_npoint_npost_nevalterm_cube_out)
                prod_stationary_ptr =
                        prod_stationary_npoint_npost_nevalterm_cube_out->slice_memptr(i_eval) + idx_post * n_point;
            sweep_vec[GPFLASH_OMP_THREAD_NUM()].add_term_cross_kern(
                    bound.eval_term_vec[i_eval],
                    Ydot_nfeature_npost_mat.colptr(idx_post),
                    prod_stationary_ptr,
                    K_nrow_npost_mat.colptr(idx_post));
        }
    }
    return K_nrow_npost_mat;
}

// ── Its derivative in the query ──────────────────────────────────────────────

// Adds to d_x_post_ptr, (n_dim), the factor's q^T H^(r) at fill_factor_query's point, times S once more for a mirrored
// term. q_sum and q_ydot_sum_ptr are KernelBase::fill_q_Hr_prod's; d_factor_d_x_ptr is scratch for the factor's inputs.
inline void add_factor_grad(
        const kernel::BoundFactor& factor,
        const bool is_mirrored,
        const double* ydot_factor_ptr,
        const double q_sum,
        const double* q_ydot_sum_ptr,
        double* d_factor_d_x_ptr,
        double* d_x_post_ptr) {
    factor.kern_fun().fill_q_Hr_prod(ydot_factor_ptr, factor.hp_gamma_vec, q_sum, q_ydot_sum_ptr, d_factor_d_x_ptr);
    for (int i_entry = 0; i_entry < factor.placed.n_dim(); ++i_entry) {
        double mirror_sign = 1.0;
        if (is_mirrored) mirror_sign = factor.mirror_sign_vec(i_entry);
        d_x_post_ptr[factor.placed.idx_dim_vec(i_entry)] += mirror_sign * d_factor_d_x_ptr[i_entry];
    }
}

// One thread's work on d(K_*^T lin_sol)/d(x') (the file header). Everything is allocated in the constructor.
class SumCrossGradSweep {
   public:
    explicit SumCrossGradSweep(const kernel::BoundSumOfProducts& bound)
            : bound_(bound),
              pair_run_(bound, kernel::HrInputs::None),
              q_vec_(bound.n_point()),
              q_ydot_sum_vec_(calc_n_feature_max(bound)),
              ydot_factor_vec_(q_ydot_sum_vec_.n_elem),
              d_factor_d_x_vec_(bound.kern_mat_row_layout.n_dim) {
        if (!bound.kern_mat_row_layout.has_f_grad()) return;
        const arma::uword n_point = static_cast<arma::uword>(bound.n_point());
        int n_factor_max = 0;
        for (const kernel::EvalTerm& eval_term : bound.eval_term_vec)
            n_factor_max = std::max(n_factor_max, eval_term.n_factor());
        Q_C_2npoint_nfactormax_mat_.set_size(2 * n_point, n_factor_max);
        term_val_vec_.set_size(n_point);
        lin_sol_val_vec_.set_size(n_point);
        v_plus_u_vec_.set_size(n_point);
        for (const kernel::BoundFactor& factor : bound.factor_vec) {
            arma::mat Ydot_B_2npoint_nfeature_mat(2 * n_point, factor.placed.n_feature, arma::fill::zeros);
            Ydot_B_2npoint_nfeature_mat.head_rows(n_point) = factor.Ydot_npoint_nfeature_mat;
            Ydot_B_2npoint_nfeature_mat_vec_.push_back(std::move(Ydot_B_2npoint_nfeature_mat));
        }
    }

    // Takes the column of lin_sol, (n_row), that the next terms are for. It must outlive them.
    void set_lin_sol(const double* lin_sol_ptr) {
        if (lin_sol_ptr == lin_sol_ptr_) return;
        lin_sol_ptr_ = lin_sol_ptr;
        const KernMatRowLayout& kern_mat_row_layout = bound_.kern_mat_row_layout;
        if (!kern_mat_row_layout.has_f_grad()) return;
        copy_lin_sol_val(kern_mat_row_layout, lin_sol_ptr, lin_sol_val_vec_.memptr());
        for (std::size_t i_factor = 0; i_factor < bound_.factor_vec.size(); ++i_factor) {
            const kernel::BoundFactor& factor = bound_.factor_vec[i_factor];
            fill_mean_post_b_rows(
                    factor.kern_fun(),
                    kern_mat_row_layout,
                    factor.hp_gamma_vec,
                    factor.kern_mat_row_layout.der_input_map(),
                    factor.idx_der_vec,
                    lin_sol_ptr,
                    Ydot_B_2npoint_nfeature_mat_vec_[i_factor]);
        }
    }

    // Adds the derivative of one evaluated term, (n_dim), at one scaled query. prod_stationary_ptr is its column of
    // calc_sum_cross_kern_mat's cube.
    void add_term_grad(
            const kernel::EvalTerm& eval_term,
            const double* ydot_post_ptr,
            const double* prod_stationary_ptr,
            double* d_x_post_ptr) {
        pair_run_.set_pairs(
                eval_term,
                kernel::SharedPoint::make_query(ydot_post_ptr),
                /*idx_point_first=*/0,
                kernel::HrInputs::None);
        if (bound_.kern_mat_row_layout.has_f_grad()) {
            add_term_grad_with_f_grad(eval_term, ydot_post_ptr, prod_stationary_ptr, d_x_post_ptr);
            return;
        }

        // q_f = v k_t a_f, or k_rest c^(rdot) for an inner-product factor.
        pair_run_.fill_ratios(eval_term, /*n_ratio=*/1);
        for (int i_factor = eval_term.idx_factor_begin; i_factor < eval_term.idx_factor_end; ++i_factor) {
            const kernel::BoundFactor& factor = bound_.factor_vec[i_factor];
            pair_run_.fill_weighted_common_rdot(
                    eval_term, i_factor, prod_stationary_ptr, lin_sol_ptr_, q_vec_.memptr());
            fill_factor_query(factor, eval_term.is_mirrored, ydot_post_ptr, ydot_factor_vec_.memptr());
            add_term_factor_grad(
                    eval_term,
                    i_factor,
                    factor.Ydot_npoint_nfeature_mat,
                    q_vec_.memptr(),
                    calc_sum_simd(q_vec_.memptr(), bound_.n_point()),
                    d_x_post_ptr);
        }
    }

   private:
    // Every factor is stationary.
    void add_term_grad_with_f_grad(
            const kernel::EvalTerm& eval_term,
            const double* ydot_post_ptr,
            const double* prod_stationary_ptr,
            double* d_x_post_ptr) {
        const std::ptrdiff_t n_point = bound_.n_point();
        pair_run_.fill_ratios(eval_term, /*n_ratio=*/2);
        fill_scaled(eval_term.scale, prod_stationary_ptr, n_point, term_val_vec_.memptr());

        std::copy_n(lin_sol_val_vec_.memptr(), n_point, v_plus_u_vec_.memptr());
        for (int i_factor = eval_term.idx_factor_begin; i_factor < eval_term.idx_factor_end; ++i_factor) {
            const arma::mat& Ydot_B_2npoint_nfeature_mat = Ydot_B_2npoint_nfeature_mat_vec_[i_factor];
            double* s_ptr = q_c_ptr(eval_term, i_factor) + n_point;
            fill_factor_query(
                    bound_.factor_vec[i_factor], eval_term.is_mirrored, ydot_post_ptr, ydot_factor_vec_.memptr());
            std::fill_n(s_ptr, n_point, 0.0);
            for (arma::uword i_feature = 0; i_feature < Ydot_B_2npoint_nfeature_mat.n_cols; ++i_feature) {
                const double* ydot_ptr = Ydot_B_2npoint_nfeature_mat.colptr(i_feature);
                add_diff_prod_inplace(ydot_ptr, ydot_factor_vec_(i_feature), ydot_ptr + n_point, n_point, s_ptr);
            }
            add_prod_inplace(
                    pair_run_.factor_run(i_factor).ratio_rdot_vec.memptr(), s_ptr, n_point, v_plus_u_vec_.memptr());
        }

        for (int i_factor = eval_term.idx_factor_begin; i_factor < eval_term.idx_factor_end; ++i_factor) {
            const kernel::FactorRun& run = pair_run_.factor_run(i_factor);
            double* q_ptr = q_c_ptr(eval_term, i_factor);
            const double q_sum = fill_q_and_c(
                    term_val_vec_.memptr(),
                    v_plus_u_vec_.memptr(),
                    run.ratio_rdot_vec.memptr(),
                    run.ratio_rdot2_vec.memptr(),
                    n_point,
                    q_ptr);
            fill_factor_query(
                    bound_.factor_vec[i_factor], eval_term.is_mirrored, ydot_post_ptr, ydot_factor_vec_.memptr());
            add_term_factor_grad(
                    eval_term, i_factor, Ydot_B_2npoint_nfeature_mat_vec_[i_factor], q_ptr, q_sum, d_x_post_ptr);
        }
    }

    double* q_c_ptr(const kernel::EvalTerm& eval_term, const int idx_factor) {
        return Q_C_2npoint_nfactormax_mat_.colptr(static_cast<arma::uword>(idx_factor - eval_term.idx_factor_begin));
    }

    // Adds one factor's gradient at the query in ydot_factor_vec_. points_npoint_nfeature_mat holds the factor's
    // points, one per row, and below them its vectors b where weight_ptr holds c_f after q_f.
    void add_term_factor_grad(
            const kernel::EvalTerm& eval_term,
            const int idx_factor,
            const arma::mat& points_npoint_nfeature_mat,
            const double* weight_ptr,
            const double q_sum,
            double* d_x_post_ptr) {
        fill_mat_transpose_vec_prod(points_npoint_nfeature_mat, weight_ptr, q_ydot_sum_vec_.memptr());
        add_factor_grad(
                bound_.factor_vec[idx_factor],
                eval_term.is_mirrored,
                ydot_factor_vec_.memptr(),
                q_sum,
                q_ydot_sum_vec_.memptr(),
                d_factor_d_x_vec_.memptr(),
                d_x_post_ptr);
    }

    const kernel::BoundSumOfProducts& bound_;
    kernel::PairRun pair_run_;
    const double* lin_sol_ptr_ = nullptr;
    arma::vec q_vec_;                             // (n_point) q_f, in a model of values alone
    arma::vec q_ydot_sum_vec_, ydot_factor_vec_;  // (n_feature) at most, one factor's
    arma::vec d_factor_d_x_vec_;                  // (n_dim) at most, one factor's
    // With derivatives in the data:
    std::vector<arma::mat> Ydot_B_2npoint_nfeature_mat_vec_;  // (2 n_point, n_feature) per factor, as MeanPostOperands'
    arma::mat Q_C_2npoint_nfactormax_mat_;                    // (2 n_point, n_factor of the largest term) q_f, then c_f
    arma::vec lin_sol_val_vec_;                               // (n_point) v
    arma::vec term_val_vec_, v_plus_u_vec_;                   // (n_point) k_t and v + u
};

// d(K_*^T lin_sol)/d(x') for every query, (n_dim, n_post). lin_sol_nrow_npost_mat holds one column per query, or the
// one column every query shares; prod_stationary_npoint_npost_nevalterm_cube is calc_sum_cross_kern_mat's at the same
// queries.
inline arma::mat calc_d_sum_cross_kern_d_x_post_mat(
        const kernel::BoundSumOfProducts& bound,
        const arma::mat& Ydot_nfeature_npost_mat,
        const arma::cube& prod_stationary_npoint_npost_nevalterm_cube,
        const arma::mat& lin_sol_nrow_npost_mat) {
    const arma::uword n_post = Ydot_nfeature_npost_mat.n_cols;
    const bool is_lin_sol_shared = lin_sol_nrow_npost_mat.n_cols == 1;
    arma::mat d_kern_sum_ndim_npost_mat(bound.kern_mat_row_layout.n_dim, n_post, arma::fill::zeros);
    const int n_thread = calc_n_thread_sum_post(bound, n_post);
    std::vector<SumCrossGradSweep> sweep_vec(n_thread, SumCrossGradSweep(bound));

    // One thread per BLAS call, as in calc_mean_post_val_vec_in_blocks.
    const ScopedThreadLimit thread_limit(n_thread);
#pragma omp parallel for schedule(static) if (n_thread > 1) num_threads(n_thread)
    for (int i_post = 0; i_post < static_cast<int>(n_post); ++i_post) {
        const arma::uword idx_post = static_cast<arma::uword>(i_post);
        const arma::uword idx_lin_sol = is_lin_sol_shared ? 0 : idx_post;
        SumCrossGradSweep& sweep = sweep_vec[GPFLASH_OMP_THREAD_NUM()];
        sweep.set_lin_sol(lin_sol_nrow_npost_mat.colptr(idx_lin_sol));
        for (int i_eval = 0; i_eval < bound.n_eval_term(); ++i_eval)
            sweep.add_term_grad(
                    bound.eval_term_vec[i_eval],
                    Ydot_nfeature_npost_mat.colptr(idx_post),
                    prod_stationary_npoint_npost_nevalterm_cube.slice_memptr(i_eval)
                            + idx_post * prod_stationary_npoint_npost_nevalterm_cube.n_rows,
                    d_kern_sum_ndim_npost_mat.colptr(idx_post));
    }
    return d_kern_sum_ndim_npost_mat;
}

// ── The diagonal ─────────────────────────────────────────────────────────────

// One factor's k_f(x, x), or k_f(S x, x) for the mirrored diagonal, and its derivative in x.
struct SumFactorDiag {
    arma::vec kern_diag_vec;               // (n_post)
    arma::mat d_kern_diag_ndim_npost_mat;  // over the factor's inputs; empty where the diagonal is constant
};

inline SumFactorDiag calc_sum_factor_diag(
        const kernel::BoundFactor& factor,
        const arma::mat& Ydot_nfeature_npost_mat,
        const bool is_mirrored,
        const bool with_derivative) {
    const kernel::KernelBase& kern_fun = factor.kern_fun();
    const arma::uword idx_first = static_cast<arma::uword>(factor.placed.idx_feature);
    const arma::mat Ydot_factor_nfeature_npost_mat =
            Ydot_nfeature_npost_mat.rows(idx_first, idx_first + static_cast<arma::uword>(factor.placed.n_feature) - 1);

    SumFactorDiag factor_diag;
    if (!is_mirrored) {
        factor_diag.kern_diag_vec = kern_fun.calc_kern_diag_val_vec(
                arma::sum(arma::square(Ydot_factor_nfeature_npost_mat), 0).t(), factor.hp_kern_extra_ptr());
        if (with_derivative)
            factor_diag.d_kern_diag_ndim_npost_mat = kern_fun.calc_d_kern_diag_val_d_x_post_mat(
                    Ydot_factor_nfeature_npost_mat, factor.hp_gamma_vec, factor.hp_kern_extra_ptr());
        return factor_diag;
    }

    // S x is x to a factor whose inputs the mirror leaves alone.
    if (!arma::any(factor.mirror_sign_vec < 0.0)) {
        factor_diag.kern_diag_vec.ones(Ydot_factor_nfeature_npost_mat.n_cols);
        return factor_diag;
    }
    SymmetrySpec factor_symmetry_spec;  // even, so its parity sign is 1
    factor_symmetry_spec.mirror_sign_vec = factor.mirror_sign_vec;
    factor_diag.kern_diag_vec = calc_symmetry_kern_mirror_diag_val_vec(
            kern_fun, Ydot_factor_nfeature_npost_mat, factor_symmetry_spec, factor.hp_kern_extra_ptr());
    if (with_derivative)
        factor_diag.d_kern_diag_ndim_npost_mat = calc_symmetry_d_kern_diag_val_d_x_post_mat(
                kern_fun,
                Ydot_factor_nfeature_npost_mat,
                factor.hp_gamma_vec,
                factor_symmetry_spec,
                factor.hp_kern_extra_ptr());
    return factor_diag;
}

// sum_t share_t prod_f k_tf(x, x) at the scaled queries, (n_post): the diagonal of the kernel without symmetry, or the
// mirrored diagonal, before its parity sign.
inline arma::vec calc_sum_kern_diag_val_vec(
        const kernel::BoundSumOfProducts& bound, const arma::mat& Ydot_nfeature_npost_mat, const bool is_mirrored) {
    bool is_diag_unity = !is_mirrored;
    for (const kernel::BoundFactor& factor : bound.factor_vec) is_diag_unity &= factor.kern_fun().is_kern_diag_unity();
    // Exactly 1, as K's own diagonal is set, where the shares sum to 1 only to within rounding.
    if (is_diag_unity) return arma::ones<arma::vec>(Ydot_nfeature_npost_mat.n_cols);

    arma::vec kern_diag_vec(Ydot_nfeature_npost_mat.n_cols, arma::fill::zeros);
    for (const kernel::EvalTerm& eval_term : bound.eval_term_vec) {
        if (eval_term.is_mirrored) continue;
        arma::vec term_diag_vec(kern_diag_vec.n_elem);
        term_diag_vec.fill(eval_term.scale);
        for (int i_factor = eval_term.idx_factor_begin; i_factor < eval_term.idx_factor_end; ++i_factor)
            term_diag_vec %= calc_sum_factor_diag(
                                     bound.factor_vec[i_factor],
                                     Ydot_nfeature_npost_mat,
                                     is_mirrored,
                                     /*with_derivative=*/false)
                                     .kern_diag_vec;
        kern_diag_vec += term_diag_vec;
    }
    return kern_diag_vec;
}

// Its derivative in x, (n_dim, n_post), by the product rule over each term's factors.
inline arma::mat calc_d_sum_kern_diag_val_d_x_post_mat(
        const kernel::BoundSumOfProducts& bound, const arma::mat& Ydot_nfeature_npost_mat, const bool is_mirrored) {
    arma::mat d_kern_diag_ndim_npost_mat(
            bound.kern_mat_row_layout.n_dim, Ydot_nfeature_npost_mat.n_cols, arma::fill::zeros);
    for (const kernel::EvalTerm& eval_term : bound.eval_term_vec) {
        if (eval_term.is_mirrored) continue;
        std::vector<SumFactorDiag> factor_diag_vec;
        for (int i_factor = eval_term.idx_factor_begin; i_factor < eval_term.idx_factor_end; ++i_factor)
            factor_diag_vec.push_back(calc_sum_factor_diag(
                    bound.factor_vec[i_factor], Ydot_nfeature_npost_mat, is_mirrored, /*with_derivative=*/true));

        for (std::size_t i_moved = 0; i_moved < factor_diag_vec.size(); ++i_moved) {
            arma::mat d_factor_ndim_npost_mat = factor_diag_vec[i_moved].d_kern_diag_ndim_npost_mat;
            if (d_factor_ndim_npost_mat.is_empty()) continue;
            d_factor_ndim_npost_mat *= eval_term.scale;
            for (std::size_t i_other = 0; i_other < factor_diag_vec.size(); ++i_other)
                if (i_other != i_moved)
                    d_factor_ndim_npost_mat.each_row() %= factor_diag_vec[i_other].kern_diag_vec.t();
            const int idx_factor = eval_term.idx_factor_begin + static_cast<int>(i_moved);
            d_kern_diag_ndim_npost_mat.rows(bound.factor_vec[idx_factor].placed.idx_dim_vec) += d_factor_ndim_npost_mat;
        }
    }
    return d_kern_diag_ndim_npost_mat;
}

}  // namespace detail
}  // namespace gpflash
