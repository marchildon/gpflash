/**
 * PairRun.hpp -- one term of a sum of products over a run of pairs: consecutive points against one shared point, a
 * training point or a query. Every evaluation of a sum is made of these runs.
 *
 * A term is prod_stationary, the product of its stationary factors, times prod_inner, that of its inner-product ones.
 * The exponentials are all in prod_stationary, so a caller that needs a term twice keeps prod_stationary and passes it
 * back.
 *
 * Of the derivatives, with a_f = c^(rdot)/k and b_f = c^(rdot2)/k the ratios of factor f, and hr_f its chain-rule terms
 * (NOTATION.md, KernelBase.hpp), each zero in the inputs that f does not read:
 *
 *     d(k)/d(r_vec)           = k g,    g = sum_f a_f hr_f
 *     d2(k)/(d(r_vec) d(r_vec)) = k H,  H = g g^T + sum_f (b_f - a_f^2) hr_f hr_f^T + diag(sum_f a_f d_hr_f)
 */
#pragma once

#include <algorithm>  // std::copy_n, std::fill_n
#include <armadillo>
#include <cstddef>  // std::ptrdiff_t
#include <vector>

#include "gpflash/kernels/sum_of_products/BoundSumOfProducts.hpp"
#include "gpflash/linear_algebra/VecLoops.hpp"  // multiply_inplace, fill_scaled_prod, add_scaled_inplace

namespace gpflash {
namespace kernel {

// The point that every pair of a run shares.
class SharedPoint {
   public:
    static SharedPoint make_train(const int idx_point) { return SharedPoint(idx_point, nullptr); }
    // ydot_ptr is a scaled point of the whole sum, (n_feature).
    static SharedPoint make_query(const double* ydot_ptr) { return SharedPoint(0, ydot_ptr); }

    // The factor's part of it, whose feature l is calc_ydot_ptr(factor)[l calc_stride(factor)].
    const double* calc_ydot_ptr(const BoundFactor& factor) const {
        if (ydot_query_ptr_) return ydot_query_ptr_ + factor.placed.idx_feature;
        return factor.Ydot_npoint_nfeature_mat.memptr() + idx_point_;
    }
    std::ptrdiff_t calc_stride(const BoundFactor& factor) const {
        if (ydot_query_ptr_) return 1;
        return static_cast<std::ptrdiff_t>(factor.Ydot_npoint_nfeature_mat.n_rows);
    }

   private:
    SharedPoint(const int idx_point, const double* ydot_query_ptr)
            : idx_point_(idx_point), ydot_query_ptr_(ydot_query_ptr) {}

    int idx_point_;
    const double* ydot_query_ptr_;
};

// The inputs whose chain-rule terms a run holds.
enum class HrInputs { None, WithDerivatives };

// Those that K needs at a point with derivatives, or in a model that has any.
inline HrInputs calc_kmat_hr_inputs(const bool has_derivatives) {
    if (has_derivatives) return HrInputs::WithDerivatives;
    return HrInputs::None;
}

// One factor over the run. The first four are a stationary factor's, the last two an inner-product factor's.
struct FactorRun {
    int n_dim_hr = 0;
    arma::vec hr_vec, d_hr_d_r_vec;                              // (n_dim_hr n_pair), pair after pair
    arma::vec rdot_sq_norm_vec;                                  // (n_pair)
    arma::vec ratio_rdot_vec, ratio_rdot2_vec, ratio_rdot3_vec;  // (n_pair) a_f, b_f and c^(rdot3)/k
    arma::vec kern_val_vec, kern_common_rdot_vec;                // (n_pair)

    const double* hr_ptr(const std::ptrdiff_t i_pair) const { return hr_vec.memptr() + i_pair * n_dim_hr; }
    const double* d_hr_d_r_ptr(const std::ptrdiff_t i_pair) const { return d_hr_d_r_vec.memptr() + i_pair * n_dim_hr; }
    // b_f - a_f^2
    double calc_ratio_curvature(const std::ptrdiff_t i_pair) const {
        return ratio_rdot2_vec(i_pair) - ratio_rdot_vec(i_pair) * ratio_rdot_vec(i_pair);
    }
};

// The scratch of one thread. Everything is allocated in the constructor, so the methods may run in a parallel region.
class PairRun {
   public:
    PairRun(const BoundSumOfProducts& bound, const HrInputs hr_inputs_max)
            : bound_(bound), factor_run_vec_(bound.factor_vec.size()) {
        const arma::uword n_point = static_cast<arma::uword>(bound.n_point());
        for (std::size_t i_factor = 0; i_factor < factor_run_vec_.size(); ++i_factor) {
            const BoundFactor& factor = bound.factor_vec[i_factor];
            FactorRun& run = factor_run_vec_[i_factor];
            if (!factor.is_stationary()) {
                run.kern_val_vec.set_size(n_point);
                run.kern_common_rdot_vec.set_size(n_point);
                continue;
            }
            const arma::uword n_dim_hr = static_cast<arma::uword>(calc_n_dim_hr(factor, hr_inputs_max));
            run.hr_vec.set_size(n_dim_hr * n_point);
            run.d_hr_d_r_vec.set_size(n_dim_hr * n_point);
            run.rdot_sq_norm_vec.set_size(n_point);
            run.ratio_rdot_vec.set_size(n_point);
            // A model with derivatives in its data reads b_f in its mean's gradient, which needs no chain-rule terms.
            if (hr_inputs_max != HrInputs::None || bound.kern_mat_row_layout.has_f_grad())
                run.ratio_rdot2_vec.set_size(n_point);
            if (hr_inputs_max != HrInputs::None) run.ratio_rdot3_vec.set_size(n_point);
        }
        scratch_vec_.set_size(n_point);
    }

    const BoundFactor& factor(const int idx_factor) const { return bound_.factor_vec[idx_factor]; }
    const FactorRun& factor_run(const int idx_factor) const { return factor_run_vec_[idx_factor]; }
    std::ptrdiff_t n_pair() const { return n_pair_; }

    // Sets the pairs of the points from idx_point_first on with shared_point, for one term: all that its factors need
    // but the exponentials and the ratios.
    void set_pairs(
            const EvalTerm& eval_term,
            const SharedPoint& shared_point,
            const int idx_point_first,
            const HrInputs hr_inputs) {
        n_pair_ = bound_.n_point() - idx_point_first;
        for (int i_factor = eval_term.idx_factor_begin; i_factor < eval_term.idx_factor_end; ++i_factor) {
            const BoundFactor& factor = bound_.factor_vec[i_factor];
            FactorRun& run = factor_run_vec_[i_factor];
            const double* ydot_shared_ptr = shared_point.calc_ydot_ptr(factor);
            const std::ptrdiff_t shared_stride = shared_point.calc_stride(factor);
            if (!factor.is_stationary()) {
                fill_inner_prod(factor, ydot_shared_ptr, shared_stride, idx_point_first, run.kern_val_vec.memptr());
                factor.kern_fun().calc_kern_val_and_common_rdot_inplace(
                        run.kern_val_vec.memptr(),
                        n_pair_,
                        factor.hp_kern_extra_ptr(),
                        run.kern_common_rdot_vec.memptr());
                continue;
            }
            const double* mirror_sign_ptr = nullptr;
            if (eval_term.is_mirrored) mirror_sign_ptr = factor.mirror_sign_vec.memptr();
            run.n_dim_hr = calc_n_dim_hr(factor, hr_inputs);
            DerInputMap hr_input_map;
            if (run.n_dim_hr > 0) hr_input_map = factor.kern_mat_row_layout.der_input_map();
            factor.kern_fun().fill_pair_terms(
                    factor.Ydot_npoint_nfeature_mat,
                    factor.hp_gamma_vec,
                    ydot_shared_ptr,
                    shared_stride,
                    mirror_sign_ptr,
                    idx_point_first,
                    hr_input_map,
                    run.hr_vec.memptr(),
                    run.d_hr_d_r_vec.memptr(),
                    run.rdot_sq_norm_vec.memptr());
        }
    }

    // Sets the pairs of every point with a query, for one factor, from the inner products of its scaled points with the
    // query's and their squared norms. The run then has no chain-rule terms.
    void set_factor_pairs_from_inner_prod(
            const int idx_factor, const double* inner_prod_ptr, const double* sq_norm_ptr, const double sq_norm_query) {
        n_pair_ = bound_.n_point();
        const BoundFactor& factor = bound_.factor_vec[idx_factor];
        FactorRun& run = factor_run_vec_[idx_factor];
        run.n_dim_hr = 0;
        double* kern_input_ptr = run.rdot_sq_norm_vec.memptr();
        if (!factor.is_stationary()) kern_input_ptr = run.kern_val_vec.memptr();
        std::copy_n(inner_prod_ptr, n_pair_, kern_input_ptr);
        factor.kern_fun().calc_kern_input_inplace(
                kern_input_ptr, static_cast<int>(n_pair_), sq_norm_ptr, sq_norm_query);
        if (!factor.is_stationary())
            factor.kern_fun().calc_kern_val_and_common_rdot_inplace(
                    kern_input_ptr, n_pair_, factor.hp_kern_extra_ptr(), run.kern_common_rdot_vec.memptr());
    }

    // prod_stationary over the pairs set. This is where the term's exponentials are.
    void fill_prod_stationary(const EvalTerm& eval_term, double* prod_stationary_ptr_out) {
        bool is_first = true;
        for (int i_factor = eval_term.idx_factor_begin; i_factor < eval_term.idx_factor_end; ++i_factor) {
            const BoundFactor& factor = bound_.factor_vec[i_factor];
            if (!factor.is_stationary()) continue;
            // The first factor's values are the product so far.
            double* kern_val_ptr = scratch_vec_.memptr();
            if (is_first) kern_val_ptr = prod_stationary_ptr_out;
            std::copy_n(factor_run_vec_[i_factor].rdot_sq_norm_vec.memptr(), n_pair_, kern_val_ptr);
            factor.kern_fun().calc_kern_val_inplace(kern_val_ptr, n_pair_, factor.hp_kern_extra_ptr());
            if (!is_first) gpflash::detail::multiply_inplace(kern_val_ptr, n_pair_, prod_stationary_ptr_out);
            is_first = false;
        }
        if (is_first) std::fill_n(prod_stationary_ptr_out, n_pair_, 1.0);
    }

    // Multiplies the run by prod_inner, leaving out the factor idx_factor_skip if it is not -1.
    void multiply_by_prod_inner(const EvalTerm& eval_term, const int idx_factor_skip, double* val_ptr) const {
        for (int i_factor = eval_term.idx_factor_begin; i_factor < eval_term.idx_factor_end; ++i_factor) {
            if (i_factor == idx_factor_skip || bound_.factor_vec[i_factor].is_stationary()) continue;
            gpflash::detail::multiply_inplace(factor_run_vec_[i_factor].kern_val_vec.memptr(), n_pair_, val_ptr);
        }
    }

    // Every pair's weight times scale k_rest c^(rdot) of the factor idx_factor, with k_rest the product of the other
    // factors. A stationary factor's first ratio must already be filled.
    void fill_weighted_common_rdot(
            const EvalTerm& eval_term,
            const int idx_factor,
            const double* prod_stationary_ptr,
            const double* weight_ptr,
            double* val_ptr_out) const {
        const FactorRun& run = factor_run_vec_[idx_factor];
        // prod_stationary holds a stationary factor's own value, which its ratio replaces.
        const double* factor_ptr = run.ratio_rdot_vec.memptr();
        int idx_factor_skip = -1;
        if (!bound_.factor_vec[idx_factor].is_stationary()) {
            factor_ptr = run.kern_common_rdot_vec.memptr();
            idx_factor_skip = idx_factor;
        }
        gpflash::detail::fill_scaled_prod(
                eval_term.scale, weight_ptr, prod_stationary_ptr, factor_ptr, n_pair_, val_ptr_out);
        multiply_by_prod_inner(eval_term, idx_factor_skip, val_ptr_out);
    }

    // The ratios of every stationary factor: the first alone, the first two, or all three.
    void fill_ratios(const EvalTerm& eval_term, const int n_ratio) {
        for (int i_factor = eval_term.idx_factor_begin; i_factor < eval_term.idx_factor_end; ++i_factor) {
            const BoundFactor& factor = bound_.factor_vec[i_factor];
            if (!factor.is_stationary()) continue;
            FactorRun& run = factor_run_vec_[i_factor];
            double* ratio_rdot2_ptr = nullptr;
            double* ratio_rdot3_ptr = nullptr;
            if (n_ratio >= 2) ratio_rdot2_ptr = run.ratio_rdot2_vec.memptr();
            if (n_ratio >= 3) ratio_rdot3_ptr = run.ratio_rdot3_vec.memptr();
            factor.kern_fun().fill_kern_common_ratios(
                    run.rdot_sq_norm_vec.memptr(),
                    n_pair_,
                    factor.hp_kern_extra_ptr(),
                    run.ratio_rdot_vec.memptr(),
                    ratio_rdot2_ptr,
                    ratio_rdot3_ptr);
        }
    }

   private:
    static int calc_n_dim_hr(const BoundFactor& factor, const HrInputs hr_inputs) {
        if (hr_inputs == HrInputs::None) return 0;
        return factor.n_der();
    }

    void fill_inner_prod(
            const BoundFactor& factor,
            const double* ydot_shared_ptr,
            const std::ptrdiff_t shared_stride,
            const int idx_point_first,
            double* inner_prod_ptr_out) const {
        std::fill_n(inner_prod_ptr_out, n_pair_, 0.0);
        for (int i_feature = 0; i_feature < factor.placed.n_feature; ++i_feature)
            gpflash::detail::add_scaled_inplace(
                    ydot_shared_ptr[i_feature * shared_stride],
                    factor.Ydot_npoint_nfeature_mat.colptr(i_feature) + idx_point_first,
                    n_pair_,
                    inner_prod_ptr_out);
    }

    const BoundSumOfProducts& bound_;
    std::vector<FactorRun> factor_run_vec_;
    arma::vec scratch_vec_;
    std::ptrdiff_t n_pair_ = 0;
};

}  // namespace kernel
}  // namespace gpflash
