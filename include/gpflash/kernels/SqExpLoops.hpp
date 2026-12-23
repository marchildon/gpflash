/** SqExpLoops.hpp -- the loops of a kernel that is exp(-||rdot_vec||^2 / 2) in its scaled points. */
#pragma once

#include <algorithm>  // std::copy_n
#include <cmath>      // std::exp
#include <cstddef>    // std::ptrdiff_t

#include "gpflash/core/Platform.hpp"              // GPFLASH_RESTRICT, GPFLASH_OMP_SIMD(_REDUCTION), GPFLASH_SIMD_CLONES
#include "gpflash/linear_algebra/VectorMath.hpp"  // fill_exp

namespace gpflash {
namespace detail {

// k = c^(k) = exp(-0.5 ||rdot_vec||^2) for n_elem entries, the exponentials as one array, in place or not.
GPFLASH_SIMD_CLONES inline void fill_sq_exp_kern_common_k(
        const double* rdot_sq_norm_ptr, const std::ptrdiff_t n_elem, double* kern_common_k_ptr) {
    GPFLASH_OMP_SIMD
    for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem)
        kern_common_k_ptr[i_elem] = -0.5 * rdot_sq_norm_ptr[i_elem];
    fill_exp(kern_common_k_ptr, n_elem, kern_common_k_ptr);
}

}  // namespace detail

namespace kernel {

// Base with its value and factor loops: SqExp on the scaled inputs, Periodic on its scaled features. Every loop below
// overwrites the buffer it reads: IN: the scaled squared distance, OUT: the kernel value. s^(k) is 1, so the value is
// c^(k) itself and only c^(rdot) = s^(rdot) c^(k) needs a product.
template <class Base>
class SqExpLoops : public Base {
   public:
    void calc_kern_val_inplace(
            double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const std::ptrdiff_t n_elem,
            const double* /*hp_kern_extra_ptr*/) const override {
        detail::fill_sq_exp_kern_common_k(rdot_sq_norm_ptr, n_elem, rdot_sq_norm_ptr);
    }

    void calc_kern_val_and_common_rdot_inplace(
            double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const std::ptrdiff_t n_elem,
            const double* /*hp_kern_extra_ptr*/,
            double* GPFLASH_RESTRICT kern_common_rdot_ptr_out) const override {
        detail::fill_sq_exp_kern_common_k(rdot_sq_norm_ptr, n_elem, rdot_sq_norm_ptr);
        GPFLASH_OMP_SIMD
        for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem)
            kern_common_rdot_ptr_out[i_elem] = KERN_STATIC_RDOT * rdot_sq_norm_ptr[i_elem];
    }

    bool is_f_grad_capable() const override { return true; }

    double calc_f_grad_diag_scale() const override { return -KERN_STATIC_RDOT; }

    // c^(rdot2) = c^(k), and c^(rdot3) = c^(rdot): each derivative of the exponent brings the same factor of -1.
    void calc_kern_val_and_common_rdot_with_f_grad_inplace(
            double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const std::ptrdiff_t n_elem,
            const double* /*hp_kern_extra_ptr*/,
            double* GPFLASH_RESTRICT kern_common_rdot_ptr_out,
            double* GPFLASH_RESTRICT kern_common_rdot2_ptr_out,
            double* GPFLASH_RESTRICT kern_common_rdot3_ptr_out) const override {
        detail::fill_sq_exp_kern_common_k(rdot_sq_norm_ptr, n_elem, rdot_sq_norm_ptr);
        GPFLASH_OMP_SIMD
        for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) {
            const double kern_common_k = rdot_sq_norm_ptr[i_elem];
            kern_common_rdot_ptr_out[i_elem] = KERN_STATIC_RDOT * kern_common_k;
            kern_common_rdot2_ptr_out[i_elem] = kern_common_k;
        }
        if (kern_common_rdot3_ptr_out) std::copy_n(kern_common_rdot_ptr_out, n_elem, kern_common_rdot3_ptr_out);
    }

    // The two forms of the gradient-enhanced mean's sum. Each takes c^(k) for every point into scratch_ptr, then sums.
    // s^(k) is 1 and s^(rdot) a constant, so the mean's bracket takes no factor.
    double calc_mean_post_sum_with_f_grad(
            const double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const double* GPFLASH_RESTRICT t_ptr,
            const std::ptrdiff_t n_elem,
            const double* /*hp_kern_extra_ptr*/,
            const double* GPFLASH_RESTRICT lin_sol_val_ptr,
            double* GPFLASH_RESTRICT scratch_ptr) const override {
        return calc_mean_post_sum_with_f_grad_loop(rdot_sq_norm_ptr, t_ptr, n_elem, lin_sol_val_ptr, scratch_ptr);
    }

    // c^(rdot) = s^(rdot) c^(k) and c^(rdot2) = c^(k), so q_i = c^(k) (s^(rdot) lin_sol_val_i - t_i).
    double calc_mean_post_sum_and_grad_factors_with_f_grad_inplace(
            double* GPFLASH_RESTRICT rdot_sq_norm_in_q_out_ptr,
            double* GPFLASH_RESTRICT t_in_kern_common_rdot_out_ptr,
            const std::ptrdiff_t n_elem,
            const double* /*hp_kern_extra_ptr*/,
            const double* GPFLASH_RESTRICT lin_sol_val_ptr,
            double* GPFLASH_RESTRICT scratch_ptr,
            double& q_sum_out) const override {
        return calc_mean_post_sum_and_grad_factors_with_f_grad_inplace_loop(
                rdot_sq_norm_in_q_out_ptr,
                t_in_kern_common_rdot_out_ptr,
                n_elem,
                lin_sol_val_ptr,
                scratch_ptr,
                q_sum_out);
    }

    // The four functions below have no production caller; the unit tests use them to check the products above.
    // kern_val = s^(k) c^(k)
    static double calc_kern_val_unfactored(const double rdot_sq_norm, const double* /*hp_kern_extra_ptr*/) {
        return std::exp(-0.5 * rdot_sq_norm);
    }

    // kern_common_rdot = s^(rdot) c^(k)
    static double calc_kern_common_rdot_unfactored(const double rdot_sq_norm, const double* /*hp_kern_extra_ptr*/) {
        return -std::exp(-0.5 * rdot_sq_norm);
    }

    // kern_common_rdot2 = c^(k)
    static double calc_kern_common_rdot2_unfactored(const double rdot_sq_norm, const double* /*hp_kern_extra_ptr*/) {
        return std::exp(-0.5 * rdot_sq_norm);
    }

    // kern_common_rdot3 = -c^(k)
    static double calc_kern_common_rdot3_unfactored(const double rdot_sq_norm, const double* /*hp_kern_extra_ptr*/) {
        return -std::exp(-0.5 * rdot_sq_norm);
    }

   private:
    GPFLASH_SIMD_CLONES static double calc_mean_post_sum_and_grad_factors_with_f_grad_inplace_loop(
            double* GPFLASH_RESTRICT rdot_sq_norm_in_q_out_ptr,
            double* GPFLASH_RESTRICT t_in_kern_common_rdot_out_ptr,
            const std::ptrdiff_t n_elem,
            const double* GPFLASH_RESTRICT lin_sol_val_ptr,
            double* GPFLASH_RESTRICT scratch_ptr,
            double& q_sum_out) {
        detail::fill_sq_exp_kern_common_k(rdot_sq_norm_in_q_out_ptr, n_elem, scratch_ptr);
        double mean_post_sum = 0.0;
        double q_sum = 0.0;
        GPFLASH_OMP_SIMD_REDUCTION(+ : mean_post_sum, q_sum)
        for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) {
            const double kern_common_k = scratch_ptr[i_elem];
            const double lin_sol_val = lin_sol_val_ptr[i_elem];
            const double t_val = t_in_kern_common_rdot_out_ptr[i_elem];
            const double q_val = kern_common_k * (KERN_STATIC_RDOT * lin_sol_val - t_val);
            mean_post_sum += kern_common_k * (lin_sol_val - KERN_STATIC_RDOT * t_val);
            q_sum += q_val;
            rdot_sq_norm_in_q_out_ptr[i_elem] = q_val;
            t_in_kern_common_rdot_out_ptr[i_elem] = KERN_STATIC_RDOT * kern_common_k;
        }
        q_sum_out = q_sum;
        return mean_post_sum;
    }

    GPFLASH_SIMD_CLONES static double calc_mean_post_sum_with_f_grad_loop(
            const double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const double* GPFLASH_RESTRICT t_ptr,
            const std::ptrdiff_t n_elem,
            const double* GPFLASH_RESTRICT lin_sol_val_ptr,
            double* GPFLASH_RESTRICT scratch_ptr) {
        detail::fill_sq_exp_kern_common_k(rdot_sq_norm_ptr, n_elem, scratch_ptr);
        double mean_post_sum = 0.0;
        GPFLASH_OMP_SIMD_REDUCTION(+ : mean_post_sum)
        for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem)
            mean_post_sum += scratch_ptr[i_elem] * (lin_sol_val_ptr[i_elem] - KERN_STATIC_RDOT * t_ptr[i_elem]);
        return mean_post_sum;
    }

    static constexpr double KERN_STATIC_RDOT = -1.0;  // s^(rdot), the same for every pair
};

}  // namespace kernel
}  // namespace gpflash
