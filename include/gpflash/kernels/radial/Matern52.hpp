/** Matern52.hpp -- Matérn 5/2 kernel. */
#pragma once

#include <cmath>    // std::exp, std::sqrt
#include <cstddef>  // std::ptrdiff_t

#include "gpflash/core/Platform.hpp"                // GPFLASH_RESTRICT, GPFLASH_OMP_SIMD and its _REDUCTION
#include "gpflash/kernels/radial/KernelRadial.hpp"  // KernelRadial
#include "gpflash/linear_algebra/VectorMath.hpp"    // fill_exp

namespace gpflash {
namespace kernel {

// Every loop below overwrites the buffer it reads: IN: the scaled squared distance, OUT: the kernel value. Each
// forms this kernel's factors (see private) and multiplies them as KernelRadial.hpp writes them:
//
//     k = s^(k) c^(k),   c^(rdot) = s^(rdot) c^(k)
class Matern52 final : public KernelRadial {
   public:
    const char* kernel_name() const override { return "matern_5_2"; }
    KernelId kernel_id() const override { return KernelId::Matern52; }

    void calc_kern_val_inplace(
            double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const std::ptrdiff_t n_elem,
            const double* /*hp_kern_extra_ptr*/) const override {
        apply_in_exp_chunks(
                rdot_sq_norm_ptr,
                n_elem,
                RDOT_SQ_NORM_FACTOR,
                [&](const std::ptrdiff_t i_elem, const double scaled_rdot_norm, const double kern_common_k) {
                    rdot_sq_norm_ptr[i_elem] =
                            calc_kern_static_k(rdot_sq_norm_ptr[i_elem], scaled_rdot_norm) * kern_common_k;
                });
    }

    void calc_kern_val_and_common_rdot_inplace(
            double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const std::ptrdiff_t n_elem,
            const double* /*hp_kern_extra_ptr*/,
            double* GPFLASH_RESTRICT kern_common_rdot_ptr_out) const override {
        apply_in_exp_chunks(
                rdot_sq_norm_ptr,
                n_elem,
                RDOT_SQ_NORM_FACTOR,
                [&](const std::ptrdiff_t i_elem, const double scaled_rdot_norm, const double kern_common_k) {
                    rdot_sq_norm_ptr[i_elem] =
                            calc_kern_static_k(rdot_sq_norm_ptr[i_elem], scaled_rdot_norm) * kern_common_k;
                    kern_common_rdot_ptr_out[i_elem] = calc_kern_static_rdot(scaled_rdot_norm) * kern_common_k;
                });
    }

    // nu = 5/2 (KernelRadial::draw_matern_spectral_var).
    double draw_spectral_var(std::mt19937_64& rng, const double* /*hp_kern_extra_ptr*/) const override {
        return draw_matern_spectral_var(rng, 2.5);
    }

    bool is_f_grad_capable() const override { return true; }

    double calc_f_grad_diag_scale() const override { return 5.0 / 3.0; }

    // c^(rdot2) = (25/3) c^(k) and c^(rdot3) = -(125/3) c^(k) / (sqrt(5) rdot_norm). c^(rdot3) is singular at rdot_norm
    // = 0, but it only multiplies a factor of order rdot_norm^4, so a pair of duplicate points contributes zero:
    // c^(rdot3) is set to 0 there, and never forms 0 * infinity.
    void calc_kern_val_and_common_rdot_with_f_grad_inplace(
            double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const std::ptrdiff_t n_elem,
            const double* /*hp_kern_extra_ptr*/,
            double* GPFLASH_RESTRICT kern_common_rdot_ptr_out,
            double* GPFLASH_RESTRICT kern_common_rdot2_ptr_out,
            double* GPFLASH_RESTRICT kern_common_rdot3_ptr_out) const override {
        if (kern_common_rdot3_ptr_out)
            calc_factors_with_f_grad</*kHasRdot3=*/true>(
                    rdot_sq_norm_ptr,
                    n_elem,
                    kern_common_rdot_ptr_out,
                    kern_common_rdot2_ptr_out,
                    kern_common_rdot3_ptr_out);
        else
            calc_factors_with_f_grad</*kHasRdot3=*/false>(
                    rdot_sq_norm_ptr, n_elem, kern_common_rdot_ptr_out, kern_common_rdot2_ptr_out, nullptr);
    }

    // The two forms of the gradient-enhanced mean's sum. Each takes the scaled distance for every point into
    // scratch_ptr's first half and c^(k) into its second, then sums: k_i = s^(k) c^(k) and c^(rdot)_i = s^(rdot) c^(k)
    // share the one exponential.
    double calc_mean_post_sum_with_f_grad(
            const double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const double* GPFLASH_RESTRICT t_ptr,
            const std::ptrdiff_t n_elem,
            const double* /*hp_kern_extra_ptr*/,
            const double* GPFLASH_RESTRICT lin_sol_val_ptr,
            double* GPFLASH_RESTRICT scratch_ptr) const override {
        return calc_mean_post_sum_with_f_grad_loop(rdot_sq_norm_ptr, t_ptr, n_elem, lin_sol_val_ptr, scratch_ptr);
    }

    // c^(rdot2) = KERN_STATIC_RDOT2 c^(k), off the same exponential.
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
        const double rdot_norm = std::sqrt(rdot_sq_norm);
        return (1.0 + std::sqrt(5.0) * rdot_norm + (5.0 / 3.0) * rdot_sq_norm) * std::exp(-std::sqrt(5.0) * rdot_norm);
    }

    // kern_common_rdot = s^(rdot) c^(k)
    static double calc_kern_common_rdot_unfactored(const double rdot_sq_norm, const double* /*hp_kern_extra_ptr*/) {
        const double rdot_norm = std::sqrt(rdot_sq_norm);
        return -(5.0 / 3.0) * (1.0 + std::sqrt(5.0) * rdot_norm) * std::exp(-std::sqrt(5.0) * rdot_norm);
    }

    // kern_common_rdot2 = (25/3) c^(k)
    static double calc_kern_common_rdot2_unfactored(const double rdot_sq_norm, const double* /*hp_kern_extra_ptr*/) {
        return (25.0 / 3.0) * std::exp(-std::sqrt(5.0 * rdot_sq_norm));
    }

    // kern_common_rdot3 = -(25 sqrt(5) / 3) c^(k) / rdot_norm, at rdot_norm > 0
    static double calc_kern_common_rdot3_unfactored(const double rdot_sq_norm, const double* /*hp_kern_extra_ptr*/) {
        const double rdot_norm = std::sqrt(rdot_sq_norm);
        return -(25.0 * std::sqrt(5.0) / 3.0) * std::exp(-std::sqrt(5.0) * rdot_norm) / rdot_norm;
    }

   private:
    GPFLASH_SIMD_CLONES static double calc_mean_post_sum_and_grad_factors_with_f_grad_inplace_loop(
            double* GPFLASH_RESTRICT rdot_sq_norm_in_q_out_ptr,
            double* GPFLASH_RESTRICT t_in_kern_common_rdot_out_ptr,
            const std::ptrdiff_t n_elem,
            const double* GPFLASH_RESTRICT lin_sol_val_ptr,
            double* GPFLASH_RESTRICT scratch_ptr,
            double& q_sum_out) {
        const double* GPFLASH_RESTRICT scaled_rdot_norm_ptr = scratch_ptr;
        const double* GPFLASH_RESTRICT kern_common_k_ptr = scratch_ptr + n_elem;
        fill_scaled_rdot_norm_and_kern_common_k(rdot_sq_norm_in_q_out_ptr, n_elem, scratch_ptr);
        double mean_post_sum = 0.0;
        double q_sum = 0.0;
        GPFLASH_OMP_SIMD_REDUCTION(+ : mean_post_sum, q_sum)
        for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) {
            const double scaled_rdot_norm = scaled_rdot_norm_ptr[i_elem];
            const double kern_common_k = kern_common_k_ptr[i_elem];
            const double kern_common_rdot = calc_kern_static_rdot(scaled_rdot_norm) * kern_common_k;
            const double lin_sol_val = lin_sol_val_ptr[i_elem];
            const double t_val = t_in_kern_common_rdot_out_ptr[i_elem];
            const double q_val = lin_sol_val * kern_common_rdot - (KERN_STATIC_RDOT2 * kern_common_k) * t_val;
            mean_post_sum += calc_kern_static_k(rdot_sq_norm_in_q_out_ptr[i_elem], scaled_rdot_norm) * kern_common_k
                            * lin_sol_val
                    - kern_common_rdot * t_val;
            q_sum += q_val;
            rdot_sq_norm_in_q_out_ptr[i_elem] = q_val;
            t_in_kern_common_rdot_out_ptr[i_elem] = kern_common_rdot;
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
        const double* GPFLASH_RESTRICT scaled_rdot_norm_ptr = scratch_ptr;
        const double* GPFLASH_RESTRICT kern_common_k_ptr = scratch_ptr + n_elem;
        fill_scaled_rdot_norm_and_kern_common_k(rdot_sq_norm_ptr, n_elem, scratch_ptr);
        double mean_post_sum = 0.0;
        GPFLASH_OMP_SIMD_REDUCTION(+ : mean_post_sum)
        for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) {
            const double scaled_rdot_norm = scaled_rdot_norm_ptr[i_elem];
            mean_post_sum += kern_common_k_ptr[i_elem]
                    * (calc_kern_static_k(rdot_sq_norm_ptr[i_elem], scaled_rdot_norm) * lin_sol_val_ptr[i_elem]
                       - calc_kern_static_rdot(scaled_rdot_norm) * t_ptr[i_elem]);
        }
        return mean_post_sum;
    }

    // k = (1 + s + (5/3) ||rdot_vec||^2) exp(-s), s = sqrt(5) ||rdot_vec||. apply_in_exp_chunks supplies s and
    // c^(k) = exp(-s).
    static constexpr double RDOT_SQ_NORM_FACTOR = 5.0;

    static double calc_scaled_rdot_norm(const double rdot_sq_norm) {
        return std::sqrt(RDOT_SQ_NORM_FACTOR * rdot_sq_norm);
    }

    // The loop of calc_kern_val_and_common_rdot_with_f_grad_inplace; kHasRdot3 removes the c^(rdot3) store from the
    // form that has no pointer for it.
    template <bool kHasRdot3>
    static void calc_factors_with_f_grad(
            double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const std::ptrdiff_t n_elem,
            double* GPFLASH_RESTRICT kern_common_rdot_ptr_out,
            double* GPFLASH_RESTRICT kern_common_rdot2_ptr_out,
            double* GPFLASH_RESTRICT kern_common_rdot3_ptr_out) {
        apply_in_exp_chunks(
                rdot_sq_norm_ptr,
                n_elem,
                RDOT_SQ_NORM_FACTOR,
                [&](const std::ptrdiff_t i_elem, const double scaled_rdot_norm, const double kern_common_k) {
                    const double rdot_sq_norm = rdot_sq_norm_ptr[i_elem];
                    rdot_sq_norm_ptr[i_elem] = calc_kern_static_k(rdot_sq_norm, scaled_rdot_norm) * kern_common_k;
                    kern_common_rdot_ptr_out[i_elem] = calc_kern_static_rdot(scaled_rdot_norm) * kern_common_k;
                    kern_common_rdot2_ptr_out[i_elem] = KERN_STATIC_RDOT2 * kern_common_k;
                    if (kHasRdot3)
                        kern_common_rdot3_ptr_out[i_elem] =
                                rdot_sq_norm > 0.0 ? KERN_STATIC_RDOT3 * kern_common_k / scaled_rdot_norm : 0.0;
                });
    }

    // Both for every point: scratch_ptr (2 n_elem) takes the scaled distances, then c^(k), with the exponentials taken
    // as one array. The exponent is formed in the second half, so the first keeps the distances.
    GPFLASH_SIMD_CLONES static void fill_scaled_rdot_norm_and_kern_common_k(
            const double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const std::ptrdiff_t n_elem,
            double* GPFLASH_RESTRICT scratch_ptr) {
        double* GPFLASH_RESTRICT kern_common_k_ptr = scratch_ptr + n_elem;
        GPFLASH_OMP_SIMD
        for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) {
            const double scaled_rdot_norm = calc_scaled_rdot_norm(rdot_sq_norm_ptr[i_elem]);
            scratch_ptr[i_elem] = scaled_rdot_norm;
            kern_common_k_ptr[i_elem] = -scaled_rdot_norm;
        }
        detail::fill_exp(kern_common_k_ptr, n_elem, kern_common_k_ptr);
    }

    static double calc_kern_static_k(const double rdot_sq_norm, const double scaled_rdot_norm) {
        return 1.0 + scaled_rdot_norm + (5.0 / 3.0) * rdot_sq_norm;
    }

    static double calc_kern_static_rdot(const double scaled_rdot_norm) {
        return -(5.0 / 3.0) * (1.0 + scaled_rdot_norm);
    }

    static constexpr double KERN_STATIC_RDOT2 = 25.0 / 3.0;    // c^(rdot2) = this c^(k)
    static constexpr double KERN_STATIC_RDOT3 = -125.0 / 3.0;  // c^(rdot3) = this c^(k) / scaled_rdot_norm
};

}  // namespace kernel
}  // namespace gpflash
