/** Matern32.hpp -- Matérn 3/2 kernel. */
#pragma once

#include <cmath>    // std::exp, std::sqrt
#include <cstddef>  // std::ptrdiff_t

#include "gpflash/core/Platform.hpp"                // GPFLASH_RESTRICT
#include "gpflash/kernels/radial/KernelRadial.hpp"  // KernelRadial

namespace gpflash {
namespace kernel {

// Every loop below overwrites the buffer it reads: IN: the scaled squared distance, OUT: the kernel value. Each
// forms this kernel's factors (see private) and multiplies them as KernelRadial.hpp writes them:
//
//     k = s^(k) c^(k),   c^(rdot) = s^(rdot) c^(k)
class Matern32 final : public KernelRadial {
   public:
    const char* kernel_name() const override { return "matern_3_2"; }
    KernelId kernel_id() const override { return KernelId::Matern32; }

    void calc_kern_val_inplace(
            double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const std::ptrdiff_t n_elem,
            const double* /*hp_kern_extra_ptr*/) const override {
        apply_in_exp_chunks(
                rdot_sq_norm_ptr,
                n_elem,
                RDOT_SQ_NORM_FACTOR,
                [&](const std::ptrdiff_t i_elem, const double scaled_rdot_norm, const double kern_common_k) {
                    rdot_sq_norm_ptr[i_elem] = calc_kern_static_k(scaled_rdot_norm) * kern_common_k;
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
                    rdot_sq_norm_ptr[i_elem] = calc_kern_static_k(scaled_rdot_norm) * kern_common_k;
                    kern_common_rdot_ptr_out[i_elem] = KERN_STATIC_RDOT * kern_common_k;
                });
    }

    // nu = 3/2 (KernelRadial::draw_matern_spectral_var).
    double draw_spectral_var(std::mt19937_64& rng, const double* /*hp_kern_extra_ptr*/) const override {
        return draw_matern_spectral_var(rng, 1.5);
    }

    // The two functions below have no production caller; the unit tests use them to check the products above.
    // kern_val = s^(k) c^(k)
    static double calc_kern_val_unfactored(const double rdot_sq_norm, const double* /*hp_kern_extra_ptr*/) {
        const double rdot_norm = std::sqrt(rdot_sq_norm);
        return (1.0 + std::sqrt(3.0) * rdot_norm) * std::exp(-std::sqrt(3.0) * rdot_norm);
    }

    // kern_common_rdot = s^(rdot) c^(k)
    static double calc_kern_common_rdot_unfactored(const double rdot_sq_norm, const double* /*hp_kern_extra_ptr*/) {
        return -3.0 * std::exp(-std::sqrt(3.0) * std::sqrt(rdot_sq_norm));
    }

   private:
    // k = (1 + s) exp(-s), s = sqrt(3) ||rdot_vec||. apply_in_exp_chunks supplies s and c^(k) = exp(-s).
    static constexpr double RDOT_SQ_NORM_FACTOR = 3.0;

    static double calc_kern_static_k(const double scaled_rdot_norm) { return 1.0 + scaled_rdot_norm; }

    static constexpr double KERN_STATIC_RDOT = -3.0;  // s^(rdot), the same for every pair
};

}  // namespace kernel
}  // namespace gpflash
