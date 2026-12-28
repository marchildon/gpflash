/** RatQuad.hpp -- rational quadratic kernel. */
#pragma once

#include <cmath>    // std::log, std::pow
#include <cstddef>  // std::ptrdiff_t

#include "gpflash/core/Platform.hpp"                          // GPFLASH_RESTRICT, GPFLASH_OMP_SIMD, GPFLASH_SIMD_CLONES
#include "gpflash/core/RandomDraw.hpp"                        // draw_gamma_val
#include "gpflash/kernels/radial/KernelRadialWithExtras.hpp"  // KernelRadialWithExtras, ExtraDerTerms

namespace gpflash {
namespace kernel {

// k = u^-rho, u = 1 + ||rdot_vec||^2 / (2 rho), with the shape rho > 0 the one extra. c^(k) = u^(-rho - 1), and each
// derivative takes one more power of u, so the one pow serves every factor.
class RatQuadProfile {
   public:
    static constexpr int N_EXTRA = 1;
    static constexpr bool HAS_F_GRAD = true;
    static constexpr double F_GRAD_DIAG_SCALE = 1.0;

    explicit RatQuadProfile(const double* hp_kern_extra_ptr)
            : hp_rho_(hp_kern_extra_ptr[0]),
              inv_2_hp_rho_(0.5 / hp_rho_),
              rdot2_coef_((hp_rho_ + 1.0) / hp_rho_),
              rdot3_coef_(-(hp_rho_ + 1.0) * (hp_rho_ + 2.0) / (hp_rho_ * hp_rho_)) {}

    double calc_u(const double rdot_sq_norm) const { return 1.0 + rdot_sq_norm * inv_2_hp_rho_; }
    static double calc_common_k_argument(const double u_val) { return u_val; }
    void fill_common_k_inplace(double* arg_ptr, const std::ptrdiff_t n_elem) const {
        fill_pow_inplace(arg_ptr, n_elem, -hp_rho_ - 1.0);
    }

    static double calc_static_k(const double u_val) { return u_val; }
    static double calc_static_rdot(const double /*u_val*/) { return -1.0; }
    double calc_static_rdot2(const double u_val) const { return rdot2_coef_ * (1.0 / u_val); }
    double calc_static_rdot3(const double u_val) const { return rdot3_coef_ * (1.0 / u_val) * (1.0 / u_val); }

    ExtraDerTerms calc_extra_der_terms(const int /*i_extra*/, const double u_val) const {
        const double ln_u = std::log(u_val);
        const double u_ratio = (u_val - 1.0) / (hp_rho_ * u_val);
        ExtraDerTerms terms;
        terms.h_alpha = u_val * ln_u - (u_val - 1.0);
        terms.d_ln_common_rdot = (hp_rho_ + 1.0) * u_ratio - ln_u;
        terms.d_ln_common_rdot2 = (hp_rho_ + 2.0) * u_ratio - ln_u - 1.0 / (hp_rho_ * (hp_rho_ + 1.0));
        return terms;
    }

   private:
    GPFLASH_SIMD_CLONES static void fill_pow_inplace(
            double* GPFLASH_RESTRICT val_ptr, const std::ptrdiff_t n_elem, const double exponent) {
        GPFLASH_OMP_SIMD
        for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem)
            val_ptr[i_elem] = std::pow(val_ptr[i_elem], exponent);
    }

    double hp_rho_, inv_2_hp_rho_, rdot2_coef_, rdot3_coef_;
};

class RatQuad final : public KernelRadialWithExtras<RatQuadProfile> {
   public:
    const char* kernel_name() const override { return "rat_quad"; }
    KernelId kernel_id() const override { return KernelId::RatQuad; }

    // (1 + ||rdot_vec||^2 / (2 rho))^-rho is the mixture over lambda = g / rho, g ~ Gamma(rho, 1).
    double draw_spectral_var(std::mt19937_64& rng, const double* hp_kern_extra_ptr) const override {
        const double hp_rho = hp_kern_extra_ptr[0];
        return detail::draw_gamma_val(rng, hp_rho) / hp_rho;
    }
};

}  // namespace kernel
}  // namespace gpflash
