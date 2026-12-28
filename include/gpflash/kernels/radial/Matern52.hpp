/** Matern52.hpp -- Matérn 5/2 kernel. */
#pragma once

#include <cmath>  // std::sqrt

#include "gpflash/kernels/ProfileLoops.hpp"         // ProfileLoops, ExpProfile
#include "gpflash/kernels/radial/KernelRadial.hpp"  // KernelRadial

namespace gpflash {
namespace kernel {

// k = (1 + u + u^2 / 3) exp(-u), u = sqrt(5) ||rdot_vec||.
struct Matern52Profile : ExpProfile {
    static constexpr bool HAS_F_GRAD = true;
    static constexpr double F_GRAD_DIAG_SCALE = 5.0 / 3.0;

    explicit Matern52Profile(const double* /*hp_kern_extra_ptr*/) {}

    static double calc_u(const double rdot_sq_norm) { return std::sqrt(5.0 * rdot_sq_norm); }
    static double calc_common_k_argument(const double u_val) { return -u_val; }
    static double calc_static_k(const double u_val) { return 1.0 + u_val + (1.0 / 3.0) * (u_val * u_val); }
    static double calc_static_rdot(const double u_val) { return -(5.0 / 3.0) * (1.0 + u_val); }
    static double calc_static_rdot2(const double /*u_val*/) { return 25.0 / 3.0; }

    // -(125/3) / u, but 0 at a pair of duplicate points: c^(rdot3) only multiplies a factor of order ||rdot_vec||^4, so
    // such a pair contributes zero and never forms 0 * infinity.
    static double calc_static_rdot3(const double u_val) {
        const double numerator = u_val > 0.0 ? -125.0 / 3.0 : 0.0;
        const double denominator = u_val > 0.0 ? u_val : 1.0;
        return numerator / denominator;
    }
};

class Matern52 final : public ProfileLoops<KernelRadial, Matern52Profile> {
   public:
    const char* kernel_name() const override { return "matern_5_2"; }
    KernelId kernel_id() const override { return KernelId::Matern52; }

    // nu = 5/2 (KernelRadial::draw_matern_spectral_var).
    double draw_spectral_var(std::mt19937_64& rng, const double* /*hp_kern_extra_ptr*/) const override {
        return draw_matern_spectral_var(rng, 2.5);
    }
};

}  // namespace kernel
}  // namespace gpflash
