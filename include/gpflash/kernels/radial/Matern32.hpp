/** Matern32.hpp -- Matérn 3/2 kernel. */
#pragma once

#include <cmath>  // std::sqrt

#include "gpflash/kernels/ProfileLoops.hpp"         // ProfileLoops, ExpProfile, NoFGradProfile
#include "gpflash/kernels/radial/KernelRadial.hpp"  // KernelRadial

namespace gpflash {
namespace kernel {

// k = (1 + u) exp(-u), u = sqrt(3) ||rdot_vec||. It has no second derivative at u = 0 to give a gradient-enhanced
// model.
struct Matern32Profile : ExpProfile, NoFGradProfile {
    explicit Matern32Profile(const double* /*hp_kern_extra_ptr*/) {}

    static double calc_u(const double rdot_sq_norm) { return std::sqrt(3.0 * rdot_sq_norm); }
    static double calc_common_k_argument(const double u_val) { return -u_val; }
    static double calc_static_k(const double u_val) { return 1.0 + u_val; }
    static double calc_static_rdot(const double /*u_val*/) { return -3.0; }
};

class Matern32 final : public ProfileLoops<KernelRadial, Matern32Profile> {
   public:
    const char* kernel_name() const override { return "matern_3_2"; }
    KernelId kernel_id() const override { return KernelId::Matern32; }

    // nu = 3/2 (KernelRadial::draw_matern_spectral_var).
    double draw_spectral_var(std::mt19937_64& rng, const double* /*hp_kern_extra_ptr*/) const override {
        return draw_matern_spectral_var(rng, 1.5);
    }
};

}  // namespace kernel
}  // namespace gpflash
