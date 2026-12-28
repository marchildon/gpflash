/** SqExp.hpp -- squared exponential kernel. */
#pragma once

#include "gpflash/kernels/ProfileLoops.hpp"         // ProfileLoops
#include "gpflash/kernels/SqExpProfile.hpp"         // SqExpProfile
#include "gpflash/kernels/radial/KernelRadial.hpp"  // KernelRadial

namespace gpflash {
namespace kernel {

class SqExp final : public ProfileLoops<KernelRadial, SqExpProfile> {
   public:
    const char* kernel_name() const override { return "sq_exp"; }
    KernelId kernel_id() const override { return KernelId::SqExp; }

    // exp(-||rdot_vec||^2 / 2) is its own mixture, at lambda = 1: its frequencies are standard normal.
    double draw_spectral_var(std::mt19937_64& /*rng*/, const double* /*hp_kern_extra_ptr*/) const override {
        return 1.0;
    }
};

}  // namespace kernel
}  // namespace gpflash
