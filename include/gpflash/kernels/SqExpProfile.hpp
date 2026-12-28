/** SqExpProfile.hpp -- the formulas of k = exp(-||rdot_vec||^2 / 2), sq_exp's and, on its feature points, periodic's.
 */
#pragma once

#include "gpflash/kernels/ProfileLoops.hpp"  // ExpProfile

namespace gpflash {
namespace kernel {

// u = ||rdot_vec||^2. Each derivative of the exponent brings a factor of -1.
struct SqExpProfile : ExpProfile {
    static constexpr bool HAS_F_GRAD = true;
    static constexpr double F_GRAD_DIAG_SCALE = 1.0;

    explicit SqExpProfile(const double* /*hp_kern_extra_ptr*/) {}

    static double calc_u(const double rdot_sq_norm) { return rdot_sq_norm; }
    static double calc_common_k_argument(const double u_val) { return -0.5 * u_val; }
    static double calc_static_k(const double /*u_val*/) { return 1.0; }
    static double calc_static_rdot(const double /*u_val*/) { return -1.0; }
    static double calc_static_rdot2(const double /*u_val*/) { return 1.0; }
    static double calc_static_rdot3(const double /*u_val*/) { return -1.0; }
};

}  // namespace kernel
}  // namespace gpflash
