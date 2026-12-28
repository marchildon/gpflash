/**
 * Linear.hpp -- the inhomogeneous ARD linear kernel.
 *
 *   k_lin(x_i_vec, x_j_vec) = xdot_inner_prod + XDOT_INNER_PROD_OFFSET
 *   xdot_inner_prod = sum_d hp_gamma_d^2 x_id x_jd
 *
 * so dk/d(xdot_inner_prod) is 1. KernelInnerProduct derives every gradient from those two facts. The offset gives
 * the prior line a random intercept of variance hp_sig2_k XDOT_INNER_PROD_OFFSET alongside a slope of variance
 * hp_sig2_k hp_gamma_d^2.
 *
 * K has rank at most n_dim + 1, so it is singular once n_train > n_dim + 1 and the nugget is load-bearing for the
 * Cholesky. k(x, x) = ||xdot_vec||^2 + XDOT_INNER_PROD_OFFSET varies with the point, which puts this kernel on the
 * preconditioned path, and is positive everywhere, which that path needs.
 *
 * The constant mean model's weight already carries the intercept, so the MLL drives the offset's intercept variance
 * toward zero: a fit ends with hp_gamma at its upper bound on noise-free data, or hp_sig2_k at its lower bound on
 * noisy data. The prediction is unaffected; the bound report flags it.
 */
#pragma once

#include "gpflash/kernels/inner_product/KernelInnerProduct.hpp"  // KernelInnerProduct, XDOT_INNER_PROD_OFFSET

namespace gpflash {
namespace kernel {

struct LinearProfile {
    explicit LinearProfile(const double* /*hp_kern_extra_ptr*/) {}

    static double calc_k(const double xdot_inner_prod) { return xdot_inner_prod + XDOT_INNER_PROD_OFFSET; }
    static double calc_common_rdot(const double /*xdot_inner_prod*/) { return 1.0; }
};

class Linear final : public KernelInnerProduct<LinearProfile> {
   public:
    const char* kernel_name() const override { return "linear"; }
    KernelId kernel_id() const override { return KernelId::Linear; }
};

}  // namespace kernel
}  // namespace gpflash
