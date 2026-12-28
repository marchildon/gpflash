/**
 * Quadratic.hpp -- the inhomogeneous quadratic kernel.
 *
 *   k(x_i_vec, x_j_vec) = (xdot_inner_prod + XDOT_INNER_PROD_OFFSET)^2,   xdot_inner_prod = dot(xdot_i_vec, xdot_j_vec)
 *
 * so dk/d(xdot_inner_prod) = 2 (xdot_inner_prod + XDOT_INNER_PROD_OFFSET). The offset makes it inhomogeneous,
 * giving the constant and linear terms as well as the quadratic one; hp_gamma sets the relative weight of the inner
 * product against that offset.
 *
 * Positive semi-definite as the square of the positive semi-definite xdot_inner_prod + XDOT_INNER_PROD_OFFSET, and of
 * rank at most (n_dim + 1)(n_dim + 2)/2, so K is singular once n_train exceeds that and the nugget is load-bearing for
 * the Cholesky. k(x, x) = (||xdot_vec||^2 + XDOT_INNER_PROD_OFFSET)^2 varies with the point, which puts this kernel
 * on the preconditioned path.
 */
#pragma once

#include "gpflash/kernels/inner_product/KernelInnerProduct.hpp"  // KernelInnerProduct, XDOT_INNER_PROD_OFFSET

namespace gpflash {
namespace kernel {

struct QuadraticProfile {
    explicit QuadraticProfile(const double* /*hp_kern_extra_ptr*/) {}

    static double calc_k(const double xdot_inner_prod) {
        return (xdot_inner_prod + XDOT_INNER_PROD_OFFSET) * (xdot_inner_prod + XDOT_INNER_PROD_OFFSET);
    }
    static double calc_common_rdot(const double xdot_inner_prod) {
        return 2.0 * (xdot_inner_prod + XDOT_INNER_PROD_OFFSET);
    }
};

class Quadratic final : public KernelInnerProduct<QuadraticProfile> {
   public:
    const char* kernel_name() const override { return "quadratic"; }
    KernelId kernel_id() const override { return KernelId::Quadratic; }
};

}  // namespace kernel
}  // namespace gpflash
