// The stationary kernels' values, one closed form each, for the tests to compare the library with. They are written
// apart from the library's, since a wrong coefficient there would agree with itself.
//
// The derivative factors c^(rdot), c^(rdot2) and c^(rdot3) need no closed form: the tests check the library's against
// differences of the value.
#pragma once

#include <armadillo>
#include <cmath>

#include "gpflash/inputs/KernelId.hpp"

namespace gpflash_test {

// k in ||rdot_vec||^2, the squared distance of two scaled points, which for Periodic are its features. NaN for a kernel
// that is not stationary. hp_kern_extra_ptr is read by RatQuad alone, for its shape rho.
inline double calc_kern_val_ref(
        const gpflash::kernel::KernelId kernel_id, const double rdot_sq_norm, const double* hp_kern_extra_ptr) {
    using gpflash::kernel::KernelId;
    const double rdot_norm = std::sqrt(rdot_sq_norm);
    switch (kernel_id) {
        case KernelId::SqExp:
        case KernelId::Periodic:
            return std::exp(-0.5 * rdot_sq_norm);
        case KernelId::Matern52:
            return (1.0 + std::sqrt(5.0) * rdot_norm + (5.0 / 3.0) * rdot_sq_norm)
                    * std::exp(-std::sqrt(5.0) * rdot_norm);
        case KernelId::Matern32:
            return (1.0 + std::sqrt(3.0) * rdot_norm) * std::exp(-std::sqrt(3.0) * rdot_norm);
        case KernelId::RatQuad:
            return std::pow(1.0 + rdot_sq_norm / (2.0 * hp_kern_extra_ptr[0]), -hp_kern_extra_ptr[0]);
        default:
            return arma::datum::nan;
    }
}

// ||rdot_vec||^2 from r_vec = x_a - x_b: sum_d (gamma_d r_d)^2, or for Periodic, of amplitudes hp_kern_extra_vec,
// sum_d (2 amplitude_d sin(pi gamma_d r_d))^2.
inline double calc_rdot_sq_norm_ref(
        const gpflash::kernel::KernelId kernel_id,
        const arma::vec& r_vec,
        const arma::vec& hp_gamma_vec,
        const arma::vec& hp_kern_extra_vec) {
    if (kernel_id == gpflash::kernel::KernelId::Periodic)
        return arma::accu(arma::square(2.0 * hp_kern_extra_vec % arma::sin(arma::datum::pi * hp_gamma_vec % r_vec)));
    return arma::accu(arma::square(hp_gamma_vec % r_vec));
}

// k(x_a, x_b) between each column of A and each of B, (n_a, n_b).
inline arma::mat calc_kmat_ref(
        const gpflash::kernel::KernelId kernel_id,
        const arma::mat& A_ndim_na_mat,
        const arma::mat& B_ndim_nb_mat,
        const arma::vec& hp_gamma_vec,
        const arma::vec& hp_kern_extra_vec = arma::vec()) {
    arma::mat K_na_nb_mat(A_ndim_na_mat.n_cols, B_ndim_nb_mat.n_cols);
    for (arma::uword i_a = 0; i_a < A_ndim_na_mat.n_cols; ++i_a)
        for (arma::uword i_b = 0; i_b < B_ndim_nb_mat.n_cols; ++i_b) {
            const double rdot_sq_norm = calc_rdot_sq_norm_ref(
                    kernel_id, A_ndim_na_mat.col(i_a) - B_ndim_nb_mat.col(i_b), hp_gamma_vec, hp_kern_extra_vec);
            K_na_nb_mat(i_a, i_b) = calc_kern_val_ref(kernel_id, rdot_sq_norm, hp_kern_extra_vec.memptr());
        }
    return K_na_nb_mat;
}

}  // namespace gpflash_test
