/**
 * PosteriorCovariance.hpp -- build the train-against-query cross-covariance k_post.
 *
 * KernelMatrix.hpp's three steps, rectangular:
 *
 *   1) fill_mat_vec_prod for a single query, fill_inner_prod_mat for a batch.
 *   2) The kernel's calc_kern_input_inplace turns each into the single scalar it reads.
 *   3) Its calc_kern_val_inplace overwrites that with the kernel value.
 *
 * All three run on one buffer. The batch path runs steps 2 and 3 one query column at a time, each column one pass
 * while it is in cache, and over the threads for a large batch.
 */
#pragma once

#include <armadillo>
#include <cstddef>

#include "gpflash/core/PerformanceConstants.hpp"     // PERF_OMP_MIN_N_POST_ELEM
#include "gpflash/core/Platform.hpp"                 // GPFLASH_RESTRICT
#include "gpflash/kernels/KernelBase.hpp"            // kernel::KernelBase
#include "gpflash/linear_algebra/InnerProducts.hpp"  // fill_mat_vec_prod, fill_inner_prod_mat

namespace gpflash {
namespace detail {

/**
 * k_* for one query: entry i = k(training point i, ydot_post_vec). The training points are one per row
 * (PosteriorPrecompute::Ydot_ntrain_nfeature_mat), so the inner products are one matrix-vector product. As in
 * calc_cross_kern_mat below, only the optional c^(rdot) is an out-param.
 */
inline arma::vec calc_cross_kern_vec(
        const kernel::KernelBase& kern_fun,
        const arma::mat& Ydot_ntrain_nfeature_mat,
        const arma::vec& ydot_train_sq_norm_vec,
        const arma::vec& ydot_post_vec,
        const double ydot_post_sq_norm,
        const double* hp_kern_extra_ptr,
        arma::vec* kern_common_rdot_post_vec_out) {
    const int n_train = static_cast<int>(Ydot_ntrain_nfeature_mat.n_rows);

    // The two steps below overwrite the inner products in place.
    arma::vec k_post_vec(static_cast<arma::uword>(n_train), arma::fill::none);
    double* GPFLASH_RESTRICT k_post_ptr = k_post_vec.memptr();
    fill_mat_vec_prod(Ydot_ntrain_nfeature_mat, ydot_post_vec.memptr(), k_post_ptr);

    double* kern_common_rdot_post_ptr = nullptr;
    if (kern_common_rdot_post_vec_out) {
        kern_common_rdot_post_vec_out->set_size(n_train);
        kern_common_rdot_post_ptr = kern_common_rdot_post_vec_out->memptr();
    }

    // Every training point is paired against the one query, so its norm is the shared side of the run.
    kern_fun.calc_kern_input_inplace(k_post_ptr, n_train, ydot_train_sq_norm_vec.memptr(), ydot_post_sq_norm);
    if (kern_common_rdot_post_ptr)
        kern_fun.calc_kern_val_and_common_rdot_inplace(
                k_post_ptr, n_train, hp_kern_extra_ptr, kern_common_rdot_post_ptr);
    else
        kern_fun.calc_kern_val_inplace(k_post_ptr, n_train, hp_kern_extra_ptr);

    return k_post_vec;
}

/**
 * The n_train training points against n_post queries: entry (i_train, i_post) = k(train column i_train, post
 * column i_post). One DGEMM covers every inner product, so this needs no platform split.
 */
inline arma::mat calc_cross_kern_mat(
        const kernel::KernelBase& kern_fun,
        const arma::mat& Ydot_nfeature_ntrain_mat,
        const arma::vec& ydot_train_sq_norm_vec,
        const arma::mat& Ydot_nfeature_npost_mat,
        const arma::vec& ydot_post_sq_norm_vec,
        const double* hp_kern_extra_ptr,
        arma::mat* kern_common_rdot_ntrain_npost_mat_out) {
    const int n_train = static_cast<int>(Ydot_nfeature_ntrain_mat.n_cols);
    const int n_post = static_cast<int>(Ydot_nfeature_npost_mat.n_cols);

    arma::mat K_ntrain_npost_mat;
    fill_inner_prod_mat(Ydot_nfeature_ntrain_mat, Ydot_nfeature_npost_mat, /*scale_factor=*/1.0, K_ntrain_npost_mat);

    double* kern_common_rdot_ptr = nullptr;
    if (kern_common_rdot_ntrain_npost_mat_out) {
        kern_common_rdot_ntrain_npost_mat_out->set_size(n_train, n_post);
        kern_common_rdot_ptr = kern_common_rdot_ntrain_npost_mat_out->memptr();
    }

    // Each query's column as the single-query path treats its vector: the kernel's input scalar, then its value, in
    // place. ptrdiff_t before the multiplies: the products overflow int for a large batch against many training points.
    const double* ydot_train_sq_norm_ptr = ydot_train_sq_norm_vec.memptr();
    const double* ydot_post_sq_norm_ptr = ydot_post_sq_norm_vec.memptr();
    const bool is_large_batch = static_cast<std::ptrdiff_t>(n_train) * n_post >= gpflash::PERF_OMP_MIN_N_POST_ELEM;
#pragma omp parallel for schedule(static) if (is_large_batch)
    for (int i_post = 0; i_post < n_post; ++i_post) {
        double* k_post_ptr = K_ntrain_npost_mat.colptr(i_post);
        kern_fun.calc_kern_input_inplace(k_post_ptr, n_train, ydot_train_sq_norm_ptr, ydot_post_sq_norm_ptr[i_post]);
        if (kern_common_rdot_ptr)
            kern_fun.calc_kern_val_and_common_rdot_inplace(
                    k_post_ptr,
                    n_train,
                    hp_kern_extra_ptr,
                    kern_common_rdot_ptr + static_cast<std::ptrdiff_t>(i_post) * n_train);
        else
            kern_fun.calc_kern_val_inplace(k_post_ptr, n_train, hp_kern_extra_ptr);
    }

    return K_ntrain_npost_mat;
}

}  // namespace detail
}  // namespace gpflash
