/**
 * VecLoops.hpp -- elementwise loops over arrays of n_elem entries that do not overlap, compiled at the CPU's vector
 * width (GPFLASH_SIMD_CLONES). A sum of products of kernels is evaluated by these, over the points of a run.
 */
#pragma once

#include <cstddef>  // std::ptrdiff_t

#include "gpflash/core/Platform.hpp"  // GPFLASH_RESTRICT, GPFLASH_OMP_SIMD, GPFLASH_SIMD_CLONES

namespace gpflash {
namespace detail {

// sum val
GPFLASH_SIMD_CLONES inline double calc_sum_simd(const double* GPFLASH_RESTRICT val_ptr, const std::ptrdiff_t n_elem) {
    double sum = 0.0;
    GPFLASH_OMP_SIMD_REDUCTION(+ : sum)
    for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) sum += val_ptr[i_elem];
    return sum;
}

// out = scale val
GPFLASH_SIMD_CLONES inline void fill_scaled(
        const double scale,
        const double* GPFLASH_RESTRICT val_ptr,
        const std::ptrdiff_t n_elem,
        double* GPFLASH_RESTRICT out_ptr) {
    GPFLASH_OMP_SIMD
    for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) out_ptr[i_elem] = scale * val_ptr[i_elem];
}

// out = scale a b
GPFLASH_SIMD_CLONES inline void fill_scaled_prod(
        const double scale,
        const double* GPFLASH_RESTRICT a_ptr,
        const double* GPFLASH_RESTRICT b_ptr,
        const std::ptrdiff_t n_elem,
        double* GPFLASH_RESTRICT out_ptr) {
    GPFLASH_OMP_SIMD
    for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) out_ptr[i_elem] = scale * a_ptr[i_elem] * b_ptr[i_elem];
}

// out = scale a b c
GPFLASH_SIMD_CLONES inline void fill_scaled_prod(
        const double scale,
        const double* GPFLASH_RESTRICT a_ptr,
        const double* GPFLASH_RESTRICT b_ptr,
        const double* GPFLASH_RESTRICT c_ptr,
        const std::ptrdiff_t n_elem,
        double* GPFLASH_RESTRICT out_ptr) {
    GPFLASH_OMP_SIMD
    for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem)
        out_ptr[i_elem] = scale * a_ptr[i_elem] * b_ptr[i_elem] * c_ptr[i_elem];
}

// val *= factor
GPFLASH_SIMD_CLONES inline void multiply_inplace(
        const double* GPFLASH_RESTRICT factor_ptr, const std::ptrdiff_t n_elem, double* GPFLASH_RESTRICT val_ptr) {
    GPFLASH_OMP_SIMD
    for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) val_ptr[i_elem] *= factor_ptr[i_elem];
}

// val = minuend - val
GPFLASH_SIMD_CLONES inline void subtract_from_inplace(
        const double* GPFLASH_RESTRICT minuend_ptr, const std::ptrdiff_t n_elem, double* GPFLASH_RESTRICT val_ptr) {
    GPFLASH_OMP_SIMD
    for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) val_ptr[i_elem] = minuend_ptr[i_elem] - val_ptr[i_elem];
}

// val += scale addend
GPFLASH_SIMD_CLONES inline void add_scaled_inplace(
        const double scale,
        const double* GPFLASH_RESTRICT addend_ptr,
        const std::ptrdiff_t n_elem,
        double* GPFLASH_RESTRICT val_ptr) {
    GPFLASH_OMP_SIMD
    for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) val_ptr[i_elem] += scale * addend_ptr[i_elem];
}

// val += a b
GPFLASH_SIMD_CLONES inline void add_prod_inplace(
        const double* GPFLASH_RESTRICT a_ptr,
        const double* GPFLASH_RESTRICT b_ptr,
        const std::ptrdiff_t n_elem,
        double* GPFLASH_RESTRICT val_ptr) {
    GPFLASH_OMP_SIMD
    for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) val_ptr[i_elem] += a_ptr[i_elem] * b_ptr[i_elem];
}

// val[i val_stride] += a[i] b[i]
GPFLASH_SIMD_CLONES inline void add_prod_strided_inplace(
        const double* GPFLASH_RESTRICT a_ptr,
        const double* GPFLASH_RESTRICT b_ptr,
        const std::ptrdiff_t n_elem,
        const std::ptrdiff_t val_stride,
        double* GPFLASH_RESTRICT val_ptr) {
    GPFLASH_OMP_SIMD
    for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem)
        val_ptr[i_elem * val_stride] += a_ptr[i_elem] * b_ptr[i_elem];
}

// val += (a - b) c, with b one value, b_val
GPFLASH_SIMD_CLONES inline void add_diff_prod_inplace(
        const double* GPFLASH_RESTRICT a_ptr,
        const double b_val,
        const double* GPFLASH_RESTRICT c_ptr,
        const std::ptrdiff_t n_elem,
        double* GPFLASH_RESTRICT val_ptr) {
    GPFLASH_OMP_SIMD
    for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem)
        val_ptr[i_elem] += (a_ptr[i_elem] - b_val) * c_ptr[i_elem];
}

}  // namespace detail
}  // namespace gpflash
