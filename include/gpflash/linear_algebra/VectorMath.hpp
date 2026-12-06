/**
 * VectorMath.hpp -- the exponential of an array: Accelerate's vForce where linked, glibc's SIMD exp under GCC
 * (declared in Platform.hpp), otherwise a plain loop.
 */
#pragma once

#include <algorithm>  // std::min
#include <cmath>      // std::exp
#include <cstddef>    // std::ptrdiff_t
#include <limits>     // std::numeric_limits

#include "gpflash/core/Platform.hpp"  // GPFLASH_HAVE_VFORCE, GPFLASH_RESTRICT, GPFLASH_OMP_SIMD, GPFLASH_SIMD_CLONES

#if GPFLASH_HAVE_VFORCE
// Its declaration in <vecLib/vForce.h>, repeated here rather than including <Accelerate/Accelerate.h>, whose BLAS
// declarations clash with Armadillo's.
extern "C" void vvexp(double*, const double*, const int*);
#endif

namespace gpflash {
namespace detail {

// fill_exp's loop, for where vForce is not linked.
GPFLASH_SIMD_CLONES inline void fill_exp_simd(const double* arg_ptr, const std::ptrdiff_t n_elem, double* exp_ptr) {
    GPFLASH_OMP_SIMD
    for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) exp_ptr[i_elem] = std::exp(arg_ptr[i_elem]);
}

// exp_ptr[i] = exp(arg_ptr[i]) for n_elem entries. The two arrays are the same one or do not overlap.
inline void fill_exp(const double* arg_ptr, const std::ptrdiff_t n_elem, double* exp_ptr) {
#if GPFLASH_HAVE_VFORCE
    // vForce counts in int, so a longer array goes a piece at a time.
    const std::ptrdiff_t n_elem_call_max = std::numeric_limits<int>::max();
    for (std::ptrdiff_t i_first = 0; i_first < n_elem; i_first += n_elem_call_max) {
        const int n_elem_call = static_cast<int>(std::min(n_elem - i_first, n_elem_call_max));
        vvexp(exp_ptr + i_first, arg_ptr + i_first, &n_elem_call);
    }
#else
    fill_exp_simd(arg_ptr, n_elem, exp_ptr);
#endif
}

}  // namespace detail
}  // namespace gpflash
