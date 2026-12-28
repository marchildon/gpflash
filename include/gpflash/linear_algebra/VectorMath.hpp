/**
 * VectorMath.hpp -- the exponential, cosine and sine of an array: Accelerate's vForce where linked, glibc's SIMD
 * functions under GCC (declared in Platform.hpp), otherwise a plain loop.
 */
#pragma once

#include <algorithm>  // std::min
#include <cmath>      // std::cos, std::exp, std::sin
#include <cstddef>    // std::ptrdiff_t
#include <limits>     // std::numeric_limits

#include "gpflash/core/Platform.hpp"  // GPFLASH_HAVE_VFORCE, GPFLASH_OMP_SIMD, GPFLASH_SIMD_CLONES

#if GPFLASH_HAVE_VFORCE
// The declarations in <vecLib/vForce.h>, repeated here rather than including <Accelerate/Accelerate.h>, whose BLAS
// declarations clash with Armadillo's.
extern "C" void vvexp(double*, const double*, const int*);
extern "C" void vvcos(double*, const double*, const int*);
extern "C" void vvsin(double*, const double*, const int*);
#endif

namespace gpflash {
namespace detail {

// The loops of fill_exp, fill_cos and fill_sin, for where vForce is not linked.
GPFLASH_SIMD_CLONES inline void fill_exp_simd(const double* arg_ptr, const std::ptrdiff_t n_elem, double* exp_ptr) {
    GPFLASH_OMP_SIMD
    for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) exp_ptr[i_elem] = std::exp(arg_ptr[i_elem]);
}

GPFLASH_SIMD_CLONES inline void fill_cos_simd(const double* arg_ptr, const std::ptrdiff_t n_elem, double* cos_ptr) {
    GPFLASH_OMP_SIMD
    for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) cos_ptr[i_elem] = std::cos(arg_ptr[i_elem]);
}
GPFLASH_SIMD_CLONES inline void fill_sin_simd(const double* arg_ptr, const std::ptrdiff_t n_elem, double* sin_ptr) {
    GPFLASH_OMP_SIMD
    for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) sin_ptr[i_elem] = std::sin(arg_ptr[i_elem]);
}

#if GPFLASH_HAVE_VFORCE
// One of vForce's functions over n_elem entries. It counts in int, so a longer array goes a piece at a time.
inline void fill_by_vforce(
        void (*vforce_fun)(double*, const double*, const int*),
        const double* arg_ptr,
        const std::ptrdiff_t n_elem,
        double* val_ptr) {
    const std::ptrdiff_t n_elem_call_max = std::numeric_limits<int>::max();
    for (std::ptrdiff_t i_first = 0; i_first < n_elem; i_first += n_elem_call_max) {
        const int n_elem_call = static_cast<int>(std::min(n_elem - i_first, n_elem_call_max));
        vforce_fun(val_ptr + i_first, arg_ptr + i_first, &n_elem_call);
    }
}
#endif

// exp_ptr[i] = exp(arg_ptr[i]) for n_elem entries, and the same for the cosine and the sine. The two arrays are the
// same one or do not overlap.
inline void fill_exp(const double* arg_ptr, const std::ptrdiff_t n_elem, double* exp_ptr) {
#if GPFLASH_HAVE_VFORCE
    fill_by_vforce(vvexp, arg_ptr, n_elem, exp_ptr);
#else
    fill_exp_simd(arg_ptr, n_elem, exp_ptr);
#endif
}
inline void fill_cos(const double* arg_ptr, const std::ptrdiff_t n_elem, double* cos_ptr) {
#if GPFLASH_HAVE_VFORCE
    fill_by_vforce(vvcos, arg_ptr, n_elem, cos_ptr);
#else
    fill_cos_simd(arg_ptr, n_elem, cos_ptr);
#endif
}
inline void fill_sin(const double* arg_ptr, const std::ptrdiff_t n_elem, double* sin_ptr) {
#if GPFLASH_HAVE_VFORCE
    fill_by_vforce(vvsin, arg_ptr, n_elem, sin_ptr);
#else
    fill_sin_simd(arg_ptr, n_elem, sin_ptr);
#endif
}

}  // namespace detail
}  // namespace gpflash
