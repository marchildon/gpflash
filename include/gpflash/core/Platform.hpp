/**
 * Platform.hpp -- what the compiler, the operating system and the BLAS offer: portability shims, the vector math and
 * SIMD macros of the hot loops, and the capability probes. The numbers tuned for a machine are in
 * PerformanceConstants.hpp.
 *
 * Where unsupported, a shim expands to nothing, and a thread query to its one-thread answer. Put a pragma macro on
 * its own line, immediately above the loop it applies to.
 */
#pragma once

// C++14 for generic lambdas and return-type deduction. It is an interface requirement, not just a build one:
// these headers compile in the consumer's translation unit at the consumer's -std. MSVC is exempt because
// __cplusplus is only accurate there with /Zc:__cplusplus.
#if !defined(_MSC_VER) && (!defined(__cplusplus) || __cplusplus < 201402L)
#error "GpFlash requires C++14 or later."
#endif

// Every input check rests on std::isfinite, which -ffinite-math-only (part of -ffast-math and -Ofast) folds to a
// constant true, leaving the validation compiled but inert.
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "GpFlash: -ffast-math/-Ofast silently disable input validation. Use -fno-math-errno instead (README)."
#endif

#include <cmath>

// ── Vector math (GCC, glibc, x86-64) ─────────────────────────────────────────
// glibc declares its SIMD exp, log, pow, sin and cos only under __FAST_MATH__; without them GCC cannot vectorize the
// kernel loops. They are declared here under names of GpFlash's own, bound to glibc's symbols, so a caller's own calls
// to the five functions stay scalar. __const__ says they do not set errno as far as GpFlash reads it, which GCC needs
// to vectorize them. GPFLASH_NO_VECTOR_MATH keeps the scalar ones.
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__GLIBC__) && !defined(__FAST_MATH__) \
        && !defined(GPFLASH_NO_VECTOR_MATH)
#define GPFLASH_HAVE_GLIBC_SIMD_MATH 1
extern "C" {
__attribute__((__simd__("notinbranch"), __const__)) double gpflash_simd_exp(double) noexcept __asm__("exp");
__attribute__((__simd__("notinbranch"), __const__)) double gpflash_simd_log(double) noexcept __asm__("log");
__attribute__((__simd__("notinbranch"), __const__)) double gpflash_simd_pow(double, double) noexcept __asm__("pow");
__attribute__((__simd__("notinbranch"), __const__)) double gpflash_simd_sin(double) noexcept __asm__("sin");
__attribute__((__simd__("notinbranch"), __const__)) double gpflash_simd_cos(double) noexcept __asm__("cos");
}
#endif

namespace gpflash {
namespace detail {

// The five functions as GpFlash's vectorized loops call them.
#if defined(GPFLASH_HAVE_GLIBC_SIMD_MATH)
inline double exp_in_loop(const double x_val) { return gpflash_simd_exp(x_val); }
inline double log_in_loop(const double x_val) { return gpflash_simd_log(x_val); }
inline double pow_in_loop(const double x_val, const double exponent) { return gpflash_simd_pow(x_val, exponent); }
inline double sin_in_loop(const double x_val) { return gpflash_simd_sin(x_val); }
inline double cos_in_loop(const double x_val) { return gpflash_simd_cos(x_val); }
#else
inline double exp_in_loop(const double x_val) { return std::exp(x_val); }
inline double log_in_loop(const double x_val) { return std::log(x_val); }
inline double pow_in_loop(const double x_val, const double exponent) { return std::pow(x_val, exponent); }
inline double sin_in_loop(const double x_val) { return std::sin(x_val); }
inline double cos_in_loop(const double x_val) { return std::cos(x_val); }
#endif

}  // namespace detail
}  // namespace gpflash

// ── Postcondition checks ─────────────────────────────────────────────────────
// Wraps a check on an intermediate calculation to help debug if GPFLASH_DEBUG_CHECKS is defined.
// tst/CMakeLists.txt defines it for the test targets. Input validation is never wrapped: it always runs.
#if defined(GPFLASH_DEBUG_CHECKS)
#define GPFLASH_CHECK(expr) expr
#else
#define GPFLASH_CHECK(expr) ((void)0)
#endif

// ── restrict qualifier ──────────────────────────────────────────────────────
#if defined(__GNUC__) || defined(__clang__)
#define GPFLASH_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define GPFLASH_RESTRICT __restrict
#else
#define GPFLASH_RESTRICT
#endif

// ── printf-style format checking ────────────────────────────────────────────
// Has the compiler check a variadic function's arguments against its format string, as it does printf's.
#if defined(__GNUC__) || defined(__clang__)
#define GPFLASH_PRINTF_FORMAT(idx_format_arg, idx_first_variadic_arg) \
    __attribute__((format(printf, idx_format_arg, idx_first_variadic_arg)))
#else
#define GPFLASH_PRINTF_FORMAT(idx_format_arg, idx_first_variadic_arg)
#endif

// ── Stringize ────────────────────────────────────────────────────────────────
// Outside the compiler branch below, because Version.hpp's version string needs it on every compiler.
#define GPFLASH_STR_(x) #x
#define GPFLASH_STR(x) GPFLASH_STR_(x)

// ── OpenMP `simd` pragmas (GCC/Clang only) ──────────────────────────────────
#if defined(__GNUC__) || defined(__clang__)
#define GPFLASH_OMP_SIMD _Pragma("omp simd")
#define GPFLASH_OMP_SIMD_REDUCTION(...) _Pragma(GPFLASH_STR(omp simd reduction(__VA_ARGS__)))
#else
#define GPFLASH_OMP_SIMD
#define GPFLASH_OMP_SIMD_REDUCTION(...)
#endif

// ── Hot loops at the CPU's vector width (GCC, glibc, x86-64) ─────────────────
// A build for baseline x86-64, such as a manylinux wheel or one without -march, runs its loops two doubles wide. A
// function marked GPFLASH_SIMD_CLONES is compiled for x86-64, AVX2 and AVX-512, and the widest the CPU has is chosen
// once, at load time; with the vector math above, its exponentials widen too. Results may then differ in the last bits
// between CPUs. GPFLASH_NO_SIMD_CLONES keeps the one version. GCC 12 is the first to build these clones: GCC 7 refuses
// the x86-64-v3 and v4 names, and GCC 11 accepts them but finds no dispatcher.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12 && defined(__x86_64__) && defined(__GLIBC__) \
        && !defined(GPFLASH_NO_SIMD_CLONES)
#define GPFLASH_SIMD_CLONES __attribute__((target_clones("default", "arch=x86-64-v3", "arch=x86-64-v4")))
#else
#define GPFLASH_SIMD_CLONES
#endif

// ── OpenMP thread queries ───────────────────────────────────────────────────
// For sizing a per-thread buffer before a parallel region opens. Without -fopenmp there is one thread.
#if defined(_OPENMP)
#include <omp.h>
#define GPFLASH_OMP_MAX_THREADS() omp_get_max_threads()
#define GPFLASH_OMP_THREAD_NUM() omp_get_thread_num()
#else
#define GPFLASH_OMP_MAX_THREADS() 1
#define GPFLASH_OMP_THREAD_NUM() 0
#endif

// ══ Platform capabilities ═══════════════════════════════════════════════════
// Every platform probe lives here. Library headers elsewhere test the named capability, never the OS or compiler.
// Each can be forced with -D to opt an unprobed platform in.

// Some BLAS scale a transposed tall-narrow DGEMV super-linearly, so the single-query cross-covariance streams
// an inline SIMD dot instead. Only Accelerate has been found to need this. The CMake target sets it from the BLAS
// it found; without that, __APPLE__ stands in for Accelerate.
#if !defined(GPFLASH_BLAS_SKINNY_GEMV_IS_SLOW)
#if defined(__APPLE__)
#define GPFLASH_BLAS_SKINNY_GEMV_IS_SLOW 1
#else
#define GPFLASH_BLAS_SKINNY_GEMV_IS_SLOW 0
#endif
#endif

// Whether Accelerate's vForce is linked. Its exponential, cosine and sine of an array beat loops of std's, which Apple
// clang does not vectorize. It ships with Accelerate, so it follows the BLAS probe above.
#if !defined(GPFLASH_HAVE_VFORCE)
#define GPFLASH_HAVE_VFORCE GPFLASH_BLAS_SKINNY_GEMV_IS_SLOW
#endif

// Whether LAPACK's DTRTRI and DLAUUM are slow on a small block, so RecursiveInv.hpp ends its recursion in plain loops.
// Accelerate's, AOCL's and OpenBLAS's are.
#if !defined(GPFLASH_LAPACK_SMALL_INV_IS_SLOW)
#define GPFLASH_LAPACK_SMALL_INV_IS_SLOW 1
#endif

// Whether to use fewer threads than the caller allows where the work is small (ScopedThreadLimit). Accelerate chooses
// its own thread count, whatever OpenMP's is, and the limits are unmeasured there, so the caller's count stands.
#if !defined(GPFLASH_LIMIT_THREADS)
#if GPFLASH_BLAS_SKINNY_GEMV_IS_SLOW
#define GPFLASH_LIMIT_THREADS 0
#else
#define GPFLASH_LIMIT_THREADS 1
#endif
#endif

// Whether std::rename replaces an existing destination. Windows runtimes fail instead, MinGW's included.
#if !defined(GPFLASH_RENAME_REPLACES_EXISTING)
#if defined(_WIN32)
#define GPFLASH_RENAME_REPLACES_EXISTING 0
#else
#define GPFLASH_RENAME_REPLACES_EXISTING 1
#endif
#endif

// The reentrant gmtime: gmtime_s, with C11's arguments reversed, on Windows; POSIX gmtime_r elsewhere. MinGW counts
// as Windows: it declares gmtime_s always and gmtime_r only under _POSIX_C_SOURCE.
#if !defined(GPFLASH_HAVE_GMTIME_S)
#if defined(_WIN32)
#define GPFLASH_HAVE_GMTIME_S 1
#else
#define GPFLASH_HAVE_GMTIME_S 0
#endif
#endif

// When 1, the default, the posterior cache is compiled: GpPosterior::save_precompute, load_posterior and
// load_posterior_verified, which store a posterior in HDF5 through Armadillo (ARMA_USE_HDF5). 0 leaves them out and
// needs no HDF5; CMake's GPFLASH_USE_HDF5=OFF sets it.
#if !defined(GPFLASH_HAVE_POSTERIOR_CACHE)
#define GPFLASH_HAVE_POSTERIOR_CACHE 1
#endif

// When 1, a multistart fit spreads its independent optimizations over MPI processes. Off by default: turning it
// on requires the consumer to link MPI and to initialize it, at MPI_THREAD_FUNNELED or above (optimization/README.md).
#if !defined(GPFLASH_HAVE_MPI)
#define GPFLASH_HAVE_MPI 0
#endif
