/**
 * Platform.hpp -- portability shims and the OpenMP PERF_ tuning constants.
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

// ── Vector math (GCC, glibc, x86-64) ─────────────────────────────────────────
// glibc declares its SIMD exp, log, pow, sin and cos only under __FAST_MATH__; without them GCC cannot vectorize the
// kernel loops. Needs -fno-math-errno. The declarations are global, so they cover every call to these five functions
// in a file that includes a GpFlash header, the caller's own included. GPFLASH_NO_VECTOR_MATH keeps the scalar ones.
#include <algorithm>  // std::max, std::min
#include <cmath>
#include <cstddef>
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__GLIBC__) && !defined(__FAST_MATH__) \
        && !defined(GPFLASH_NO_VECTOR_MATH)
extern "C" {
__attribute__((__simd__("notinbranch"))) double exp(double) noexcept;
__attribute__((__simd__("notinbranch"))) double log(double) noexcept;
__attribute__((__simd__("notinbranch"))) double pow(double, double) noexcept;
__attribute__((__simd__("notinbranch"))) double sin(double) noexcept;
__attribute__((__simd__("notinbranch"))) double cos(double) noexcept;
}
#endif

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

// ── Performance constants ───────────────────────────────────────────────────
// Every PERF_ constant selects between paths computing the same quantity, so none changes the model or the
// fitted hyperparameters, though a change to one may round differently. Tuned for one machine and BLAS; starting
// points elsewhere.
namespace gpflash {
// Below this order of K, entering a parallel region costs more than splitting the loop saves. The order is n_train, or
// n_row for a gradient-enhanced model: the work follows K's entries, not its points.
constexpr int PERF_OMP_MIN_N_POINT = 256;
constexpr int PERF_OMP_COL_CHUNK = 16;       // kernel-matrix / MLL-gradient column loops
constexpr int PERF_OMP_POINT_COL_CHUNK = 4;  // the same, gradient-enhanced: a point column spans n_dim + 1 columns
constexpr int PERF_OMP_ROW_SUM_CHUNK = 64;   // absolute-row-sum reduction for the Gershgorin bound
// Below this many entries of a batch cross-covariance, its kernel loop runs on one thread.
constexpr int PERF_OMP_MIN_N_POST_ELEM = 32768;
// A gradient-enhanced batch uses one thread per this many cross-covariance entries, n_row by n_post.
constexpr std::ptrdiff_t PERF_OMP_POST_ENTRY_PER_THREAD = 16000;
// An MLL gradient column with fewer pairs per dimension than this loops over pairs outside and
// dimensions inside, where the inner loop is the longer one.
constexpr int PERF_GRAD_MIN_PAIR_PER_DIM = 4;

// A batch without the variance (PosteriorEval.hpp) uses one thread per PERF_OMP_POST_MEAN_WORK_PER_THREAD terms. A
// gradient-free query costs n_train (2 n_feature + PERF_POST_MEAN_KERN_PASS_TERMS) terms, 4 n_feature with the
// gradient; a gradient-enhanced one n_train (n_dim + 1 + PERF_POST_MEAN_KERN_PASS_TERMS).
constexpr int PERF_POST_MEAN_KERN_PASS_TERMS = 80;
constexpr std::ptrdiff_t PERF_OMP_POST_MEAN_WORK_PER_THREAD = 230000;
// Queries per block in that batch, so a block stays in cache; fewer if needed to give every thread a block.
constexpr int PERF_POST_MEAN_QUERY_BLOCK = 64;
// The most threads for a batch, whose threads each call the BLAS. An OpenBLAS built for 64 threads, as the Linux
// wheel's is, all but stops when more call it at once, and AOCL's slows down.
constexpr std::ptrdiff_t PERF_OMP_POST_N_THREAD_MAX = 64;
// A batch that forms (n_row, n_post) matrices, as one with the variance or of sample paths does, takes its queries in
// blocks that keep each near this many entries, 32 MB, but of at least the minimum queries, for BLAS-3 speed.
constexpr std::ptrdiff_t PERF_POST_VAR_BLOCK_N_ELEM = std::ptrdiff_t(1) << 22;
constexpr int PERF_POST_VAR_QUERY_BLOCK_MIN = 256;
// Below these sizes, Accelerate's DGEMV and DGEMM are several times slower than a plain loop, so under
// GPFLASH_BLAS_SKINNY_GEMV_IS_SLOW the tall products in InnerProducts.hpp take the loop. Measured on an M-series core.
constexpr std::ptrdiff_t PERF_ACCELERATE_GEMV_MIN_N_ROW = 1024;
constexpr std::ptrdiff_t PERF_ACCELERATE_GEMV_MAX_N_ELEM = 20000;
constexpr std::ptrdiff_t PERF_ACCELERATE_GEMV_TRANSPOSE_MIN_N_ELEM = 80000;
constexpr std::ptrdiff_t PERF_ACCELERATE_GEMM_MIN_N_RHS = 16;
// Entries per chunk, on the stack, in the Matern kernels' loops (KernelRadial::apply_in_exp_chunks): small enough for
// the stack, long enough to amortize each fill_exp call.
constexpr std::ptrdiff_t PERF_EXP_CHUNK_LEN = 256;

// Threads for a batch: one per n_work_per_thread units of work, at least one, and at most one per query and
// PERF_OMP_POST_N_THREAD_MAX.
inline int calc_n_thread_post_batch(
        const std::ptrdiff_t n_work_per_post, const std::ptrdiff_t n_post, const std::ptrdiff_t n_work_per_thread) {
    const std::ptrdiff_t n_thread_max =
            std::min({static_cast<std::ptrdiff_t>(GPFLASH_OMP_MAX_THREADS()), n_post, PERF_OMP_POST_N_THREAD_MAX});
    const std::ptrdiff_t n_thread = std::min(n_work_per_post * n_post / n_work_per_thread, n_thread_max);
    return static_cast<int>(std::max<std::ptrdiff_t>(n_thread, 1));
}
}  // namespace gpflash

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

// Whether Accelerate's vForce is linked. Its vvexp beats a loop of std::exp, which Apple clang does not vectorize. It
// ships with Accelerate, so it follows the BLAS probe above.
#if !defined(GPFLASH_HAVE_VFORCE)
#define GPFLASH_HAVE_VFORCE GPFLASH_BLAS_SKINNY_GEMV_IS_SLOW
#endif

// Whether LAPACK's DTRTRI and DLAUUM are slow on a small block, so RecursiveInv.hpp ends its recursion in plain loops.
// AOCL's and OpenBLAS's are. Accelerate keeps LAPACK, with which its block size was tuned; the loops are unmeasured
// there.
#if !defined(GPFLASH_LAPACK_SMALL_INV_IS_SLOW)
#if GPFLASH_BLAS_SKINNY_GEMV_IS_SLOW
#define GPFLASH_LAPACK_SMALL_INV_IS_SLOW 0
#else
#define GPFLASH_LAPACK_SMALL_INV_IS_SLOW 1
#endif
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

// ── Thread limit ─────────────────────────────────────────────────────────────
// Every BLAS call and parallel region waits for all its threads, so on a machine with many cores a small model runs
// slower on all of them than on a few. Measured with AOCL and OpenBLAS on two 96-core AMD EPYC 9655.
namespace gpflash {
// Doubles in 128 bytes, the largest cache line of the CPUs GpFlash runs on. Arrays that different threads write are a
// multiple of this apart, so no two threads write one line.
constexpr std::ptrdiff_t PERF_CACHE_LINE_N_ELEM = 16;

// n_elem rounded up to whole cache lines, plus one, since the array itself need not start on one.
inline std::ptrdiff_t calc_n_elem_unshared(const std::ptrdiff_t n_elem) {
    return ((n_elem + PERF_CACHE_LINE_N_ELEM - 1) / PERF_CACHE_LINE_N_ELEM + 1) * PERF_CACHE_LINE_N_ELEM;
}

// Up to PERF_OMP_N_THREAD_FEW threads, which can share a cache, a thread is worth starting for less work than beyond.
constexpr std::ptrdiff_t PERF_OMP_N_THREAD_FEW = 8;
// Past PERF_OMP_N_THREAD_LARGE, threads reach across more of the machine, and each needs twice the work.
constexpr std::ptrdiff_t PERF_OMP_N_THREAD_LARGE = 32;
// Training and the posterior build use one thread per this many rows of the kernel matrix. The smaller number holds
// where the caller allows only few threads: where it allows more, they are often far apart, unless the caller binds
// them.
constexpr std::ptrdiff_t PERF_OMP_N_ROW_PER_THREAD = 128;
constexpr std::ptrdiff_t PERF_OMP_N_ROW_PER_THREAD_FEW = 64;
// A query that forms the cross-covariance uses one thread per this many of its entries, n_row by n_post: the smaller
// number up to PERF_OMP_N_THREAD_FEW threads.
constexpr std::ptrdiff_t PERF_OMP_POST_VAR_ENTRY_PER_THREAD = 65536;
constexpr std::ptrdiff_t PERF_OMP_POST_VAR_ENTRY_PER_THREAD_FEW = 4096;

// The threads n_work units of work can use, at least one.
inline std::ptrdiff_t calc_n_thread_for_work(const std::ptrdiff_t n_work, const std::ptrdiff_t n_work_per_thread) {
    const std::ptrdiff_t n_thread = std::max<std::ptrdiff_t>(1, n_work / n_work_per_thread);
    // A copy, as std::max takes a reference, which a C++14 constexpr constant has no definition for.
    const std::ptrdiff_t n_thread_large = PERF_OMP_N_THREAD_LARGE;
    return n_thread <= n_thread_large ? n_thread : std::max(n_thread_large, n_thread / 2);
}

// For training and the posterior build on a kernel matrix of order n_row, where the caller allows n_thread_caller.
inline std::ptrdiff_t calc_n_thread_train(
        const std::ptrdiff_t n_row, const std::ptrdiff_t n_thread_caller = GPFLASH_OMP_MAX_THREADS()) {
    return calc_n_thread_for_work(
            n_row,
            n_thread_caller <= PERF_OMP_N_THREAD_FEW ? PERF_OMP_N_ROW_PER_THREAD_FEW : PERF_OMP_N_ROW_PER_THREAD);
}

// For a query that forms n_entry entries of the cross-covariance.
inline std::ptrdiff_t calc_n_thread_post_var(const std::ptrdiff_t n_entry) {
    const std::ptrdiff_t n_thread_few = std::min<std::ptrdiff_t>(
            calc_n_thread_for_work(n_entry, PERF_OMP_POST_VAR_ENTRY_PER_THREAD_FEW),
            std::ptrdiff_t(PERF_OMP_N_THREAD_FEW));
    return std::max(n_thread_few, calc_n_thread_for_work(n_entry, PERF_OMP_POST_VAR_ENTRY_PER_THREAD));
}

// While it lives, limits the calling thread's OpenMP thread count to n_thread_max, for GpFlash's parallel regions and
// for a BLAS that follows OpenMP's count, then restores the caller's. It never raises the count. Two computations that
// must round alike need the same limit, as a BLAS may round differently at another thread count.
class ScopedThreadLimit {
   public:
    explicit ScopedThreadLimit(const std::ptrdiff_t n_thread_max) {
#if defined(_OPENMP) && GPFLASH_LIMIT_THREADS
        // Inside a caller's parallel region the count is left alone: some runtimes refuse a change there.
        if (omp_in_parallel()) return;
        const int n_thread_caller = omp_get_max_threads();
        if (n_thread_max >= n_thread_caller) return;
        n_thread_restore_ = n_thread_caller;
        omp_set_num_threads(static_cast<int>(n_thread_max));
#else
        (void)n_thread_max;
#endif
    }
    ~ScopedThreadLimit() {
#if defined(_OPENMP) && GPFLASH_LIMIT_THREADS
        if (n_thread_restore_ > 0) omp_set_num_threads(n_thread_restore_);
#endif
    }
    ScopedThreadLimit(const ScopedThreadLimit&) = delete;
    ScopedThreadLimit& operator=(const ScopedThreadLimit&) = delete;

#if defined(_OPENMP) && GPFLASH_LIMIT_THREADS
   private:
    int n_thread_restore_ = 0;  // 0: nothing to restore
#endif
};
}  // namespace gpflash
