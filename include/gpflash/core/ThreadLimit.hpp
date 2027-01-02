/**
 * ThreadLimit.hpp -- how many threads a computation uses, from its size and the constants of PerformanceConstants.hpp,
 * and the scope that limits OpenMP to that many.
 */
#pragma once

#include <algorithm>  // std::max, std::min
#include <cstddef>    // std::ptrdiff_t

#include "gpflash/core/PerformanceConstants.hpp"  // PERF_OMP_*, PERF_CACHE_LINE_N_ELEM
#include "gpflash/core/Platform.hpp"              // GPFLASH_OMP_MAX_THREADS, GPFLASH_LIMIT_THREADS

namespace gpflash {

// Threads for a parallel region whose threads each call the BLAS.
inline int calc_n_thread_calling_blas() {
    return static_cast<int>(std::min(
            static_cast<std::ptrdiff_t>(GPFLASH_OMP_MAX_THREADS()),
            std::ptrdiff_t(PERF_OMP_N_THREAD_CALLING_BLAS_MAX)));
}

// Threads for a batch: one per n_work_per_thread units of work, at least one, and at most one per query and
// PERF_OMP_N_THREAD_CALLING_BLAS_MAX.
inline int calc_n_thread_post_batch(
        const std::ptrdiff_t n_work_per_post, const std::ptrdiff_t n_post, const std::ptrdiff_t n_work_per_thread) {
    const std::ptrdiff_t n_thread_max = std::min<std::ptrdiff_t>(calc_n_thread_calling_blas(), n_post);
    const std::ptrdiff_t n_thread = std::min(n_work_per_post * n_post / n_work_per_thread, n_thread_max);
    return static_cast<int>(std::max<std::ptrdiff_t>(n_thread, 1));
}

// n_elem rounded up to whole cache lines, plus one, since the array itself need not start on one.
inline std::ptrdiff_t calc_n_elem_unshared(const std::ptrdiff_t n_elem) {
    return ((n_elem + PERF_CACHE_LINE_N_ELEM - 1) / PERF_CACHE_LINE_N_ELEM + 1) * PERF_CACHE_LINE_N_ELEM;
}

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
