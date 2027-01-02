/**
 * PerformanceConstantsDefault.hpp -- every number GpFlash's speed is tuned with, and the values it ships.
 *
 * Each selects between paths that compute the same quantity, so none changes the model or the fitted hyperparameters,
 * though a change to one may round differently. All are at least 1. The thread counts and the inverse's block size were
 * measured on two 96-core AMD EPYC 9655 with AOCL and OpenBLAS, the others on an Apple M-series with Accelerate:
 * starting points elsewhere. To use others, copy this file, edit the copy and name it in
 * GPFLASH_PERFORMANCE_CONSTANTS_HEADER (PerformanceConstants.hpp).
 */
#pragma once

#include <cstddef>  // std::ptrdiff_t

#include "gpflash/core/Platform.hpp"  // GPFLASH_LAPACK_SMALL_INV_IS_SLOW

namespace gpflash {

// ── Threads for a computation ────────────────────────────────────────────────
// Every BLAS call and parallel region waits for all its threads, so on a machine with many cores a small model runs
// slower on all of them than on a few. ThreadLimit.hpp turns these into a thread count.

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

// The most threads that each call the BLAS, as those of a posterior batch and of the MLL gradient do. An OpenBLAS built
// for 64 threads, as the Linux wheel's is, all but stops when more call it at once, and AOCL's slows down.
constexpr std::ptrdiff_t PERF_OMP_N_THREAD_CALLING_BLAS_MAX = 64;

// ── Fits: the kernel matrix and the MLL gradient ─────────────────────────────

// Below this order of K, entering a parallel region costs more than splitting the loop saves. The order is n_train, or
// n_row for a gradient-enhanced model: the work follows K's entries, not its points.
constexpr int PERF_OMP_MIN_N_POINT = 256;
constexpr int PERF_OMP_COL_CHUNK = 16;       // kernel-matrix / MLL-gradient column loops
constexpr int PERF_OMP_POINT_COL_CHUNK = 4;  // the same, gradient-enhanced, over point columns up to n_der + 1 wide
constexpr int PERF_OMP_ROW_SUM_CHUNK = 64;   // absolute-row-sum reduction for the Gershgorin bound
// An MLL gradient column with fewer pairs per dimension than this loops over pairs outside and
// dimensions inside, where the inner loop is the longer one.
constexpr int PERF_GRAD_MIN_PAIR_PER_DIM = 4;
// Columns per matrix product of the gradients that sum over pairs of points with the BLAS, for hp_gamma of a radial
// kernel (KernelMatrixGrad.hpp) and for the metric (MllMetricGrad.hpp).
constexpr int PERF_GRAD_COL_BLOCK = 64;
// From this many inputs, a radial kernel's hp_gamma gradient takes those products rather than a loop over the pairs.
constexpr int PERF_GRAD_BLAS_MIN_N_DIM = 10;
// The most chunks of point columns with gradients in the metric's derivative, each of which takes n_dim by n_train of
// memory.
constexpr int PERF_METRIC_GRAD_N_CHUNK_MAX = 64;
// The recursion's block size in the inverse of Sigma (RecursiveInv.hpp), for the base case the platform takes.
#if GPFLASH_LAPACK_SMALL_INV_IS_SLOW
constexpr int PERF_RECURSIVE_INV_BLOCK_SIZE = 32;
#else
constexpr int PERF_RECURSIVE_INV_BLOCK_SIZE = 128;
#endif

// ── Posterior queries ────────────────────────────────────────────────────────

// Below this many entries of a batch cross-covariance, its kernel loop runs on one thread.
constexpr int PERF_OMP_MIN_N_POST_ELEM = 32768;
// A gradient-enhanced batch uses one thread per this many cross-covariance entries, n_row by n_post.
constexpr std::ptrdiff_t PERF_OMP_POST_ENTRY_PER_THREAD = 16000;
// A batch without the variance (PosteriorEval.hpp) uses one thread per PERF_OMP_POST_MEAN_WORK_PER_THREAD terms.
// A query costs n_train (2 n_feature + PERF_POST_MEAN_KERN_PASS_TERMS) terms, with 4 n_feature where it asks for
// the gradient (make_mean_post_blocks).
constexpr int PERF_POST_MEAN_KERN_PASS_TERMS = 80;
constexpr std::ptrdiff_t PERF_OMP_POST_MEAN_WORK_PER_THREAD = 230000;
// Queries per block in that batch, so a block stays in cache; fewer if needed to give every thread a block.
constexpr int PERF_POST_MEAN_QUERY_BLOCK = 64;
// A batch that forms (n_row, n_post) matrices, as one with the variance or of sample paths does, takes its queries in
// blocks that keep each near this many entries, 32 MB, but of at least the minimum queries, for BLAS-3 speed.
constexpr std::ptrdiff_t PERF_POST_VAR_BLOCK_N_ELEM = std::ptrdiff_t(1) << 22;
constexpr int PERF_POST_VAR_QUERY_BLOCK_MIN = 256;
// Leave-one-out: the rows per chunk of its sum of squares, which keeps a chunk of the result in the first-level cache,
// and the largest order of a point's block of Sigma^-1 formed an entry at a time.
constexpr std::size_t PERF_LOO_ROW_CHUNK = 128;
constexpr std::size_t PERF_LOO_BLK_ENTRY_MAX = 5;

// ── Loops and memory ─────────────────────────────────────────────────────────

// Entries per chunk, on the stack, in the stationary kernels' loops (kernels/ProfileLoops.hpp): small enough for
// the stack, long enough to amortize each fill_exp call.
constexpr std::ptrdiff_t PERF_EXP_CHUNK_LEN = 256;
// Doubles in 128 bytes, the largest cache line of the CPUs GpFlash runs on. Arrays that different threads write are a
// multiple of this apart, so no two threads write one line.
constexpr std::ptrdiff_t PERF_CACHE_LINE_N_ELEM = 16;
// Below these sizes, Accelerate's DGEMV and DGEMM are several times slower than a plain loop, so under
// GPFLASH_BLAS_SKINNY_GEMV_IS_SLOW the tall products in InnerProducts.hpp take the loop. Measured on an M-series core.
constexpr std::ptrdiff_t PERF_ACCELERATE_GEMV_MIN_N_ROW = 1024;
constexpr std::ptrdiff_t PERF_ACCELERATE_GEMV_MAX_N_ELEM = 20000;
constexpr std::ptrdiff_t PERF_ACCELERATE_GEMV_TRANSPOSE_MIN_N_ELEM = 80000;
constexpr std::ptrdiff_t PERF_ACCELERATE_GEMM_MIN_N_RHS = 16;

}  // namespace gpflash
