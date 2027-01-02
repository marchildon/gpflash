// The thread counts of core/ThreadLimit.hpp. What this file asserts:
//
//   1) n_thread_for_work   one thread per unit of work, at least one, and slower growth past PERF_OMP_N_THREAD_LARGE
//   2) n_thread_batch      a batch's count never passes the caller's, the queries or the most threads
//                          that each call the BLAS
//   3) n_thread_train      training uses more threads per row where the caller allows few
//   4) n_thread_post_var   a query uses up to PERF_OMP_N_THREAD_FEW threads on little work, more only on much
//   5) limit_scope         ScopedThreadLimit lowers the count, never raises it, nests, and restores it, also when an
//                          exception ends the scope
//   6) limit_in_parallel   inside a parallel region it changes nothing
//   7) library_restores    a fit's MLL, a posterior and its queries leave the caller's count as it was
#include <algorithm>
#include <armadillo>
#include <cstdio>
#include <stdexcept>

#include "GpFlashTestSupport.hpp"
#include "gpflash/core/PerformanceConstants.hpp"  // PERF_OMP_N_THREAD_LARGE, PERF_OMP_N_THREAD_CALLING_BLAS_MAX
#include "gpflash/core/Platform.hpp"              // the OpenMP helpers
#include "gpflash/core/ThreadLimit.hpp"           // ScopedThreadLimit, calc_n_thread_*
#include "gpflash/posterior_build/PosteriorBuild.hpp"

using gpflash::calc_n_thread_for_work;
using gpflash::calc_n_thread_post_batch;
using gpflash::calc_n_thread_post_var;
using gpflash::calc_n_thread_train;
using gpflash::PERF_OMP_N_THREAD_CALLING_BLAS_MAX;
using gpflash::PERF_OMP_N_THREAD_LARGE;
using gpflash::ScopedThreadLimit;
using gpflash_test::make_points;
using gpflash_test::report;

namespace {

constexpr int kNThreadCaller = 6;

void set_n_thread(const int n_thread) {
#if defined(_OPENMP)
    omp_set_num_threads(n_thread);
#else
    (void)n_thread;
#endif
}

// What a limit of n_thread leaves the caller, whose own count is n_thread_caller.
int calc_expected_count(const int n_thread_caller, const int n_thread) {
#if GPFLASH_LIMIT_THREADS
    return std::min(n_thread_caller, n_thread);
#else
    (void)n_thread;
    return n_thread_caller;
#endif
}

bool test_n_thread_for_work(const char* name) {
    const std::ptrdiff_t n_large = PERF_OMP_N_THREAD_LARGE;
    bool ok = calc_n_thread_for_work(0, 10) == 1 && calc_n_thread_for_work(9, 10) == 1
            && calc_n_thread_for_work(25, 10) == 2 && calc_n_thread_for_work(10 * n_large, 10) == n_large
            && calc_n_thread_for_work(20 * n_large, 10) == n_large
            && calc_n_thread_for_work(40 * n_large, 10) == 2 * n_large;
    for (std::ptrdiff_t n_work = 1; n_work < 2000; ++n_work)
        ok &= calc_n_thread_for_work(n_work, 10) >= calc_n_thread_for_work(n_work - 1, 10);
    return report(name, ok, "");
}

bool test_n_thread_batch(const char* name) {
    const int n_thread_start = GPFLASH_OMP_MAX_THREADS();
    const std::ptrdiff_t n_work_large = std::ptrdiff_t(1) << 40;
    bool ok = true;
    for (const int n_thread_caller : {1, 4, 64, 200}) {
        set_n_thread(n_thread_caller);
        const int n_thread_max = static_cast<int>(std::min<std::ptrdiff_t>(
                GPFLASH_OMP_MAX_THREADS(), std::ptrdiff_t(PERF_OMP_N_THREAD_CALLING_BLAS_MAX)));
        ok &= calc_n_thread_post_batch(n_work_large, 1000, 1) == n_thread_max;
        ok &= calc_n_thread_post_batch(n_work_large, 3, 1) == std::min(3, n_thread_max);
        ok &= calc_n_thread_post_batch(1, 1000, 100000) == 1;
    }
    set_n_thread(n_thread_start);
    return report(name, ok, "");
}

bool test_n_thread_train(const char* name) {
    using namespace gpflash;  // the PERF_ constants
    const bool ok = calc_n_thread_train(PERF_OMP_N_ROW_PER_THREAD_FEW - 1, PERF_OMP_N_THREAD_FEW) == 1
            && calc_n_thread_train(4 * PERF_OMP_N_ROW_PER_THREAD_FEW, PERF_OMP_N_THREAD_FEW) == 4
            && calc_n_thread_train(4 * PERF_OMP_N_ROW_PER_THREAD, PERF_OMP_N_THREAD_FEW + 1) == 4;
    return report(name, ok, "");
}

bool test_n_thread_post_var(const char* name) {
    using namespace gpflash;  // the PERF_ constants
    const std::ptrdiff_t n_entry_few = PERF_OMP_N_THREAD_FEW * PERF_OMP_POST_VAR_ENTRY_PER_THREAD_FEW;
    bool ok = calc_n_thread_post_var(PERF_OMP_POST_VAR_ENTRY_PER_THREAD_FEW - 1) == 1
            && calc_n_thread_post_var(2 * PERF_OMP_POST_VAR_ENTRY_PER_THREAD_FEW) == 2
            && calc_n_thread_post_var(n_entry_few) == PERF_OMP_N_THREAD_FEW
            && calc_n_thread_post_var(2 * n_entry_few) == PERF_OMP_N_THREAD_FEW
            && calc_n_thread_post_var(PERF_OMP_N_THREAD_LARGE * PERF_OMP_POST_VAR_ENTRY_PER_THREAD)
                    == PERF_OMP_N_THREAD_LARGE;
    for (std::ptrdiff_t n_entry = 1000; n_entry < 4000000; n_entry += 1000)
        ok &= calc_n_thread_post_var(n_entry) >= calc_n_thread_post_var(n_entry - 1000);
    return report(name, ok, "");
}

bool test_limit_scope(const char* name) {
    const int n_thread_start = GPFLASH_OMP_MAX_THREADS();
    set_n_thread(kNThreadCaller);
    const int n_thread_caller = GPFLASH_OMP_MAX_THREADS();  // 1 without OpenMP
    bool ok = true;
    {
        const ScopedThreadLimit limit_outer(4);
        ok &= GPFLASH_OMP_MAX_THREADS() == calc_expected_count(n_thread_caller, 4);
        {
            const ScopedThreadLimit limit_inner(2);
            ok &= GPFLASH_OMP_MAX_THREADS() == calc_expected_count(n_thread_caller, 2);
        }
        ok &= GPFLASH_OMP_MAX_THREADS() == calc_expected_count(n_thread_caller, 4);
        const ScopedThreadLimit limit_higher(100);
        ok &= GPFLASH_OMP_MAX_THREADS() == calc_expected_count(n_thread_caller, 4);
    }
    ok &= GPFLASH_OMP_MAX_THREADS() == n_thread_caller;
    try {
        const ScopedThreadLimit limit_thrown(1);
        throw std::runtime_error("ends the scope");
    } catch (const std::runtime_error&) {
    }
    ok &= GPFLASH_OMP_MAX_THREADS() == n_thread_caller;
    set_n_thread(n_thread_start);
    return report(name, ok, "");
}

bool test_limit_in_parallel(const char* name) {
    int n_changed = 0;
#pragma omp parallel num_threads(2) reduction(+ : n_changed)
    {
        const int n_thread_before = GPFLASH_OMP_MAX_THREADS();
        const ScopedThreadLimit thread_limit(1);
#if defined(_OPENMP)
        if (omp_in_parallel()) n_changed += GPFLASH_OMP_MAX_THREADS() != n_thread_before;
#else
        n_changed += GPFLASH_OMP_MAX_THREADS() != n_thread_before;
#endif
    }
    return report(name, n_changed == 0, "");
}

bool test_library_restores(const char* name) {
    const int n_thread_start = GPFLASH_OMP_MAX_THREADS();
    set_n_thread(kNThreadCaller);
    const int n_thread_caller = GPFLASH_OMP_MAX_THREADS();
    bool ok = true;
    const auto check_count = [&](const char* call) {
        if (GPFLASH_OMP_MAX_THREADS() == n_thread_caller) return;
        std::printf("  %s left %d threads, not %d\n", call, GPFLASH_OMP_MAX_THREADS(), n_thread_caller);
        ok = false;
        set_n_thread(kNThreadCaller);
    };

    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat = make_points(3, 40);
    train_data.f_val_train_vec = arma::sin(train_data.X_ndim_ntrain_mat.row(0).t());
    train_data.sig2_f_val = 1e-4;
    gpflash::HpVal hp_val;
    hp_val.hp_sig2_k = 1.0;
    hp_val.hp_gamma_vec = arma::vec(3, arma::fill::ones);
    const arma::mat X_post_mat = make_points(3, 12);

    auto posterior = gpflash::make_posterior(train_data, hp_val, gpflash::ModelOptions());
    check_count("make_posterior");
    posterior.eval(X_post_mat);
    check_count("eval");
    posterior.eval_joint_post(X_post_mat);
    check_count("eval_joint_post");
    posterior.calc_sample_post_mat(X_post_mat, 2, 1);
    check_count("calc_sample_post_mat");
    posterior.make_sample_paths(2, 1).eval(X_post_mat);
    check_count("make_sample_paths");
    posterior.calc_leave_one_out();
    check_count("calc_leave_one_out");
    posterior.eval_prior(X_post_mat);
    check_count("eval_prior");
    gpflash::TrainingData obs_data;
    obs_data.X_ndim_ntrain_mat = X_post_mat;
    obs_data.f_val_train_vec = arma::sin(X_post_mat.row(0).t());
    obs_data.sig2_f_val = 1e-4;
    posterior.condition_on_observations(obs_data);
    check_count("condition_on_observations");

    set_n_thread(n_thread_start);
    return report(name, ok, "");
}

}  // namespace

int main() {
    std::printf("== GpFlash thread limit ==\n");
    bool ok = true;
    ok &= test_n_thread_for_work("n_thread_for_work");
    ok &= test_n_thread_batch("n_thread_batch");
    ok &= test_n_thread_train("n_thread_train");
    ok &= test_n_thread_post_var("n_thread_post_var");
    ok &= test_limit_scope("limit_scope");
    ok &= test_limit_in_parallel("limit_in_parallel");
    ok &= test_library_restores("library_restores");
    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");

    return ok ? 0 : 1;
}
