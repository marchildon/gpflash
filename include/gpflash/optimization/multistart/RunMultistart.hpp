/**
 * RunMultistart.hpp -- keep-best multistart over the log hyperparameters. Restarts come from a Latin-hypercube
 * design over the sampling box; each local solve goes through run_local_optz() in OptimizerNlopt.hpp.
 *
 * A start that raises a numerical failure, in its MLL or in the backend, is recorded as Failed at +inf, not
 * rethrown; only every start failing ends the fit. Any other exception is a bug and propagates.
 */
#pragma once

#include <algorithm>  // std::max, std::min
#include <armadillo>  // arma::mat
#include <cstddef>    // std::size_t
#include <exception>  // std::exception_ptr
#include <limits>     // std::numeric_limits, for a failed start's +inf
#include <random>     // std::mt19937_64
#include <string>     // std::to_string
#include <vector>     // the optimizations this process runs

#include "gpflash/core/Errors.hpp"                               // ErrorNumericalFailure, ErrorPeerFailure
#include "gpflash/core/ParallelContext.hpp"                      // ParallelContext, the processes a fit is spread over
#include "gpflash/core/Platform.hpp"                             // GPFLASH_CHECK
#include "gpflash/optimization/local_optz/LocalOptzResult.hpp"   // ObjectiveFun, LocalOptzResult, OptzStopReason
#include "gpflash/optimization/local_optz/OptimizerNlopt.hpp"    // run_local_optz (the optimizer backend)
#include "gpflash/optimization/multistart/LatinHypercube.hpp"    // calc_latin_hypercube_unit_cube_mat
#include "gpflash/optimization/multistart/MultistartResult.hpp"  // StartField, fill_all_ind_optz_inplace
#include "gpflash/optimization/search_space/HpOptzLayout.hpp"    // HpOptzLayout
#include "gpflash/optimization/search_space/OptzOptions.hpp"     // OptzOptions
#include "gpflash/optimization/search_space/OptzRegion.hpp"      // OptzRegion

namespace gpflash {
namespace detail {

// ── Splitting the independent optimizations over processes ───────────────────

// Two counts, which are not the same: how many processes the fit is spread over, which is the context's, and how
// many of them optimize, which is this one. max_parallel_ind_optz caps the workers only: every process still reaches
// every collective, the ones past the cap with zeros to contribute, and holds its own (n_row, n_row) buffer.
inline int calc_n_optz_process(
        const OptzOptions& optz_opts, const ParallelContext& parallel_context, const int n_ind_optz) {
    return std::min(std::min(parallel_context.n_process(), optz_opts.max_parallel_ind_optz), n_ind_optz);
}

// The optimizations this process runs, round-robin: optimization i belongs to process i % n_optz_process, and a
// process beyond the cap runs none. A serial context runs them all.
inline std::vector<int> calc_ind_optz_idx_vec(
        const ParallelContext& parallel_context, const int n_optz_process, const int n_ind_optz) {
    const int i_process = parallel_context.i_process();
    std::vector<int> ind_optz_idx_vec;
    if (i_process >= n_optz_process) return ind_optz_idx_vec;
    for (int i_ind_optz = i_process; i_ind_optz < n_ind_optz; i_ind_optz += n_optz_process)
        ind_optz_idx_vec.push_back(i_ind_optz);

    return ind_optz_idx_vec;
}

// How many of this process's optimizations run at once: OptzOptions::n_ind_optz_at_once, but no more than it has, nor
// than the threads it may use. 1 inside a caller's parallel region, whose threads are taken.
inline int calc_n_ind_optz_at_once(const OptzOptions& optz_opts, const ParallelContext& parallel_context) {
#if defined(_OPENMP)
    if (omp_in_parallel()) return 1;
    const int n_optz_process = calc_n_optz_process(optz_opts, parallel_context, optz_opts.n_ind_optz);
    const int n_ind_optz_local =
            static_cast<int>(calc_ind_optz_idx_vec(parallel_context, n_optz_process, optz_opts.n_ind_optz).size());
    return std::max(1, std::min({optz_opts.n_ind_optz_at_once, n_ind_optz_local, omp_get_max_threads()}));
#else
    (void)optz_opts;
    (void)parallel_context;
    return 1;
#endif
}

// ── Leaving the fit the same way on every process ────────────────────────────

// What a process carries out of a stage of the fit, worst last: the agreement below takes the maximum, so a defect
// on one process outranks a clean finish on another. SetupFailed is the one error the stage before the search
// carries.
enum class FitErrorKind : int { None = 0, AllStartsFailed = 1, Defect = 2, SetupFailed = 3 };

// The text of an exception already caught and held. Only call this on a non-null pointer.
inline std::string to_error_message(const std::exception_ptr& error_ptr) {
    try {
        std::rethrow_exception(error_ptr);
    } catch (const std::exception& caught) {
        return caught.what();
    } catch (...) {
        return "an exception not derived from std::exception";
    }
}

// Agree on the error state across every process the fit is spread over, and give them all the message the
// lowest-numbered process holding that state reported. Without it a defect is asymmetric: the process whose start
// raised would throw while its peers returned, leaving the application split and its next collective deadlocked.
// Returns the number of the process whose message was adopted, or -1 when the agreed state is None.
inline int agree_fit_error_inplace(
        FitErrorKind& fit_error_kind_inout,
        std::string& fit_error_message_inout,
        const ParallelContext& parallel_context) {
    const int local_kind = static_cast<int>(fit_error_kind_inout);
    const int agreed_kind = parallel_context.calc_max(local_kind);
    fit_error_kind_inout = static_cast<FitErrorKind>(agreed_kind);
    if (agreed_kind == static_cast<int>(FitErrorKind::None)) return -1;

    // A process without the agreed state offers the process count, so the minimum is the lowest-numbered one that
    // does have it.
    const int local_root = (local_kind == agreed_kind) ? parallel_context.i_process() : parallel_context.n_process();
    const int i_root_process = parallel_context.calc_min(local_root);
    parallel_context.broadcast_inplace(fit_error_message_inout, i_root_process);

    return i_root_process;
}

// ── One independent optimization ─────────────────────────────────────────────

// The region's start for optimization 0; otherwise its row of the unit-cube design mapped onto the sampling box.
inline arma::vec calc_ln_hp_init_vec(
        const int i_ind_optz, const arma::mat& unit_cube_mat, const OptzRegion& optz_region, const int n_hp_optz) {
    arma::vec ln_hp_init_vec = optz_region.start_vec;
    if (i_ind_optz == 0) return ln_hp_init_vec;

    // The sampling corners are finite even for an unconstrained fit.
    for (int i_hp_optz = 0; i_hp_optz < n_hp_optz; ++i_hp_optz) {
        const double sample_lb = optz_region.sample_lb_vec(i_hp_optz);
        const double sample_ub = optz_region.sample_ub_vec(i_hp_optz);
        ln_hp_init_vec(i_hp_optz) = sample_lb + unit_cube_mat(i_ind_optz - 1, i_hp_optz) * (sample_ub - sample_lb);
    }

    return ln_hp_init_vec;
}

// The best start candidate for the one optimization (OptzOptions::n_sampled_start_candidate): the lowest objective,
// without its gradient, over the region's start, the default start where that differs, and the sampled candidates. A
// candidate that fails numerically is passed over; if all fail, the region's start. n_start_candidate_eval_out counts
// them.
inline arma::vec select_best_start_candidate_vec(
        const OptzRegion& optz_region,
        const ObjectiveFun& objective_fun,
        const OptzOptions& optz_opts,
        const int n_hp_optz,
        int& n_start_candidate_eval_out) {
    std::vector<arma::vec> candidate_vecs = {optz_region.start_vec};
    if (arma::any(optz_region.default_start_vec != optz_region.start_vec))
        candidate_vecs.push_back(optz_region.default_start_vec);
    std::mt19937_64 rng(optz_opts.hypercube_sampling_seed);
    const arma::mat unit_cube_mat =
            calc_latin_hypercube_unit_cube_mat(optz_opts.n_sampled_start_candidate, n_hp_optz, rng);
    for (int i_sample = 0; i_sample < optz_opts.n_sampled_start_candidate; ++i_sample)
        candidate_vecs.push_back(calc_ln_hp_init_vec(i_sample + 1, unit_cube_mat, optz_region, n_hp_optz));

    arma::vec best_vec = optz_region.start_vec;
    double best_objective_val = std::numeric_limits<double>::infinity();
    n_start_candidate_eval_out = 0;
    for (const arma::vec& candidate_vec : candidate_vecs) {
        ++n_start_candidate_eval_out;
        try {
            const double objective_val = objective_fun(candidate_vec, nullptr);
            if (objective_val < best_objective_val) {
                best_objective_val = objective_val;
                best_vec = candidate_vec;
            }
        } catch (const ErrorNumericalFailure&) {
        }
    }

    return best_vec;
}

// One independent optimization: what the backend returned, plus what the driver knows around it.
struct IndOptzOutcome {
    arma::vec ln_hp_init_vec;           // where it started
    LocalOptzResult local_optz_result;  // Failed at +inf if the start raised
    int n_mll_eval = 0;                 // value-only MLL evaluations; the backend reports only the total
    int n_mll_grad_eval = 0;            // MLL evaluations that also formed the MLL gradient
};

// One local solve, its objective wrapped to count the MLL evaluations.
//
// The outcome is filled through a reference rather than returned, so a solve that raises still leaves its
// evaluation counts behind: what a failing start spent is what a report needs.
inline void run_ind_optz_inplace(
        const arma::vec& ln_hp_init_vec,
        const OptzRegion& optz_region,
        const ObjectiveFun& objective_fun,
        const OptzOptions& optz_opts,
        IndOptzOutcome& ind_optz_outcome_out) {
    ind_optz_outcome_out.ln_hp_init_vec = ln_hp_init_vec;
    const ObjectiveFun counted_objective = [&objective_fun, &ind_optz_outcome_out](
                                                   const arma::vec& ln_hp_vec, arma::vec* grad_vec_out) {
        if (grad_vec_out)
            ++ind_optz_outcome_out.n_mll_grad_eval;
        else
            ++ind_optz_outcome_out.n_mll_eval;

        return objective_fun(ln_hp_vec, grad_vec_out);
    };

    // The backend enforces the bounds natively; the point comes back feasible.
    ind_optz_outcome_out.local_optz_result = run_local_optz(
            counted_objective,
            ln_hp_init_vec,
            optz_region.constraint_lb_vec,
            optz_region.constraint_ub_vec,
            optz_opts,
            optz_region.ln_hp_unit_vec);
}

// ── The search ───────────────────────────────────────────────────────────────

// The only place a column is filled: a StartField added there is filled here.
inline void fill_ind_optz_column_inplace(
        MultistartResult& multistart_result, const int i_ind_optz, const IndOptzOutcome& ind_optz_outcome) {
    const arma::uword i_col = static_cast<arma::uword>(i_ind_optz);
    const LocalOptzResult& local_optz_result = ind_optz_outcome.local_optz_result;
    multistart_result.ln_hp_mat.col(i_col) = local_optz_result.ln_hp_vec;
    multistart_result.ln_hp_init_mat.col(i_col) = ind_optz_outcome.ln_hp_init_vec;

    multistart_result.start_field_mat(static_cast<arma::uword>(StartField::ObjectiveVal), i_col) =
            local_optz_result.objective_val;
    multistart_result.start_field_mat(static_cast<arma::uword>(StartField::NEval), i_col) =
            static_cast<double>(local_optz_result.n_eval);
    multistart_result.start_field_mat(static_cast<arma::uword>(StartField::NMllEval), i_col) =
            static_cast<double>(ind_optz_outcome.n_mll_eval);
    multistart_result.start_field_mat(static_cast<arma::uword>(StartField::NMllGradEval), i_col) =
            static_cast<double>(ind_optz_outcome.n_mll_grad_eval);
    multistart_result.start_field_mat(static_cast<arma::uword>(StartField::StopReason), i_col) =
            static_cast<double>(static_cast<int>(local_optz_result.stop_reason));
}

// A failed start records its start point (the only finite point it has) and LocalOptzResult's +inf, so it loses
// every comparison. The two counters the objective kept before it raised are left in place.
inline void mark_ind_optz_outcome_failed_inplace(
        const arma::vec& ln_hp_init_vec, IndOptzOutcome& ind_optz_outcome_out) {
    ind_optz_outcome_out.ln_hp_init_vec = ln_hp_init_vec;
    ind_optz_outcome_out.local_optz_result.ln_hp_vec = ln_hp_init_vec;
    ind_optz_outcome_out.local_optz_result.objective_val = std::numeric_limits<double>::infinity();
    ind_optz_outcome_out.local_optz_result.stop_reason = OptzStopReason::Failed;
    // The backend raised before reporting its count, so n_eval is the counters' sum, as for a start that succeeds.
    ind_optz_outcome_out.local_optz_result.n_eval =
            ind_optz_outcome_out.n_mll_eval + ind_optz_outcome_out.n_mll_grad_eval;
}

// Keep-best multistart. Returns a complete record: the winner and totals are derived from its arrays.
//
// objective_fun_vec holds the same objective once per optimization to run at once (calc_n_ind_optz_at_once), since one
// serves one thread at a time. With one, the optimizations run in order on the calling thread.
inline MultistartResult run_multistart(
        const OptzRegion& optz_region,
        const HpOptzLayout& hp_optz_layout,
        const std::vector<ObjectiveFun>& objective_fun_vec,
        const OptzOptions& optz_opts,
        const ParallelContext& parallel_context,
        const char* caller) {
    // Preconditions: n_ind_optz >= 1, and at least one objective.
    const int n_hp_optz = hp_optz_layout.n_hp_optz();
    const int n_ind_optz = optz_opts.n_ind_optz;

    // The two counts size every collective below and the seed places the starts, so a process that differs on
    // any of them is not running the same search.
    parallel_context.check_same_on_every_process(n_hp_optz, "the number of hyperparameters searched", caller);
    parallel_context.check_same_on_every_process(n_ind_optz, "the number of independent optimizations", caller);
    parallel_context.check_same_on_every_process(
            optz_opts.hypercube_sampling_seed, "OptzOptions::hypercube_sampling_seed", caller);

    std::mt19937_64 rng(optz_opts.hypercube_sampling_seed);
    const arma::mat unit_cube_mat =
            (n_ind_optz > 1) ? calc_latin_hypercube_unit_cube_mat(n_ind_optz - 1, n_hp_optz, rng) : arma::mat();

    // Zeroed: each process writes only its own columns and the gather sums.
    MultistartResult multistart_result;
    multistart_result.hp_optz_layout = hp_optz_layout;
    multistart_result.ln_hp_mat.zeros(n_hp_optz, n_ind_optz);
    multistart_result.ln_hp_init_mat.zeros(n_hp_optz, n_ind_optz);
    multistart_result.start_field_mat.zeros(static_cast<int>(StartField::End), n_ind_optz);

    const int n_optz_process = calc_n_optz_process(optz_opts, parallel_context, n_ind_optz);
    parallel_context.check_same_on_every_process(n_optz_process, "the number of processes optimizing", caller);

    // Both kinds of failure are recorded so the gather below always completes: ErrorNumericalFailure is a bad
    // start and the fit carries on, anything else is a defect and is rethrown after the gather. Every call that
    // can raise sits inside the try, since a process that unwound from this loop would leave the others in the
    // gather.
    const std::vector<int> ind_optz_idx_vec = calc_ind_optz_idx_vec(parallel_context, n_optz_process, n_ind_optz);
    const int n_ind_optz_local = static_cast<int>(ind_optz_idx_vec.size());
    // By position in ind_optz_idx_vec, so which error is reported does not depend on which optimization ends first.
    std::vector<std::exception_ptr> numerical_failure_ptr_vec(ind_optz_idx_vec.size());
    std::vector<std::exception_ptr> defect_ptr_vec(ind_optz_idx_vec.size());

    const auto run_and_record_ind_optz = [&](const int i_local, const ObjectiveFun& objective_fun) {
        const int i_ind_optz = ind_optz_idx_vec[static_cast<std::size_t>(i_local)];
        // Sized here, so a start point exists to record even if calc_ln_hp_init_vec is what raises.
        arma::vec ln_hp_init_vec(n_hp_optz, arma::fill::zeros);
        IndOptzOutcome ind_optz_outcome;
        try {
            int n_start_candidate_eval = 0;
            if (optz_opts.n_sampled_start_candidate > 0) {
                ln_hp_init_vec = select_best_start_candidate_vec(
                        optz_region, objective_fun, optz_opts, n_hp_optz, n_start_candidate_eval);
            } else {
                ln_hp_init_vec = calc_ln_hp_init_vec(i_ind_optz, unit_cube_mat, optz_region, n_hp_optz);
            }
            ind_optz_outcome.n_mll_eval = n_start_candidate_eval;
            run_ind_optz_inplace(ln_hp_init_vec, optz_region, objective_fun, optz_opts, ind_optz_outcome);
            // The backend counts only its own evaluations; add the start candidates', as n_mll_eval does.
            ind_optz_outcome.local_optz_result.n_eval += n_start_candidate_eval;
            fill_ind_optz_column_inplace(multistart_result, i_ind_optz, ind_optz_outcome);
            return;
        } catch (const ErrorNumericalFailure&) {
            numerical_failure_ptr_vec[static_cast<std::size_t>(i_local)] = std::current_exception();
        } catch (...) {
            defect_ptr_vec[static_cast<std::size_t>(i_local)] = std::current_exception();
        }
        mark_ind_optz_outcome_failed_inplace(ln_hp_init_vec, ind_optz_outcome);
        fill_ind_optz_column_inplace(multistart_result, i_ind_optz, ind_optz_outcome);
    };

#if defined(_OPENMP)
    const int n_thread_ind_optz = std::min(static_cast<int>(objective_fun_vec.size()), n_ind_optz_local);
#else
    const int n_thread_ind_optz = 1;
#endif
    if (n_thread_ind_optz <= 1) {
        for (int i_local = 0; i_local < n_ind_optz_local; ++i_local)
            run_and_record_ind_optz(i_local, objective_fun_vec[0]);
    }
#if defined(_OPENMP)
    else {
        // One thread per optimization, rather than a team each: an OpenBLAS runs one multithreaded call at a time, so
        // teams would wait for each other. Spread, where the threads are bound, to share the caches and the memory;
        // proc_bind is from OpenMP 4.0, which MSVC does not have.
#if _OPENMP >= 201307
#pragma omp parallel num_threads(n_thread_ind_optz) proc_bind(spread)
#else
#pragma omp parallel num_threads(n_thread_ind_optz)
#endif
        {
            // For a caller that allows nested regions. The count is this region's own, so nothing is restored.
            omp_set_num_threads(1);
            const ObjectiveFun& objective_fun = objective_fun_vec[static_cast<std::size_t>(omp_get_thread_num())];
#pragma omp for schedule(dynamic, 1)
            for (int i_local = 0; i_local < n_ind_optz_local; ++i_local) {
                try {
                    run_and_record_ind_optz(i_local, objective_fun);
                } catch (...) {
                    // Recording a failure failed, as when out of memory: nothing may leave the region.
                    defect_ptr_vec[static_cast<std::size_t>(i_local)] = std::current_exception();
                }
            }
        }
    }
#endif

    std::exception_ptr first_numerical_failure_ptr;
    std::exception_ptr defect_ptr;
    for (int i_local = n_ind_optz_local - 1; i_local >= 0; --i_local) {
        const std::size_t idx_local = static_cast<std::size_t>(i_local);
        if (numerical_failure_ptr_vec[idx_local]) first_numerical_failure_ptr = numerical_failure_ptr_vec[idx_local];
        if (defect_ptr_vec[idx_local]) defect_ptr = defect_ptr_vec[idx_local];
    }

    fill_all_ind_optz_inplace(multistart_result, parallel_context);

    // What this process would throw, and then what every process agrees to throw. The record is gathered by now,
    // so "every start failed" is the same verdict everywhere already; a defect is not, hence the agreement.
    FitErrorKind fit_error_kind = FitErrorKind::None;
    std::string fit_error_message;
    if (defect_ptr) {
        fit_error_kind = FitErrorKind::Defect;
        fit_error_message = to_error_message(defect_ptr);
    } else if (multistart_result.calc_n_failed_start() == n_ind_optz) {
        fit_error_kind = FitErrorKind::AllStartsFailed;
        fit_error_message = first_numerical_failure_ptr ? to_error_message(first_numerical_failure_ptr)
                                                        : "every independent optimization failed.";
    }
    const int i_failed_process = agree_fit_error_inplace(fit_error_kind, fit_error_message, parallel_context);

    // The last collective is done, so a process may unwind from here. Each throws: the one that saw the failure
    // rethrows it with its type intact, the rest report the agreed message so none of them returns a result.
    if (fit_error_kind == FitErrorKind::Defect) {
        if (defect_ptr) std::rethrow_exception(defect_ptr);
        throw ErrorPeerFailure(
                std::string(caller) + ": process " + std::to_string(i_failed_process) + " of "
                + std::to_string(parallel_context.n_process()) + " in this fit failed: " + fit_error_message);
    }
    if (fit_error_kind == FitErrorKind::AllStartsFailed) {
        if (first_numerical_failure_ptr) std::rethrow_exception(first_numerical_failure_ptr);
        throw ErrorNumericalFailure(
                std::string(caller) + ": all " + std::to_string(n_ind_optz) + " independent optimizations failed ("
                + fit_error_message + ").");
    }

    GPFLASH_CHECK(check_multistart_result(multistart_result, caller));
    return multistart_result;
}

}  // namespace detail
}  // namespace gpflash
