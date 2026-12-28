// The multistart search (optimization/multistart): the Latin-hypercube design, what run_multistart does with a
// start that raises, and the MultistartResult postcondition, which GPFLASH_CHECK compiles out of a release build so
// this is the only thing that drives its reject paths. Driven with synthetic objectives over a real region, so no
// case depends on optimizer numerics.
#include <algorithm>
#include <armadillo>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "GpFlashTestSupport.hpp"
#include "gpflash/core/Errors.hpp"                               // the three error types a start may raise
#include "gpflash/core/ParallelContext.hpp"                      // ParallelContext
#include "gpflash/optimization/multistart/LatinHypercube.hpp"    // calc_latin_hypercube_unit_cube_mat
#include "gpflash/optimization/multistart/MultistartResult.hpp"  // MultistartResult, check_multistart_result
#include "gpflash/optimization/multistart/RunMultistart.hpp"     // run_multistart, fill_ind_optz_column_inplace
#include "gpflash/optimization/search_space/HpOptzLayout.hpp"    // HpOptzLayout
#include "gpflash/optimization/search_space/OptzRegion.hpp"      // build_optz_region

using gpflash_test::accepts;
using gpflash_test::draw_uniform_mat;
using gpflash_test::draw_uniform_vec;
using gpflash_test::kDetailLen;
using gpflash_test::rejects;
using gpflash_test::report;

// The Latin-hypercube design: one point per stratum on every axis, every point inside the unit cube, and the same
// seed gives the same design -- which is what lets every MPI process build it without communicating.
static bool test_latin_hypercube(const char* name) {
    const int n_sample = 7;
    const int n_dim_sample = 3;
    std::mt19937_64 rng(5);
    const arma::mat unit_cube_mat = gpflash::detail::calc_latin_hypercube_unit_cube_mat(n_sample, n_dim_sample, rng);

    const bool shape_ok = unit_cube_mat.n_rows == static_cast<arma::uword>(n_sample)
            && unit_cube_mat.n_cols == static_cast<arma::uword>(n_dim_sample);
    const bool inside_ok = unit_cube_mat.min() >= 0.0 && unit_cube_mat.max() < 1.0;

    // Stratified: on each axis the strata floor(n_sample * x) are a permutation of 0 .. n_sample - 1.
    bool stratified_ok = true;
    for (int i_dim_sample = 0; i_dim_sample < n_dim_sample; ++i_dim_sample) {
        arma::uvec stratum_vec(static_cast<arma::uword>(n_sample));
        for (int i_sample = 0; i_sample < n_sample; ++i_sample)
            stratum_vec(i_sample) =
                    static_cast<arma::uword>(std::floor(n_sample * unit_cube_mat(i_sample, i_dim_sample)));
        stratified_ok =
                stratified_ok && arma::all(arma::sort(stratum_vec) == arma::regspace<arma::uvec>(0, n_sample - 1));
    }

    std::mt19937_64 rng_same(5);
    std::mt19937_64 rng_other(6);
    const bool reproducible = arma::approx_equal(
            gpflash::detail::calc_latin_hypercube_unit_cube_mat(n_sample, n_dim_sample, rng_same),
            unit_cube_mat,
            "absdiff",
            0.0);
    const bool seed_matters = !arma::approx_equal(
            gpflash::detail::calc_latin_hypercube_unit_cube_mat(n_sample, n_dim_sample, rng_other),
            unit_cube_mat,
            "absdiff",
            0.0);

    // Each axis permuted on its own: one permutation shared by every axis passes every check above and puts every
    // point on the stratum diagonal.
    const arma::vec stratum_axis_0_vec = arma::floor(n_sample * unit_cube_mat.col(0));
    bool axes_differ = false;
    for (int i_dim_sample = 1; i_dim_sample < n_dim_sample; ++i_dim_sample)
        axes_differ =
                axes_differ || arma::any(arma::floor(n_sample * unit_cube_mat.col(i_dim_sample)) != stratum_axis_0_vec);

    char detail[kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "shape=%d inside=%d stratified=%d reproducible=%d seed_matters=%d axes_differ=%d",
            static_cast<int>(shape_ok),
            static_cast<int>(inside_ok),
            static_cast<int>(stratified_ok),
            static_cast<int>(reproducible),
            static_cast<int>(seed_matters),
            static_cast<int>(axes_differ));
    return report(name, shape_ok && inside_ok && stratified_ok && reproducible && seed_matters && axes_differ, detail);
}

// Bounded integers against their definition, from a second generator on the same seed: a raw draw, redrawn at or above
// the largest multiple of the bound, reduced modulo the bound. The last bound redraws about half of the draws.
static bool test_bounded_index(const char* name) {
    const std::uint64_t draw_max = std::numeric_limits<std::uint64_t>::max();
    const std::uint64_t bound_list[] = {1, 2, 3, 7, 1000, (draw_max / 2) + 2};
    std::mt19937_64 rng(5), rng_ref(5);
    bool in_range_ok = true;
    bool matches_ref = true;
    for (int i_round = 0; i_round < 200; ++i_round)
        for (const std::uint64_t bound : bound_list) {
            const std::uint64_t idx_drawn = gpflash::detail::draw_index_below_portable(rng, bound);
            const std::uint64_t accept_limit = draw_max - draw_max % bound;
            std::uint64_t draw_ref = rng_ref();
            while (draw_ref >= accept_limit) draw_ref = rng_ref();
            in_range_ok = in_range_ok && idx_drawn < bound;
            matches_ref = matches_ref && idx_drawn == draw_ref % bound;
        }

    char detail[kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "in_range=%d matches_ref=%d",
            static_cast<int>(in_range_ok),
            static_cast<int>(matches_ref));
    return report(name, in_range_ok && matches_ref, detail);
}

// What run_multistart does with an exception from a start: a numerical failure is recorded and the fit stands on the
// other starts; anything else is a bug and propagates. Driven with synthetic objectives over a real region.
static bool test_failed_start_policy(const char* name) {
    const int n_dim = 2;
    const int n_train = 12;
    std::mt19937_64 rng(17);
    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat = draw_uniform_mat(rng, n_dim, n_train);
    train_data.f_val_train_vec = draw_uniform_vec(rng, n_train);
    train_data.sig2_f_val = 1e-3;

    gpflash::OptzOptions optz_opts;
    optz_opts.n_ind_optz = 3;
    const gpflash::ParallelContext parallel_context;  // serial: this target is built without MPI
    const gpflash::HpOptzLayout hp_optz_layout = gpflash_test::build_hp_optz_layout(
            n_dim, 0, gpflash::NoiseRequest::Fixed, /*is_hp_sig2_k_fixed=*/false, "test");
    const double f_val_train_residual_var = arma::var(train_data.f_val_train_vec);  // the constant mean model's
    const arma::vec x_center_vec = arma::zeros<arma::vec>(train_data.X_ndim_ntrain_mat.n_rows);
    const gpflash::OptzRegion optz_region = gpflash_test::build_optz_region(
            train_data,
            x_center_vec,
            f_val_train_residual_var,
            optz_opts,
            gpflash::OptzSeeding(),
            hp_optz_layout,
            "test");

    // A convex quadratic that raises `make_error()` at exactly the default start, which only optimization 0 sees.
    const arma::vec ln_hp_start_vec = optz_region.start_vec;
    auto make_objective = [&](auto make_error) -> gpflash::detail::ObjectiveFun {
        return [ln_hp_start_vec, make_error](const arma::vec& ln_hp_vec, arma::vec* grad_vec_out) -> double {
            if (arma::approx_equal(ln_hp_vec, ln_hp_start_vec, "absdiff", 0.0)) throw make_error();
            if (grad_vec_out) *grad_vec_out = 2.0 * ln_hp_vec;
            return arma::dot(ln_hp_vec, ln_hp_vec);
        };
    };

    // ErrorNumericalFailure: recorded, the fit continues on the two other starts. Raised once, on the call after the
    // first value-only one, so the failed start has used both counters. Serial starts run in order, so that is
    // optimization 0.
    bool has_value_only_call = false;
    bool has_raised = false;
    int n_call_failed_start = 0;  // the raising call included
    const gpflash::detail::ObjectiveFun failing_after_value_only_objective =
            [&has_value_only_call, &has_raised, &n_call_failed_start](
                    const arma::vec& ln_hp_vec, arma::vec* grad_vec_out) -> double {
        if (!has_raised) ++n_call_failed_start;
        if (has_value_only_call && !has_raised) {
            has_raised = true;
            throw gpflash::ErrorNumericalFailure("seeded");
        }
        if (grad_vec_out)
            *grad_vec_out = 2.0 * ln_hp_vec;
        else
            has_value_only_call = true;
        return arma::dot(ln_hp_vec, ln_hp_vec);
    };
    bool numerical_recorded = false;
    bool failed_start_counts_agree = false;
    int n_eval = 0;
    int n_mll_eval = 0;
    int n_mll_grad_eval = 0;
    try {
        const gpflash::MultistartResult multistart_result = gpflash::detail::run_multistart(
                optz_region, hp_optz_layout, {failing_after_value_only_objective}, optz_opts, parallel_context, "test");
        numerical_recorded = multistart_result.calc_n_failed_start() == 1
                && multistart_result.stop_reason(0) == gpflash::OptzStopReason::Failed
                && multistart_result.idx_best() != 0;

        // The backend raised instead of reporting its own count, so the failed start's n_eval comes from the two
        // counters it is the sum of. Both are non-zero here, so neither alone can stand in for the sum, and the
        // total must include the call that raised.
        n_eval = multistart_result.start_field_count(gpflash::StartField::NEval, 0);
        n_mll_eval = multistart_result.start_field_count(gpflash::StartField::NMllEval, 0);
        n_mll_grad_eval = multistart_result.start_field_count(gpflash::StartField::NMllGradEval, 0);
        failed_start_counts_agree = n_mll_eval > 0 && n_mll_grad_eval > 0 && n_eval == n_mll_eval + n_mll_grad_eval
                && n_eval == n_call_failed_start;
    } catch (...) {
    }

    // ErrorNotImplemented and ErrorInvalidInput: bugs, so the fit raises with the original type.
    bool not_implemented_propagated = false;
    try {
        gpflash::detail::run_multistart(
                optz_region,
                hp_optz_layout,
                {make_objective([] { return gpflash::ErrorNotImplemented("seeded"); })},
                optz_opts,
                parallel_context,
                "test");
    } catch (const gpflash::ErrorNotImplemented&) {
        not_implemented_propagated = true;
    } catch (...) {
    }
    bool invalid_input_propagated = false;
    try {
        gpflash::detail::run_multistart(
                optz_region,
                hp_optz_layout,
                {make_objective([] { return gpflash::ErrorInvalidInput("seeded"); })},
                optz_opts,
                parallel_context,
                "test");
    } catch (const gpflash::ErrorInvalidInput&) {
        invalid_input_propagated = true;
    } catch (...) {
    }

    // Every start failing raises the first numerical failure itself.
    bool all_failed_raised = false;
    try {
        gpflash::detail::run_multistart(
                optz_region,
                hp_optz_layout,
                {[](const arma::vec&, arma::vec*) -> double { throw gpflash::ErrorNumericalFailure("every start"); }},
                optz_opts,
                parallel_context,
                "test");
    } catch (const gpflash::ErrorNumericalFailure& caught) {
        // The message, since the fallback for every start failing is an ErrorNumericalFailure too.
        all_failed_raised = std::string(caught.what()) == "every start";
    } catch (...) {
    }

    char detail[kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "recorded=%d counts=%d (n_eval=%d mll=%d grad=%d) not_implemented=%d invalid_input=%d all_failed=%d",
            static_cast<int>(numerical_recorded),
            static_cast<int>(failed_start_counts_agree),
            n_eval,
            n_mll_eval,
            n_mll_grad_eval,
            static_cast<int>(not_implemented_propagated),
            static_cast<int>(invalid_input_propagated),
            static_cast<int>(all_failed_raised));
    return report(
            name,
            numerical_recorded && failed_start_counts_agree && not_implemented_propagated && invalid_input_propagated
                    && all_failed_raised,
            detail);
}

// Several optimizations at once: the record of one after another bit for bit, one thread per objective and one
// optimization per objective at a time, and the same error whichever optimization ends first.
static bool test_ind_optz_at_once(const char* name) {
    const int n_dim = 3;
    const int n_train = 12;
    const int n_at_once = 4;
    std::mt19937_64 rng(23);
    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat = draw_uniform_mat(rng, n_dim, n_train);
    train_data.f_val_train_vec = draw_uniform_vec(rng, n_train);
    train_data.sig2_f_val = 1e-3;

    gpflash::OptzOptions optz_opts;
    optz_opts.n_ind_optz = 11;
    optz_opts.n_ind_optz_at_once = n_at_once;
    const gpflash::ParallelContext parallel_context;
    const gpflash::HpOptzLayout hp_optz_layout = gpflash_test::build_hp_optz_layout(
            n_dim, 0, gpflash::NoiseRequest::Fixed, /*is_hp_sig2_k_fixed=*/false, "test");
    const gpflash::OptzRegion optz_region = gpflash_test::build_optz_region(
            train_data,
            arma::zeros<arma::vec>(n_dim),
            arma::var(train_data.f_val_train_vec),
            optz_opts,
            gpflash::OptzSeeding(),
            hp_optz_layout,
            "test");

    // Unequally curved, and failing where the first component starts high, so some optimizations fail and the others
    // take different paths.
    const auto calc_quadratic = [](const arma::vec& ln_hp_vec, arma::vec* grad_vec_out) -> double {
        const arma::vec offset_vec = ln_hp_vec - 0.3;
        const arma::vec curvature_vec = arma::regspace<arma::vec>(1.0, static_cast<double>(ln_hp_vec.n_elem));
        if (ln_hp_vec(0) > 4.0) throw gpflash::ErrorNumericalFailure("seeded " + std::to_string(ln_hp_vec(0)));
        if (grad_vec_out) *grad_vec_out = 2.0 * (curvature_vec % offset_vec);
        return arma::dot(curvature_vec, arma::square(offset_vec));
    };
    std::atomic<bool> has_overlap{false};
    std::atomic<int> n_thread_seen{1};
    std::vector<std::atomic<int>> n_inside_vec(n_at_once);
    std::vector<gpflash::detail::ObjectiveFun> objective_fun_vec;
    for (int i_objective = 0; i_objective < n_at_once; ++i_objective) {
        n_inside_vec[i_objective] = 0;
        objective_fun_vec.push_back([&, i_objective](const arma::vec& ln_hp_vec, arma::vec* grad_vec_out) -> double {
            if (++n_inside_vec[i_objective] != 1) has_overlap = true;
#if defined(_OPENMP)
            if (omp_get_num_threads() > 1) n_thread_seen = omp_get_num_threads();
            if (omp_get_max_threads() != 1) has_overlap = true;
#endif
            struct Leave {
                std::atomic<int>& n_inside;
                ~Leave() { --n_inside; }
            } leave{n_inside_vec[i_objective]};
            return calc_quadratic(ln_hp_vec, grad_vec_out);
        });
    }

    const gpflash::MultistartResult one_by_one = gpflash::detail::run_multistart(
            optz_region, hp_optz_layout, {calc_quadratic}, optz_opts, parallel_context, "test");
    const gpflash::MultistartResult at_once = gpflash::detail::run_multistart(
            optz_region, hp_optz_layout, objective_fun_vec, optz_opts, parallel_context, "test");
    const int n_failed = one_by_one.calc_n_failed_start();
    // Failed starts are at +inf in both, which approx_equal's difference cannot compare.
    const bool same_record = arma::all(arma::vectorise(one_by_one.ln_hp_mat == at_once.ln_hp_mat))
            && arma::all(arma::vectorise(one_by_one.ln_hp_init_mat == at_once.ln_hp_init_mat))
            && arma::all(arma::vectorise(one_by_one.start_field_mat == at_once.start_field_mat));

    // A defect at two of the starts: the first one's is thrown, with its type.
    std::string defect_message;
    try {
        std::vector<gpflash::detail::ObjectiveFun> defective_fun_vec(
                n_at_once, [&](const arma::vec& ln_hp_vec, arma::vec* grad_vec_out) -> double {
                    for (const arma::uword i_start : {2u, 5u})
                        if (arma::approx_equal(ln_hp_vec, one_by_one.ln_hp_init_mat.col(i_start), "absdiff", 0.0))
                            throw gpflash::ErrorNotImplemented("start " + std::to_string(i_start));
                    return calc_quadratic(ln_hp_vec, grad_vec_out);
                });
        gpflash::detail::run_multistart(
                optz_region, hp_optz_layout, defective_fun_vec, optz_opts, parallel_context, "test");
    } catch (const gpflash::ErrorNotImplemented& caught) {
        defect_message = caught.what();
    } catch (...) {
    }
    const bool defect_ok = defect_message == "start 2";

    // How many run at once: at most as asked, as there are, and as the threads allow.
    bool count_ok = gpflash::detail::calc_n_ind_optz_at_once(gpflash::OptzOptions(), parallel_context) == 1;
#if defined(_OPENMP)
    const int n_thread = omp_get_max_threads();
    count_ok = count_ok
            && gpflash::detail::calc_n_ind_optz_at_once(optz_opts, parallel_context) == std::min(n_at_once, n_thread);
    gpflash::OptzOptions many_opts = optz_opts;
    many_opts.n_ind_optz_at_once = 1000;
    count_ok = count_ok
            && gpflash::detail::calc_n_ind_optz_at_once(many_opts, parallel_context)
                    == std::min(many_opts.n_ind_optz, n_thread);
    // The count set for the optimizations' threads does not reach the caller's.
    count_ok = count_ok && n_thread_seen <= n_at_once;
#endif

    char detail[kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "same_record=%d n_failed=%d overlap=%d defect=%d count=%d n_thread=%d",
            static_cast<int>(same_record),
            n_failed,
            static_cast<int>(has_overlap.load()),
            static_cast<int>(defect_ok),
            static_cast<int>(count_ok),
            n_thread_seen.load());
    return report(name, same_record && n_failed > 0 && n_failed < 11 && !has_overlap && defect_ok && count_ok, detail);
}

// The record's postcondition, over a record built the way run_multistart fills it.
static bool test_multistart_result_checks(const char* name) {
    using gpflash::NoiseRequest;
    using gpflash_test::build_hp_optz_layout;
    const int n_dim = 2;

    // A solve that finished, as a backend returns one, and one that failed.
    gpflash::LocalOptzResult local_optz_result;
    local_optz_result.ln_hp_vec = arma::vec(n_dim, arma::fill::zeros);
    local_optz_result.objective_val = -3.5;
    local_optz_result.n_eval = 12;
    local_optz_result.stop_reason = gpflash::OptzStopReason::ToleranceMet;
    gpflash::LocalOptzResult local_optz_result_failed = local_optz_result;
    local_optz_result_failed.objective_val = arma::datum::inf;
    local_optz_result_failed.stop_reason = gpflash::OptzStopReason::Failed;

    // The record over two starts, in the form run_multistart fills.
    const gpflash::HpOptzLayout hp_optz_layout = build_hp_optz_layout(
            n_dim, 0, NoiseRequest::NoiseFree, NoiseRequest::NoiseFree, /*is_hp_sig2_k_fixed=*/false, "test");
    const int n_ind_optz = 2;
    gpflash::MultistartResult multistart_result;
    multistart_result.hp_optz_layout = hp_optz_layout;
    multistart_result.ln_hp_mat.zeros(n_dim, n_ind_optz);
    multistart_result.ln_hp_init_mat.ones(n_dim, n_ind_optz);
    multistart_result.start_field_mat.zeros(static_cast<int>(gpflash::StartField::End), n_ind_optz);
    gpflash::detail::IndOptzOutcome ind_optz_outcome;
    ind_optz_outcome.ln_hp_init_vec = arma::vec(n_dim, arma::fill::ones);
    ind_optz_outcome.local_optz_result = local_optz_result;
    ind_optz_outcome.n_mll_eval = 8;
    ind_optz_outcome.n_mll_grad_eval = 4;
    for (int i_ind_optz = 0; i_ind_optz < n_ind_optz; ++i_ind_optz) {
        // The second start is worse, so idx_best is a real choice.
        ind_optz_outcome.local_optz_result.objective_val = -3.5 + static_cast<double>(i_ind_optz);
        gpflash::detail::fill_ind_optz_column_inplace(multistart_result, i_ind_optz, ind_optz_outcome);
    }

    const bool record_accepted = accepts([&] { gpflash::detail::check_multistart_result(multistart_result, "test"); });
    // Everything the record reports is derived from those arrays.
    const bool record_derived_ok = multistart_result.idx_best() == 0 && multistart_result.best_objective_val() == -3.5
            && multistart_result.total_start_field_count(gpflash::StartField::NMllEval) == 16
            && multistart_result.calc_n_failed_start() == 0;
    const bool width_rejected = rejects([&] {
        gpflash::MultistartResult broken = multistart_result;
        broken.ln_hp_mat.zeros(n_dim, n_ind_optz + 1);
        gpflash::detail::check_multistart_result(broken, "test");
    });
    const bool nan_rejected = rejects([&] {
        gpflash::MultistartResult broken = multistart_result;
        broken.ln_hp_mat(0, 0) = arma::datum::nan;
        gpflash::detail::check_multistart_result(broken, "test");
    });
    const bool start_point_rejected = rejects([&] {  // the start points are checked too
        gpflash::MultistartResult broken = multistart_result;
        broken.ln_hp_init_mat(0, 1) = arma::datum::inf;
        gpflash::detail::check_multistart_result(broken, "test");
    });
    const bool other_start_count_rejected = rejects([&] {  // every start is checked, not only the winner
        gpflash::MultistartResult broken = multistart_result;
        broken.start_field_mat(static_cast<arma::uword>(gpflash::StartField::NMllGradEval), 1) = -1.0;
        gpflash::detail::check_multistart_result(broken, "test");
    });
    const bool other_count_rejected = rejects([&] {  // and every count
        gpflash::MultistartResult broken = multistart_result;
        broken.start_field_mat(static_cast<arma::uword>(gpflash::StartField::NMllEval), 0) = -1.0;
        gpflash::detail::check_multistart_result(broken, "test");
    });
    const bool empty_rejected = rejects([&] {  // no start recorded, so there is no winner to report
        gpflash::MultistartResult broken = multistart_result;
        broken.ln_hp_mat.reset();
        broken.ln_hp_init_mat.reset();
        broken.start_field_mat.reset();
        gpflash::detail::check_multistart_result(broken, "test");
    });
    const bool all_failed_rejected = rejects([&] {  // all failed: the winner is +inf
        gpflash::MultistartResult broken = multistart_result;
        gpflash::detail::IndOptzOutcome ind_optz_outcome_failed = ind_optz_outcome;
        ind_optz_outcome_failed.local_optz_result = local_optz_result_failed;
        for (int i_ind_optz = 0; i_ind_optz < n_ind_optz; ++i_ind_optz)
            gpflash::detail::fill_ind_optz_column_inplace(broken, i_ind_optz, ind_optz_outcome_failed);
        gpflash::detail::check_multistart_result(broken, "test");
    });

    char detail[kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "accept=%d derived=%d width=%d nan=%d start=%d other_start=%d other_count=%d empty=%d all_failed=%d",
            static_cast<int>(record_accepted),
            static_cast<int>(record_derived_ok),
            static_cast<int>(width_rejected),
            static_cast<int>(nan_rejected),
            static_cast<int>(start_point_rejected),
            static_cast<int>(other_start_count_rejected),
            static_cast<int>(other_count_rejected),
            static_cast<int>(empty_rejected),
            static_cast<int>(all_failed_rejected));
    return report(
            name,
            record_accepted && record_derived_ok && width_rejected && nan_rejected && start_point_rejected
                    && other_start_count_rejected && other_count_rejected && empty_rejected && all_failed_rejected,
            detail);
}

int main() {
    std::printf("== GpFlash multistart ==\n");
    bool ok = true;
    ok &= test_latin_hypercube("latin_hypercube");
    ok &= test_bounded_index("bounded_index");
    ok &= test_failed_start_policy("failed_start_policy");
    ok &= test_ind_optz_at_once("ind_optz_at_once");
    ok &= test_multistart_result_checks("multistart_result_checks");
    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");

    return ok ? 0 : 1;
}
