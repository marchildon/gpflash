// Four fit controls in OptzOptions: hp_val_init_struct, the first optimization's start, n_sampled_start_candidate, a
// choice among sampled start candidates, hp_sig2_k.fixed_val_vec, a signal variance fixed rather than searched, and
// hp_gamma.fixed_val_vec and hp_kern_extra.fixed_val_vec, components of the kernel's blocks fixed likewise; and what a
// fit reports beside its hyperparameters. What this file asserts, each behavior in its own function:
//
//   1) warm_start_at_optimum_stays   started at a fit's optimum, a fit is never worse than its start's objective, and
//                                    better by no more than the slack
//   2) warm_start_is_clamped         a start outside the bounds is clamped into them, and left as given when the bounds
//                                    are off
//   3) warm_start_with_multistart    the first optimization starts there, the others from their samples
//   4) warm_start_refusals           a block of the wrong length, a missing searched variance, a non-positive entry,
//                                    and a start without hp_gamma_vec
//   5) fixed_sig2_k_keeps_optimum    at a free fit's optimum, hp_sig2_k fixed at its value gives that objective and
//                                    gradient, noise-free and noisy
//   6) fixed_sig2_k_matches_dense    noise-free data at a fixed hp_sig2_k: the objective against a dense
//                                    log N(f; 0, hp_sig2_k (K + eta I))
//   7) fixed_sig2_k_grad_vs_fd       the objective's gradient against differences, noise-free and noisy
//   8) fixed_sig2_k_refusals         zero and non-finite hp_sig2_k.fixed_val_vec
//   9) fit_terms_reported            the fit's MLL, mean model weights, ln|Sigma| and two nuggets are eval_mll's at its
//                                    hyperparameters, the nuggets also its posterior's, the mean model nugget 0 with
//                                    one weight, noise-free and noisy, and with hp_sig2_k fixed, which eval_mll holds
//                                    by is_hp_sig2_k_fixed and on noise-free data needs to
//  10) best_start_chosen             the solve starts at the lowest objective among the region's start, the default
//                                    start and the sampled candidates, with a poor warm start among them, and every
//                                    evaluation count includes the start candidates'
//  11) failed_starts_skipped         a candidate that fails numerically is passed over, and if all fail the solve
//                                    starts at the region's start
//  12) no_start_candidates           n_sampled_start_candidate = 0 is the default: no candidate is evaluated, and the
//                                    solve starts at the region's start
//  13) start_candidate_refusals      a negative count, and start candidates with multistart or without bounds
//  14) fixed_gamma_keeps_optimum     at a free fit's optimum, one hp_gamma component fixed at its value gives that
//                                    objective and the other entries' gradient, noise-free and noisy
//  15) fixed_components_fit          a fit with an hp_gamma component and the rational quadratic's shape fixed returns
//                                    both exactly, reaches an optimum over the rest, and ends no worse than its start;
//                                    the layout, entry names and at-bound flags skip the fixed components
//  16) fixed_components_grad_vs_fd   the objective's gradient against differences, with components of both blocks fixed
//  17) fixed_broadcast               one entry fixes the whole block, and negative entries leave every component free
//  18) fixed_with_starts_and_prior   multistart, start candidates and an hp_gamma prior, each over the free
//                                    components only
//  19) fixed_refusals                a vector of the wrong length, a zero, NaN or infinite entry, and a fit left with
//                                    nothing to search
#include <algorithm>  // std::min, std::max
#include <armadillo>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "GpFlashKernelReference.hpp"
#include "GpFlashTestSupport.hpp"
#include "gpflash/optimization/HpOptimizer.hpp"       // select_hp_with_max_mll
#include "gpflash/optimization/MllOptzObjective.hpp"  // MllOptzObjective, the objective a fixed hp_sig2_k changes
#include "gpflash/optimization/multistart/LatinHypercube.hpp"  // calc_latin_hypercube_unit_cube_mat
#include "gpflash/optimization/multistart/RunMultistart.hpp"   // calc_ln_hp_init_vec, select_best_start_candidate_vec
#include "gpflash/optimization/search_space/HpPrior.hpp"       // calc_ln_prior_val, the fixed fit's prior reference
#include "gpflash/training/EvalMll.hpp"                        // eval_mll

using gpflash::kernel::KernelId;
using gpflash_test::draw_uniform_mat;
using gpflash_test::format_err;
using gpflash_test::rel_err;
using gpflash_test::report;

namespace {

constexpr int kNdim = 2;
constexpr int kNtrain = 25;

// The returned point must be first-order optimal relative to the objective's own scale, as in the optimizer test.
constexpr double kRelOptimality = 1.0e-3;

// How much a fit started at an optimum may still gain: the objective is flat to first order there, so only what the
// first fit's stopping tolerances left.
constexpr double kObjectiveSlack = 1e-6;
// The objective at a free fit's optimum, by the two paths the free and the fixed hp_sig2_k take.
constexpr double kTolSameObjective = gpflash_test::kTolAltPath;
// Low enough that two paths' rounding, which grows with Sigma's condition number, stays well below the tolerances.
constexpr double kCondMaxDense = 1e6;

// Values of a smooth function at random points, with the noise variance sig2_f_val.
gpflash::TrainingData make_train_data(std::mt19937_64& rng, const gpflash::NoiseSpec& sig2_f_val) {
    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat = draw_uniform_mat(rng, kNdim, kNtrain, 0.0, 1.0);
    train_data.f_val_train_vec = arma::sin(3.0 * train_data.X_ndim_ntrain_mat.row(0).t())
            + arma::square(train_data.X_ndim_ntrain_mat.row(1).t());
    train_data.sig2_f_val = sig2_f_val;
    return train_data;
}

gpflash::OptzOptions make_optz_opts() {
    gpflash::OptzOptions optz_opts;
    optz_opts.model_options.kernel_spec = KernelId::SqExp;
    return optz_opts;
}

// ── 10) to 13) Start candidates ──────────────────────────────────────────────

// The objective the fit minimizes, at one point of the search space.
double calc_objective_at(
        const gpflash::TrainingData& train_data, const gpflash::OptzOptions& optz_opts, const arma::vec& ln_hp_vec) {
    const gpflash::detail::MllOptzObjective optz_objective(train_data, optz_opts, "test");
    return optz_objective.calc_objective(ln_hp_vec, nullptr);
}

// A warm start far from the data's scale is a candidate, so the choice must pass it over. The candidates are rebuilt
// as the fit builds them, from the same seed, and the chosen start must be one with the lowest objective.
bool test_best_start_chosen() {
    std::mt19937_64 rng(3);
    const gpflash::TrainingData train_data = make_train_data(rng, /*sig2_f_val=*/0.01);
    gpflash::OptzOptions optz_opts = make_optz_opts();
    optz_opts.hp_val_init_struct.hp_gamma_vec = arma::vec(1e2 * arma::ones<arma::vec>(kNdim));
    optz_opts.hp_val_init_struct.hp_sig2_k = 1e-2;
    optz_opts.hp_val_init_struct.hp_sig2_f_val = 1e-6;
    optz_opts.n_sampled_start_candidate = 8;
    const gpflash::MllOptzResult mll_optz_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);

    const gpflash::OptzRegion& optz_region = mll_optz_result.optz_region;
    const int n_hp_optz = static_cast<int>(optz_region.start_vec.n_elem);
    std::vector<arma::vec> candidate_vecs = {optz_region.start_vec, optz_region.default_start_vec};
    std::mt19937_64 sampling_rng(optz_opts.hypercube_sampling_seed);
    const arma::mat unit_cube_mat = gpflash::detail::calc_latin_hypercube_unit_cube_mat(
            optz_opts.n_sampled_start_candidate, n_hp_optz, sampling_rng);
    for (int i_sample = 0; i_sample < optz_opts.n_sampled_start_candidate; ++i_sample)
        candidate_vecs.push_back(
                gpflash::detail::calc_ln_hp_init_vec(i_sample + 1, unit_cube_mat, optz_region, n_hp_optz));

    const arma::vec ln_hp_init_vec = mll_optz_result.multistart_result.ln_hp_init_vec(0);
    const double start_objective_val = calc_objective_at(train_data, optz_opts, ln_hp_init_vec);
    const double region_start_objective_val = calc_objective_at(train_data, optz_opts, optz_region.start_vec);
    double min_objective_val = arma::datum::inf;
    bool is_candidate = false;
    for (const arma::vec& candidate_vec : candidate_vecs) {
        min_objective_val = std::min(min_objective_val, calc_objective_at(train_data, optz_opts, candidate_vec));
        is_candidate = is_candidate || arma::all(candidate_vec == ln_hp_init_vec);
    }
    // The same objective at the same points, so equal but for the rounding of another call site.
    const bool is_best = is_candidate
            && start_objective_val <= min_objective_val + gpflash_test::kTolAltPath * std::fabs(min_objective_val)
            && start_objective_val < region_start_objective_val
            && arma::any(optz_region.default_start_vec != optz_region.start_vec);
    // The region's start, the default start and the candidates each cost one value-only evaluation; n_eval is the sum
    // of the two counts.
    const int n_eval = mll_optz_result.build_best_local_optz_result().n_eval;
    const bool is_counted = mll_optz_result.n_total_mll_eval() >= optz_opts.n_sampled_start_candidate + 2
            && n_eval == mll_optz_result.n_total_mll_eval() + mll_optz_result.n_total_mll_grad_eval();

    const std::string detail = "start " + gpflash_test::format_err(start_objective_val) + ", lowest candidate "
            + gpflash_test::format_err(min_objective_val) + ", warm "
            + gpflash_test::format_err(region_start_objective_val) + ", evals " + std::to_string(n_eval) + " = "
            + std::to_string(mll_optz_result.n_total_mll_eval()) + " MLL + "
            + std::to_string(mll_optz_result.n_total_mll_grad_eval()) + " MLL and gradient";
    return report("best_start_chosen", is_best && is_counted, detail.c_str());
}

// A candidate that fails numerically is passed over, and if every one fails the solve starts at the region's start.
// select_best_start_candidate_vec is called on a fit's region with an objective that fails on chosen candidates, so
// which fail is set here rather than by the data.
bool test_failed_starts_skipped() {
    std::mt19937_64 rng(6);
    const gpflash::TrainingData train_data = make_train_data(rng, /*sig2_f_val=*/0.01);
    gpflash::OptzOptions optz_opts = make_optz_opts();
    optz_opts.hp_val_init_struct.hp_gamma_vec = arma::vec(1e2 * arma::ones<arma::vec>(kNdim));
    optz_opts.hp_val_init_struct.hp_sig2_k = 1e-2;
    optz_opts.hp_val_init_struct.hp_sig2_f_val = 1e-6;
    optz_opts.n_sampled_start_candidate = 4;
    const gpflash::OptzRegion optz_region = gpflash::select_hp_with_max_mll(train_data, optz_opts).optz_region;
    const int n_hp_optz = static_cast<int>(optz_region.start_vec.n_elem);
    const auto fail_unless = [](const arma::vec& passing_vec) -> gpflash::detail::ObjectiveFun {
        return [passing_vec](const arma::vec& ln_hp_vec, arma::vec*) -> double {
            if (passing_vec.is_empty() || arma::any(ln_hp_vec != passing_vec))
                throw gpflash::ErrorNumericalFailure("a failure the test chose");
            return 0.0;
        };
    };

    int n_all_fail_eval = 0;
    const arma::vec all_fail_start_vec = gpflash::detail::select_best_start_candidate_vec(
            optz_region, fail_unless(arma::vec()), optz_opts, n_hp_optz, n_all_fail_eval);
    int n_one_passes_eval = 0;
    const arma::vec one_passes_start_vec = gpflash::detail::select_best_start_candidate_vec(
            optz_region, fail_unless(optz_region.default_start_vec), optz_opts, n_hp_optz, n_one_passes_eval);

    // The region's start, the default start, which the warm start makes differ, and the samples.
    const int n_candidate = optz_opts.n_sampled_start_candidate + 2;
    const bool pass = arma::any(optz_region.default_start_vec != optz_region.start_vec)
            && arma::all(all_fail_start_vec == optz_region.start_vec) && n_all_fail_eval == n_candidate
            && arma::all(one_passes_start_vec == optz_region.default_start_vec) && n_one_passes_eval == n_candidate;
    const std::string detail = "evaluations " + std::to_string(n_all_fail_eval) + " and "
            + std::to_string(n_one_passes_eval) + " of " + std::to_string(n_candidate) + " candidates";
    return report("failed_starts_skipped", pass, detail.c_str());
}

// The default, 0, evaluates no candidate: the fit starts at the region's start, and n_eval is the solve's own count.
bool test_no_start_candidates() {
    std::mt19937_64 rng(4);
    const gpflash::TrainingData train_data = make_train_data(rng, /*sig2_f_val=*/0.01);
    const gpflash::OptzOptions optz_opts = make_optz_opts();
    const gpflash::MllOptzResult mll_optz_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);
    const bool pass = optz_opts.n_sampled_start_candidate == 0
            && arma::all(mll_optz_result.multistart_result.ln_hp_init_vec(0) == mll_optz_result.optz_region.start_vec)
            && mll_optz_result.build_best_local_optz_result().n_eval
                    == mll_optz_result.n_total_mll_eval() + mll_optz_result.n_total_mll_grad_eval();
    return report("no_start_candidates", pass);
}

bool test_start_candidate_refusals() {
    std::mt19937_64 rng(5);
    const gpflash::TrainingData train_data = make_train_data(rng, /*sig2_f_val=*/0.0);
    gpflash::OptzOptions negative_opts = make_optz_opts();
    negative_opts.n_sampled_start_candidate = -1;
    gpflash::OptzOptions multistart_opts = make_optz_opts();
    multistart_opts.n_sampled_start_candidate = 4;
    multistart_opts.n_ind_optz = 5;
    gpflash::OptzOptions unbounded_opts = make_optz_opts();
    unbounded_opts.n_sampled_start_candidate = 4;
    unbounded_opts.use_bounds = false;
    const bool pass = gpflash_test::rejects([&] { gpflash::select_hp_with_max_mll(train_data, negative_opts); })
            && gpflash_test::rejects([&] { gpflash::select_hp_with_max_mll(train_data, multistart_opts); })
            && gpflash_test::rejects([&] { gpflash::select_hp_with_max_mll(train_data, unbounded_opts); });
    return report("start_candidate_refusals", pass);
}

// ── 9) What a fit reports ──────────────────────────────────────────────────────

// What the fit reports at the winner against a public eval_mll at its hyperparameters, all the same evaluation, so
// exact. The nuggets also against the posterior built from the fit: it factorizes Sigma rather than K + eta W, but its
// mean model nugget comes from a Gram matrix scaled by hp_sig2_k, which the preconditioning takes back out.
bool test_fit_terms_reported(const char* name, const gpflash::NoiseSpec& sig2_f_val) {
    std::mt19937_64 rng(7);
    const gpflash::TrainingData train_data = make_train_data(rng, sig2_f_val);
    double max_err = 0.0;
    bool is_sign_right = true;
    bool is_hold_needed = true;
    for (const bool has_slope : {false, true}) {
        for (const bool is_sig2_k_fixed : {false, true}) {
            gpflash::OptzOptions optz_opts = make_optz_opts();
            if (has_slope) optz_opts.model_options.mean_model_degree_vec = {1, 1};
            // Away from the closed form, so a noise-free evaluation that solved it would differ.
            if (is_sig2_k_fixed) optz_opts.hp_sig2_k.fixed_val_vec = 0.7;
            const gpflash::MllOptzResult mll_optz_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);
            const gpflash::MllResult mll_result = gpflash::eval_mll(
                    train_data,
                    mll_optz_result.hp_val_struct,
                    mll_optz_result.model_options,
                    /*return_mll_grad=*/false,
                    /*is_hp_sig2_k_fixed=*/mll_optz_result.is_hp_sig2_k_fixed());
            const gpflash::GpPosterior posterior = gpflash::make_posterior_from_fit(train_data, mll_optz_result);
            const gpflash::cache::PosteriorModelInfo& post_model_info = posterior.post_model_info();
            is_sign_right = is_sign_right && mll_optz_result.is_hp_sig2_k_fixed() == is_sig2_k_fixed;
            // Without the hold, a noise-free evaluation solves hp_sig2_k and misses the fit.
            if (is_sig2_k_fixed && sig2_f_val.is_default())
                is_hold_needed = is_hold_needed
                        && std::fabs(
                                   gpflash::eval_mll(
                                           train_data, mll_optz_result.hp_val_struct, mll_optz_result.model_options)
                                           .mll
                                   - mll_optz_result.mll())
                                > 1e-3 * std::fabs(mll_optz_result.mll());

            max_err = std::max(max_err, rel_err(arma::vec{mll_optz_result.mll()}, arma::vec{mll_result.mll}));
            max_err = std::max(max_err, rel_err(mll_optz_result.hp_beta_vec, mll_result.hp_beta_vec));
            max_err = std::max(
                    max_err, rel_err(arma::vec{mll_optz_result.ln_det_sigma}, arma::vec{mll_result.ln_det_sigma}));
            max_err = std::max(max_err, rel_err(arma::vec{mll_optz_result.kmat_eta}, arma::vec{mll_result.kmat_eta}));
            max_err = std::max(max_err, rel_err(arma::vec{post_model_info.kmat_eta}, arma::vec{mll_result.kmat_eta}));
            is_sign_right = is_sign_right && mll_optz_result.kmat_eta > 0.0;
            if (has_slope) {
                max_err = std::max(
                        max_err,
                        rel_err(arma::vec{mll_optz_result.mean_model_eta}, arma::vec{mll_result.mean_model_eta}));
                max_err = std::max(
                        max_err,
                        rel_err(arma::vec{post_model_info.mean_model_eta}, arma::vec{mll_result.mean_model_eta}));
                is_sign_right = is_sign_right && mll_optz_result.mean_model_eta > 0.0;
            } else {
                is_sign_right = is_sign_right && mll_optz_result.mean_model_eta == 0.0
                        && mll_result.mean_model_eta == 0.0 && post_model_info.mean_model_eta == 0.0;
            }
        }
    }
    const std::string detail = "max rel err " + format_err(max_err) + ", signs " + (is_sign_right ? "right" : "wrong")
            + ", hold needed " + (is_hold_needed ? "yes" : "no");
    return report(name, max_err < gpflash_test::kTolAltPath && is_sign_right && is_hold_needed, detail.c_str());
}

// ── 1) to 4) The warm start ──────────────────────────────────────────────────

// Started at a fit's optimum, a fit begins where it was told to, and its objective is never worse than its start's,
// since the backend returns the best point it saw, and better by no more than the slack. Only the second fit's own
// start and end are compared, so where the first fit stopped does not enter.
bool test_warm_start_at_optimum_stays() {
    std::mt19937_64 rng(1);
    const gpflash::TrainingData train_data = make_train_data(rng, /*sig2_f_val=*/0.01);
    gpflash::OptzOptions optz_opts = make_optz_opts();
    optz_opts.hp_val_init_struct = gpflash::select_hp_with_max_mll(train_data, optz_opts).hp_val_struct;
    const gpflash::MllOptzResult start_at_optimum_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);
    const gpflash::OptzRegion& optz_region = start_at_optimum_result.optz_region;
    const gpflash::detail::MllOptzObjective optz_objective(train_data, optz_opts, "test");

    const arma::vec ln_hp_given_vec = arma::log(arma::join_cols(
            optz_opts.hp_val_init_struct.hp_gamma_vec, arma::vec{optz_opts.hp_val_init_struct.hp_sig2_k}));
    const double objective_at_start = optz_objective.calc_objective(optz_region.start_vec, nullptr);
    const double objective_gain = objective_at_start + start_at_optimum_result.mll_plus_ln_prior();
    const gpflash::LocalOptzResult best_local_optz_result = start_at_optimum_result.build_best_local_optz_result();

    const bool pass = rel_err(optz_region.start_vec, ln_hp_given_vec) < gpflash_test::kTolExact
            && arma::all(start_at_optimum_result.multistart_result.ln_hp_init_vec(0) == optz_region.start_vec)
            && objective_gain >= 0.0 && objective_gain < kObjectiveSlack
            && best_local_optz_result.stop_reason != gpflash::OptzStopReason::Failed
            && best_local_optz_result.n_eval
                    == start_at_optimum_result.n_total_mll_eval() + start_at_optimum_result.n_total_mll_grad_eval();
    const std::string detail = "gained " + format_err(objective_gain) + " on its start in "
            + std::to_string(best_local_optz_result.n_eval) + " evaluations";
    return report("warm_start_at_optimum_stays", pass, detail.c_str());
}

bool test_warm_start_is_clamped() {
    std::mt19937_64 rng(2);
    const gpflash::TrainingData train_data = make_train_data(rng, /*sig2_f_val=*/0.0);
    gpflash::OptzOptions optz_opts = make_optz_opts();
    optz_opts.local_optz.max_evals = 1;                        // only the start is read
    optz_opts.x_spread_method = gpflash::XSpreadMethod::None;  // so that the bounds are in the inputs' units
    optz_opts.hp_val_init_struct.hp_gamma_vec = {1e9, 0.5};    // its first entry above hp_gamma.ub_vec

    const arma::vec bounded_ln_start_vec = gpflash::select_hp_with_max_mll(train_data, optz_opts).optz_region.start_vec;
    optz_opts.use_bounds = false;
    const arma::vec unbounded_ln_start_vec =
            gpflash::select_hp_with_max_mll(train_data, optz_opts).optz_region.start_vec;

    const arma::vec bounded_ln_start_ref_vec = {std::log(optz_opts.hp_gamma.ub_vec(0)), std::log(0.5)};
    const arma::vec unbounded_ln_start_ref_vec = {std::log(1e9), std::log(0.5)};
    const bool pass = rel_err(bounded_ln_start_vec, bounded_ln_start_ref_vec) < gpflash_test::kTolExact
            && rel_err(unbounded_ln_start_vec, unbounded_ln_start_ref_vec) < gpflash_test::kTolExact;
    return report("warm_start_is_clamped", pass, "clamped to the upper bound, and as given without bounds");
}

bool test_warm_start_with_multistart() {
    std::mt19937_64 rng(3);
    const gpflash::TrainingData train_data = make_train_data(rng, /*sig2_f_val=*/0.01);
    gpflash::OptzOptions optz_opts = make_optz_opts();
    optz_opts.n_ind_optz = 3;
    const gpflash::MllOptzResult cold_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);
    optz_opts.hp_val_init_struct = gpflash::detail::build_hp_val({0.7, 1.9}, arma::vec(), 0.3);
    const gpflash::MllOptzResult warm_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);

    // The first start is the one given; the sampled ones do not depend on it.
    const gpflash::MultistartResult& cold_record = cold_result.multistart_result;
    const gpflash::MultistartResult& warm_record = warm_result.multistart_result;
    const bool pass =
            rel_err(warm_record.ln_hp_init_vec(0), arma::log(arma::vec{0.7, 1.9, 0.3})) < gpflash_test::kTolExact
            && arma::approx_equal(warm_record.ln_hp_init_vec(1), cold_record.ln_hp_init_vec(1), "absdiff", 0.0)
            && arma::approx_equal(warm_record.ln_hp_init_vec(2), cold_record.ln_hp_init_vec(2), "absdiff", 0.0);
    return report("warm_start_with_multistart", pass, "start 0 as given, starts 1 and 2 unchanged");
}

bool test_warm_start_refusals() {
    std::mt19937_64 rng(4);
    const gpflash::TrainingData train_data = make_train_data(rng, /*sig2_f_val=*/0.01);
    const auto rejects_start = [&](const gpflash::HpVal& hp_val_init_struct) {
        gpflash::OptzOptions optz_opts = make_optz_opts();
        optz_opts.hp_val_init_struct = hp_val_init_struct;
        return gpflash_test::rejects([&] { gpflash::select_hp_with_max_mll(train_data, optz_opts); });
    };

    const gpflash::HpVal valid_start = gpflash::detail::build_hp_val({0.7, 1.9}, arma::vec(), 0.3);
    gpflash::HpVal wrong_length_start = valid_start;
    wrong_length_start.hp_gamma_vec = {0.7};
    gpflash::HpVal missing_sig2_k_start = valid_start;
    missing_sig2_k_start.hp_sig2_k = -1.0;  // searched for noisy data, so it must be given
    gpflash::HpVal zero_gamma_start = valid_start;
    zero_gamma_start.hp_gamma_vec(1) = 0.0;
    gpflash::HpVal sig2_k_only_start;
    sig2_k_only_start.hp_sig2_k = 0.3;  // set, so the start is read, but without the hp_gamma_vec every fit searches

    gpflash::OptzOptions optz_opts = make_optz_opts();
    optz_opts.hp_val_init_struct = valid_start;
    const bool valid_start_accepted =
            gpflash_test::accepts([&] { gpflash::select_hp_with_max_mll(train_data, optz_opts); });
    const bool pass = valid_start_accepted && rejects_start(wrong_length_start) && rejects_start(missing_sig2_k_start)
            && rejects_start(zero_gamma_start) && rejects_start(sig2_k_only_start);
    return report("warm_start_refusals", pass);
}

// ── 5) to 8) A fixed hp_sig2_k ───────────────────────────────────────────────

// At the free fit's optimum, the fixed-hp_sig2_k objective and its hp_gamma gradient equal the free one's: a searched
// hp_sig2_k has its own gradient entry, and a closed-form one leaves hp_gamma's gradient unchanged at the optimum over
// hp_sig2_k.
bool test_fixed_sig2_k_keeps_optimum(const char* name, const gpflash::NoiseSpec& sig2_f_val) {
    std::mt19937_64 rng(5);
    const gpflash::TrainingData train_data = make_train_data(rng, sig2_f_val);
    gpflash::OptzOptions optz_opts = make_optz_opts();
    optz_opts.model_options.cond_max = kCondMaxDense;
    const gpflash::detail::MllOptzObjective free_objective(train_data, optz_opts, "test");
    const gpflash::MllOptzResult free_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);

    optz_opts.hp_sig2_k.fixed_val_vec = free_result.hp_val_struct.hp_sig2_k;
    const gpflash::detail::MllOptzObjective fixed_objective(train_data, optz_opts, "test");

    const arma::vec ln_hp_free_vec = free_result.multistart_result.best_ln_hp_vec();
    arma::vec free_grad_vec, fixed_grad_vec;
    const double free_objective_val = free_objective.calc_objective(ln_hp_free_vec, &free_grad_vec);
    const double fixed_objective_val = fixed_objective.calc_objective(ln_hp_free_vec.head(kNdim), &fixed_grad_vec);
    const double objective_scale = std::max(1.0, std::fabs(free_objective_val));
    const double objective_err = std::fabs(fixed_objective_val - free_objective_val) / objective_scale;
    const double grad_err = arma::abs(fixed_grad_vec - free_grad_vec.head(kNdim)).max() / objective_scale;

    const bool pass = !fixed_objective.hp_optz_layout().is_searched(gpflash::HpBlock::Sig2K)
            && objective_err < kTolSameObjective && grad_err < kTolSameObjective;
    const std::string detail = "objective " + format_err(objective_err) + ", gradient " + format_err(grad_err);
    return report(name, pass, detail.c_str());
}

bool test_fixed_sig2_k_matches_dense() {
    std::mt19937_64 rng(6);
    const gpflash::TrainingData train_data = make_train_data(rng, /*sig2_f_val=*/0.0);
    gpflash::OptzOptions optz_opts = make_optz_opts();
    optz_opts.model_options.has_mean_model_constant = false;  // no mean model, so the reference has mean 0
    optz_opts.model_options.mean_model_degree_vec = {0};
    optz_opts.model_options.cond_max = kCondMaxDense;
    optz_opts.hp_sig2_k.fixed_val_vec = 0.7;
    const gpflash::detail::MllOptzObjective optz_objective(train_data, optz_opts, "test");
    const arma::vec hp_gamma_vec = {1.7, 2.3};
    const gpflash::detail::MllOptzObjective::ObjectiveEval objective_eval =
            optz_objective.calc_objective_eval(arma::log(hp_gamma_vec), /*eval_grad=*/false);

    // Sigma = hp_sig2_k (K + eta I), with the nugget the evaluation reports.
    const arma::mat& X_train_mat = train_data.X_ndim_ntrain_mat;
    const arma::mat K_mat = gpflash_test::calc_kmat_ref(KernelId::SqExp, X_train_mat, X_train_mat, hp_gamma_vec);
    const arma::mat Sigma_mat = optz_opts.hp_sig2_k.fixed_val_vec(0)
            * (K_mat + objective_eval.mll_result.kmat_eta * arma::eye(kNtrain, kNtrain));
    double ln_det_val = 0.0, sign_val = 0.0;
    arma::log_det(ln_det_val, sign_val, Sigma_mat);
    const double mll_ref =
            -0.5 * arma::dot(train_data.f_val_train_vec, arma::solve(Sigma_mat, train_data.f_val_train_vec))
            - 0.5 * ln_det_val - 0.5 * kNtrain * std::log(2.0 * arma::datum::pi);

    const double mll_err = std::fabs(-objective_eval.neg_mll - mll_ref) / std::fabs(mll_ref);
    const double ln_det_err =
            std::fabs(objective_eval.mll_result.ln_det_sigma - ln_det_val) / std::max(std::fabs(ln_det_val), 1.0);
    const bool pass = !objective_eval.mll_result.hp_sig2_k_from_closed_form
            && objective_eval.hp_val_struct.hp_sig2_k == optz_opts.hp_sig2_k.fixed_val_vec(0)
            && mll_err < gpflash_test::kTolReferenceImpl && ln_det_err < gpflash_test::kTolReferenceImpl;
    const std::string detail = "mll " + format_err(mll_err) + ", ln|Sigma| " + format_err(ln_det_err)
            + ", hp_sig2_k fixed rather than solved";
    return report("fixed_sig2_k_matches_dense", pass, detail.c_str());
}

// The objective in log space, against differences in every searched entry.
bool test_fixed_sig2_k_grad_vs_fd(const char* name, const gpflash::NoiseSpec& sig2_f_val) {
    std::mt19937_64 rng(7);
    const gpflash::TrainingData train_data = make_train_data(rng, sig2_f_val);
    gpflash::OptzOptions optz_opts = make_optz_opts();
    optz_opts.model_options.cond_max = gpflash_test::kCondMaxFd;
    optz_opts.hp_sig2_k.fixed_val_vec = 0.7;
    const gpflash::detail::MllOptzObjective optz_objective(train_data, optz_opts, "test");
    const arma::vec ln_hp_vec = arma::log(arma::vec{1.7, 2.3});

    arma::vec grad_vec;
    optz_objective.calc_objective(ln_hp_vec, &grad_vec);
    const arma::vec grad_fd_vec =
            gpflash_test::calc_fd4_grad_vec(ln_hp_vec, gpflash_test::kFdStepGrad, [&](const arma::vec& ln_hp_at_vec) {
                return optz_objective.calc_objective(ln_hp_at_vec, nullptr);
            });

    const double grad_err = rel_err(grad_vec, grad_fd_vec);
    const bool pass = grad_vec.n_elem == static_cast<arma::uword>(kNdim) && grad_err < gpflash_test::kTolFdGrad;
    const std::string detail = "rel err " + format_err(grad_err) + ", " + std::to_string(grad_vec.n_elem) + " entries";
    return report(name, pass, detail.c_str());
}

bool test_fixed_sig2_k_refusals() {
    std::mt19937_64 rng(8);
    const gpflash::TrainingData train_data = make_train_data(rng, /*sig2_f_val=*/0.0);
    const auto rejects_sig2_k_fixed = [&](const double hp_sig2_k_fixed) {
        gpflash::OptzOptions optz_opts = make_optz_opts();
        optz_opts.hp_sig2_k.fixed_val_vec = hp_sig2_k_fixed;
        return gpflash_test::rejects([&] { gpflash::select_hp_with_max_mll(train_data, optz_opts); });
    };
    const bool pass = rejects_sig2_k_fixed(0.0) && rejects_sig2_k_fixed(std::numeric_limits<double>::quiet_NaN())
            && rejects_sig2_k_fixed(std::numeric_limits<double>::infinity());
    return report("fixed_sig2_k_refusals", pass);
}

// ── 14) to 19) Fixed components of hp_gamma and hp_kern_extra ────────────────

// At the free fit's optimum, the objective with hp_gamma[0] fixed at its value equals the free one, and so do the
// gradient entries of the components still searched: fixing a component only drops its entry.
bool test_fixed_gamma_keeps_optimum(const char* name, const gpflash::NoiseSpec& sig2_f_val) {
    std::mt19937_64 rng(11);
    const gpflash::TrainingData train_data = make_train_data(rng, sig2_f_val);
    gpflash::OptzOptions optz_opts = make_optz_opts();
    optz_opts.model_options.cond_max = kCondMaxDense;
    const gpflash::detail::MllOptzObjective free_objective(train_data, optz_opts, "test");
    const gpflash::MllOptzResult free_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);

    optz_opts.hp_gamma.fixed_val_vec = {free_result.hp_val_struct.hp_gamma_vec(0)};
    optz_opts.hp_gamma.idx_fixed_vec = {0};
    const gpflash::detail::MllOptzObjective fixed_objective(train_data, optz_opts, "test");

    const arma::vec ln_hp_free_vec = free_result.multistart_result.best_ln_hp_vec();
    const arma::vec ln_hp_fixed_vec = ln_hp_free_vec.tail(ln_hp_free_vec.n_elem - 1);
    arma::vec free_grad_vec, fixed_grad_vec;
    const double free_objective_val = free_objective.calc_objective(ln_hp_free_vec, &free_grad_vec);
    const double fixed_objective_val = fixed_objective.calc_objective(ln_hp_fixed_vec, &fixed_grad_vec);
    const double objective_scale = std::max(1.0, std::fabs(free_objective_val));
    const double objective_err = std::fabs(fixed_objective_val - free_objective_val) / objective_scale;
    const double grad_err =
            arma::abs(fixed_grad_vec - free_grad_vec.tail(free_grad_vec.n_elem - 1)).max() / objective_scale;

    const bool pass = fixed_objective.hp_optz_layout().width(gpflash::HpBlock::Gamma) == kNdim - 1
            && objective_err < kTolSameObjective && grad_err < kTolSameObjective;
    const std::string detail = "objective " + format_err(objective_err) + ", gradient " + format_err(grad_err);
    return report(name, pass, detail.c_str());
}

// Noisy data and the rational quadratic, so every block is searched: hp_gamma[1] and the shape are fixed. The fixed fit
// starts at the free fit's values, whose fixed components' entries are not read, so it must end no worse than that
// start.
bool test_fixed_components_fit() {
    std::mt19937_64 rng(12);
    const gpflash::TrainingData train_data = make_train_data(rng, gpflash::NoiseSpec::estimated());
    gpflash::OptzOptions optz_opts = make_optz_opts();
    optz_opts.model_options.kernel_spec = KernelId::RatQuad;
    optz_opts.hp_val_init_struct = gpflash::select_hp_with_max_mll(train_data, optz_opts).hp_val_struct;

    const double hp_gamma_fixed = 0.6;
    const double hp_rho_fixed = 3.5;
    optz_opts.hp_gamma.fixed_val_vec = {hp_gamma_fixed};
    optz_opts.hp_gamma.idx_fixed_vec = {1};
    optz_opts.hp_kern_extra.fixed_val_vec = {hp_rho_fixed};
    const gpflash::MllOptzResult fixed_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);
    const gpflash::HpVal& fixed_hp_val = fixed_result.hp_val_struct;

    const gpflash::detail::MllOptzObjective fixed_objective(train_data, optz_opts, "test");
    const gpflash::HpOptzLayout& hp_optz_layout = fixed_objective.hp_optz_layout();
    const double start_objective_val = fixed_objective.calc_objective(fixed_result.optz_region.start_vec, nullptr);
    const double fixed_objective_val =
            fixed_objective.calc_objective(fixed_result.multistart_result.best_ln_hp_vec(), nullptr);

    // Searched: hp_gamma[0], hp_sig2_k and hp_sig2_f_val, so the flat vector's entry 0 is hp_gamma[0] and entry 1 is
    // hp_sig2_k.
    const gpflash::HpAtBound hp_at_bound_struct = fixed_result.calc_hp_at_bound_struct();
    const bool layout_ok = hp_optz_layout.n_hp_optz() == 3 && !hp_optz_layout.is_searched(gpflash::HpBlock::KernExtra)
            && gpflash::to_hp_entry_name(hp_optz_layout, 0) == "hp_gamma[0]"
            && gpflash::to_hp_entry_name(hp_optz_layout, 1) == "hp_sig2_k"
            && hp_at_bound_struct.hp_gamma_at_bound_vec.n_elem == static_cast<arma::uword>(kNdim)
            && hp_at_bound_struct.hp_gamma_at_bound_vec(1) == 0
            && hp_at_bound_struct.hp_kern_extra_at_bound_vec.n_elem == 1
            && hp_at_bound_struct.hp_kern_extra_at_bound_vec(0) == 0;
    const bool fixed_ok =
            fixed_hp_val.hp_gamma_vec(1) == hp_gamma_fixed && fixed_hp_val.hp_kern_extra_vec(0) == hp_rho_fixed;
    const bool optimum_ok = fixed_result.optimality < kRelOptimality * std::max(1.0, std::abs(fixed_objective_val))
            && fixed_objective_val <= start_objective_val + kObjectiveSlack;

    const bool pass = layout_ok && fixed_ok && optimum_ok;
    const std::string detail = "optimality " + format_err(fixed_result.optimality) + ", objective "
            + std::to_string(fixed_objective_val) + " vs start " + std::to_string(start_objective_val);
    return report("fixed_components_fit", pass, detail.c_str());
}

// The objective in log space with hp_gamma[0] and the shape fixed, against differences in every searched entry.
bool test_fixed_components_grad_vs_fd() {
    std::mt19937_64 rng(13);
    const gpflash::TrainingData train_data = make_train_data(rng, gpflash::NoiseSpec::estimated());
    gpflash::OptzOptions optz_opts = make_optz_opts();
    optz_opts.model_options.kernel_spec = KernelId::RatQuad;
    optz_opts.model_options.cond_max = gpflash_test::kCondMaxFd;
    optz_opts.hp_gamma.fixed_val_vec = {1.7};
    optz_opts.hp_gamma.idx_fixed_vec = {0};
    optz_opts.hp_kern_extra.fixed_val_vec = {2.0};
    const gpflash::detail::MllOptzObjective optz_objective(train_data, optz_opts, "test");
    const arma::vec ln_hp_vec = arma::log(arma::vec{2.3, 0.8, 0.02});  // hp_gamma[1], hp_sig2_k, hp_sig2_f_val

    arma::vec grad_vec;
    optz_objective.calc_objective(ln_hp_vec, &grad_vec);
    const arma::vec grad_fd_vec =
            gpflash_test::calc_fd4_grad_vec(ln_hp_vec, gpflash_test::kFdStepGrad, [&](const arma::vec& ln_hp_at_vec) {
                return optz_objective.calc_objective(ln_hp_at_vec, nullptr);
            });
    const gpflash::detail::MllOptzObjective::ObjectiveEval objective_eval =
            optz_objective.calc_objective_eval(ln_hp_vec, /*eval_grad=*/false);

    const double grad_err = rel_err(grad_vec, grad_fd_vec);
    const bool hp_val_ok = objective_eval.hp_val_struct.hp_gamma_vec(0) == 1.7
            && objective_eval.hp_val_struct.hp_kern_extra_vec(0) == 2.0
            && std::fabs(objective_eval.hp_val_struct.hp_gamma_vec(1) - 2.3) < 1e-12;
    const bool pass = grad_vec.n_elem == 3 && hp_val_ok && grad_err < gpflash_test::kTolFdGrad;
    const std::string detail = "rel err " + format_err(grad_err) + ", " + std::to_string(grad_vec.n_elem) + " entries";
    return report("fixed_components_grad_vs_fd", pass, detail.c_str());
}

// A single entry broadcasts: {0.9} fixes both hp_gamma components on noisy data, leaving the two variances.
// idx_fixed_vec pairs its entries with those of fixed, in any order, and a single value broadcasts over them too.
bool test_fixed_broadcast() {
    std::mt19937_64 rng(14);
    const gpflash::TrainingData train_data = make_train_data(rng, gpflash::NoiseSpec::estimated());
    gpflash::OptzOptions optz_opts = make_optz_opts();

    optz_opts.hp_gamma.fixed_val_vec = {0.9};
    const gpflash::MllOptzResult broadcast_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);
    const bool broadcast_ok = arma::all(broadcast_result.hp_val_struct.hp_gamma_vec == 0.9)
            && broadcast_result.multistart_result.hp_optz_layout.n_hp_optz() == 2;

    const auto calc_hp_gamma_fixed_vec = [&](const arma::vec& fixed_val_vec, const arma::uvec& idx_fixed_vec) {
        optz_opts.hp_gamma.fixed_val_vec = fixed_val_vec;
        optz_opts.hp_gamma.idx_fixed_vec = idx_fixed_vec;
        return gpflash::detail::MllOptzObjective(train_data, optz_opts, "test").hp_optz_layout().hp_gamma_fixed_vec;
    };
    const arma::vec reordered_vec = calc_hp_gamma_fixed_vec({0.3, 0.8}, {1, 0});
    const arma::vec idx_broadcast_vec = calc_hp_gamma_fixed_vec({0.6}, {0, 1});
    const bool idx_ok = reordered_vec(0) == 0.8 && reordered_vec(1) == 0.3 && arma::all(idx_broadcast_vec == 0.6);

    return report("fixed_broadcast", broadcast_ok && idx_ok);
}

// Every start, sampled or a start candidate, has one entry per searched component, and the fixed component comes back
// at its value. A LogNormal prior on the length scales reads only the free hp_gamma component.
bool test_fixed_with_starts_and_prior() {
    std::mt19937_64 rng(15);
    const gpflash::TrainingData train_data = make_train_data(rng, /*sig2_f_val=*/0.01);
    const double hp_gamma_fixed = 1.3;

    gpflash::OptzOptions multistart_optz_opts = make_optz_opts();
    multistart_optz_opts.hp_gamma.fixed_val_vec = {hp_gamma_fixed};
    multistart_optz_opts.hp_gamma.idx_fixed_vec = {0};
    multistart_optz_opts.n_ind_optz = 3;
    const gpflash::MllOptzResult multistart_result = gpflash::select_hp_with_max_mll(train_data, multistart_optz_opts);
    // hp_gamma[1] and hp_sig2_k.
    const bool multistart_ok = multistart_result.multistart_result.ln_hp_init_mat.n_rows == 2
            && multistart_result.multistart_result.ln_hp_mat.n_cols == 3
            && multistart_result.hp_val_struct.hp_gamma_vec(0) == hp_gamma_fixed;

    gpflash::OptzOptions start_candidate_optz_opts = make_optz_opts();
    start_candidate_optz_opts.hp_gamma.fixed_val_vec = {hp_gamma_fixed};
    start_candidate_optz_opts.hp_gamma.idx_fixed_vec = {0};
    start_candidate_optz_opts.n_sampled_start_candidate = 4;
    const gpflash::MllOptzResult start_candidate_result =
            gpflash::select_hp_with_max_mll(train_data, start_candidate_optz_opts);
    const bool start_candidate_ok = start_candidate_result.optz_region.start_vec.n_elem == 2
            && start_candidate_result.hp_val_struct.hp_gamma_vec(0) == hp_gamma_fixed;

    gpflash::OptzOptions prior_optz_opts = make_optz_opts();
    prior_optz_opts.hp_gamma.fixed_val_vec = {hp_gamma_fixed};
    prior_optz_opts.hp_gamma.idx_fixed_vec = {0};
    prior_optz_opts.length_scale_prior = gpflash::HpPrior::log_normal(/*ln_mean=*/0.0, /*ln_stddev=*/1.0);
    prior_optz_opts.length_scale_prior.ln_mean = 0.0;
    prior_optz_opts.length_scale_prior.ln_stddev = 1.0;
    const gpflash::MllOptzResult prior_result = gpflash::select_hp_with_max_mll(train_data, prior_optz_opts);
    const gpflash::HpPrior& length_scale_prior = prior_optz_opts.length_scale_prior;
    // The prior is on the length scale 1 / hp_gamma, so its logarithm is -ln hp_gamma.
    const double ln_prior_ref = gpflash::detail::calc_ln_prior_val(
            length_scale_prior,
            gpflash::detail::calc_ln_prior_const(length_scale_prior),
            -std::log(prior_result.hp_val_struct.hp_gamma_vec(1)));
    const double ln_prior_err =
            std::fabs(prior_result.ln_prior_val - ln_prior_ref) / std::max(1.0, std::fabs(ln_prior_ref));
    const bool prior_ok = prior_result.has_hp_prior() && ln_prior_err < gpflash_test::kTolReferenceImpl
            && prior_result.hp_val_struct.hp_gamma_vec(0) == hp_gamma_fixed;

    const bool pass = multistart_ok && start_candidate_ok && prior_ok;
    const std::string detail = "ln prior " + format_err(ln_prior_err);
    return report("fixed_with_starts_and_prior", pass, detail.c_str());
}

bool test_fixed_refusals() {
    std::mt19937_64 rng(16);
    const gpflash::TrainingData noise_free_train_data = make_train_data(rng, /*sig2_f_val=*/0.0);
    const gpflash::TrainingData noisy_train_data = make_train_data(rng, /*sig2_f_val=*/0.01);
    const auto rejects_fixed = [](const gpflash::TrainingData& train_data,
                                  const KernelId kernel_id,
                                  const arma::vec& hp_gamma_fixed_vec,
                                  const arma::vec& hp_kern_extra_fixed_vec,
                                  const arma::uvec& idx_hp_gamma_fixed_vec = arma::uvec()) {
        gpflash::OptzOptions optz_opts = make_optz_opts();
        optz_opts.model_options.kernel_spec = kernel_id;
        optz_opts.hp_gamma.fixed_val_vec = hp_gamma_fixed_vec;
        optz_opts.hp_gamma.idx_fixed_vec = idx_hp_gamma_fixed_vec;
        optz_opts.hp_kern_extra.fixed_val_vec = hp_kern_extra_fixed_vec;
        return gpflash_test::rejects([&] { gpflash::select_hp_with_max_mll(train_data, optz_opts); });
    };
    const double nan_val = std::numeric_limits<double>::quiet_NaN();
    const double inf_val = std::numeric_limits<double>::infinity();
    const arma::vec none_vec;

    const bool entries_refused = rejects_fixed(noisy_train_data, KernelId::SqExp, {1.0, 1.0, 1.0}, none_vec)
            && rejects_fixed(noisy_train_data, KernelId::SqExp, {0.0, 1.0}, none_vec)
            && rejects_fixed(noisy_train_data, KernelId::SqExp, {1.0, -1.0}, none_vec)
            && rejects_fixed(noisy_train_data, KernelId::SqExp, {nan_val, 1.0}, none_vec)
            && rejects_fixed(noisy_train_data, KernelId::SqExp, {inf_val}, none_vec)
            && rejects_fixed(noisy_train_data, KernelId::RatQuad, none_vec, {1.0, 1.0})
            && rejects_fixed(noisy_train_data, KernelId::RatQuad, none_vec, {0.0});
    // An index without a value, out of range, repeated, and fewer indices than values.
    const bool idx_refused = rejects_fixed(noisy_train_data, KernelId::SqExp, none_vec, none_vec, {0})
            && rejects_fixed(noisy_train_data, KernelId::SqExp, {1.0}, none_vec, {2})
            && rejects_fixed(noisy_train_data, KernelId::SqExp, {1.0, 1.0}, none_vec, {1, 1})
            && rejects_fixed(noisy_train_data, KernelId::SqExp, {1.0, 1.0}, none_vec, {1});
    // Noise-free, so hp_sig2_k is in closed form: with both hp_gamma components fixed, nothing is left to search.
    const bool nothing_refused = rejects_fixed(noise_free_train_data, KernelId::SqExp, {0.9}, none_vec);
    // The same fixing on noisy data leaves hp_sig2_k to search.
    const bool noisy_accepted = !rejects_fixed(noisy_train_data, KernelId::SqExp, {0.9}, none_vec);

    return report("fixed_refusals", entries_refused && idx_refused && nothing_refused && noisy_accepted);
}

}  // namespace

int main() {
    std::printf("== GpFlash fit controls ==\n");
    bool ok = test_warm_start_at_optimum_stays();
    ok &= test_warm_start_is_clamped();
    ok &= test_warm_start_with_multistart();
    ok &= test_warm_start_refusals();
    ok &= test_fixed_sig2_k_keeps_optimum("fixed_sig2_k_keeps_optimum/noise_free", /*sig2_f_val=*/0.0);
    ok &= test_fixed_sig2_k_keeps_optimum("fixed_sig2_k_keeps_optimum/noisy", /*sig2_f_val=*/0.01);
    ok &= test_fixed_sig2_k_matches_dense();
    ok &= test_fixed_sig2_k_grad_vs_fd("fixed_sig2_k_grad_vs_fd/noise_free", /*sig2_f_val=*/0.0);
    ok &= test_fixed_sig2_k_grad_vs_fd("fixed_sig2_k_grad_vs_fd/noisy", /*sig2_f_val=*/0.01);
    ok &= test_fixed_sig2_k_refusals();
    ok &= test_fit_terms_reported("fit_terms_reported/noise_free", /*sig2_f_val=*/0.0);
    ok &= test_fit_terms_reported("fit_terms_reported/noisy", /*sig2_f_val=*/0.01);
    ok &= test_best_start_chosen();
    ok &= test_failed_starts_skipped();
    ok &= test_no_start_candidates();
    ok &= test_start_candidate_refusals();
    ok &= test_fixed_gamma_keeps_optimum("fixed_gamma_keeps_optimum/noise_free", /*sig2_f_val=*/0.0);
    ok &= test_fixed_gamma_keeps_optimum("fixed_gamma_keeps_optimum/noisy", /*sig2_f_val=*/0.01);
    ok &= test_fixed_components_fit();
    ok &= test_fixed_components_grad_vs_fd();
    ok &= test_fixed_broadcast();
    ok &= test_fixed_with_starts_and_prior();
    ok &= test_fixed_refusals();
    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return ok ? 0 : 1;
}
