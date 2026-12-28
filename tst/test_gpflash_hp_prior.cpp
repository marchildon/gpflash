// Priors on the hyperparameters (OptzOptions::length_scale_prior and the others), with which the fit maximizes the MLL
// plus the log prior. What this file asserts, each behavior in its own function:
//
//   1) no_prior_unchanged       without a prior on a searched block, the objective and its gradient are the MLL's bit
//                               for bit and the fit reports no prior, whatever an unread prior holds
//   2) ln_prior_matches_density the log prior against log-normal densities written out, the hp_gamma block's in the
//                               length scale 1 / hp_gamma
//   3) prior_grad_vs_fd         the objective's gradient against differences, noise-free with a prior on
//                               hp_gamma and noisy with a prior on every block
//   4) prior_optimum_vs_grid    a one-dimensional fit reaches the optimum of a dense grid of the same objective
//   5) prior_result_reports     the fit result's MLL is eval_mll's at the fitted hyperparameters, and the summary and
//                               report name the log prior
//   6) prior_refusals           a non-positive or non-finite parameter of each kind, a kind outside the enum, and a
//                               prior on hp_sig2_k when noise-free data gives it in closed form
//   7) kinds_match_density      the gamma, half-Cauchy and normal priors against their densities written out, and the
//                               objective's gradient with each against differences
//   8) half_cauchy_huge_quantity the half-Cauchy log density and its derivative stay finite where (q / scale)^2
//                               overflows
//   9) prior_hash               the priors' hash follows each kind's own parameters and the kind, and ignores the
//                               fields a kind does not read
//  10) unread_prior_refused     an invalid parameter on a prior the fit does not read is refused up front, since the
//                               result carries every prior
//  11) mixed_prior_grad_vs_fd   a prior on hp_gamma alone, with both variances searched: the gradient against
//                               differences, the variance entries the MLL's bit for bit, the hp_gamma entries not
//  12) prior_on_every_block     the log prior and the objective's gradient with a prior on every block of a
//                               gradient-enhanced sum of kernels
#include <armadillo>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>

#include "GpFlashTestSupport.hpp"
#include "gpflash/optimization/HpOptimizer.hpp"       // select_hp_with_max_mll
#include "gpflash/optimization/MllOptzObjective.hpp"  // MllOptzObjective, the objective a prior changes
#include "gpflash/optimization/MultistartReport.hpp"  // to_multistart_report_string
#include "gpflash/training/EvalMll.hpp"               // eval_mll

using gpflash::HpPrior;
using gpflash::HpPriorKind;
using gpflash::kernel::KernelId;
using gpflash_test::draw_uniform_mat;
using gpflash_test::format_err;
using gpflash_test::rel_err;
using gpflash_test::report;

namespace {

constexpr int kNdim = 2;
constexpr int kNtrain = 25;

// Values of a smooth function at random points in [0, 1]^n_dim, with the noise sig2_f_val.
gpflash::TrainingData make_train_data(std::mt19937_64& rng, const int n_dim, const gpflash::NoiseSpec& sig2_f_val) {
    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat = draw_uniform_mat(rng, n_dim, kNtrain, 0.0, 1.0);
    train_data.f_val_train_vec = arma::sin(3.0 * train_data.X_ndim_ntrain_mat.row(0).t());
    if (n_dim > 1) train_data.f_val_train_vec += arma::square(train_data.X_ndim_ntrain_mat.row(1).t());
    train_data.sig2_f_val = sig2_f_val;
    return train_data;
}

gpflash::OptzOptions make_optz_opts() {
    gpflash::OptzOptions optz_opts;
    optz_opts.model_options.kernel_spec = KernelId::SqExp;
    return optz_opts;
}

// ln of the log-normal density at quantity_val, written out.
double calc_log_normal_ln_density(const double quantity_val, const double ln_mean, const double ln_stddev) {
    const double ln_quantity_val = std::log(quantity_val);
    return -std::log(quantity_val * ln_stddev * std::sqrt(2.0 * arma::datum::pi))
            - (ln_quantity_val - ln_mean) * (ln_quantity_val - ln_mean) / (2.0 * ln_stddev * ln_stddev);
}

// ln of the prior's density at quantity_val, written out from its definition.
double calc_ln_density(const HpPrior& hp_prior, const double quantity_val) {
    if (hp_prior.kind == HpPriorKind::Gamma)
        return std::log(
                std::pow(hp_prior.rate, hp_prior.concentration) * std::pow(quantity_val, hp_prior.concentration - 1.0)
                * std::exp(-hp_prior.rate * quantity_val) / std::tgamma(hp_prior.concentration));
    if (hp_prior.kind == HpPriorKind::HalfCauchy) {
        const double ratio_val = quantity_val / hp_prior.scale;
        return std::log(2.0 / (arma::datum::pi * hp_prior.scale * (1.0 + ratio_val * ratio_val)));
    }
    const double deviation_val = (quantity_val - hp_prior.mean) / hp_prior.stddev;
    return std::log(
            std::exp(-0.5 * deviation_val * deviation_val) / (hp_prior.stddev * std::sqrt(2.0 * arma::datum::pi)));
}

// The objective's gradient against differences.
double calc_grad_fd_err(const gpflash::detail::MllOptzObjective& optz_objective, const arma::vec& ln_hp_vec) {
    arma::vec grad_vec;
    optz_objective.calc_objective(ln_hp_vec, &grad_vec);
    const arma::vec grad_fd_vec =
            gpflash_test::calc_fd4_grad_vec(ln_hp_vec, gpflash_test::kFdStepGrad, [&](const arma::vec& ln_hp_at_vec) {
                return optz_objective.calc_objective(ln_hp_at_vec, nullptr);
            });
    return rel_err(grad_vec, grad_fd_vec);
}

// ── 1) to 3) The objective ───────────────────────────────────────────────────

// Known noise, so the hp_sig2_f_val prior is not read; length_scale_prior is unset, so its invalid ln_stddev is not
// read.
bool test_no_prior_unchanged() {
    std::mt19937_64 rng(1);
    const gpflash::TrainingData train_data = make_train_data(rng, kNdim, /*sig2_f_val=*/0.01);
    const gpflash::OptzOptions optz_opts = make_optz_opts();
    gpflash::OptzOptions unread_prior_optz_opts = optz_opts;
    unread_prior_optz_opts.hp_sig2_f_val.prior = HpPrior::log_normal(/*ln_mean=*/-4.0, /*ln_stddev=*/1.0);
    unread_prior_optz_opts.length_scale_prior.ln_stddev = -1.0;

    const gpflash::detail::MllOptzObjective optz_objective(train_data, optz_opts, "test");
    const gpflash::detail::MllOptzObjective unread_prior_optz_objective(train_data, unread_prior_optz_opts, "test");
    const arma::vec ln_hp_vec = arma::log(arma::vec{1.7, 2.3, 0.8});
    arma::vec grad_vec, unread_prior_grad_vec;
    const double objective_val = optz_objective.calc_objective(ln_hp_vec, &grad_vec);
    const double unread_prior_objective_val =
            unread_prior_optz_objective.calc_objective(ln_hp_vec, &unread_prior_grad_vec);
    const gpflash::detail::MllOptzObjective::ObjectiveEval objective_eval =
            optz_objective.calc_objective_eval(ln_hp_vec, /*eval_grad=*/false);

    const gpflash::MllOptzResult unread_prior_mll_optz_result =
            gpflash::select_hp_with_max_mll(train_data, unread_prior_optz_opts);

    const bool pass = !optz_objective.has_hp_prior() && !unread_prior_optz_objective.has_hp_prior()
            && objective_val == unread_prior_objective_val && arma::all(grad_vec == unread_prior_grad_vec)
            && objective_eval.objective_val == objective_eval.neg_mll && objective_eval.ln_prior_val == 0.0
            && !unread_prior_mll_optz_result.has_hp_prior() && unread_prior_mll_optz_result.ln_prior_val == 0.0
            && unread_prior_mll_optz_result.mll_plus_ln_prior() == unread_prior_mll_optz_result.mll();
    return report("no_prior_unchanged", pass);
}

bool test_ln_prior_matches_density() {
    std::mt19937_64 rng(2);
    const gpflash::TrainingData train_data = make_train_data(rng, kNdim, gpflash::NoiseSpec::estimated());
    gpflash::OptzOptions optz_opts = make_optz_opts();
    optz_opts.length_scale_prior = HpPrior::log_normal(/*ln_mean=*/0.3, /*ln_stddev=*/1.7);
    optz_opts.hp_sig2_k.prior = HpPrior::log_normal(/*ln_mean=*/-0.2, /*ln_stddev=*/0.9);
    optz_opts.hp_sig2_f_val.prior = HpPrior::log_normal(/*ln_mean=*/-4.0, /*ln_stddev=*/1.0);
    const gpflash::detail::MllOptzObjective optz_objective(train_data, optz_opts, "test");
    const arma::vec hp_vec = {1.7, 2.3, 0.8, 0.01};
    const gpflash::detail::MllOptzObjective::ObjectiveEval objective_eval =
            optz_objective.calc_objective_eval(arma::log(hp_vec), /*eval_grad=*/false);

    double ln_prior_ref = 0.0;
    for (int i_dim = 0; i_dim < kNdim; ++i_dim)
        ln_prior_ref += calc_log_normal_ln_density(1.0 / hp_vec(i_dim), 0.3, 1.7);
    ln_prior_ref += calc_log_normal_ln_density(hp_vec(2), -0.2, 0.9);
    ln_prior_ref += calc_log_normal_ln_density(hp_vec(3), -4.0, 1.0);

    const double ln_prior_err = std::fabs(objective_eval.ln_prior_val - ln_prior_ref) / std::fabs(ln_prior_ref);
    const bool pass = optz_objective.has_hp_prior() && ln_prior_err < gpflash_test::kTolAltPath
            && objective_eval.objective_val == objective_eval.neg_mll - objective_eval.ln_prior_val;
    const std::string detail = "ln prior rel err " + format_err(ln_prior_err);
    return report("ln_prior_matches_density", pass, detail.c_str());
}

bool test_prior_grad_vs_fd(const char* name, const gpflash::NoiseSpec& sig2_f_val) {
    std::mt19937_64 rng(3);
    const gpflash::TrainingData train_data = make_train_data(rng, kNdim, sig2_f_val);
    gpflash::OptzOptions optz_opts = make_optz_opts();
    optz_opts.model_options.cond_max = gpflash_test::kCondMaxFd;
    optz_opts.length_scale_prior = HpPrior::log_normal(/*ln_mean=*/0.3, /*ln_stddev=*/1.7);
    arma::vec hp_vec = {1.7, 2.3};
    if (sig2_f_val.is_estimated()) {
        optz_opts.hp_sig2_k.prior = HpPrior::log_normal(/*ln_mean=*/-0.2, /*ln_stddev=*/0.9);
        optz_opts.hp_sig2_f_val.prior = HpPrior::log_normal(/*ln_mean=*/-4.0, /*ln_stddev=*/1.0);
        hp_vec = {1.7, 2.3, 0.8, 0.01};
    }
    const gpflash::detail::MllOptzObjective optz_objective(train_data, optz_opts, "test");

    const double grad_err = calc_grad_fd_err(optz_objective, arma::log(hp_vec));
    const bool pass = static_cast<int>(hp_vec.n_elem) == optz_objective.hp_optz_layout().n_hp_optz()
            && grad_err < gpflash_test::kTolFdGrad;
    const std::string detail = "rel err " + format_err(grad_err) + ", " + std::to_string(hp_vec.n_elem) + " entries";
    return report(name, pass, detail.c_str());
}

// A prior on every block of a gradient-enhanced sum of kernels whose noise variances are both estimated.
bool test_prior_on_every_block() {
    std::mt19937_64 rng(4);
    gpflash::TrainingData train_data = make_train_data(rng, kNdim, gpflash::NoiseSpec::estimated());
    train_data.f_grad_train_nder_ntrainwder_mat =
            gpflash_test::draw_uniform_mat(rng, kNdim, train_data.X_ndim_ntrain_mat.n_cols, -1.0, 1.0);
    train_data.sig2_f_grad = gpflash::NoiseSpec::estimated();
    gpflash::OptzOptions optz_opts;
    optz_opts.model_options.kernel_spec = KernelId::RatQuad + KernelId::SqExp;
    optz_opts.model_options.cond_max = gpflash_test::kCondMaxFd;
    optz_opts.length_scale_prior = HpPrior::log_normal(/*ln_mean=*/0.3, /*ln_stddev=*/1.7);
    optz_opts.hp_kern_extra.prior = HpPrior::log_normal(/*ln_mean=*/0.6, /*ln_stddev=*/0.8);
    optz_opts.hp_sig2_k.prior = HpPrior::log_normal(/*ln_mean=*/-0.2, /*ln_stddev=*/0.9);
    optz_opts.hp_sig2_f_val.prior = HpPrior::log_normal(/*ln_mean=*/-4.0, /*ln_stddev=*/1.0);
    optz_opts.hp_sig2_f_grad.prior = HpPrior::log_normal(/*ln_mean=*/-3.0, /*ln_stddev=*/1.2);
    optz_opts.hp_kern_weight.prior = HpPrior::log_normal(/*ln_mean=*/0.1, /*ln_stddev=*/0.5);
    const gpflash::detail::MllOptzObjective optz_objective(train_data, optz_opts, "test");

    // hp_gamma of both kernels, then one entry per block, in HpBlock order.
    const arma::vec hp_vec = {1.7, 2.3, 0.9, 1.2, 2.0, 0.8, 0.01, 0.03, 0.6};
    double ln_prior_ref = 0.0;
    for (int i_hp = 0; i_hp < 4; ++i_hp) ln_prior_ref += calc_log_normal_ln_density(1.0 / hp_vec(i_hp), 0.3, 1.7);
    ln_prior_ref += calc_log_normal_ln_density(hp_vec(4), 0.6, 0.8);
    ln_prior_ref += calc_log_normal_ln_density(hp_vec(5), -0.2, 0.9);
    ln_prior_ref += calc_log_normal_ln_density(hp_vec(6), -4.0, 1.0);
    ln_prior_ref += calc_log_normal_ln_density(hp_vec(7), -3.0, 1.2);
    ln_prior_ref += calc_log_normal_ln_density(hp_vec(8), 0.1, 0.5);

    const double ln_prior_val = optz_objective.calc_objective_eval(arma::log(hp_vec), /*eval_grad=*/false).ln_prior_val;
    const double ln_prior_err = std::fabs(ln_prior_val / ln_prior_ref - 1.0);
    const double grad_err = calc_grad_fd_err(optz_objective, arma::log(hp_vec));
    const bool pass = optz_objective.hp_optz_layout().n_hp_optz() == static_cast<int>(hp_vec.n_elem)
            && ln_prior_err < gpflash_test::kTolAltPath && grad_err < gpflash_test::kTolFdGrad;
    const std::string detail = "ln prior rel err " + format_err(ln_prior_err) + ", grad " + format_err(grad_err);
    return report("prior_on_every_block", pass, detail.c_str());
}

// ── 4) and 5) The fit ────────────────────────────────────────────────────────

// Noise-free and one-dimensional, so hp_gamma is the only searched entry and a grid covers the search.
bool test_prior_optimum_vs_grid() {
    std::mt19937_64 rng(4);
    const gpflash::TrainingData train_data = make_train_data(rng, /*n_dim=*/1, /*sig2_f_val=*/0.0);
    gpflash::OptzOptions optz_opts = make_optz_opts();
    optz_opts.length_scale_prior = HpPrior::log_normal(/*ln_mean=*/std::log(2.0), /*ln_stddev=*/0.25);
    const gpflash::MllOptzResult map_optz_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);
    const double ln_hp_gamma_map = std::log(map_optz_result.hp_val_struct.hp_gamma_vec(0));

    // Steps of 1e-3 over 2 either side of the fit's optimum. Noise-free points in one dimension leave Sigma
    // ill-conditioned, so the fit's objective and the grid's agree only to rounding.
    const gpflash::detail::MllOptzObjective optz_objective(train_data, optz_opts, "test");
    constexpr int kNgrid = 4001;
    const arma::vec ln_hp_gamma_grid_vec = arma::linspace(ln_hp_gamma_map - 2.0, ln_hp_gamma_map + 2.0, kNgrid);
    arma::vec objective_grid_vec(kNgrid);
    for (int i_grid = 0; i_grid < kNgrid; ++i_grid)
        objective_grid_vec(i_grid) = optz_objective.calc_objective(arma::vec{ln_hp_gamma_grid_vec(i_grid)}, nullptr);
    const arma::uword i_grid_best = objective_grid_vec.index_min();

    const double ln_hp_gamma_err = std::fabs(ln_hp_gamma_grid_vec(i_grid_best) - ln_hp_gamma_map);
    const bool pass = i_grid_best > 0 && i_grid_best + 1 < static_cast<arma::uword>(kNgrid) && ln_hp_gamma_err < 2e-3
            && -map_optz_result.mll_plus_ln_prior() <= objective_grid_vec(i_grid_best)
                            + gpflash_test::kTolReferenceImpl * std::fabs(objective_grid_vec(i_grid_best));
    const std::string detail = "ln hp_gamma off the grid's by " + format_err(ln_hp_gamma_err);
    return report("prior_optimum_vs_grid", pass, detail.c_str());
}

bool test_prior_result_reports() {
    std::mt19937_64 rng(5);
    const gpflash::TrainingData train_data = make_train_data(rng, kNdim, gpflash::NoiseSpec::estimated());
    gpflash::OptzOptions optz_opts = make_optz_opts();
    optz_opts.length_scale_prior = HpPrior::log_normal(/*ln_mean=*/0.3, /*ln_stddev=*/1.7);
    optz_opts.hp_sig2_f_val.prior = HpPrior::log_normal(/*ln_mean=*/-4.0, /*ln_stddev=*/1.0);
    const gpflash::MllOptzResult mll_optz_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);
    const double mll_ref =
            gpflash::eval_mll(train_data, mll_optz_result.hp_val_struct, mll_optz_result.model_options).mll;

    const double mll_err = std::fabs(mll_optz_result.mll() - mll_ref) / std::fabs(mll_ref);
    const std::string summary_str = gpflash::to_summary_string(mll_optz_result);
    const std::string report_str = gpflash::to_multistart_report_string(mll_optz_result);
    const bool pass = mll_optz_result.has_hp_prior() && mll_err < gpflash_test::kTolAltPath
            && mll_optz_result.mll_plus_ln_prior() == mll_optz_result.mll() + mll_optz_result.ln_prior_val
            && summary_str.find("ln prior") != std::string::npos
            && report_str.find("MLL+ln prior") != std::string::npos;
    const std::string detail = "mll rel err " + format_err(mll_err);
    return report("prior_result_reports", pass, detail.c_str());
}

// ── 6) Refusals ──────────────────────────────────────────────────────────────

bool test_prior_refusals() {
    std::mt19937_64 rng(6);
    const gpflash::TrainingData train_data = make_train_data(rng, kNdim, /*sig2_f_val=*/0.0);
    // A prior of any kind on the hp_gamma block (OptzOptions::length_scale_prior), not a prior of the Gamma kind.
    const auto rejects_gamma_prior = [&](const HpPrior& hp_prior) {
        gpflash::OptzOptions optz_opts = make_optz_opts();
        optz_opts.length_scale_prior = hp_prior;
        return gpflash_test::rejects([&] { gpflash::select_hp_with_max_mll(train_data, optz_opts); });
    };
    HpPrior invalid_kind_prior;
    invalid_kind_prior.kind = HpPriorKind::End;

    // Noise-free data gives hp_sig2_k in closed form unless it is fixed.
    gpflash::OptzOptions sig2_k_prior_optz_opts = make_optz_opts();
    sig2_k_prior_optz_opts.hp_sig2_k.prior = HpPrior::log_normal(/*ln_mean=*/0.0, /*ln_stddev=*/1.0);
    const bool rejects_closed_form_sig2_k_prior =
            gpflash_test::rejects([&] { gpflash::select_hp_with_max_mll(train_data, sig2_k_prior_optz_opts); });
    sig2_k_prior_optz_opts.hp_sig2_k.fixed_val_vec = 1.0;
    const gpflash::MllOptzResult fixed_sig2_k_result =
            gpflash::select_hp_with_max_mll(train_data, sig2_k_prior_optz_opts);

    const double kNan = std::numeric_limits<double>::quiet_NaN();
    const double kInf = std::numeric_limits<double>::infinity();
    const bool rejects_new_kinds = rejects_gamma_prior(HpPrior::gamma(0.0, 1.0))
            && rejects_gamma_prior(HpPrior::gamma(2.0, -1.0)) && rejects_gamma_prior(HpPrior::gamma(kNan, 1.0))
            && rejects_gamma_prior(HpPrior::gamma(kInf, 1.0)) && rejects_gamma_prior(HpPrior::gamma(2.0, kInf))
            && rejects_gamma_prior(HpPrior::half_cauchy(0.0)) && rejects_gamma_prior(HpPrior::half_cauchy(kInf))
            && rejects_gamma_prior(HpPrior::normal(kNan, 1.0)) && rejects_gamma_prior(HpPrior::normal(kInf, 1.0))
            && rejects_gamma_prior(HpPrior::normal(0.0, kInf)) && rejects_gamma_prior(HpPrior::normal(0.0, 0.0));
    const bool pass = rejects_new_kinds && rejects_gamma_prior(HpPrior::log_normal(/*ln_mean=*/0.0, /*ln_stddev=*/0.0))
            && rejects_gamma_prior(HpPrior::log_normal(/*ln_mean=*/0.0, /*ln_stddev=*/-1.0))
            && rejects_gamma_prior(HpPrior::log_normal(std::numeric_limits<double>::quiet_NaN(), 1.0))
            && rejects_gamma_prior(HpPrior::log_normal(0.0, std::numeric_limits<double>::infinity()))
            && rejects_gamma_prior(invalid_kind_prior) && rejects_closed_form_sig2_k_prior
            && !fixed_sig2_k_result.has_hp_prior();
    return report("prior_refusals", pass);
}

// One kind on every block, noisy so all three are searched: the log prior against the densities, hp_gamma's in the
// length scale 1 / hp_gamma, and the objective's gradient against differences.
bool test_kinds_match_density(const char* name, const HpPrior& hp_prior) {
    std::mt19937_64 rng(7);
    const gpflash::TrainingData train_data = make_train_data(rng, kNdim, gpflash::NoiseSpec::estimated());
    gpflash::OptzOptions optz_opts = make_optz_opts();
    optz_opts.model_options.cond_max = gpflash_test::kCondMaxFd;
    optz_opts.length_scale_prior = hp_prior;
    optz_opts.hp_sig2_k.prior = hp_prior;
    optz_opts.hp_sig2_f_val.prior = hp_prior;
    const gpflash::detail::MllOptzObjective optz_objective(train_data, optz_opts, "test");
    const arma::vec hp_vec = {1.7, 2.3, 0.8, 0.05};
    const double ln_prior_val = optz_objective.calc_objective_eval(arma::log(hp_vec), /*eval_grad=*/false).ln_prior_val;

    double ln_prior_ref = 0.0;
    for (int i_dim = 0; i_dim < kNdim; ++i_dim) ln_prior_ref += calc_ln_density(hp_prior, 1.0 / hp_vec(i_dim));
    ln_prior_ref += calc_ln_density(hp_prior, hp_vec(2));
    ln_prior_ref += calc_ln_density(hp_prior, hp_vec(3));

    const double ln_prior_err = std::fabs(ln_prior_val - ln_prior_ref) / std::fabs(ln_prior_ref);
    const double grad_err = calc_grad_fd_err(optz_objective, arma::log(hp_vec));
    const std::string detail =
            "ln prior rel err " + format_err(ln_prior_err) + ", gradient rel err " + format_err(grad_err);
    return report(
            name, ln_prior_err < gpflash_test::kTolAltPath && grad_err < gpflash_test::kTolFdGrad, detail.c_str());
}

// ── 10) and 11) Priors on some blocks ────────────────────────────────────────

// hp_sig2_k is fixed, so its prior is unread, and the noise is known, so hp_sig2_f_val's is too; each holds an
// ln_stddev the fit must still refuse. A valid unread prior is accepted, as test_no_prior_unchanged asserts.
bool test_unread_prior_refused() {
    std::mt19937_64 rng(8);
    const gpflash::TrainingData train_data = make_train_data(rng, kNdim, /*sig2_f_val=*/0.01);
    gpflash::OptzOptions sig2_k_optz_opts = make_optz_opts();
    sig2_k_optz_opts.hp_sig2_k.fixed_val_vec = 1.0;
    sig2_k_optz_opts.hp_sig2_k.prior = HpPrior::log_normal(/*ln_mean=*/0.0, /*ln_stddev=*/-1.0);
    gpflash::OptzOptions sig2_f_val_optz_opts = make_optz_opts();
    sig2_f_val_optz_opts.hp_sig2_f_val.prior = HpPrior::log_normal(/*ln_mean=*/0.0, /*ln_stddev=*/-1.0);

    const bool pass = gpflash_test::rejects([&] { gpflash::select_hp_with_max_mll(train_data, sig2_k_optz_opts); })
            && gpflash_test::rejects([&] { gpflash::select_hp_with_max_mll(train_data, sig2_f_val_optz_opts); });
    return report("unread_prior_refused", pass);
}

// Noisy, so hp_sig2_k and hp_sig2_f_val are searched without a prior while hp_gamma has one.
bool test_mixed_prior_grad_vs_fd() {
    std::mt19937_64 rng(9);
    const gpflash::TrainingData train_data = make_train_data(rng, kNdim, gpflash::NoiseSpec::estimated());
    gpflash::OptzOptions optz_opts = make_optz_opts();
    optz_opts.model_options.cond_max = gpflash_test::kCondMaxFd;
    const gpflash::detail::MllOptzObjective mll_objective(train_data, optz_opts, "test");
    optz_opts.length_scale_prior = HpPrior::gamma(3.0, 6.0);
    const gpflash::detail::MllOptzObjective optz_objective(train_data, optz_opts, "test");
    const arma::vec ln_hp_vec = arma::log(arma::vec{1.7, 2.3, 0.8, 0.01});

    arma::vec grad_vec, mll_grad_vec;
    optz_objective.calc_objective(ln_hp_vec, &grad_vec);
    mll_objective.calc_objective(ln_hp_vec, &mll_grad_vec);
    const double grad_err = calc_grad_fd_err(optz_objective, ln_hp_vec);

    const bool pass = optz_objective.has_hp_prior() && grad_err < gpflash_test::kTolFdGrad
            && arma::all(grad_vec.tail(2) == mll_grad_vec.tail(2))
            && arma::all(grad_vec.head(kNdim) != mll_grad_vec.head(kNdim));
    const std::string detail = "gradient rel err " + format_err(grad_err);
    return report("mixed_prior_grad_vs_fd", pass, detail.c_str());
}

// ── 8) and 9) One prior ──────────────────────────────────────────────────────

// At ln q = 400, q is finite but (q / scale)^2 overflows; the density then falls as 1 / q^2, so ln p ~ -2 ln q and its
// derivative ~ -2. At ln q = -400 the derivative is ~ 0.
bool test_half_cauchy_huge_quantity() {
    const HpPrior hp_prior = HpPrior::half_cauchy(0.1);
    const double ln_prior_const = gpflash::detail::calc_ln_prior_const(hp_prior);
    constexpr double kLnQuantity = 400.0;
    const double ln_prior_val = gpflash::detail::calc_ln_prior_val(hp_prior, ln_prior_const, kLnQuantity);
    const double d_ln_prior_val = gpflash::detail::calc_d_ln_prior_d_ln_quantity(hp_prior, kLnQuantity);
    const double d_ln_prior_tiny_val = gpflash::detail::calc_d_ln_prior_d_ln_quantity(hp_prior, -kLnQuantity);
    const double ln_prior_ref = ln_prior_const - 2.0 * (kLnQuantity - std::log(0.1));

    const double ln_prior_err = std::fabs(ln_prior_val - ln_prior_ref) / std::fabs(ln_prior_ref);
    const bool pass = std::isfinite(ln_prior_val) && ln_prior_err < 1e-14 && std::isfinite(d_ln_prior_val)
            && std::fabs(d_ln_prior_val + 2.0) < 1e-14 && std::fabs(d_ln_prior_tiny_val) < 1e-14;
    const std::string detail =
            "ln prior rel err " + format_err(ln_prior_err) + ", derivative " + std::to_string(d_ln_prior_val);
    return report("half_cauchy_huge_quantity", pass, detail.c_str());
}

// The hash changes with each parameter the kind reads and with the kind, not with a field the kind does not read.
bool test_prior_hash() {
    const auto calc_hash = [](const HpPrior& hp_prior) {
        gpflash::OptzOptions optz_opts = make_optz_opts();
        optz_opts.hp_sig2_k.prior = hp_prior;
        return gpflash::detail::calc_hp_prior_hash(optz_opts);
    };
    // Each field of HpPrior, by the kind that reads it.
    struct Field {
        HpPriorKind kind;
        double HpPrior::*member;
    };
    const Field field_arr[] = {
            {HpPriorKind::LogNormal, &HpPrior::ln_mean},
            {HpPriorKind::LogNormal, &HpPrior::ln_stddev},
            {HpPriorKind::Gamma, &HpPrior::concentration},
            {HpPriorKind::Gamma, &HpPrior::rate},
            {HpPriorKind::HalfCauchy, &HpPrior::scale},
            {HpPriorKind::Normal, &HpPrior::mean},
            {HpPriorKind::Normal, &HpPrior::stddev},
    };
    const HpPriorKind kind_arr[] = {
            HpPriorKind::None,
            HpPriorKind::LogNormal,
            HpPriorKind::Gamma,
            HpPriorKind::HalfCauchy,
            HpPriorKind::Normal};

    bool pass = true;
    for (const HpPriorKind kind : kind_arr) {
        HpPrior hp_prior;
        hp_prior.kind = kind;
        const arma::u64 hash_val = calc_hash(hp_prior);
        for (const Field& field : field_arr) {
            HpPrior changed_prior = hp_prior;
            changed_prior.*field.member += 0.5;
            pass &= (calc_hash(changed_prior) != hash_val) == (field.kind == kind);
        }
        for (const HpPriorKind other_kind : kind_arr) {
            HpPrior changed_prior = hp_prior;
            changed_prior.kind = other_kind;
            pass &= (calc_hash(changed_prior) != hash_val) == (other_kind != kind);
        }
    }
    return report("prior_hash", pass);
}

}  // namespace

int main() {
    std::printf("== GpFlash hyperparameter priors ==\n");
    bool ok = test_no_prior_unchanged();
    ok &= test_ln_prior_matches_density();
    ok &= test_prior_on_every_block();
    ok &= test_prior_grad_vs_fd("prior_grad_vs_fd/noise_free", /*sig2_f_val=*/0.0);
    ok &= test_prior_grad_vs_fd("prior_grad_vs_fd/noisy", gpflash::NoiseSpec::estimated());
    ok &= test_prior_optimum_vs_grid();
    ok &= test_prior_result_reports();
    ok &= test_prior_refusals();
    // Typical settings: Gamma(3, 6) on the length scale, a half-Cauchy of scale 0.1, and a normal. Then a gamma with
    // concentration < 1, unbounded as the quantity goes to 0, and a normal whose mean is negative, which a variance
    // cannot reach.
    ok &= test_kinds_match_density("kinds_match_density/gamma", HpPrior::gamma(3.0, 6.0));
    ok &= test_kinds_match_density("kinds_match_density/half_cauchy", HpPrior::half_cauchy(0.1));
    ok &= test_kinds_match_density("kinds_match_density/normal", HpPrior::normal(1.0, 0.5));
    ok &= test_kinds_match_density("kinds_match_density/gamma_below_1", HpPrior::gamma(0.5, 2.0));
    ok &= test_kinds_match_density("kinds_match_density/normal_negative_mean", HpPrior::normal(-0.5, 0.4));
    ok &= test_half_cauchy_huge_quantity();
    ok &= test_prior_hash();
    ok &= test_unread_prior_refused();
    ok &= test_mixed_prior_grad_vs_fd();
    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return ok ? 0 : 1;
}
