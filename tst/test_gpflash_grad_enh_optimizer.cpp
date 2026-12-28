// A fit of a gradient-enhanced (GE) model, end to end through select_hp_with_max_mll. Each behavior in its own
// function:
//
//    1) mean_sq             the mean square of the gradient data by hand, and its fallback
//    2) search_box          the start and both bounds on hp_sig2_f_grad are the options times it
//    3) fit_end_to_end      every noise case, and partial gradients, converge, improve on their start, and report
//                           their search
//    4) input_scale         in other input units the MLL and its gradient move by exactly the units they carry, and a
//                           fit started at the optimum in those units keeps its MLL
//    5) fit_and_posterior   a fit serves a posterior that reproduces the target function away from the data
//    6) symmetry_fit        a symmetry model fitted on one side of its plane predicts the values and gradients on the
//                           other
//
// Every case is a few points and a few optimizations.
#include <armadillo>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "GpFlashGradEnhTestSupport.hpp"
#include "GpFlashTestSupport.hpp"
#include "gpflash/inputs/KernelId.hpp"                       // KernelId
#include "gpflash/optimization/HpOptimizer.hpp"              // select_hp_with_max_mll, fit_and_make_posterior
#include "gpflash/optimization/search_space/OptzRegion.hpp"  // calc_f_grad_mean_sq
#include "gpflash/training/EvalMll.hpp"                      // eval_mll

using gpflash::kernel::KernelId;
using gpflash_test::calc_max_err;
using gpflash_test::calc_rel_diff;
using gpflash_test::draw_normal;
using gpflash_test::draw_normal_vec;
using gpflash_test::draw_uniform_mat;
using gpflash_test::kTolExact;
using gpflash_test::report;

namespace {

constexpr double kTolInputScale = gpflash_test::kTolAltPath;  // one model in other units, each free to round
constexpr double kTolFitMean = 0.05;  // what 12 points and 0.01 noise leave of a smooth function
// How far below another fit's MLL a fit may stop at the same optimum: flat to first order there.
constexpr double kMllSlack = 1e-6;

// f(u) = sin(3 u_0) + cos(2 u_1) / 2 + u_0 u_1 at n_train points, with x = x_scale u, so a gradient in x carries
// 1 / x_scale. The noise is fixed by seed, and scales with the gradient it sits on.
gpflash::TrainingData make_train_data(const int n_train, const double x_scale, const double f_grad_noise_std) {
    std::mt19937_64 rng(7);
    const arma::mat U_ndim_ntrain_mat = draw_uniform_mat(rng, 2, n_train);
    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat = x_scale * U_ndim_ntrain_mat;
    train_data.f_val_train_vec.set_size(n_train);
    train_data.f_grad_train_nder_ntrainwder_mat.set_size(2, n_train);
    for (int i_train = 0; i_train < n_train; ++i_train) {
        const double u_0 = U_ndim_ntrain_mat(0, i_train);
        const double u_1 = U_ndim_ntrain_mat(1, i_train);
        train_data.f_val_train_vec(i_train) = std::sin(3.0 * u_0) + 0.5 * std::cos(2.0 * u_1) + u_0 * u_1;
        train_data.f_grad_train_nder_ntrainwder_mat(0, i_train) = (3.0 * std::cos(3.0 * u_0) + u_1) / x_scale;
        train_data.f_grad_train_nder_ntrainwder_mat(1, i_train) = (-std::sin(2.0 * u_1) + u_0) / x_scale;
    }
    train_data.f_val_train_vec += 0.01 * draw_normal_vec(rng, n_train);
    for (double& f_grad_val : train_data.f_grad_train_nder_ntrainwder_mat)
        f_grad_val += (f_grad_noise_std / x_scale) * draw_normal(rng);
    return train_data;
}

gpflash::OptzOptions make_optz_opts(const KernelId kernel_id) {
    gpflash::OptzOptions optz_opts;
    optz_opts.model_options.kernel_spec = kernel_id;
    optz_opts.n_ind_optz = 3;
    optz_opts.local_optz.max_evals = 200;
    return optz_opts;
}

// Whether a local solve finished at a point the backend could not improve, by its tolerances or by rounding, which a
// noise-free objective can reach first.
bool is_converged(const gpflash::OptzStopReason stop_reason) {
    return stop_reason == gpflash::OptzStopReason::ToleranceMet
            || stop_reason == gpflash::OptzStopReason::RoundoffLimited;
}

// By hand, with all-zero gradient data taking the fallback the values' scale has.
bool test_mean_sq() {
    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat = {{0.1, 0.5, 0.9, 1.3}, {0.2, 0.7, 0.3, 1.1}};
    train_data.f_val_train_vec = {1.0, 2.0, 2.5, 4.0};
    train_data.f_grad_train_nder_ntrainwder_mat = {{1.0, -1.0, 2.0, 0.5}, {0.5, 1.5, -2.0, 1.0}};
    const double err = std::fabs(gpflash::detail::calc_f_grad_mean_sq(train_data) - 13.75 / 8.0);

    gpflash::TrainingData grad_free_data = train_data;
    grad_free_data.f_grad_train_nder_ntrainwder_mat.reset();
    const bool is_grad_free_zero = gpflash::detail::calc_f_grad_mean_sq(grad_free_data) == 0.0;

    train_data.f_grad_train_nder_ntrainwder_mat.zeros();
    const double zero_scale = gpflash::detail::calc_variance_scale(
            gpflash::detail::calc_f_grad_mean_sq(train_data), gpflash::OptzOptions());

    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "err %.1e  fallback %.1f  gradient-free %d",
            err,
            zero_scale,
            static_cast<int>(is_grad_free_zero));
    return report("mean_sq", err <= kTolExact && zero_scale == 1.0 && is_grad_free_zero, detail);
}

bool test_search_box() {
    gpflash::TrainingData train_data = make_train_data(/*n_train=*/12, /*x_scale=*/1e-2, 0.1);
    train_data.sig2_f_val = gpflash::NoiseSpec::estimated();
    train_data.sig2_f_grad = gpflash::NoiseSpec::estimated();
    const gpflash::OptzOptions optz_opts = make_optz_opts(KernelId::SqExp);
    const gpflash::MllOptzResult mll_optz_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);
    const double mean_sq = gpflash::detail::calc_f_grad_mean_sq(train_data);

    const arma::uword idx_block = mll_optz_result.hp_optz_layout().offset(gpflash::HpBlock::Sig2FGrad);
    const gpflash::OptzRegion& optz_region = mll_optz_result.optz_region;
    double max_err =
            std::fabs(optz_region.start_vec(idx_block) - std::log(optz_opts.hp_sig2_f_grad.init_val_vec(0) * mean_sq));
    max_err = calc_max_err(
            max_err,
            std::fabs(
                    optz_region.constraint_lb_vec(idx_block) - std::log(optz_opts.hp_sig2_f_grad.lb_vec(0) * mean_sq)));
    max_err = calc_max_err(
            max_err,
            std::fabs(
                    optz_region.constraint_ub_vec(idx_block) - std::log(optz_opts.hp_sig2_f_grad.ub_vec(0) * mean_sq)));

    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "err %.1e", max_err);
    return report("search_box", max_err <= kTolExact, detail);
}

// The noise a fit is given.
struct NoiseCase {
    const char* label;
    gpflash::NoiseSpec sig2_f_val;
    gpflash::NoiseSpec sig2_f_grad;
    gpflash_test::DerCase der_case = {"all", 0, 0};
};

bool test_fit_end_to_end(const KernelId kernel_id, const char* kernel_label) {
    const std::string name = std::string("fit_end_to_end: ") + kernel_label;
    const std::vector<NoiseCase> noise_cases = {
            {"none", 0.0, 0.0},
            {"known", 1e-4, 1e-2},
            {"both estimated", gpflash::NoiseSpec::estimated(), gpflash::NoiseSpec::estimated()},
            {"gradient estimated", 1e-4, gpflash::NoiseSpec::estimated()},
            {"partial, both estimated",
             gpflash::NoiseSpec::estimated(),
             gpflash::NoiseSpec::estimated(),
             {"some of both", 7, 1}}};

    bool is_all_converged = true;
    bool is_all_improved = true;
    bool is_report_right = true;
    for (const NoiseCase& noise_case : noise_cases) {
        gpflash::TrainingData train_data = make_train_data(/*n_train=*/12, /*x_scale=*/1.0, 0.1);
        gpflash_test::set_f_grad_train(
                noise_case.der_case, arma::mat(train_data.f_grad_train_nder_ntrainwder_mat), train_data);
        train_data.sig2_f_val = noise_case.sig2_f_val;
        train_data.sig2_f_grad = noise_case.sig2_f_grad;
        const gpflash::OptzOptions optz_opts = make_optz_opts(kernel_id);
        const gpflash::MllOptzResult mll_optz_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);

        is_all_converged = is_all_converged && is_converged(mll_optz_result.build_best_local_optz_result().stop_reason);

        const gpflash::HpVal start_hp_val = gpflash::detail::to_hp_val(
                mll_optz_result.hp_optz_layout(), arma::exp(mll_optz_result.optz_region.start_vec));
        const double mll_start = gpflash::eval_mll(train_data, start_hp_val, optz_opts.model_options).mll;
        is_all_improved = is_all_improved && mll_optz_result.mll() >= mll_start;

        const bool is_searched = noise_case.sig2_f_grad.is_estimated();
        const bool is_in_report =
                gpflash::to_summary_string(mll_optz_result).find("hp_sig2_f_grad") != std::string::npos;
        is_report_right = is_report_right && is_in_report == is_searched
                && (!is_searched || mll_optz_result.hp_val_struct.hp_sig2_f_grad > 0.0);
    }

    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "converged %d  improved %d  report %d",
            static_cast<int>(is_all_converged),
            static_cast<int>(is_all_improved),
            static_cast<int>(is_report_right));
    return report(name.c_str(), is_all_converged && is_all_improved && is_report_right, detail);
}

// The same problem in other units is the same problem. With x = c u, gamma / c and hp_sig2_f_grad / c^2 give the same
// model, whose n_train n_dim derivative rows are each scaled by 1 / c, so the MLL gains n_train n_dim ln(c) and the
// gradient in each hyperparameter is scaled by the inverse of what scales it. Away from an optimum, where the gradient
// is not small. A fit started at the optimum in other units then keeps its MLL. The values' variance would not see c at
// all, which is why it cannot scale these bounds.
bool test_input_scale(const KernelId kernel_id, const char* kernel_label) {
    const std::string name = std::string("input_scale: ") + kernel_label;
    const int n_train = 12;
    const int n_dim = 2;
    const auto make_estimated_data = [&](const double x_scale) {
        gpflash::TrainingData train_data = make_train_data(n_train, x_scale, 0.1);
        train_data.sig2_f_val = gpflash::NoiseSpec::estimated();
        train_data.sig2_f_grad = gpflash::NoiseSpec::estimated();
        return train_data;
    };
    const auto rescale_hp_val = [](gpflash::HpVal hp_val_struct, const double x_scale) {
        hp_val_struct.hp_gamma_vec /= x_scale;
        hp_val_struct.hp_sig2_f_grad /= x_scale * x_scale;
        return hp_val_struct;
    };

    const gpflash::OptzOptions optz_opts = make_optz_opts(kernel_id);
    const gpflash::TrainingData unit_data = make_estimated_data(1.0);
    gpflash::HpVal unit_hp_val;
    unit_hp_val.hp_gamma_vec = gpflash_test::make_gamma_vec(n_dim);
    if (kernel_id == KernelId::RatQuad) unit_hp_val.hp_kern_extra_vec = {gpflash_test::kRatQuadHpRho};
    unit_hp_val.hp_sig2_k = 1.3;
    unit_hp_val.hp_sig2_f_val = 2e-3;
    unit_hp_val.hp_sig2_f_grad = 3e-3;
    const gpflash::MllResult unit_result =
            gpflash::eval_mll(unit_data, unit_hp_val, optz_opts.model_options, /*return_mll_grad=*/true);
    const gpflash::MllHpGrad& unit_grad = unit_result.mll_hp_grad_struct;
    const gpflash::MllOptzResult unit_fit_result = gpflash::select_hp_with_max_mll(unit_data, optz_opts);

    double max_err = 0.0;
    double mll_shortfall = -arma::datum::inf;
    bool is_all_converged = true;
    for (const double x_scale : {1e-2, 1e2}) {
        const gpflash::TrainingData scaled_data = make_estimated_data(x_scale);
        const gpflash::MllResult scaled_result = gpflash::eval_mll(
                scaled_data,
                rescale_hp_val(unit_hp_val, x_scale),
                optz_opts.model_options,
                /*return_mll_grad=*/true);
        const gpflash::MllHpGrad& scaled_grad = scaled_result.mll_hp_grad_struct;
        const double mll_units = n_train * n_dim * std::log(x_scale);
        max_err = calc_max_err(max_err, calc_rel_diff(scaled_result.mll - mll_units, unit_result.mll));
        max_err = calc_max_err(max_err, calc_rel_diff(scaled_grad.d_mll_d_hp_sig2_k, unit_grad.d_mll_d_hp_sig2_k));
        max_err = calc_max_err(
                max_err, calc_rel_diff(scaled_grad.d_mll_d_hp_sig2_f_val, unit_grad.d_mll_d_hp_sig2_f_val));
        max_err = calc_max_err(
                max_err,
                calc_rel_diff(
                        scaled_grad.d_mll_d_hp_sig2_f_grad / (x_scale * x_scale), unit_grad.d_mll_d_hp_sig2_f_grad));
        for (int i_dim = 0; i_dim < n_dim; ++i_dim)
            max_err = calc_max_err(
                    max_err,
                    calc_rel_diff(
                            scaled_grad.d_mll_d_hp_gamma_vec(i_dim) / x_scale, unit_grad.d_mll_d_hp_gamma_vec(i_dim)));

        gpflash::OptzOptions from_optimum_opts = optz_opts;
        from_optimum_opts.n_ind_optz = 1;
        from_optimum_opts.hp_val_init_struct = rescale_hp_val(unit_fit_result.hp_val_struct, x_scale);
        const gpflash::MllOptzResult scaled_fit_result =
                gpflash::select_hp_with_max_mll(scaled_data, from_optimum_opts);
        mll_shortfall = std::max(mll_shortfall, unit_fit_result.mll() + mll_units - scaled_fit_result.mll());
        is_all_converged =
                is_all_converged && is_converged(scaled_fit_result.build_best_local_optz_result().stop_reason);
    }

    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "err %.1e  MLL shortfall %.1e  converged %d",
            max_err,
            mll_shortfall,
            static_cast<int>(is_all_converged));
    return report(name.c_str(), max_err <= kTolInputScale && mll_shortfall < kMllSlack && is_all_converged, detail);
}

bool test_fit_and_posterior(const KernelId kernel_id, const char* kernel_label) {
    const std::string name = std::string("fit_and_posterior: ") + kernel_label;
    gpflash::TrainingData train_data = make_train_data(/*n_train=*/12, /*x_scale=*/1.0, 0.1);
    train_data.sig2_f_val = gpflash::NoiseSpec::estimated();
    train_data.sig2_f_grad = gpflash::NoiseSpec::estimated();
    const gpflash::GpPosterior posterior = gpflash::fit_and_make_posterior(train_data, make_optz_opts(kernel_id));

    double max_err = 0.0;
    const arma::mat U_ndim_npost_mat = {{0.3, 0.5, 0.7}, {0.4, 0.6, 0.5}};
    const arma::vec mean_post_vec = posterior.eval(U_ndim_npost_mat).mean_post_vec;
    for (arma::uword i_post = 0; i_post < U_ndim_npost_mat.n_cols; ++i_post) {
        const double u_0 = U_ndim_npost_mat(0, i_post);
        const double u_1 = U_ndim_npost_mat(1, i_post);
        const double f_val = std::sin(3.0 * u_0) + 0.5 * std::cos(2.0 * u_1) + u_0 * u_1;
        max_err = calc_max_err(max_err, calc_rel_diff(mean_post_vec(i_post), f_val));
    }

    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "err %.1e", max_err);
    return report(name.c_str(), max_err <= kTolFitMean, detail);
}

// f = cos(2 x_0) + x_1 for even symmetry in x_0, and f = sin(2 x_0) (1 + x_1) for odd. The points all have x_0 > 0 and
// the queries x_0 < 0, which the base kernel alone would extrapolate to.
bool test_symmetry_fit(const KernelId kernel_id, const char* kernel_label, const bool is_even_symmetry) {
    const std::string name = std::string("symmetry_fit: ") + kernel_label + (is_even_symmetry ? " even" : " odd");
    const auto calc_f_val = [&](const arma::vec& x_vec) {
        return is_even_symmetry ? std::cos(2.0 * x_vec(0)) + x_vec(1) : std::sin(2.0 * x_vec(0)) * (1.0 + x_vec(1));
    };
    const auto calc_f_grad_vec = [&](const arma::vec& x_vec) {
        if (is_even_symmetry) return arma::vec{-2.0 * std::sin(2.0 * x_vec(0)), 1.0};
        return arma::vec{2.0 * std::cos(2.0 * x_vec(0)) * (1.0 + x_vec(1)), std::sin(2.0 * x_vec(0))};
    };
    const int n_train = 12;
    std::mt19937_64 rng(11);
    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat = draw_uniform_mat(rng, 2, n_train);
    train_data.X_ndim_ntrain_mat.row(0) += 0.1;
    train_data.f_val_train_vec.set_size(n_train);
    train_data.f_grad_train_nder_ntrainwder_mat.set_size(2, n_train);
    for (int i_train = 0; i_train < n_train; ++i_train) {
        const arma::vec x_vec = train_data.X_ndim_ntrain_mat.col(i_train);
        train_data.f_val_train_vec(i_train) = calc_f_val(x_vec);
        train_data.f_grad_train_nder_ntrainwder_mat.col(i_train) = calc_f_grad_vec(x_vec);
    }
    train_data.sig2_f_val = 1e-6;
    train_data.sig2_f_grad = 1e-5;
    gpflash::OptzOptions optz_opts = make_optz_opts(kernel_id);
    optz_opts.model_options.symmetry_spec.mirror_sign_vec = {-1.0, 1.0};
    optz_opts.model_options.symmetry_spec.is_even_symmetry = is_even_symmetry;
    optz_opts.model_options.has_mean_model_constant = is_even_symmetry;
    const gpflash::GpPosterior posterior = gpflash::fit_and_make_posterior(train_data, optz_opts);

    const arma::mat X_ndim_npost_mat = {{-0.3, -0.5, -0.8}, {0.4, 0.6, 0.5}};
    gpflash::PosteriorOptions post_opts;
    post_opts.return_mean_grad = true;
    const gpflash::PosteriorResult post_result = posterior.eval(X_ndim_npost_mat, post_opts);
    double max_err = 0.0;
    for (arma::uword i_post = 0; i_post < X_ndim_npost_mat.n_cols; ++i_post) {
        const arma::vec x_post_vec = X_ndim_npost_mat.col(i_post);
        max_err = calc_max_err(max_err, calc_rel_diff(post_result.mean_post_vec(i_post), calc_f_val(x_post_vec)));
        max_err = calc_max_err(
                max_err,
                gpflash_test::calc_max_abs_diff(
                        post_result.d_mean_post_d_x_post_ndim_npost_mat.col(i_post), calc_f_grad_vec(x_post_vec)));
    }

    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "err %.1e", max_err);
    return report(name.c_str(), max_err <= kTolFitMean, detail);
}

// f = sin(2 pi x_0) + cos(2 pi x_1) / 2 over a period and a half of each input, then up to three periods past the
// points, where a kernel that only decays with distance has nothing to say.
bool test_periodic_fit() {
    const double two_pi = 2.0 * arma::datum::pi;
    const int n_train = 14;
    std::mt19937_64 rng(5);
    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat = 1.5 * draw_uniform_mat(rng, 2, n_train);
    const arma::mat Phase_ndim_ntrain_mat = two_pi * train_data.X_ndim_ntrain_mat;
    train_data.f_val_train_vec =
            (arma::sin(Phase_ndim_ntrain_mat.row(0)) + 0.5 * arma::cos(Phase_ndim_ntrain_mat.row(1))).t();
    train_data.f_grad_train_nder_ntrainwder_mat = arma::join_cols(
            two_pi * arma::cos(Phase_ndim_ntrain_mat.row(0)), -0.5 * two_pi * arma::sin(Phase_ndim_ntrain_mat.row(1)));
    train_data.sig2_f_val = 1e-6;
    train_data.sig2_f_grad = 1e-5;
    const gpflash::GpPosterior posterior =
            gpflash::fit_and_make_posterior(train_data, make_optz_opts(KernelId::Periodic));

    double max_err = 0.0;
    for (const double x_0 : {2.1, 2.4, 4.7}) {
        const arma::vec x_post_vec = {x_0, x_0 + 0.3};
        const double f_val = std::sin(two_pi * x_post_vec(0)) + 0.5 * std::cos(two_pi * x_post_vec(1));
        max_err = calc_max_err(max_err, calc_rel_diff(posterior.eval(x_post_vec).mean_post_vec(0), f_val));
    }

    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "err %.1e", max_err);
    return report("periodic_fit", max_err <= kTolFitMean, detail);
}

}  // namespace

int main() {
    std::printf("== GpFlash gradient-enhanced fit ==\n");
    bool ok = test_mean_sq();
    ok &= test_search_box();
    ok &= test_periodic_fit();
    for (const auto& kernel_pair : std::vector<std::pair<KernelId, const char*>>{
                 {KernelId::SqExp, "sq_exp"}, {KernelId::Matern52, "matern_5_2"}, {KernelId::RatQuad, "rat_quad"}}) {
        ok &= test_fit_end_to_end(kernel_pair.first, kernel_pair.second);
        ok &= test_input_scale(kernel_pair.first, kernel_pair.second);
        ok &= test_fit_and_posterior(kernel_pair.first, kernel_pair.second);
        for (const bool is_even_symmetry : {true, false})
            ok &= test_symmetry_fit(kernel_pair.first, kernel_pair.second, is_even_symmetry);
    }
    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");

    return ok ? 0 : 1;
}
