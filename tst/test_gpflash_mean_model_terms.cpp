// The mean model's products of powers (ModelOptions::mean_model_power_ndim_nterm_mat) and its given weights
// (ModelOptions::hp_beta_fixed_vec). What this file asserts, gradient-free and gradient-enhanced unless noted:
//
//   1) basis_vs_reference     the basis and its derivative rows match the columns written out by hand
//   2) fixed_vs_subtracted    with given weights, the MLL, its gradient, the posterior, the joint posterior,
//                             leave-one-out and conditioning are those of a zero mean model of the data less that mean,
//                             with the mean added back
//   3) solved_weights         the solved weights maximize the MLL, and giving them back changes nothing
//   4) grad_vs_fd             the gradients of the mean and of the variance with the mean model variance match central
//                             differences, single query, batch and joint
//   5) fit                    a fit keeps the given weights and reaches the MLL of the zero mean model's fit
//   6) cache_round_trip       a reloaded posterior predicts bit for bit, records the options, and a verified load
//                             refuses other products or weights (with the cache)
//   7) symmetry               products of the model's parity give a mean of that parity, and others are refused
//   8) far_from_zero          inputs moved far from zero give the same MLL, slopes and predictions, the variance with
//                             the mean model variance included, gradient-free
//   9) constant_input         functions of an input that is the same at every point predict as the model without them
//  10) refusals               malformed products and weights are refused
#include <algorithm>
#include <armadillo>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>

#include "GpFlashTestSupport.hpp"
#include "gpflash/mean/MeanModel.hpp"
#include "gpflash/optimization/HpOptimizer.hpp"
#include "gpflash/posterior_build/PosteriorBuild.hpp"
#include "gpflash/posterior_eval/GpPosterior.hpp"
#include "gpflash/training/EvalMll.hpp"

using gpflash_test::accepts;
using gpflash_test::draw_uniform_mat;
using gpflash_test::format_err;
using gpflash_test::kTolAltPath;
using gpflash_test::kTolExact;
using gpflash_test::rejects;
using gpflash_test::rel_err;
using gpflash_test::report;

namespace {

constexpr int kNdim = 3;
constexpr int kNtrain = 24;

// Two solves against Sigma, whose rounding grows with its condition number, about 1e3 at this noise.
constexpr double kTolSolve = 1e-9;
constexpr double kFdStep = 1e-5;
constexpr double kTolFd = 1e-6;

struct TermCase {
    gpflash::TrainingData train_data;
    gpflash::HpVal hp_val_struct;
    gpflash::ModelOptions model_opts;
};

// The mean 0.6 x_1 + 0.9 x_0^2 - 1.3 x_1 x_2 + 0.4 x_0^2 x_2, whose degree column is x_1 and whose products are the
// rest, and a smooth function over it.
const arma::vec kHpBetaVec = {0.6, 0.9, -1.3, 0.4};

arma::vec calc_mean_ref_vec(const arma::mat& X_mat) {
    const arma::rowvec x0 = X_mat.row(0), x1 = X_mat.row(1), x2 = X_mat.row(2);
    return (0.6 * x1 + 0.9 * x0 % x0 - 1.3 * x1 % x2 + 0.4 * x0 % x0 % x2).t();
}

arma::mat calc_d_mean_ref_mat(const arma::mat& X_mat) {
    const arma::rowvec x0 = X_mat.row(0), x1 = X_mat.row(1), x2 = X_mat.row(2);
    arma::mat d_mean_mat(arma::size(X_mat));
    d_mean_mat.row(0) = 1.8 * x0 + 0.8 * x0 % x2;
    d_mean_mat.row(1) = 0.6 - 1.3 * x2;
    d_mean_mat.row(2) = -1.3 * x1 + 0.4 * x0 % x0;
    return d_mean_mat;
}

TermCase make_case(const bool has_f_grad) {
    std::mt19937_64 rng(5);
    TermCase test_case;
    arma::mat& X_mat = test_case.train_data.X_ndim_ntrain_mat;
    X_mat = draw_uniform_mat(rng, kNdim, kNtrain, -1.0, 1.5);
    const arma::rowvec phase_row = 1.7 * X_mat.row(0) - 0.8 * X_mat.row(1) + 1.1 * X_mat.row(2);
    test_case.train_data.f_val_train_vec = calc_mean_ref_vec(X_mat) + arma::sin(phase_row).t();
    test_case.train_data.sig2_f_val = 0.02;
    if (has_f_grad) {
        const arma::vec slope_vec = {1.7, -0.8, 1.1};
        test_case.train_data.f_grad_train_nder_ntrainwder_mat =
                calc_d_mean_ref_mat(X_mat) + slope_vec * arma::cos(phase_row);
        test_case.train_data.sig2_f_grad = 0.03;
    }
    test_case.hp_val_struct.hp_gamma_vec = {0.8, 0.6, 0.7};
    test_case.hp_val_struct.hp_sig2_k = 1.9;
    test_case.model_opts.has_mean_model_constant = false;
    test_case.model_opts.mean_model_degree_vec = {0, 1, 0};
    test_case.model_opts.mean_model_power_ndim_nterm_mat = {{2, 0, 2}, {0, 1, 0}, {0, 1, 1}};
    return test_case;
}

// The same data less the mean, for a zero mean model.
TermCase make_subtracted_case(const TermCase& test_case) {
    TermCase subtracted_case = test_case;
    gpflash::TrainingData& train_data = subtracted_case.train_data;
    train_data.f_val_train_vec -= calc_mean_ref_vec(train_data.X_ndim_ntrain_mat);
    if (gpflash::has_f_grad_train(train_data))
        train_data.f_grad_train_nder_ntrainwder_mat -= calc_d_mean_ref_mat(train_data.X_ndim_ntrain_mat);
    subtracted_case.model_opts.mean_model_degree_vec = {0};
    subtracted_case.model_opts.mean_model_power_ndim_nterm_mat.reset();
    subtracted_case.model_opts.hp_beta_fixed_vec.reset();
    return subtracted_case;
}

gpflash::GpPosterior make_case_posterior(const TermCase& test_case) {
    return gpflash::make_posterior(test_case.train_data, test_case.hp_val_struct, test_case.model_opts);
}

arma::mat make_post_points() {
    std::mt19937_64 rng(6);
    return draw_uniform_mat(rng, kNdim, 7, -1.2, 1.7);
}

const char* describe(const bool has_f_grad) { return has_f_grad ? " (gradient-enhanced)" : ""; }

bool test_basis_vs_reference() {
    const TermCase test_case = make_case(true);
    const arma::mat& X_mat = test_case.train_data.X_ndim_ntrain_mat;
    const gpflash::KernMatRowLayout layout = gpflash::detail::make_kern_mat_row_layout(test_case.train_data);
    const gpflash::mean::MeanModel mean_model = gpflash::mean::make_mean_model(test_case.model_opts, kNdim, "test");
    const arma::mat Basis_mat = gpflash::mean::calc_train_basis_mat(mean_model, X_mat, layout, "test");

    arma::mat Basis_ref_mat(layout.n_row(), 4, arma::fill::zeros);
    for (int i_train = 0; i_train < kNtrain; ++i_train) {
        const double x0 = X_mat(0, i_train), x1 = X_mat(1, i_train), x2 = X_mat(2, i_train);
        const arma::mat blk_mat = {
                {x1, x0 * x0, x1 * x2, x0 * x0 * x2},
                {0.0, 2.0 * x0, 0.0, 2.0 * x0 * x2},
                {1.0, 0.0, x2, 0.0},
                {0.0, 0.0, x1, x0 * x0}};
        const arma::uword idx_row = static_cast<arma::uword>(layout.idx_val_row(i_train));
        Basis_ref_mat.rows(idx_row, idx_row + kNdim) = blk_mat;
    }
    const double err = rel_err(Basis_mat, Basis_ref_mat);
    return report("basis_vs_reference", mean_model.n_basis() == 4 && err < kTolExact, format_err(err).c_str());
}

bool test_fixed_vs_subtracted(const bool has_f_grad) {
    TermCase fixed_case = make_case(has_f_grad);
    fixed_case.model_opts.hp_beta_fixed_vec = kHpBetaVec;
    const TermCase zero_case = make_subtracted_case(fixed_case);
    double err = 0.0;
    const auto update_err = [&err](const arma::mat& actual_mat, const arma::mat& expected_mat) {
        err = std::max(err, rel_err(actual_mat, expected_mat));
    };

    const gpflash::MllResult fixed_mll =
            gpflash::eval_mll(fixed_case.train_data, fixed_case.hp_val_struct, fixed_case.model_opts, true);
    const gpflash::MllResult zero_mll =
            gpflash::eval_mll(zero_case.train_data, zero_case.hp_val_struct, zero_case.model_opts, true);
    update_err(arma::vec{fixed_mll.mll}, arma::vec{zero_mll.mll});
    update_err(fixed_mll.mll_hp_grad_struct.d_mll_d_hp_gamma_vec, zero_mll.mll_hp_grad_struct.d_mll_d_hp_gamma_vec);
    bool is_weight_kept =
            arma::approx_equal(fixed_mll.hp_beta_vec, kHpBetaVec, "absdiff", 0.0) && fixed_mll.mean_model_eta == 0.0;

    const arma::mat X_post_mat = make_post_points();
    const arma::vec mean_ref_vec = calc_mean_ref_vec(X_post_mat);
    const arma::mat d_mean_ref_mat = calc_d_mean_ref_mat(X_post_mat);
    gpflash::PosteriorOptions post_opts;
    post_opts.return_mean_grad = true;
    post_opts.return_var_grad = true;
    post_opts.include_mean_model_var = true;  // given weights have no uncertainty, so it adds nothing
    gpflash::GpPosterior fixed_post = make_case_posterior(fixed_case);
    gpflash::GpPosterior zero_post = make_case_posterior(zero_case);
    is_weight_kept = is_weight_kept && arma::approx_equal(fixed_post.hp_beta_vec(), kHpBetaVec, "absdiff", 0.0)
            && fixed_post.has_mean_model_var_data();

    // Before and after new observations.
    for (int i_pass = 0; i_pass < 2; ++i_pass) {
        const gpflash::PosteriorResult fixed_result = fixed_post.eval(X_post_mat, post_opts);
        const gpflash::PosteriorResult zero_result = zero_post.eval(X_post_mat, post_opts);
        update_err(fixed_result.mean_post_vec, zero_result.mean_post_vec + mean_ref_vec);
        update_err(fixed_result.var_post_vec, zero_result.var_post_vec);
        update_err(
                fixed_result.d_mean_post_d_x_post_ndim_npost_mat,
                zero_result.d_mean_post_d_x_post_ndim_npost_mat + d_mean_ref_mat);
        update_err(fixed_result.d_var_post_d_x_post_ndim_npost_mat, zero_result.d_var_post_d_x_post_ndim_npost_mat);
        const arma::vec x_post_vec = X_post_mat.col(0);
        update_err(
                fixed_post.eval(x_post_vec, post_opts).mean_post_vec,
                zero_post.eval(x_post_vec, post_opts).mean_post_vec + mean_ref_vec(0));

        const gpflash::LeaveOneOutResult fixed_loo = fixed_post.calc_leave_one_out();
        const gpflash::LeaveOneOutResult zero_loo = zero_post.calc_leave_one_out();
        update_err(fixed_loo.residual_vec, zero_loo.residual_vec);
        update_err(fixed_loo.var_post_vec, zero_loo.var_post_vec);

        if (i_pass == 0) {
            gpflash::TrainingData obs_data;
            obs_data.X_ndim_ntrain_mat = 0.5 * X_post_mat.cols(1, 2);
            obs_data.f_val_train_vec = {0.3, -0.7};
            obs_data.sig2_f_val = 0.02;
            fixed_post = fixed_post.condition_on_observations(obs_data);
            obs_data.f_val_train_vec -= calc_mean_ref_vec(obs_data.X_ndim_ntrain_mat);
            zero_post = zero_post.condition_on_observations(obs_data);
        }
    }
    const std::string name = std::string("fixed_vs_subtracted") + describe(has_f_grad);
    return report(name.c_str(), is_weight_kept && err < kTolSolve, format_err(err).c_str());
}

bool test_solved_weights(const bool has_f_grad) {
    TermCase test_case = make_case(has_f_grad);
    const gpflash::MllResult solved_mll =
            gpflash::eval_mll(test_case.train_data, test_case.hp_val_struct, test_case.model_opts);
    const auto calc_mll_at = [&test_case](const arma::vec& hp_beta_vec) {
        gpflash::ModelOptions model_opts = test_case.model_opts;
        model_opts.hp_beta_fixed_vec = hp_beta_vec;
        return gpflash::eval_mll(test_case.train_data, test_case.hp_val_struct, model_opts).mll;
    };
    const double given_err =
            std::fabs(calc_mll_at(solved_mll.hp_beta_vec) - solved_mll.mll) / std::fabs(solved_mll.mll);
    // A step of 0.1 in one weight lowers the MLL by about half the curvature times 0.01, far above rounding.
    double smallest_drop = arma::datum::inf;
    for (arma::uword i_basis = 0; i_basis < solved_mll.hp_beta_vec.n_elem; ++i_basis)
        for (const double step : {-0.1, 0.1}) {
            arma::vec hp_beta_vec = solved_mll.hp_beta_vec;
            hp_beta_vec(i_basis) += step;
            smallest_drop = std::min(smallest_drop, solved_mll.mll - calc_mll_at(hp_beta_vec));
        }
    const std::string name = std::string("solved_weights") + describe(has_f_grad);
    const std::string detail = "given back " + format_err(given_err) + "  smallest drop " + format_err(smallest_drop);
    return report(name.c_str(), given_err < kTolSolve && smallest_drop > 1e-4, detail.c_str());
}

bool test_grad_vs_fd(const bool has_f_grad) {
    const gpflash::GpPosterior posterior = make_case_posterior(make_case(has_f_grad));
    const arma::mat X_post_mat = make_post_points().head_cols(3);
    gpflash::PosteriorOptions post_opts;
    post_opts.return_mean_grad = true;
    post_opts.return_var_grad = true;
    post_opts.include_mean_model_var = true;
    gpflash::JointPosteriorOptions joint_post_opts;
    joint_post_opts.include_mean_model_var = true;
    joint_post_opts.keep_grad_data = true;
    joint_post_opts.add_cov_nugget = false;
    const arma::vec d_obj_d_mean_vec = {0.7, -0.4, 1.1};
    const arma::mat d_obj_d_cov_mat = {{0.5, 0.2, -0.3}, {0.2, 0.9, 0.1}, {-0.3, 0.1, -0.6}};
    const auto calc_joint_obj = [&](const arma::mat& X_mat) {
        const gpflash::JointPosteriorResult result = posterior.eval_joint_post(X_mat, joint_post_opts).result();
        return arma::dot(d_obj_d_mean_vec, result.mean_ngrouppoint_ngroup_mat.col(0))
                + arma::accu(d_obj_d_cov_mat % result.cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(0));
    };

    const gpflash::PosteriorResult batch_result = posterior.eval(X_post_mat, post_opts);
    arma::cube d_obj_d_cov_cube(3, 3, 1);
    d_obj_d_cov_cube.slice(0) = d_obj_d_cov_mat;
    const arma::mat d_joint_obj_mat = posterior.eval_joint_post(X_post_mat, joint_post_opts)
                                              .calc_d_obj_d_x_post(arma::mat(d_obj_d_mean_vec), d_obj_d_cov_cube)
                                              .d_obj_d_x_post_ndim_njoint_ngroup_cube.slice(0);
    arma::mat d_mean_fd_mat(kNdim, 3), d_var_fd_mat(kNdim, 3), d_joint_obj_fd_mat(kNdim, 3);
    arma::mat d_mean_single_mat(kNdim, 3), d_var_single_mat(kNdim, 3);
    for (arma::uword i_post = 0; i_post < 3; ++i_post) {
        const gpflash::PosteriorResult single_result = posterior.eval(arma::vec(X_post_mat.col(i_post)), post_opts);
        d_mean_single_mat.col(i_post) = single_result.d_mean_post_d_x_post_ndim_npost_mat;
        d_var_single_mat.col(i_post) = single_result.d_var_post_d_x_post_ndim_npost_mat;
        for (arma::uword i_dim = 0; i_dim < kNdim; ++i_dim) {
            arma::mat X_hi_mat = X_post_mat, X_lo_mat = X_post_mat;
            X_hi_mat(i_dim, i_post) += kFdStep;
            X_lo_mat(i_dim, i_post) -= kFdStep;
            const gpflash::PosteriorResult hi_result = posterior.eval(X_hi_mat, post_opts);
            const gpflash::PosteriorResult lo_result = posterior.eval(X_lo_mat, post_opts);
            const double fd_scale = 0.5 / kFdStep;
            d_mean_fd_mat(i_dim, i_post) =
                    fd_scale * (hi_result.mean_post_vec(i_post) - lo_result.mean_post_vec(i_post));
            d_var_fd_mat(i_dim, i_post) = fd_scale * (hi_result.var_post_vec(i_post) - lo_result.var_post_vec(i_post));
            d_joint_obj_fd_mat(i_dim, i_post) = fd_scale * (calc_joint_obj(X_hi_mat) - calc_joint_obj(X_lo_mat));
        }
    }
    const double mean_err = std::max(
            rel_err(batch_result.d_mean_post_d_x_post_ndim_npost_mat, d_mean_fd_mat),
            rel_err(d_mean_single_mat, d_mean_fd_mat));
    const double var_err = std::max(
            rel_err(batch_result.d_var_post_d_x_post_ndim_npost_mat, d_var_fd_mat),
            rel_err(d_var_single_mat, d_var_fd_mat));
    const double joint_err = rel_err(d_joint_obj_mat, d_joint_obj_fd_mat);
    const std::string name = std::string("grad_vs_fd") + describe(has_f_grad);
    const std::string detail =
            "mean " + format_err(mean_err) + "  var " + format_err(var_err) + "  joint " + format_err(joint_err);
    return report(name.c_str(), std::max({mean_err, var_err, joint_err}) < kTolFd, detail.c_str());
}

bool test_fit() {
    TermCase fixed_case = make_case(false);
    fixed_case.model_opts.hp_beta_fixed_vec = kHpBetaVec;
    const TermCase zero_case = make_subtracted_case(fixed_case);
    gpflash::OptzOptions optz_opts;
    optz_opts.model_options = fixed_case.model_opts;
    const gpflash::MllOptzResult fixed_fit = gpflash::select_hp_with_max_mll(fixed_case.train_data, optz_opts);
    optz_opts.model_options = zero_case.model_opts;
    const gpflash::MllOptzResult zero_fit = gpflash::select_hp_with_max_mll(zero_case.train_data, optz_opts);

    // The search region scales with the variance the mean leaves, so equal bounds show the mean was subtracted there.
    const double bound_err = rel_err(fixed_fit.optz_region.constraint_ub_vec, zero_fit.optz_region.constraint_ub_vec);
    // One fit's hyperparameters in both models.
    const auto calc_mll_of = [&fixed_fit](const TermCase& test_case) {
        return gpflash::eval_mll(test_case.train_data, fixed_fit.hp_val_struct, test_case.model_opts).mll;
    };
    const double mll_err = std::fabs(calc_mll_of(fixed_case) - calc_mll_of(zero_case));
    const bool pass = arma::approx_equal(fixed_fit.hp_beta_vec, kHpBetaVec, "absdiff", 0.0) && bound_err < kTolAltPath
            && mll_err < kTolSolve * std::fabs(calc_mll_of(zero_case));
    const std::string detail = "bounds " + format_err(bound_err) + "  mll " + format_err(mll_err);
    return report("fit", pass, detail.c_str());
}

#if GPFLASH_HAVE_POSTERIOR_CACHE
bool test_cache_round_trip(const bool has_fixed_weights) {
    TermCase test_case = make_case(false);
    if (has_fixed_weights) test_case.model_opts.hp_beta_fixed_vec = kHpBetaVec;
    const std::string path = std::string("test_mean_model_terms_") + (has_fixed_weights ? "fixed" : "solved") + ".h5";
    const gpflash::GpPosterior built = make_case_posterior(test_case);
    built.save_precompute(path);
    const gpflash::GpPosterior loaded =
            gpflash::load_posterior_verified(path, test_case.train_data, test_case.hp_val_struct, test_case.model_opts);

    const arma::mat X_post_mat = make_post_points();
    gpflash::PosteriorOptions post_opts;
    post_opts.return_mean_grad = true;
    post_opts.include_mean_model_var = true;
    const gpflash::PosteriorResult built_result = built.eval(X_post_mat, post_opts);
    const gpflash::PosteriorResult loaded_result = loaded.eval(X_post_mat, post_opts);
    const bool is_same_result = arma::approx_equal(
                                        built_result.mean_post_vec, loaded_result.mean_post_vec, "absdiff", 0.0)
            && arma::approx_equal(built_result.var_post_vec, loaded_result.var_post_vec, "absdiff", 0.0)
            && arma::approx_equal(built_result.d_mean_post_d_x_post_ndim_npost_mat,
                                  loaded_result.d_mean_post_d_x_post_ndim_npost_mat,
                                  "absdiff",
                                  0.0);

    const gpflash::ModelOptions loaded_opts = loaded.model_options();
    const arma::umat& power_mat = test_case.model_opts.mean_model_power_ndim_nterm_mat;
    const bool is_same_opts = arma::size(loaded_opts.mean_model_power_ndim_nterm_mat) == arma::size(power_mat)
            && arma::accu(loaded_opts.mean_model_power_ndim_nterm_mat != power_mat) == 0
            && loaded_opts.hp_beta_fixed_vec.n_elem == test_case.model_opts.hp_beta_fixed_vec.n_elem
            && arma::all(loaded_opts.hp_beta_fixed_vec == test_case.model_opts.hp_beta_fixed_vec);
    const gpflash::cache::CacheInfo cache_info = gpflash::cache::peek_info(path);
    const bool is_info_right =
            cache_info.n_mean_model_term == 3 && cache_info.has_fixed_mean_model_weights == has_fixed_weights;

    const auto rejects_opts = [&path, &test_case](const gpflash::ModelOptions& model_opts) {
        return rejects([&] {
            gpflash::load_posterior_verified(path, test_case.train_data, test_case.hp_val_struct, model_opts);
        });
    };
    gpflash::ModelOptions other_power_opts = test_case.model_opts;
    other_power_opts.mean_model_power_ndim_nterm_mat(2, 2) = 2;
    gpflash::ModelOptions other_weight_opts = test_case.model_opts;
    other_weight_opts.hp_beta_fixed_vec = 1.5 * kHpBetaVec;
    const bool is_refused = rejects_opts(other_power_opts) && rejects_opts(other_weight_opts);
    std::remove(path.c_str());

    const std::string name = std::string("cache_round_trip") + (has_fixed_weights ? " (given weights)" : "");
    const std::string detail = "result " + std::to_string(is_same_result) + "  options " + std::to_string(is_same_opts)
            + "  info " + std::to_string(is_info_right) + "  refused " + std::to_string(is_refused);
    return report(name.c_str(), is_same_result && is_same_opts && is_info_right && is_refused, detail.c_str());
}
#endif

bool test_symmetry() {
    // The mirror flips x_1 and x_2, so x_1 x_2 is even and x_0^2 x_2 is odd.
    TermCase test_case = make_case(false);
    gpflash::ModelOptions& model_opts = test_case.model_opts;
    model_opts.symmetry_spec.mirror_sign_vec = {1.0, -1.0, -1.0};
    model_opts.mean_model_degree_vec = {0};
    const arma::umat even_power_mat = arma::uvec{0, 1, 1};
    const arma::umat odd_power_mat = arma::uvec{2, 0, 1};
    const arma::mat X_post_mat = make_post_points();
    const arma::mat X_mirror_mat = arma::diagmat(model_opts.symmetry_spec.mirror_sign_vec) * X_post_mat;
    double err = 0.0;
    bool is_refused = true;
    for (const bool is_even : {true, false}) {
        model_opts.symmetry_spec.is_even_symmetry = is_even;
        model_opts.mean_model_power_ndim_nterm_mat = is_even ? odd_power_mat : even_power_mat;
        is_refused = is_refused && rejects([&] { make_case_posterior(test_case); });
        model_opts.mean_model_power_ndim_nterm_mat = is_even ? even_power_mat : odd_power_mat;
        const gpflash::GpPosterior posterior = make_case_posterior(test_case);
        const double parity_sign = is_even ? 1.0 : -1.0;
        err = std::max(
                err,
                rel_err(posterior.eval(X_mirror_mat).mean_post_vec,
                        parity_sign * posterior.eval(X_post_mat).mean_post_vec));
    }
    return report("symmetry", is_refused && err < kTolAltPath, format_err(err).c_str());
}

bool test_refusals() {
    const TermCase test_case = make_case(false);
    const auto refuses = [&test_case](const arma::umat& power_mat, const arma::vec& hp_beta_fixed_vec) {
        TermCase bad_case = test_case;
        bad_case.model_opts.mean_model_power_ndim_nterm_mat = power_mat;
        bad_case.model_opts.hp_beta_fixed_vec = hp_beta_fixed_vec;
        return rejects([&] { make_case_posterior(bad_case); });
    };
    const arma::umat one_term_mat = arma::uvec{0, 1, 1};
    const bool is_refused = refuses(arma::uvec{1, 1}, {})       // one row short
            && refuses(arma::uvec{3, 0, 0}, {})                 // above the largest power
            && refuses(arma::uvec{0, 0, 0}, {})                 // the constant
            && refuses(arma::uvec{0, 1, 0}, {})                 // mean_model_degree_vec's x_1
            && refuses(arma::umat{{1, 1}, {1, 1}, {0, 0}}, {})  // the same product twice
            && refuses(one_term_mat, {0.5})                     // one weight short
            && refuses(one_term_mat, {0.5, arma::datum::nan});
    const bool is_accepted = !refuses(one_term_mat, {}) && !refuses(one_term_mat, {0.5, 0.2});

    // Given weights need no more points than basis functions; solved ones do.
    TermCase few_case = test_case;
    few_case.train_data.X_ndim_ntrain_mat = few_case.train_data.X_ndim_ntrain_mat.head_cols(2).eval();
    few_case.train_data.f_val_train_vec = few_case.train_data.f_val_train_vec.head(2).eval();
    const bool is_few_refused = rejects([&] { make_case_posterior(few_case); });
    few_case.model_opts.hp_beta_fixed_vec = kHpBetaVec;
    const bool is_few_accepted = accepts([&] { make_case_posterior(few_case); });
    return report("refusals", is_refused && is_accepted && is_few_refused && is_few_accepted);
}

// The mean 1, x_0, x_1^2 on inputs moved by 2^20, about 1e6 times their spread, where x_1 stays: moving it would change
// what x_1^2 can fit. Or, with are_terms_shared, 1, x_0, x_2, x_0^2, x_0 x_2 on inputs moved by 2^8, whose products are
// nearly dependent on x_0 and x_2 as well as on the constant. The points are on a grid that both positions represent
// exactly, and the last two weights are the same in both.
bool test_far_from_zero(const char* name, const bool are_terms_shared) {
    TermCase near_case = make_case(/*has_f_grad=*/false);
    const double grid = std::ldexp(1.0, -20);
    near_case.train_data.X_ndim_ntrain_mat = grid * arma::round(near_case.train_data.X_ndim_ntrain_mat / grid);
    near_case.model_opts = gpflash::ModelOptions();
    near_case.model_opts.kernel_spec = gpflash::kernel::KernelId::SqExp;
    near_case.model_opts.mean_model_degree_vec = {1, 2, 0};
    if (are_terms_shared) {
        near_case.model_opts.mean_model_degree_vec = {1, 0, 1};
        near_case.model_opts.mean_model_power_ndim_nterm_mat = {{2, 1}, {0, 0}, {0, 1}};
    }
    TermCase far_case = near_case;
    const double offset = std::ldexp(1.0, are_terms_shared ? 8 : 20);
    const arma::vec offset_vec = {offset, 0.0, -offset};
    far_case.train_data.X_ndim_ntrain_mat.each_col() += offset_vec;

    std::mt19937_64 rng(8);
    arma::mat X_near_ndim_npost_mat = grid * arma::round(draw_uniform_mat(rng, kNdim, 5) / grid);
    arma::mat X_far_ndim_npost_mat = X_near_ndim_npost_mat;
    X_far_ndim_npost_mat.each_col() += offset_vec;
    gpflash::PosteriorOptions post_opts;
    post_opts.include_mean_model_var = true;
    const gpflash::PosteriorResult near_result = make_case_posterior(near_case).eval(X_near_ndim_npost_mat, post_opts);
    const gpflash::PosteriorResult far_result = make_case_posterior(far_case).eval(X_far_ndim_npost_mat, post_opts);
    const gpflash::MllResult near_mll =
            gpflash::eval_mll(near_case.train_data, near_case.hp_val_struct, near_case.model_opts);
    const gpflash::MllResult far_mll =
            gpflash::eval_mll(far_case.train_data, far_case.hp_val_struct, far_case.model_opts);

    const double err = std::max(
            {std::abs(far_mll.mll - near_mll.mll) / std::abs(near_mll.mll),
             rel_err(far_mll.hp_beta_vec.tail(2).eval(), near_mll.hp_beta_vec.tail(2).eval()),
             rel_err(far_result.mean_post_vec, near_result.mean_post_vec),
             rel_err(far_result.var_post_vec, near_result.var_post_vec)});
    // Rounding, on numbers up to 1e6 times those near zero.
    constexpr double kTolFar = 1e-6;
    return report(name, err < kTolFar, format_err(err).c_str());
}

// x_2 is 0.7 at every point, so the columns x_2 and x_2^2 are multiples of the constant, and x_0 x_2 of x_0.
bool test_constant_input() {
    TermCase without_case = make_case(/*has_f_grad=*/false);
    without_case.train_data.X_ndim_ntrain_mat.row(2).fill(0.7);
    without_case.model_opts = gpflash::ModelOptions();
    without_case.model_opts.kernel_spec = gpflash::kernel::KernelId::SqExp;
    without_case.model_opts.mean_model_degree_vec = {1, 0, 0};
    TermCase with_case = without_case;
    with_case.model_opts.mean_model_degree_vec = {1, 0, 1};
    with_case.model_opts.mean_model_power_ndim_nterm_mat = {{0, 1}, {0, 0}, {2, 1}};

    std::mt19937_64 rng(9);
    arma::mat X_ndim_npost_mat = draw_uniform_mat(rng, kNdim, 5);
    X_ndim_npost_mat.row(2).fill(0.7);
    const arma::vec without_mean_vec = make_case_posterior(without_case).eval(X_ndim_npost_mat).mean_post_vec;
    const arma::vec with_mean_vec = make_case_posterior(with_case).eval(X_ndim_npost_mat).mean_post_vec;
    const double err = rel_err(with_mean_vec, without_mean_vec);
    // The nugget, of order 1 / cond_max.
    constexpr double kTolNugget = 1e-7;
    return report("constant_input", err < kTolNugget, format_err(err).c_str());
}

}  // namespace

int main() {
    std::printf("== GpFlash mean model products and given weights ==\n");
    bool ok = true;
    ok &= test_basis_vs_reference();
    for (const bool has_f_grad : {false, true}) {
        ok &= test_fixed_vs_subtracted(has_f_grad);
        ok &= test_solved_weights(has_f_grad);
        ok &= test_grad_vs_fd(has_f_grad);
    }
    ok &= test_fit();
#if GPFLASH_HAVE_POSTERIOR_CACHE
    ok &= test_cache_round_trip(/*has_fixed_weights=*/false);
    ok &= test_cache_round_trip(/*has_fixed_weights=*/true);
#endif
    ok &= test_symmetry();
    ok &= test_far_from_zero("far_from_zero", /*are_terms_shared=*/false);
    ok &= test_far_from_zero("far_from_zero_shared_terms", /*are_terms_shared=*/true);
    ok &= test_constant_input();
    ok &= test_refusals();

    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return ok ? 0 : 1;
}
