// The include_noise options: the variance of a new measurement rather than of the target function. What this file
// asserts, each behavior in its own function:
//
//   1) mll_chain_rule     log p(f_data, y_new) = log p(f_data) + log N(y_new; mean, var): the MLL of the data with one
//                         more measurement gives the variance that measurement must have, without the posterior's own
//                         formula. It is the variance with the noise, and not the one without
//   2) eval               every variance gains the noise variance; the mean and the gradients do not change
//   3) joint_posterior    so does each covariance's diagonal, with shared points and in blocks, and nothing else; the
//                         gradient does not change
//   4) samples            samples of new measurements, from given standard normals, are the mean plus the factor of the
//                         covariance with the noise times them
//   5) other_noise        noise-free data add 0; a noise variance per training point is refused
#include <armadillo>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "GpFlashTestSupport.hpp"
#include "gpflash/posterior_build/PosteriorBuild.hpp"  // make_posterior
#include "gpflash/training/EvalMll.hpp"                // eval_mll

using gpflash::kernel::KernelId;
using gpflash_test::draw_normal;
using gpflash_test::format_err;
using gpflash_test::rejects;
using gpflash_test::report;

namespace {

constexpr int kNdim = 2;
constexpr int kNtrain = 15;
constexpr double kSig2FVal = 0.04;
constexpr double kTolSameValues = 1e-12;  // a sum or difference of the same numbers, rounded
constexpr double kTolMll = 1e-9;          // two factorizations of matrices with condition numbers of order 1e2

arma::mat make_points(const arma::uword n_point, const unsigned seed) {
    std::mt19937_64 rng(seed);
    arma::mat X_ndim_npoint_mat(kNdim, n_point);
    for (double& x_val : X_ndim_npoint_mat) x_val = draw_normal(rng);
    return X_ndim_npoint_mat;
}

arma::vec calc_f_val_vec(const arma::mat& X_ndim_npoint_mat) {
    return arma::sin(X_ndim_npoint_mat.row(0).t()) + 0.5 * X_ndim_npoint_mat.row(1).t();
}

gpflash::HpVal make_hp_val() {
    gpflash::HpVal hp_val_struct;
    hp_val_struct.hp_gamma_vec = {0.9, 0.7};
    hp_val_struct.hp_sig2_k = 1.8;
    return hp_val_struct;
}

gpflash::GpPosterior make_test_posterior(const gpflash::NoiseSpec& sig2_f_val) {
    const arma::mat X_ndim_ntrain_mat = make_points(kNtrain, 1);
    gpflash::ModelOptions model_opts;
    model_opts.kernel_spec = KernelId::Matern52;
    return gpflash::make_posterior(
            gpflash_test::make_train_data(X_ndim_ntrain_mat, calc_f_val_vec(X_ndim_ntrain_mat), sig2_f_val),
            make_hp_val(),
            model_opts);
}

bool test_mll_chain_rule(const char* name) {
    // Without a mean model, whose weights each MLL would estimate from its own data.
    gpflash::ModelOptions model_opts;
    model_opts.kernel_spec = KernelId::Matern52;
    model_opts.has_mean_model_constant = false;
    model_opts.cond_max = 1e13;  // so that the nugget, which depends on the number of points, is rounding
    const arma::mat X_all_mat = make_points(kNtrain + 1, 1);
    arma::vec f_val_all_vec = calc_f_val_vec(X_all_mat);
    f_val_all_vec(kNtrain) += 0.3;
    const gpflash::HpVal hp_val_struct = make_hp_val();
    const gpflash::TrainingData train_data =
            gpflash_test::make_train_data(X_all_mat.head_cols(kNtrain), f_val_all_vec.head(kNtrain), kSig2FVal);
    const double log_density =
            gpflash::eval_mll(
                    gpflash_test::make_train_data(X_all_mat, f_val_all_vec, kSig2FVal), hp_val_struct, model_opts)
                    .mll
            - gpflash::eval_mll(train_data, hp_val_struct, model_opts).mll;

    const gpflash::GpPosterior posterior = gpflash::make_posterior(train_data, hp_val_struct, model_opts);
    const auto calc_log_density_err = [&](const bool include_noise) {
        gpflash::PosteriorOptions post_opts;
        post_opts.include_noise = include_noise;
        const gpflash::PosteriorResult result = posterior.eval(arma::vec(X_all_mat.col(kNtrain)), post_opts);
        const double var_post = result.var_post_vec(0);
        const double residual = f_val_all_vec(kNtrain) - result.mean_post_vec(0);
        return std::abs(
                -0.5 * (std::log(2.0 * arma::datum::pi * var_post) + residual * residual / var_post) - log_density);
    };
    const double err = calc_log_density_err(true);
    const double err_without_noise = calc_log_density_err(false);
    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "with the noise %s  without it %s",
            format_err(err).c_str(),
            format_err(err_without_noise).c_str());
    return report(name, err < kTolMll && err_without_noise > 1e-2, detail);
}

bool test_eval(const char* name) {
    const gpflash::GpPosterior posterior = make_test_posterior(kSig2FVal);
    const arma::mat X_ndim_npost_mat = make_points(6, 2);
    gpflash::PosteriorOptions post_opts;
    post_opts.return_mean_grad = true;
    post_opts.return_var_grad = true;
    const gpflash::PosteriorResult result = posterior.eval(X_ndim_npost_mat, post_opts);
    post_opts.include_noise = true;
    const gpflash::PosteriorResult noise_result = posterior.eval(X_ndim_npost_mat, post_opts);
    const gpflash::PosteriorResult noise_one_result = posterior.eval(arma::vec(X_ndim_npost_mat.col(0)), post_opts);
    const double err = std::max(
            arma::abs(noise_result.var_post_vec - result.var_post_vec - kSig2FVal).max(),
            std::abs(noise_one_result.var_post_vec(0) - noise_result.var_post_vec(0)));
    const bool is_rest_same = arma::approx_equal(noise_result.mean_post_vec, result.mean_post_vec, "absdiff", 0.0)
            && arma::approx_equal(noise_result.d_mean_post_d_x_post_ndim_npost_mat,
                                  result.d_mean_post_d_x_post_ndim_npost_mat,
                                  "absdiff",
                                  0.0)
            && arma::approx_equal(noise_result.d_var_post_d_x_post_ndim_npost_mat,
                                  result.d_var_post_d_x_post_ndim_npost_mat,
                                  "absdiff",
                                  0.0);
    // The mean alone has no variance to add to.
    post_opts.return_var = false;
    const bool is_var_empty = posterior.eval(X_ndim_npost_mat, post_opts).var_post_vec.is_empty();
    return report(name, err < kTolSameValues && is_rest_same && is_var_empty, format_err(err).c_str());
}

bool test_joint_posterior(const char* name) {
    constexpr arma::uword kNShared = 2, kNJoint = 3, kNGroup = 2;
    const gpflash::GpPosterior posterior = make_test_posterior(kSig2FVal);
    const arma::mat X_shared_mat = make_points(kNShared, 3);
    const arma::mat X_joint_mat = make_points(kNJoint * kNGroup, 4);
    const arma::cube X_joint_cube(X_joint_mat.memptr(), kNdim, kNJoint, kNGroup);
    gpflash::JointPosteriorOptions joint_post_opts;
    const gpflash::JointPosteriorEval joint_eval =
            posterior.eval_joint_post(X_shared_mat, X_joint_cube, joint_post_opts);
    joint_post_opts.include_noise = true;
    const gpflash::JointPosteriorEval noise_eval =
            posterior.eval_joint_post(X_shared_mat, X_joint_cube, joint_post_opts);
    joint_post_opts.return_cov_blocks = true;
    const gpflash::JointPosteriorEval block_eval =
            posterior.eval_joint_post(X_shared_mat, X_joint_cube, joint_post_opts);

    double err = 0.0;
    const arma::span shared_span(0, kNShared - 1), joint_span(kNShared, kNShared + kNJoint - 1);
    for (arma::uword i_group = 0; i_group < kNGroup; ++i_group) {
        const arma::mat cov_mat = joint_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(i_group);
        const arma::mat noise_cov_mat = noise_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(i_group);
        const arma::mat noise_mat = kSig2FVal * arma::eye(cov_mat.n_rows, cov_mat.n_cols);
        err = std::max(err, arma::abs(noise_cov_mat - cov_mat - noise_mat).max());
        // In blocks, the nugget is apart.
        arma::mat no_nugget_cov_mat = noise_cov_mat;
        no_nugget_cov_mat.diag() -= noise_eval.result().cov_eta_vec(i_group);
        err = std::max(
                {err,
                 arma::abs(
                         block_eval.result().cov_shared_nshared_nshared_mat
                         - no_nugget_cov_mat(shared_span, shared_span))
                         .max(),
                 arma::abs(
                         block_eval.result().cov_joint_njoint_njoint_ngroup_cube.slice(i_group)
                         - no_nugget_cov_mat(joint_span, joint_span))
                         .max()});
    }

    const arma::mat d_obj_d_mean_mat(kNShared + kNJoint, kNGroup, arma::fill::ones);
    const arma::cube d_obj_d_cov_cube(kNShared + kNJoint, kNShared + kNJoint, kNGroup, arma::fill::ones);
    const gpflash::JointPosteriorGrad grad = joint_eval.calc_d_obj_d_x_post(d_obj_d_mean_mat, d_obj_d_cov_cube);
    const gpflash::JointPosteriorGrad noise_grad = noise_eval.calc_d_obj_d_x_post(d_obj_d_mean_mat, d_obj_d_cov_cube);
    const bool is_grad_same = arma::approx_equal(
                                      noise_grad.d_obj_d_x_shared_ndim_nshared_mat,
                                      grad.d_obj_d_x_shared_ndim_nshared_mat,
                                      "absdiff",
                                      0.0)
            && arma::approx_equal(noise_grad.d_obj_d_x_post_ndim_njoint_ngroup_cube,
                                  grad.d_obj_d_x_post_ndim_njoint_ngroup_cube,
                                  "absdiff",
                                  0.0);
    return report(name, err < kTolSameValues && is_grad_same, format_err(err).c_str());
}

bool test_samples(const char* name) {
    const gpflash::GpPosterior posterior = make_test_posterior(kSig2FVal);
    const arma::mat X_ndim_npost_mat = make_points(4, 5);
    const arma::mat std_normal_mat = arma::reshape(make_points(6, 6), 4, 3);
    gpflash::JointPosteriorOptions joint_post_opts;
    joint_post_opts.include_noise = true;
    const gpflash::JointPosteriorEval joint_eval = posterior.eval_joint_post(X_ndim_npost_mat, joint_post_opts);
    arma::mat expected_mat =
            arma::chol(joint_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(0), "lower") * std_normal_mat;
    expected_mat.each_col() += joint_eval.result().mean_ngrouppoint_ngroup_mat.col(0);
    gpflash::PosteriorSampleOptions post_sample_opts;
    post_sample_opts.include_noise = true;
    const double err =
            arma::abs(posterior.calc_sample_post_mat(X_ndim_npost_mat, std_normal_mat, post_sample_opts) - expected_mat)
                    .max();
    return report(name, err < kTolSameValues, format_err(err).c_str());
}

bool test_other_noise(const char* name) {
    const arma::mat X_ndim_npost_mat = make_points(3, 7);
    gpflash::PosteriorOptions post_opts;
    post_opts.include_noise = true;
    gpflash::JointPosteriorOptions joint_post_opts;
    joint_post_opts.include_noise = true;

    const gpflash::GpPosterior noise_free_posterior = make_test_posterior(0.0);
    const bool is_noise_free_same = arma::approx_equal(
            noise_free_posterior.eval(X_ndim_npost_mat, post_opts).var_post_vec,
            noise_free_posterior.eval(X_ndim_npost_mat).var_post_vec,
            "absdiff",
            0.0);

    const gpflash::GpPosterior per_point_posterior =
            make_test_posterior(arma::vec(arma::linspace(0.01, 0.05, kNtrain)));
    const bool is_refused = rejects([&] { per_point_posterior.eval(X_ndim_npost_mat, post_opts); })
            && rejects([&] { per_point_posterior.eval_joint_post(X_ndim_npost_mat, joint_post_opts); });
    return report(name, is_noise_free_same && is_refused);
}

}  // namespace

int main() {
    std::printf("== GpFlash prediction noise ==\n");
    bool ok = true;
    ok &= test_mll_chain_rule("mll_chain_rule");
    ok &= test_eval("eval");
    ok &= test_joint_posterior("joint_posterior");
    ok &= test_samples("samples");
    ok &= test_other_noise("other_noise");
    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return ok ? 0 : 1;
}
