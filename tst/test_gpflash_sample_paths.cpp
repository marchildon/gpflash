// GpPosterior::make_sample_paths: functions drawn from the posterior. What this file asserts, each behavior in its own
// function:
//
//   1) spectral_draws        each kernel's frequencies have its characteristic function, E[cos(omega^T r)] = k(r), and
//                            the gamma draws behind them have the gamma's mean and variance
//   2) paths_converge        the paths' mean is the posterior mean, and their covariance the posterior's up to the
//                            Fourier features' error
//   3) paths_meet_the_data   without noise, every path passes through the training values within the nugget's spread
//   4) gradient_vs_fd        each path's gradient is its finite difference, with a mean model and under a mirror
//   5) symmetry              an odd model's paths are odd and an even model's even, exactly
//   6) eval_vs_paired        every path at every point is each point on its own path; a seed gives the same paths
//   7) blocks_match          many points, which go in blocks, give what the same points give a few at a time
//   8) refusals              no paths for a kernel without a spectral draw, alone or in a sum; bad counts and indices
//   9) nugget_noise          each row's nugget plus noise is Sigma's diagonal less the signal's
//
// 2), 3) and 4) also run on sums and products of kernels and on data with gradients, where the paths' gradients meet
// the training gradients.
#include <armadillo>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "GpFlashKernelReference.hpp"
#include "GpFlashKernelSumTestSupport.hpp"
#include "GpFlashTestSupport.hpp"
#include "gpflash/core/RandomDraw.hpp"                      // draw_gamma_val, draw_std_normal_val
#include "gpflash/posterior_build/PosteriorBuild.hpp"       // make_posterior
#include "gpflash/posterior_eval/GpPosterior.hpp"           // GpPosterior
#include "gpflash/posterior_eval/PosteriorSamplePaths.hpp"  // calc_row_nugget_noise_vec

using gpflash::kernel::KernelId;
using gpflash_test::draw_normal;
using gpflash_test::format_err;
using gpflash_test::ModelCase;
using gpflash_test::report;

namespace {

constexpr int kNdim = 2;
constexpr int kNtrain = 15;
constexpr double kZMax = 5.0;  // standard errors a statistical check allows
// The same for the largest of a few thousand draws, as a whole matrix of paths at the training points is, whose
// expected maximum is near 3.5.
constexpr double kZMaxOfMany = 6.0;

gpflash::TrainingData make_train_data(const double sig2_f_val, const unsigned seed) {
    std::mt19937_64 rng(seed);
    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat.set_size(kNdim, kNtrain);
    for (double& x_val : train_data.X_ndim_ntrain_mat) x_val = draw_normal(rng);
    train_data.f_val_train_vec =
            arma::sin(train_data.X_ndim_ntrain_mat.row(0).t()) + 0.5 * train_data.X_ndim_ntrain_mat.row(1).t();
    train_data.sig2_f_val = sig2_f_val;
    return train_data;
}

gpflash::HpVal make_hp_val(const KernelId kernel_id) {
    gpflash::HpVal hp_val_struct;
    hp_val_struct.hp_gamma_vec = {0.9, 0.7};
    hp_val_struct.hp_sig2_k = 1.8;
    if (kernel_id == KernelId::RatQuad) hp_val_struct.hp_kern_extra_vec = {gpflash_test::kRatQuadHpRho};
    return hp_val_struct;
}

// A noisy model with a linear mean model, or an odd or even mirror in the first dimension.
enum class TestModel { LinearMean, Odd, Even };

gpflash::GpPosterior make_test_posterior(
        const KernelId kernel_id, const TestModel test_model = TestModel::LinearMean, const double sig2_f_val = 0.01) {
    gpflash::TrainingData train_data = make_train_data(sig2_f_val, 11);
    gpflash::ModelOptions model_opts;
    model_opts.kernel_spec = kernel_id;
    if (test_model == TestModel::LinearMean) {
        model_opts.mean_model_degree_vec = {1};
    } else {
        model_opts.symmetry_spec.mirror_sign_vec = {-1.0, 1.0};
        model_opts.symmetry_spec.is_even_symmetry = test_model == TestModel::Even;
        model_opts.has_mean_model_constant = test_model == TestModel::Even;
        train_data.f_val_train_vec = test_model == TestModel::Even
                ? arma::vec(arma::cos(train_data.X_ndim_ntrain_mat.row(0).t()))
                : arma::vec(arma::sin(train_data.X_ndim_ntrain_mat.row(0).t()));
    }
    return gpflash::make_posterior(train_data, make_hp_val(kernel_id), model_opts);
}

// Sums and products of kernels, and one kernel, with values alone and with gradients, with and without a symmetry.
std::vector<ModelCase> make_path_model_cases() {
    const gpflash_test::KernelSumCase product_case = gpflash_test::make_matern_plus_product_case();
    const gpflash_test::KernelSumCase shared_input_case = gpflash_test::make_shared_input_case();
    const std::vector<gpflash_test::SymmetryCase> symmetry_case_vec = gpflash_test::make_kernel_sum_symmetry_cases();
    const std::vector<gpflash_test::DerCase> der_case_vec = gpflash_test::make_der_cases(product_case);
    gpflash_test::KernelSumCase matern_case;
    matern_case.label = "matern_5_2";
    matern_case.kernel_spec = KernelId::Matern52;
    matern_case.hp_val_struct.hp_gamma_vec = {0.6, 0.9, 0.8};
    gpflash_test::KernelSumCase periodic_case;
    periodic_case.label = "periodic";
    periodic_case.kernel_spec = KernelId::Periodic;
    periodic_case.hp_val_struct.hp_gamma_vec = {0.11, 0.13, 0.09};
    periodic_case.hp_val_struct.hp_kern_extra_vec = {0.8, 0.6, 0.9};

    std::vector<ModelCase> model_case_vec = {
            {"", product_case, symmetry_case_vec[0], der_case_vec[0]},
            {"", product_case, symmetry_case_vec[1], der_case_vec[2]},
            {"", shared_input_case, symmetry_case_vec[0], der_case_vec[1]},
            {"", shared_input_case, symmetry_case_vec[2], der_case_vec[0]},
            {"", matern_case, symmetry_case_vec[0], der_case_vec[2]},
            {"", matern_case, symmetry_case_vec[2], der_case_vec[1]},
            {"", periodic_case, symmetry_case_vec[0], der_case_vec[0]},
            {"", periodic_case, symmetry_case_vec[1], der_case_vec[1]}};
    for (ModelCase& model_case : model_case_vec)
        model_case.label =
                model_case.sum_case.label + ", " + model_case.symmetry_case.label + ", " + model_case.der_case.label;
    return model_case_vec;
}

gpflash::GpPosterior make_case_posterior(const ModelCase& model_case, const double sig2_f_val) {
    return gpflash::make_posterior(
            gpflash_test::make_kernel_sum_train_data(model_case.der_case, sig2_f_val),
            gpflash_test::make_hp_val(model_case),
            gpflash_test::make_model_opts(model_case));
}

arma::mat make_points(const arma::uword n_point, const unsigned seed, const int n_dim = kNdim) {
    std::mt19937_64 rng(seed);
    arma::mat X_ndim_npoint_mat(n_dim, n_point);
    for (double& x_val : X_ndim_npoint_mat) x_val = draw_normal(rng);
    return X_ndim_npoint_mat;
}

gpflash::SamplePathOptions make_sample_path_opts(const int n_fourier_term) {
    gpflash::SamplePathOptions sample_path_opts;
    sample_path_opts.n_fourier_term = n_fourier_term;
    return sample_path_opts;
}

bool test_spectral_draws(const char* name) {
    constexpr int n_draw = 200000;
    const arma::vec r_sq_norm_vec = {0.25, 1.0, 4.0};
    const double hp_rho = gpflash_test::kRatQuadHpRho;
    // Periodic's features lie on circles, where it is the squared exponential.
    const KernelId kernel_ids[] = {
            KernelId::SqExp, KernelId::Matern52, KernelId::Matern32, KernelId::RatQuad, KernelId::Periodic};
    // The characteristic function along one axis: E[cos(omega_1 r)] with r = ||rdot_vec||, since the frequencies are
    // isotropic.
    double z_max = 0.0;
    for (const KernelId kernel_id : kernel_ids) {
        const gpflash::kernel::KernelBase& kern_fun = gpflash::kernel::kernel_by_id(kernel_id);
        std::mt19937_64 rng(7);
        arma::vec freq_vec(n_draw);
        for (double& freq_val : freq_vec)
            freq_val = std::sqrt(kern_fun.draw_spectral_var(rng, &hp_rho)) * gpflash::detail::draw_std_normal_val(rng);
        for (const double r_sq_norm : r_sq_norm_vec) {
            const arma::vec cos_vec = arma::cos(freq_vec * std::sqrt(r_sq_norm));
            const double std_err = arma::stddev(cos_vec) / std::sqrt(static_cast<double>(n_draw));
            const double kern_val_ref = gpflash_test::calc_kern_val_ref(kernel_id, r_sq_norm, &hp_rho);
            z_max = std::max(z_max, std::abs(arma::mean(cos_vec) - kern_val_ref) / std_err);
        }
    }
    // The gamma draws: mean shape, variance shape, below and above the shape-1 branch.
    double gamma_z_max = 0.0;
    for (const double shape : {0.4, 1.7, 2.5}) {
        std::mt19937_64 rng(8);
        arma::vec gamma_vec(n_draw);
        for (double& gamma_val : gamma_vec) gamma_val = gpflash::detail::draw_gamma_val(rng, shape);
        // Standard errors: sqrt(shape / n) for the mean, sqrt((m4 - shape^2) / n), m4 = 3 shape^2 + 6 shape, for the
        // variance.
        const double n_val = static_cast<double>(n_draw);
        gamma_z_max = std::max(
                {gamma_z_max,
                 std::abs(arma::mean(gamma_vec) - shape) / std::sqrt(shape / n_val),
                 std::abs(arma::var(gamma_vec) - shape) / std::sqrt((2.0 * shape * shape + 6.0 * shape) / n_val)});
    }
    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "max z: frequencies %.2f  gamma %.2f", z_max, gamma_z_max);
    return report(name, z_max < kZMax && gamma_z_max < kZMax, detail);
}

bool test_paths_converge(const char* name, const gpflash::GpPosterior& posterior) {
    const int n_dim = posterior.n_dim();
    const arma::mat X_ndim_npost_mat = make_points(4, 21, n_dim);
    const int n_path = 2000, n_fourier_term = 1024;
    const arma::mat path_val_npost_npath_mat =
            posterior.make_sample_paths(n_path, 5, make_sample_path_opts(n_fourier_term)).eval(X_ndim_npost_mat);
    gpflash::JointPosteriorOptions joint_post_opts;
    joint_post_opts.keep_grad_data = false;
    joint_post_opts.add_cov_nugget = false;
    const gpflash::JointPosteriorEval joint_post_eval =
            posterior.eval_joint_post(arma::cube(X_ndim_npost_mat.memptr(), n_dim, 4, 1), joint_post_opts);
    const arma::vec mean_vec = joint_post_eval.result().mean_ngrouppoint_ngroup_mat.col(0);
    const arma::mat cov_mat = joint_post_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(0);

    // The mean: each in standard errors of the sample mean, sqrt(C_aa / n).
    const double n_val = static_cast<double>(n_path);
    const arma::vec path_mean_vec = arma::mean(path_val_npost_npath_mat, 1);
    const double mean_z = arma::max(arma::abs(path_mean_vec - mean_vec) / arma::sqrt(cov_mat.diag() / n_val));
    // The covariance: the sample's standard error, sqrt((C_ab^2 + C_aa C_bb) / n), plus the features' error in the
    // prior covariance, at most sqrt(2 / n_fourier_term) of sigma_k^2 (one standard deviation of the mean of
    // n_fourier_term terms 2 cos(.) cos(.)).
    const arma::mat path_cov_mat = arma::cov(path_val_npost_npath_mat.t());
    const double feature_err = std::sqrt(2.0 / n_fourier_term) * posterior.hp_sig2_k();
    double cov_z = 0.0;
    for (arma::uword i_a = 0; i_a < 4; ++i_a)
        for (arma::uword i_b = 0; i_b < 4; ++i_b) {
            const double sample_err =
                    std::sqrt((cov_mat(i_a, i_b) * cov_mat(i_a, i_b) + cov_mat(i_a, i_a) * cov_mat(i_b, i_b)) / n_val);
            cov_z = std::max(cov_z, std::abs(path_cov_mat(i_a, i_b) - cov_mat(i_a, i_b)) / (sample_err + feature_err));
        }
    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "max z: mean %.2f  cov %.2f", mean_z, cov_z);
    return report(name, mean_z < kZMax && cov_z < kZMax, detail);
}

bool test_paths_meet_the_data(const char* name) {
    const gpflash::GpPosterior posterior = make_test_posterior(KernelId::SqExp, TestModel::LinearMean, 0.0);
    const gpflash::TrainingData train_data = make_train_data(0.0, 11);
    const arma::mat path_val_ntrain_npath_mat =
            posterior.make_sample_paths(200, 3, make_sample_path_opts(256)).eval(train_data.X_ndim_ntrain_mat);
    // path(X) - mean(X) = -eps + D Sigma^-1 (f(X) + eps), of the order of the nugget's standard deviation sqrt(D).
    const arma::vec mean_train_vec = posterior.eval(train_data.X_ndim_ntrain_mat).mean_post_vec;
    const arma::vec nugget_stddev_vec = arma::sqrt(posterior.calc_leave_one_out().nugget_noise_vec);
    arma::mat z_mat = path_val_ntrain_npath_mat;
    z_mat.each_col() -= mean_train_vec;
    z_mat.each_col() /= nugget_stddev_vec;
    // Far from the data, the paths spread by about the prior's standard deviation, sigma_k: one point, across paths.
    const double far_spread = arma::stddev(arma::vectorise(
            posterior.make_sample_paths(200, 3, make_sample_path_opts(256)).eval(arma::mat(kNdim, 1).fill(30.0))));
    const double z_max = arma::abs(z_mat).max();
    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "max |path - mean| %.2f nugget sd (%.1e)  spread far away %.2f",
            z_max,
            nugget_stddev_vec.max(),
            far_spread);
    return report(name, z_max < kZMaxOfMany && far_spread > 0.5 * std::sqrt(posterior.hp_sig2_k()), detail);
}

// Without noise, every path passes through the training values and gradients, within the nugget's spread of each row
// about the posterior mean's.
bool test_paths_meet_the_gradients(const char* name) {
    constexpr int kNPath = 50;
    double z_max = 0.0, sd_max = 0.0;
    for (const ModelCase& model_case : make_path_model_cases()) {
        if (model_case.der_case.n_der == 0) continue;
        const gpflash::TrainingData train_data = gpflash_test::make_kernel_sum_train_data(model_case.der_case, 0.0);
        const gpflash::ModelOptions model_opts = gpflash_test::make_model_opts(model_case);
        const gpflash::cache::PosteriorContents post_contents = gpflash::detail::build_posterior_precompute(
                *gpflash::kernel::make_model_kernel(model_opts.kernel_spec, gpflash_test::kKernSumNdim),
                train_data,
                gpflash_test::make_hp_val(model_case),
                model_opts);
        const gpflash::GpPosterior posterior(post_contents);
        const arma::vec sd_nrow_vec = arma::sqrt(gpflash::detail::calc_row_nugget_noise_vec(
                *gpflash::kernel::make_model_kernel(model_opts.kernel_spec, gpflash_test::kKernSumNdim),
                post_contents.post_precompute,
                post_contents.post_model_info));
        const gpflash::KernMatRowLayout& layout = post_contents.post_precompute.kern_mat_row_layout;
        const gpflash::PosteriorSamplePaths sample_paths =
                posterior.make_sample_paths(kNPath, 3, make_sample_path_opts(256));
        const arma::mat X_wder_mat = train_data.X_ndim_ntrain_mat.head_cols(layout.n_train_w_der);
        gpflash::PosteriorOptions post_opts;
        post_opts.return_mean_grad = true;
        const gpflash::PosteriorResult mean_result = posterior.eval(X_wder_mat, post_opts);
        for (arma::uword i_path = 0; i_path < kNPath; ++i_path) {
            const gpflash::SamplePathResult path_result = sample_paths.eval_paired(
                    X_wder_mat, arma::uvec(X_wder_mat.n_cols).fill(i_path), /*return_grad=*/true);
            for (int i_train = 0; i_train < layout.n_train_w_der; ++i_train) {
                const int idx_val_row = layout.idx_val_row(i_train);
                z_max = std::max(
                        z_max,
                        std::abs(path_result.path_val_vec(i_train) - mean_result.mean_post_vec(i_train))
                                / sd_nrow_vec(idx_val_row));
                for (int i_der = 0; i_der < layout.n_der; ++i_der)
                    z_max = std::max(
                            z_max,
                            std::abs(
                                    path_result.d_path_val_d_x_post_ndim_npost_mat(i_der, i_train)
                                    - mean_result.d_mean_post_d_x_post_ndim_npost_mat(i_der, i_train))
                                    / sd_nrow_vec(idx_val_row + 1 + i_der));
            }
        }
        sd_max = std::max(sd_max, sd_nrow_vec.max());
    }
    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "max |path - mean| %.2f nugget sd (at most %.1e)", z_max, sd_max);
    return report(name, z_max < kZMaxOfMany, detail);
}

// One Matern 5/2 kernel, whose derivative rows have the prior variance (5/3) sigma_k^2 hp_gamma^2.
bool test_nugget_noise(const char* name) {
    const gpflash_test::DerCase der_case = {"", 5, 2};
    const arma::vec hp_gamma_vec = {0.6, 0.9, 0.8};
    double err = 0.0;
    for (const double sig2_f_val : {0.0, 0.05}) {
        gpflash::HpVal hp_val_struct;
        hp_val_struct.hp_gamma_vec = hp_gamma_vec;
        hp_val_struct.hp_sig2_k = 1.4;
        gpflash::ModelOptions model_opts;
        model_opts.kernel_spec = KernelId::Matern52;
        const gpflash::kernel::KernelBase& kern_fun = gpflash::kernel::kernel_by_id(KernelId::Matern52);
        const gpflash::cache::PosteriorContents post_contents = gpflash::detail::build_posterior_precompute(
                kern_fun, gpflash_test::make_kernel_sum_train_data(der_case, sig2_f_val), hp_val_struct, model_opts);
        const gpflash::detail::PosteriorPrecompute& precompute = post_contents.post_precompute;
        const gpflash::KernMatRowLayout& layout = precompute.kern_mat_row_layout;
        const arma::vec nugget_noise_vec =
                gpflash::detail::calc_row_nugget_noise_vec(kern_fun, precompute, post_contents.post_model_info);
        const arma::vec sigma_diag_vec = gpflash::detail::calc_sigma_diag_vec(precompute);
        for (int i_train = 0; i_train < layout.n_train_w_der; ++i_train)
            for (int i_der = 0; i_der < layout.n_der; ++i_der) {
                const int i_row = layout.idx_val_row(i_train) + 1 + i_der;
                const double signal_var = 5.0 / 3.0 * precompute.hp_sig2_k * std::pow(hp_gamma_vec(i_der), 2);
                err = std::max(
                        err,
                        std::abs(nugget_noise_vec(i_row) + signal_var - sigma_diag_vec(i_row)) / sigma_diag_vec(i_row));
            }
    }
    return report(name, err < gpflash_test::kTolExact, format_err(err).c_str());
}

bool test_gradient_vs_fd(const char* name, const gpflash::GpPosterior& posterior) {
    const int n_path = 3;
    const gpflash::PosteriorSamplePaths sample_paths =
            posterior.make_sample_paths(n_path, 9, make_sample_path_opts(256));
    const arma::mat X_ndim_npost_mat = make_points(n_path, 31, posterior.n_dim());
    const arma::uvec idx_path_vec = arma::regspace<arma::uvec>(0, n_path - 1);
    const arma::mat d_path_val_d_x_mat = sample_paths.eval_paired(X_ndim_npost_mat, idx_path_vec, /*return_grad=*/true)
                                                 .d_path_val_d_x_post_ndim_npost_mat;
    double err = 0.0;
    for (arma::uword i_post = 0; i_post < X_ndim_npost_mat.n_cols; ++i_post) {
        const arma::vec grad_fd_vec = gpflash_test::calc_fd4_grad_vec(
                X_ndim_npost_mat.col(i_post), gpflash_test::kFdStepObj, [&](const arma::vec& x_vec) {
                    return sample_paths.eval_paired(arma::mat(x_vec), arma::uvec{i_post}, false).path_val_vec(0);
                });
        err = std::max(
                err,
                arma::abs(d_path_val_d_x_mat.col(i_post) - grad_fd_vec).max()
                        / std::max(arma::abs(grad_fd_vec).max(), gpflash_test::kFdScaleFloor));
    }
    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "vs fd4 %s", format_err(err).c_str());
    return report(name, err < gpflash_test::kTolFdObj, detail);
}

bool test_symmetry(const char* name, const TestModel test_model) {
    const gpflash::GpPosterior posterior = make_test_posterior(KernelId::Matern52, test_model);
    const gpflash::PosteriorSamplePaths sample_paths = posterior.make_sample_paths(5, 13, make_sample_path_opts(256));
    const arma::mat X_ndim_npost_mat = make_points(6, 41);
    arma::mat X_mirror_ndim_npost_mat = X_ndim_npost_mat;
    X_mirror_ndim_npost_mat.row(0) *= -1.0;
    const double parity_sign = test_model == TestModel::Even ? 1.0 : -1.0;
    const arma::mat path_val_mat = sample_paths.eval(X_ndim_npost_mat);
    const double err = arma::abs(sample_paths.eval(X_mirror_ndim_npost_mat) - parity_sign * path_val_mat).max()
            / arma::abs(path_val_mat).max();
    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "path(S x) - parity path(x) %s", format_err(err).c_str());
    return report(name, err < gpflash_test::kTolAltPath, detail);
}

bool test_eval_vs_paired(const char* name) {
    const gpflash::GpPosterior posterior = make_test_posterior(KernelId::RatQuad, TestModel::Odd);
    const int n_path = 4;
    const gpflash::PosteriorSamplePaths sample_paths =
            posterior.make_sample_paths(n_path, 17, make_sample_path_opts(128));
    const arma::mat X_ndim_npost_mat = make_points(5, 51);
    const arma::mat path_val_npost_npath_mat = sample_paths.eval(X_ndim_npost_mat);
    double err = 0.0;
    for (arma::uword i_path = 0; i_path < n_path; ++i_path) {
        const arma::vec paired_vec = sample_paths
                                             .eval_paired(
                                                     X_ndim_npost_mat,
                                                     arma::uvec(X_ndim_npost_mat.n_cols).fill(i_path),
                                                     /*return_grad=*/true)
                                             .path_val_vec;
        err = std::max(err, arma::abs(paired_vec - path_val_npost_npath_mat.col(i_path)).max());
    }
    err /= arma::abs(path_val_npost_npath_mat).max();
    const bool is_seed_same = arma::approx_equal(
            posterior.make_sample_paths(n_path, 17, make_sample_path_opts(128)).eval(X_ndim_npost_mat),
            path_val_npost_npath_mat,
            "absdiff",
            0.0);
    const bool is_other_seed_different =
            arma::abs(
                    posterior.make_sample_paths(n_path, 18, make_sample_path_opts(128)).eval(X_ndim_npost_mat)
                    - path_val_npost_npath_mat)
                    .max()
            > 1e-3;
    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "paired vs every path %s  seed same %d  other seed differs %d",
            format_err(err).c_str(),
            is_seed_same,
            is_other_seed_different);
    return report(name, err < gpflash_test::kTolAltPath && is_seed_same && is_other_seed_different, detail);
}

// With 20000 Fourier features a block holds 256 points, so 600 points go in three blocks; each block's values and
// gradients match the same points evaluated in one call of fewer points, for eval and eval_paired alike. Rounding only:
// a narrower call may take another BLAS path.
bool test_blocks_match(const char* name) {
    constexpr int kNFourierTerm = 20000;
    constexpr arma::uword kNPost = 600;
    constexpr arma::uword kNPostPart = 200;  // under one block
    const gpflash::GpPosterior posterior = make_test_posterior(KernelId::SqExp);
    const int n_path = 3;
    const gpflash::PosteriorSamplePaths sample_paths =
            posterior.make_sample_paths(n_path, 17, make_sample_path_opts(kNFourierTerm));
    const arma::mat X_ndim_npost_mat = make_points(kNPost, 52);
    arma::uvec idx_path_vec(kNPost);
    for (arma::uword i_post = 0; i_post < kNPost; ++i_post) idx_path_vec(i_post) = i_post % n_path;

    const arma::mat path_val_npost_npath_mat = sample_paths.eval(X_ndim_npost_mat);
    const gpflash::SamplePathResult paired_result =
            sample_paths.eval_paired(X_ndim_npost_mat, idx_path_vec, /*return_grad=*/true);
    double val_err = 0.0, paired_err = 0.0, grad_err = 0.0;
    for (arma::uword idx_begin = 0; idx_begin < kNPost; idx_begin += kNPostPart) {
        const arma::uword idx_last = idx_begin + kNPostPart - 1;
        const arma::mat X_part_mat = X_ndim_npost_mat.cols(idx_begin, idx_last);
        val_err = std::max(
                val_err,
                arma::abs(sample_paths.eval(X_part_mat) - path_val_npost_npath_mat.rows(idx_begin, idx_last)).max());
        const gpflash::SamplePathResult part_result = sample_paths.eval_paired(
                X_part_mat, arma::uvec(idx_path_vec.subvec(idx_begin, idx_last)), /*return_grad=*/true);
        paired_err = std::max(
                paired_err,
                arma::abs(part_result.path_val_vec - paired_result.path_val_vec.subvec(idx_begin, idx_last)).max());
        grad_err = std::max(
                grad_err,
                arma::abs(
                        part_result.d_path_val_d_x_post_ndim_npost_mat
                        - paired_result.d_path_val_d_x_post_ndim_npost_mat.cols(idx_begin, idx_last))
                        .max());
    }
    val_err /= arma::abs(path_val_npost_npath_mat).max();
    paired_err /= arma::abs(paired_result.path_val_vec).max();
    grad_err /= arma::abs(paired_result.d_path_val_d_x_post_ndim_npost_mat).max();
    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "eval %s  paired %s  gradient %s",
            format_err(val_err).c_str(),
            format_err(paired_err).c_str(),
            format_err(grad_err).c_str());
    return report(
            name,
            val_err < gpflash_test::kTolExact && paired_err < gpflash_test::kTolExact
                    && grad_err < gpflash_test::kTolExact,
            detail);
}

// Whether function threw ErrorNotImplemented.
template <class Function>
bool is_not_implemented(Function&& function) {
    try {
        function();
    } catch (const gpflash::ErrorNotImplemented&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

bool test_refusals(const char* name) {
    const gpflash::GpPosterior posterior = make_test_posterior(KernelId::SqExp);
    const gpflash::PosteriorSamplePaths sample_paths = posterior.make_sample_paths(2, 0, make_sample_path_opts(16));
    const arma::mat X_ndim_npost_mat = make_points(3, 61);
    gpflash::ModelOptions linear_model_opts;
    linear_model_opts.kernel_spec = KernelId::Linear;
    gpflash::HpVal linear_hp_val = make_hp_val(KernelId::Linear);
    linear_hp_val.hp_kern_extra_vec =
            arma::vec(gpflash::kernel::kernel_by_id(KernelId::Linear).n_hp_kern_extra(kNdim), arma::fill::ones);
    const gpflash::GpPosterior linear_posterior =
            gpflash::make_posterior(make_train_data(0.01, 11), linear_hp_val, linear_model_opts);
    ModelCase linear_sum_case;
    linear_sum_case.sum_case = gpflash_test::make_inner_product_case();
    linear_sum_case.der_case = {"", 0, 0};
    const gpflash::GpPosterior linear_sum_posterior = make_case_posterior(linear_sum_case, 0.01);
    const bool pass = gpflash_test::rejects([&] { posterior.make_sample_paths(0); })
            && gpflash_test::rejects([&] { posterior.make_sample_paths(2, 0, make_sample_path_opts(0)); })
            && gpflash_test::rejects([&] {
                          sample_paths.eval_paired(X_ndim_npost_mat, arma::uvec{0, 1, 2}, false);
                      })
            && gpflash_test::rejects([&] {
                          sample_paths.eval_paired(X_ndim_npost_mat, arma::uvec{0, 1}, false);
                      })
            && gpflash_test::rejects([&] { sample_paths.eval(arma::mat(kNdim + 1, 2, arma::fill::zeros)); })
            && is_not_implemented([&] { linear_posterior.make_sample_paths(2); })
            && is_not_implemented([&] { linear_sum_posterior.make_sample_paths(2); });
    return report(name, pass);
}

}  // namespace

int main() {
    std::printf("== GpFlash sample paths ==\n");
    bool ok = true;
    ok &= test_spectral_draws("spectral_draws");
    ok &= test_paths_converge("paths_converge: matern_5_2", make_test_posterior(KernelId::Matern52));
    ok &= test_paths_meet_the_data("paths_meet_the_data");
    ok &= test_gradient_vs_fd("gradient_vs_fd: sq_exp", make_test_posterior(KernelId::SqExp, TestModel::LinearMean));
    ok &= test_gradient_vs_fd(
            "gradient_vs_fd: matern_5_2", make_test_posterior(KernelId::Matern52, TestModel::LinearMean));
    ok &= test_gradient_vs_fd(
            "gradient_vs_fd: rat_quad", make_test_posterior(KernelId::RatQuad, TestModel::LinearMean));
    ok &= test_gradient_vs_fd(
            "gradient_vs_fd: matern_5_2 odd", make_test_posterior(KernelId::Matern52, TestModel::Odd));
    for (const ModelCase& model_case : make_path_model_cases()) {
        const gpflash::GpPosterior posterior = make_case_posterior(model_case, 0.05);
        ok &= test_paths_converge(("paths_converge: " + model_case.label).c_str(), posterior);
        ok &= test_gradient_vs_fd(("gradient_vs_fd: " + model_case.label).c_str(), posterior);
    }
    ok &= test_paths_meet_the_gradients("paths_meet_the_gradients");
    ok &= test_nugget_noise("nugget_noise");
    ok &= test_symmetry("symmetry: odd", TestModel::Odd);
    ok &= test_symmetry("symmetry: even", TestModel::Even);
    ok &= test_eval_vs_paired("eval_vs_paired");
    ok &= test_blocks_match("blocks_match");
    ok &= test_refusals("refusals");
    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return ok ? 0 : 1;
}
