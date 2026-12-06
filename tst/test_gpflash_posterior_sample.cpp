// GpPosterior::calc_sample_post_cube and calc_sample_post_mat: samples of the target function from the joint
// posterior. What this file asserts, each behavior in its own function:
//
//   1) std_normal_stream        the generator's first values are pinned, and a million of them have mean 0 and
//                               variance 1
//   2) samples_are_m_plus_L_z   from given standard normals, each group's samples are its mean plus the lower Cholesky
//                               factor of its covariance times them, and the seeded call is the call with the seed's
//                               normals
//   3) samples_converge         the sample mean and covariance of many samples approach the joint posterior's
//   4) seed_reproducible        the same seed gives the same samples, another seed others; the matrix call is the
//                               one-group cube call
//   5) degenerate_points        coincident points and points on an odd model's mirror plane sample, finite, thanks to
//                               the nugget; the mean model variance widens the samples' spread
//   6) refusals                 a sample count below 1, standard normals of the wrong shape or not finite
#include <armadillo>
#include <cmath>
#include <cstdio>
#include <random>

#include "GpFlashTestSupport.hpp"
#include "gpflash/posterior_build/PosteriorBuild.hpp"  // make_posterior
#include "gpflash/posterior_eval/GpPosterior.hpp"      // GpPosterior
#include "gpflash/posterior_eval/PosteriorSample.hpp"  // calc_std_normal_cube, PosteriorSampleOptions

using gpflash::kernel::KernelId;
using gpflash_test::draw_normal;
using gpflash_test::format_err;
using gpflash_test::report;

namespace {

constexpr int kNdim = 2;
constexpr int kNtrain = 20;
constexpr int kNjoint = 4;
constexpr int kNgroup = 3;
constexpr double kTolSameValues = 1e-12;  // two routes to one quantity, differing in rounding

// A noisy linear-mean model, optionally with odd symmetry in the first dimension.
gpflash::GpPosterior make_test_posterior(const bool is_odd_symmetry = false) {
    std::mt19937_64 rng(11);
    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat.set_size(kNdim, kNtrain);
    for (double& x_val : train_data.X_ndim_ntrain_mat) x_val = draw_normal(rng);
    train_data.f_val_train_vec =
            arma::sin(train_data.X_ndim_ntrain_mat.row(0).t()) + train_data.X_ndim_ntrain_mat.row(1).t();
    train_data.sig2_f_val = 0.01;
    gpflash::HpVal hp_val_struct;
    hp_val_struct.hp_gamma_vec = {0.9, 0.7};
    hp_val_struct.hp_sig2_k = 1.8;
    gpflash::ModelOptions model_opts;
    model_opts.kernel_id = KernelId::Matern52;
    model_opts.mean_model_degree_vec = {1};
    if (is_odd_symmetry) {
        model_opts.symmetry_spec.mirror_sign_vec = {-1.0, 1.0};
        model_opts.symmetry_spec.is_even_symmetry = false;
        model_opts.mean_model_degree_vec = {0};
        model_opts.has_mean_model_constant = false;
    }
    return gpflash::make_posterior(train_data, hp_val_struct, model_opts);
}

arma::cube make_points_cube(const arma::uword n_joint, const arma::uword n_group, const unsigned seed) {
    std::mt19937_64 rng(seed);
    arma::cube X_ndim_njoint_ngroup_cube(kNdim, n_joint, n_group);
    for (double& x_val : X_ndim_njoint_ngroup_cube) x_val = draw_normal(rng);
    return X_ndim_njoint_ngroup_cube;
}

gpflash::JointPosteriorOptions make_sample_joint_post_opts() {
    gpflash::JointPosteriorOptions joint_post_opts;
    joint_post_opts.keep_gradient_data = false;
    return joint_post_opts;
}

bool test_std_normal_stream(const char* name) {
    // Pinned, so a change to the generator, which would change every seeded sample, is caught.
    const arma::cube first_cube = gpflash::detail::calc_std_normal_cube(3, 1, 1, /*seed=*/0);
    const arma::vec pinned_vec = {first_cube(0), first_cube(1), first_cube(2)};
    const arma::cube many_cube = gpflash::detail::calc_std_normal_cube(1000000, 1, 1, /*seed=*/1);
    const double mean_val = arma::mean(arma::vectorise(many_cube));
    const double var_val = arma::var(arma::vectorise(many_cube));
    // 5 standard errors: 1e-3 for the mean, sqrt(2) 1e-3 for the variance.
    const bool is_moments_ok = std::abs(mean_val) < 5e-3 && std::abs(var_val - 1.0) < 7.1e-3;
    const arma::vec expected_vec = {1.9128045292843205, -2.0794079062393949, 1.035726945040683};
    const double pinned_err = arma::abs(pinned_vec - expected_vec).max();
    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "pinned %s  mean %.2e  var - 1 %.2e  first %.17g %.17g %.17g",
            format_err(pinned_err).c_str(),
            mean_val,
            var_val - 1.0,
            pinned_vec(0),
            pinned_vec(1),
            pinned_vec(2));
    return report(name, pinned_err < kTolSameValues && is_moments_ok, detail);
}

bool test_samples_are_m_plus_L_z(const char* name) {
    const gpflash::GpPosterior posterior = make_test_posterior();
    const arma::cube X_cube = make_points_cube(kNjoint, kNgroup, 21);
    const int n_sample = 5;
    const arma::u64 seed = 77;
    const arma::cube std_normal_cube = gpflash::detail::calc_std_normal_cube(kNjoint, n_sample, kNgroup, seed);
    const arma::cube sample_cube = posterior.calc_sample_post_cube(X_cube, std_normal_cube);
    const arma::cube seeded_cube = posterior.calc_sample_post_cube(X_cube, n_sample, seed);
    const gpflash::JointPosteriorEval joint_post_eval =
            posterior.eval_joint_post(X_cube, make_sample_joint_post_opts());
    const gpflash::JointPosteriorResult& result = joint_post_eval.result();
    double err = 0.0;
    for (arma::uword i_group = 0; i_group < kNgroup; ++i_group) {
        arma::mat ref_mat = arma::chol(result.cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(i_group), "lower")
                * std_normal_cube.slice(i_group);
        ref_mat.each_col() += result.mean_ngrouppoint_ngroup_mat.col(i_group);
        err = std::max(err, arma::abs(sample_cube.slice(i_group) - ref_mat).max());
    }
    const bool is_seeded_same = arma::approx_equal(seeded_cube, sample_cube, "absdiff", 0.0);
    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "vs m + L z %s  seeded same %d", format_err(err).c_str(), is_seeded_same);
    return report(name, err < kTolSameValues && is_seeded_same, detail);
}

bool test_samples_converge(const char* name) {
    const gpflash::GpPosterior posterior = make_test_posterior();
    const arma::cube X_cube = make_points_cube(kNjoint, 1, 31);
    const int n_sample = 200000;
    const arma::mat sample_mat = posterior.calc_sample_post_cube(X_cube, n_sample, /*seed=*/5).slice(0);
    const gpflash::JointPosteriorEval joint_post_eval =
            posterior.eval_joint_post(X_cube, make_sample_joint_post_opts());
    const arma::vec mean_vec = joint_post_eval.result().mean_ngrouppoint_ngroup_mat.col(0);
    const arma::mat cov_mat = joint_post_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(0);
    const arma::vec sample_mean_vec = arma::mean(sample_mat, 1);
    const arma::mat sample_cov_mat = arma::cov(sample_mat.t());
    // Each error in units of its standard error: sqrt(C_aa / n) for a mean, sqrt((C_ab^2 + C_aa C_bb) / n) for a
    // covariance.
    const arma::vec std_dev_vec = arma::sqrt(cov_mat.diag());
    double mean_z = 0.0, cov_z = 0.0;
    for (arma::uword i_row = 0; i_row < kNjoint; ++i_row) {
        mean_z = std::max(
                mean_z,
                std::abs(sample_mean_vec(i_row) - mean_vec(i_row)) / (std_dev_vec(i_row) / std::sqrt(n_sample)));
        for (arma::uword i_col = 0; i_col < kNjoint; ++i_col) {
            const double cov_std_err = std::sqrt(
                    (cov_mat(i_row, i_col) * cov_mat(i_row, i_col) + cov_mat(i_row, i_row) * cov_mat(i_col, i_col))
                    / n_sample);
            cov_z = std::max(cov_z, std::abs(sample_cov_mat(i_row, i_col) - cov_mat(i_row, i_col)) / cov_std_err);
        }
    }
    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "largest error in standard errors: mean %.2f  cov %.2f", mean_z, cov_z);
    return report(name, mean_z < 5.0 && cov_z < 5.0, detail);
}

bool test_seed_reproducible(const char* name) {
    const gpflash::GpPosterior posterior = make_test_posterior();
    const arma::cube X_cube = make_points_cube(kNjoint, kNgroup, 41);
    const arma::cube first_cube = posterior.calc_sample_post_cube(X_cube, 3, /*seed=*/9);
    const arma::cube again_cube = posterior.calc_sample_post_cube(X_cube, 3, /*seed=*/9);
    const arma::cube other_cube = posterior.calc_sample_post_cube(X_cube, 3, /*seed=*/10);
    const arma::mat X_mat = X_cube.slice(0);
    const arma::mat one_group_mat = posterior.calc_sample_post_mat(X_mat, 3, /*seed=*/9);
    const arma::mat one_group_ref_mat = posterior.calc_sample_post_cube(arma::cube(X_cube.slices(0, 0)), 3, 9).slice(0);
    const bool pass = arma::approx_equal(first_cube, again_cube, "absdiff", 0.0)
            && arma::abs(first_cube - other_cube).max() > 0.0
            && arma::approx_equal(one_group_mat, one_group_ref_mat, "absdiff", 0.0) && one_group_mat.n_rows == kNjoint
            && one_group_mat.n_cols == 3;
    return report(name, pass);
}

bool test_degenerate_points(const char* name) {
    // A repeated point, and with odd symmetry, a group on the mirror plane x_0 = 0, where k(x, x) = 0: the samples
    // there are zero but for the nugget's share, of order sqrt(eta_g).
    const gpflash::GpPosterior posterior = make_test_posterior();
    arma::cube X_cube = make_points_cube(kNjoint, 1, 51);
    X_cube.slice(0).col(1) = X_cube.slice(0).col(0);
    const arma::cube repeated_cube = posterior.calc_sample_post_cube(X_cube, 50, 1);

    const gpflash::GpPosterior odd_posterior = make_test_posterior(/*is_odd_symmetry=*/true);
    arma::cube X_plane_cube = make_points_cube(kNjoint, 1, 52);
    X_plane_cube.slice(0).row(0).zeros();
    const arma::cube plane_cube = odd_posterior.calc_sample_post_cube(X_plane_cube, 50, 1);

    // The mean model variance adds to the covariance, so the spread of the same normals grows away from the data.
    gpflash::PosteriorSampleOptions mean_model_var_opts;
    mean_model_var_opts.include_mean_model_var = true;
    const arma::cube X_far_cube = 4.0 * make_points_cube(kNjoint, 1, 53);
    const arma::cube base_cube = posterior.calc_sample_post_cube(X_far_cube, 2000, 3);
    const arma::cube widened_cube = posterior.calc_sample_post_cube(X_far_cube, 2000, 3, mean_model_var_opts);
    const double base_var = arma::accu(arma::var(base_cube.slice(0), 0, 1));
    const double widened_var = arma::accu(arma::var(widened_cube.slice(0), 0, 1));

    const bool pass = repeated_cube.is_finite() && plane_cube.is_finite() && arma::abs(plane_cube).max() < 1e-3
            && widened_var > base_var;
    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "plane max %s  spread %.3g -> %.3g with the mean model variance",
            format_err(arma::abs(plane_cube).max()).c_str(),
            base_var,
            widened_var);
    return report(name, pass, detail);
}

bool test_refusals(const char* name) {
    const gpflash::GpPosterior posterior = make_test_posterior();
    const arma::cube X_cube = make_points_cube(kNjoint, kNgroup, 61);
    arma::cube nan_cube(kNjoint, 2, kNgroup, arma::fill::zeros);
    nan_cube(0) = arma::datum::nan;
    const bool pass =
            gpflash_test::rejects([&] { posterior.calc_sample_post_cube(X_cube, 0); }) && gpflash_test::rejects([&] {
                posterior.calc_sample_post_cube(X_cube, arma::cube(kNjoint + 1, 2, kNgroup, arma::fill::zeros));
            })
            && gpflash_test::rejects([&] {
                   posterior.calc_sample_post_cube(X_cube, arma::cube(kNjoint, 2, kNgroup + 1, arma::fill::zeros));
               })
            && gpflash_test::rejects([&] { posterior.calc_sample_post_cube(X_cube, arma::cube(kNjoint, 0, kNgroup)); })
            && gpflash_test::rejects([&] { posterior.calc_sample_post_cube(X_cube, nan_cube); });
    return report(name, pass);
}

}  // namespace

int main() {
    std::printf("== GpFlash posterior samples ==\n");
    bool ok = true;
    ok &= test_std_normal_stream("std_normal_stream");
    ok &= test_samples_are_m_plus_L_z("samples_are_m_plus_L_z");
    ok &= test_samples_converge("samples_converge");
    ok &= test_seed_reproducible("seed_reproducible");
    ok &= test_degenerate_points("degenerate_points");
    ok &= test_refusals("refusals");
    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return ok ? 0 : 1;
}
