// GpPosterior::calc_leave_one_out and eval_prior. What this file asserts, each behavior in its own function:
//
//   1) leave_one_out_vs_refit          with no mean model, each row's leave-one-out residual and variance are those
//                                      of the posterior built without it, at the same hyperparameters
//   2) leave_one_out_mean_model_fixed  with a mean model, they are the refit's on the residuals of the full fit's
//                                      mean model: the weights stay fixed
//   3) leave_one_out_counts_obs        a posterior conditioned on some rows gives the leave-one-out of one built on
//                                      all of them
//   4) nugget_noise                    what Sigma's diagonal adds to the signal's is the noise variance and the
//                                      nugget that conditioning gives a new row
//   5) scores                          the standardized residual and the log predictive density are the normal
//                                      distribution's, by its distribution function and its difference
//   6) prior_vs_kernel                 eval_prior's covariance is sigma_k^2 times the kernel, a symmetry model's
//                                      included; its mean is the posterior's far from the data; no points give an
//                                      empty result
//
// Every reference differs from GpFlash by the nugget alone, which a cond_max of kCondMaxLeaveOneOut makes negligible:
// eta is then about n_train / kCondMaxLeaveOneOut of K's diagonal, far below kTolReferenceImpl.
#include <armadillo>
#include <cmath>
#include <cstdio>
#include <random>

#include "GpFlashTestSupport.hpp"
#include "gpflash/posterior_build/PosteriorBuild.hpp"  // make_posterior
#include "gpflash/posterior_eval/GpPosterior.hpp"      // GpPosterior

using gpflash::kernel::KernelId;
using gpflash_test::draw_normal;
using gpflash_test::format_err;
using gpflash_test::kTolReferenceImpl;
using gpflash_test::report;

namespace {

constexpr int kNdim = 2;
constexpr int kNtrain = 15;
constexpr double kSig2FVal = 0.01;
constexpr double kCondMaxLeaveOneOut = 1e13;  // the largest cond_max a build accepts

gpflash::TrainingData make_train_data(const int n_train, const unsigned seed) {
    std::mt19937_64 rng(seed);
    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat.set_size(kNdim, n_train);
    for (double& x_val : train_data.X_ndim_ntrain_mat) x_val = draw_normal(rng);
    train_data.f_val_train_vec =
            arma::sin(train_data.X_ndim_ntrain_mat.row(0).t()) + 0.5 * train_data.X_ndim_ntrain_mat.row(1).t() + 2.0;
    train_data.sig2_f_val = kSig2FVal;
    return train_data;
}

gpflash::HpVal make_hp_val() {
    gpflash::HpVal hp_val_struct;
    hp_val_struct.hp_gamma_vec = {0.9, 0.7};
    hp_val_struct.hp_sig2_k = 1.8;
    return hp_val_struct;
}

gpflash::ModelOptions make_model_opts(const KernelId kernel_id, const bool has_mean_model) {
    gpflash::ModelOptions model_opts;
    model_opts.kernel_id = kernel_id;
    model_opts.cond_max = kCondMaxLeaveOneOut;
    model_opts.has_mean_model_constant = has_mean_model;
    if (has_mean_model) model_opts.mean_model_degree_vec = {1};
    return model_opts;
}

// The data without row i_skip.
gpflash::TrainingData drop_row(const gpflash::TrainingData& train_data, const arma::uword i_skip) {
    gpflash::TrainingData kept_data = train_data;
    kept_data.X_ndim_ntrain_mat.shed_col(i_skip);
    kept_data.f_val_train_vec.shed_row(i_skip);
    return kept_data;
}

// Each row's residual and variance from the posterior built without it, from f_val_train_vec as given.
void calc_refit_leave_one_out(
        const gpflash::TrainingData& train_data,
        const gpflash::ModelOptions& model_opts,
        arma::vec& residual_ref_vec,
        arma::vec& var_ref_vec) {
    const arma::uword n_train = train_data.X_ndim_ntrain_mat.n_cols;
    residual_ref_vec.set_size(n_train);
    var_ref_vec.set_size(n_train);
    for (arma::uword i_train = 0; i_train < n_train; ++i_train) {
        const gpflash::GpPosterior posterior =
                gpflash::make_posterior(drop_row(train_data, i_train), make_hp_val(), model_opts);
        const gpflash::PosteriorResult post_result =
                posterior.eval(arma::vec(train_data.X_ndim_ntrain_mat.col(i_train)));
        residual_ref_vec(i_train) = train_data.f_val_train_vec(i_train) - post_result.mean_post_vec(0);
        var_ref_vec(i_train) = post_result.var_post_vec(0);
    }
}

double calc_leave_one_out_err(
        const gpflash::LeaveOneOutResult& leave_one_out_result,
        const arma::vec& residual_ref_vec,
        const arma::vec& var_ref_vec) {
    return std::max(
            arma::abs(leave_one_out_result.residual_vec - residual_ref_vec).max() / arma::abs(residual_ref_vec).max(),
            arma::abs(leave_one_out_result.var_post_vec - var_ref_vec).max() / var_ref_vec.max());
}

bool test_leave_one_out_vs_refit(const char* name, const KernelId kernel_id) {
    const gpflash::TrainingData train_data = make_train_data(kNtrain, 11);
    const gpflash::ModelOptions model_opts = make_model_opts(kernel_id, /*has_mean_model=*/false);
    const gpflash::LeaveOneOutResult leave_one_out_result =
            gpflash::make_posterior(train_data, make_hp_val(), model_opts).calc_leave_one_out();
    arma::vec residual_ref_vec, var_ref_vec;
    calc_refit_leave_one_out(train_data, model_opts, residual_ref_vec, var_ref_vec);
    const double err = calc_leave_one_out_err(leave_one_out_result, residual_ref_vec, var_ref_vec);
    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "vs refit %s", format_err(err).c_str());
    return report(name, err < kTolReferenceImpl, detail);
}

bool test_leave_one_out_mean_model_fixed(const char* name) {
    const gpflash::TrainingData train_data = make_train_data(kNtrain, 21);
    const gpflash::GpPosterior posterior =
            gpflash::make_posterior(train_data, make_hp_val(), make_model_opts(KernelId::Matern52, true));
    const gpflash::LeaveOneOutResult leave_one_out_result = posterior.calc_leave_one_out();
    // With the weights fixed, the model is a zero-mean GP on the residuals of the full fit's mean model.
    gpflash::TrainingData residual_data = train_data;
    residual_data.f_val_train_vec -= posterior.eval_prior(train_data.X_ndim_ntrain_mat).mean_prior_vec;
    arma::vec residual_ref_vec, var_ref_vec;
    calc_refit_leave_one_out(residual_data, make_model_opts(KernelId::Matern52, false), residual_ref_vec, var_ref_vec);
    const double err = calc_leave_one_out_err(leave_one_out_result, residual_ref_vec, var_ref_vec);
    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "vs refit on residuals %s", format_err(err).c_str());
    return report(name, err < kTolReferenceImpl, detail);
}

bool test_leave_one_out_counts_obs(const char* name) {
    const gpflash::TrainingData train_data = make_train_data(kNtrain, 31);
    const gpflash::ModelOptions model_opts = make_model_opts(KernelId::SqExp, false);
    const int n_obs = 3;
    gpflash::TrainingData build_data = train_data, obs_data = train_data;
    build_data.X_ndim_ntrain_mat = train_data.X_ndim_ntrain_mat.head_cols(kNtrain - n_obs);
    build_data.f_val_train_vec = train_data.f_val_train_vec.head(kNtrain - n_obs);
    obs_data.X_ndim_ntrain_mat = train_data.X_ndim_ntrain_mat.tail_cols(n_obs);
    obs_data.f_val_train_vec = train_data.f_val_train_vec.tail(n_obs);
    gpflash::GpPosterior cond_posterior = gpflash::make_posterior(build_data, make_hp_val(), model_opts);
    cond_posterior.condition_on_observations_inplace(obs_data);
    const gpflash::LeaveOneOutResult leave_one_out_result = cond_posterior.calc_leave_one_out();
    const gpflash::LeaveOneOutResult full_result =
            gpflash::make_posterior(train_data, make_hp_val(), model_opts).calc_leave_one_out();
    const double err = calc_leave_one_out_err(leave_one_out_result, full_result.residual_vec, full_result.var_post_vec);
    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "%d rows  vs one build %s",
            static_cast<int>(leave_one_out_result.var_post_vec.n_elem),
            format_err(err).c_str());
    return report(name, leave_one_out_result.var_post_vec.n_elem == kNtrain && err < kTolReferenceImpl, detail);
}

bool test_scores(const char* name) {
    const gpflash::LeaveOneOutResult leave_one_out_result =
            gpflash::make_posterior(
                    make_train_data(kNtrain, 51), make_hp_val(), make_model_opts(KernelId::Matern52, true))
                    .calc_leave_one_out();
    double max_err = 0.0;
    for (arma::uword i_train = 0; i_train < kNtrain; ++i_train) {
        const double residual = leave_one_out_result.residual_vec(i_train);
        const double stddev_obs =
                std::sqrt(leave_one_out_result.var_post_vec(i_train) + leave_one_out_result.nugget_noise_vec(i_train));
        max_err = std::max(
                max_err,
                std::fabs(leave_one_out_result.standardized_residual_vec(i_train) * stddev_obs - residual)
                        / std::max(1.0, std::fabs(residual)));
        // The density as the derivative of the distribution function 0.5 erfc(-z / sqrt(2)), by a fourth-order
        // difference.
        const double density_fd =
                gpflash_test::calc_fd4_derivative(residual, 1e-3 * stddev_obs, [stddev_obs](const double val) {
                    return 0.5 * std::erfc(-val / (stddev_obs * std::sqrt(2.0)));
                });
        max_err = std::max(
                max_err, std::fabs(leave_one_out_result.log_predictive_density_vec(i_train) - std::log(density_fd)));
    }
    return report(name, max_err < kTolReferenceImpl, ("err " + format_err(max_err)).c_str());
}

bool test_nugget_noise(const char* name) {
    const gpflash::TrainingData train_data = make_train_data(kNtrain, 41);
    const gpflash::GpPosterior posterior =
            gpflash::make_posterior(train_data, make_hp_val(), make_model_opts(KernelId::Matern32, true));
    // From the factor, Sigma_ii - sigma_k^2 k(x_i, x_i), against the formula conditioning gives a new row with the same
    // noise variance, eta (sigma_k^2 k(x, x) [+ v]) + v: the cancellation leaves rounding of Sigma_ii's size.
    const arma::vec nugget_noise_vec = posterior.calc_leave_one_out().nugget_noise_vec;
    const arma::vec nugget_noise_ref_vec =
            posterior.calc_obs_nugget_noise_vec(train_data.X_ndim_ntrain_mat, arma::vec(kNtrain).fill(kSig2FVal));
    const double err = arma::abs(nugget_noise_vec - nugget_noise_ref_vec).max() / (make_hp_val().hp_sig2_k + kSig2FVal);
    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "vs the conditioning formula %s  (D - v)/v %.1e",
            format_err(err).c_str(),
            (nugget_noise_ref_vec.max() - kSig2FVal) / kSig2FVal);
    return report(name, err < gpflash_test::kTolAltPath, detail);
}

bool test_prior_vs_kernel(const char* name) {
    const gpflash::TrainingData train_data = make_train_data(kNtrain, 51);
    const gpflash::HpVal hp_val_struct = make_hp_val();
    std::mt19937_64 rng(52);
    arma::mat X_ndim_npost_mat(kNdim, 4);
    for (double& x_val : X_ndim_npost_mat) x_val = draw_normal(rng);
    // sigma_k^2 exp(-||hp_gamma .* (x - y)||^2 / 2), and with an odd mirror in the first dimension, less its value at
    // the mirrored first point.
    const auto calc_cov_ref_mat = [&](const double parity_sign) {
        arma::mat cov_ref_mat(X_ndim_npost_mat.n_cols, X_ndim_npost_mat.n_cols);
        for (arma::uword i_a = 0; i_a < cov_ref_mat.n_rows; ++i_a)
            for (arma::uword i_b = 0; i_b < cov_ref_mat.n_cols; ++i_b) {
                const arma::vec x_a_vec = X_ndim_npost_mat.col(i_a), x_b_vec = X_ndim_npost_mat.col(i_b);
                arma::vec x_a_mirror_vec = x_a_vec;
                x_a_mirror_vec(0) *= -1.0;
                const double kern_val =
                        std::exp(-0.5 * arma::accu(arma::square(hp_val_struct.hp_gamma_vec % (x_a_vec - x_b_vec))));
                const double kern_mirror_val = std::exp(
                        -0.5 * arma::accu(arma::square(hp_val_struct.hp_gamma_vec % (x_a_mirror_vec - x_b_vec))));
                cov_ref_mat(i_a, i_b) = hp_val_struct.hp_sig2_k
                        * (kern_val + (parity_sign == 0.0 ? 0.0 : parity_sign * kern_mirror_val));
            }
        return cov_ref_mat;
    };
    const gpflash::ModelOptions model_opts = make_model_opts(KernelId::SqExp, true);
    const gpflash::GpPosterior posterior = gpflash::make_posterior(train_data, hp_val_struct, model_opts);
    const double cov_err =
            arma::abs(posterior.eval_prior(X_ndim_npost_mat).cov_prior_mat - calc_cov_ref_mat(0.0)).max();

    gpflash::ModelOptions odd_model_opts = make_model_opts(KernelId::SqExp, false);
    odd_model_opts.symmetry_spec.mirror_sign_vec = {-1.0, 1.0};
    odd_model_opts.symmetry_spec.is_even_symmetry = false;
    gpflash::TrainingData odd_data = train_data;
    odd_data.f_val_train_vec = arma::sin(train_data.X_ndim_ntrain_mat.row(0).t());
    const gpflash::GpPosterior odd_posterior = gpflash::make_posterior(odd_data, hp_val_struct, odd_model_opts);
    const gpflash::PriorResult odd_prior_result = odd_posterior.eval_prior(X_ndim_npost_mat);
    const double odd_cov_err = arma::abs(odd_prior_result.cov_prior_mat - calc_cov_ref_mat(-1.0)).max();
    const bool is_symmetric = arma::approx_equal(
            odd_prior_result.cov_prior_mat, arma::mat(odd_prior_result.cov_prior_mat.t()), "absdiff", 0.0);

    // Far from the data, the kernel underflows to 0, so the posterior mean is the prior mean exactly.
    const arma::mat X_far_ndim_npost_mat = X_ndim_npost_mat + 1e3;
    const double mean_err = arma::abs(
                                    posterior.eval_prior(X_far_ndim_npost_mat).mean_prior_vec
                                    - posterior.eval(X_far_ndim_npost_mat).mean_post_vec)
                                    .max();
    // No points, an empty result, as eval gives.
    const gpflash::PriorResult empty_prior_result = posterior.eval_prior(arma::mat(kNdim, 0));
    const bool is_empty_ok =
            empty_prior_result.mean_prior_vec.is_empty() && empty_prior_result.cov_prior_mat.is_empty();
    const double err = std::max({cov_err, odd_cov_err, mean_err}) / hp_val_struct.hp_sig2_k;
    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "cov %s  odd cov %s  mean %s  symmetric %d  empty %d",
            format_err(cov_err).c_str(),
            format_err(odd_cov_err).c_str(),
            format_err(mean_err).c_str(),
            is_symmetric,
            is_empty_ok);
    return report(name, err < gpflash_test::kTolAltPath && is_symmetric && is_empty_ok, detail);
}

}  // namespace

int main() {
    std::printf("== GpFlash leave-one-out and the prior ==\n");
    bool ok = true;
    ok &= test_leave_one_out_vs_refit("leave_one_out_vs_refit: sq_exp", KernelId::SqExp);
    ok &= test_leave_one_out_vs_refit("leave_one_out_vs_refit: matern_5_2", KernelId::Matern52);
    ok &= test_leave_one_out_mean_model_fixed("leave_one_out_mean_model_fixed");
    ok &= test_leave_one_out_counts_obs("leave_one_out_counts_obs");
    ok &= test_scores("scores");
    ok &= test_nugget_noise("nugget_noise");
    ok &= test_prior_vs_kernel("prior_vs_kernel");
    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return ok ? 0 : 1;
}
