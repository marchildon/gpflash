// Conditioning a posterior on more observations (GpPosterior::condition_on_observations), and the room a build
// reserves for them (PosteriorBuildOptions::n_post_cond_obs_max). What this file asserts, one function each:
//
//   1) margin_widens_eta          the posterior's nugget grows by exactly n_post_cond_obs_max rows over cond_max - 1
//   2) margin_keeps_cond_max      identical points, where the bound is exact: that many more copies keep
//                                 kappa <= cond_max under the nugget, and without the margin they exceed it
//   3) matches_rebuild            conditioned in two steps with the weights held, the posterior is a build with no
//                                 mean model on the enlarged data's residuals, plus the prior mean; radial, symmetry
//                                 and inner product models, one noise value or one per point
//   4) beyond_the_reserve         more observations than reserved grow the buffer: in one batch, matching a build
//                                 with the same nugget, or one at a time, matching the batch
//   5) one_point_posterior        a posterior of one training row conditions as a build on the enlarged data
//   6) noise_record_changes_form  one training noise value, then per-point observation noise: a build on the union
//   7) reserve_keeps_gradients    a reserved factor's mean and variance gradients are those of an unreserved one
//   8) keep_base_posterior        the const form leaves the base posterior as it was and gives the in-place result
//   9) failed_conditioning_keeps  a factorization that fails leaves the posterior as it was
//  10) records_and_files          the record, the input hash and a saved file keep the reserve; a conditioned posterior
//                                 is not saved; a loaded one conditions as the original does
//  11) refusals                   a negative reserve, a reserve on gradient data, a gradient-enhanced posterior,
//                                 gradient observations, no observations, a non-finite value, an estimated noise
//                                 variance, a noise vector beside a nonzero sig2_f_val, points of the wrong
//                                 dimension, a mean-only posterior, an odd model's observation on its mirror plane,
//                                 and a joint posterior's gradient asked for after its posterior was conditioned in
//                                 place
//
// The comparisons with a build use the trace bound: its nugget depends on the row count alone, so a build on n
// points with room for m has the nugget a build on the n + m points has.
#include <algorithm>  // std::max of a list
#include <armadillo>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>

#include "GpFlashTestSupport.hpp"
#include "gpflash/posterior_build/PosteriorBuild.hpp"  // make_posterior, load_posterior_verified
#include "gpflash/posterior_eval/GpPosterior.hpp"      // GpPosterior, load_posterior
#include "gpflash/training/EvalMllDispatch.hpp"        // eval_mll

using gpflash::kernel::KernelId;
using gpflash_test::format_err;
using gpflash_test::report;

namespace {

constexpr int kNdim = 2;
constexpr int kNtrain = 10;
constexpr int kNobs = 3;
constexpr double kCondMax = 1e6;
// Conditioning and a build reach one posterior by different arithmetic, each rounding as eps kappa <= eps kCondMax.
constexpr double kTolRebuild = 10.0 * std::numeric_limits<double>::epsilon() * kCondMax;

struct ModelCase {
    KernelId kernel_id;
    bool has_symmetry;
    bool has_noise_per_point;
    const char* label;
};

const ModelCase kModelCases[] = {
        {KernelId::SqExp, false, false, "sq_exp, one noise value"},
        {KernelId::Matern52, true, true, "matern_5_2 with odd symmetry, noise per point"},
        {KernelId::Linear, false, true, "linear, noise per point"},
};

// Values of a smooth function at random points.
gpflash::TrainingData make_data(std::mt19937_64& rng, const int n_point, const ModelCase& model_case) {
    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat = gpflash_test::draw_uniform_mat(rng, kNdim, n_point, -1.0, 1.0);
    train_data.f_val_train_vec = arma::sin(3.0 * train_data.X_ndim_ntrain_mat.row(0).t())
            + arma::square(train_data.X_ndim_ntrain_mat.row(1).t());
    if (model_case.has_noise_per_point)
        train_data.sig2_f_val_vec = gpflash_test::draw_uniform_mat(rng, n_point, 1, 0.005, 0.02);
    else
        train_data.sig2_f_val = 0.01;
    return train_data;
}

// train_data then obs_data, as one data set.
gpflash::TrainingData join_data(const gpflash::TrainingData& train_data, const gpflash::TrainingData& obs_data) {
    gpflash::TrainingData joined_data;
    joined_data.X_ndim_ntrain_mat = arma::join_horiz(train_data.X_ndim_ntrain_mat, obs_data.X_ndim_ntrain_mat);
    joined_data.f_val_train_vec = arma::join_cols(train_data.f_val_train_vec, obs_data.f_val_train_vec);
    joined_data.sig2_f_val = train_data.sig2_f_val;
    if (!train_data.sig2_f_val_vec.is_empty())
        joined_data.sig2_f_val_vec = arma::join_cols(train_data.sig2_f_val_vec, obs_data.sig2_f_val_vec);
    return joined_data;
}

gpflash::HpVal make_hp_val(const ModelCase& model_case) {
    gpflash::HpVal hp_val_struct;
    hp_val_struct.hp_gamma_vec = {1.3, 0.9};
    hp_val_struct.hp_kern_extra_vec = arma::vec(
            1.2 * arma::ones<arma::vec>(gpflash::kernel::kernel_by_id(model_case.kernel_id).n_hp_kern_extra(kNdim)));
    hp_val_struct.hp_sig2_k = 0.8;
    return hp_val_struct;
}

// The trace bound, so a build's nugget depends on its row count alone, and a linear mean model, or the mean model of
// the symmetry's parity, so there are weights for the conditioning to hold.
gpflash::ModelOptions make_model_opts(const ModelCase& model_case, const double cond_max = kCondMax) {
    gpflash::ModelOptions model_opts;
    model_opts.kernel_id = model_case.kernel_id;
    model_opts.cond_max = cond_max;
    model_opts.kmat_eig_max_ub_method = gpflash::EigMaxUbMethod::Trace;
    model_opts.mean_model_degree_vec = {1};
    if (model_case.has_symmetry) {
        model_opts.symmetry_spec.mirror_sign_vec = {-1.0, 1.0};
        model_opts.symmetry_spec.is_even_symmetry = false;
        // Odd about the mirror: a slope in the flipped dimension alone.
        model_opts.has_mean_model_constant = false;
        model_opts.mean_model_degree_vec = {1, 0};
    }
    return model_opts;
}

gpflash::PosteriorBuildOptions make_build_opts(const int n_post_cond_obs_max) {
    gpflash::PosteriorBuildOptions post_build_opts;
    post_build_opts.n_post_cond_obs_max = n_post_cond_obs_max;
    return post_build_opts;
}

// The largest difference in mean and variance at a few points, relative to the prior variance.
double calc_post_err(
        const gpflash::GpPosterior& posterior, const gpflash::GpPosterior& reference, std::mt19937_64& rng) {
    const arma::mat X_post_mat = gpflash_test::draw_uniform_mat(rng, kNdim, 6, -1.2, 1.2);
    const gpflash::PosteriorResult result = posterior.eval(X_post_mat);
    const gpflash::PosteriorResult reference_result = reference.eval(X_post_mat);
    const double scale = std::max({reference.hp_sig2_k(), arma::abs(reference_result.mean_post_vec).max()});
    return std::max(
                   arma::abs(result.mean_post_vec - reference_result.mean_post_vec).max(),
                   arma::abs(result.var_post_vec - reference_result.var_post_vec).max())
            / scale;
}

// ── 1) and 2) The reserve's nugget ───────────────────────────────────────────

// The margin does not depend on the noise, so one noisy case covers it.
bool test_margin_widens_eta(const char* name) {
    std::mt19937_64 rng(11);
    const gpflash::TrainingData train_data = make_data(rng, kNtrain, kModelCases[0]);
    const gpflash::HpVal hp_val_struct = make_hp_val(kModelCases[0]);
    gpflash::ModelOptions model_opts;
    model_opts.kernel_id = KernelId::SqExp;
    const double kmat_eta_val =
            gpflash::make_posterior(train_data, hp_val_struct, model_opts).post_model_info().kmat_eta;
    const double kmat_eta_margin_val =
            gpflash::make_posterior(train_data, hp_val_struct, model_opts, make_build_opts(kNobs))
                    .post_model_info()
                    .kmat_eta;
    const double margin_eta_ref = kNobs / (model_opts.cond_max - 1.0);
    const double err = std::fabs((kmat_eta_margin_val - kmat_eta_val) - margin_eta_ref) / margin_eta_ref;
    const std::string detail = "rel err " + format_err(err);
    // Both nuggets come from one bound, so they differ by the margin's share alone, up to rounding.
    return report(name, err < gpflash_test::kTolExact, detail.c_str());
}

// kappa of the all-ones matrix of n_point identical points plus eta I: (n_point + eta) / eta.
double calc_identical_points_kappa(const int n_point, const double eta) {
    arma::mat K_eta_mat(n_point, n_point, arma::fill::ones);
    K_eta_mat.diag() += eta;
    const arma::vec eig_vec = arma::eig_sym(K_eta_mat);
    return eig_vec.max() / eig_vec.min();
}

bool test_margin_keeps_cond_max(const char* name, const int n_train) {
    // Identical points make K all ones, so Gershgorin's bound, n_train, is exact and each copy raises it by the full 1
    // the margin allows. One point alone needs no nugget, but its rows to come do.
    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat = arma::mat(0.4 * arma::ones<arma::mat>(kNdim, n_train));
    train_data.f_val_train_vec = arma::linspace(0.0, 1.0, n_train);
    gpflash::HpVal hp_val_struct;
    hp_val_struct.hp_gamma_vec = {1.3, 0.9};
    hp_val_struct.hp_sig2_k = 1.0;
    gpflash::ModelOptions model_opts;
    model_opts.kernel_id = KernelId::SqExp;
    model_opts.cond_max = kCondMax;
    const double kmat_eta_val =
            gpflash::make_posterior(train_data, hp_val_struct, model_opts).post_model_info().kmat_eta;
    const double kmat_eta_margin_val =
            gpflash::make_posterior(train_data, hp_val_struct, model_opts, make_build_opts(kNobs))
                    .post_model_info()
                    .kmat_eta;
    const double kappa_margin = calc_identical_points_kappa(n_train + kNobs, kmat_eta_margin_val);
    const double kappa = kmat_eta_val > 0.0 ? calc_identical_points_kappa(n_train + kNobs, kmat_eta_val)
                                            : std::numeric_limits<double>::infinity();
    const std::string detail = std::to_string(n_train) + " points: kappa with the margin " + format_err(kappa_margin)
            + ", without " + format_err(kappa) + ", cond_max " + format_err(kCondMax);
    return report(
            name,
            kappa_margin <= kCondMax * (1.0 + gpflash_test::kCondBoundSlack) && kappa > 1.1 * kCondMax,
            detail.c_str());
}

// ── 3) and 4) Against a build ────────────────────────────────────────────────

// Observations from the same function, one on a training point, with the training data's noise rule.
gpflash::TrainingData make_obs_data(
        std::mt19937_64& rng, const gpflash::TrainingData& train_data, const ModelCase& model_case, const int n_obs) {
    gpflash::TrainingData obs_data = make_data(rng, n_obs, model_case);
    obs_data.X_ndim_ntrain_mat.col(0) = train_data.X_ndim_ntrain_mat.col(2);
    obs_data.f_val_train_vec(0) = train_data.f_val_train_vec(2) + 0.05;
    obs_data.sig2_f_val = train_data.sig2_f_val;
    return obs_data;
}

// The largest relative difference between posterior, conditioned with weights hp_beta_vec held, and a build with no
// mean model on joined_data's residuals f - basis(x)^T beta, plus that prior mean.
double calc_fixed_weights_err(
        const gpflash::GpPosterior& posterior,
        gpflash::TrainingData joined_data,
        const gpflash::HpVal& hp_val_struct,
        const gpflash::ModelOptions& model_opts,
        const arma::vec& hp_beta_vec,
        std::mt19937_64& rng) {
    joined_data.f_val_train_vec -=
            posterior.mean_model().calc_prior_mean_val_vec(joined_data.X_ndim_ntrain_mat, hp_beta_vec);
    gpflash::ModelOptions zero_mean_opts = model_opts;
    zero_mean_opts.has_mean_model_constant = false;
    zero_mean_opts.mean_model_degree_vec = {0};
    const gpflash::GpPosterior zero_mean_reference =
            gpflash::make_posterior(joined_data, hp_val_struct, zero_mean_opts);

    const arma::mat X_post_mat = gpflash_test::draw_uniform_mat(rng, kNdim, 6, -1.2, 1.2);
    const gpflash::PosteriorResult result = posterior.eval(X_post_mat);
    const gpflash::PosteriorResult reference_result = zero_mean_reference.eval(X_post_mat);
    const arma::vec prior_mean_vec = posterior.mean_model().calc_prior_mean_val_vec(X_post_mat, hp_beta_vec);
    const double scale = std::max(hp_val_struct.hp_sig2_k, arma::abs(result.mean_post_vec).max());
    return std::max(
                   arma::abs(result.mean_post_vec - (reference_result.mean_post_vec + prior_mean_vec)).max(),
                   arma::abs(result.var_post_vec - reference_result.var_post_vec).max())
            / scale;
}

bool test_matches_rebuild(const char* name, const ModelCase& model_case) {
    std::mt19937_64 rng(21);
    const gpflash::TrainingData train_data = make_data(rng, kNtrain, model_case);
    const gpflash::TrainingData obs_data = make_obs_data(rng, train_data, model_case, kNobs);
    const gpflash::HpVal hp_val_struct = make_hp_val(model_case);
    const gpflash::ModelOptions model_opts = make_model_opts(model_case);

    gpflash::GpPosterior posterior =
            gpflash::make_posterior(train_data, hp_val_struct, model_opts, make_build_opts(kNobs));
    const arma::vec base_beta_vec = posterior.hp_beta_vec();
    const double base_mean_model_eta = posterior.post_model_info().mean_model_eta;
    // Two steps: the first observation, then the other two.
    gpflash::TrainingData first_obs_data = obs_data, rest_obs_data = obs_data;
    first_obs_data.X_ndim_ntrain_mat = obs_data.X_ndim_ntrain_mat.cols(0, 0);
    first_obs_data.f_val_train_vec = obs_data.f_val_train_vec.subvec(0, 0);
    rest_obs_data.X_ndim_ntrain_mat = obs_data.X_ndim_ntrain_mat.cols(1, kNobs - 1);
    rest_obs_data.f_val_train_vec = obs_data.f_val_train_vec.subvec(1, kNobs - 1);
    if (model_case.has_noise_per_point) {
        first_obs_data.sig2_f_val_vec = obs_data.sig2_f_val_vec.subvec(0, 0);
        rest_obs_data.sig2_f_val_vec = obs_data.sig2_f_val_vec.subvec(1, kNobs - 1);
    }
    posterior.condition_on_observations_inplace(first_obs_data);
    posterior.condition_on_observations_inplace(rest_obs_data);

    // Held, the weights leave a known prior mean, so the reference is a build on the residuals with no mean model.
    const double post_err = calc_fixed_weights_err(
            posterior, join_data(train_data, obs_data), hp_val_struct, model_opts, base_beta_vec, rng);
    const bool is_held = arma::all(posterior.hp_beta_vec() == base_beta_vec)
            && posterior.post_model_info().mean_model_eta == base_mean_model_eta;
    const bool is_counted = posterior.n_cond_obs() == kNobs && posterior.n_train() == kNtrain + kNobs;
    const std::string detail = std::string(model_case.label) + ": max rel err " + format_err(post_err);
    return report(name, post_err < kTolRebuild && is_held && is_counted, detail.c_str());
}

bool test_beyond_the_reserve(const char* name) {
    // A reserve of 1 and 3 observations. The trace nugget is (n_train + 1) / (cond_max - 1); the reference on
    // n_train + 3 points matches it at the cond_max below. No mean model, so no weights to hold.
    const ModelCase& model_case = kModelCases[0];
    std::mt19937_64 rng(22);
    const gpflash::TrainingData train_data = make_data(rng, kNtrain, model_case);
    const gpflash::TrainingData obs_data = make_obs_data(rng, train_data, model_case, kNobs);
    const gpflash::HpVal hp_val_struct = make_hp_val(model_case);
    gpflash::ModelOptions model_opts = make_model_opts(model_case);
    model_opts.has_mean_model_constant = false;
    model_opts.mean_model_degree_vec = {0};

    gpflash::GpPosterior posterior = gpflash::make_posterior(train_data, hp_val_struct, model_opts, make_build_opts(1));
    posterior.condition_on_observations_inplace(obs_data);
    gpflash::ModelOptions reference_opts = model_opts;
    reference_opts.cond_max = 1.0 + (kCondMax - 1.0) * (kNtrain + kNobs) / (kNtrain + 1.0);
    const gpflash::GpPosterior reference =
            gpflash::make_posterior(join_data(train_data, obs_data), hp_val_struct, reference_opts);
    const double post_err = calc_post_err(posterior, reference, rng);
    const std::string detail = "rel err " + format_err(post_err) + ", conditioned "
            + std::to_string(posterior.n_cond_obs()) + " of a reserve of "
            + std::to_string(posterior.post_model_info().n_post_cond_obs_max);
    return report(name, post_err < kTolRebuild && posterior.n_cond_obs() == kNobs, detail.c_str());
}

// The posterior conditioned on obs_data one observation at a time.
void condition_one_at_a_time(gpflash::GpPosterior& posterior, const gpflash::TrainingData& obs_data) {
    for (arma::uword i_obs = 0; i_obs < obs_data.X_ndim_ntrain_mat.n_cols; ++i_obs) {
        gpflash::TrainingData one_obs_data = obs_data;
        one_obs_data.X_ndim_ntrain_mat = obs_data.X_ndim_ntrain_mat.col(i_obs);
        one_obs_data.f_val_train_vec = obs_data.f_val_train_vec.subvec(i_obs, i_obs);
        if (!obs_data.sig2_f_val_vec.is_empty())
            one_obs_data.sig2_f_val_vec = obs_data.sig2_f_val_vec.subvec(i_obs, i_obs);
        posterior.condition_on_observations_inplace(one_obs_data);
    }
}

bool test_one_at_a_time_beyond_the_reserve(const char* name) {
    // A reserve of 1: the second and third observations each grow an already grown buffer. One batch from the same
    // build is the reference.
    const ModelCase& model_case = kModelCases[0];
    std::mt19937_64 rng(23);
    const gpflash::TrainingData train_data = make_data(rng, kNtrain, model_case);
    const gpflash::TrainingData obs_data = make_obs_data(rng, train_data, model_case, kNobs);
    const gpflash::GpPosterior base = gpflash::make_posterior(
            train_data, make_hp_val(model_case), make_model_opts(model_case), make_build_opts(1));
    gpflash::GpPosterior posterior = base;
    condition_one_at_a_time(posterior, obs_data);
    const double post_err = calc_post_err(posterior, base.condition_on_observations(obs_data), rng);
    const std::string detail = "rel err " + format_err(post_err);
    return report(name, post_err < kTolRebuild && posterior.n_cond_obs() == kNobs, detail.c_str());
}

// ── 5), 6) and 7) A single row, the noise record and the gradients ───────────

bool test_one_point_posterior(const char* name) {
    const ModelCase& model_case = kModelCases[0];
    std::mt19937_64 rng(27);
    const gpflash::TrainingData train_data = make_data(rng, 1, model_case);
    gpflash::TrainingData obs_data = make_data(rng, kNobs, model_case);
    obs_data.sig2_f_val = train_data.sig2_f_val;
    const gpflash::HpVal hp_val_struct = make_hp_val(model_case);
    // A constant mean alone: one point determines one weight.
    gpflash::ModelOptions model_opts = make_model_opts(model_case);
    model_opts.mean_model_degree_vec = {0};
    gpflash::GpPosterior posterior =
            gpflash::make_posterior(train_data, hp_val_struct, model_opts, make_build_opts(kNobs));
    const arma::vec base_beta_vec = posterior.hp_beta_vec();
    posterior.condition_on_observations_inplace(obs_data);
    const double post_err = calc_fixed_weights_err(
            posterior, join_data(train_data, obs_data), hp_val_struct, model_opts, base_beta_vec, rng);
    const std::string detail = "rel err " + format_err(post_err);
    return report(name, post_err < kTolRebuild && posterior.n_train() == 1 + kNobs, detail.c_str());
}

bool test_noise_record_changes_form(const char* name) {
    // The linear kernel puts any noise in K_corr, one value or per point, so the union's per-point build scales its
    // nugget as the conditioned posterior does.
    const ModelCase& model_case = kModelCases[2];
    std::mt19937_64 rng(28);
    gpflash::TrainingData train_data = make_data(rng, kNtrain, model_case);
    train_data.sig2_f_val_vec.reset();
    train_data.sig2_f_val = 0.01;
    gpflash::TrainingData obs_data = make_data(rng, kNobs, model_case);
    const gpflash::HpVal hp_val_struct = make_hp_val(model_case);
    const gpflash::ModelOptions model_opts = make_model_opts(model_case);
    gpflash::GpPosterior posterior =
            gpflash::make_posterior(train_data, hp_val_struct, model_opts, make_build_opts(kNobs));
    const arma::vec base_beta_vec = posterior.hp_beta_vec();
    posterior.condition_on_observations_inplace(obs_data);

    gpflash::TrainingData joined_data = join_data(train_data, obs_data);
    joined_data.sig2_f_val = 0.0;
    joined_data.sig2_f_val_vec =
            arma::join_cols(arma::vec(train_data.sig2_f_val * arma::ones<arma::vec>(kNtrain)), obs_data.sig2_f_val_vec);
    const double post_err =
            calc_fixed_weights_err(posterior, joined_data, hp_val_struct, model_opts, base_beta_vec, rng);
    const arma::vec& sig2_f_val_vec = posterior.post_model_info().sig2_f_val_vec;
    const bool is_recorded =
            sig2_f_val_vec.n_elem == kNtrain + kNobs && arma::all(sig2_f_val_vec == joined_data.sig2_f_val_vec);
    const std::string detail = "rel err " + format_err(post_err);
    return report(name, post_err < kTolRebuild && is_recorded, detail.c_str());
}

bool test_reserve_keeps_gradients(const char* name) {
    // The reference, unreserved, reaches the reserved nugget (n_train + kNobs) / (cond_max - 1) at the cond_max below.
    const ModelCase& model_case = kModelCases[1];
    std::mt19937_64 rng(29);
    const gpflash::TrainingData train_data = make_data(rng, kNtrain, model_case);
    const gpflash::HpVal hp_val_struct = make_hp_val(model_case);
    const gpflash::ModelOptions model_opts = make_model_opts(model_case);
    const gpflash::GpPosterior reserved =
            gpflash::make_posterior(train_data, hp_val_struct, model_opts, make_build_opts(kNobs));
    gpflash::ModelOptions reference_opts = model_opts;
    reference_opts.cond_max = 1.0 + (kCondMax - 1.0) * kNtrain / (kNtrain + kNobs);
    const gpflash::GpPosterior reference = gpflash::make_posterior(train_data, hp_val_struct, reference_opts);

    gpflash::PosteriorOptions post_opts;
    post_opts.return_mean_grad = true;
    post_opts.return_var_grad = true;
    const arma::mat X_post_mat = gpflash_test::draw_uniform_mat(rng, kNdim, 4, -1.2, 1.2);
    double grad_err = 0.0;
    // The batch and the single-point paths.
    for (arma::uword i_post = 0; i_post <= X_post_mat.n_cols; ++i_post) {
        const bool is_batch = i_post == X_post_mat.n_cols;
        const gpflash::PosteriorResult result = is_batch ? reserved.eval(X_post_mat, post_opts)
                                                         : reserved.eval(arma::vec(X_post_mat.col(i_post)), post_opts);
        const gpflash::PosteriorResult reference_result = is_batch
                ? reference.eval(X_post_mat, post_opts)
                : reference.eval(arma::vec(X_post_mat.col(i_post)), post_opts);
        grad_err = std::max(
                {grad_err,
                 arma::abs(
                         result.d_mean_post_d_x_post_ndim_npost_mat
                         - reference_result.d_mean_post_d_x_post_ndim_npost_mat)
                         .max(),
                 arma::abs(
                         result.d_var_post_d_x_post_ndim_npost_mat
                         - reference_result.d_var_post_d_x_post_ndim_npost_mat)
                         .max()});
    }
    grad_err /= hp_val_struct.hp_sig2_k;
    const std::string detail = "max rel err " + format_err(grad_err);
    return report(name, grad_err < kTolRebuild, detail.c_str());
}

// ── 8) and 9) The base kept ──────────────────────────────────────────────────

bool test_keep_base_posterior(const char* name) {
    const ModelCase& model_case = kModelCases[1];
    std::mt19937_64 rng(24);
    const gpflash::TrainingData train_data = make_data(rng, kNtrain, model_case);
    const gpflash::TrainingData obs_data = make_obs_data(rng, train_data, model_case, kNobs);
    const gpflash::HpVal hp_val_struct = make_hp_val(model_case);
    const gpflash::ModelOptions model_opts = make_model_opts(model_case);
    const arma::mat X_post_mat = gpflash_test::draw_uniform_mat(rng, kNdim, 6, -1.2, 1.2);

    const gpflash::GpPosterior base =
            gpflash::make_posterior(train_data, hp_val_struct, model_opts, make_build_opts(kNobs));
    const gpflash::PosteriorResult base_before = base.eval(X_post_mat);
    const gpflash::GpPosterior conditioned = base.condition_on_observations(obs_data);
    gpflash::GpPosterior in_place = base;
    in_place.condition_on_observations_inplace(obs_data);

    const gpflash::PosteriorResult base_after = base.eval(X_post_mat);
    const bool is_base_kept = base.n_cond_obs() == 0 && arma::all(base_after.mean_post_vec == base_before.mean_post_vec)
            && arma::all(base_after.var_post_vec == base_before.var_post_vec);
    // The const form copies the precompute field by field, so an equal result shows none was missed.
    const gpflash::PosteriorResult conditioned_result = conditioned.eval(X_post_mat);
    const gpflash::PosteriorResult in_place_result = in_place.eval(X_post_mat);
    const bool is_same = arma::all(conditioned_result.mean_post_vec == in_place_result.mean_post_vec)
            && arma::all(conditioned_result.var_post_vec == in_place_result.var_post_vec);
    return report(name, is_base_kept && is_same && conditioned.n_cond_obs() == kNobs);
}

bool test_failed_conditioning_keeps(const char* name) {
    // One noise-free point needs no nugget, so the same point again leaves Sigma_mm - B^T B = 0 and dpotrf fails.
    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat = arma::mat(0.3 * arma::ones<arma::mat>(kNdim, 1));
    train_data.f_val_train_vec = {0.7};
    gpflash::HpVal hp_val_struct = make_hp_val(kModelCases[0]);
    hp_val_struct.hp_sig2_k = 1.0;
    gpflash::ModelOptions model_opts;
    model_opts.kernel_id = KernelId::SqExp;
    gpflash::GpPosterior posterior = gpflash::make_posterior(train_data, hp_val_struct, model_opts);
    std::mt19937_64 rng(30);
    const arma::mat X_post_mat = gpflash_test::draw_uniform_mat(rng, kNdim, 4, -1.2, 1.2);
    const gpflash::PosteriorResult before = posterior.eval(X_post_mat);

    bool is_thrown = false;
    try {
        posterior.condition_on_observations_inplace(train_data);
    } catch (const std::exception&) {
        is_thrown = true;
    }
    const gpflash::PosteriorResult after = posterior.eval(X_post_mat);
    const bool is_kept = posterior.n_train() == 1 && posterior.n_cond_obs() == 0
            && arma::all(after.mean_post_vec == before.mean_post_vec)
            && arma::all(after.var_post_vec == before.var_post_vec);
    const std::string detail = "kmat_eta " + format_err(posterior.post_model_info().kmat_eta);
    return report(name, is_thrown && is_kept, detail.c_str());
}

// ── 10) and 11) The record, files and refusals ───────────────────────────────

bool test_records_and_files(const char* name) {
    const ModelCase& model_case = kModelCases[0];
    std::mt19937_64 rng(25);
    const gpflash::TrainingData train_data = make_data(rng, kNtrain, model_case);
    const gpflash::TrainingData obs_data = make_obs_data(rng, train_data, model_case, kNobs);
    const gpflash::HpVal hp_val_struct = make_hp_val(model_case);
    const gpflash::ModelOptions model_opts = make_model_opts(model_case);
    const gpflash::PosteriorBuildOptions post_build_opts = make_build_opts(kNobs);
    const gpflash::GpPosterior posterior =
            gpflash::make_posterior(train_data, hp_val_struct, model_opts, post_build_opts);
    const gpflash::GpPosterior posterior_no_reserve = gpflash::make_posterior(train_data, hp_val_struct, model_opts);

    bool pass = posterior.post_model_info().n_post_cond_obs_max == kNobs
            && posterior_no_reserve.post_model_info().n_post_cond_obs_max == 0
            && posterior.input_hash() != posterior_no_reserve.input_hash();
#if GPFLASH_HAVE_POSTERIOR_CACHE
    const std::string path = "test_post_cond_obs.h5";
    posterior.save_precompute(path);
    gpflash::GpPosterior loaded =
            gpflash::load_posterior_verified(path, train_data, hp_val_struct, model_opts, post_build_opts);
    // Another reserve is refused by the option's name, not as the input mismatch its hash would also give.
    bool is_other_reserve_refused = false;
    try {
        gpflash::load_posterior_verified(path, train_data, hp_val_struct, model_opts);
    } catch (const gpflash::ErrorInvalidInput& caught) {
        is_other_reserve_refused =
                std::string(caught.what()).find("PosteriorBuildOptions::n_post_cond_obs_max = 0") != std::string::npos;
    }
    std::remove(path.c_str());
    // The file keeps no L^-1 r; the loaded posterior forms it and conditions as the original.
    loaded.condition_on_observations_inplace(obs_data);
    const double loaded_err = calc_post_err(loaded, posterior.condition_on_observations(obs_data), rng);
    const bool is_conditioned_save_refused = gpflash_test::rejects([&] { loaded.save_precompute(path); });
    std::remove(path.c_str());
    pass = pass && loaded.post_model_info().n_post_cond_obs_max == kNobs && is_other_reserve_refused
            && loaded_err < kTolRebuild && is_conditioned_save_refused;
#endif
    return report(name, pass);
}

bool test_refusals(const char* name) {
    const ModelCase& model_case = kModelCases[0];
    std::mt19937_64 rng(26);
    const gpflash::TrainingData train_data = make_data(rng, kNtrain, model_case);
    const gpflash::TrainingData obs_data = make_obs_data(rng, train_data, model_case, kNobs);
    const gpflash::HpVal hp_val_struct = make_hp_val(model_case);
    const gpflash::ModelOptions model_opts = make_model_opts(model_case);
    const gpflash::GpPosterior posterior = gpflash::make_posterior(train_data, hp_val_struct, model_opts);

    gpflash::TrainingData grad_data = train_data;
    grad_data.f_grad_train_ndimwder_ntrainwder_mat = arma::mat(kNdim, kNtrain, arma::fill::ones);
    grad_data.sig2_f_grad = 0.01;
    gpflash::ModelOptions sq_exp_opts;
    sq_exp_opts.kernel_id = KernelId::SqExp;
    const gpflash::GpPosterior grad_posterior = gpflash::make_posterior(grad_data, hp_val_struct, sq_exp_opts);
    gpflash::TrainingData grad_obs_data = obs_data;
    grad_obs_data.f_grad_train_ndimwder_ntrainwder_mat = arma::mat(kNdim, kNobs, arma::fill::ones);
    // Fields that describe gradients the observations do not have.
    gpflash::TrainingData grad_noise_obs_data = obs_data;
    grad_noise_obs_data.sig2_f_grad = 0.01;
    gpflash::TrainingData grad_count_obs_data = obs_data;
    grad_count_obs_data.n_dim_w_der = 1;
    gpflash::TrainingData estimated_noise_data = obs_data;
    estimated_noise_data.sig2_f_val = -1.0;
    gpflash::TrainingData wrong_dim_data = obs_data;
    wrong_dim_data.X_ndim_ntrain_mat = arma::mat(kNdim + 1, kNobs, arma::fill::zeros);
    gpflash::TrainingData no_obs_data = obs_data;
    no_obs_data.X_ndim_ntrain_mat.set_size(kNdim, 0);
    no_obs_data.f_val_train_vec.reset();
    gpflash::TrainingData non_finite_data = obs_data;
    non_finite_data.f_val_train_vec(1) = std::numeric_limits<double>::quiet_NaN();
    // A noise vector beside a nonzero sig2_f_val, which the training data's rule refuses.
    gpflash::TrainingData two_noise_forms_data = obs_data;
    two_noise_forms_data.sig2_f_val_vec = arma::vec(obs_data.sig2_f_val * arma::ones<arma::vec>(kNobs));

    bool pass = gpflash_test::rejects(
                        [&] { gpflash::make_posterior(train_data, hp_val_struct, model_opts, make_build_opts(-1)); })
            && gpflash_test::rejects([&] { posterior.condition_on_observations(grad_obs_data); })
            && gpflash_test::rejects([&] { grad_posterior.condition_on_observations(grad_obs_data); })
            && gpflash_test::rejects([&] { grad_posterior.condition_on_observations(grad_noise_obs_data); })
            && gpflash_test::rejects([&] { grad_posterior.condition_on_observations(grad_count_obs_data); })
            && gpflash_test::rejects([&] { posterior.condition_on_observations(no_obs_data); })
            && gpflash_test::rejects([&] { posterior.condition_on_observations(non_finite_data); })
            && gpflash_test::rejects([&] { posterior.condition_on_observations(estimated_noise_data); })
            && gpflash_test::rejects([&] { posterior.condition_on_observations(two_noise_forms_data); })
            && gpflash_test::rejects([&] { posterior.condition_on_observations(wrong_dim_data); });
#if GPFLASH_HAVE_POSTERIOR_CACHE
    const std::string path = "test_post_cond_obs_mean_only.h5";
    posterior.save_precompute(path, "", /*include_variance_data=*/false);
    const gpflash::GpPosterior mean_only = gpflash::load_posterior(path);
    std::remove(path.c_str());
    pass = pass && gpflash_test::rejects([&] { mean_only.condition_on_observations(obs_data); });
#endif

    // An odd model's observation on its mirror plane, where the model is zero by construction.
    const ModelCase& odd_case = kModelCases[1];
    const gpflash::TrainingData odd_train_data = make_data(rng, kNtrain, odd_case);
    const gpflash::GpPosterior odd_posterior =
            gpflash::make_posterior(odd_train_data, make_hp_val(odd_case), make_model_opts(odd_case));
    gpflash::TrainingData plane_obs_data = make_obs_data(rng, odd_train_data, odd_case, kNobs);
    plane_obs_data.X_ndim_ntrain_mat(0, 1) = 0.0;
    pass = pass && gpflash_test::rejects([&] { odd_posterior.condition_on_observations(plane_obs_data); });

    // A joint evaluation keeps data of the old size, so its gradient after conditioning is refused.
    gpflash::GpPosterior conditioned = posterior;
    arma::cube X_cube(kNdim, 2, 1);
    X_cube.slice(0) = gpflash_test::draw_uniform_mat(rng, kNdim, 2, -1.0, 1.0);
    const gpflash::JointPosteriorEval joint_post_eval = conditioned.eval_joint_post(X_cube);
    conditioned.condition_on_observations_inplace(obs_data);
    const bool is_stale_refused = gpflash_test::rejects([&] {
        joint_post_eval.calc_d_obj_d_x_post(arma::mat(2, 1, arma::fill::ones), arma::cube(2, 2, 1, arma::fill::ones));
    });
    return report(name, pass && is_stale_refused);
}

}  // namespace

int main() {
    std::printf("== GpFlash conditioning on observations ==\n");
    bool ok = true;
    ok &= test_margin_widens_eta("margin_widens_eta");
    for (const int n_train : {1, kNtrain}) ok &= test_margin_keeps_cond_max("margin_keeps_cond_max", n_train);
    for (const ModelCase& model_case : kModelCases) ok &= test_matches_rebuild("matches_rebuild", model_case);
    ok &= test_beyond_the_reserve("beyond_the_reserve");
    ok &= test_one_at_a_time_beyond_the_reserve("one_at_a_time_beyond_the_reserve");
    ok &= test_one_point_posterior("one_point_posterior");
    ok &= test_noise_record_changes_form("noise_record_changes_form");
    ok &= test_reserve_keeps_gradients("reserve_keeps_gradients");
    ok &= test_keep_base_posterior("keep_base_posterior");
    ok &= test_failed_conditioning_keeps("failed_conditioning_keeps");
    ok &= test_records_and_files("records_and_files");
    ok &= test_refusals("refusals");
    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return ok ? 0 : 1;
}
