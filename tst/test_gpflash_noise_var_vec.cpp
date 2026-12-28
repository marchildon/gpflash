// A known noise variance for each training point, as a vector in TrainingData::sig2_f_val. What this file asserts, each
// behavior in its own function:
//
//   1) constant_vec_matches_scalar  a vector of one value gives the scalar's MLL, gradient and posterior, bitwise
//   2) zero_vec_is_noise_free       a vector of zeros takes the noise-free path, bitwise as sig2_f_val = 0
//   3) vec_matches_dense            the MLL, ln|Sigma| and the posterior against the dense Sigma, with zero and
//                                   positive noise variances mixed
//   4) condition_bound              kappa(Sigma_corr) <= cond_max for every kernel, one noise value or one per point
//   5) noise_in_K_corr_grad_vs_fd   every derivative against differences where the noise is preconditioned with K,
//                                   under both bounds on lambda_max, radial and Linear, per-point and estimated noise
//   6) fit_keeps_noise_vars         a fit searches no noise variance, and its posterior carries the given ones
//   7) cache_round_trip             a saved posterior keeps the vector, in the current format, and a verified load
//                                   refuses another vector
//   8) refusals                     wrong length, none included, a negative or non-finite noise variance, and a
//                                   vector beside an estimate in HpVal
#include <algorithm>
#include <armadillo>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "GpFlashKernelReference.hpp"
#include "GpFlashTestSupport.hpp"
#include "gpflash/assembly/KernelAssembly.hpp"         // build_kern_assembly, is_model_kern_diag_unity
#include "gpflash/assembly/SigmaMatrix.hpp"            // calc_kern_diag_noise_vec, build_sigma_corr_inplace
#include "gpflash/kernels/KernelDispatch.hpp"          // kernel_by_id
#include "gpflash/optimization/HpOptimizer.hpp"        // select_hp_with_max_mll
#include "gpflash/posterior_build/PosteriorBuild.hpp"  // make_posterior, load_posterior_verified
#include "gpflash/posterior_eval/GpPosterior.hpp"      // GpPosterior, load_posterior
#include "gpflash/training/EvalMll.hpp"                // eval_mll
#if GPFLASH_HAVE_POSTERIOR_CACHE
#include "gpflash/posterior_cache/PosteriorCache.hpp"  // peek_info
#endif

using gpflash::kernel::KernelId;
using gpflash_test::draw_uniform_mat;
using gpflash_test::format_err;
using gpflash_test::rel_err;
using gpflash_test::report;

namespace {

constexpr int kNdim = 2;
constexpr int kNtrain = 20;
constexpr int kNpost = 6;

// Noisy training data with a known variance per point: zero on every fourth point, the rest spread over two decades.
gpflash::TrainingData make_train_data(std::mt19937_64& rng) {
    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat = draw_uniform_mat(rng, kNdim, kNtrain, 0.0, 1.0);
    train_data.f_val_train_vec = arma::sin(3.0 * train_data.X_ndim_ntrain_mat.row(0).t())
            + arma::square(train_data.X_ndim_ntrain_mat.row(1).t());
    arma::vec sig2_f_val_vec = arma::logspace(-3.0, -1.0, kNtrain);
    for (int i_train = 0; i_train < kNtrain; i_train += 4) sig2_f_val_vec(i_train) = 0.0;
    train_data.sig2_f_val = sig2_f_val_vec;
    return train_data;
}

gpflash::HpVal make_hp_val(const KernelId kernel_id) {
    gpflash::HpVal hp_val_struct;
    hp_val_struct.hp_gamma_vec = {1.7, 2.3};
    hp_val_struct.hp_kern_extra_vec =
            arma::vec(1.3 * arma::ones<arma::vec>(gpflash::kernel::kernel_by_id(kernel_id).n_hp_kern_extra(kNdim)));
    hp_val_struct.hp_sig2_k = 0.8;
    return hp_val_struct;
}

gpflash::ModelOptions make_model_opts(const KernelId kernel_id) {
    gpflash::ModelOptions model_opts;
    model_opts.kernel_spec = kernel_id;
    return model_opts;
}

// The MLL and its gradient, through the checked evaluation.
gpflash::MllResult eval_mll_with_grad(
        const gpflash::TrainingData& train_data,
        const gpflash::HpVal& hp_val_struct,
        const gpflash::ModelOptions& model_opts) {
    return gpflash::detail::eval_mll(
            gpflash::kernel::kernel_by_id(model_opts.kernel_spec.kernel_id()),
            train_data,
            hp_val_struct,
            model_opts,
            /*eval_grad=*/true);
}

// ── 1) One value, as a vector ────────────────────────────────────────────────

bool test_constant_vec_matches_scalar() {
    std::mt19937_64 rng(1);
    gpflash::TrainingData scalar_data = make_train_data(rng);
    scalar_data.sig2_f_val = 0.02;
    gpflash::TrainingData vec_data = scalar_data;
    vec_data.sig2_f_val = arma::vec(0.02 * arma::ones<arma::vec>(kNtrain));
    const gpflash::HpVal hp_val_struct = make_hp_val(KernelId::Matern52);
    const gpflash::ModelOptions model_opts = make_model_opts(KernelId::Matern52);

    const gpflash::MllResult scalar_result = eval_mll_with_grad(scalar_data, hp_val_struct, model_opts);
    const gpflash::MllResult vec_result = eval_mll_with_grad(vec_data, hp_val_struct, model_opts);
    const arma::mat X_post_mat = draw_uniform_mat(rng, kNdim, kNpost, 0.0, 1.0);
    const gpflash::PosteriorResult scalar_post =
            gpflash::make_posterior(scalar_data, hp_val_struct, model_opts).eval(X_post_mat);
    const gpflash::PosteriorResult vec_post =
            gpflash::make_posterior(vec_data, hp_val_struct, model_opts).eval(X_post_mat);

    // Both become the same noise_var_vec, so everything after it is the same arithmetic.
    const bool pass = vec_result.mll == scalar_result.mll
            && vec_result.mll_hp_grad_struct.d_mll_d_hp_sig2_k == scalar_result.mll_hp_grad_struct.d_mll_d_hp_sig2_k
            && arma::all(vec_result.mll_hp_grad_struct.d_mll_d_hp_gamma_vec
                         == scalar_result.mll_hp_grad_struct.d_mll_d_hp_gamma_vec)
            && arma::all(vec_post.mean_post_vec == scalar_post.mean_post_vec)
            && arma::all(vec_post.var_post_vec == scalar_post.var_post_vec);
    return report("constant_vec_matches_scalar", pass, "MLL, gradient and posterior, bitwise");
}

// ── 2) All zeros ─────────────────────────────────────────────────────────────

bool test_zero_vec_is_noise_free() {
    std::mt19937_64 rng(2);
    gpflash::TrainingData scalar_data = make_train_data(rng);
    scalar_data.sig2_f_val = 0.0;
    gpflash::TrainingData vec_data = scalar_data;
    vec_data.sig2_f_val = arma::zeros(kNtrain);
    const gpflash::HpVal hp_val_struct = make_hp_val(KernelId::SqExp);
    const gpflash::ModelOptions model_opts = make_model_opts(KernelId::SqExp);

    const gpflash::MllResult scalar_result = eval_mll_with_grad(scalar_data, hp_val_struct, model_opts);
    const gpflash::MllResult vec_result = eval_mll_with_grad(vec_data, hp_val_struct, model_opts);
    const bool pass = vec_result.hp_sig2_k_from_closed_form && vec_result.mll == scalar_result.mll
            && vec_result.hp_sig2_k == scalar_result.hp_sig2_k
            && arma::all(vec_result.mll_hp_grad_struct.d_mll_d_hp_gamma_vec
                         == scalar_result.mll_hp_grad_struct.d_mll_d_hp_gamma_vec);
    return report("zero_vec_is_noise_free", pass, "closed-form hp_sig2_k, bitwise");
}

// ── 3) A dense reference ─────────────────────────────────────────────────────

bool test_vec_matches_dense() {
    std::mt19937_64 rng(3);
    const gpflash::TrainingData train_data = make_train_data(rng);
    const gpflash::HpVal hp_val_struct = make_hp_val(KernelId::SqExp);
    // No mean model, so the reference is a zero-mean Gaussian.
    gpflash::ModelOptions model_opts = make_model_opts(KernelId::SqExp);
    model_opts.has_mean_model_constant = false;
    model_opts.mean_model_degree_vec = {0};

    const gpflash::MllResult mll_result = eval_mll_with_grad(train_data, hp_val_struct, model_opts);
    const arma::mat X_post_mat = draw_uniform_mat(rng, kNdim, kNpost, 0.0, 1.0);
    const gpflash::PosteriorResult post_result =
            gpflash::make_posterior(train_data, hp_val_struct, model_opts).eval(X_post_mat);

    // Sigma = sigma_k^2 (K + eta I) + (1 + eta) V, V = diag(sig2_f_val_vec), since V is preconditioned with K, with
    // the nugget the MLL reports.
    const auto calc_kern_mat = [&hp_val_struct](const arma::mat& A_ndim_na_mat, const arma::mat& B_ndim_nb_mat) {
        return gpflash_test::calc_kmat_ref(KernelId::SqExp, A_ndim_na_mat, B_ndim_nb_mat, hp_val_struct.hp_gamma_vec);
    };
    const double hp_sig2_k = hp_val_struct.hp_sig2_k;
    const arma::mat& X_train_mat = train_data.X_ndim_ntrain_mat;
    const arma::mat Sigma_mat =
            hp_sig2_k * (calc_kern_mat(X_train_mat, X_train_mat) + mll_result.kmat_eta * arma::eye(kNtrain, kNtrain))
            + (1.0 + mll_result.kmat_eta) * arma::diagmat(train_data.sig2_f_val.sig2_vec());
    const arma::mat Sigma_inv_mat = arma::inv_sympd(Sigma_mat);
    double ln_det_val = 0.0, sign_val = 0.0;
    arma::log_det(ln_det_val, sign_val, Sigma_mat);
    const double mll_ref = -0.5 * arma::dot(train_data.f_val_train_vec, Sigma_inv_mat * train_data.f_val_train_vec)
            - 0.5 * ln_det_val - 0.5 * kNtrain * std::log(2.0 * arma::datum::pi);
    const arma::mat K_ntrain_npost_mat = calc_kern_mat(X_train_mat, X_post_mat);
    const arma::vec mean_ref_vec = hp_sig2_k * K_ntrain_npost_mat.t() * Sigma_inv_mat * train_data.f_val_train_vec;
    const arma::vec var_ref_vec =
            hp_sig2_k * (1.0 - hp_sig2_k * arma::sum(K_ntrain_npost_mat % (Sigma_inv_mat * K_ntrain_npost_mat), 0).t());

    const double mll_err = std::fabs(mll_result.mll - mll_ref) / std::fabs(mll_ref);
    const double mean_err = rel_err(post_result.mean_post_vec, mean_ref_vec);
    const double var_err = rel_err(post_result.var_post_vec, var_ref_vec);
    const double ln_det_err = std::fabs(mll_result.ln_det_sigma - ln_det_val) / std::max(std::fabs(ln_det_val), 1.0);
    const std::string detail = "mll " + format_err(mll_err) + ", ln|Sigma| " + format_err(ln_det_err) + ", mean "
            + format_err(mean_err) + ", var " + format_err(var_err);
    const double tol = gpflash_test::kTolReferenceImpl;
    return report(
            "vec_matches_dense", mll_err < tol && ln_det_err < tol && mean_err < tol && var_err < tol, detail.c_str());
}

// ── 4) The condition number ─────────────────────────────────────────────────────

// kappa(Sigma_corr) <= cond_max for every kernel, one noise value or one per point, with Sigma_corr built by the
// library's own steps. Hard cases: two collocated noise-free points among very noisy ones leave one direction at eta
// alone; a large gamma spreads an inner product kernel's diagonal (a point at the origin keeps it small), so one noise
// value is not uniform after P.
bool test_condition_bound() {
    const double cond_max = 1e10;
    const double hp_sig2_k = 0.8;
    std::mt19937_64 rng(6);
    arma::mat X_ndim_ntrain_mat = draw_uniform_mat(rng, kNdim, kNtrain, 0.0, 1.0);
    X_ndim_ntrain_mat.col(1) = X_ndim_ntrain_mat.col(0);
    X_ndim_ntrain_mat.col(2).zeros();  // the smallest diagonal an inner product kernel has
    arma::vec noise_hard_vec = 1e6 * arma::ones<arma::vec>(kNtrain);
    noise_hard_vec.head(2).zeros();
    const std::vector<arma::vec> noise_var_vec_list = {
            arma::vec(kNtrain, arma::fill::zeros),
            arma::vec(1e-2 * arma::ones<arma::vec>(kNtrain)),
            arma::vec(1e4 * arma::ones<arma::vec>(kNtrain)),
            arma::logspace(-6.0, 4.0, kNtrain),
            noise_hard_vec};
    gpflash::SymmetrySpec symmetry_spec;
    symmetry_spec.mirror_sign_vec = {-1.0, 1.0};
    const std::vector<std::pair<KernelId, gpflash::SymmetrySpec>> model_list = {
            {KernelId::SqExp, gpflash::SymmetrySpec()},
            {KernelId::Matern32, gpflash::SymmetrySpec()},
            {KernelId::Matern52, gpflash::SymmetrySpec()},
            {KernelId::RatQuad, gpflash::SymmetrySpec()},
            {KernelId::Periodic, gpflash::SymmetrySpec()},
            {KernelId::Linear, gpflash::SymmetrySpec()},
            {KernelId::Quadratic, gpflash::SymmetrySpec()},
            {KernelId::SqExp, symmetry_spec}};

    bool is_positive_definite = true;
    double cond_ratio_max = 0.0;
    for (const auto& model : model_list)
        for (const arma::vec& noise_var_vec : noise_var_vec_list)
            for (const double hp_gamma : {1e6, 1.0, 1e-3}) {
                for (const auto eig_max_ub_method :
                     {gpflash::EigMaxUbMethod::Gershgorin, gpflash::EigMaxUbMethod::Trace}) {
                    const auto& kern_fun = gpflash::kernel::kernel_by_id(model.first);
                    gpflash::HpVal hp_val_struct = make_hp_val(model.first);
                    hp_val_struct.hp_gamma_vec.fill(hp_gamma);
                    gpflash::ModelOptions model_opts;
                    model_opts.cond_max = cond_max;
                    model_opts.kmat_eig_max_ub_method = eig_max_ub_method;
                    model_opts.symmetry_spec = model.second;
                    const arma::vec kern_diag_noise_vec = gpflash::detail::calc_kern_diag_noise_vec(
                            noise_var_vec,
                            hp_sig2_k,
                            gpflash::detail::is_model_kern_diag_unity(kern_fun, model.second, /*has_f_grad=*/false));
                    gpflash::detail::KernelAssembly kern_assembly = gpflash::detail::build_kern_assembly(
                            kern_fun,
                            X_ndim_ntrain_mat,
                            kern_fun.calc_x_center_vec(X_ndim_ntrain_mat, model.second),
                            hp_val_struct,
                            model_opts,
                            /*n_post_cond_obs_max=*/0,
                            gpflash::detail::make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/false),
                            /*eval_grad=*/false,
                            kern_diag_noise_vec);
                    gpflash::detail::build_sigma_corr_inplace(
                            kern_assembly.Buffer_mat,
                            kern_assembly.kmat_eta_terms.eta,
                            noise_var_vec,
                            hp_sig2_k,
                            /*has_noise_in_K_corr=*/!kern_diag_noise_vec.is_empty());
                    const arma::vec eig_vec = arma::eig_sym(arma::symmatl(kern_assembly.Buffer_mat));
                    is_positive_definite = is_positive_definite && eig_vec.min() > 0.0;
                    cond_ratio_max = std::max(cond_ratio_max, (eig_vec.max() / eig_vec.min()) / cond_max);
                }
            }

    const std::string detail = "worst kappa / cond_max " + format_err(cond_ratio_max);
    return report("condition_bound", is_positive_definite && cond_ratio_max <= 1.0 + 1e-3, detail.c_str());
}

// ── 5) The noise in K_corr ──────────────────────────────────────────────────

// Every derivative where the noise is preconditioned with K, at a cond_max small enough that eta and its terms show.
// Gershgorin's eta moves with the hyperparameters; the trace's does not, which leaves the (1 + eta) factors alone.
bool test_noise_in_K_corr_grad_vs_fd(
        const KernelId kernel_id,
        const bool has_symmetry,
        const bool has_per_point_noise,
        const gpflash::EigMaxUbMethod eig_max_ub_method) {
    std::mt19937_64 rng(4);
    gpflash::TrainingData train_data = make_train_data(rng);
    gpflash::HpVal hp_val_struct = make_hp_val(kernel_id);
    // Every variance positive: Linear's K has rank n_dim + 1, so points of zero noise variance leave Sigma near
    // cond_max, where a difference is mostly rounding. The zeros are checked against the dense reference in check 3.
    if (has_per_point_noise) {
        train_data.sig2_f_val = arma::clamp(train_data.sig2_f_val.sig2_vec(), 1e-3, 1.0);
    } else {
        train_data.sig2_f_val = gpflash::NoiseSpec::estimated();
        hp_val_struct.hp_sig2_f_val = 0.02;
    }
    gpflash::ModelOptions model_opts = make_model_opts(kernel_id);
    model_opts.cond_max = 1e3;
    model_opts.kmat_eig_max_ub_method = eig_max_ub_method;
    if (has_symmetry) model_opts.symmetry_spec.mirror_sign_vec = {-1.0, 1.0};
    const gpflash::MllHpGrad mll_hp_grad = eval_mll_with_grad(train_data, hp_val_struct, model_opts).mll_hp_grad_struct;

    // The periodic MLL curves enough that the default step's truncation error, which goes as the step to the fourth,
    // exceeds the tolerance.
    const double step_val = (kernel_id == KernelId::Periodic ? 0.1 : 1.0) * gpflash_test::kFdStepGrad;
    const auto calc_fd = [&](const auto& set_hp) {
        return gpflash_test::calc_fd4_derivative(1.0, step_val, [&](const double factor) {
            gpflash::HpVal hp_at_struct = hp_val_struct;
            set_hp(hp_at_struct, factor);
            return eval_mll_with_grad(train_data, hp_at_struct, model_opts).mll;
        });
    };

    // Each stepped relatively, so each analytic derivative is multiplied by its hyperparameter.
    std::vector<double> d_mll_list, d_mll_fd_list;
    for (int i_dim = 0; i_dim < kNdim; ++i_dim) {
        d_mll_list.push_back(mll_hp_grad.d_mll_d_hp_gamma_vec(i_dim) * hp_val_struct.hp_gamma_vec(i_dim));
        d_mll_fd_list.push_back(
                calc_fd([i_dim](gpflash::HpVal& hp, const double factor) { hp.hp_gamma_vec(i_dim) *= factor; }));
    }
    for (arma::uword i_extra = 0; i_extra < hp_val_struct.hp_kern_extra_vec.n_elem; ++i_extra) {
        d_mll_list.push_back(mll_hp_grad.d_mll_d_hp_kern_extra_vec(i_extra) * hp_val_struct.hp_kern_extra_vec(i_extra));
        d_mll_fd_list.push_back(calc_fd(
                [i_extra](gpflash::HpVal& hp, const double factor) { hp.hp_kern_extra_vec(i_extra) *= factor; }));
    }
    d_mll_list.push_back(mll_hp_grad.d_mll_d_hp_sig2_k * hp_val_struct.hp_sig2_k);
    d_mll_fd_list.push_back(calc_fd([](gpflash::HpVal& hp, const double factor) { hp.hp_sig2_k *= factor; }));
    if (!has_per_point_noise) {
        d_mll_list.push_back(mll_hp_grad.d_mll_d_hp_sig2_f_val * hp_val_struct.hp_sig2_f_val);
        d_mll_fd_list.push_back(calc_fd([](gpflash::HpVal& hp, const double factor) { hp.hp_sig2_f_val *= factor; }));
    }

    const double err = rel_err(arma::vec(d_mll_list), arma::vec(d_mll_fd_list));
    const std::string detail = std::string(gpflash::kernel::kernel_by_id(kernel_id).kernel_name())
            + (has_symmetry ? ", symmetry" : "") + (has_per_point_noise ? ", per point" : ", estimated")
            + (eig_max_ub_method == gpflash::EigMaxUbMethod::Trace ? ", trace" : ", gershgorin") + ": rel err "
            + format_err(err);
    return report("noise_in_K_corr_grad_vs_fd", err < gpflash_test::kTolFdGrad, detail.c_str());
}

// ── 6) A fit ─────────────────────────────────────────────────────────────────

bool test_fit_keeps_noise_vars() {
    std::mt19937_64 rng(5);
    const gpflash::TrainingData train_data = make_train_data(rng);
    gpflash::OptzOptions optz_opts;
    const gpflash::MllOptzResult mll_optz_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);
    const gpflash::GpPosterior posterior = gpflash::make_posterior_from_fit(train_data, mll_optz_result);

    // The noise variances are the data's, so the fit leaves hp_sig2_f_val unset and searches hp_sig2_k.
    const gpflash::HpVal& hp_val_struct = mll_optz_result.hp_val_struct;
    const bool pass = hp_val_struct.hp_sig2_f_val < 0.0 && hp_val_struct.hp_sig2_k > 0.0
            && std::isfinite(mll_optz_result.mll())
            && arma::all(posterior.post_model_info().sig2_f_val_vec == train_data.sig2_f_val.sig2_vec());
    return report("fit_keeps_noise_vars", pass, "hp_sig2_f_val unset, the vector on the posterior");
}

// ── 7) Saved and loaded ──────────────────────────────────────────────────────

#if GPFLASH_HAVE_POSTERIOR_CACHE
bool test_cache_round_trip() {
    std::mt19937_64 rng(6);
    const gpflash::TrainingData train_data = make_train_data(rng);
    const gpflash::HpVal hp_val_struct = make_hp_val(KernelId::Matern52);
    const gpflash::ModelOptions model_opts = make_model_opts(KernelId::Matern52);
    const std::string path = "test_noise_var_vec_round_trip.h5";
    gpflash::make_posterior(train_data, hp_val_struct, model_opts).save_precompute(path);

    const gpflash::cache::CacheInfo cache_info = gpflash::cache::peek_info(path);
    const bool is_header_ok = cache_info.format_version == gpflash::cache::cache_format_version
            && cache_info.format_minor_version == gpflash::cache::cache_format_minor_version
            && cache_info.has_sig2_f_val_vec
            && arma::all(cache_info.post_model_info.sig2_f_val_vec == train_data.sig2_f_val.sig2_vec());
    const gpflash::GpPosterior loaded_posterior =
            gpflash::load_posterior_verified(path, train_data, hp_val_struct, model_opts);
    const bool is_loaded_ok =
            arma::all(loaded_posterior.post_model_info().sig2_f_val_vec == train_data.sig2_f_val.sig2_vec());

    // Another vector is other inputs, so the verified load refuses the file.
    gpflash::TrainingData other_data = train_data;
    arma::vec other_sig2_f_val_vec = train_data.sig2_f_val.sig2_vec();
    other_sig2_f_val_vec(1) *= 2.0;
    other_data.sig2_f_val = other_sig2_f_val_vec;
    const bool is_other_refused = gpflash_test::rejects(
            [&] { gpflash::load_posterior_verified(path, other_data, hp_val_struct, model_opts); });
    std::remove(path.c_str());

    const std::string detail = "header " + std::to_string(is_header_ok) + ", loaded " + std::to_string(is_loaded_ok)
            + ", other vector refused " + std::to_string(is_other_refused);
    return report("cache_round_trip", is_header_ok && is_loaded_ok && is_other_refused, detail.c_str());
}
#else
bool test_cache_round_trip() {
    std::printf("  %-42s SKIPPED  no posterior cache in this build\n", "cache_round_trip");
    return true;
}
#endif

// ── 8) Refusals ──────────────────────────────────────────────────────────────

bool test_refusals() {
    std::mt19937_64 rng(7);
    const gpflash::TrainingData train_data = make_train_data(rng);
    const gpflash::HpVal hp_val_struct = make_hp_val(KernelId::SqExp);
    const gpflash::ModelOptions model_opts = make_model_opts(KernelId::SqExp);
    const auto rejects_noise = [&](const arma::vec& sig2_f_val_vec) {
        gpflash::TrainingData bad_data = train_data;
        bad_data.sig2_f_val = sig2_f_val_vec;
        return gpflash_test::rejects([&] { eval_mll_with_grad(bad_data, hp_val_struct, model_opts); });
    };
    const arma::vec& sig2_f_val_vec = train_data.sig2_f_val.sig2_vec();
    arma::vec negative_vec = sig2_f_val_vec, non_finite_vec = sig2_f_val_vec;
    negative_vec(0) = -1e-3;
    non_finite_vec(0) = arma::datum::nan;
    gpflash::HpVal hp_val_with_estimate = hp_val_struct;
    hp_val_with_estimate.hp_sig2_f_val = 0.02;

    const bool ok = !rejects_noise(sig2_f_val_vec) && rejects_noise(sig2_f_val_vec.head(kNtrain - 1))
            && rejects_noise(arma::vec()) && rejects_noise(negative_vec) && rejects_noise(non_finite_vec)
            && gpflash_test::rejects([&] { eval_mll_with_grad(train_data, hp_val_with_estimate, model_opts); });
    return report("refusals", ok);
}

}  // namespace

int main() {
    std::printf("== GpFlash per-point noise variances ==\n");
    bool ok = test_constant_vec_matches_scalar();
    ok &= test_zero_vec_is_noise_free();
    ok &= test_vec_matches_dense();
    ok &= test_condition_bound();
    for (const auto eig_max_ub_method : {gpflash::EigMaxUbMethod::Gershgorin, gpflash::EigMaxUbMethod::Trace}) {
        const auto check_grad = [&](const KernelId kernel_id, const bool has_symmetry, const bool has_per_point_noise) {
            ok &= test_noise_in_K_corr_grad_vs_fd(kernel_id, has_symmetry, has_per_point_noise, eig_max_ub_method);
        };
        check_grad(KernelId::SqExp, /*has_symmetry=*/false, /*has_per_point_noise=*/true);
        check_grad(KernelId::RatQuad, /*has_symmetry=*/false, /*has_per_point_noise=*/true);
        check_grad(KernelId::Periodic, /*has_symmetry=*/false, /*has_per_point_noise=*/true);
        check_grad(KernelId::SqExp, /*has_symmetry=*/true, /*has_per_point_noise=*/true);
        check_grad(KernelId::Linear, /*has_symmetry=*/false, /*has_per_point_noise=*/false);
        check_grad(KernelId::Linear, /*has_symmetry=*/false, /*has_per_point_noise=*/true);
        check_grad(KernelId::SqExp, /*has_symmetry=*/true, /*has_per_point_noise=*/false);
    }
    ok &= test_fit_keeps_noise_vars();
    ok &= test_cache_round_trip();
    ok &= test_refusals();
    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return ok ? 0 : 1;
}
