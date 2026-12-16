// The mean model variance, PosteriorOptions::include_mean_model_var and JointPosteriorOptions::include_mean_model_var:
// the variance universal Kriging gives, which adds the uncertainty in the mean model weights. What this file asserts,
// each behavior in its own function:
//
//   1) vs_dense                 the variance and the joint covariance match a dense reference written out here, for a
//                               constant and a linear mean model, single query and batch
//   2) far_field_constant_mean  far from the data, a constant mean model's variance tends to
//                               sigma_k^2 + 1 / (1^T Sigma^-1 1), the closed form
//   3) off_by_default           the option off gives exactly the variance of a query that never names it, and with no
//                               mean model weights the option changes nothing
//   4) grad_vs_fd               the variance gradient matches central differences, single query and batch, for every
//                               kernel and both symmetry parities
//   5) joint_matches_marginal   each joint covariance's diagonal is the marginal variance, the nugget off
//   6) joint_grad_vs_fd         the joint posterior's gradient matches central differences, with and without the
//                               nugget, with one set of shared points and with several, and at cond_max = 10 so
//                               the nugget's term shows
//   7) joint_blocks_match_full return_cov_blocks gives the full form's blocks and gradient
//   8) joint_cov_nugget         every covariance with the term factors with condition number at most cond_max, and its
//                               nugget is at least the one without the term
//   9) cache_round_trip         a saved and reloaded posterior gives the same variance, bit for bit (with the cache)
//  10) refusals                 a conditioned posterior, and a file without the term's data (with the cache), refuse
//                               the option and still serve the variance without it
#include <algorithm>
#include <armadillo>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>

#include "GpFlashTestSupport.hpp"
#include "gpflash/kernels/KernelDispatch.hpp"          // kernel_by_id
#include "gpflash/posterior_build/PosteriorBuild.hpp"  // make_posterior
#if GPFLASH_HAVE_POSTERIOR_CACHE
#include "gpflash/posterior_cache/CacheLayout.hpp"  // the header slots the refusal test rewrites
#endif
#include "gpflash/posterior_eval/GpPosterior.hpp"  // GpPosterior, JointPosteriorEval
#include "gpflash/training/EvalMllDispatch.hpp"    // eval_mll, for the reference's nugget

using gpflash::kernel::KernelId;
using gpflash_test::draw_normal;
using gpflash_test::format_err;
using gpflash_test::kTolAltPath;
using gpflash_test::rejects;
using gpflash_test::report;

namespace {

constexpr int kNdim = 3;
constexpr int kNtrain = 25;
constexpr int kNjoint = 3;
constexpr int kNgroup = 2;

constexpr double kTolDense = 1e-9;  // the dense reference inverts Sigma, so rounding times its condition number
constexpr double kTolFd = 1e-6;

// The central-difference step. For the stationary kernels it keeps truncation and rounding both near 1e-9. The
// polynomial kernels' posteriors are low-degree in x, so truncation stays small at a larger step, and their large
// kernel values make rounding the error that matters: at 1e-5 their errors came within 10x of kTolFd, at 1e-4 they
// are near 1e-8.
constexpr double kFdStep = 1e-5;
constexpr double kFdStepPolynomial = 1e-4;

double calc_fd_step(const KernelId kernel_id) {
    return kernel_id == KernelId::Linear || kernel_id == KernelId::Quadratic ? kFdStepPolynomial : kFdStep;
}

enum class SymmetryKind { None, Even, Odd };

struct ModelCase {
    KernelId kernel_id;
    SymmetryKind symmetry_kind;
};

const ModelCase kModelCases[] = {
        {KernelId::SqExp, SymmetryKind::None},
        {KernelId::Matern52, SymmetryKind::None},
        {KernelId::Matern32, SymmetryKind::None},
        {KernelId::RatQuad, SymmetryKind::None},
        {KernelId::Periodic, SymmetryKind::None},
        {KernelId::Linear, SymmetryKind::None},
        {KernelId::Quadratic, SymmetryKind::None},
        {KernelId::SqExp, SymmetryKind::Even},
        {KernelId::Matern52, SymmetryKind::Odd},
        {KernelId::Periodic, SymmetryKind::Even},
};

std::string describe(const ModelCase& model_case) {
    std::string name = gpflash::kernel::kernel_by_id(model_case.kernel_id).kernel_name();
    if (model_case.symmetry_kind == SymmetryKind::Even) name += ", even symmetry";
    if (model_case.symmetry_kind == SymmetryKind::Odd) name += ", odd symmetry";
    return name;
}

struct MeanModelVarCase {
    gpflash::TrainingData train_data;
    gpflash::HpVal hp_val_struct;
    gpflash::ModelOptions model_opts;
};

// A mean model in every case, so the term is never trivially zero: without symmetry, the constant and a linear column
// per dimension; with symmetry, the columns of its parity about the mirror on dimension 0: for even, the constant,
// x_0^2 and the unflipped x_1 and x_2; for odd, x_0 alone (one weight). hp_sig2_k and the noise are non-unit.
MeanModelVarCase make_case(const ModelCase& model_case, std::mt19937_64& rng) {
    MeanModelVarCase test_case;
    test_case.train_data.X_ndim_ntrain_mat.set_size(kNdim, kNtrain);
    for (double& x_val : test_case.train_data.X_ndim_ntrain_mat) x_val = draw_normal(rng);
    test_case.train_data.f_val_train_vec.set_size(kNtrain);
    for (double& f_val : test_case.train_data.f_val_train_vec) f_val = draw_normal(rng);
    test_case.train_data.sig2_f_val = 0.013;

    const gpflash::kernel::KernelBase& kern_fun = gpflash::kernel::kernel_by_id(model_case.kernel_id);
    test_case.hp_val_struct.hp_gamma_vec = {0.72, 0.81, 0.65};
    test_case.hp_val_struct.hp_kern_extra_vec = arma::vec(1.3 * arma::ones<arma::vec>(kern_fun.n_hp_kern_extra(kNdim)));
    test_case.hp_val_struct.hp_sig2_k = 2.7;
    test_case.model_opts.kernel_id = model_case.kernel_id;
    test_case.model_opts.mean_model_degree_vec = {1};
    if (model_case.symmetry_kind != SymmetryKind::None) {
        test_case.model_opts.symmetry_spec.mirror_sign_vec = {-1.0, 1.0, 1.0};
        const bool is_even = model_case.symmetry_kind == SymmetryKind::Even;
        test_case.model_opts.symmetry_spec.is_even_symmetry = is_even;
        test_case.model_opts.has_mean_model_constant = is_even;
        test_case.model_opts.mean_model_degree_vec = is_even ? arma::uvec{2, 1, 1} : arma::uvec{1, 0, 0};
    }
    return test_case;
}

gpflash::GpPosterior make_case_posterior(const MeanModelVarCase& test_case) {
    return gpflash::make_posterior(test_case.train_data, test_case.hp_val_struct, test_case.model_opts);
}

arma::mat draw_points_mat(std::mt19937_64& rng, const arma::uword n_point) {
    arma::mat X_ndim_npoint_mat(kNdim, n_point);
    for (double& x_val : X_ndim_npoint_mat) x_val = draw_normal(rng);
    return X_ndim_npoint_mat;
}

arma::cube draw_points_cube(std::mt19937_64& rng, const arma::uword n_joint, const arma::uword n_group) {
    arma::cube X_ndim_njoint_ngroup_cube(kNdim, n_joint, n_group);
    for (double& x_val : X_ndim_njoint_ngroup_cube) x_val = draw_normal(rng);
    return X_ndim_njoint_ngroup_cube;
}

gpflash::PosteriorOptions make_post_opts(const bool include_mean_model_var, const bool return_var_gradient = false) {
    gpflash::PosteriorOptions post_opts;
    post_opts.include_mean_model_var = include_mean_model_var;
    post_opts.return_var_gradient = return_var_gradient;
    return post_opts;
}

gpflash::JointPosteriorOptions make_joint_post_opts(
        const bool include_mean_model_var, const bool keep_gradient_data, const bool add_cov_nugget) {
    gpflash::JointPosteriorOptions joint_post_opts;
    joint_post_opts.include_mean_model_var = include_mean_model_var;
    joint_post_opts.keep_gradient_data = keep_gradient_data;
    joint_post_opts.add_cov_nugget = add_cov_nugget;
    return joint_post_opts;
}

double max_abs(const arma::mat& A_mat) { return arma::abs(A_mat).max(); }

double rel_err(const arma::mat& actual_mat, const arma::mat& expected_mat) {
    return max_abs(actual_mat - expected_mat) / (max_abs(expected_mat) + 1e-300);
}

double rel_err(const arma::cube& actual_cube, const arma::cube& expected_cube) {
    return rel_err(arma::mat(arma::vectorise(actual_cube)), arma::mat(arma::vectorise(expected_cube)));
}

// ── 1) The dense reference ───────────────────────────────────────────────────

arma::mat calc_sq_exp_kern_mat(const arma::mat& A_ndim_na_mat, const arma::mat& B_ndim_nb_mat, const arma::vec& g_vec) {
    arma::mat K_na_nb_mat(A_ndim_na_mat.n_cols, B_ndim_nb_mat.n_cols);
    for (arma::uword i_a = 0; i_a < A_ndim_na_mat.n_cols; ++i_a)
        for (arma::uword i_b = 0; i_b < B_ndim_nb_mat.n_cols; ++i_b) {
            const arma::vec rdot_vec = g_vec % (A_ndim_na_mat.col(i_a) - B_ndim_nb_mat.col(i_b));
            K_na_nb_mat(i_a, i_b) = std::exp(-0.5 * arma::dot(rdot_vec, rdot_vec));
        }
    return K_na_nb_mat;
}

// The basis written out: the constant, then x_d for every dimension when is_linear.
arma::mat calc_basis_ref_mat(const arma::mat& X_ndim_npoint_mat, const bool is_linear) {
    arma::mat Basis_npoint_nbasis_mat(X_ndim_npoint_mat.n_cols, is_linear ? 1 + kNdim : 1, arma::fill::ones);
    if (is_linear) Basis_npoint_nbasis_mat.cols(1, kNdim) = X_ndim_npoint_mat.t();
    return Basis_npoint_nbasis_mat;
}

// The dense Sigma of the SqExp case: sigma_k^2 (K + eta I) + sig2_f_val I.
arma::mat calc_sigma_ref_mat(const MeanModelVarCase& test_case) {
    const double hp_sig2_k = test_case.hp_val_struct.hp_sig2_k;
    const arma::mat& X_train_mat = test_case.train_data.X_ndim_ntrain_mat;
    const double kmat_eta =
            gpflash::eval_mll(test_case.train_data, test_case.hp_val_struct, test_case.model_opts).kmat_eta;
    return hp_sig2_k * (1.0 + kmat_eta) * arma::eye(kNtrain, kNtrain)
            + hp_sig2_k
            * (calc_sq_exp_kern_mat(X_train_mat, X_train_mat, test_case.hp_val_struct.hp_gamma_vec)
               - arma::eye(kNtrain, kNtrain))
            + test_case.train_data.sig2_f_val * arma::eye(kNtrain, kNtrain);
}

// The universal Kriging covariance of X_post, from Sigma, Basis and the mean model nugget alone:
//   sigma_k^2 K_pp - sigma_k^4 K_tp^T Sigma^-1 K_tp + U^T Zt^-1 U,  U = Basis_p^T - sigma_k^2 Basis^T Sigma^-1 K_tp
arma::mat calc_cov_ref_mat(
        const MeanModelVarCase& test_case,
        const gpflash::GpPosterior& posterior,
        const arma::mat& X_ndim_npost_mat,
        const bool is_linear) {
    const double hp_sig2_k = test_case.hp_val_struct.hp_sig2_k;
    const arma::vec& hp_gamma_vec = test_case.hp_val_struct.hp_gamma_vec;
    const arma::mat& X_train_mat = test_case.train_data.X_ndim_ntrain_mat;
    const double mean_model_eta = posterior.post_model_info().mean_model_eta;
    const arma::mat Sigma_inv_mat = arma::inv_sympd(calc_sigma_ref_mat(test_case));
    const arma::mat Basis_mat = calc_basis_ref_mat(X_train_mat, is_linear);
    arma::mat Zt_mat = Basis_mat.t() * Sigma_inv_mat * Basis_mat;
    Zt_mat.diag() *= 1.0 + mean_model_eta;

    const arma::mat K_tp_mat = calc_sq_exp_kern_mat(X_train_mat, X_ndim_npost_mat, hp_gamma_vec);
    const arma::mat K_pp_mat = calc_sq_exp_kern_mat(X_ndim_npost_mat, X_ndim_npost_mat, hp_gamma_vec);
    const arma::mat U_mat =
            calc_basis_ref_mat(X_ndim_npost_mat, is_linear).t() - hp_sig2_k * Basis_mat.t() * Sigma_inv_mat * K_tp_mat;
    return hp_sig2_k * K_pp_mat - hp_sig2_k * hp_sig2_k * K_tp_mat.t() * Sigma_inv_mat * K_tp_mat
            + U_mat.t() * arma::solve(Zt_mat, U_mat);
}

bool test_vs_dense(const char* name, const bool is_linear) {
    std::mt19937_64 rng(11);
    MeanModelVarCase test_case = make_case({KernelId::SqExp, SymmetryKind::None}, rng);
    test_case.model_opts.mean_model_degree_vec = {is_linear ? 1u : 0u};
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    const arma::mat X_ndim_npost_mat = draw_points_mat(rng, 6);
    const arma::mat cov_ref_mat = calc_cov_ref_mat(test_case, posterior, X_ndim_npost_mat, is_linear);
    const arma::vec var_ref_vec = cov_ref_mat.diag();

    const arma::vec var_batch_vec = posterior.eval(X_ndim_npost_mat, make_post_opts(true)).var_post_vec;
    arma::vec var_single_vec(X_ndim_npost_mat.n_cols);
    for (arma::uword i_post = 0; i_post < X_ndim_npost_mat.n_cols; ++i_post)
        var_single_vec(i_post) =
                posterior.eval(arma::vec(X_ndim_npost_mat.col(i_post)), make_post_opts(true)).var_post_vec(0);
    const arma::mat cov_joint_mat =
            posterior.eval_joint_post(X_ndim_npost_mat, make_joint_post_opts(true, false, false))
                    .result()
                    .cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(0);

    // Without the term, the variance falls short of the reference by the term, which is not small at every point, so
    // the agreement above cannot come from a term too small to see.
    const arma::vec var_without_vec = posterior.eval(X_ndim_npost_mat, make_post_opts(false)).var_post_vec;
    const double term_share = arma::max((var_ref_vec - var_without_vec) / var_ref_vec);

    const double batch_err = rel_err(var_batch_vec, var_ref_vec);
    const double single_err = rel_err(var_single_vec, var_ref_vec);
    const double joint_err = rel_err(cov_joint_mat, cov_ref_mat);
    const bool pass = batch_err < kTolDense && single_err < kTolDense && joint_err < kTolDense && term_share > 1e-3;
    const std::string detail = "batch " + format_err(batch_err) + "  single " + format_err(single_err) + "  joint "
            + format_err(joint_err) + "  largest term share " + format_err(term_share);
    return report(name, pass, detail.c_str());
}

// ── 2) The far field of a constant mean model ────────────────────────────────

bool test_far_field_constant_mean() {
    std::mt19937_64 rng(12);
    MeanModelVarCase test_case = make_case({KernelId::SqExp, SymmetryKind::None}, rng);
    test_case.model_opts.mean_model_degree_vec = {0};
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);

    // At x = 1e3 in every dimension k_* = exp(-0.5 ||gamma (x - x_k)||^2) underflows to 0, so the far field is reached
    // exactly: U = 1 and the variance is sigma_k^2 + 1 / (1^T Sigma^-1 1), the mean model nugget being 0 with one
    // weight. Only the two inversions of Sigma differ, by rounding times its condition number, as in 1).
    const arma::mat X_far_mat = arma::mat(1e3 * arma::ones<arma::mat>(kNdim, 1));
    const double var_val = posterior.eval(X_far_mat, make_post_opts(true)).var_post_vec(0);
    const double var_without_val = posterior.eval(X_far_mat, make_post_opts(false)).var_post_vec(0);
    const double hp_sig2_k = test_case.hp_val_struct.hp_sig2_k;
    const arma::vec ones_vec = arma::ones<arma::vec>(kNtrain);
    const double var_ref = hp_sig2_k + 1.0 / arma::dot(ones_vec, arma::solve(calc_sigma_ref_mat(test_case), ones_vec));

    const double err = std::fabs(var_val - var_ref) / var_ref;
    const bool pass = err < kTolDense && var_without_val == hp_sig2_k && var_val > hp_sig2_k;
    const std::string detail = "err " + format_err(err) + "  term " + format_err(var_val - hp_sig2_k);
    return report("far_field_constant_mean", pass, detail.c_str());
}

// ── 3) Off by default, and nothing without weights ───────────────────────────

bool test_off_by_default() {
    std::mt19937_64 rng(13);
    const MeanModelVarCase test_case = make_case({KernelId::Matern52, SymmetryKind::None}, rng);
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    const arma::mat X_ndim_npost_mat = draw_points_mat(rng, 5);

    gpflash::PosteriorOptions default_opts;
    default_opts.return_var_gradient = true;
    const gpflash::PosteriorResult default_result = posterior.eval(X_ndim_npost_mat, default_opts);
    const gpflash::PosteriorResult off_result = posterior.eval(X_ndim_npost_mat, make_post_opts(false, true));
    const bool is_off_default = !gpflash::PosteriorOptions().include_mean_model_var
            && !gpflash::JointPosteriorOptions().include_mean_model_var
            && arma::approx_equal(default_result.var_post_vec, off_result.var_post_vec, "absdiff", 0.0)
            && arma::approx_equal(
                    default_result.d_var_post_d_x_post_ndim_npost_mat,
                    off_result.d_var_post_d_x_post_ndim_npost_mat,
                    "absdiff",
                    0.0);

    // No constant and no power: no weights, so the term is zero and the option a no-op.
    MeanModelVarCase zero_mean_case = test_case;
    zero_mean_case.model_opts.has_mean_model_constant = false;
    zero_mean_case.model_opts.mean_model_degree_vec = {0};
    const gpflash::GpPosterior zero_mean_posterior = make_case_posterior(zero_mean_case);
    const gpflash::PosteriorResult zero_on_result =
            zero_mean_posterior.eval(X_ndim_npost_mat, make_post_opts(true, true));
    const gpflash::PosteriorResult zero_off_result =
            zero_mean_posterior.eval(X_ndim_npost_mat, make_post_opts(false, true));
    const bool is_zero_mean_noop = arma::approx_equal(
                                           zero_on_result.var_post_vec, zero_off_result.var_post_vec, "absdiff", 0.0)
            && arma::approx_equal(zero_on_result.d_var_post_d_x_post_ndim_npost_mat,
                                  zero_off_result.d_var_post_d_x_post_ndim_npost_mat,
                                  "absdiff",
                                  0.0);

    const bool pass = is_off_default && is_zero_mean_noop;
    const std::string detail =
            "off_default " + std::to_string(is_off_default) + "  zero_mean_noop " + std::to_string(is_zero_mean_noop);
    return report("off_by_default", pass, detail.c_str());
}

// ── 4) The variance gradient ─────────────────────────────────────────────────

bool test_grad_vs_fd(const ModelCase& model_case) {
    std::mt19937_64 rng(14);
    const MeanModelVarCase test_case = make_case(model_case, rng);
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    const arma::mat X_ndim_npost_mat = draw_points_mat(rng, 4);
    const double fd_step = calc_fd_step(model_case.kernel_id);

    const gpflash::PosteriorResult batch_result = posterior.eval(X_ndim_npost_mat, make_post_opts(true, true));
    arma::mat d_var_single_mat(arma::size(X_ndim_npost_mat));
    arma::mat d_var_fd_mat(arma::size(X_ndim_npost_mat));
    arma::vec var_single_vec(X_ndim_npost_mat.n_cols);
    for (arma::uword i_post = 0; i_post < X_ndim_npost_mat.n_cols; ++i_post) {
        const arma::vec x_post_vec = X_ndim_npost_mat.col(i_post);
        const gpflash::PosteriorResult single_result = posterior.eval(x_post_vec, make_post_opts(true, true));
        var_single_vec(i_post) = single_result.var_post_vec(0);
        d_var_single_mat.col(i_post) = single_result.d_var_post_d_x_post_ndim_npost_mat.col(0);
        for (int i_dim = 0; i_dim < kNdim; ++i_dim) {
            arma::vec x_step_vec = x_post_vec;
            x_step_vec(i_dim) += fd_step;
            const double var_plus_val = posterior.eval(x_step_vec, make_post_opts(true)).var_post_vec(0);
            x_step_vec(i_dim) -= 2.0 * fd_step;
            const double var_minus_val = posterior.eval(x_step_vec, make_post_opts(true)).var_post_vec(0);
            d_var_fd_mat(i_dim, i_post) = (var_plus_val - var_minus_val) / (2.0 * fd_step);
        }
    }

    const double fd_err = rel_err(batch_result.d_var_post_d_x_post_ndim_npost_mat, d_var_fd_mat);
    const double single_batch_err = rel_err(d_var_single_mat, batch_result.d_var_post_d_x_post_ndim_npost_mat)
            + rel_err(var_single_vec, batch_result.var_post_vec);
    const bool pass = fd_err < kTolFd && single_batch_err < kTolAltPath;
    const std::string name = "grad_vs_fd (" + describe(model_case) + ")";
    const std::string detail = "fd " + format_err(fd_err) + "  single_vs_batch " + format_err(single_batch_err);
    return report(name.c_str(), pass, detail.c_str());
}

// ── 5) The joint covariance's diagonal ───────────────────────────────────────

bool test_joint_matches_marginal(const ModelCase& model_case) {
    std::mt19937_64 rng(15);
    const MeanModelVarCase test_case = make_case(model_case, rng);
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    const arma::cube X_cube = draw_points_cube(rng, kNjoint, kNgroup);

    const gpflash::JointPosteriorResult joint_result =
            posterior.eval_joint_post(X_cube, make_joint_post_opts(true, false, false)).result();
    double err = 0.0;
    for (arma::uword i_group = 0; i_group < X_cube.n_slices; ++i_group) {
        const arma::vec var_vec = posterior.eval(arma::mat(X_cube.slice(i_group)), make_post_opts(true)).var_post_vec;
        err = std::max(
                err,
                rel_err(arma::vec(joint_result.cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(i_group).diag()),
                        var_vec));
    }
    const std::string name = "joint_matches_marginal (" + describe(model_case) + ")";
    return report(name.c_str(), err < kTolAltPath, ("err " + format_err(err)).c_str());
}

// ── 6) The joint gradient ────────────────────────────────────────────────────

// g . mean + G . cov over every group's full covariance.
double calc_obj_val(
        const gpflash::JointPosteriorResult& joint_result, const arma::mat& g_mat, const arma::cube& G_cube) {
    return arma::accu(g_mat % joint_result.mean_ngrouppoint_ngroup_mat)
            + arma::accu(G_cube % joint_result.cov_ngrouppoint_ngrouppoint_ngroup_cube);
}

// The gradient with respect to the shared points (n_dim, n_shared, n_set) and the joint points against central
// differences, as one relative error, for a random g and an asymmetric random G.
double calc_joint_grad_fd_err(
        const gpflash::GpPosterior& posterior,
        const arma::cube& X_shared_cube,
        const arma::cube& X_cube,
        const bool add_cov_nugget,
        const double fd_step,
        std::mt19937_64& rng) {
    const arma::uword n_group_point = X_shared_cube.n_cols + X_cube.n_cols;
    arma::mat g_mat(n_group_point, X_cube.n_slices);
    for (double& g_val : g_mat) g_val = draw_normal(rng);
    arma::cube G_cube(n_group_point, n_group_point, X_cube.n_slices);
    for (double& g_val : G_cube) g_val = draw_normal(rng);

    const auto eval_obj = [&](const arma::cube& X_shared_step_cube, const arma::cube& X_step_cube) {
        return calc_obj_val(
                posterior
                        .eval_joint_post(
                                X_shared_step_cube, X_step_cube, make_joint_post_opts(true, false, add_cov_nugget))
                        .result(),
                g_mat,
                G_cube);
    };
    const gpflash::JointPosteriorGrad joint_grad =
            posterior.eval_joint_post(X_shared_cube, X_cube, make_joint_post_opts(true, true, add_cov_nugget))
                    .calc_d_obj_d_x_post(g_mat, G_cube);

    arma::mat d_obj_d_x_shared_fd_mat(arma::size(joint_grad.d_obj_d_x_shared_ndim_nshared_mat));
    for (arma::uword i_elem = 0; i_elem < X_shared_cube.n_elem; ++i_elem) {
        arma::cube X_shared_step_cube = X_shared_cube;
        X_shared_step_cube(i_elem) += fd_step;
        const double obj_plus_val = eval_obj(X_shared_step_cube, X_cube);
        X_shared_step_cube(i_elem) -= 2.0 * fd_step;
        const double obj_minus_val = eval_obj(X_shared_step_cube, X_cube);
        d_obj_d_x_shared_fd_mat(i_elem) = (obj_plus_val - obj_minus_val) / (2.0 * fd_step);
    }
    arma::cube d_obj_d_x_fd_cube(arma::size(joint_grad.d_obj_d_x_post_ndim_njoint_ngroup_cube));
    for (arma::uword i_elem = 0; i_elem < X_cube.n_elem; ++i_elem) {
        arma::cube X_step_cube = X_cube;
        X_step_cube(i_elem) += fd_step;
        const double obj_plus_val = eval_obj(X_shared_cube, X_step_cube);
        X_step_cube(i_elem) -= 2.0 * fd_step;
        const double obj_minus_val = eval_obj(X_shared_cube, X_step_cube);
        d_obj_d_x_fd_cube(i_elem) = (obj_plus_val - obj_minus_val) / (2.0 * fd_step);
    }

    const double joint_err = rel_err(joint_grad.d_obj_d_x_post_ndim_njoint_ngroup_cube, d_obj_d_x_fd_cube);
    const double shared_err = X_shared_cube.n_elem == 0
            ? 0.0
            : rel_err(joint_grad.d_obj_d_x_shared_ndim_nshared_mat, d_obj_d_x_shared_fd_mat);
    return std::max(joint_err, shared_err);
}

bool test_joint_grad_vs_fd(const ModelCase& model_case) {
    std::mt19937_64 rng(16);
    const MeanModelVarCase test_case = make_case(model_case, rng);
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    const double fd_step = calc_fd_step(model_case.kernel_id);
    const arma::cube X_cube = draw_points_cube(rng, kNjoint, 4);
    const arma::cube no_shared_cube(kNdim, 0, 1);
    const arma::cube one_set_cube = draw_points_cube(rng, 2, 1);
    const arma::cube two_sets_cube = draw_points_cube(rng, 2, 2);

    const double no_shared_err = std::max(
            calc_joint_grad_fd_err(posterior, no_shared_cube, X_cube, /*add_cov_nugget=*/false, fd_step, rng),
            calc_joint_grad_fd_err(posterior, no_shared_cube, X_cube, /*add_cov_nugget=*/true, fd_step, rng));
    const double one_set_err =
            calc_joint_grad_fd_err(posterior, one_set_cube, X_cube, /*add_cov_nugget=*/true, fd_step, rng);
    const double two_sets_err =
            calc_joint_grad_fd_err(posterior, two_sets_cube, X_cube, /*add_cov_nugget=*/true, fd_step, rng);

    const bool pass = no_shared_err < kTolFd && one_set_err < kTolFd && two_sets_err < kTolFd;
    const std::string name = "joint_grad_vs_fd (" + describe(model_case) + ")";
    const std::string detail = "no_shared " + format_err(no_shared_err) + "  one_set " + format_err(one_set_err)
            + "  two_sets " + format_err(two_sets_err);
    return report(name.c_str(), pass, detail.c_str());
}

// The nugget's own share of the gradient is 1 / (cond_max - 1) of the rest, below what central differences resolve,
// so it is checked at a cond_max low enough to make it large.
bool test_joint_grad_large_nugget() {
    std::mt19937_64 rng(17);
    MeanModelVarCase test_case = make_case({KernelId::SqExp, SymmetryKind::None}, rng);
    test_case.model_opts.cond_max = 10.0;
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    const arma::cube X_cube = draw_points_cube(rng, kNjoint, kNgroup);
    const double err = calc_joint_grad_fd_err(posterior, draw_points_cube(rng, 2, 1), X_cube, true, kFdStep, rng);
    return report("joint_grad_large_nugget", err < kTolFd, ("err " + format_err(err)).c_str());
}

// ── 7) The block form ────────────────────────────────────────────────────────

bool test_joint_blocks_match_full() {
    std::mt19937_64 rng(18);
    MeanModelVarCase test_case = make_case({KernelId::Matern52, SymmetryKind::None}, rng);
    test_case.model_opts.cond_max = 10.0;  // a nugget large enough that its gradient term counts
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    const arma::mat X_shared_mat = draw_points_mat(rng, 2);
    const arma::cube X_cube = draw_points_cube(rng, kNjoint, kNgroup);
    const arma::uword n_shared = X_shared_mat.n_cols;
    const arma::uword n_group_point = n_shared + kNjoint;
    const arma::span shared_span(0, n_shared - 1), joint_span(n_shared, n_group_point - 1);

    const gpflash::JointPosteriorEval full_eval =
            posterior.eval_joint_post(X_shared_mat, X_cube, make_joint_post_opts(true, true, true));
    gpflash::JointPosteriorOptions blocks_opts = make_joint_post_opts(true, true, true);
    blocks_opts.return_cov_blocks = true;
    const gpflash::JointPosteriorEval blocks_eval = posterior.eval_joint_post(X_shared_mat, X_cube, blocks_opts);
    const gpflash::JointPosteriorResult& full_result = full_eval.result();
    const gpflash::JointPosteriorResult& blocks_result = blocks_eval.result();

    // The blocks, eta_g added back, against the full covariances; and block derivatives formed from a full G.
    double cov_err = 0.0;
    arma::mat g_mat(n_group_point, kNgroup);
    for (double& g_val : g_mat) g_val = draw_normal(rng);
    arma::cube G_cube(n_group_point, n_group_point, kNgroup);
    for (double& g_val : G_cube) g_val = draw_normal(rng);
    arma::mat d_obj_d_cov_shared_mat(n_shared, n_shared, arma::fill::zeros);
    arma::cube d_obj_d_cov_shared_joint_cube(n_shared, kNjoint, kNgroup);
    arma::cube d_obj_d_cov_joint_cube(kNjoint, kNjoint, kNgroup);
    arma::vec d_obj_d_cov_eta_vec(kNgroup);
    for (arma::uword i_group = 0; i_group < kNgroup; ++i_group) {
        const double cov_eta = blocks_result.cov_eta_vec(i_group);
        const arma::mat& cov_full_mat = full_result.cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(i_group);
        cov_err = std::max(
                {cov_err,
                 rel_err(arma::mat(cov_full_mat(shared_span, shared_span)),
                         blocks_result.cov_shared_nshared_nshared_mat + cov_eta * arma::eye(n_shared, n_shared)),
                 rel_err(arma::mat(cov_full_mat(shared_span, joint_span)),
                         blocks_result.cov_shared_joint_nshared_njoint_ngroup_cube.slice(i_group)),
                 rel_err(arma::mat(cov_full_mat(joint_span, joint_span)),
                         blocks_result.cov_joint_njoint_njoint_ngroup_cube.slice(i_group)
                                 + cov_eta * arma::eye(kNjoint, kNjoint))});
        const arma::mat& G_mat = G_cube.slice(i_group);
        d_obj_d_cov_shared_mat += G_mat(shared_span, shared_span);
        d_obj_d_cov_shared_joint_cube.slice(i_group) =
                G_mat(shared_span, joint_span) + G_mat(joint_span, shared_span).t();
        d_obj_d_cov_joint_cube.slice(i_group) = G_mat(joint_span, joint_span);
        d_obj_d_cov_eta_vec(i_group) = arma::trace(G_mat);
    }

    const gpflash::JointPosteriorGrad full_grad = full_eval.calc_d_obj_d_x_post(g_mat, G_cube);
    const gpflash::JointPosteriorGrad blocks_grad = blocks_eval.calc_d_obj_d_x_post_blocks(
            g_mat, d_obj_d_cov_shared_mat, d_obj_d_cov_shared_joint_cube, d_obj_d_cov_joint_cube, d_obj_d_cov_eta_vec);
    const double grad_err = std::max(
            rel_err(blocks_grad.d_obj_d_x_post_ndim_njoint_ngroup_cube,
                    full_grad.d_obj_d_x_post_ndim_njoint_ngroup_cube),
            rel_err(blocks_grad.d_obj_d_x_shared_ndim_nshared_mat, full_grad.d_obj_d_x_shared_ndim_nshared_mat));

    const bool pass = cov_err < 1e-12 && grad_err < 1e-12;
    const std::string detail = "cov " + format_err(cov_err) + "  grad " + format_err(grad_err);
    return report("joint_blocks_match_full", pass, detail.c_str());
}

// ── 8) The nugget's bound ────────────────────────────────────────────────────

bool test_joint_cov_nugget() {
    std::mt19937_64 rng(19);
    MeanModelVarCase test_case = make_case({KernelId::SqExp, SymmetryKind::None}, rng);
    test_case.model_opts.cond_max = 1e4;
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    // Coincident points and points far outside the data, where the term is largest.
    arma::cube X_cube = draw_points_cube(rng, 4, 3);
    X_cube.slice(0).col(1) = X_cube.slice(0).col(0);
    X_cube.slice(1) *= 30.0;
    X_cube.slice(2).col(0) = test_case.train_data.X_ndim_ntrain_mat.col(0);

    const gpflash::JointPosteriorResult with_result =
            posterior.eval_joint_post(X_cube, make_joint_post_opts(true, false, true)).result();
    const gpflash::JointPosteriorResult without_result =
            posterior.eval_joint_post(X_cube, make_joint_post_opts(false, false, true)).result();
    double cond_ratio_max = 0.0;
    bool is_factorable = true;
    for (arma::uword i_group = 0; i_group < X_cube.n_slices; ++i_group) {
        const arma::mat& cov_mat = with_result.cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(i_group);
        arma::mat L_mat;
        is_factorable = is_factorable && arma::chol(L_mat, cov_mat, "lower");
        cond_ratio_max = std::max(cond_ratio_max, arma::cond(cov_mat) / test_case.model_opts.cond_max);
    }
    const bool is_eta_larger = arma::all(with_result.cov_eta_vec >= without_result.cov_eta_vec);

    const bool pass = is_factorable && cond_ratio_max <= 1.0 + 1e-6 && is_eta_larger;
    const std::string detail = "factorable " + std::to_string(is_factorable) + "  cond/cond_max "
            + format_err(cond_ratio_max) + "  eta_larger " + std::to_string(is_eta_larger);
    return report("joint_cov_nugget", pass, detail.c_str());
}

// ── 9) A saved posterior ─────────────────────────────────────────────────────

#if GPFLASH_HAVE_POSTERIOR_CACHE
bool test_cache_round_trip() {
    std::mt19937_64 rng(20);
    const MeanModelVarCase test_case = make_case({KernelId::Matern52, SymmetryKind::None}, rng);
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    const arma::mat X_ndim_npost_mat = draw_points_mat(rng, 5);
    const std::string path = "test_mean_model_var_round_trip.h5";
    std::remove(path.c_str());
    posterior.save_precompute(path);
    const gpflash::GpPosterior loaded_posterior = gpflash::load_posterior(path);
    const bool is_flagged = gpflash::cache::peek_info(path).has_mean_model_var_data;
    std::remove(path.c_str());

    const gpflash::PosteriorResult built_result = posterior.eval(X_ndim_npost_mat, make_post_opts(true, true));
    const gpflash::PosteriorResult loaded_result = loaded_posterior.eval(X_ndim_npost_mat, make_post_opts(true, true));
    const bool is_same = arma::approx_equal(built_result.var_post_vec, loaded_result.var_post_vec, "absdiff", 0.0)
            && arma::approx_equal(
                                 built_result.d_var_post_d_x_post_ndim_npost_mat,
                                 loaded_result.d_var_post_d_x_post_ndim_npost_mat,
                                 "absdiff",
                                 0.0);
    const bool pass = is_flagged && is_same;
    const std::string detail = "flagged " + std::to_string(is_flagged) + "  same " + std::to_string(is_same);
    return report("cache_round_trip", pass, detail.c_str());
}
#endif  // GPFLASH_HAVE_POSTERIOR_CACHE

// ── 10) Refusals ─────────────────────────────────────────────────────────────

bool test_refusals() {
    std::mt19937_64 rng(21);
    const MeanModelVarCase test_case = make_case({KernelId::SqExp, SymmetryKind::None}, rng);
    const arma::mat X_ndim_npost_mat = draw_points_mat(rng, 3);
    const auto serves_without_term = [&](const gpflash::GpPosterior& posterior) {
        return posterior.eval(X_ndim_npost_mat, make_post_opts(false, true)).var_post_vec.n_elem == 3
                && posterior.eval_joint_post(X_ndim_npost_mat, make_joint_post_opts(false, true, true))
                           .result()
                           .cov_ngrouppoint_ngrouppoint_ngroup_cube.n_elem
                == 9;
    };
    const auto refuses_term = [&](const gpflash::GpPosterior& posterior) {
        return rejects([&] { posterior.eval(X_ndim_npost_mat, make_post_opts(true)); })
                && rejects([&] { posterior.eval(arma::vec(X_ndim_npost_mat.col(0)), make_post_opts(true, true)); })
                && rejects(
                        [&] { posterior.eval_joint_post(X_ndim_npost_mat, make_joint_post_opts(true, true, true)); });
    };

    // Conditioned since the build, which keeps the build's weights. A mean-only query never reads the term.
    gpflash::GpPosterior cond_posterior = make_case_posterior(test_case);
    gpflash::TrainingData obs_data;
    obs_data.X_ndim_ntrain_mat = draw_points_mat(rng, 2);
    obs_data.f_val_train_vec = {0.3, -0.2};
    obs_data.sig2_f_val = test_case.train_data.sig2_f_val;
    cond_posterior.condition_on_observations_inplace(obs_data);
    gpflash::PosteriorOptions mean_only_opts = make_post_opts(true);
    mean_only_opts.return_var = false;
    const bool conditioned_ok = refuses_term(cond_posterior) && serves_without_term(cond_posterior)
            && cond_posterior.eval(X_ndim_npost_mat, mean_only_opts).mean_post_vec.n_elem == 3;

    // A file whose header says it holds no L_Sigma^-1 Basis, as one saved again from a format 1.0 file is. The edit
    // would fail the content hash, which a file before format 1.2 does not have, so that is cleared too.
    bool file_ok = true;
#if GPFLASH_HAVE_POSTERIOR_CACHE
    namespace cache = gpflash::cache;
    namespace cd = gpflash::cache::detail;
    const std::string path = "test_mean_model_var_refusal.h5";
    std::remove(path.c_str());
    make_case_posterior(test_case).save_precompute(path);
    arma::u64_vec integer_header_vec;
    integer_header_vec.load(arma::hdf5_name(path, cd::header_u64_name), arma::hdf5_binary);
    integer_header_vec(cache::slot_has_mean_model_var_data) = 0;
    integer_header_vec(cache::slot_content_hash) = 0;
    integer_header_vec.save(arma::hdf5_name(path, cd::header_u64_name, arma::hdf5_opts::replace), arma::hdf5_binary);
    const gpflash::GpPosterior unflagged_posterior = gpflash::load_posterior(path);
    std::remove(path.c_str());
    file_ok = refuses_term(unflagged_posterior) && serves_without_term(unflagged_posterior);
#endif

    const bool pass = conditioned_ok && file_ok;
    const std::string detail = "conditioned " + std::to_string(conditioned_ok) + "  file " + std::to_string(file_ok);
    return report("refusals", pass, detail.c_str());
}

}  // namespace

int main() {
    std::printf("== GpFlash mean model variance ==\n");
    bool ok = true;
    ok &= test_vs_dense("vs_dense (constant mean)", /*is_linear=*/false);
    ok &= test_vs_dense("vs_dense (linear mean)", /*is_linear=*/true);
    ok &= test_far_field_constant_mean();
    ok &= test_off_by_default();
    for (const ModelCase& model_case : kModelCases) ok &= test_grad_vs_fd(model_case);
    for (const ModelCase& model_case : kModelCases) ok &= test_joint_matches_marginal(model_case);
    for (const ModelCase& model_case : kModelCases) ok &= test_joint_grad_vs_fd(model_case);
    ok &= test_joint_grad_large_nugget();
    ok &= test_joint_blocks_match_full();
    ok &= test_joint_cov_nugget();
#if GPFLASH_HAVE_POSTERIOR_CACHE
    ok &= test_cache_round_trip();
#endif
    ok &= test_refusals();

    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return ok ? 0 : 1;
}
