// GpPosterior::eval_joint_post: the joint posterior of groups of query points, and its gradient. What this file
// asserts, each behavior in its own function:
//
//   1) cov_vs_dense                means and covariances match a dense reference, with and without the nugget
//   2) matches_marginal            the means equal eval's, and each covariance's diagonal eval's variances
//   3) grad_reduces_to_eval_grads  g = 1 gives eval's mean gradients, G = I its variance gradients
//   4) grad_vs_fd                  the posterior gradient matches central differences, also with a large nugget
//   5) cov_nugget                  the nugget changes only the diagonal
//   6) groups_independent          every group at once matches one group at a time
//   7) duplicate_points            a repeated point and a point on a training point: equal rows, factorable with
//                                  condition number at most cond_max, and the gradient matches central differences
//   8) odd_mirror_plane            a group on an odd model's mirror plane, where k(x, x) = 0, gets a positive nugget,
//                                  factors, and its gradient matches central differences
//   9) refusals                    bad points, a gradient without keep_gradient_data, bad derivative shapes, shared
//                                  points of the wrong dimension
//  10) shared_points_match_copies  shared points give the posterior and gradient of their copies in every group, the
//                                  shared points' summed over the groups; also with no joint points
//  11) blocks_match_full          return_cov_blocks gives each covariance's blocks, eta_g apart, and the gradient from
//                                  block derivatives is the full form's; also with a large nugget, none, and no
//                                  shared or joint points
//  12) empty_shared_any_rows       an empty shared matrix of any row count is the call without shared points
//  13) block_refusals              block derivatives of the wrong sizes, and a gradient form unlike the evaluation's
//  14) shared_sets_match_copies    sets of shared points, each leading its run of groups, give the posterior and
//                                  gradient of their copies, each set's summed over its groups; one set is the matrix
//                                  call
//  15) shared_set_refusals         sets that do not divide the groups, of the wrong dimension, or with
//                                  return_cov_blocks
//
// Checks 2 to 5 run for every kernel and three symmetry models. Comparisons with eval clear add_cov_nugget, since eval
// carries no nugget.
#include <algorithm>  // std::max of a list
#include <armadillo>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>

#include "GpFlashTestSupport.hpp"
#include "gpflash/kernels/KernelDispatch.hpp"          // kernel_by_id
#include "gpflash/posterior_build/PosteriorBuild.hpp"  // make_posterior
#include "gpflash/posterior_eval/GpPosterior.hpp"      // GpPosterior, JointPosteriorEval
#include "gpflash/training/EvalMllDispatch.hpp"        // eval_mll, for the reference's nugget

using gpflash::kernel::KernelId;
using gpflash_test::draw_normal;
using gpflash_test::format_err;
using gpflash_test::report;

namespace {

constexpr int kNdim = 3;
constexpr int kNtrain = 25;
constexpr int kNjoint = 3;
constexpr int kNgroup = 2;

constexpr double kTolDense = 1e-9;        // the dense reference inverts Sigma, so rounding times its condition number
constexpr double kTolSameValues = 1e-12;  // two routes to one quantity through the same kernel values
// Two routes summing the same terms in another order: about eps per unit of the cancellation among them.
constexpr double kTolRoundingPerCancel = 100.0 * std::numeric_limits<double>::epsilon();
constexpr double kTolFd = 1e-6;

// The central-difference step. For the stationary kernels it keeps truncation and rounding both near 1e-9. The
// polynomial kernels' posteriors are low-degree in x, so truncation stays small at a larger step, and their large
// kernel values make rounding the error that matters: at 1e-5 their errors came within 10x to 40x of kTolFd, at
// 1e-4 they are near 1e-8.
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

// Every kernel, then a symmetry model of each parity, on a radial and on the periodic kernel.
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

struct JointCase {
    gpflash::TrainingData train_data;
    gpflash::HpVal hp_val_struct;
    gpflash::ModelOptions model_opts;
    arma::cube X_ndim_njoint_ngroup_cube;
};

// The (n_dim, n_post) matrix of a case's points, group after group, for eval.
arma::mat to_points_mat(const arma::cube& X_ndim_njoint_ngroup_cube) {
    return arma::mat(
            X_ndim_njoint_ngroup_cube.memptr(),
            X_ndim_njoint_ngroup_cube.n_rows,
            X_ndim_njoint_ngroup_cube.n_cols * X_ndim_njoint_ngroup_cube.n_slices);
}

// Without symmetry, a linear mean model, so the prior mean's gradient is always tested; with symmetry, the mean model
// of its parity. hp_sig2_k and the noise are non-unit and unequal, so a dropped or swapped factor cannot cancel.
JointCase make_joint_case(
        const ModelCase& model_case, const int n_group, std::mt19937_64& rng, const int n_joint = kNjoint) {
    JointCase test_case;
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
        test_case.model_opts.symmetry_spec.is_even_symmetry = model_case.symmetry_kind == SymmetryKind::Even;
        test_case.model_opts.mean_model_degree_vec = {0};
        test_case.model_opts.has_mean_model_constant = model_case.symmetry_kind == SymmetryKind::Even;
    }

    test_case.X_ndim_njoint_ngroup_cube.set_size(kNdim, n_joint, n_group);
    for (double& x_val : test_case.X_ndim_njoint_ngroup_cube) x_val = draw_normal(rng);
    return test_case;
}

gpflash::GpPosterior make_case_posterior(const JointCase& test_case) {
    return gpflash::make_posterior(test_case.train_data, test_case.hp_val_struct, test_case.model_opts);
}

gpflash::JointPosteriorOptions make_joint_post_opts(const bool keep_gradient_data, const bool add_cov_nugget) {
    gpflash::JointPosteriorOptions joint_post_opts;
    joint_post_opts.keep_gradient_data = keep_gradient_data;
    joint_post_opts.add_cov_nugget = add_cov_nugget;
    return joint_post_opts;
}

double max_abs(const arma::mat& A_mat) { return arma::abs(A_mat).max(); }

// The largest bound on a prior covariance trace over the groups, recovered from the nugget. A posterior variance is the
// prior's less a reduction, so its rounding scales with this, not with the often much smaller variance left.
double calc_prior_var_scale(const gpflash::GpPosterior& posterior, const JointCase& test_case) {
    const gpflash::JointPosteriorEval nugget_eval = posterior.eval_joint_post(
            test_case.X_ndim_njoint_ngroup_cube,
            make_joint_post_opts(/*keep_gradient_data=*/false, /*add_cov_nugget=*/true));
    return nugget_eval.result().cov_eta_vec.max() * (test_case.model_opts.cond_max - 1.0);
}

// The largest difference in a variance or its gradient, relative to prior_var_scale or to the expected values if
// larger.
double calc_var_err(const arma::mat& actual_mat, const arma::mat& expected_mat, const double prior_var_scale) {
    return max_abs(actual_mat - expected_mat) / std::max(max_abs(expected_mat), prior_var_scale);
}

double rel_err(const arma::mat& actual_mat, const arma::mat& expected_mat) {
    return max_abs(actual_mat - expected_mat) / (max_abs(expected_mat) + 1e-300);
}

double rel_err(const arma::cube& actual_cube, const arma::cube& expected_cube) {
    return rel_err(arma::mat(arma::vectorise(actual_cube)), arma::mat(arma::vectorise(expected_cube)));
}

// g . mean + G . cov, the objective whose gradient calc_d_obj_d_x_post returns.
double calc_obj_val(
        const gpflash::JointPosteriorResult& joint_post_result,
        const arma::mat& d_obj_d_mean_mat,
        const arma::cube& d_obj_d_cov_cube) {
    return arma::accu(d_obj_d_mean_mat % joint_post_result.mean_ngrouppoint_ngroup_mat)
            + arma::accu(d_obj_d_cov_cube % joint_post_result.cov_ngrouppoint_ngrouppoint_ngroup_cube);
}

// The posterior gradient at X_cube against central differences, as a relative error, for a random g and an asymmetric
// random G (which exercises the symmetrization of G). The nugget is on in both.
double calc_grad_fd_rel_err(const gpflash::GpPosterior& posterior, const arma::cube& X_cube, std::mt19937_64& rng) {
    arma::mat d_obj_d_mean_mat(X_cube.n_cols, X_cube.n_slices);
    for (double& g_val : d_obj_d_mean_mat) g_val = draw_normal(rng);
    arma::cube d_obj_d_cov_cube(X_cube.n_cols, X_cube.n_cols, X_cube.n_slices);
    for (double& g_val : d_obj_d_cov_cube) g_val = draw_normal(rng);

    const arma::cube d_obj_d_x_post_cube = posterior.eval_joint_post(X_cube)
                                                   .calc_d_obj_d_x_post(d_obj_d_mean_mat, d_obj_d_cov_cube)
                                                   .d_obj_d_x_post_ndim_njoint_ngroup_cube;
    const gpflash::JointPosteriorOptions no_gradient_opts =
            make_joint_post_opts(/*keep_gradient_data=*/false, /*add_cov_nugget=*/true);
    const double fd_step = calc_fd_step(posterior.kernel_id());
    arma::cube d_obj_d_x_post_fd_cube(arma::size(d_obj_d_x_post_cube));
    for (arma::uword i_elem = 0; i_elem < X_cube.n_elem; ++i_elem) {
        arma::cube X_step_cube = X_cube;
        X_step_cube(i_elem) += fd_step;
        const double obj_plus_val = calc_obj_val(
                posterior.eval_joint_post(X_step_cube, no_gradient_opts).result(), d_obj_d_mean_mat, d_obj_d_cov_cube);
        X_step_cube(i_elem) -= 2.0 * fd_step;
        const double obj_minus_val = calc_obj_val(
                posterior.eval_joint_post(X_step_cube, no_gradient_opts).result(), d_obj_d_mean_mat, d_obj_d_cov_cube);
        d_obj_d_x_post_fd_cube(i_elem) = (obj_plus_val - obj_minus_val) / (2.0 * fd_step);
    }
    return rel_err(d_obj_d_x_post_cube, d_obj_d_x_post_fd_cube);
}

// ── 1) The dense reference ───────────────────────────────────────────────────

// The squared exponential written out, and under a symmetry model k_sym(x, y) = k(x, y) + parity_sign k(x, y_mirror),
// y_mirror being y with the signs of its flipped dimensions reversed.
arma::mat calc_sq_exp_kern_mat(
        const arma::mat& A_ndim_na_mat,
        const arma::mat& B_ndim_nb_mat,
        const arma::vec& hp_gamma_vec,
        const gpflash::SymmetrySpec& symmetry_spec) {
    auto calc_sq_exp_val = [&](const arma::vec& a_vec, const arma::vec& b_vec) {
        const arma::vec rdot_vec = hp_gamma_vec % (a_vec - b_vec);
        return std::exp(-0.5 * arma::dot(rdot_vec, rdot_vec));
    };
    arma::mat K_na_nb_mat(A_ndim_na_mat.n_cols, B_ndim_nb_mat.n_cols);
    for (arma::uword i_a = 0; i_a < A_ndim_na_mat.n_cols; ++i_a)
        for (arma::uword i_b = 0; i_b < B_ndim_nb_mat.n_cols; ++i_b) {
            K_na_nb_mat(i_a, i_b) = calc_sq_exp_val(A_ndim_na_mat.col(i_a), B_ndim_nb_mat.col(i_b));
            if (symmetry_spec.is_on())
                K_na_nb_mat(i_a, i_b) += symmetry_spec.parity_sign()
                        * calc_sq_exp_val(A_ndim_na_mat.col(i_a),
                                          symmetry_spec.mirror_sign_vec % B_ndim_nb_mat.col(i_b));
        }
    return K_na_nb_mat;
}

bool test_cov_vs_dense(const char* name, const SymmetryKind symmetry_kind, const bool add_cov_nugget) {
    std::mt19937_64 rng(11);
    JointCase test_case = make_joint_case({KernelId::SqExp, symmetry_kind}, kNgroup, rng);
    // The constant mean model without symmetry, written out below; with symmetry, make_joint_case's.
    if (symmetry_kind == SymmetryKind::None) test_case.model_opts.mean_model_degree_vec = {0};
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    const gpflash::JointPosteriorEval joint_post_eval = posterior.eval_joint_post(
            test_case.X_ndim_njoint_ngroup_cube, make_joint_post_opts(/*keep_gradient_data=*/false, add_cov_nugget));

    // The nugget eval_mll reports, and Sigma = hp_sig2_k (K + kmat_eta diag(K)) + V, with (1 + kmat_eta) V for a
    // symmetry model, whose varying diagonal preconditions the noise with K.
    const double hp_sig2_k = test_case.hp_val_struct.hp_sig2_k;
    const double kmat_eta =
            gpflash::eval_mll(test_case.train_data, test_case.hp_val_struct, test_case.model_opts).kmat_eta;
    const arma::vec& hp_gamma_vec = test_case.hp_val_struct.hp_gamma_vec;
    const gpflash::SymmetrySpec& symmetry_spec = test_case.model_opts.symmetry_spec;
    auto calc_kern_mat = [&](const arma::mat& A_ndim_na_mat, const arma::mat& B_ndim_nb_mat) {
        return calc_sq_exp_kern_mat(A_ndim_na_mat, B_ndim_nb_mat, hp_gamma_vec, symmetry_spec);
    };
    const arma::mat& X_train_mat = test_case.train_data.X_ndim_ntrain_mat;
    const arma::mat K_train_mat = calc_kern_mat(X_train_mat, X_train_mat);
    const arma::mat Sigma_mat = hp_sig2_k * (K_train_mat + kmat_eta * arma::diagmat(K_train_mat.diag()))
            + (symmetry_spec.is_on() ? 1.0 + kmat_eta : 1.0) * test_case.train_data.sig2_f_val
                    * arma::eye(kNtrain, kNtrain);
    const arma::mat Sigma_inv_mat = arma::inv_sympd(Sigma_mat);
    // An odd model has no mean model, so its prior mean is zero.
    const double hp_beta_val = posterior.hp_beta_vec().is_empty() ? 0.0 : posterior.hp_beta_vec()(0);
    const arma::vec v_vec = Sigma_inv_mat * (test_case.train_data.f_val_train_vec - hp_beta_val);

    double max_err = 0.0;
    for (int i_group = 0; i_group < kNgroup; ++i_group) {
        const arma::mat X_group_mat = test_case.X_ndim_njoint_ngroup_cube.slice(i_group);
        const arma::mat K_ntrain_njoint_mat = calc_kern_mat(X_train_mat, X_group_mat);
        const arma::vec mean_ref_vec = hp_beta_val + hp_sig2_k * K_ntrain_njoint_mat.t() * v_vec;
        const arma::mat K_group_mat = calc_kern_mat(X_group_mat, X_group_mat);
        arma::mat cov_ref_mat = hp_sig2_k * K_group_mat
                - hp_sig2_k * hp_sig2_k * K_ntrain_njoint_mat.t() * Sigma_inv_mat * K_ntrain_njoint_mat;
        // The nugget, from the bound sum_a k(x_a, x_a) + |k(S x_a, x_a)| on the prior covariance's trace, k the base
        // squared exponential, whose k(x, x) is 1.
        double cov_eta_bound_sum = 0.0;
        for (arma::uword i_joint = 0; i_joint < X_group_mat.n_cols; ++i_joint) {
            const arma::vec x_vec = X_group_mat.col(i_joint);
            cov_eta_bound_sum += symmetry_spec.is_on()
                    ? 1.0 + calc_sq_exp_kern_mat(x_vec, symmetry_spec.mirror_sign_vec % x_vec, hp_gamma_vec, {})(0, 0)
                    : 1.0;
        }
        const double cov_eta_ref =
                add_cov_nugget ? hp_sig2_k * cov_eta_bound_sum / (test_case.model_opts.cond_max - 1.0) : 0.0;
        cov_ref_mat.diag() += cov_eta_ref;
        max_err = std::max(
                max_err,
                std::abs(joint_post_eval.result().cov_eta_vec(i_group) - cov_eta_ref) / (cov_eta_ref + 1e-300));
        max_err = std::max(
                max_err, rel_err(joint_post_eval.result().mean_ngrouppoint_ngroup_mat.col(i_group), mean_ref_vec));
        max_err = std::max(
                max_err,
                rel_err(joint_post_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(i_group), cov_ref_mat));
    }
    const std::string detail = describe({KernelId::SqExp, symmetry_kind}) + (add_cov_nugget ? ", nugget" : "")
            + ": max rel err " + format_err(max_err);
    return report(name, max_err < kTolDense, detail.c_str());
}

// ── 2) Agreement with the marginal posterior ─────────────────────────────────

bool test_matches_marginal(const char* name, const ModelCase& model_case) {
    std::mt19937_64 rng(12);
    const JointCase test_case = make_joint_case(model_case, kNgroup, rng);
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    const gpflash::JointPosteriorEval joint_post_eval = posterior.eval_joint_post(
            test_case.X_ndim_njoint_ngroup_cube,
            make_joint_post_opts(/*keep_gradient_data=*/false, /*add_cov_nugget=*/false));
    const gpflash::PosteriorResult post_result = posterior.eval(to_points_mat(test_case.X_ndim_njoint_ngroup_cube));

    arma::vec diag_vec(kNjoint * kNgroup);
    for (int i_group = 0; i_group < kNgroup; ++i_group)
        diag_vec.subvec(i_group * kNjoint, (i_group + 1) * kNjoint - 1) =
                joint_post_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(i_group).diag();
    const double mean_err =
            rel_err(arma::vectorise(joint_post_eval.result().mean_ngrouppoint_ngroup_mat), post_result.mean_post_vec);
    const double var_err = calc_var_err(diag_vec, post_result.var_post_vec, calc_prior_var_scale(posterior, test_case));
    const std::string detail = describe(model_case) + ": mean " + format_err(mean_err) + ", var " + format_err(var_err);
    return report(name, mean_err < kTolSameValues && var_err < kTolSameValues, detail.c_str());
}

// ── 3) The two reductions ────────────────────────────────────────────────────

bool test_grad_reduces_to_eval_grads(const char* name, const ModelCase& model_case) {
    std::mt19937_64 rng(13);
    const JointCase test_case = make_joint_case(model_case, kNgroup, rng);
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    const gpflash::JointPosteriorEval joint_post_eval = posterior.eval_joint_post(
            test_case.X_ndim_njoint_ngroup_cube,
            make_joint_post_opts(/*keep_gradient_data=*/true, /*add_cov_nugget=*/false));
    gpflash::PosteriorOptions post_opts;
    post_opts.return_mean_gradient = true;
    post_opts.return_var_gradient = true;
    const gpflash::PosteriorResult post_result =
            posterior.eval(to_points_mat(test_case.X_ndim_njoint_ngroup_cube), post_opts);

    // Each mean and each variance depends on its own point alone, so all of them can be asked for at once.
    const arma::mat ones_mat(kNjoint, kNgroup, arma::fill::ones);
    const arma::cube zeros_cube(kNjoint, kNjoint, kNgroup, arma::fill::zeros);
    arma::cube identity_cube(kNjoint, kNjoint, kNgroup);
    identity_cube.each_slice() = arma::eye(kNjoint, kNjoint);
    const arma::cube d_mean_cube =
            joint_post_eval.calc_d_obj_d_x_post(ones_mat, zeros_cube).d_obj_d_x_post_ndim_njoint_ngroup_cube;
    const arma::cube d_var_cube = joint_post_eval.calc_d_obj_d_x_post(arma::zeros(kNjoint, kNgroup), identity_cube)
                                          .d_obj_d_x_post_ndim_njoint_ngroup_cube;

    const double mean_err = rel_err(to_points_mat(d_mean_cube), post_result.d_mean_post_d_x_post_ndim_npost_mat);
    const double var_err = calc_var_err(
            to_points_mat(d_var_cube),
            post_result.d_var_post_d_x_post_ndim_npost_mat,
            calc_prior_var_scale(posterior, test_case));
    const std::string detail = describe(model_case) + ": mean " + format_err(mean_err) + ", var " + format_err(var_err);
    return report(name, mean_err < kTolSameValues && var_err < kTolSameValues, detail.c_str());
}

// ── 4) Finite differences ────────────────────────────────────────────────────

// With cond_max = 10 the nugget is a ninth of the prior covariance's trace, not 1e-10 of it, so its gradient term is
// large enough for finite differences to check, on the models whose k(x, x) varies.
constexpr double kCondMaxLargeNugget = 10.0;

bool test_grad_vs_fd(const char* name, const ModelCase& model_case, const double cond_max) {
    std::mt19937_64 rng(14);
    JointCase test_case = make_joint_case(model_case, kNgroup, rng);
    test_case.model_opts.cond_max = cond_max;
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);

    const double err = calc_grad_fd_rel_err(posterior, test_case.X_ndim_njoint_ngroup_cube, rng);
    const std::string detail = describe(model_case) + (cond_max == kCondMaxLargeNugget ? ", cond_max 10" : "")
            + ": rel err " + format_err(err);
    return report(name, err < kTolFd, detail.c_str());
}

// ── 5) The covariance nugget ─────────────────────────────────────────────────

bool test_cov_nugget(const char* name, const ModelCase& model_case) {
    std::mt19937_64 rng(19);
    const JointCase test_case = make_joint_case(model_case, kNgroup, rng);
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    const gpflash::JointPosteriorEval with_eval = posterior.eval_joint_post(
            test_case.X_ndim_njoint_ngroup_cube,
            make_joint_post_opts(/*keep_gradient_data=*/false, /*add_cov_nugget=*/true));
    const gpflash::JointPosteriorEval without_eval = posterior.eval_joint_post(
            test_case.X_ndim_njoint_ngroup_cube,
            make_joint_post_opts(/*keep_gradient_data=*/false, /*add_cov_nugget=*/false));
    const gpflash::JointPosteriorResult& with_result = with_eval.result();
    const gpflash::JointPosteriorResult& without_result = without_eval.result();

    // The nugget is the only difference: cov_eta_vec on the diagonal, to the rounding of the addition.
    double max_err = 0.0;
    const bool is_eta_set = arma::all(with_result.cov_eta_vec > 0.0) && arma::all(without_result.cov_eta_vec == 0.0);
    for (int i_group = 0; i_group < kNgroup; ++i_group) {
        const arma::mat& cov_mat = with_result.cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(i_group);
        arma::mat cov_eta_mat = cov_mat - without_result.cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(i_group);
        cov_eta_mat.diag() -= with_result.cov_eta_vec(i_group);
        max_err = std::max(max_err, max_abs(cov_eta_mat) / max_abs(cov_mat));
    }
    const std::string detail = describe(model_case) + ": diagonal only " + format_err(max_err);
    return report(name, is_eta_set && max_err < kTolSameValues, detail.c_str());
}

// ── 6) Groups are independent ────────────────────────────────────────────────

bool test_groups_independent(const char* name) {
    std::mt19937_64 rng(15);
    const int n_group = 4;
    const JointCase test_case = make_joint_case({KernelId::Matern52, SymmetryKind::None}, n_group, rng);
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    arma::mat d_obj_d_mean_mat(kNjoint, n_group);
    for (double& g_val : d_obj_d_mean_mat) g_val = draw_normal(rng);
    arma::cube d_obj_d_cov_cube(kNjoint, kNjoint, n_group);
    for (double& g_val : d_obj_d_cov_cube) g_val = draw_normal(rng);

    const gpflash::JointPosteriorEval joint_post_eval = posterior.eval_joint_post(test_case.X_ndim_njoint_ngroup_cube);
    const arma::cube d_obj_d_x_post_cube = joint_post_eval.calc_d_obj_d_x_post(d_obj_d_mean_mat, d_obj_d_cov_cube)
                                                   .d_obj_d_x_post_ndim_njoint_ngroup_cube;
    double max_err = 0.0;
    for (int i_group = 0; i_group < n_group; ++i_group) {
        // One group passed as a matrix, the single-group form.
        const gpflash::JointPosteriorEval group_eval =
                posterior.eval_joint_post(arma::mat(test_case.X_ndim_njoint_ngroup_cube.slice(i_group)));
        const arma::cube d_obj_d_x_group_cube =
                group_eval.calc_d_obj_d_x_post(d_obj_d_mean_mat.col(i_group), d_obj_d_cov_cube.slices(i_group, i_group))
                        .d_obj_d_x_post_ndim_njoint_ngroup_cube;
        max_err = std::max(
                max_err,
                rel_err(group_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(0),
                        joint_post_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(i_group)));
        max_err = std::max(
                max_err,
                rel_err(group_eval.result().mean_ngrouppoint_ngroup_mat,
                        joint_post_eval.result().mean_ngrouppoint_ngroup_mat.col(i_group)));
        max_err = std::max(max_err, rel_err(d_obj_d_x_group_cube.slice(0), d_obj_d_x_post_cube.slice(i_group)));
    }
    const std::string detail = "max rel err " + format_err(max_err);
    return report(name, max_err < kTolSameValues, detail.c_str());
}

// ── 7) Duplicate points ──────────────────────────────────────────────────────

bool test_duplicate_points(const char* name, const ModelCase& model_case) {
    std::mt19937_64 rng(18);
    JointCase test_case = make_joint_case(model_case, kNgroup, rng);
    // Group 0 holds its point 0 twice; group 1's point 0 sits on a training point.
    arma::cube& X_cube = test_case.X_ndim_njoint_ngroup_cube;
    X_cube.slice(0).col(1) = X_cube.slice(0).col(0);
    X_cube.slice(1).col(0) = test_case.train_data.X_ndim_ntrain_mat.col(0);
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    const gpflash::JointPosteriorEval joint_post_eval = posterior.eval_joint_post(X_cube);
    const arma::mat& cov_mat = joint_post_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(0);

    // The two copies have equal covariance rows apart from the nugget, which makes the singular covariance factorable.
    arma::mat cov_without_eta_mat = cov_mat;
    cov_without_eta_mat.diag() -= joint_post_eval.result().cov_eta_vec(0);
    const double row_err = rel_err(cov_without_eta_mat.row(0), cov_without_eta_mat.row(1));
    const bool is_symmetric = arma::approx_equal(cov_mat, cov_mat.t(), "absdiff", 0.0);
    // The nugget makes every group's covariance factorable, its condition number at most cond_max.
    arma::mat L_mat;
    bool is_factorable = true;
    double max_cond = 0.0;
    for (int i_group = 0; i_group < kNgroup; ++i_group) {
        const arma::mat& group_cov_mat =
                joint_post_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(i_group);
        is_factorable = is_factorable && arma::chol(L_mat, group_cov_mat, "lower");
        max_cond = std::max(max_cond, arma::cond(group_cov_mat));
    }
    const double cond_max = test_case.model_opts.cond_max;

    // The posterior gradient, against central differences as in check 4.
    const double fd_err = calc_grad_fd_rel_err(posterior, X_cube, rng);

    // A non-finite gradient would make fd_err NaN, which fails its comparison.
    const bool is_finite = joint_post_eval.result().mean_ngrouppoint_ngroup_mat.is_finite()
            && joint_post_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube.is_finite();
    const std::string detail = describe(model_case) + ": duplicate rows " + format_err(row_err) + ", cond "
            + format_err(max_cond) + " of " + format_err(cond_max) + ", gradient rel err " + format_err(fd_err);
    return report(
            name,
            is_finite && is_symmetric && is_factorable && max_cond <= cond_max * (1.0 + 1e-6)
                    && row_err < kTolSameValues && fd_err < kTolFd,
            detail.c_str());
}

// ── 8) The odd mirror plane ──────────────────────────────────────────────────

// An odd model's prior covariance is 0 for points on its mirror plane, so the nugget must not come from its trace.
bool test_odd_mirror_plane(const char* name, const KernelId kernel_id, const int n_joint) {
    std::mt19937_64 rng(20);
    JointCase test_case = make_joint_case({kernel_id, SymmetryKind::Odd}, kNgroup, rng, n_joint);
    test_case.model_opts.cond_max = kCondMaxLargeNugget;
    arma::cube& X_cube = test_case.X_ndim_njoint_ngroup_cube;
    X_cube.slice(0).row(0).zeros();  // group 0 on the plane x_0 = 0
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    const gpflash::JointPosteriorEval joint_post_eval = posterior.eval_joint_post(X_cube);
    const gpflash::JointPosteriorResult& joint_post_result = joint_post_eval.result();

    arma::mat L_mat;
    bool is_factorable = arma::all(joint_post_result.cov_eta_vec > 0.0);
    for (int i_group = 0; i_group < kNgroup; ++i_group)
        is_factorable = is_factorable
                && arma::chol(L_mat, joint_post_result.cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(i_group));

    // The gradient against central differences, group 0 on the plane, where k(S x, x) is at its peak and smooth.
    const double fd_err = calc_grad_fd_rel_err(posterior, X_cube, rng);
    const std::string detail = describe({kernel_id, SymmetryKind::Odd}) + ", n_joint " + std::to_string(n_joint)
            + ": eta " + format_err(joint_post_result.cov_eta_vec(0)) + ", gradient rel err " + format_err(fd_err);
    return report(name, is_factorable && fd_err < kTolFd, detail.c_str());
}

// ── 9) Refusals ──────────────────────────────────────────────────────────────

bool test_refusals(const char* name) {
    std::mt19937_64 rng(16);
    const JointCase test_case = make_joint_case({KernelId::SqExp, SymmetryKind::None}, kNgroup, rng);
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    const arma::cube& X_cube = test_case.X_ndim_njoint_ngroup_cube;
    const gpflash::JointPosteriorEval no_gradient_eval = posterior.eval_joint_post(
            X_cube, make_joint_post_opts(/*keep_gradient_data=*/false, /*add_cov_nugget=*/true));
    const gpflash::JointPosteriorEval joint_post_eval = posterior.eval_joint_post(X_cube);
    arma::cube X_nan_cube = X_cube;
    X_nan_cube(0, 0, 0) = arma::datum::nan;
    const arma::mat g_mat(kNjoint, kNgroup, arma::fill::ones);
    const arma::cube G_cube(kNjoint, kNjoint, kNgroup, arma::fill::ones);

    bool ok = gpflash_test::rejects([&] { posterior.eval_joint_post(arma::cube(kNdim, 0, kNgroup)); });
    ok &= gpflash_test::rejects([&] { posterior.eval_joint_post(arma::cube(X_cube.rows(0, 1))); });
    ok &= gpflash_test::rejects([&] { posterior.eval_joint_post(X_nan_cube); });
    ok &= gpflash_test::rejects([&] { no_gradient_eval.calc_d_obj_d_x_post(g_mat, G_cube); });
    ok &= gpflash_test::rejects([&] { joint_post_eval.calc_d_obj_d_x_post(g_mat.t(), G_cube); });
    ok &= gpflash_test::rejects(
            [&] { joint_post_eval.calc_d_obj_d_x_post(g_mat, arma::cube(kNjoint, kNjoint, 1, arma::fill::ones)); });
    ok &= gpflash_test::rejects([&] { posterior.eval_joint_post(arma::mat(kNdim - 1, 2, arma::fill::ones), X_cube); });
    return report(name, ok);
}

// ── 10) Shared points ────────────────────────────────────────────────────────

// The shared points copied in front of every group's joint points, the evaluation the shared form replaces.
arma::cube prepend_to_every_group(const arma::mat& X_shared_mat, const arma::cube& X_cube) {
    arma::cube X_full_cube(X_cube.n_rows, X_shared_mat.n_cols + X_cube.n_cols, X_cube.n_slices);
    for (arma::uword i_group = 0; i_group < X_cube.n_slices; ++i_group)
        X_full_cube.slice(i_group) = arma::join_horiz(X_shared_mat, X_cube.slice(i_group));
    return X_full_cube;
}

bool test_shared_points_match_copies(
        const char* name, const ModelCase& model_case, const double cond_max, const int n_joint) {
    std::mt19937_64 rng(17);
    const int n_group = 3;
    const int n_shared = 4;
    JointCase test_case = make_joint_case(model_case, n_group, rng, n_joint);
    test_case.model_opts.cond_max = cond_max;
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    arma::mat X_shared_mat(kNdim, n_shared);
    for (double& x_val : X_shared_mat) x_val = draw_normal(rng);
    const arma::cube& X_cube = test_case.X_ndim_njoint_ngroup_cube;
    const arma::cube X_full_cube = prepend_to_every_group(X_shared_mat, X_cube);

    const int n_group_point = n_shared + n_joint;
    arma::mat d_obj_d_mean_mat(n_group_point, n_group);
    for (double& g_val : d_obj_d_mean_mat) g_val = draw_normal(rng);
    arma::cube d_obj_d_cov_cube(n_group_point, n_group_point, n_group);
    for (double& g_val : d_obj_d_cov_cube) g_val = draw_normal(rng);

    const gpflash::JointPosteriorEval shared_eval = posterior.eval_joint_post(X_shared_mat, X_cube);
    const gpflash::JointPosteriorEval copies_eval = posterior.eval_joint_post(X_full_cube);
    const gpflash::JointPosteriorGrad shared_grad = shared_eval.calc_d_obj_d_x_post(d_obj_d_mean_mat, d_obj_d_cov_cube);
    const arma::cube copies_grad_cube =
            copies_eval.calc_d_obj_d_x_post(d_obj_d_mean_mat, d_obj_d_cov_cube).d_obj_d_x_post_ndim_njoint_ngroup_cube;

    // The copies' gradients: the joint points' as they are, the shared points' summed over the groups.
    // Their terms can cancel, so the rounding goes with the terms' size, not the sum's.
    arma::mat copies_shared_grad_mat(kNdim, n_shared, arma::fill::zeros);
    arma::mat copies_shared_grad_abs_sum_mat(kNdim, n_shared, arma::fill::zeros);
    for (int i_group = 0; i_group < n_group; ++i_group) {
        copies_shared_grad_mat += copies_grad_cube.slice(i_group).cols(0, n_shared - 1);
        copies_shared_grad_abs_sum_mat += arma::abs(copies_grad_cube.slice(i_group).cols(0, n_shared - 1));
    }
    const arma::cube copies_joint_grad_cube = n_joint > 0
            ? arma::cube(copies_grad_cube.cols(n_shared, n_group_point - 1))
            : arma::cube(kNdim, 0, n_group);

    // calc_prior_var_scale over every group's points, since a group may have no points of its own.
    const double prior_var_scale = copies_eval.result().cov_eta_vec.max() * (cond_max - 1.0);
    const double mean_err =
            rel_err(shared_eval.result().mean_ngrouppoint_ngroup_mat, copies_eval.result().mean_ngrouppoint_ngroup_mat);
    const double cov_err = calc_var_err(
            arma::mat(arma::vectorise(shared_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube)),
            arma::mat(arma::vectorise(copies_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube)),
            prior_var_scale);
    const double eta_err = rel_err(shared_eval.result().cov_eta_vec, copies_eval.result().cov_eta_vec);
    const double shared_grad_err = max_abs(shared_grad.d_obj_d_x_shared_ndim_nshared_mat - copies_shared_grad_mat)
            / max_abs(copies_shared_grad_abs_sum_mat);
    const double joint_grad_err =
            n_joint > 0 ? rel_err(shared_grad.d_obj_d_x_post_ndim_njoint_ngroup_cube, copies_joint_grad_cube) : 0.0;
    const bool is_shape_right = shared_grad.d_obj_d_x_post_ndim_njoint_ngroup_cube.n_cols == arma::uword(n_joint)
            && shared_grad.d_obj_d_x_post_ndim_njoint_ngroup_cube.n_slices == arma::uword(n_group);

    // The gradients' rounding grows with the cancellation between the prior's terms and the reduction, which an inner
    // product kernel makes large: the ratio of the prior variance scale to the smallest posterior variance.
    arma::vec post_var_vec(n_group_point * n_group);
    for (int i_group = 0; i_group < n_group; ++i_group)
        post_var_vec.subvec(i_group * n_group_point, (i_group + 1) * n_group_point - 1) =
                copies_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(i_group).diag();
    const double cancel_ratio = std::max(1.0, prior_var_scale / post_var_vec.min());

    // Independently of the copies: central differences, each shared point moved in every group at once.
    const gpflash::JointPosteriorOptions no_gradient_opts =
            make_joint_post_opts(/*keep_gradient_data=*/false, /*add_cov_nugget=*/true);
    const double fd_step = calc_fd_step(posterior.kernel_id());
    arma::mat d_obj_d_x_shared_fd_mat(kNdim, n_shared);
    for (arma::uword i_elem = 0; i_elem < X_shared_mat.n_elem; ++i_elem) {
        arma::mat X_step_mat = X_shared_mat;
        X_step_mat(i_elem) += fd_step;
        const double obj_plus_val = calc_obj_val(
                posterior.eval_joint_post(X_step_mat, X_cube, no_gradient_opts).result(),
                d_obj_d_mean_mat,
                d_obj_d_cov_cube);
        X_step_mat(i_elem) -= 2.0 * fd_step;
        const double obj_minus_val = calc_obj_val(
                posterior.eval_joint_post(X_step_mat, X_cube, no_gradient_opts).result(),
                d_obj_d_mean_mat,
                d_obj_d_cov_cube);
        d_obj_d_x_shared_fd_mat(i_elem) = (obj_plus_val - obj_minus_val) / (2.0 * fd_step);
    }
    const double shared_fd_err = rel_err(shared_grad.d_obj_d_x_shared_ndim_nshared_mat, d_obj_d_x_shared_fd_mat);

    const double value_err = std::max({mean_err, cov_err, eta_err});
    const double grad_err = std::max(shared_grad_err, joint_grad_err) / cancel_ratio;
    const std::string detail = describe(model_case) + (cond_max == kCondMaxLargeNugget ? ", cond_max 10" : "")
            + (n_joint == 0 ? ", shared points only" : "") + ": values " + format_err(value_err) + ", gradient "
            + format_err(grad_err) + " per unit of cancellation, central differences " + format_err(shared_fd_err);
    return report(
            name,
            value_err < kTolSameValues && grad_err < kTolRoundingPerCancel && shared_fd_err < kTolFd && is_shape_right,
            detail.c_str());
}

// The block form against the full one: the blocks plus eta_g I are each covariance, and the block derivatives the
// full ones imply give its gradient. A shared-by-joint block stands for its transpose too, so its derivative adds both;
// the nugget's is the trace.
bool test_blocks_match_full(
        const char* name,
        const ModelCase& model_case,
        const double cond_max,
        const bool add_cov_nugget,
        const int n_shared,
        const int n_joint) {
    std::mt19937_64 rng(19);
    const int n_group = 3;
    JointCase test_case = make_joint_case(model_case, n_group, rng, n_joint);
    test_case.model_opts.cond_max = cond_max;
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    arma::mat X_shared_mat(kNdim, n_shared);
    for (double& x_val : X_shared_mat) x_val = draw_normal(rng);
    const arma::cube& X_cube = test_case.X_ndim_njoint_ngroup_cube;
    const int n_group_point = n_shared + n_joint;
    arma::mat d_obj_d_mean_mat(n_group_point, n_group);
    for (double& g_val : d_obj_d_mean_mat) g_val = draw_normal(rng);
    arma::cube d_obj_d_cov_cube(n_group_point, n_group_point, n_group);
    for (double& g_val : d_obj_d_cov_cube) g_val = draw_normal(rng);

    const gpflash::JointPosteriorOptions full_opts = make_joint_post_opts(/*keep_gradient_data=*/true, add_cov_nugget);
    gpflash::JointPosteriorOptions block_opts = full_opts;
    block_opts.return_cov_blocks = true;
    const gpflash::JointPosteriorEval full_eval = posterior.eval_joint_post(X_shared_mat, X_cube, full_opts);
    const gpflash::JointPosteriorEval block_eval = posterior.eval_joint_post(X_shared_mat, X_cube, block_opts);
    const gpflash::JointPosteriorResult& full = full_eval.result();
    const gpflash::JointPosteriorResult& blocks = block_eval.result();

    // A block may be empty, and Armadillo forms no span of an empty range, so each is written only when it has entries.
    const bool has_shared = n_shared > 0, has_joint = n_joint > 0;
    const arma::span shared_span(0, has_shared ? n_shared - 1 : 0), joint_span(n_shared, n_group_point - 1);
    double cov_err = 0.0;
    arma::mat d_obj_d_cov_shared_mat(n_shared, n_shared, arma::fill::zeros);
    arma::cube d_obj_d_cov_shared_joint_cube(n_shared, n_joint, n_group);
    arma::cube d_obj_d_cov_joint_cube(n_joint, n_joint, n_group);
    arma::vec d_obj_d_cov_eta_vec(n_group);
    for (int i_group = 0; i_group < n_group; ++i_group) {
        const arma::mat& g_mat = d_obj_d_cov_cube.slice(i_group);
        arma::mat cov_mat(n_group_point, n_group_point);
        if (has_shared) {
            cov_mat(shared_span, shared_span) = blocks.cov_shared_nshared_nshared_mat;
            d_obj_d_cov_shared_mat += g_mat(shared_span, shared_span);
        }
        if (has_shared && has_joint) {
            cov_mat(shared_span, joint_span) = blocks.cov_shared_joint_nshared_njoint_ngroup_cube.slice(i_group);
            cov_mat(joint_span, shared_span) = blocks.cov_shared_joint_nshared_njoint_ngroup_cube.slice(i_group).t();
            d_obj_d_cov_shared_joint_cube.slice(i_group) =
                    g_mat(shared_span, joint_span) + g_mat(joint_span, shared_span).t();
        }
        if (has_joint) {
            cov_mat(joint_span, joint_span) = blocks.cov_joint_njoint_njoint_ngroup_cube.slice(i_group);
            d_obj_d_cov_joint_cube.slice(i_group) = g_mat(joint_span, joint_span);
        }
        cov_mat.diag() += blocks.cov_eta_vec(i_group);
        cov_err = std::max(cov_err, rel_err(cov_mat, full.cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(i_group)));
        d_obj_d_cov_eta_vec(i_group) = arma::trace(g_mat);
    }
    const gpflash::JointPosteriorGrad full_grad = full_eval.calc_d_obj_d_x_post(d_obj_d_mean_mat, d_obj_d_cov_cube);
    const gpflash::JointPosteriorGrad block_grad = block_eval.calc_d_obj_d_x_post_blocks(
            d_obj_d_mean_mat,
            d_obj_d_cov_shared_mat,
            d_obj_d_cov_shared_joint_cube,
            d_obj_d_cov_joint_cube,
            d_obj_d_cov_eta_vec);
    const double shared_grad_err = n_shared > 0
            ? rel_err(block_grad.d_obj_d_x_shared_ndim_nshared_mat, full_grad.d_obj_d_x_shared_ndim_nshared_mat)
            : 0.0;
    const double joint_grad_err = n_joint > 0
            ? rel_err(
                    block_grad.d_obj_d_x_post_ndim_njoint_ngroup_cube, full_grad.d_obj_d_x_post_ndim_njoint_ngroup_cube)
            : 0.0;
    const double grad_err = std::max(shared_grad_err, joint_grad_err);
    const bool is_full_empty = blocks.cov_ngrouppoint_ngrouppoint_ngroup_cube.is_empty();
    const bool is_eta_right = add_cov_nugget ? blocks.cov_eta_vec.min() > 0.0 : !arma::any(blocks.cov_eta_vec);
    const bool is_shape_right = block_grad.d_obj_d_x_shared_ndim_nshared_mat.n_cols == arma::uword(n_shared)
            && block_grad.d_obj_d_x_post_ndim_njoint_ngroup_cube.n_cols == arma::uword(n_joint);
    const bool is_mixing_refused =
            gpflash_test::rejects([&] { block_eval.calc_d_obj_d_x_post(d_obj_d_mean_mat, d_obj_d_cov_cube); });
    const std::string detail = describe(model_case) + (cond_max == kCondMaxLargeNugget ? ", cond_max 10" : "")
            + (add_cov_nugget ? "" : ", no nugget") + ", n_shared " + std::to_string(n_shared) + ", n_joint "
            + std::to_string(n_joint) + ": cov rel err " + format_err(cov_err) + ", gradient rel err "
            + format_err(grad_err);
    // The same values summed in another order: the shared block's derivative is summed before its symmetric part.
    return report(
            name,
            cov_err < kTolSameValues && grad_err < kTolSameValues && is_full_empty && is_eta_right && is_shape_right
                    && is_mixing_refused,
            detail.c_str());
}

// Without shared points, an empty shared matrix of any row count, 0 x 0 included, is the call without one.
bool test_empty_shared_any_rows(const char* name) {
    std::mt19937_64 rng(20);
    const JointCase test_case = make_joint_case({KernelId::Matern52, SymmetryKind::None}, kNgroup, rng);
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    const arma::cube& X_cube = test_case.X_ndim_njoint_ngroup_cube;
    const gpflash::JointPosteriorResult no_shared = posterior.eval_joint_post(X_cube).result();
    double err = 0.0;
    for (const arma::mat& X_empty_mat : {arma::mat(), arma::mat(kNdim + 4, 0)}) {
        const gpflash::JointPosteriorResult empty_shared = posterior.eval_joint_post(X_empty_mat, X_cube).result();
        err = std::max(
                {err,
                 rel_err(empty_shared.mean_ngrouppoint_ngroup_mat, no_shared.mean_ngrouppoint_ngroup_mat),
                 rel_err(empty_shared.cov_ngrouppoint_ngrouppoint_ngroup_cube,
                         no_shared.cov_ngrouppoint_ngrouppoint_ngroup_cube)});
    }
    const std::string detail = "rel err " + format_err(err);
    return report(name, err < kTolSameValues, detail.c_str());
}

// The block form's refusals: derivatives of the wrong sizes, and a gradient form that does not match the evaluation.
bool test_block_refusals(const char* name) {
    std::mt19937_64 rng(21);
    const int n_shared = 2;
    const JointCase test_case = make_joint_case({KernelId::SqExp, SymmetryKind::None}, kNgroup, rng);
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    const arma::cube& X_cube = test_case.X_ndim_njoint_ngroup_cube;
    const arma::mat X_shared_mat = X_cube.slice(0).cols(0, n_shared - 1);
    gpflash::JointPosteriorOptions block_opts;
    block_opts.return_cov_blocks = true;
    const gpflash::JointPosteriorEval block_eval = posterior.eval_joint_post(X_shared_mat, X_cube, block_opts);
    const gpflash::JointPosteriorEval block_no_shared_eval = posterior.eval_joint_post(X_cube, block_opts);
    const gpflash::JointPosteriorEval full_eval = posterior.eval_joint_post(X_shared_mat, X_cube);

    const arma::mat g_mat(n_shared + kNjoint, kNgroup, arma::fill::ones);
    const arma::mat G_shared_mat(n_shared, n_shared, arma::fill::ones);
    const arma::cube G_shared_joint_cube(n_shared, kNjoint, kNgroup, arma::fill::ones);
    const arma::cube G_joint_cube(kNjoint, kNjoint, kNgroup, arma::fill::ones);
    const arma::vec G_eta_vec(kNgroup, arma::fill::ones);
    const auto call_blocks = [&](const gpflash::JointPosteriorEval& eval,
                                 const arma::mat& G_shared,
                                 const arma::cube& G_shared_joint,
                                 const arma::cube& G_joint,
                                 const arma::vec& G_eta) {
        return gpflash_test::rejects(
                [&] { eval.calc_d_obj_d_x_post_blocks(g_mat, G_shared, G_shared_joint, G_joint, G_eta); });
    };

    // The right sizes pass, so each refusal below is its one wrong size.
    bool ok = !call_blocks(block_eval, G_shared_mat, G_shared_joint_cube, G_joint_cube, G_eta_vec);
    ok &= call_blocks(block_eval, arma::mat(n_shared + 1, n_shared), G_shared_joint_cube, G_joint_cube, G_eta_vec);
    ok &= call_blocks(block_eval, G_shared_mat, arma::cube(n_shared, kNjoint + 1, kNgroup), G_joint_cube, G_eta_vec);
    ok &= call_blocks(block_eval, G_shared_mat, G_shared_joint_cube, arma::cube(kNjoint, kNjoint, 1), G_eta_vec);
    ok &= call_blocks(block_eval, G_shared_mat, G_shared_joint_cube, G_joint_cube, arma::vec(kNgroup + 1));
    ok &= call_blocks(full_eval, G_shared_mat, G_shared_joint_cube, G_joint_cube, G_eta_vec);
    const arma::cube G_full_cube(n_shared + kNjoint, n_shared + kNjoint, kNgroup, arma::fill::ones);
    ok &= gpflash_test::rejects([&] { block_eval.calc_d_obj_d_x_post(g_mat, G_full_cube); });
    ok &= gpflash_test::rejects([&] {
        block_no_shared_eval.calc_d_obj_d_x_post(arma::mat(kNjoint, kNgroup, arma::fill::ones), G_joint_cube);
    });
    return report(name, ok);
}

// ── 14) Sets of shared points ────────────────────────────────────────────────

bool test_shared_sets_match_copies(
        const char* name, const ModelCase& model_case, const int n_set, const int n_group_per_set) {
    std::mt19937_64 rng(22);
    const int n_group = n_set * n_group_per_set;
    const int n_shared = 2;
    const JointCase test_case = make_joint_case(model_case, n_group, rng);
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    arma::cube X_shared_cube(kNdim, n_shared, n_set);
    for (double& x_val : X_shared_cube) x_val = draw_normal(rng);
    const arma::cube& X_cube = test_case.X_ndim_njoint_ngroup_cube;
    arma::cube X_full_cube(kNdim, n_shared + kNjoint, n_group);
    for (int i_group = 0; i_group < n_group; ++i_group)
        X_full_cube.slice(i_group) =
                arma::join_horiz(X_shared_cube.slice(i_group / n_group_per_set), X_cube.slice(i_group));

    const int n_group_point = n_shared + kNjoint;
    arma::mat d_obj_d_mean_mat(n_group_point, n_group);
    for (double& g_val : d_obj_d_mean_mat) g_val = draw_normal(rng);
    arma::cube d_obj_d_cov_cube(n_group_point, n_group_point, n_group);
    for (double& g_val : d_obj_d_cov_cube) g_val = draw_normal(rng);

    const gpflash::JointPosteriorEval sets_eval = posterior.eval_joint_post(X_shared_cube, X_cube);
    const gpflash::JointPosteriorEval copies_eval = posterior.eval_joint_post(X_full_cube);
    const gpflash::JointPosteriorGrad sets_grad = sets_eval.calc_d_obj_d_x_post(d_obj_d_mean_mat, d_obj_d_cov_cube);
    const arma::cube copies_grad_cube =
            copies_eval.calc_d_obj_d_x_post(d_obj_d_mean_mat, d_obj_d_cov_cube).d_obj_d_x_post_ndim_njoint_ngroup_cube;

    // The copies' gradients: the joint points' as they are, each set's summed over its groups, set s in columns from
    // s n_shared on. Their terms can cancel, so the rounding goes with the terms' size, not the sum's.
    arma::mat copies_shared_grad_mat(kNdim, n_shared * n_set, arma::fill::zeros);
    arma::mat copies_shared_grad_abs_sum_mat(kNdim, n_shared * n_set, arma::fill::zeros);
    for (int i_group = 0; i_group < n_group; ++i_group) {
        const int first_col = (i_group / n_group_per_set) * n_shared;
        copies_shared_grad_mat.cols(first_col, first_col + n_shared - 1) +=
                copies_grad_cube.slice(i_group).cols(0, n_shared - 1);
        copies_shared_grad_abs_sum_mat.cols(first_col, first_col + n_shared - 1) +=
                arma::abs(copies_grad_cube.slice(i_group).cols(0, n_shared - 1));
    }
    const arma::cube copies_joint_grad_cube(copies_grad_cube.cols(n_shared, n_group_point - 1));

    const double prior_var_scale = calc_prior_var_scale(posterior, test_case);
    const double value_err = std::max(
            {rel_err(sets_eval.result().mean_ngrouppoint_ngroup_mat, copies_eval.result().mean_ngrouppoint_ngroup_mat),
             calc_var_err(
                     arma::mat(arma::vectorise(sets_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube)),
                     arma::mat(arma::vectorise(copies_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube)),
                     prior_var_scale),
             rel_err(sets_eval.result().cov_eta_vec, copies_eval.result().cov_eta_vec)});
    arma::vec post_var_vec(n_group_point * n_group);
    for (int i_group = 0; i_group < n_group; ++i_group)
        post_var_vec.subvec(i_group * n_group_point, (i_group + 1) * n_group_point - 1) =
                copies_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(i_group).diag();
    const double cancel_ratio = std::max(1.0, prior_var_scale / post_var_vec.min());
    const double grad_err = std::max(
                                    max_abs(sets_grad.d_obj_d_x_shared_ndim_nshared_mat - copies_shared_grad_mat)
                                            / max_abs(copies_shared_grad_abs_sum_mat),
                                    rel_err(sets_grad.d_obj_d_x_post_ndim_njoint_ngroup_cube, copies_joint_grad_cube))
            / cancel_ratio;

    // One set as a one-slice cube is the matrix call, to rounding: the two reach it by different constructors.
    const arma::mat X_shared_mat = X_shared_cube.slice(0);
    const arma::cube X_one_set_cube(X_shared_mat.memptr(), kNdim, n_shared, 1);
    const gpflash::JointPosteriorEval one_set_eval = posterior.eval_joint_post(X_one_set_cube, X_cube);
    const gpflash::JointPosteriorEval mat_eval = posterior.eval_joint_post(X_shared_mat, X_cube);
    const gpflash::JointPosteriorGrad one_set_grad =
            one_set_eval.calc_d_obj_d_x_post(d_obj_d_mean_mat, d_obj_d_cov_cube);
    const gpflash::JointPosteriorGrad mat_grad = mat_eval.calc_d_obj_d_x_post(d_obj_d_mean_mat, d_obj_d_cov_cube);
    const double one_set_err = std::max(
            {rel_err(one_set_eval.result().mean_ngrouppoint_ngroup_mat, mat_eval.result().mean_ngrouppoint_ngroup_mat),
             rel_err(one_set_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube,
                     mat_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube),
             rel_err(one_set_grad.d_obj_d_x_shared_ndim_nshared_mat, mat_grad.d_obj_d_x_shared_ndim_nshared_mat),
             rel_err(one_set_grad.d_obj_d_x_post_ndim_njoint_ngroup_cube,
                     mat_grad.d_obj_d_x_post_ndim_njoint_ngroup_cube)});

    const std::string detail = describe(model_case) + ", " + std::to_string(n_set) + " sets, "
            + std::to_string(n_group_per_set) + " groups each: values " + format_err(value_err) + ", gradient "
            + format_err(grad_err) + " per unit of cancellation, one set " + format_err(one_set_err);
    return report(
            name,
            value_err < kTolSameValues && grad_err < kTolRoundingPerCancel && one_set_err < kTolSameValues,
            detail.c_str());
}

// ── 15) Shared-set refusals ──────────────────────────────────────────────────

bool test_shared_set_refusals(const char* name) {
    std::mt19937_64 rng(23);
    const int n_group = 4;
    const JointCase test_case = make_joint_case({KernelId::SqExp, SymmetryKind::None}, n_group, rng);
    const gpflash::GpPosterior posterior = make_case_posterior(test_case);
    const arma::cube& X_cube = test_case.X_ndim_njoint_ngroup_cube;
    const arma::cube X_two_sets_cube = X_cube.slices(0, 1);
    gpflash::JointPosteriorOptions block_opts;
    block_opts.return_cov_blocks = true;

    // Two sets pass, so each refusal below is its one wrong input: three sets for four groups, four for two, points of
    // the wrong dimension, and the block form.
    bool ok = !gpflash_test::rejects([&] { posterior.eval_joint_post(X_two_sets_cube, X_cube); });
    ok &= gpflash_test::rejects([&] { posterior.eval_joint_post(arma::cube(X_cube.slices(0, 2)), X_cube); });
    ok &= gpflash_test::rejects([&] { posterior.eval_joint_post(X_cube, X_two_sets_cube); });
    ok &= gpflash_test::rejects([&] { posterior.eval_joint_post(arma::cube(X_two_sets_cube.rows(0, 1)), X_cube); });
    ok &= gpflash_test::rejects([&] { posterior.eval_joint_post(X_two_sets_cube, X_cube, block_opts); });
    return report(name, ok);
}

}  // namespace

int main() {
    std::printf("== GpFlash joint posterior ==\n");
    bool ok = true;
    for (const SymmetryKind symmetry_kind : {SymmetryKind::None, SymmetryKind::Even, SymmetryKind::Odd})
        for (const bool add_cov_nugget : {false, true})
            ok &= test_cov_vs_dense("cov_vs_dense", symmetry_kind, add_cov_nugget);
    for (const ModelCase& model_case : kModelCases) {
        ok &= test_matches_marginal("matches_marginal", model_case);
        ok &= test_grad_reduces_to_eval_grads("grad_reduces_to_eval_grads", model_case);
        ok &= test_grad_vs_fd("grad_vs_fd", model_case, gpflash::COND_MAX_DEFAULT);
        ok &= test_cov_nugget("cov_nugget", model_case);
    }
    // The models whose k(x, x) varies, where the nugget has a gradient term.
    for (const ModelCase& model_case :
         {ModelCase{KernelId::Linear, SymmetryKind::None},
          ModelCase{KernelId::Quadratic, SymmetryKind::None},
          ModelCase{KernelId::SqExp, SymmetryKind::Even},
          ModelCase{KernelId::Matern52, SymmetryKind::Odd},
          ModelCase{KernelId::Periodic, SymmetryKind::Even}})
        ok &= test_grad_vs_fd("grad_vs_fd", model_case, kCondMaxLargeNugget);
    ok &= test_groups_independent("groups_independent");
    for (const ModelCase& model_case :
         {ModelCase{KernelId::Matern52, SymmetryKind::None}, ModelCase{KernelId::SqExp, SymmetryKind::Odd}}) {
        ok &= test_duplicate_points("duplicate_points", model_case);
    }
    for (const int n_joint : {1, 2}) ok &= test_odd_mirror_plane("odd_mirror_plane", KernelId::SqExp, n_joint);
    ok &= test_odd_mirror_plane("odd_mirror_plane", KernelId::Matern52, kNjoint);
    ok &= test_refusals("refusals");
    for (const ModelCase& model_case : kModelCases)
        ok &= test_shared_points_match_copies(
                "shared_points_match_copies", model_case, gpflash::COND_MAX_DEFAULT, kNjoint);
    for (const ModelCase& model_case :
         {ModelCase{KernelId::Quadratic, SymmetryKind::None}, ModelCase{KernelId::Periodic, SymmetryKind::Even}})
        ok &= test_shared_points_match_copies("shared_points_match_copies", model_case, kCondMaxLargeNugget, kNjoint);
    ok &= test_shared_points_match_copies(
            "shared_points_match_copies", {KernelId::Matern52, SymmetryKind::None}, gpflash::COND_MAX_DEFAULT, 0);
    for (const ModelCase& model_case : kModelCases)
        ok &= test_blocks_match_full(
                "blocks_match_full", model_case, gpflash::COND_MAX_DEFAULT, /*add_cov_nugget=*/true, 4, kNjoint);
    // The models whose k(x, x) varies, where the nugget's derivative enters.
    for (const ModelCase& model_case :
         {ModelCase{KernelId::Linear, SymmetryKind::None}, ModelCase{KernelId::Quadratic, SymmetryKind::None}})
        ok &= test_blocks_match_full(
                "blocks_match_full", model_case, kCondMaxLargeNugget, /*add_cov_nugget=*/true, 4, kNjoint);
    const ModelCase quadratic_case{KernelId::Quadratic, SymmetryKind::None};
    ok &= test_blocks_match_full("blocks_match_full", quadratic_case, kCondMaxLargeNugget, false, 4, kNjoint);
    ok &= test_blocks_match_full("blocks_match_full", quadratic_case, kCondMaxLargeNugget, true, 0, kNjoint);
    ok &= test_blocks_match_full("blocks_match_full", quadratic_case, kCondMaxLargeNugget, true, 4, 0);
    ok &= test_empty_shared_any_rows("empty_shared_any_rows");
    ok &= test_block_refusals("block_refusals");
    for (const ModelCase& model_case : kModelCases)
        ok &= test_shared_sets_match_copies("shared_sets_match_copies", model_case, 2, 2);
    ok &= test_shared_sets_match_copies("shared_sets_match_copies", {KernelId::Matern52, SymmetryKind::Odd}, 3, 1);
    ok &= test_shared_set_refusals("shared_set_refusals");
    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return ok ? 0 : 1;
}
