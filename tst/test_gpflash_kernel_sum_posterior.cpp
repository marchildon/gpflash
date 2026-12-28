// The posterior of sums of products of kernels: the mean and variance against their definition, every gradient against
// finite differences, and the joint posterior, conditioning and leave-one-out against the evaluations they must match.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "GpFlashKernelSumTestSupport.hpp"
#include "gpflash/posterior_build/PosteriorBuild.hpp"

using gpflash::GpPosterior;
using gpflash::HpVal;
using gpflash::JointPosteriorEval;
using gpflash::JointPosteriorGrad;
using gpflash::JointPosteriorOptions;
using gpflash::JointPosteriorResult;
using gpflash::KernelSpec;
using gpflash::ModelOptions;
using gpflash::PosteriorOptions;
using gpflash::PosteriorResult;
using gpflash::TrainingData;
using gpflash_test::calc_fd4_derivative;
using gpflash_test::DerCase;
using gpflash_test::format_err;
using gpflash_test::KernelId;
using gpflash_test::KernelSumCase;
using gpflash_test::kKernSumNdim;
using gpflash_test::kKernSumNtrain;
using gpflash_test::make_hp_val;
using gpflash_test::make_kernel_sum_train_data;
using gpflash_test::make_model_opts;
using gpflash_test::ModelCase;
using gpflash_test::rejects;
using gpflash_test::report;

namespace {

constexpr double kSig2FVal = 0.05;
// A periodic factor's value moves fast with an input, as in the MLL gradient's test.
constexpr double kFdStepX = 5e-4;
constexpr double kTolFdGrad = 1e-7;
constexpr double kTolRefValues = 1e-11;      // the same sums in another order
constexpr double kTolRefDerivatives = 1e-6;  // the reference's derivative rows are finite differences
constexpr double kTolSamePosterior = 1e-11;

gpflash::cache::PosteriorContents make_contents(const ModelCase& model_case) {
    const ModelOptions model_opts = make_model_opts(model_case);
    return gpflash::detail::build_posterior_precompute(
            *gpflash::kernel::make_model_kernel(model_opts.kernel_spec, kKernSumNdim),
            make_kernel_sum_train_data(model_case.der_case, kSig2FVal),
            make_hp_val(model_case),
            model_opts);
}

// Away from the training points and from the mirror plane.
arma::mat make_query_points_mat(const int n_post) {
    std::mt19937_64 rng(23);
    arma::mat X_ndim_npost_mat = gpflash_test::draw_uniform_mat(rng, kKernSumNdim, n_post, -1.0, 1.0);
    X_ndim_npost_mat.row(0) += 1.3;
    return X_ndim_npost_mat;
}

// ── One query at a time ─────────────────────────────────────────────────────

// k_*, (n_row), from the kernel's definition, its derivative rows by finite differences in the training point.
arma::vec calc_cross_kern_ref_vec(
        const ModelCase& model_case,
        const gpflash::KernMatRowLayout& layout,
        const arma::mat& X_ndim_ntrain_mat,
        const arma::vec& x_post_vec) {
    const auto kern_val = [&](const arma::vec& x_vec) {
        return gpflash_test::calc_model_kern_sum_ref(
                model_case.sum_case, model_case.symmetry_case.symmetry_spec, x_vec, x_post_vec);
    };
    arma::vec k_post_vec(layout.n_row());
    for (int i_row = 0; i_row < layout.n_row(); ++i_row) {
        const arma::vec x_train_vec = X_ndim_ntrain_mat.col(gpflash_test::calc_idx_train_of_row(layout, i_row));
        const int i_der = gpflash_test::calc_idx_dim_of_row(layout, i_row);
        if (i_der < 0) {
            k_post_vec(i_row) = kern_val(x_train_vec);
            continue;
        }
        k_post_vec(i_row) = calc_fd4_derivative(x_train_vec(i_der), kFdStepX, [&](const double coord) {
            arma::vec x_vec = x_train_vec;
            x_vec(i_der) = coord;
            return kern_val(x_vec);
        });
    }
    return k_post_vec;
}

bool test_mean_and_variance(const ModelCase& model_case) {
    const gpflash::cache::PosteriorContents post_contents = make_contents(model_case);
    const gpflash::detail::PosteriorPrecompute& precompute = post_contents.post_precompute;
    const GpPosterior posterior(post_contents);
    const arma::mat X_train_mat = make_kernel_sum_train_data(model_case.der_case, kSig2FVal).X_ndim_ntrain_mat;
    const arma::mat X_post_mat = make_query_points_mat(4);
    const PosteriorResult batch_result = posterior.eval(X_post_mat);

    double err = 0.0, single_err = 0.0;
    for (arma::uword i_post = 0; i_post < X_post_mat.n_cols; ++i_post) {
        const arma::vec x_post_vec = X_post_mat.col(i_post);
        const arma::vec k_post_vec =
                calc_cross_kern_ref_vec(model_case, precompute.kern_mat_row_layout, X_train_mat, x_post_vec);
        double mean_ref = precompute.hp_sig2_k * arma::dot(k_post_vec, precompute.lin_sol_sigma_residual_vec);
        if (!precompute.hp_beta_vec.is_empty()) mean_ref += precompute.hp_beta_vec(0);
        const arma::vec half_solve_vec = arma::solve(
                arma::trimatl(gpflash_test::to_mat_lower(precompute.L_Sigma_factor)),
                precompute.hp_sig2_k * k_post_vec);
        const double var_ref =
                precompute.hp_sig2_k
                        * gpflash_test::calc_model_kern_sum_ref(
                                model_case.sum_case, model_case.symmetry_case.symmetry_spec, x_post_vec, x_post_vec)
                - arma::dot(half_solve_vec, half_solve_vec);
        err = std::max(err, std::fabs(batch_result.mean_post_vec(i_post) - mean_ref));
        err = std::max(err, std::fabs(batch_result.var_post_vec(i_post) - var_ref));

        const PosteriorResult single_result = posterior.eval(x_post_vec);
        single_err = std::max(
                {single_err,
                 std::fabs(single_result.mean_post_vec(0) - batch_result.mean_post_vec(i_post)),
                 std::fabs(single_result.var_post_vec(0) - batch_result.var_post_vec(i_post))});
    }
    const double tol = precompute.kern_mat_row_layout.has_f_grad() ? kTolRefDerivatives : kTolRefValues;
    const std::string detail = format_err(err) + ", single query " + format_err(single_err);
    return report(
            ("mean and variance, " + model_case.label).c_str(),
            err < tol && single_err < kTolSamePosterior,
            detail.c_str());
}

bool test_query_gradients(const ModelCase& model_case) {
    const GpPosterior posterior(make_contents(model_case));
    const arma::mat X_post_mat = make_query_points_mat(3);
    PosteriorOptions post_opts;
    post_opts.return_mean_grad = true;
    post_opts.return_var_grad = true;
    post_opts.include_mean_model_var = true;
    const PosteriorResult post_result = posterior.eval(X_post_mat, post_opts);
    post_opts.return_mean_grad = false;
    post_opts.return_var_grad = false;

    double err = 0.0;
    for (arma::uword i_post = 0; i_post < X_post_mat.n_cols; ++i_post)
        for (int i_dim = 0; i_dim < kKernSumNdim; ++i_dim) {
            const auto eval_at = [&](const double coord) {
                arma::vec x_vec = X_post_mat.col(i_post);
                x_vec(i_dim) = coord;
                return posterior.eval(x_vec, post_opts);
            };
            const double coord = X_post_mat(i_dim, i_post);
            const double d_mean_fd =
                    calc_fd4_derivative(coord, kFdStepX, [&](const double x) { return eval_at(x).mean_post_vec(0); });
            const double d_var_fd =
                    calc_fd4_derivative(coord, kFdStepX, [&](const double x) { return eval_at(x).var_post_vec(0); });
            err = std::max(
                    {err,
                     std::fabs(post_result.d_mean_post_d_x_post_ndim_npost_mat(i_dim, i_post) - d_mean_fd),
                     std::fabs(post_result.d_var_post_d_x_post_ndim_npost_mat(i_dim, i_post) - d_var_fd)});
        }
    return report(("query gradients, " + model_case.label).c_str(), err < kTolFdGrad, format_err(err).c_str());
}

// Without the variance the mean and its gradient form no K_*, and match those of the query that forms it: for more
// queries than one block holds, for each alone, and after conditioning. A point far from all others gets the prior.
bool test_mean_without_variance(const ModelCase& model_case) {
    const GpPosterior posterior(make_contents(model_case));
    const arma::mat X_post_mat = make_query_points_mat(gpflash::PERF_POST_MEAN_QUERY_BLOCK + 3);
    const GpPosterior cond_posterior = posterior.condition_on_observations(
            gpflash_test::make_train_data(X_post_mat.cols(0, 1), {0.3, -0.8}, kSig2FVal));
    PosteriorOptions cross_cov_opts;
    cross_cov_opts.return_mean_grad = true;
    PosteriorOptions mean_opts = cross_cov_opts;
    mean_opts.return_var = false;

    const auto calc_err = [](const PosteriorResult& result, const arma::vec& mean_vec, const arma::mat& d_mean_mat) {
        return std::max(
                arma::abs(result.mean_post_vec - mean_vec).max(),
                arma::abs(result.d_mean_post_d_x_post_ndim_npost_mat - d_mean_mat).max());
    };
    double err = 0.0;
    for (const GpPosterior* posterior_ptr : {&posterior, &cond_posterior}) {
        const PosteriorResult ref_result = posterior_ptr->eval(X_post_mat, cross_cov_opts);
        const arma::mat& d_mean_ref_mat = ref_result.d_mean_post_d_x_post_ndim_npost_mat;
        err = std::max(
                err, calc_err(posterior_ptr->eval(X_post_mat, mean_opts), ref_result.mean_post_vec, d_mean_ref_mat));
        for (arma::uword i_post = 0; i_post < 3; ++i_post)
            err = std::max(
                    err,
                    calc_err(
                            posterior_ptr->eval(arma::vec(X_post_mat.col(i_post)), mean_opts),
                            ref_result.mean_post_vec.row(i_post),
                            d_mean_ref_mat.col(i_post)));
    }
    const arma::vec x_far_vec(kKernSumNdim, arma::fill::value(1e6));
    const PosteriorResult far_ref_result = posterior.eval(x_far_vec, cross_cov_opts);
    const PosteriorResult far_result = posterior.eval(x_far_vec, mean_opts);
    // Relative, as an inner-product factor makes the values there large.
    const double far_scale = 1.0 + arma::abs(far_ref_result.mean_post_vec).max()
            + arma::abs(far_ref_result.d_mean_post_d_x_post_ndim_npost_mat).max();
    const double far_err =
            calc_err(far_result, far_ref_result.mean_post_vec, far_ref_result.d_mean_post_d_x_post_ndim_npost_mat)
            / far_scale;
    const std::string detail = format_err(err) + ", far point " + format_err(far_err);
    return report(
            ("mean without variance, " + model_case.label).c_str(),
            err < kTolSamePosterior && far_err < kTolSamePosterior,
            detail.c_str());
}

// ── Several queries together ────────────────────────────────────────────────

// The joint posterior's means and variances are the queries', and the gradient of a linear function of its means and
// covariances matches finite differences, with points shared by two groups and the covariance's nugget.
bool test_joint_posterior(const ModelCase& model_case) {
    const GpPosterior posterior(make_contents(model_case));
    const arma::mat X_post_mat = make_query_points_mat(6);
    const arma::mat X_shared_mat = X_post_mat.cols(0, 1);
    arma::cube X_joint_cube(kKernSumNdim, 2, 2);
    X_joint_cube.slice(0) = X_post_mat.cols(2, 3);
    X_joint_cube.slice(1) = X_post_mat.cols(4, 5);

    JointPosteriorOptions joint_opts;
    joint_opts.add_cov_nugget = false;
    const JointPosteriorResult exact_result =
            posterior.eval_joint_post(X_shared_mat, X_joint_cube, joint_opts).to_result();
    const PosteriorResult post_result = posterior.eval(X_post_mat);
    double same_err = 0.0;
    for (int i_group = 0; i_group < 2; ++i_group)
        for (int i_point = 0; i_point < 4; ++i_point) {
            const int idx_post = i_point < 2 ? i_point : i_point + 2 * i_group;
            same_err = std::max(
                    {same_err,
                     std::fabs(
                             exact_result.mean_ngrouppoint_ngroup_mat(i_point, i_group)
                             - post_result.mean_post_vec(idx_post)),
                     std::fabs(
                             exact_result.cov_ngrouppoint_ngrouppoint_ngroup_cube(i_point, i_point, i_group)
                             - post_result.var_post_vec(idx_post))});
        }

    std::mt19937_64 rng(31);
    const arma::mat d_mean_mat = gpflash_test::draw_uniform_mat(rng, 4, 2, -1.0, 1.0);
    arma::cube D_cov_cube(4, 4, 2);
    for (int i_group = 0; i_group < 2; ++i_group)
        D_cov_cube.slice(i_group) = gpflash_test::draw_uniform_mat(rng, 4, 4, -1.0, 1.0);
    joint_opts.add_cov_nugget = true;
    const auto calc_obj = [&](const arma::mat& X_mat) {
        const arma::mat X_shared_mat = X_mat.cols(0, 1);
        arma::cube X_joint_cube(kKernSumNdim, 2, 2);
        X_joint_cube.slice(0) = X_mat.cols(2, 3);
        X_joint_cube.slice(1) = X_mat.cols(4, 5);
        const JointPosteriorResult result =
                posterior.eval_joint_post(X_shared_mat, X_joint_cube, joint_opts).to_result();
        return arma::accu(d_mean_mat % result.mean_ngrouppoint_ngroup_mat)
                + arma::accu(D_cov_cube % result.cov_ngrouppoint_ngrouppoint_ngroup_cube);
    };
    const JointPosteriorEval joint_eval = posterior.eval_joint_post(X_shared_mat, X_joint_cube, joint_opts);
    const JointPosteriorGrad joint_grad = joint_eval.calc_d_obj_d_x_post(d_mean_mat, D_cov_cube);
    double grad_err = 0.0;
    for (int i_post = 0; i_post < 6; ++i_post)
        for (int i_dim = 0; i_dim < kKernSumNdim; ++i_dim) {
            const double grad_fd = calc_fd4_derivative(X_post_mat(i_dim, i_post), kFdStepX, [&](const double coord) {
                arma::mat X_moved_mat = X_post_mat;
                X_moved_mat(i_dim, i_post) = coord;
                return calc_obj(X_moved_mat);
            });
            double grad = 0.0;
            if (i_post < 2)
                grad = joint_grad.d_obj_d_x_shared_ndim_nshared_mat(i_dim, i_post);
            else
                grad = joint_grad.d_obj_d_x_post_ndim_njoint_ngroup_cube(i_dim, (i_post - 2) % 2, (i_post - 2) / 2);
            grad_err = std::max(grad_err, std::fabs(grad - grad_fd));
        }
    const std::string detail = "values " + format_err(same_err) + ", gradient " + format_err(grad_err);
    return report(
            ("joint posterior, " + model_case.label).c_str(),
            same_err < kTolSamePosterior && grad_err < kTolFdGrad,
            detail.c_str());
}

// Conditioning on observations is the joint posterior over them and the queries, conditioned on the first:
//     m_q + C_qo (C_oo + D)^-1 (y - m_o),   C_qq - C_qo (C_oo + D)^-1 C_oq
bool test_conditioning(const ModelCase& model_case) {
    const GpPosterior posterior(make_contents(model_case));
    const arma::mat X_all_mat = make_query_points_mat(5);
    const arma::span obs_span(0, 1), query_span(2, 4);
    const TrainingData obs_data = gpflash_test::make_train_data(X_all_mat.cols(obs_span), {0.3, -0.8}, kSig2FVal);
    const GpPosterior cond_posterior = posterior.condition_on_observations(obs_data);
    PosteriorOptions post_opts;
    post_opts.return_mean_grad = true;
    const PosteriorResult cond_result = cond_posterior.eval(arma::mat(X_all_mat.cols(query_span)), post_opts);

    JointPosteriorOptions joint_opts;
    joint_opts.add_cov_nugget = false;
    const JointPosteriorResult joint_result = posterior.eval_joint_post(X_all_mat, joint_opts).to_result();
    const arma::vec mean_vec = joint_result.mean_ngrouppoint_ngroup_mat.col(0);
    const arma::mat cov_mat = joint_result.cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(0);
    arma::mat cov_obs_mat = cov_mat(obs_span, obs_span);
    cov_obs_mat.diag() +=
            posterior.calc_obs_nugget_noise_vec(obs_data.X_ndim_ntrain_mat, kSig2FVal * arma::ones<arma::vec>(2));
    const arma::mat gain_mat = arma::solve(cov_obs_mat, cov_mat(obs_span, query_span)).t();
    const arma::vec mean_ref_vec = mean_vec(query_span) + gain_mat * (obs_data.f_val_train_vec - mean_vec(obs_span));
    const arma::mat cov_ref_mat = cov_mat(query_span, query_span) - gain_mat * cov_mat(obs_span, query_span);
    const double err = std::max(
            arma::abs(cond_result.mean_post_vec - mean_ref_vec).max(),
            arma::abs(cond_result.var_post_vec - cov_ref_mat.diag()).max());
    return report(("conditioning, " + model_case.label).c_str(), err < kTolSamePosterior, format_err(err).c_str());
}

// The factor's diagonal is the kernel's plus the nugget and noise, so at training point i the mean misses the value by
// (Sigma^-1 r)_i times that nugget and noise, which leave-one-out reports.
bool test_leave_one_out(const ModelCase& model_case) {
    const gpflash::cache::PosteriorContents post_contents = make_contents(model_case);
    const gpflash::detail::PosteriorPrecompute& precompute = post_contents.post_precompute;
    const GpPosterior posterior(post_contents);
    const TrainingData train_data = make_kernel_sum_train_data(model_case.der_case, kSig2FVal);
    const gpflash::LeaveOneOutResult leave_one_out_result = posterior.calc_leave_one_out();
    const arma::vec mean_train_vec = posterior.eval(train_data.X_ndim_ntrain_mat).mean_post_vec;
    double err = 0.0;
    const gpflash::KernMatRowLayout& layout = precompute.kern_mat_row_layout;
    for (int i_point = 0; i_point < kKernSumNtrain; ++i_point) {
        const double lin_sol = precompute.lin_sol_sigma_residual_vec(layout.idx_val_row(i_point));
        const arma::uword i_train = layout.idx_point_given(static_cast<arma::uword>(i_point));
        const double miss = train_data.f_val_train_vec(i_train) - mean_train_vec(i_train);
        err = std::max(err, std::fabs(miss - leave_one_out_result.nugget_noise_vec(i_train) * lin_sol));
    }
    return report(("leave-one-out, " + model_case.label).c_str(), err < kTolSamePosterior, format_err(err).c_str());
}

// ── The interface ───────────────────────────────────────────────────────────

// More threads change nothing beyond rounding, for enough points and queries to use them.
bool test_threads() {
    std::mt19937_64 rng(8);
    const int n_train = gpflash_test::kNtrainAboveOmpThresholds;
    const arma::mat X_train_mat = gpflash_test::draw_uniform_mat(rng, kKernSumNdim, n_train, -1.0, 1.0);
    const TrainingData train_data =
            gpflash_test::make_train_data(X_train_mat, gpflash_test::draw_normal_vec(rng, n_train), kSig2FVal);
    const KernelSumCase sum_case = gpflash_test::make_matern_plus_product_case();
    ModelOptions model_opts;
    model_opts.kernel_spec = sum_case.kernel_spec;
    HpVal hp_val_struct = sum_case.hp_val_struct;
    hp_val_struct.hp_sig2_k = 1.4;
    const GpPosterior posterior = gpflash::make_posterior(train_data, hp_val_struct, model_opts);
    PosteriorOptions post_opts;
    post_opts.return_mean_grad = true;
    post_opts.return_var_grad = true;
    const arma::mat X_post_mat = make_query_points_mat(200);
    const auto eval_with = [&](const int n_thread) {
        const gpflash_test::ThreadCountScope thread_scope(n_thread);
        return posterior.eval(X_post_mat, post_opts);
    };
    const PosteriorResult one_result = eval_with(1), many_result = eval_with(4);
    post_opts.return_var = false;
    post_opts.return_var_grad = false;
    const PosteriorResult mean_result = eval_with(4);
    const double err = std::max(
            {arma::abs(one_result.mean_post_vec - many_result.mean_post_vec).max(),
             arma::abs(one_result.mean_post_vec - mean_result.mean_post_vec).max(),
             arma::abs(one_result.d_mean_post_d_x_post_ndim_npost_mat - mean_result.d_mean_post_d_x_post_ndim_npost_mat)
                     .max(),
             arma::abs(one_result.var_post_vec - many_result.var_post_vec).max(),
             arma::abs(one_result.d_mean_post_d_x_post_ndim_npost_mat - many_result.d_mean_post_d_x_post_ndim_npost_mat)
                     .max(),
             arma::abs(one_result.d_var_post_d_x_post_ndim_npost_mat - many_result.d_var_post_d_x_post_ndim_npost_mat)
                     .max()});
    return report("one thread and four", err < kTolSamePosterior, format_err(err).c_str());
}

// What the posterior says of its kernel, and what it refuses. One kernel on every input, each named, is that kernel.
bool test_interface() {
    const ModelCase model_case = gpflash_test::make_model_cases().front();
    const GpPosterior posterior(make_contents(model_case));
    bool pass = posterior.kernel_name() == model_case.sum_case.label;
    pass &= posterior.model_options().kernel_spec == model_case.sum_case.kernel_spec;
    pass &= rejects([&] { posterior.kernel_spec().kernel_id(); });

    const TrainingData train_data = make_kernel_sum_train_data(model_case.der_case, kSig2FVal);
    ModelOptions one_kernel_opts;
    one_kernel_opts.kernel_spec = KernelSpec(KernelId::RatQuad, {0, 1, 2});
    HpVal hp_val_struct;
    hp_val_struct.hp_gamma_vec = {0.5, 0.6, 0.7};
    hp_val_struct.hp_kern_extra_vec = {1.5};
    hp_val_struct.hp_sig2_k = 1.0;
    const GpPosterior one_kernel_posterior = gpflash::make_posterior(train_data, hp_val_struct, one_kernel_opts);
    pass &= one_kernel_posterior.kernel_spec() == KernelId::RatQuad;

    hp_val_struct = make_hp_val(model_case);
    hp_val_struct.hp_kern_weight_vec.reset();
    pass &= rejects([&] { gpflash::make_posterior(train_data, hp_val_struct, make_model_opts(model_case)); });

    // An observation on the mirror plane of an odd model, which is zero there.
    ModelCase odd_case = model_case;
    odd_case.symmetry_case = gpflash_test::make_kernel_sum_symmetry_cases()[2];
    const GpPosterior odd_posterior(make_contents(odd_case));
    pass &= rejects([&] {
        odd_posterior.condition_on_observations(
                gpflash_test::make_train_data(arma::vec{0.0, 0.3, 0.2}, arma::vec{0.1}, kSig2FVal));
    });
    return report("interface", pass);
}

}  // namespace

int main() {
    std::printf("== GpFlash posteriors of kernel sums ==\n\n");
    bool all_pass = true;
    for (const ModelCase& model_case : gpflash_test::make_model_cases()) {
        all_pass &= test_mean_and_variance(model_case);
        all_pass &= test_query_gradients(model_case);
        all_pass &= test_mean_without_variance(model_case);
        all_pass &= test_joint_posterior(model_case);
        all_pass &= test_conditioning(model_case);
        all_pass &= test_leave_one_out(model_case);
    }
    all_pass &= test_threads();
    all_pass &= test_interface();

    std::printf("\n%s\n", all_pass ? "ALL PASS" : "SOME FAILED");
    return all_pass ? 0 : 1;
}
