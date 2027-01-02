// The MLL's derivative with respect to the metric of the kernel's distance (MllMetricGrad.hpp). What this file asserts,
// for sq_exp, matern_5_2, matern_3_2 and rat_quad where the case allows it:
//
//   1) vs_fd             the derivative in the lower triangular L of M = L L^T, from d_mll_d_metric, against central
//                        differences of eval_mll on z = L^T x: with gradients at every point, at some and at none,
//                        without noise and with it, hp_sig2_k solved or given, and a constant or a zero mean
//   2) vs_gamma_grad     where the gradients have no noise, d_mll_d_hp_gamma_l is twice the diagonal entry l
//   3) other_outputs     the MLL and every other derivative are eval_mll's, bit for bit
//   4) refusals          every model outside check_metric_grad_applies' list
#include <algorithm>
#include <armadillo>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "GpFlashGradEnhTestSupport.hpp"
#include "GpFlashTestSupport.hpp"
#include "gpflash/core/PerformanceConstants.hpp"  // PERF_GRAD_COL_BLOCK
#include "gpflash/training/EvalMll.hpp"

using gpflash::kernel::KernelId;
using gpflash_test::draw_uniform_mat;
using gpflash_test::format_err;
using gpflash_test::rel_err;
using gpflash_test::report;

namespace {

constexpr int kNdim = 3;
constexpr int kNtrain = 9;
constexpr double kFdStep = 1e-5;
constexpr double kTolFd = 1e-6;
constexpr double kTolGamma = 1e-10;  // two sums of the same terms, against a Sigma of condition number up to about 1e4

struct MetricCase {
    std::string name;
    KernelId kernel_id = KernelId::SqExp;
    int n_train_w_der = 0;
    gpflash::NoiseSpec sig2_f_val{};
    gpflash::NoiseSpec sig2_f_grad{};
    bool is_hp_sig2_k_fixed = false;
    bool has_constant = true;
    int n_train = kNtrain;
};

std::vector<MetricCase> make_cases() {
    std::vector<MetricCase> case_list;
    for (const KernelId kernel_id : {KernelId::SqExp, KernelId::Matern52, KernelId::Matern32, KernelId::RatQuad}) {
        const std::string name = gpflash::kernel::kernel_by_id(kernel_id).kernel_name();
        case_list.push_back({name + ", no gradients", kernel_id, 0, 0.0, 0.0, false, true});
        case_list.push_back({name + ", no gradients, noise", kernel_id, 0, 0.02, 0.0, false, false});
        if (kernel_id == KernelId::Matern32) continue;  // it takes no gradient data
        const gpflash::NoiseSpec estimated = gpflash::NoiseSpec::estimated();
        case_list.push_back(
                {name + ", some gradients, estimated noise", kernel_id, 4, estimated, estimated, false, true});
        case_list.push_back({name + ", every gradient", kernel_id, kNtrain, 0.0, 0.0, false, true});
        case_list.push_back({name + ", some gradients, hp_sig2_k given", kernel_id, 4, 0.0, 0.0, true, true});
        case_list.push_back({name + ", some gradients, noise", kernel_id, 4, 0.02, 0.3, false, true});
        case_list.push_back({name + ", every gradient, noise", kernel_id, kNtrain, 0.01, 0.2, false, false});
    }
    // Enough points without gradients for their sum to take several column blocks.
    const int n_train = 2 * gpflash::PERF_GRAD_COL_BLOCK + 10;
    case_list.push_back({"sq_exp, many points, some gradients", KernelId::SqExp, 4, 0.02, 0.3, false, true, n_train});
    return case_list;
}

// f(x) = sin(2 x_0 + x_1) + x_2^2 / 2 - x_0 x_2 with its gradient, at points in x.
gpflash::TrainingData make_train_data(const MetricCase& metric_case) {
    std::mt19937_64 rng(3);
    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat = 2.0 * draw_uniform_mat(rng, kNdim, metric_case.n_train);
    const arma::rowvec x0 = train_data.X_ndim_ntrain_mat.row(0), x1 = train_data.X_ndim_ntrain_mat.row(1),
                       x2 = train_data.X_ndim_ntrain_mat.row(2);
    train_data.f_val_train_vec = (arma::sin(2.0 * x0 + x1) + 0.5 * x2 % x2 - x0 % x2).t();
    train_data.sig2_f_val = metric_case.sig2_f_val;
    if (metric_case.n_train_w_der > 0) {
        const arma::rowvec cos_vec = arma::cos(2.0 * x0 + x1);
        arma::mat f_grad_mat(kNdim, metric_case.n_train);
        f_grad_mat.row(0) = 2.0 * cos_vec - x2;
        f_grad_mat.row(1) = cos_vec;
        f_grad_mat.row(2) = x2 - x0;
        train_data.f_grad_train_nder_ntrainwder_mat = f_grad_mat.head_cols(metric_case.n_train_w_der);
        train_data.sig2_f_grad = metric_case.sig2_f_grad;
        train_data.n_train_w_der = metric_case.n_train_w_der;
    }
    return train_data;
}

// The data in z = L^T x, whose gradient is L^-1 grad_x f.
gpflash::TrainingData to_metric_coordinates(gpflash::TrainingData train_data, const arma::mat& L_mat) {
    train_data.X_ndim_ntrain_mat = L_mat.t() * train_data.X_ndim_ntrain_mat;
    if (gpflash::has_f_grad_train(train_data))
        train_data.f_grad_train_nder_ntrainwder_mat =
                arma::solve(arma::trimatl(L_mat), train_data.f_grad_train_nder_ntrainwder_mat);
    return train_data;
}

gpflash::HpVal make_hp_val(const MetricCase& metric_case) {
    gpflash::HpVal hp_val_struct;
    hp_val_struct.hp_gamma_vec.ones(kNdim);
    if (metric_case.kernel_id == KernelId::RatQuad) hp_val_struct.hp_kern_extra_vec = {1.7};
    hp_val_struct.hp_sig2_k = 1.4;
    if (metric_case.sig2_f_val.is_estimated()) hp_val_struct.hp_sig2_f_val = 0.03;
    if (metric_case.sig2_f_grad.is_estimated()) hp_val_struct.hp_sig2_f_grad = 0.2;
    return hp_val_struct;
}

gpflash::ModelOptions make_model_opts(const MetricCase& metric_case) {
    gpflash::ModelOptions model_opts;
    model_opts.kernel_spec = metric_case.kernel_id;
    model_opts.has_mean_model_constant = metric_case.has_constant;
    model_opts.kmat_eig_max_ub_method = gpflash::EigMaxUbMethod::Trace;
    model_opts.cond_max = 1e8;
    return model_opts;
}

// A rotation and three scales.
const arma::mat kLMat = {{1.1, 0.0, 0.0}, {0.4, 0.8, 0.0}, {-0.3, 0.5, 1.3}};

bool test_vs_fd(const MetricCase& metric_case) {
    const gpflash::TrainingData train_data = make_train_data(metric_case);
    const gpflash::HpVal hp_val_struct = make_hp_val(metric_case);
    const gpflash::ModelOptions model_opts = make_model_opts(metric_case);
    // The MLL of f and its gradient in x: p(grad_x f) = p(grad_z f) / |det L| at each point with a gradient.
    const auto calc_mll = [&](const arma::mat& L_mat) {
        return gpflash::eval_mll(
                       to_metric_coordinates(train_data, L_mat),
                       hp_val_struct,
                       model_opts,
                       /*return_mll_grad=*/false,
                       metric_case.is_hp_sig2_k_fixed)
                       .mll
                - metric_case.n_train_w_der * arma::accu(arma::log(L_mat.diag()));
    };
    const arma::mat d_mll_d_metric_mat =
            gpflash::eval_mll_with_metric_grad(
                    to_metric_coordinates(train_data, kLMat), hp_val_struct, model_opts, metric_case.is_hp_sig2_k_fixed)
                    .mll_hp_grad_struct.d_mll_d_metric_ndim_ndim_mat;
    arma::mat d_mll_d_L_mat = 2.0 * arma::solve(arma::trimatu(kLMat.t()), d_mll_d_metric_mat);
    d_mll_d_L_mat = arma::trimatl(d_mll_d_L_mat).eval();

    arma::mat fd_mat(kNdim, kNdim, arma::fill::zeros);
    for (int i_col = 0; i_col < kNdim; ++i_col) {
        for (int i_row = i_col; i_row < kNdim; ++i_row) {
            arma::mat L_plus_mat = kLMat, L_minus_mat = kLMat;
            L_plus_mat(i_row, i_col) += kFdStep;
            L_minus_mat(i_row, i_col) -= kFdStep;
            fd_mat(i_row, i_col) = (calc_mll(L_plus_mat) - calc_mll(L_minus_mat)) / (2.0 * kFdStep);
        }
    }
    const double err = rel_err(d_mll_d_L_mat, fd_mat);
    return report(("vs_fd: " + metric_case.name).c_str(), err < kTolFd, format_err(err).c_str());
}

bool test_vs_gamma_grad_and_other_outputs(const MetricCase& metric_case) {
    const gpflash::TrainingData train_data = make_train_data(metric_case);
    const gpflash::HpVal hp_val_struct = make_hp_val(metric_case);
    const gpflash::ModelOptions model_opts = make_model_opts(metric_case);
    const gpflash::MllResult with_result =
            gpflash::eval_mll_with_metric_grad(train_data, hp_val_struct, model_opts, metric_case.is_hp_sig2_k_fixed);
    const gpflash::MllResult without_result = gpflash::eval_mll(
            train_data, hp_val_struct, model_opts, /*return_mll_grad=*/true, metric_case.is_hp_sig2_k_fixed);
    const gpflash::MllHpGrad& with_grad = with_result.mll_hp_grad_struct;
    const gpflash::MllHpGrad& without_grad = without_result.mll_hp_grad_struct;
    const arma::mat& d_mll_d_metric_mat = with_grad.d_mll_d_metric_ndim_ndim_mat;

    // The noise on the gradients moves with the metric and not with hp_gamma.
    double gamma_err = 0.0;
    if (metric_case.sig2_f_grad.is_default())
        gamma_err = rel_err(arma::vec(2.0 * d_mll_d_metric_mat.diag()), with_grad.d_mll_d_hp_gamma_vec);
    const bool is_symmetric = arma::approx_equal(d_mll_d_metric_mat, d_mll_d_metric_mat.t(), "absdiff", 0.0);
    const bool is_same = with_result.mll == without_result.mll
            && arma::all(with_grad.d_mll_d_hp_gamma_vec == without_grad.d_mll_d_hp_gamma_vec)
            && with_grad.d_mll_d_hp_sig2_k == without_grad.d_mll_d_hp_sig2_k
            && with_grad.d_mll_d_hp_sig2_f_val == without_grad.d_mll_d_hp_sig2_f_val
            && with_grad.d_mll_d_hp_sig2_f_grad == without_grad.d_mll_d_hp_sig2_f_grad
            && without_grad.d_mll_d_metric_ndim_ndim_mat.is_empty();
    return report(
            ("vs_gamma_grad, other_outputs: " + metric_case.name).c_str(),
            gamma_err < kTolGamma && is_symmetric && is_same,
            format_err(gamma_err).c_str());
}

bool test_refusals() {
    const MetricCase metric_case{"", KernelId::SqExp, 4, 0.02, 0.3, false, true};
    struct Inputs {
        gpflash::TrainingData train_data;
        gpflash::HpVal hp_val_struct;
        gpflash::ModelOptions model_opts;
    };
    const auto is_refused_after = [&metric_case](const std::function<void(Inputs&)>& change) {
        Inputs inputs{make_train_data(metric_case), make_hp_val(metric_case), make_model_opts(metric_case)};
        change(inputs);
        // The plain evaluation takes it, so it is the metric that is refused.
        gpflash::eval_mll(inputs.train_data, inputs.hp_val_struct, inputs.model_opts);
        return gpflash_test::throws_not_implemented([&] {
            gpflash::eval_mll_with_metric_grad(inputs.train_data, inputs.hp_val_struct, inputs.model_opts);
        });
    };
    const bool pass = is_refused_after([](Inputs& inputs) { inputs.hp_val_struct.hp_gamma_vec(1) = 1.5; })
            && is_refused_after([](Inputs& inputs) {
                          inputs.model_opts.kmat_eig_max_ub_method = gpflash::EigMaxUbMethod::Gershgorin;
                      })
            && is_refused_after([](Inputs& inputs) {
                          inputs.model_opts.mean_model_degree_vec = {1, 0, 0};
                      })
            && is_refused_after([](Inputs& inputs) {
                          inputs.train_data.sig2_f_grad = {0.1, 0.2, 0.3};
                      })
            && is_refused_after([](Inputs& inputs) {
                          inputs.train_data.f_grad_train_nder_ntrainwder_mat.shed_row(2);
                          inputs.train_data.n_der = 2;
                      })
            && is_refused_after([](Inputs& inputs) {
                          inputs.model_opts.symmetry_spec.is_even_symmetry = true;
                          inputs.model_opts.symmetry_spec.mirror_sign_vec = {-1.0, 1.0, 1.0};
                      })
            && is_refused_after([](Inputs& inputs) {
                          inputs.model_opts.kernel_spec = gpflash::kernel::KernelSpec(KernelId::SqExp)
                                  * gpflash::kernel::KernelSpec(KernelId::Matern52);
                          inputs.hp_val_struct.hp_gamma_vec.ones(2 * kNdim);
                      })
            && is_refused_after([](Inputs& inputs) {
                          inputs.model_opts.kernel_spec = KernelId::Periodic;
                          inputs.hp_val_struct.hp_kern_extra_vec.ones(kNdim);
                      });
    return report("refusals", pass);
}

}  // namespace

int main() {
    std::printf("== GpFlash the derivative with respect to the metric ==\n");
    bool ok = true;
    for (const MetricCase& metric_case : make_cases()) {
        ok &= test_vs_fd(metric_case);
        ok &= test_vs_gamma_grad_and_other_outputs(metric_case);
    }
    ok &= test_refusals();
    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return ok ? 0 : 1;
}
