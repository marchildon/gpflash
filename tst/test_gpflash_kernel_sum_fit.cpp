// The fit of sums of products of kernels: the objective's gradient with the term weights, the start, the fixed and
// bounded weights, and the checks on the options.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "GpFlashKernelSumTestSupport.hpp"
#include "gpflash/optimization/HpOptimizer.hpp"

using gpflash::HpBlock;
using gpflash::HpVal;
using gpflash::KernelSpec;
using gpflash::MllOptzResult;
using gpflash::OptzOptions;
using gpflash::TrainingData;
using gpflash::detail::MllOptzObjective;
using gpflash_test::DerCase;
using gpflash_test::format_err;
using gpflash_test::KernelId;
using gpflash_test::KernelSumCase;
using gpflash_test::kKernSumNdim;
using gpflash_test::make_kernel_sum_train_data;
using gpflash_test::make_kernel_sum_train_points_mat;
using gpflash_test::rejects;
using gpflash_test::report;

namespace {

constexpr double kFdStep = 2e-4;  // smaller than usual: a periodic factor's value moves fast with its hp_gamma
constexpr double kTolFdObjective = 1e-7;
constexpr double kTolStart = 1e-12;
// The optimizer's stopping test is on the step and the objective, so the gradient is small only relative to it.
constexpr double kRelOptimality = 1e-4;
constexpr double kObjectiveSlack = 1e-8;

// Values of a function with one part in input 0 and another in inputs 1 and 2, and a little noise.
TrainingData make_additive_train_data(const int n_train) {
    std::mt19937_64 rng(3);
    const arma::mat X_mat = gpflash_test::draw_uniform_mat(rng, kKernSumNdim, n_train, -1.0, 1.0);
    const arma::vec noise_vec = gpflash_test::draw_normal_vec(rng, n_train);
    const arma::vec f_val_vec =
            arma::sin(4.0 * X_mat.row(0).t()) + 0.5 * X_mat.row(1).t() % X_mat.row(2).t() + 0.05 * noise_vec;
    return gpflash_test::make_train_data(X_mat, f_val_vec, gpflash::NoiseSpec::estimated());
}

OptzOptions make_additive_optz_opts() {
    OptzOptions optz_opts;
    optz_opts.model_options.kernel_spec = KernelSpec(KernelId::Matern52, {0}) + KernelSpec(KernelId::SqExp, {1, 2});
    return optz_opts;
}

// Every block of the layout moves the objective as the gradient says, with one entry of each vector block fixed.
bool test_objective_grad(const KernelSumCase& sum_case, const DerCase& der_case) {
    TrainingData train_data = make_kernel_sum_train_data(der_case, /*sig2_f_val=*/0.02);
    train_data.sig2_f_val = gpflash::NoiseSpec::estimated();
    OptzOptions optz_opts;
    optz_opts.model_options.kernel_spec = sum_case.kernel_spec;
    optz_opts.hp_gamma.fixed_val_vec = sum_case.hp_val_struct.hp_gamma_vec(1);
    optz_opts.hp_gamma.idx_fixed_vec = {1};
    const MllOptzObjective optz_objective(train_data, optz_opts, "test");

    HpVal hp_val_struct = sum_case.hp_val_struct;
    hp_val_struct.hp_sig2_k = 1.3;
    hp_val_struct.hp_sig2_f_val = 0.02;
    const arma::vec ln_hp_vec =
            arma::log(gpflash::detail::to_hp_optz_vec(optz_objective.hp_optz_layout(), hp_val_struct));
    arma::vec grad_vec;
    const double objective_val = optz_objective.calc_objective(ln_hp_vec, &grad_vec);
    double err = 0.0;
    for (arma::uword i_hp = 0; i_hp < ln_hp_vec.n_elem; ++i_hp) {
        const double grad_fd = gpflash_test::calc_fd4_derivative(ln_hp_vec(i_hp), kFdStep, [&](const double ln_hp) {
            arma::vec moved_vec = ln_hp_vec;
            moved_vec(i_hp) = ln_hp;
            return optz_objective.calc_objective(moved_vec, nullptr);
        });
        err = std::max(err, std::fabs(grad_vec(i_hp) - grad_fd));
    }
    err /= std::max(1.0, std::fabs(objective_val));

    const bool has_every_weight =
            optz_objective.hp_optz_layout().width(HpBlock::KernWeight) == sum_case.kernel_spec.n_term() - 1;
    const std::string name = "objective gradient, " + der_case.label + ", " + sum_case.label;
    return report(name.c_str(), has_every_weight && err < kTolFdObjective, format_err(err).c_str());
}

// Each hp_gamma starts at 1 / stddev of its own input, a repeated term or factor further out, a periodic factor where
// the kernel alone starts, and the weights at 1.
bool test_start() {
    const TrainingData train_data = make_additive_train_data(20);
    OptzOptions optz_opts;
    optz_opts.model_options.kernel_spec = KernelSpec(KernelId::Matern52, {2}) * KernelSpec(KernelId::Matern52, {2})
            + KernelSpec(KernelId::RatQuad, {0, 1}) + KernelSpec(KernelId::RatQuad, {0, 1})
            + KernelSpec(KernelId::Periodic, {1})
            + KernelSpec(KernelId::SqExp, {0}) * KernelSpec(KernelId::Matern52, {1})
            + KernelSpec(KernelId::Matern52, {1}) * KernelSpec(KernelId::SqExp, {0});
    optz_opts.local_optz.max_evals = 1;
    optz_opts.use_bounds = false;
    const MllOptzResult mll_optz_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);
    const HpVal start_hp_val = gpflash::detail::to_hp_val(
            mll_optz_result.hp_optz_layout(), arma::exp(mll_optz_result.optz_region.default_start_vec));

    const auto calc_inv_stddev = [&](const int i_dim) {
        return 1.0 / arma::stddev(train_data.X_ndim_ntrain_mat.row(i_dim));
    };
    const gpflash::OptzSeeding periodic_seeding =
            gpflash::kernel::kernel_by_id(KernelId::Periodic).calc_optz_seeding(train_data.X_ndim_ntrain_mat.row(1));
    const arma::vec hp_gamma_ref_vec = {
            calc_inv_stddev(2),
            3.0 * calc_inv_stddev(2),
            calc_inv_stddev(0),
            calc_inv_stddev(1),
            3.0 * calc_inv_stddev(0),
            3.0 * calc_inv_stddev(1),
            periodic_seeding.hp_gamma_start_vec(0),
            calc_inv_stddev(0),
            calc_inv_stddev(1),
            3.0 * calc_inv_stddev(1),
            3.0 * calc_inv_stddev(0)};
    const double err = arma::abs(start_hp_val.hp_gamma_vec / hp_gamma_ref_vec - 1.0).max();
    const double weight_err = arma::abs(start_hp_val.hp_kern_weight_vec - 1.0).max();
    return report(
            "the default start",
            start_hp_val.hp_kern_weight_vec.n_elem == 5 && err < kTolStart && weight_err < kTolStart,
            format_err(std::max(err, weight_err)).c_str());
}

// With a scale per input, each hp_gamma starts at 1 / the scale of the input it reads.
bool test_start_with_x_scale() {
    const TrainingData train_data = make_additive_train_data(20);
    OptzOptions optz_opts = make_additive_optz_opts();
    optz_opts.x_scale_vec = {0.5, 2.0, 4.0};
    optz_opts.model_options.kernel_spec = KernelSpec(KernelId::Matern52, {1}) + KernelSpec(KernelId::SqExp, {0, 2});
    optz_opts.local_optz.max_evals = 1;
    const MllOptzResult mll_optz_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);
    const HpVal start_hp_val = gpflash::detail::to_hp_val(
            mll_optz_result.hp_optz_layout(), arma::exp(mll_optz_result.optz_region.default_start_vec));
    const double err = arma::abs(start_hp_val.hp_gamma_vec - arma::vec{0.5, 2.0, 0.25}).max();
    return report("the default start with x_scale_vec", err < kTolStart, format_err(err).c_str());
}

// hp_gamma.init_val_vec replaces the data's start, and a periodic kernel's own. A single entry still starts a repeated
// factor further out; one entry per component is the start as given; with a scale both are multiples of 1 / the scale.
bool test_start_with_init() {
    const TrainingData train_data = make_additive_train_data(20);
    OptzOptions optz_opts;
    optz_opts.model_options.kernel_spec = KernelSpec(KernelId::Matern52, {2}) * KernelSpec(KernelId::Matern52, {2})
            + KernelSpec(KernelId::Periodic, {1}) + KernelSpec(KernelId::SqExp, {0});
    optz_opts.local_optz.max_evals = 1;
    const auto calc_start_err = [&](const arma::vec& init_vec, const arma::vec& hp_gamma_ref_vec) {
        optz_opts.hp_gamma.init_val_vec = init_vec;
        const MllOptzResult mll_optz_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);
        const HpVal start_hp_val = gpflash::detail::to_hp_val(
                mll_optz_result.hp_optz_layout(), arma::exp(mll_optz_result.optz_region.default_start_vec));
        return arma::abs(start_hp_val.hp_gamma_vec / hp_gamma_ref_vec - 1.0).max();
    };
    double err = calc_start_err({0.5}, {0.5, 1.5, 0.5, 0.5});
    err = std::max(err, calc_start_err({0.5, 0.5, 0.7, 0.9}, {0.5, 0.5, 0.7, 0.9}));
    optz_opts.x_scale_vec = {2.0, 0.5, 4.0};
    err = std::max(err, calc_start_err({0.5, 0.6, 0.7, 0.9}, {0.125, 0.15, 1.4, 0.45}));
    return report("the start with hp_gamma.init_val_vec", err < kTolStart, format_err(err).c_str());
}

// The fit ends at a stationary point no worse than its start, with every weight in its bounds.
bool test_fit(const std::string& label, const TrainingData& train_data, const OptzOptions& optz_opts) {
    const MllOptzResult mll_optz_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);
    const MllOptzObjective optz_objective(train_data, optz_opts, "test");
    const double start_val = optz_objective.calc_objective(mll_optz_result.optz_region.start_vec, nullptr);
    const double fit_val = optz_objective.calc_objective(mll_optz_result.multistart_result.best_ln_hp_vec(), nullptr);
    const arma::vec& hp_kern_weight_vec = mll_optz_result.hp_val_struct.hp_kern_weight_vec;
    const bool is_in_bounds = hp_kern_weight_vec.min() >= optz_opts.hp_kern_weight.lb_vec.min() * (1.0 - kTolStart)
            && hp_kern_weight_vec.max() <= optz_opts.hp_kern_weight.ub_vec.max() * (1.0 + kTolStart);
    const double rel_optimality = mll_optz_result.optimality / std::max(1.0, std::fabs(fit_val));
    const bool pass = is_in_bounds && fit_val <= start_val + kObjectiveSlack && rel_optimality < kRelOptimality;
    const std::string detail = "optimality " + format_err(rel_optimality);
    return report(("fit, " + label).c_str(), pass, detail.c_str());
}

// A fixed weight comes back as given, a bounded one is reported at its bound, and the report has a line for the
// weights only for a sum.
bool test_fixed_and_bounded_weights() {
    const TrainingData train_data = make_additive_train_data(25);
    OptzOptions optz_opts = make_additive_optz_opts();
    optz_opts.model_options.kernel_spec = optz_opts.model_options.kernel_spec + KernelSpec(KernelId::Matern32, {1});
    const double hp_kern_weight_fixed = 0.37;
    optz_opts.hp_kern_weight.fixed_val_vec = hp_kern_weight_fixed;
    optz_opts.hp_kern_weight.idx_fixed_vec = {1};
    // Input 0 carries most of the variance, so a lower bound far above 1 on the second term's weight holds it.
    optz_opts.hp_kern_weight.lb_vec = {50.0};
    optz_opts.hp_kern_weight.ub_vec = {100.0};
    const MllOptzResult sum_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);
    const gpflash::HpAtBound sum_at_bound = sum_result.calc_hp_at_bound_struct();
    const std::string sum_summary = gpflash::to_summary_string(sum_at_bound);
    const std::string kern_summary = gpflash::to_summary_string(
            gpflash::select_hp_with_max_mll(train_data, OptzOptions()).calc_hp_at_bound_struct());

    const bool is_fixed = sum_result.hp_val_struct.hp_kern_weight_vec(1) == hp_kern_weight_fixed;
    const bool is_flagged = sum_at_bound.hp_kern_weight_at_bound_vec.n_elem == 2
            && sum_at_bound.hp_kern_weight_at_bound_vec(0) == 1 && sum_at_bound.hp_kern_weight_at_bound_vec(1) == 0
            && sum_at_bound.has_any();
    const bool is_summary_right = sum_summary.find("hp_kern_weight") != std::string::npos
            && kern_summary.find("hp_kern_weight") == std::string::npos;
    return report("fixed and bounded weights", is_fixed && is_flagged && is_summary_right);
}

bool test_checks() {
    const TrainingData train_data = make_additive_train_data(12);
    const auto rejects_change = [&](const auto& change_options) {
        OptzOptions optz_opts = make_additive_optz_opts();
        change_options(optz_opts);
        return rejects([&] { gpflash::select_hp_with_max_mll(train_data, optz_opts); });
    };
    bool pass = rejects_change([](OptzOptions& optz_opts) { optz_opts.hp_kern_weight.lb_vec = {0.1, 0.1}; });
    pass &= rejects_change([](OptzOptions& optz_opts) { optz_opts.hp_kern_weight.ub_vec = {1e-4}; });
    pass &= rejects_change([](OptzOptions& optz_opts) { optz_opts.hp_kern_weight.fixed_val_vec = {0.0}; });
    pass &= rejects_change([](OptzOptions& optz_opts) { optz_opts.hp_kern_weight.fixed_val_vec = {1.0, 1.0}; });
    pass &= rejects_change([](OptzOptions& optz_opts) { optz_opts.hp_kern_weight.init_val_vec = 0.0; });
    pass &= rejects_change([](OptzOptions& optz_opts) { optz_opts.hp_gamma.lb_vec = {1e-3, 1e-3}; });
    pass &= rejects_change([](OptzOptions& optz_opts) {
        optz_opts.hp_val_init_struct.hp_gamma_vec = {1.0, 1.0, 1.0};
        optz_opts.hp_val_init_struct.hp_sig2_k = 1.0;
        optz_opts.hp_val_init_struct.hp_sig2_f_val = 0.1;  // and no weight
    });
    return report("option checks", pass);
}

// Optimizations at once against one after another: the same starts, and the same MLL at every end. Exact equality is
// not asked, as a BLAS may round differently on another number of threads.
bool test_ind_optz_at_once(const char* name, const TrainingData& train_data, OptzOptions optz_opts) {
    optz_opts.n_ind_optz = 5;
    const gpflash::MllOptzResult one_by_one = gpflash::select_hp_with_max_mll(train_data, optz_opts);
    optz_opts.n_ind_optz_at_once = 3;
    const gpflash::MllOptzResult at_once = gpflash::select_hp_with_max_mll(train_data, optz_opts);

    const bool same_start = arma::approx_equal(
            at_once.multistart_result.ln_hp_init_mat, one_by_one.multistart_result.ln_hp_init_mat, "absdiff", 0.0);
    const arma::uword i_row = static_cast<arma::uword>(gpflash::StartField::ObjectiveVal);
    const double worst_diff = arma::abs(
                                      at_once.multistart_result.start_field_mat.row(i_row)
                                      - one_by_one.multistart_result.start_field_mat.row(i_row))
                                      .max();
    const double mll_diff = std::abs(at_once.mll() - one_by_one.mll());
    std::printf("%s: same_start=%d mll_diff=%.1e worst_diff=%.1e\n", name, same_start, mll_diff, worst_diff);
    return report(name, same_start && mll_diff < 1e-5 && worst_diff < 1e-3);
}

}  // namespace

int main() {
    std::printf("== GpFlash fits of kernel sums ==\n\n");
    bool all_pass = true;
    for (const KernelSumCase& sum_case : gpflash_test::make_kernel_sum_cases())
        for (const DerCase& der_case : gpflash_test::make_der_cases(sum_case))
            all_pass &= test_objective_grad(sum_case, der_case);
    all_pass &= test_start();
    all_pass &= test_start_with_x_scale();
    all_pass &= test_start_with_init();

    OptzOptions optz_opts = make_additive_optz_opts();
    const TrainingData additive_train_data = make_additive_train_data(30);
    all_pass &= test_fit("a sum", additive_train_data, optz_opts);
    optz_opts.x_spread_method = gpflash::XSpreadMethod::StdDev;
    optz_opts.n_ind_optz = 3;
    all_pass &= test_fit("a sum with a spread and several starts", additive_train_data, optz_opts);
    all_pass &= test_ind_optz_at_once("a sum, several optimizations at once", additive_train_data, optz_opts);
    optz_opts.model_options.kernel_spec = gpflash::KernelId::Matern52;
    all_pass &= test_ind_optz_at_once("one kernel, several optimizations at once", additive_train_data, optz_opts);
    all_pass &= test_fixed_and_bounded_weights();
    all_pass &= test_checks();

    std::printf("\n%s\n", all_pass ? "ALL PASS" : "SOME FAILED");
    return all_pass ? 0 : 1;
}
