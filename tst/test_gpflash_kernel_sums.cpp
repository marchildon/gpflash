// The matrix, the MLL and its gradient for sums of products of kernels on subsets of the inputs: gradient-free and
// gradient-enhanced with every derivative or some of them, with and without symmetry.
#include <cstdio>
#include <string>
#include <vector>

#include "GpFlashKernelSumTestSupport.hpp"
#include "gpflash/assembly/SumKernelMatrix.hpp"
#include "gpflash/inputs/TrainingData.hpp"
#include "gpflash/kernels/ModelKernel.hpp"
#include "gpflash/training/EvalMll.hpp"

using gpflash::HpVal;
using gpflash::KernelSpec;
using gpflash::KernMatRowLayout;
using gpflash::MllResult;
using gpflash::ModelOptions;
using gpflash::TrainingData;
using gpflash_test::DerCase;
using gpflash_test::KernelId;
using gpflash_test::KernelSumCase;
using gpflash_test::kKernSumNdim;
using gpflash_test::kKernSumNtrain;
using gpflash_test::make_der_cases;
using gpflash_test::make_kernel_sum_train_data;
using gpflash_test::make_kernel_sum_train_points_mat;
using gpflash_test::rejects;
using gpflash_test::report;
using gpflash_test::SymmetryCase;

namespace {

// The derivative entries of K are differences of differences.
constexpr double kTolFdKmat = 2e-6;
// Smaller than kFdStepGrad: the mirrored pairs are far apart, and a periodic factor's value then moves fast with its
// hp_gamma.
constexpr double kFdStepSumGrad = 2e-4;
constexpr double kTolFdSumGrad = 1e-7;
// The same model by two paths, which Sigma's condition number amplifies the rounding of.
constexpr double kTolSameTermTwice = 1e-10;
constexpr double kTolThreads = 1e-12;

// ── The matrix ──────────────────────────────────────────────────────────────

// The reference entry of K: the kernel's value, or its derivative in x_i, x_j or both by finite differences.
// i_der or j_der is -1 for a value.
template <class KernVal>
double calc_kmat_entry_ref(
        KernVal&& kern_val, const arma::vec& x_i_vec, const arma::vec& x_j_vec, const int i_der, const int j_der) {
    const double step = 2e-3;
    const auto val_at_x_j = [&](const arma::vec& x_vec) {
        if (j_der < 0) return kern_val(x_vec, x_j_vec);
        return gpflash_test::calc_fd4_derivative(x_j_vec(j_der), step, [&](const double coord) {
            arma::vec y_vec = x_j_vec;
            y_vec(j_der) = coord;
            return kern_val(x_vec, y_vec);
        });
    };
    if (i_der < 0) return val_at_x_j(x_i_vec);
    return gpflash_test::calc_fd4_derivative(x_i_vec(i_der), step, [&](const double coord) {
        arma::vec x_vec = x_i_vec;
        x_vec(i_der) = coord;
        return val_at_x_j(x_vec);
    });
}

bool test_kmat(const KernelSumCase& sum_case, const SymmetryCase& symmetry_case, const DerCase& der_case) {
    const gpflash::kernel::KernelSumOfProducts kern_sum(sum_case.kernel_spec, kKernSumNdim);
    const KernMatRowLayout layout =
            gpflash::detail::make_kern_mat_row_layout(make_kernel_sum_train_data(der_case, /*sig2_f_val=*/0.0));
    arma::mat X_ndim_ntrain_mat = make_kernel_sum_train_points_mat();
    if (layout.idx_point_given_ptr) X_ndim_ntrain_mat = arma::mat(X_ndim_ntrain_mat.cols(*layout.idx_point_given_ptr));
    const HpVal& hp_val_struct = sum_case.hp_val_struct;
    const arma::mat Ydot_mat = kern_sum.calc_scaled_feature_points_mat(
            X_ndim_ntrain_mat,
            arma::zeros<arma::vec>(kKernSumNdim),
            hp_val_struct.hp_gamma_vec,
            hp_val_struct.hp_kern_extra_vec);
    const gpflash::kernel::BoundSumOfProducts bound = gpflash::kernel::bind_sum_of_products(
            kern_sum, Ydot_mat, hp_val_struct, symmetry_case.symmetry_spec, layout);
    arma::mat K_mat_lower;
    gpflash::detail::SumTermValues term_vals;
    const arma::vec unmirrored_diag_vec = gpflash::detail::fill_sum_kmat_lower_tri(bound, K_mat_lower, &term_vals);

    const auto kern_val = [&](const arma::vec& x_vec, const arma::vec& y_vec) {
        return gpflash_test::calc_model_kern_sum_ref(sum_case, symmetry_case.symmetry_spec, x_vec, y_vec);
    };
    double val_err = 0.0, der_err = 0.0;
    for (int i_col = 0; i_col < layout.n_row(); ++i_col)
        for (int i_row = i_col; i_row < layout.n_row(); ++i_row) {
            const int i_point = layout.idx_point(i_row), j_point = layout.idx_point(i_col);
            const int i_der = gpflash_test::calc_idx_dim_of_row(layout, i_row);
            const int j_der = gpflash_test::calc_idx_dim_of_row(layout, i_col);
            const double entry_ref = calc_kmat_entry_ref(
                    kern_val, X_ndim_ntrain_mat.col(i_point), X_ndim_ntrain_mat.col(j_point), i_der, j_der);
            const double err = std::fabs(K_mat_lower(i_row, i_col) - entry_ref);
            double& max_err = (i_der < 0 && j_der < 0) ? val_err : der_err;
            max_err = std::max(max_err, err);
        }
    const std::string label = sum_case.label + ", " + symmetry_case.label + ", " + der_case.label;
    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "values %.1e, derivatives %.1e", val_err, der_err);
    const bool pass = val_err <= gpflash_test::kTolExact && der_err <= kTolFdKmat;
    return report((label + ": K").c_str(), pass, detail);
}

// ── The MLL and its gradient ────────────────────────────────────────────────

ModelOptions make_model_opts(const KernelSumCase& sum_case, const SymmetryCase& symmetry_case) {
    ModelOptions model_opts;
    model_opts.kernel_spec = sum_case.kernel_spec;
    model_opts.symmetry_spec = symmetry_case.symmetry_spec;
    model_opts.has_mean_model_constant = !symmetry_case.symmetry_spec.is_odd_symmetry();
    // Low enough that the nugget and its gradient are far above the difference's error.
    model_opts.cond_max = gpflash_test::kCondMaxFd;
    return model_opts;
}

arma::vec stack_hp_vec(const HpVal& hp_val_struct) {
    return arma::join_cols(
            hp_val_struct.hp_gamma_vec, hp_val_struct.hp_kern_extra_vec, hp_val_struct.hp_kern_weight_vec);
}

HpVal unstack_hp_vec(const arma::vec& hp_vec, const HpVal& like) {
    HpVal hp_val_struct = like;
    const arma::uword n_gamma = like.hp_gamma_vec.n_elem, n_extra = like.hp_kern_extra_vec.n_elem;
    hp_val_struct.hp_gamma_vec = hp_vec.head(n_gamma);
    if (n_extra > 0) hp_val_struct.hp_kern_extra_vec = hp_vec.subvec(n_gamma, n_gamma + n_extra - 1);
    hp_val_struct.hp_kern_weight_vec = hp_vec.tail(like.hp_kern_weight_vec.n_elem);
    return hp_val_struct;
}

bool test_mll_grad(
        const KernelSumCase& sum_case,
        const SymmetryCase& symmetry_case,
        const DerCase& der_case,
        const double sig2_f_val,
        const gpflash::EigMaxUbMethod eig_max_ub_method) {
    const TrainingData train_data = make_kernel_sum_train_data(der_case, sig2_f_val);
    ModelOptions model_opts = make_model_opts(sum_case, symmetry_case);
    model_opts.kmat_eig_max_ub_method = eig_max_ub_method;
    HpVal hp_val_struct = sum_case.hp_val_struct;
    hp_val_struct.hp_sig2_k = 1.3;

    const MllResult mll_result = gpflash::eval_mll(train_data, hp_val_struct, model_opts, /*return_mll_grad=*/true);
    const gpflash::MllHpGrad& grad = mll_result.mll_hp_grad_struct;
    const arma::vec grad_vec =
            arma::join_cols(grad.d_mll_d_hp_gamma_vec, grad.d_mll_d_hp_kern_extra_vec, grad.d_mll_d_hp_kern_weight_vec);
    const arma::vec grad_fd_vec =
            gpflash_test::calc_fd4_grad_vec(stack_hp_vec(hp_val_struct), kFdStepSumGrad, [&](const arma::vec& hp_vec) {
                return gpflash::eval_mll(train_data, unstack_hp_vec(hp_vec, hp_val_struct), model_opts).mll;
            });
    const double err = gpflash_test::rel_err(grad_vec, grad_fd_vec);
    const std::string label = sum_case.label + ", " + symmetry_case.label + ", " + der_case.label
            + (sig2_f_val > 0.0 ? ", noise" : ", no noise")
            + (eig_max_ub_method == gpflash::EigMaxUbMethod::Trace ? ", trace" : "");
    return report((label + ": MLL gradient").c_str(), err <= kTolFdSumGrad, gpflash_test::format_err(err).c_str());
}

// ── Against one kernel ──────────────────────────────────────────────────────
// w_1 A + w_2 A is A for any weights. The MLL is then A's, each term has its share of A's derivatives, and the weight
// has none. This is an exact check of every path against the one-kernel code.
bool test_same_term_twice(
        const KernelId kernel_id, const SymmetryCase& symmetry_case, const DerCase& der_case, const double sig2_f_val) {
    const int n_extra = gpflash::kernel::kernel_by_id(kernel_id).n_hp_kern_extra(kKernSumNdim);
    const TrainingData train_data = make_kernel_sum_train_data(der_case, sig2_f_val);
    HpVal hp_val_one_struct;
    hp_val_one_struct.hp_gamma_vec = {0.3, 0.2, 0.4};
    hp_val_one_struct.hp_kern_extra_vec = arma::vec(n_extra, arma::fill::value(1.3));
    hp_val_one_struct.hp_sig2_k = 1.3;
    HpVal hp_val_sum_struct = hp_val_one_struct;
    hp_val_sum_struct.hp_gamma_vec = arma::repmat(hp_val_one_struct.hp_gamma_vec, 2, 1);
    hp_val_sum_struct.hp_kern_extra_vec = arma::repmat(hp_val_one_struct.hp_kern_extra_vec, 2, 1);
    hp_val_sum_struct.hp_kern_weight_vec = {0.6};

    ModelOptions model_one_opts;
    model_one_opts.kernel_spec = kernel_id;
    model_one_opts.cond_max = gpflash_test::kCondMaxFd;
    model_one_opts.symmetry_spec = symmetry_case.symmetry_spec;
    model_one_opts.has_mean_model_constant = !symmetry_case.symmetry_spec.is_odd_symmetry();
    ModelOptions model_sum_opts = model_one_opts;
    model_sum_opts.kernel_spec = KernelSpec(kernel_id) + KernelSpec(kernel_id);

    const MllResult one = gpflash::eval_mll(train_data, hp_val_one_struct, model_one_opts, /*return_mll_grad=*/true);
    const MllResult sum = gpflash::eval_mll(train_data, hp_val_sum_struct, model_sum_opts, /*return_mll_grad=*/true);
    const gpflash::MllHpGrad& grad_one = one.mll_hp_grad_struct;
    const gpflash::MllHpGrad& grad_sum = sum.mll_hp_grad_struct;
    const arma::vec grad_one_vec = arma::join_cols(grad_one.d_mll_d_hp_gamma_vec, grad_one.d_mll_d_hp_kern_extra_vec);
    const auto select_term = [&](const int i_term) {
        const arma::uvec idx_gamma_vec = arma::regspace<arma::uvec>(0, 2) + 3 * i_term;
        arma::vec grad_term_vec = grad_sum.d_mll_d_hp_gamma_vec.elem(idx_gamma_vec);
        if (n_extra > 0) {
            const int idx_extra = i_term * n_extra;
            grad_term_vec = arma::join_cols(
                    grad_term_vec, grad_sum.d_mll_d_hp_kern_extra_vec.subvec(idx_extra, idx_extra + n_extra - 1));
        }
        return grad_term_vec;
    };
    const double mll_err = std::fabs(sum.mll - one.mll) / std::fabs(one.mll);
    const double grad_err = std::max(
            gpflash_test::rel_err(select_term(0) * 1.6, grad_one_vec),
            gpflash_test::rel_err(select_term(1) * (1.6 / 0.6), grad_one_vec));
    const double weight_err = std::fabs(grad_sum.d_mll_d_hp_kern_weight_vec(0)) / arma::abs(grad_one_vec).max();
    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "MLL %.1e, gradient %.1e, weight %.1e", mll_err, grad_err, weight_err);
    const std::string label = std::string(gpflash::kernel::to_kernel_name(kernel_id)) + " twice, " + symmetry_case.label
            + ", " + der_case.label + (sig2_f_val > 0.0 ? ", noise" : ", no noise");
    return report(label.c_str(), std::max({mll_err, grad_err, weight_err}) <= kTolSameTermTwice, detail);
}

// ── Threads, and the kernel that the options make ───────────────────────────
bool test_thread_count() {
    const KernelSumCase sum_case = gpflash_test::make_matern_plus_product_case();
    std::mt19937_64 rng(3);
    const int n_train = gpflash_test::kNtrainAboveOmpThresholds;
    const TrainingData train_data = gpflash_test::make_train_data(
            gpflash_test::draw_uniform_mat(rng, kKernSumNdim, n_train, -1.0, 1.0),
            gpflash_test::draw_normal_vec(rng, n_train),
            0.1);
    HpVal hp_val_struct = sum_case.hp_val_struct;
    hp_val_struct.hp_sig2_k = 1.0;
    ModelOptions model_opts;
    model_opts.kernel_spec = sum_case.kernel_spec;
    const auto calc_grad_vec = [&](const int n_thread) {
        const gpflash_test::ThreadCountScope thread_count_scope(n_thread);
        const MllResult mll_result = gpflash::eval_mll(train_data, hp_val_struct, model_opts, /*return_mll_grad=*/true);
        const gpflash::MllHpGrad& grad = mll_result.mll_hp_grad_struct;
        return arma::vec(arma::join_cols(
                grad.d_mll_d_hp_gamma_vec, grad.d_mll_d_hp_kern_extra_vec, grad.d_mll_d_hp_kern_weight_vec));
    };
    const double err = gpflash_test::rel_err(calc_grad_vec(4), calc_grad_vec(1));
    return report("one thread and four agree", err <= kTolThreads, gpflash_test::format_err(err).c_str());
}

bool test_model_kernel() {
    ModelOptions model_opts;
    bool pass =
            report("a KernelId: its kernel",
                   gpflash::kernel::make_model_kernel(model_opts.kernel_spec, kKernSumNdim).get()
                           == &gpflash::kernel::kernel_by_id(KernelId::Matern52));
    model_opts.kernel_spec = KernelSpec(KernelId::RatQuad, {0, 1, 2});
    pass &=
            report("one factor that names every input: its kernel",
                   gpflash::kernel::make_model_kernel(model_opts.kernel_spec, kKernSumNdim).get()
                           == &gpflash::kernel::kernel_by_id(KernelId::RatQuad));
    model_opts.kernel_spec = KernelSpec(KernelId::RatQuad, {0, 1});
    pass &= report(
            "one factor on some inputs: a sum of products",
            gpflash::kernel::make_model_kernel(model_opts.kernel_spec, kKernSumNdim)->sum_of_products() != nullptr);
    return pass;
}

bool test_refusals() {
    const TrainingData train_data = make_kernel_sum_train_data({"values", 0, 0}, 0.1);
    const TrainingData train_data_w_der =
            make_kernel_sum_train_data({"every derivative", kKernSumNtrain, kKernSumNdim}, 0.1);
    HpVal hp_val_struct;
    hp_val_struct.hp_gamma_vec = {0.5, 0.7};
    hp_val_struct.hp_sig2_k = 1.0;
    ModelOptions model_opts;
    model_opts.kernel_spec = KernelSpec(KernelId::SqExp, {0, 1});
    bool pass = report(
            "an input that nothing reads", rejects([&] { gpflash::eval_mll(train_data, hp_val_struct, model_opts); }));
    model_opts.mean_model_degree_vec = {0, 0, 1};
    pass &=
            report("an input that the mean model reads is accepted",
                   gpflash_test::accepts([&] { gpflash::eval_mll(train_data, hp_val_struct, model_opts); }));
    pass &=
            report("derivatives in an input that the kernel does not read",
                   rejects([&] { gpflash::eval_mll(train_data_w_der, hp_val_struct, model_opts); }));

    HpVal hp_val_sum_struct;
    hp_val_sum_struct.hp_gamma_vec = {0.5, 0.7, 0.6};
    hp_val_sum_struct.hp_sig2_k = 1.0;
    ModelOptions model_sum_opts;
    model_sum_opts.kernel_spec = KernelSpec(KernelId::SqExp, {0}) + KernelSpec(KernelId::SqExp, {1, 2});
    pass &=
            report("a weight that is missing",
                   rejects([&] { gpflash::eval_mll(train_data, hp_val_sum_struct, model_sum_opts); }));
    hp_val_sum_struct.hp_kern_weight_vec = {1.0};
    model_sum_opts.symmetry_spec.mirror_sign_vec = {-1.0, 1.0, 1.0};
    pass &=
            report("a term that an even mirror does not change is accepted",
                   gpflash_test::accepts([&] { gpflash::eval_mll(train_data, hp_val_sum_struct, model_sum_opts); }));
    model_sum_opts.symmetry_spec.is_even_symmetry = false;
    model_sum_opts.has_mean_model_constant = false;
    pass &=
            report("a term that an odd mirror cancels",
                   rejects([&] { gpflash::eval_mll(train_data, hp_val_sum_struct, model_sum_opts); }));
    return pass;
}

}  // namespace

int main() {
    bool pass = test_model_kernel();
    pass &= test_refusals();
    pass &= test_thread_count();
    for (const KernelId kernel_id :
         {KernelId::SqExp, KernelId::Matern52, KernelId::Matern32, KernelId::RatQuad, KernelId::Periodic})
        for (const SymmetryCase& symmetry_case : gpflash_test::make_kernel_sum_symmetry_cases()) {
            KernelSumCase sum_case;
            sum_case.is_f_grad_capable = gpflash::kernel::kernel_by_id(kernel_id).is_f_grad_capable();
            for (const DerCase& der_case : make_der_cases(sum_case))
                for (const double sig2_f_val : {0.0, 0.02})
                    pass &= test_same_term_twice(kernel_id, symmetry_case, der_case, sig2_f_val);
        }
    for (const KernelSumCase& sum_case : gpflash_test::make_kernel_sum_cases())
        for (const SymmetryCase& symmetry_case : gpflash_test::make_kernel_sum_symmetry_cases()) {
            if (symmetry_case.symmetry_spec.is_on() && !sum_case.is_stationary) continue;
            for (const DerCase& der_case : make_der_cases(sum_case)) {
                pass &= test_kmat(sum_case, symmetry_case, der_case);
                using gpflash::EigMaxUbMethod;
                pass &= test_mll_grad(sum_case, symmetry_case, der_case, 0.0, EigMaxUbMethod::Gershgorin);
                pass &= test_mll_grad(sum_case, symmetry_case, der_case, 0.02, EigMaxUbMethod::Gershgorin);
                pass &= test_mll_grad(sum_case, symmetry_case, der_case, 0.02, EigMaxUbMethod::Trace);
            }
        }
    return pass ? 0 : 1;
}
