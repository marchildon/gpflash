// KmatNuggetGrad.hpp on its own. What this file asserts:
//
//   1) precon_scale_grad  calc_eta_precon_scale_grad_vec is zero for a unit-diagonal kernel, nonzero for Quadratic
//   2) eta_grad_vs_fd     calc_eta_term_hp_grad equals a finite difference of eta
//   3) undefined_diag_derivative_in_extras  a varying diagonal whose derivative a kernel does not define is refused
//
// Check 2 passes an MLL sensitivity of 1, so the driver's output is the bare derivative of eta. The bound is an
// arg max over rows, so it also asserts the winning row is unchanged at both perturbed points; a step that
// moved it would compare two different functions.
//
// Quadratic's varying diagonal is the one case where calc_eta_precon_scale_grad_vec's d(P)/d(gamma) term is nonzero,
// so it is what pins that term on both checks.
#include <armadillo>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <string>
#include <utility>

#include "GpFlashTestSupport.hpp"
#include "gpflash/assembly/KernelMatrix.hpp"
#include "gpflash/assembly/KmatNuggetGrad.hpp"
#include "gpflash/core/Errors.hpp"          // ErrorNotImplemented
#include "gpflash/inputs/HpVal.hpp"         // calc_hp_kern_extra_ptr
#include "gpflash/inputs/SymmetrySpec.hpp"  // SymmetrySpec, the no-symmetry argument
#include "gpflash/kernels/HpGradInputs.hpp"
#include "gpflash/kernels/KernelDispatch.hpp"  // kernel_by_id
#include "gpflash/kernels/inner_product/KernelInnerProduct.hpp"
#include "gpflash/kernels/radial/KernelRadial.hpp"
#include "gpflash/preconditioning/ConditionedCholesky.hpp"  // build_eta_terms, fill_eta_bound_data

using gpflash_test::harvest_active_row_kern_common_rdot;
using gpflash_test::kDetailLen;
using gpflash_test::kFdScaleFloor;
using gpflash_test::kFdStepKern;
using gpflash_test::kHpRhoUnused;
using gpflash_test::kRatQuadHpRho;
using gpflash_test::make_points;
using gpflash_test::report;

namespace {

// Looser than the support header's kTolFd: eta's bound rebuilds a full K per finite-difference point, so
// the difference carries assembly roundoff a closed-form kernel value does not.
constexpr double kTolFdEta = 1.0e-6;

bool test_eta_grad_vs_fd(const gpflash::kernel::KernelBase& kern_fun, const char* name, const double hp_rho) {
    const int n_dim = 3, n_train = 15;
    const arma::mat X_ndim_ntrain_mat = make_points(n_dim, n_train);
    arma::vec hp_gamma_vec(n_dim);
    arma::vec hp_kern_extra_vec(kern_fun.n_hp_kern_extra(n_dim));
    for (int i_dim = 0; i_dim < n_dim; ++i_dim) hp_gamma_vec(i_dim) = 0.8 + 0.3 * i_dim;
    if (!hp_kern_extra_vec.is_empty()) hp_kern_extra_vec(0) = hp_rho;
    const double cond_max = 1.0e4;

    // The eta data, and the buffer whose strict upper triangle holds C^(rdot), at a given hp_gamma.
    const auto build_at_hp = [&](const arma::vec& hp_gamma_at) {
        const double* hp_kern_extra_ptr = gpflash::detail::calc_hp_kern_extra_ptr(hp_kern_extra_vec);
        const arma::mat Ydot_nfeature_ntrain_mat = X_ndim_ntrain_mat.each_col() % hp_gamma_at;
        gpflash::detail::EtaTerms kmat_eta_terms;
        arma::mat kern_common_rdot_mat_upper = gpflash::detail::calc_kmat_lower(
                kern_fun, Ydot_nfeature_ntrain_mat, hp_kern_extra_ptr, /*store_hp_grad_factors=*/true);
        kmat_eta_terms = gpflash::detail::build_eta_terms(
                kern_fun.is_kern_diag_unity(),
                kern_common_rdot_mat_upper,
                cond_max,
                gpflash::EigMaxUbMethod::Gershgorin,
                /*eig_max_ub_margin=*/0.0,
                /*want_active_row=*/true);

        return std::make_pair(std::move(kmat_eta_terms), std::move(kern_common_rdot_mat_upper));
    };

    const auto base_case = build_at_hp(hp_gamma_vec);
    const gpflash::detail::EtaTerms& kmat_eta_terms = base_case.first;
    const int idx_K_corr_max_abs_row_sum = kmat_eta_terms.idx_M_precon_max_abs_row_sum;

    // The active row's c^(rdot) values, gathered out of the buffer the way the MLL gradient loop gathers them.
    const arma::vec active_row_kern_common_rdot_vec =
            harvest_active_row_kern_common_rdot(base_case.second, idx_K_corr_max_abs_row_sum);

    const auto hp_grad_inputs = gpflash::kernel::make_hp_grad_inputs(
            X_ndim_ntrain_mat,
            X_ndim_ntrain_mat,
            hp_gamma_vec,
            hp_kern_extra_vec,
            gpflash::detail::make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/false));
    const arma::vec d_eta_d_hp_gamma_vec = gpflash::detail::calc_eta_term_hp_grad(
                                                   kern_fun,
                                                   hp_grad_inputs,
                                                   kmat_eta_terms,
                                                   kern_fun.calc_d_kern_diag_d_hp_gamma_mat(hp_grad_inputs),
                                                   /*d_kern_diag_d_hp_kern_extra_nrow_nextra_mat=*/arma::mat{},
                                                   active_row_kern_common_rdot_vec,
                                                   /*trace_psi_w=*/1.0,
                                                   gpflash::SymmetrySpec{},
                                                   arma::vec{})
                                                   .d_mll_d_hp_gamma_vec;

    double worst = 0.0;
    bool row_stable = true;
    for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
        arma::vec hp_gamma_plus_vec = hp_gamma_vec, hp_gamma_minus_vec = hp_gamma_vec;
        hp_gamma_plus_vec(i_dim) += kFdStepKern;
        hp_gamma_minus_vec(i_dim) -= kFdStepKern;
        const auto case_plus = build_at_hp(hp_gamma_plus_vec);
        const auto case_minus = build_at_hp(hp_gamma_minus_vec);
        if (case_plus.first.idx_M_precon_max_abs_row_sum != idx_K_corr_max_abs_row_sum
            || case_minus.first.idx_M_precon_max_abs_row_sum != idx_K_corr_max_abs_row_sum) {
            row_stable = false;  // the arg max moved; the derivative is not defined across the fd_step
            continue;
        }
        const double d_bound =
                (case_plus.first.eig_max_ub_M_precon - case_minus.first.eig_max_ub_M_precon) / (2.0 * kFdStepKern);
        const double grad_fd = d_bound / (cond_max - 1.0);
        worst = std::max(
                worst, std::fabs(d_eta_d_hp_gamma_vec(i_dim) - grad_fd) / std::max(std::fabs(grad_fd), kFdScaleFloor));
    }
    char detail[kDetailLen];
    std::snprintf(detail, sizeof(detail), "worst rel %.2e  active row stable %d", worst, static_cast<int>(row_stable));

    return report(name, row_stable && worst < kTolFdEta, detail);
}

// Asserts calc_eta_precon_scale_grad_vec returns zero for a unit-diagonal kernel and something nonzero for a
// varying-diagonal one.
bool test_precon_scale_grad(
        const gpflash::kernel::KernelBase& kern_fun, const char* name, const bool expect_contribution) {
    const int n_dim = 3, n_train = 12;
    const arma::mat X_ndim_ntrain_mat = make_points(n_dim, n_train);
    arma::vec hp_gamma_vec(n_dim);
    arma::vec hp_kern_extra_vec(kern_fun.n_hp_kern_extra(n_dim));
    for (int i_dim = 0; i_dim < n_dim; ++i_dim) hp_gamma_vec(i_dim) = 0.9 + 0.2 * i_dim;
    if (!hp_kern_extra_vec.is_empty()) hp_kern_extra_vec(0) = kRatQuadHpRho;

    const arma::mat Ydot_nfeature_ntrain_mat = X_ndim_ntrain_mat.each_col() % hp_gamma_vec;
    arma::mat K_mat = gpflash::detail::calc_kmat_lower(
            kern_fun,
            Ydot_nfeature_ntrain_mat,
            gpflash::detail::calc_hp_kern_extra_ptr(hp_kern_extra_vec),
            /*store_hp_grad_factors=*/true);
    const gpflash::detail::EtaTerms kmat_eta_terms = gpflash::detail::build_eta_terms(
            kern_fun.is_kern_diag_unity(),
            K_mat,
            /*cond_max=*/1.0e4,
            gpflash::EigMaxUbMethod::Gershgorin,
            /*eig_max_ub_margin=*/0.0,
            /*want_active_row=*/true);

    const auto hp_grad_inputs = gpflash::kernel::make_hp_grad_inputs(
            X_ndim_ntrain_mat,
            X_ndim_ntrain_mat,
            hp_gamma_vec,
            hp_kern_extra_vec,
            gpflash::detail::make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/false));

    const arma::vec precon_scale_grad_vec = gpflash::detail::calc_eta_precon_scale_grad_vec(
            kern_fun.calc_d_kern_diag_d_hp_gamma_mat(hp_grad_inputs), kmat_eta_terms, n_dim);
    const bool precon_scale_contributed = arma::any(precon_scale_grad_vec != 0.0);

    // Still n_dim long on the zero path, so a caller can add it unconditionally.
    const bool shapes_ok = precon_scale_grad_vec.n_elem == static_cast<arma::uword>(n_dim);

    const bool pass = shapes_ok && precon_scale_contributed == expect_contribution;
    char detail[kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "precon_scale=%d expected=%d",
            static_cast<int>(precon_scale_contributed),
            static_cast<int>(expect_contribution));

    return report(name, pass, detail);
}

// A kernel whose diagonal varies and that has an extra, but does not define the diagonal's derivative in it.
class VaryingDiagWithExtra final : public gpflash::kernel::KernelInnerProduct {
   public:
    const char* kernel_name() const override { return "varying_diag_with_extra"; }
    gpflash::kernel::KernelId kernel_id() const override { return gpflash::kernel::KernelId::Linear; }
    bool is_kern_diag_unity() const override { return false; }
    int n_hp_kern_extra(const int /*n_dim_input*/) const override { return 1; }
    void calc_kern_val_inplace(double*, const std::ptrdiff_t, const double*) const override {}
    void calc_kern_val_and_common_rdot_inplace(double*, const std::ptrdiff_t, const double*, double*) const override {}
    double calc_kern_diag_val(const double xdot_sq_norm, const double*) const override { return xdot_sq_norm; }
    arma::vec calc_kern_diag_val_vec(const arma::vec& xdot_sq_norm_vec, const double*) const override {
        return xdot_sq_norm_vec;
    }
};

// Test 3: an undefined derivative of a varying diagonal is refused rather than read as zero, and one of a constant
// diagonal is empty.
bool test_undefined_diag_derivative_in_extras(const char* name) {
    const arma::mat X_ndim_ntrain_mat = make_points(2, 3);
    const auto hp_grad_inputs = gpflash::kernel::make_hp_grad_inputs(
            X_ndim_ntrain_mat,
            X_ndim_ntrain_mat,
            /*hp_gamma_vec=*/arma::ones<arma::vec>(2),
            /*hp_kern_extra_vec=*/arma::vec{kRatQuadHpRho},
            gpflash::detail::make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/false));

    bool is_refused = false;
    try {
        VaryingDiagWithExtra().calc_d_kern_diag_d_hp_kern_extra_mat(hp_grad_inputs);
    } catch (const gpflash::ErrorNotImplemented&) {
        is_refused = true;
    }
    const bool is_empty_for_constant_diag = gpflash::kernel::kernel_by_id(gpflash::kernel::KernelId::RatQuad)
                                                    .calc_d_kern_diag_d_hp_kern_extra_mat(hp_grad_inputs)
                                                    .is_empty();
    return report(name, is_refused && is_empty_for_constant_diag);
}

}  // namespace

int main() {
    std::printf("== GpFlash kernel matrix nugget gradient ==\n");
    bool ok = true;
    ok &= test_undefined_diag_derivative_in_extras("undefined_diag_derivative_in_extras");
    ok &= test_precon_scale_grad(
            gpflash::kernel::kernel_by_id(gpflash::kernel::KernelId::SqExp),
            "precon_scale_grad/SqExp",
            /*expect_contribution=*/false);
    ok &= test_precon_scale_grad(
            gpflash::kernel::kernel_by_id(gpflash::kernel::KernelId::Quadratic),
            "precon_scale_grad/Quadratic",
            /*expect_contribution=*/true);
    ok &= test_eta_grad_vs_fd(
            gpflash::kernel::kernel_by_id(gpflash::kernel::KernelId::SqExp), "eta_grad_vs_fd/SqExp", kHpRhoUnused);
    ok &= test_eta_grad_vs_fd(
            gpflash::kernel::kernel_by_id(gpflash::kernel::KernelId::Matern52),
            "eta_grad_vs_fd/Matern52",
            kHpRhoUnused);
    ok &= test_eta_grad_vs_fd(
            gpflash::kernel::kernel_by_id(gpflash::kernel::KernelId::Matern32),
            "eta_grad_vs_fd/Matern32",
            kHpRhoUnused);
    ok &= test_eta_grad_vs_fd(
            gpflash::kernel::kernel_by_id(gpflash::kernel::KernelId::RatQuad), "eta_grad_vs_fd/RatQuad", kRatQuadHpRho);
    ok &= test_eta_grad_vs_fd(
            gpflash::kernel::kernel_by_id(gpflash::kernel::KernelId::Quadratic),
            "eta_grad_vs_fd/Quadratic",
            kHpRhoUnused);
    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");

    return ok ? 0 : 1;
}
