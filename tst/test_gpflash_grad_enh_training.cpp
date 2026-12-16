// The MLL and MLL gradient of a gradient-enhanced (GE) model through the public entry point, against a dense evaluation
// written from the model's definition, Sigma = hp_sig2_k (K + V / hp_sig2_k + eta W), W = diag(K) + V / hp_sig2_k,
// and against finite differences of the MLL.
// Each behavior in its own function:
//
//    1) dense_mll             every noise case, mean model and nugget bound, for both kernels
//    2) preconditioned_k      K_corr has an exactly unit diagonal, its scales are 1 and root(diag scale) gamma_d, and
//                             the value rows' entries are the gradient-free K's, and the squared norms are the points'
//    3) parallel_paths        the fill and an MLL above the threshold, against the dense form at 1 and 4 threads, the
//                             gradient sweep identical to the last bit at both, and eval_mll's gradient equal to
//                             rounding
//    4) mll_grad_vs_fd        every hyperparameter's derivative against fourth-order differences, for both bounds, with
//                             a value row and a gradient row active, one point, and two points at the same place
//    5) noise_in_precon       with noise, K_corr keeps a unit diagonal and the bound on its condition number holds at
//                             small gamma, and the MLL is the dense model's at a cond_max that makes eta matter
//    6) unsupported_inputs    each is refused with the right error
//
// Every case is a few points, except the one that must reach the parallel fill.
#include <algorithm>
#include <armadillo>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "GpFlashGradEnhTestSupport.hpp"
#include "GpFlashTestSupport.hpp"
#include "gpflash/assembly/KernelAssembly.hpp"         // build_kern_assembly
#include "gpflash/assembly/KernelMatrix.hpp"           // fill_kmat_with_f_grad_lower_tri
#include "gpflash/core/Errors.hpp"                     // ErrorInvalidInput, ErrorNotImplemented
#include "gpflash/inputs/KernelId.hpp"                 // KernelId
#include "gpflash/optimization/HpOptimizer.hpp"        // select_hp_with_max_mll
#include "gpflash/posterior_build/PosteriorBuild.hpp"  // make_posterior
#include "gpflash/training/EvalMllDispatch.hpp"        // eval_mll

using gpflash::EigMaxUbMethod;
using gpflash::kernel::KernelBase;
using gpflash::kernel::KernelId;
using gpflash_test::build_f_data_vec;
using gpflash_test::build_K_mat;
using gpflash_test::calc_fd4_derivative;
using gpflash_test::calc_max_abs_diff;
using gpflash_test::calc_max_err;
using gpflash_test::calc_rel_diff;
using gpflash_test::KernelCase;
using gpflash_test::make_gamma_vec;
using gpflash_test::make_matern_case;
using gpflash_test::make_points;
using gpflash_test::make_sq_exp_case;
using gpflash_test::rejects;
using gpflash_test::report;
using gpflash_test::throws_not_implemented;

namespace {

constexpr double kTolMll = 1e-10;  // the library and the dense form differ in their order of operations
// hp_beta_vec and the closed-form hp_sig2_k follow Sigma^-1 r, which amplifies rounding by cond(Sigma), so the dense
// form is compared at this cond_max.
constexpr double kTolSolve = 1e-9;
constexpr double kCondMaxDense = 1e5;
constexpr double kCondMax = 1e10;
// Small enough that eta moves the MLL far above the difference's rounding, or its term would pass whatever its value.
constexpr double kCondMaxLargeEta = 1e3;

// The noise a case asks for. A negative request reads its estimate from HpVal, and sig2_f_val_vec is per point.
struct NoiseCase {
    const char* label;
    double sig2_f_val;
    double sig2_f_grad;
    double hp_sig2_f_val;
    double hp_sig2_f_grad;
    bool has_per_point_noise;
};

// The noise variances in force on each row, the diagonal of V, written out row by row.
arma::vec build_noise_var_ref_vec(const NoiseCase& noise_case, const int n_dim, const int n_train) {
    const int n_row_per_point = n_dim + 1;
    const double sig2_val = noise_case.sig2_f_val < 0.0 ? noise_case.hp_sig2_f_val : noise_case.sig2_f_val;
    const double sig2_grad = noise_case.sig2_f_grad < 0.0 ? noise_case.hp_sig2_f_grad : noise_case.sig2_f_grad;
    arma::vec noise_var_ref_vec(n_train * n_row_per_point);
    for (int i_train = 0; i_train < n_train; ++i_train) {
        noise_var_ref_vec(i_train * n_row_per_point) = noise_case.has_per_point_noise ? 0.01 * (i_train + 1) : sig2_val;
        for (int i_dim = 0; i_dim < n_dim; ++i_dim)
            noise_var_ref_vec(i_train * n_row_per_point + 1 + i_dim) = sig2_grad;
    }
    return noise_var_ref_vec;
}

// The mean model basis at the value rows, with each column's derivative at the gradient rows.
arma::mat build_basis_ref_mat(
        const arma::mat& X_ndim_ntrain_mat, const bool has_constant, const arma::uvec& degree_vec) {
    const arma::uword n_dim = X_ndim_ntrain_mat.n_rows;
    const arma::uword n_train = X_ndim_ntrain_mat.n_cols;
    const arma::uword n_row_per_point = n_dim + 1;
    const arma::mat Basis_ntrain_nbasis_mat =
            gpflash_test::build_mean_model_basis_ref_mat(X_ndim_ntrain_mat, has_constant, degree_vec);
    arma::mat Basis_ref_mat(n_train * n_row_per_point, Basis_ntrain_nbasis_mat.n_cols, arma::fill::zeros);
    for (arma::uword i_basis = 0; i_basis < Basis_ref_mat.n_cols; ++i_basis)
        for (arma::uword i_train = 0; i_train < n_train; ++i_train)
            Basis_ref_mat(i_train * n_row_per_point, i_basis) = Basis_ntrain_nbasis_mat(i_train, i_basis);

    arma::uword i_basis = has_constant ? 1 : 0;
    for (arma::uword i_dim = 0; i_dim < n_dim; ++i_dim) {
        const int degree = static_cast<int>(degree_vec(i_dim));
        if (degree == 0) continue;
        for (arma::uword i_train = 0; i_train < n_train; ++i_train)
            Basis_ref_mat(i_train * n_row_per_point + 1 + i_dim, i_basis) =
                    degree * std::pow(X_ndim_ntrain_mat(i_dim, i_train), degree - 1);
        ++i_basis;
    }
    return Basis_ref_mat;
}

struct MllRef {
    double mll;
    double eta;
    double hp_sig2_k;  // the closed form's where there is no noise, otherwise the argument
    arma::vec hp_beta_vec;
};

// The MLL from the dense matrices. With no noise hp_sig2_k is solved, r^T (K + eta W)^-1 r / n_row, as the library
// does.
MllRef calc_mll_ref(
        const KernelCase& kernel_case,
        const arma::mat& X_ndim_ntrain_mat,
        const arma::vec& f_data_train_vec,
        const arma::vec& hp_gamma_vec,
        const double hp_sig2_k,
        const arma::vec& noise_var_ref_vec,
        const arma::mat& Basis_ref_mat,
        const EigMaxUbMethod kmat_method,
        const EigMaxUbMethod mean_model_method,
        const double cond_max = kCondMax) {
    const arma::mat K_mat = arma::symmatl(build_K_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec));
    const arma::uword n_row = K_mat.n_rows;

    // The noise is preconditioned with K, so it is in the matrix eta is measured on and in W.
    const bool is_noise_free = arma::all(noise_var_ref_vec == 0.0);
    arma::mat M_mat = K_mat;
    if (!is_noise_free) M_mat.diag() += noise_var_ref_vec / hp_sig2_k;
    const double eta = gpflash_test::calc_eta_ref(M_mat, kmat_method, cond_max);
    arma::mat Sigma_mat = M_mat;
    Sigma_mat.diag() += eta * M_mat.diag();
    if (!is_noise_free) Sigma_mat *= hp_sig2_k;

    const arma::mat L_mat = arma::chol(Sigma_mat, "lower");
    const auto sigma_solve = [&](const arma::mat& rhs_mat) -> arma::mat {
        return arma::solve(arma::trimatu(L_mat.t()), arma::solve(arma::trimatl(L_mat), rhs_mat));
    };
    arma::vec hp_beta_vec(Basis_ref_mat.n_cols);
    arma::vec residual_vec = f_data_train_vec;
    if (Basis_ref_mat.n_cols > 0) {
        hp_beta_vec = gpflash_test::calc_hp_beta_ref_vec(
                Basis_ref_mat, sigma_solve(Basis_ref_mat), sigma_solve(f_data_train_vec), cond_max, mean_model_method);
        residual_vec -= Basis_ref_mat * hp_beta_vec;
    }

    const double quad_form = arma::dot(residual_vec, sigma_solve(residual_vec));
    const double log_det = 2.0 * arma::accu(arma::log(arma::vec(L_mat.diag())));
    const double n_row_val = static_cast<double>(n_row);
    const double two_pi_term = n_row_val * std::log(2.0 * arma::datum::pi);
    if (is_noise_free) {
        const double hp_sig2_k_closed_form = quad_form / n_row_val;
        return MllRef{
                -0.5 * (log_det + n_row_val * std::log(hp_sig2_k_closed_form) + n_row_val + two_pi_term),
                eta,
                hp_sig2_k_closed_form,
                hp_beta_vec};
    }
    return MllRef{-0.5 * (log_det + quad_form + two_pi_term), eta, hp_sig2_k, hp_beta_vec};
}

bool test_dense_mll(const KernelCase& kernel_case) {
    const std::string name = std::string("dense_mll: ") + kernel_case.label;
    const int n_dim = 2;
    const int n_train = 5;
    const int n_row_per_point = n_dim + 1;
    const arma::mat X_ndim_ntrain_mat = make_points(n_dim, n_train);
    const arma::vec hp_gamma_vec = make_gamma_vec(n_dim);
    const arma::vec f_val_train_vec = make_points(1, n_train).t() + 0.4;
    const arma::mat f_grad_train_ndim_ntrain_mat = make_points(n_dim, n_train) - 0.2;
    const arma::vec f_data_train_vec = build_f_data_vec(f_val_train_vec, f_grad_train_ndim_ntrain_mat);

    const double hp_sig2_k = 1.7;
    const std::vector<NoiseCase> noise_cases = {
            {"both zero", 0.0, 0.0, -1.0, -1.0, false},
            {"values fixed", 0.02, 0.0, -1.0, -1.0, false},
            {"gradients fixed", 0.0, 0.03, -1.0, -1.0, false},
            {"both fixed", 0.02, 0.03, -1.0, -1.0, false},
            {"both estimated", -1.0, -1.0, 0.04, 0.05, false},
            {"mixed", -1.0, 0.03, 0.04, -1.0, false},
            {"per point", 0.0, 0.03, -1.0, -1.0, true},
    };
    struct MeanCase {
        bool has_constant;
        arma::uvec degree_vec;
    };
    const std::vector<MeanCase> mean_cases = {{true, {0, 0}}, {false, {0, 0}}, {true, {2, 1}}};

    double max_mll_err = 0.0;
    double max_solve_err = 0.0;
    double max_eta_err = 0.0;
    int n_case = 0;
    for (const NoiseCase& noise_case : noise_cases)
        for (const MeanCase& mean_case : mean_cases)
            for (const EigMaxUbMethod kmat_method : {EigMaxUbMethod::Gershgorin, EigMaxUbMethod::Trace}) {
                const EigMaxUbMethod mean_model_method =
                        mean_case.degree_vec(0) > 0 ? kmat_method : EigMaxUbMethod::Trace;
                gpflash::TrainingData train_data;
                train_data.X_ndim_ntrain_mat = X_ndim_ntrain_mat;
                train_data.f_val_train_vec = f_val_train_vec;
                train_data.f_grad_train_ndim_ntrain_mat = f_grad_train_ndim_ntrain_mat;
                train_data.sig2_f_val = noise_case.sig2_f_val;
                train_data.sig2_f_grad = noise_case.sig2_f_grad;
                const arma::vec noise_var_ref_vec = build_noise_var_ref_vec(noise_case, n_dim, n_train);
                if (noise_case.has_per_point_noise)
                    train_data.sig2_f_val_vec = noise_var_ref_vec.elem(
                            arma::regspace<arma::uvec>(0, n_row_per_point, noise_var_ref_vec.n_elem - 1));

                gpflash::HpVal hp_val_struct;
                hp_val_struct.hp_gamma_vec = hp_gamma_vec;
                const bool is_noise_free = arma::all(noise_var_ref_vec == 0.0);
                if (!is_noise_free) hp_val_struct.hp_sig2_k = hp_sig2_k;
                if (noise_case.sig2_f_val < 0.0) hp_val_struct.hp_sig2_f_val = noise_case.hp_sig2_f_val;
                if (noise_case.sig2_f_grad < 0.0) hp_val_struct.hp_sig2_f_grad = noise_case.hp_sig2_f_grad;

                gpflash::ModelOptions model_opts;
                model_opts.kernel_id = kernel_case.kern_fun.kernel_id();
                model_opts.cond_max = kCondMaxDense;
                model_opts.kmat_eig_max_ub_method = kmat_method;
                model_opts.has_mean_model_constant = mean_case.has_constant;
                model_opts.mean_model_degree_vec = mean_case.degree_vec;
                model_opts.mean_model_eig_max_ub_method = mean_model_method;

                const gpflash::MllResult mll_result = gpflash::eval_mll(train_data, hp_val_struct, model_opts);
                const MllRef mll_ref = calc_mll_ref(
                        kernel_case,
                        X_ndim_ntrain_mat,
                        f_data_train_vec,
                        hp_gamma_vec,
                        hp_sig2_k,
                        noise_var_ref_vec,
                        build_basis_ref_mat(X_ndim_ntrain_mat, mean_case.has_constant, mean_case.degree_vec),
                        kmat_method,
                        mean_model_method,
                        kCondMaxDense);
                max_mll_err = calc_max_err(max_mll_err, calc_rel_diff(mll_result.mll, mll_ref.mll));
                if (mll_ref.hp_beta_vec.n_elem > 0)
                    max_solve_err = calc_max_err(
                            max_solve_err,
                            calc_max_abs_diff(mll_result.hp_beta_vec, mll_ref.hp_beta_vec)
                                    / arma::norm(mll_ref.hp_beta_vec, "inf"));
                if (mll_result.hp_sig2_k_from_closed_form)
                    max_solve_err = calc_max_err(max_solve_err, calc_rel_diff(mll_result.hp_sig2_k, mll_ref.hp_sig2_k));
                max_eta_err = calc_max_err(max_eta_err, std::fabs(mll_result.kmat_eta / mll_ref.eta - 1.0));
                ++n_case;
            }

    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "%d cases  mll %.1e  beta and sig2 %.1e  eta %.1e",
            n_case,
            max_mll_err,
            max_solve_err,
            max_eta_err);
    return report(
            name.c_str(),
            max_mll_err <= kTolMll && max_solve_err <= kTolSolve && max_eta_err <= gpflash_test::kTolAltPath,
            detail);
}

gpflash::detail::KernelAssembly build_assembly(
        const KernelCase& kernel_case, const arma::mat& X_ndim_ntrain_mat, const arma::vec& hp_gamma_vec) {
    return gpflash::detail::build_kern_assembly(
            kernel_case.kern_fun,
            X_ndim_ntrain_mat,
            arma::median(X_ndim_ntrain_mat, 1),
            hp_gamma_vec,
            arma::vec(),
            gpflash::SymmetrySpec(),
            kCondMax,
            EigMaxUbMethod::Gershgorin,
            /*n_post_cond_obs_max=*/0,
            /*has_f_grad=*/true,
            /*eval_grad=*/false,
            /*kern_diag_noise_vec=*/arma::vec());
}

bool test_preconditioned_k(const KernelCase& kernel_case) {
    const std::string name = std::string("preconditioned_k: ") + kernel_case.label;
    const int n_dim = 3;
    const int n_train = 4;
    const int n_row_per_point = n_dim + 1;
    const arma::mat X_ndim_ntrain_mat = make_points(n_dim, n_train);
    const arma::vec hp_gamma_vec = make_gamma_vec(n_dim);
    const gpflash::detail::KernelAssembly kern_assembly = build_assembly(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec);

    const arma::mat& K_corr_mat = kern_assembly.Buffer_mat;
    bool is_diag_unit = true;
    for (arma::uword i_row = 0; i_row < K_corr_mat.n_rows; ++i_row)
        is_diag_unit = is_diag_unit && K_corr_mat(i_row, i_row) == 1.0;

    // P^-1 per point is (1, 1 / (root(diag scale) gamma_d)).
    arma::vec inv_precon_scale_ref_vec(n_train * n_row_per_point);
    for (int i_train = 0; i_train < n_train; ++i_train) {
        inv_precon_scale_ref_vec(i_train * n_row_per_point) = 1.0;
        for (int i_dim = 0; i_dim < n_dim; ++i_dim)
            inv_precon_scale_ref_vec(i_train * n_row_per_point + 1 + i_dim) =
                    1.0 / (std::sqrt(kernel_case.f_grad_diag_scale) * hp_gamma_vec(i_dim));
    }
    const bool is_scale_right = arma::approx_equal(
            kern_assembly.kmat_eta_terms.precon_scales.inv_precon_scale_vec,
            inv_precon_scale_ref_vec,
            "absdiff",
            gpflash_test::kTolExact);

    // A value row's scale is 1, so its entries are K's own, and the gradient-free kernel's.
    const arma::mat K_ref_mat = build_K_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec);
    double value_err = 0.0;
    for (int i_col = 0; i_col < n_train; ++i_col)
        for (int i_row = i_col + 1; i_row < n_train; ++i_row)
            value_err = calc_max_err(
                    value_err,
                    std::fabs(
                            K_corr_mat(i_row * n_row_per_point, i_col * n_row_per_point)
                            - K_ref_mat(i_row * n_row_per_point, i_col * n_row_per_point)));

    arma::mat Xdot_centered_mat = X_ndim_ntrain_mat.each_col() - arma::vec(arma::median(X_ndim_ntrain_mat, 1));
    Xdot_centered_mat.each_col() %= hp_gamma_vec;
    const arma::vec ydot_sq_norm_ref_vec = arma::sum(arma::square(Xdot_centered_mat), 0).t();
    const bool is_norm_right =
            calc_max_abs_diff(kern_assembly.ydot_train_sq_norm_vec, ydot_sq_norm_ref_vec) <= gpflash_test::kTolExact;
    return report(
            name.c_str(), is_diag_unit && is_scale_right && value_err <= gpflash_test::kTolExact && is_norm_right);
}

// Above the fill's threshold, the matrix with and without the stored factors and the MLL, against the dense form at one
// thread and at several.
bool test_parallel_paths() {
    const int n_dim = 2;
    const int n_train = gpflash::PERF_OMP_MIN_N_POINT / (n_dim + 1) + 1;
    const int n_row = n_train * (n_dim + 1);
    const KernelCase kernel_case = make_matern_case();
    const arma::mat X_ndim_ntrain_mat = make_points(n_dim, n_train);
    const arma::vec hp_gamma_vec = make_gamma_vec(n_dim);
    arma::mat Ydot_nfeature_ntrain_mat = X_ndim_ntrain_mat;
    Ydot_nfeature_ntrain_mat.each_col() %= hp_gamma_vec;

    const auto fill_at_threads = [&](const int n_thread, const bool store_hp_grad_factors) {
        const gpflash_test::ThreadCountScope thread_count_scope(n_thread);
        arma::mat K_mat_lower(n_row, n_row);
        K_mat_lower.fill(arma::datum::nan);
        gpflash::detail::fill_kmat_with_f_grad_lower_tri(
                kernel_case.kern_fun,
                Ydot_nfeature_ntrain_mat,
                hp_gamma_vec,
                nullptr,
                store_hp_grad_factors,
                K_mat_lower);
        return K_mat_lower;
    };
    const arma::mat K_ref_mat = build_K_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec);
    double fill_err = 0.0;
    for (const bool store_hp_grad_factors : {false, true})
        for (const int n_thread : {1, 4}) {
            const arma::mat K_mat_lower = fill_at_threads(n_thread, store_hp_grad_factors);
            for (int i_col = 0; i_col < n_row; ++i_col)
                for (int i_row = i_col; i_row < n_row; ++i_row)
                    fill_err = calc_max_err(fill_err, std::fabs(K_mat_lower(i_row, i_col) - K_ref_mat(i_row, i_col)));
        }

    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat = X_ndim_ntrain_mat;
    train_data.f_val_train_vec = arma::sin(X_ndim_ntrain_mat.row(0)).t();
    train_data.f_grad_train_ndim_ntrain_mat = arma::cos(X_ndim_ntrain_mat);
    train_data.sig2_f_val = 1e-3;
    train_data.sig2_f_grad = 2e-3;
    gpflash::HpVal hp_val_struct;
    hp_val_struct.hp_gamma_vec = hp_gamma_vec;
    hp_val_struct.hp_sig2_k = 1.3;
    gpflash::ModelOptions model_opts;
    model_opts.kernel_id = kernel_case.kern_fun.kernel_id();
    model_opts.cond_max = kCondMax;
    const NoiseCase noise_case = {"both fixed", train_data.sig2_f_val, train_data.sig2_f_grad, -1.0, -1.0, false};
    const MllRef mll_ref = calc_mll_ref(
            kernel_case,
            X_ndim_ntrain_mat,
            build_f_data_vec(train_data.f_val_train_vec, train_data.f_grad_train_ndim_ntrain_mat),
            hp_gamma_vec,
            hp_val_struct.hp_sig2_k,
            build_noise_var_ref_vec(noise_case, n_dim, n_train),
            build_basis_ref_mat(X_ndim_ntrain_mat, /*has_constant=*/true, {0, 0}),
            EigMaxUbMethod::Gershgorin,
            model_opts.mean_model_eig_max_ub_method);
    // The gradient sweep's chunks sum on their own and are added in order, so called directly on fixed inputs it is the
    // same to the last bit at any thread count. K with its stored factors stands in for Sigma^-1: the order of
    // summation does not depend on the values summed.
    const arma::mat K_factor_mat = fill_at_threads(1, /*store_hp_grad_factors=*/true);
    const gpflash::kernel::HpGradInputs hp_grad_inputs = gpflash::kernel::make_hp_grad_inputs(
            X_ndim_ntrain_mat, Ydot_nfeature_ntrain_mat, hp_gamma_vec, arma::vec(), /*has_f_grad=*/true);
    const arma::vec lin_sol_stand_in_vec = arma::cos(arma::regspace(1.0, static_cast<double>(n_row)));
    const auto sweep_at_threads = [&](const int n_thread) {
        const gpflash_test::ThreadCountScope thread_count_scope(n_thread);
        return gpflash::detail::calc_kern_term_hp_grad_with_f_grad(
                kernel_case.kern_fun,
                hp_grad_inputs,
                lin_sol_stand_in_vec,
                K_factor_mat,
                /*idx_K_corr_max_abs_row_sum=*/n_row / 3);
    };
    const gpflash::detail::KernTermHpGrad sweep_serial = sweep_at_threads(1);
    const gpflash::detail::KernTermHpGrad sweep_threaded = sweep_at_threads(4);
    const double sweep_diff = calc_max_abs_diff(sweep_threaded.d_mll_d_hp_gamma_vec, sweep_serial.d_mll_d_hp_gamma_vec);

    // Through eval_mll, LAPACK factors and inverts Sigma, and a threaded BLAS may round differently at another thread
    // count, so there the gradient agrees to rounding through a solve, a few eps cond(Sigma), with Sigma close to
    // hp_sig2_k K + V.
    arma::mat Sigma_mat = hp_val_struct.hp_sig2_k * arma::symmatl(K_ref_mat);
    Sigma_mat.diag() += build_noise_var_ref_vec(noise_case, n_dim, n_train);
    const double tol_mll_threads = 100.0 * arma::datum::eps * arma::cond(Sigma_mat);
    double mll_err = 0.0;
    double thread_diff = 0.0;
    arma::vec d_mll_d_hp_gamma_serial_vec;
    for (const int n_thread : {1, 4}) {
        const gpflash_test::ThreadCountScope thread_count_scope(n_thread);
        const gpflash::MllResult mll_result =
                gpflash::eval_mll(train_data, hp_val_struct, model_opts, /*return_mll_gradient=*/true);
        mll_err = calc_max_err(mll_err, calc_rel_diff(mll_result.mll, mll_ref.mll));
        const arma::vec& d_mll_d_hp_gamma_vec = mll_result.mll_hp_grad_struct.d_mll_d_hp_gamma_vec;
        if (n_thread == 1) d_mll_d_hp_gamma_serial_vec = d_mll_d_hp_gamma_vec;
        thread_diff = std::max(
                thread_diff,
                calc_max_abs_diff(d_mll_d_hp_gamma_vec, d_mll_d_hp_gamma_serial_vec)
                        / arma::abs(d_mll_d_hp_gamma_serial_vec).max());
    }

    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "fill %.1e  mll %.1e  1 vs 4 threads: sweep %.1e, eval_mll %.1e (tol %.1e)",
            fill_err,
            mll_err,
            sweep_diff,
            thread_diff,
            tol_mll_threads);
    return report(
            "parallel_paths",
            fill_err <= gpflash_test::kTolExact && mll_err <= kTolMll && sweep_diff == 0.0
                    && thread_diff <= tol_mll_threads,
            detail);
}

// The nugget measured on K alone cannot bound the matrix factorized once V P^-2 grows as 1 / gamma^2 on the gradient
// rows, so the noise is preconditioned with K. Noise-free values keep the value rows near singular at small gamma,
// which is where the bound is reached. A large eta then separates the two models, which at the default cond_max agree
// to rounding.
bool test_noise_in_precon(const KernelCase& kernel_case) {
    const std::string name = std::string("noise_in_precon: ") + kernel_case.label;
    const int n_dim = 3;
    const int n_train = 12;
    const int n_row_per_point = n_dim + 1;
    const arma::mat X_ndim_ntrain_mat = make_points(n_dim, n_train);
    const double sig2_f_val = 2e-2;
    const double sig2_f_grad = 1.0;
    const double hp_sig2_k = 1.3;
    arma::vec noise_var_vec(n_train * n_row_per_point);
    noise_var_vec.fill(sig2_f_grad);
    noise_var_vec.elem(arma::regspace<arma::uvec>(0, n_row_per_point, noise_var_vec.n_elem - 1)).zeros();

    double cond_ratio_max = 0.0;
    double diag_err = 0.0;
    for (const double hp_gamma : {1.0, 1e-2, 1e-3}) {
        const gpflash::detail::KernelAssembly kern_assembly = gpflash::detail::build_kern_assembly(
                kernel_case.kern_fun,
                X_ndim_ntrain_mat,
                arma::median(X_ndim_ntrain_mat, 1),
                arma::vec(hp_gamma * arma::ones<arma::vec>(n_dim)),
                arma::vec(),
                gpflash::SymmetrySpec(),
                kCondMax,
                EigMaxUbMethod::Gershgorin,
                /*n_post_cond_obs_max=*/0,
                /*has_f_grad=*/true,
                /*eval_grad=*/false,
                noise_var_vec / hp_sig2_k);
        diag_err = calc_max_err(diag_err, arma::abs(kern_assembly.Buffer_mat.diag() - 1.0).max());
        arma::mat K_corr_nugget_mat = arma::symmatl(kern_assembly.Buffer_mat);
        K_corr_nugget_mat.diag() += kern_assembly.kmat_eta_terms.eta;
        const arma::vec eig_vec = arma::eig_sym(K_corr_nugget_mat);
        cond_ratio_max = std::max(cond_ratio_max, (eig_vec.max() / eig_vec.min()) / kCondMax);
    }

    // The library against the dense model where eta is large enough to tell the forms apart.
    const arma::vec hp_gamma_vec = make_gamma_vec(n_dim);
    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat = X_ndim_ntrain_mat;
    train_data.f_val_train_vec = arma::sin(X_ndim_ntrain_mat.row(0)).t();
    train_data.f_grad_train_ndim_ntrain_mat = arma::cos(X_ndim_ntrain_mat);
    train_data.sig2_f_val = sig2_f_val;
    train_data.sig2_f_grad = sig2_f_grad;
    gpflash::HpVal hp_val_struct;
    hp_val_struct.hp_gamma_vec = hp_gamma_vec;
    hp_val_struct.hp_sig2_k = hp_sig2_k;
    gpflash::ModelOptions model_opts;
    model_opts.kernel_id = kernel_case.kern_fun.kernel_id();
    model_opts.cond_max = kCondMaxLargeEta;
    const NoiseCase noise_case = {"both fixed", sig2_f_val, sig2_f_grad, -1.0, -1.0, false};
    const MllRef mll_ref = calc_mll_ref(
            kernel_case,
            X_ndim_ntrain_mat,
            build_f_data_vec(train_data.f_val_train_vec, train_data.f_grad_train_ndim_ntrain_mat),
            hp_gamma_vec,
            hp_sig2_k,
            build_noise_var_ref_vec(noise_case, n_dim, n_train),
            build_basis_ref_mat(X_ndim_ntrain_mat, /*has_constant=*/true, {0, 0, 0}),
            EigMaxUbMethod::Gershgorin,
            model_opts.mean_model_eig_max_ub_method,
            kCondMaxLargeEta);
    const double mll_err = calc_rel_diff(gpflash::eval_mll(train_data, hp_val_struct, model_opts).mll, mll_ref.mll);

    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail, sizeof(detail), "diag %.1e  cond / cond_max %.3f  mll %.1e", diag_err, cond_ratio_max, mll_err);
    return report(
            name.c_str(),
            diag_err <= gpflash_test::kTolExact && cond_ratio_max <= 1.0 + 1e-6 && mll_err <= kTolMll,
            detail);
}

// The bound is only piecewise smooth, so the active row must hold across the whole stencil. The smaller gamma scales
// put it on a value row and the largest on a gradient row. Two points at one place tie: their rows have the same sum
// and the same derivative at every gamma, so rounding may pick either, and the stencil check does not apply.
bool test_mll_grad_vs_fd(const KernelCase& kernel_case) {
    const std::string name = std::string("mll_grad_vs_fd: ") + kernel_case.label;
    const int n_dim = 2;
    const int n_row_per_point = n_dim + 1;
    arma::mat X_same_place_mat = make_points(n_dim, 5);
    X_same_place_mat.col(1) = X_same_place_mat.col(0);
    const std::vector<arma::mat> X_cases = {make_points(n_dim, 5), make_points(n_dim, 1), X_same_place_mat};
    const arma::mat* X_tied_ptr = &X_cases.back();
    const std::vector<NoiseCase> noise_cases = {
            {"both zero", 0.0, 0.0, -1.0, -1.0, false},
            {"both fixed", 0.02, 0.03, -1.0, -1.0, false},
            {"both estimated", -1.0, -1.0, 0.04, 0.05, false},
            {"mixed", -1.0, 0.03, 0.04, -1.0, false},
    };

    double max_err = 0.0;
    int n_case = 0;
    int n_case_f_val_row = 0;
    int n_case_f_grad_row = 0;
    bool is_stencil_stable = true;
    for (const arma::mat& X_ndim_ntrain_mat : X_cases)
        for (const double gamma_scale : {0.5, 1.0, 8.0})
            for (const NoiseCase& noise_case : noise_cases)
                for (const EigMaxUbMethod kmat_method : {EigMaxUbMethod::Gershgorin, EigMaxUbMethod::Trace}) {
                    const int n_train = static_cast<int>(X_ndim_ntrain_mat.n_cols);
                    gpflash::TrainingData train_data;
                    train_data.X_ndim_ntrain_mat = X_ndim_ntrain_mat;
                    train_data.f_val_train_vec = make_points(1, n_train).t() + 0.4;
                    train_data.f_grad_train_ndim_ntrain_mat = make_points(n_dim, n_train) - 0.2;
                    train_data.sig2_f_val = noise_case.sig2_f_val;
                    train_data.sig2_f_grad = noise_case.sig2_f_grad;

                    gpflash::HpVal hp_val_struct;
                    hp_val_struct.hp_gamma_vec = gamma_scale * make_gamma_vec(n_dim);
                    const bool is_noise_free = noise_case.sig2_f_val == 0.0 && noise_case.sig2_f_grad == 0.0;
                    if (!is_noise_free) hp_val_struct.hp_sig2_k = 1.7;
                    if (noise_case.sig2_f_val < 0.0) hp_val_struct.hp_sig2_f_val = noise_case.hp_sig2_f_val;
                    if (noise_case.sig2_f_grad < 0.0) hp_val_struct.hp_sig2_f_grad = noise_case.hp_sig2_f_grad;

                    gpflash::ModelOptions model_opts;
                    model_opts.kernel_id = kernel_case.kern_fun.kernel_id();
                    model_opts.cond_max = kCondMaxLargeEta;
                    model_opts.kmat_eig_max_ub_method = kmat_method;

                    // Each entry reads through one setter, so a derivative in the wrong field cannot pass.
                    const auto add_err = [&](const double analytic, const double hp_val, const auto& set_hp) {
                        const double fd = calc_fd4_derivative(hp_val, 1e-3 * hp_val, [&](const double perturbed_val) {
                            gpflash::HpVal perturbed_hp_val_struct = hp_val_struct;
                            set_hp(perturbed_hp_val_struct, perturbed_val);
                            return gpflash::eval_mll(train_data, perturbed_hp_val_struct, model_opts).mll;
                        });
                        max_err = calc_max_err(max_err, calc_rel_diff(analytic, fd));
                    };

                    const gpflash::MllHpGrad mll_hp_grad =
                            gpflash::eval_mll(train_data, hp_val_struct, model_opts, /*return_mll_gradient=*/true)
                                    .mll_hp_grad_struct;
                    const auto active_row_at = [&](const arma::vec& hp_gamma_vec) {
                        return build_assembly(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec)
                                .kmat_eta_terms.idx_M_precon_max_abs_row_sum;
                    };
                    for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
                        const double hp_gamma = hp_val_struct.hp_gamma_vec(i_dim);
                        arma::vec hp_gamma_low_vec = hp_val_struct.hp_gamma_vec;
                        arma::vec hp_gamma_high_vec = hp_val_struct.hp_gamma_vec;
                        hp_gamma_low_vec(i_dim) = hp_gamma * (1.0 - 2e-3);
                        hp_gamma_high_vec(i_dim) = hp_gamma * (1.0 + 2e-3);
                        if (&X_ndim_ntrain_mat != X_tied_ptr)
                            is_stencil_stable = is_stencil_stable
                                    && active_row_at(hp_gamma_low_vec) == active_row_at(hp_gamma_high_vec);
                        add_err(mll_hp_grad.d_mll_d_hp_gamma_vec(i_dim),
                                hp_gamma,
                                [i_dim](auto& hp_val, const double val) { hp_val.hp_gamma_vec(i_dim) = val; });
                    }
                    if (!is_noise_free)
                        add_err(mll_hp_grad.d_mll_d_hp_sig2_k,
                                hp_val_struct.hp_sig2_k,
                                [](auto& hp_val, const double val) { hp_val.hp_sig2_k = val; });
                    if (noise_case.sig2_f_val < 0.0)
                        add_err(mll_hp_grad.d_mll_d_hp_sig2_f_val,
                                hp_val_struct.hp_sig2_f_val,
                                [](auto& hp_val, const double val) { hp_val.hp_sig2_f_val = val; });
                    if (noise_case.sig2_f_grad < 0.0)
                        add_err(mll_hp_grad.d_mll_d_hp_sig2_f_grad,
                                hp_val_struct.hp_sig2_f_grad,
                                [](auto& hp_val, const double val) { hp_val.hp_sig2_f_grad = val; });
                    if (kmat_method == EigMaxUbMethod::Gershgorin && n_train > 1)
                        (active_row_at(hp_val_struct.hp_gamma_vec) % n_row_per_point == 0 ? n_case_f_val_row
                                                                                          : n_case_f_grad_row) += 1;
                    ++n_case;
                }

    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "%d cases  value row %d  gradient row %d  stable %d  err %.1e",
            n_case,
            n_case_f_val_row,
            n_case_f_grad_row,
            static_cast<int>(is_stencil_stable),
            max_err);
    return report(
            name.c_str(),
            max_err <= gpflash_test::kTolFdGrad && is_stencil_stable && n_case_f_val_row > 0 && n_case_f_grad_row > 0,
            detail);
}

// Each of the three entry points, for a kernel that cannot fit gradient data and for a symmetry model. Without the
// check, the kernel's own throw inside the fill terminates the process, and the symmetry model is not refused at all.
bool test_unsupported_inputs() {
    const int n_dim = 2;
    gpflash::TrainingData refused_data;
    refused_data.X_ndim_ntrain_mat = {{0.0, 0.0, 0.0}, {0.2, 0.4, 0.7}};
    refused_data.f_val_train_vec = {1.0, 2.0, 3.0};
    refused_data.f_grad_train_ndim_ntrain_mat = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
    gpflash::HpVal refused_hp_val_struct;
    refused_hp_val_struct.hp_gamma_vec = {1.0, 1.0};
    refused_hp_val_struct.hp_sig2_k = 1.0;

    const auto is_refused_everywhere = [&](const gpflash::ModelOptions& model_opts,
                                           const gpflash::HpVal& hp_val_struct) {
        gpflash::OptzOptions optz_opts;
        optz_opts.model_options = model_opts;
        return throws_not_implemented([&] { gpflash::eval_mll(refused_data, hp_val_struct, model_opts); })
                && throws_not_implemented([&] { gpflash::make_posterior(refused_data, hp_val_struct, model_opts); })
                && throws_not_implemented([&] { gpflash::select_hp_with_max_mll(refused_data, optz_opts); });
    };

    // Each kernel with the extras it declares, so the refusal is about the gradient data and not the hyperparameters.
    bool is_kernels_refused = true;
    for (const KernelId kernel_id :
         {KernelId::Matern32, KernelId::RatQuad, KernelId::Periodic, KernelId::Linear, KernelId::Quadratic}) {
        const KernelBase& kern_fun = gpflash::kernel::kernel_by_id(kernel_id);
        gpflash::ModelOptions model_opts;
        model_opts.kernel_id = kernel_id;
        gpflash::HpVal hp_val_struct = refused_hp_val_struct;
        hp_val_struct.hp_kern_extra_vec = arma::ones<arma::vec>(kern_fun.n_hp_kern_extra(n_dim));
        is_kernels_refused = is_kernels_refused && is_refused_everywhere(model_opts, hp_val_struct);
    }

    // A valid mirror, its points on the plane, so only the gradient data can be the reason for the refusal.
    gpflash::ModelOptions symmetry_opts;
    symmetry_opts.kernel_id = KernelId::SqExp;
    symmetry_opts.symmetry_spec.mirror_sign_vec = {-1.0, 1.0};
    const bool is_symmetry_refused = is_refused_everywhere(symmetry_opts, refused_hp_val_struct);

    gpflash::TrainingData small_data;
    small_data.X_ndim_ntrain_mat = {{0.1, 0.5, 0.9}, {0.2, 0.4, 0.7}};
    small_data.f_val_train_vec = {1.0, 2.0, 3.0};
    small_data.f_grad_train_ndim_ntrain_mat = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
    gpflash::HpVal hp_val_struct;
    hp_val_struct.hp_gamma_vec = {1.0, 1.0};

    gpflash::TrainingData bad_shape_data = small_data;
    bad_shape_data.f_grad_train_ndim_ntrain_mat = arma::ones<arma::mat>(2, 2);
    const bool is_shape_refused =
            rejects([&] { gpflash::eval_mll(bad_shape_data, hp_val_struct, gpflash::ModelOptions()); });

    gpflash::TrainingData non_finite_data = small_data;
    non_finite_data.f_grad_train_ndim_ntrain_mat(0, 1) = arma::datum::nan;
    const bool is_non_finite_refused =
            rejects([&] { gpflash::eval_mll(non_finite_data, hp_val_struct, gpflash::ModelOptions()); });

    // A known noise on the data with an estimate in the hyperparameters is one or the other.
    gpflash::TrainingData both_noise_data = small_data;
    both_noise_data.sig2_f_grad = 1e-2;
    gpflash::HpVal both_noise_hp_val_struct = hp_val_struct;
    both_noise_hp_val_struct.hp_sig2_f_grad = 1e-2;
    const bool is_both_noise_refused =
            rejects([&] { gpflash::eval_mll(both_noise_data, both_noise_hp_val_struct, gpflash::ModelOptions()); });

    const bool pass = is_kernels_refused && is_symmetry_refused && is_shape_refused && is_non_finite_refused
            && is_both_noise_refused;
    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "kernels %d  symmetry %d  shape %d  non-finite %d  both noises %d",
            static_cast<int>(is_kernels_refused),
            static_cast<int>(is_symmetry_refused),
            static_cast<int>(is_shape_refused),
            static_cast<int>(is_non_finite_refused),
            static_cast<int>(is_both_noise_refused));
    return report("unsupported_inputs", pass, detail);
}

}  // namespace

int main() {
    std::printf("== GpFlash gradient-enhanced MLL ==\n");
    bool ok = true;
    const KernelCase sq_exp_case = make_sq_exp_case();
    const KernelCase matern_case = make_matern_case();
    for (const KernelCase& kernel_case : {sq_exp_case, matern_case}) {
        ok &= test_dense_mll(kernel_case);
        ok &= test_preconditioned_k(kernel_case);
        ok &= test_noise_in_precon(kernel_case);
    }
    ok &= test_parallel_paths();
    ok &= test_mll_grad_vs_fd(sq_exp_case);
    ok &= test_mll_grad_vs_fd(matern_case);
    ok &= test_unsupported_inputs();
    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");

    return ok ? 0 : 1;
}
