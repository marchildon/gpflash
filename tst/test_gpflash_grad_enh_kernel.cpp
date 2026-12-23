// The kernel methods of a gradient-enhanced (GE) model, each called directly. Every expected value comes from outside
// the method: the dense block written out entry by entry, or central differences of the kernel value itself. Each
// behavior in its own function:
//
//    1) shape_factors            the three factors against their unfactored forms and differences of k, and the guard
//    2) block_differences        the dense block used below, against mixed differences of k
//    3) point_column_fill        K's lower triangle against the dense block, with every derivative and with some, and
//                                no entry of the upper one written
//    4) factor_placement         the factor runs at their documented places, with every derivative and with some, and
//                                every other upper entry left alone
//    5) block_contraction        <adjoint_blk, d(K_blk)/d(hp)> for gamma and the extras against differences, for a
//                                general adjoint block, either order, one row, a symmetry model's mirrored block, and
//                                points without derivatives
//    6) duplicate_points         a pair at rdot_norm = 0 fills and contracts to finite values
//    7) post_cross_covariance    k_* against differences of k, single and batch alike
//    8) x_post_contraction       (d(k_*)/d(x'))^T lin_sol_vec against differences, its limit, and the batch with a
//                                solve per query and with one shared
//    9) diag_derivative          d(diag(K))/d(hp) for gamma and the extras, and empty for a gradient-free model
//   10) small_sizes              one point, and one dimension
//   11) query_on_training_point  a query at a training point
//   12) near_duplicate_pair      a pair just apart, which stays finite and accurate
//   13) wide_gamma_range         inverse length scales orders of magnitude apart
//   14) far_pair                 a pair so far apart that every factor is zero, while a square formed too early
//   overflows 15) unsupported_kernels      every other kernel says so, and its methods refuse 16) threaded_batch a
//   batch large enough to run its queries on threads, each query against its own
//                                serial evaluation
//   17) partial_post             k_* and its contraction with partial gradients, against the full model's kept rows
//
// Every case is a few points in at most three dimensions, and threaded_batch alone issues a thousand queries, so the
// file runs in well under a second.
#include <algorithm>
#include <armadillo>
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>  // std::pair

#include "GpFlashGradEnhTestSupport.hpp"
#include "GpFlashTestSupport.hpp"
#include "gpflash/kernels/HpGradInputs.hpp"  // make_hp_grad_inputs

using gpflash::KernMatRowLayout;
using gpflash::detail::make_kern_mat_row_layout;
using gpflash::kernel::KernelBase;
using gpflash::kernel::KernelId;
using gpflash_test::build_K_blk_mat;
using gpflash_test::build_K_mat;
using gpflash_test::calc_max_abs_diff;
using gpflash_test::calc_max_err;
using gpflash_test::calc_rdot_sq_norm;
using gpflash_test::calc_rel_diff;
using gpflash_test::DerCase;
using gpflash_test::FactorFun;
using gpflash_test::KernelCase;
using gpflash_test::kTolExact;
using gpflash_test::kTolFd;
using gpflash_test::kTolReferenceImpl;
using gpflash_test::make_der_case_layout;
using gpflash_test::make_kept_row_vec;
using gpflash_test::make_matern_case;
using gpflash_test::make_points;
using gpflash_test::make_scaled_points_mat;
using gpflash_test::make_sq_exp_case;
using gpflash_test::report;
using gpflash_test::throws_not_implemented;

namespace {

// Every derivative, those of some points, those in some inputs, and some of both, for four points or more in two
// dimensions or more.
const DerCase kDerCases[] = {{"all", 0, 0}, {"some points", 2, 0}, {"some inputs", 0, 1}, {"some of both", 3, 1}};

constexpr double kDiffStep = gpflash_test::kFdStepKern;
constexpr double kMixedDiffStep = 1e-4;  // a second difference divides rounding by the step squared
constexpr double kTolMixedDiff = 1e-6;   // and so leaves less accuracy

// The points of an MLL gradient, with the features of a kernel that maps them.
gpflash::kernel::HpGradInputs make_hp_grad_inputs(
        const KernelCase& kernel_case,
        const arma::mat& X_ndim_ntrain_mat,
        const arma::vec& hp_gamma_vec,
        const KernMatRowLayout& kern_mat_row_layout) {
    const arma::uword n_dim = X_ndim_ntrain_mat.n_rows;
    const arma::vec hp_kern_extra_vec = kernel_case.make_hp_kern_extra_vec(n_dim);
    return gpflash::kernel::make_hp_grad_inputs(
            X_ndim_ntrain_mat,
            kernel_case.kern_fun.calc_feature_points_mat(
                    X_ndim_ntrain_mat, arma::zeros<arma::vec>(n_dim), hp_gamma_vec, hp_kern_extra_vec),
            hp_gamma_vec,
            hp_kern_extra_vec,
            kern_mat_row_layout);
}

// Every point column into a NaN-filled buffer, so an entry that should not have been written shows.
arma::mat build_buffer_mat(
        const KernelCase& kernel_case,
        const arma::mat& X_ndim_ntrain_mat,
        const arma::vec& hp_gamma_vec,
        const bool store_hp_grad_factors,
        const DerCase& der_case = kDerCases[0]) {
    const arma::uword n_dim = X_ndim_ntrain_mat.n_rows;
    const arma::uword n_train = X_ndim_ntrain_mat.n_cols;
    const arma::mat Ydot_ntrain_nfeature_mat = make_scaled_points_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec).t();
    const KernMatRowLayout kern_mat_row_layout =
            make_der_case_layout(der_case, static_cast<int>(n_train), static_cast<int>(n_dim));
    const arma::uword n_row = make_kept_row_vec(der_case, static_cast<int>(n_train), static_cast<int>(n_dim)).n_elem;
    arma::mat buffer_mat(n_row, n_row);
    buffer_mat.fill(arma::datum::nan);
    arma::vec scratch_vec(n_train * (n_dim + 3));
    for (arma::uword i_col = 0; i_col < n_train; ++i_col)
        kernel_case.kern_fun.calc_kmat_point_column_with_f_grad_inplace(
                kern_mat_row_layout,
                Ydot_ntrain_nfeature_mat,
                hp_gamma_vec,
                static_cast<int>(i_col),
                kernel_case.hp_kern_extra_ptr(),
                buffer_mat.memptr(),
                scratch_vec.memptr(),
                store_hp_grad_factors);
    return buffer_mat;
}

double calc_lower_err(const arma::mat& buffer_mat, const arma::mat& dense_mat) {
    double err = 0.0;
    for (arma::uword i_col = 0; i_col < buffer_mat.n_cols; ++i_col)
        for (arma::uword i_row = i_col; i_row < buffer_mat.n_rows; ++i_row)
            err = calc_max_err(err, std::fabs(buffer_mat(i_row, i_col) - dense_mat(i_row, i_col)));
    return err;
}

bool is_strict_upper_unwritten(const arma::mat& buffer_mat) {
    for (arma::uword i_col = 0; i_col < buffer_mat.n_cols; ++i_col)
        for (arma::uword i_row = 0; i_row < i_col; ++i_row)
            if (!std::isnan(buffer_mat(i_row, i_col))) return false;
    return true;
}

bool test_shape_factors(const KernelCase& kernel_case) {
    const std::string name = std::string("shape_factors: ") + kernel_case.label;
    const arma::vec rdot_norm_vec = {0.05, 0.3, 0.9, 1.7, 3.2};
    const arma::uword n_elem = rdot_norm_vec.n_elem;

    arma::vec kern_val_vec = arma::square(rdot_norm_vec);
    arma::vec kern_common_rdot_vec(n_elem), kern_common_rdot2_vec(n_elem), kern_common_rdot3_vec(n_elem);
    kernel_case.kern_fun.calc_kern_val_and_common_rdot_with_f_grad_inplace(
            kern_val_vec.memptr(),
            n_elem,
            kernel_case.hp_kern_extra_ptr(),
            kern_common_rdot_vec.memptr(),
            kern_common_rdot2_vec.memptr(),
            kern_common_rdot3_vec.memptr());

    // Without c^(rdot3) the other outputs are the same, and the values are the gradient-free loop's exactly.
    arma::vec val_without_rdot3_vec = arma::square(rdot_norm_vec);
    arma::vec kern_common_rdot_without_vec(n_elem), kern_common_rdot2_without_vec(n_elem);
    kernel_case.kern_fun.calc_kern_val_and_common_rdot_with_f_grad_inplace(
            val_without_rdot3_vec.memptr(),
            n_elem,
            kernel_case.hp_kern_extra_ptr(),
            kern_common_rdot_without_vec.memptr(),
            kern_common_rdot2_without_vec.memptr(),
            nullptr);
    arma::vec grad_free_val_vec = arma::square(rdot_norm_vec);
    kernel_case.kern_fun.calc_kern_val_inplace(grad_free_val_vec.memptr(), n_elem, kernel_case.hp_kern_extra_ptr());
    // To kTolExact: vectorized math can differ from scalar in the last bits, and these loops may vectorize differently.
    const bool is_loop_consistent = arma::approx_equal(val_without_rdot3_vec, grad_free_val_vec, "absdiff", kTolExact)
            && arma::approx_equal(kern_val_vec, grad_free_val_vec, "absdiff", kTolExact)
            && arma::approx_equal(kern_common_rdot_without_vec, kern_common_rdot_vec, "absdiff", kTolExact)
            && arma::approx_equal(kern_common_rdot2_without_vec, kern_common_rdot2_vec, "absdiff", kTolExact);

    double unfactored_err = 0.0;
    double diff_err = 0.0;
    for (arma::uword i_elem = 0; i_elem < n_elem; ++i_elem) {
        const double rdot_norm = rdot_norm_vec(i_elem);
        const double rdot_sq_norm = rdot_norm * rdot_norm;
        unfactored_err = calc_max_err(
                unfactored_err,
                calc_rel_diff(
                        kern_common_rdot_vec(i_elem),
                        kernel_case.calc_kern_common_rdot(rdot_sq_norm, kernel_case.hp_kern_extra_ptr())));
        unfactored_err = calc_max_err(
                unfactored_err,
                calc_rel_diff(
                        kern_common_rdot2_vec(i_elem),
                        kernel_case.calc_kern_common_rdot2(rdot_sq_norm, kernel_case.hp_kern_extra_ptr())));
        unfactored_err = calc_max_err(
                unfactored_err,
                calc_rel_diff(
                        kern_common_rdot3_vec(i_elem),
                        kernel_case.calc_kern_common_rdot3(rdot_sq_norm, kernel_case.hp_kern_extra_ptr())));

        // Each factor is the derivative in rdot_norm of the one before it, over rdot_norm.
        const auto calc_diff_over_rdot_norm = [&](const FactorFun factor_fun) {
            const double rdot_norm_plus = rdot_norm + kDiffStep;
            const double rdot_norm_minus = rdot_norm - kDiffStep;
            const double diff = factor_fun(rdot_norm_plus * rdot_norm_plus, kernel_case.hp_kern_extra_ptr())
                    - factor_fun(rdot_norm_minus * rdot_norm_minus, kernel_case.hp_kern_extra_ptr());
            return diff / (2.0 * kDiffStep) / rdot_norm;
        };
        diff_err = calc_max_err(
                diff_err,
                std::fabs(calc_diff_over_rdot_norm(kernel_case.calc_kern_val) - kern_common_rdot_vec(i_elem)));
        diff_err = calc_max_err(
                diff_err,
                std::fabs(calc_diff_over_rdot_norm(kernel_case.calc_kern_common_rdot) - kern_common_rdot2_vec(i_elem)));
        diff_err = calc_max_err(
                diff_err,
                std::fabs(calc_diff_over_rdot_norm(kernel_case.calc_kern_common_rdot2) - kern_common_rdot3_vec(i_elem))
                        / std::max(1.0, std::fabs(kern_common_rdot3_vec(i_elem))));
    }

    // At rdot_norm = 0 the factors are pinned: Matern 5/2's c^(rdot3) is 0 by its guard, not its singular limit.
    double zero_val = 0.0, zero_kern_common_rdot = 0.0, zero_kern_common_rdot2 = 0.0,
           zero_kern_common_rdot3 = arma::datum::nan;
    kernel_case.kern_fun.calc_kern_val_and_common_rdot_with_f_grad_inplace(
            &zero_val,
            1,
            kernel_case.hp_kern_extra_ptr(),
            &zero_kern_common_rdot,
            &zero_kern_common_rdot2,
            &zero_kern_common_rdot3);
    const bool is_zero_right = zero_val == 1.0 && zero_kern_common_rdot == -kernel_case.f_grad_diag_scale
            && zero_kern_common_rdot2 == kernel_case.kern_common_rdot2_at_zero
            && zero_kern_common_rdot3 == kernel_case.kern_common_rdot3_at_zero
            && kernel_case.kern_fun.calc_f_grad_diag_scale() == kernel_case.f_grad_diag_scale;

    // The smallest squared distance a double can hold still gives finite factors, so a near-duplicate pair forms no
    // infinity.
    double tiny_val = 5e-324, tiny_kern_common_rdot = 0.0, tiny_kern_common_rdot2 = 0.0,
           tiny_kern_common_rdot3 = arma::datum::nan;
    kernel_case.kern_fun.calc_kern_val_and_common_rdot_with_f_grad_inplace(
            &tiny_val,
            1,
            kernel_case.hp_kern_extra_ptr(),
            &tiny_kern_common_rdot,
            &tiny_kern_common_rdot2,
            &tiny_kern_common_rdot3);
    const bool is_tiny_finite = std::isfinite(tiny_val) && std::isfinite(tiny_kern_common_rdot)
            && std::isfinite(tiny_kern_common_rdot2) && std::isfinite(tiny_kern_common_rdot3);

    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "unfactored %.1e  differences %.1e", unfactored_err, diff_err);
    return report(
            name.c_str(),
            is_loop_consistent && is_zero_right && is_tiny_finite && unfactored_err <= kTolExact && diff_err <= kTolFd,
            detail);
}

// Writes the block out as the covariance it is: value-gradient and gradient-gradient entries are first and mixed
// derivatives of k(x_i, x_j).
bool test_block_differences(const KernelCase& kernel_case) {
    const std::string name = std::string("block_differences: ") + kernel_case.label;
    const int n_dim = 3;
    const arma::vec hp_gamma_vec = kernel_case.make_gamma_vec(n_dim);
    const arma::vec x_i_vec = {0.4, -0.2, 0.9};
    const arma::vec x_j_vec = {-0.1, 0.5, 0.3};
    const arma::mat K_blk_mat = build_K_blk_mat(kernel_case, x_i_vec, x_j_vec, hp_gamma_vec);

    const auto calc_kern = [&](const arma::vec& x_a_vec, const arma::vec& x_b_vec) {
        return build_K_blk_mat(kernel_case, x_a_vec, x_b_vec, hp_gamma_vec)(0, 0);
    };
    const auto calc_d_kern_d_x_a = [&](const arma::vec& x_a_vec, const arma::vec& x_b_vec, const int i_dim) {
        arma::vec x_plus_vec = x_a_vec, x_minus_vec = x_a_vec;
        x_plus_vec(i_dim) += kMixedDiffStep;
        x_minus_vec(i_dim) -= kMixedDiffStep;
        return (calc_kern(x_plus_vec, x_b_vec) - calc_kern(x_minus_vec, x_b_vec)) / (2.0 * kMixedDiffStep);
    };

    double err = std::fabs(K_blk_mat(0, 0) - calc_kern(x_i_vec, x_j_vec));
    for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
        err = calc_max_err(err, std::fabs(K_blk_mat(1 + i_dim, 0) - calc_d_kern_d_x_a(x_i_vec, x_j_vec, i_dim)));
        err = calc_max_err(err, std::fabs(K_blk_mat(0, 1 + i_dim) - calc_d_kern_d_x_a(x_j_vec, x_i_vec, i_dim)));
        for (int i_dim_col = 0; i_dim_col < n_dim; ++i_dim_col) {
            arma::vec x_plus_vec = x_j_vec, x_minus_vec = x_j_vec;
            x_plus_vec(i_dim_col) += kMixedDiffStep;
            x_minus_vec(i_dim_col) -= kMixedDiffStep;
            const double mixed_diff =
                    (calc_d_kern_d_x_a(x_i_vec, x_plus_vec, i_dim) - calc_d_kern_d_x_a(x_i_vec, x_minus_vec, i_dim))
                    / (2.0 * kMixedDiffStep);
            err = calc_max_err(err, std::fabs(K_blk_mat(1 + i_dim, 1 + i_dim_col) - mixed_diff));
        }
    }

    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "err %.1e", err);
    return report(name.c_str(), err <= kTolMixedDiff, detail);
}

bool test_point_column_fill(const KernelCase& kernel_case) {
    const std::string name = std::string("point_column_fill: ") + kernel_case.label;
    const int n_dim = 3;
    const int n_train = 5;
    const arma::mat X_ndim_ntrain_mat = make_points(n_dim, n_train);
    const arma::vec hp_gamma_vec = kernel_case.make_gamma_vec(n_dim);
    const arma::mat dense_mat = build_K_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec);

    // Each case has the rows and columns it keeps of the full matrix, and storing the factors changes none of them.
    double lower_err = 0.0;
    double stored_err = 0.0;
    bool is_upper_unwritten = true;
    for (const DerCase& der_case : kDerCases) {
        const arma::uvec idx_kept_row_vec = make_kept_row_vec(der_case, n_train, n_dim);
        const arma::mat case_mat = build_buffer_mat(
                kernel_case, X_ndim_ntrain_mat, hp_gamma_vec, /*store_hp_grad_factors=*/false, der_case);
        lower_err =
                calc_max_err(lower_err, calc_lower_err(case_mat, dense_mat.submat(idx_kept_row_vec, idx_kept_row_vec)));
        const arma::mat stored_mat = build_buffer_mat(
                kernel_case, X_ndim_ntrain_mat, hp_gamma_vec, /*store_hp_grad_factors=*/true, der_case);
        stored_err = calc_max_err(stored_err, calc_lower_err(stored_mat, case_mat));
        is_upper_unwritten = is_upper_unwritten && is_strict_upper_unwritten(case_mat);
    }
    const arma::mat buffer_mat =
            build_buffer_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec, /*store_hp_grad_factors=*/false);

    // The value-value entries are the gradient-free K.
    double value_err = 0.0;
    for (int i_train = 0; i_train < n_train; ++i_train)
        for (int j_train = 0; j_train < i_train; ++j_train) {
            const double rdot_sq_norm = calc_rdot_sq_norm(
                    kernel_case, X_ndim_ntrain_mat.col(i_train) - X_ndim_ntrain_mat.col(j_train), hp_gamma_vec);
            arma::vec kern_val_vec = {rdot_sq_norm};
            kernel_case.kern_fun.calc_kern_val_inplace(kern_val_vec.memptr(), 1, kernel_case.hp_kern_extra_ptr());
            value_err = calc_max_err(
                    value_err, std::fabs(buffer_mat(i_train * (n_dim + 1), j_train * (n_dim + 1)) - kern_val_vec(0)));
        }

    const bool pass = lower_err <= kTolExact && stored_err == 0.0 && value_err <= kTolExact && is_upper_unwritten;
    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "lower %.1e  value %.1e", lower_err, value_err);
    return report(name.c_str(), pass, detail);
}

// The factors of the pair (i_train, j_train), by their definitions.
struct PairFactors {
    double kern_common_rdot, kern_common_rdot2, kern_common_rdot3;
};

PairFactors calc_pair_factors(
        const KernelCase& kernel_case,
        const arma::mat& X_ndim_ntrain_mat,
        const arma::vec& hp_gamma_vec,
        const int i_train,
        const int j_train) {
    const double rdot_sq_norm = calc_rdot_sq_norm(
            kernel_case, X_ndim_ntrain_mat.col(i_train) - X_ndim_ntrain_mat.col(j_train), hp_gamma_vec);
    return PairFactors{
            kernel_case.calc_kern_common_rdot(rdot_sq_norm, kernel_case.hp_kern_extra_ptr()),
            kernel_case.calc_kern_common_rdot2(rdot_sq_norm, kernel_case.hp_kern_extra_ptr()),
            kernel_case.calc_kern_common_rdot3(rdot_sq_norm, kernel_case.hp_kern_extra_ptr())};
}

// Consumes the entry it checks, so what is left of the upper triangle must be unwritten.
bool take_entry(arma::mat& buffer_mat, const arma::uword i_row, const arma::uword i_col, const double expected) {
    const bool is_right =
            std::fabs(buffer_mat(i_row, i_col) - expected) <= kTolExact * std::max(1.0, std::fabs(expected));
    buffer_mat(i_row, i_col) = arma::datum::nan;
    return is_right;
}

bool test_factor_placement(const KernelCase& kernel_case) {
    const std::string name = std::string("factor_placement: ") + kernel_case.label;

    // Two worked examples, literally. Every point has its derivative, so 0, 1, 2 own rows {0, 1}, {2, 3}, {4, 5}.
    const arma::mat X_worked_ndim_ntrain_mat = {{0.0, 0.3, 1.0}};
    const arma::vec hp_gamma_worked_vec = {1.2};
    const PairFactors pair_10 = calc_pair_factors(kernel_case, X_worked_ndim_ntrain_mat, hp_gamma_worked_vec, 1, 0);
    const PairFactors pair_20 = calc_pair_factors(kernel_case, X_worked_ndim_ntrain_mat, hp_gamma_worked_vec, 2, 0);
    const PairFactors pair_21 = calc_pair_factors(kernel_case, X_worked_ndim_ntrain_mat, hp_gamma_worked_vec, 2, 1);
    arma::mat worked_mat = build_buffer_mat(
            kernel_case, X_worked_ndim_ntrain_mat, hp_gamma_worked_vec, /*store_hp_grad_factors=*/true);
    bool is_worked_right = take_entry(worked_mat, 0, 2, pair_21.kern_common_rdot);
    is_worked_right = take_entry(worked_mat, 1, 2, pair_21.kern_common_rdot3) && is_worked_right;
    is_worked_right = take_entry(worked_mat, 0, 3, pair_21.kern_common_rdot2) && is_worked_right;
    is_worked_right = take_entry(worked_mat, 0, 4, pair_10.kern_common_rdot) && is_worked_right;
    is_worked_right = take_entry(worked_mat, 1, 4, pair_20.kern_common_rdot) && is_worked_right;
    is_worked_right = take_entry(worked_mat, 2, 4, pair_10.kern_common_rdot3) && is_worked_right;
    is_worked_right = take_entry(worked_mat, 3, 4, pair_20.kern_common_rdot3) && is_worked_right;
    is_worked_right = take_entry(worked_mat, 0, 5, pair_10.kern_common_rdot2) && is_worked_right;
    is_worked_right = take_entry(worked_mat, 1, 5, pair_20.kern_common_rdot2) && is_worked_right;
    is_worked_right = is_worked_right && is_strict_upper_unwritten(worked_mat);

    // Point 2 without its derivative: rows {0, 1}, {2, 3}, {4}, and no c^(rdot3) for its pairs.
    worked_mat = build_buffer_mat(
            kernel_case,
            X_worked_ndim_ntrain_mat,
            hp_gamma_worked_vec,
            /*store_hp_grad_factors=*/true,
            {"two points", 2, 0});
    is_worked_right = take_entry(worked_mat, 0, 1, pair_21.kern_common_rdot) && is_worked_right;
    is_worked_right = take_entry(worked_mat, 0, 2, pair_21.kern_common_rdot2) && is_worked_right;
    is_worked_right = take_entry(worked_mat, 0, 3, pair_10.kern_common_rdot) && is_worked_right;
    is_worked_right = take_entry(worked_mat, 1, 3, pair_20.kern_common_rdot) && is_worked_right;
    is_worked_right = take_entry(worked_mat, 2, 3, pair_10.kern_common_rdot3) && is_worked_right;
    is_worked_right = take_entry(worked_mat, 0, 4, pair_10.kern_common_rdot2) && is_worked_right;
    is_worked_right = take_entry(worked_mat, 1, 4, pair_20.kern_common_rdot2) && is_worked_right;
    is_worked_right = is_worked_right && is_strict_upper_unwritten(worked_mat);

    // The rule, at a larger size: a point's runs start at the column numbered by the rows below its own.
    const int n_dim = 2;
    const int n_train = 5;
    const arma::mat X_ndim_ntrain_mat = make_points(n_dim, n_train);
    const arma::vec hp_gamma_vec = kernel_case.make_gamma_vec(n_dim);
    bool is_rule_right = true;
    for (const DerCase& der_case : kDerCases) {
        arma::mat buffer_mat = build_buffer_mat(
                kernel_case, X_ndim_ntrain_mat, hp_gamma_vec, /*store_hp_grad_factors=*/true, der_case);
        const int n_train_w_der = der_case.n_train_w_der > 0 ? der_case.n_train_w_der : n_train;
        const int n_dim_w_der = der_case.n_dim_w_der > 0 ? der_case.n_dim_w_der : n_dim;
        for (int j_train = 0; j_train < n_train; ++j_train) {
            const int n_below = n_train - 1 - j_train;
            const int n_below_w_der = std::max(n_train_w_der - 1 - j_train, 0);
            const int idx_col_factor = n_below + n_below_w_der * n_dim_w_der;
            for (int i_below = 0; i_below < n_below; ++i_below) {
                const PairFactors pair =
                        calc_pair_factors(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec, j_train + 1 + i_below, j_train);
                is_rule_right = take_entry(buffer_mat, i_below, idx_col_factor, pair.kern_common_rdot) && is_rule_right;
                if (j_train < n_train_w_der)
                    is_rule_right = take_entry(buffer_mat, i_below, idx_col_factor + 1, pair.kern_common_rdot2)
                            && is_rule_right;
                if (i_below < n_below_w_der)
                    is_rule_right = take_entry(buffer_mat, n_below + i_below, idx_col_factor, pair.kern_common_rdot3)
                            && is_rule_right;
            }
        }
        is_rule_right = is_rule_right && is_strict_upper_unwritten(buffer_mat);
    }

    return report(name.c_str(), is_worked_right && is_rule_right);
}

// <adjoint_blk_mat, K_blk>, differenced in each gamma_l and each of the kernel's extras, against the contraction,
// relative as its size varies. A case with a mirror checks the mirrored block's contraction instead. A point without
// derivatives has one row or column of the block: the adjoint's others, and the factors it does not need, are NaN, so a
// read of one shows.
double calc_contraction_err(
        const KernelCase& kernel_case,
        const gpflash::kernel::HpGradInputs& hp_grad_inputs,
        const int idx_point_i,
        const int idx_point_j,
        arma::mat adjoint_blk_mat) {
    const arma::vec& hp_gamma_vec = hp_grad_inputs.hp_gamma_vec;
    const arma::uword n_dim = hp_gamma_vec.n_elem;
    const arma::vec x_i_vec = hp_grad_inputs.X_ndim_ntrain_mat_ptr->col(idx_point_i);
    const arma::vec x_j_vec = hp_grad_inputs.X_ndim_ntrain_mat_ptr->col(idx_point_j);
    const arma::vec mirror_sign_vec = kernel_case.make_symmetry_spec(n_dim).mirror_sign_vec;
    const bool has_mirror = !mirror_sign_vec.is_empty();

    const arma::vec r_vec = has_mirror ? arma::vec(x_i_vec - mirror_sign_vec % x_j_vec) : arma::vec(x_i_vec - x_j_vec);
    const double rdot_sq_norm = calc_rdot_sq_norm(kernel_case, r_vec, hp_gamma_vec);
    const double kern_common_rdot = kernel_case.calc_kern_common_rdot(rdot_sq_norm, kernel_case.hp_kern_extra_ptr());
    double kern_common_rdot2 = kernel_case.calc_kern_common_rdot2(rdot_sq_norm, kernel_case.hp_kern_extra_ptr());
    double kern_common_rdot3 = kernel_case.calc_kern_common_rdot3(rdot_sq_norm, kernel_case.hp_kern_extra_ptr());
    const int n_train_w_der = hp_grad_inputs.kern_mat_row_layout.n_train_w_der;
    const bool is_i_w_der = idx_point_i < n_train_w_der, is_j_w_der = idx_point_j < n_train_w_der;
    if (!is_i_w_der && !is_j_w_der) kern_common_rdot2 = arma::datum::nan;
    if (!is_i_w_der || !is_j_w_der) kern_common_rdot3 = arma::datum::nan;
    const arma::uword n_blk_row = is_i_w_der ? adjoint_blk_mat.n_rows : 1;
    const arma::uword n_blk_col = is_j_w_der ? adjoint_blk_mat.n_cols : 1;
    const arma::mat adjoint_read_mat = adjoint_blk_mat.submat(0, 0, arma::size(n_blk_row, n_blk_col));
    adjoint_blk_mat.fill(arma::datum::nan);
    adjoint_blk_mat.submat(0, 0, arma::size(n_blk_row, n_blk_col)) = adjoint_read_mat;
    arma::vec scratch_vec(3 * n_dim);
    arma::vec contraction_vec(n_dim, arma::fill::zeros);
    arma::vec extra_contraction_vec(kernel_case.hp_kern_extra_vec.n_elem, arma::fill::zeros);
    double* extra_contraction_ptr = extra_contraction_vec.is_empty() ? nullptr : extra_contraction_vec.memptr();
    if (has_mirror)
        kernel_case.kern_fun.add_hp_grad_contribution_mirrored_with_f_grad(
                hp_grad_inputs,
                idx_point_i,
                idx_point_j,
                adjoint_blk_mat.memptr(),
                kern_common_rdot,
                kern_common_rdot2,
                kern_common_rdot3,
                mirror_sign_vec,
                scratch_vec.memptr(),
                contraction_vec.memptr(),
                extra_contraction_ptr);
    else
        kernel_case.kern_fun.add_hp_grad_contribution_with_f_grad(
                hp_grad_inputs,
                idx_point_i,
                idx_point_j,
                adjoint_blk_mat.memptr(),
                kern_common_rdot,
                kern_common_rdot2,
                kern_common_rdot3,
                scratch_vec.memptr(),
                contraction_vec.memptr(),
                extra_contraction_ptr);

    const auto calc_blk_sum = [&](const KernelCase& at_case, const arma::vec& hp_gamma_at_vec) {
        arma::mat K_blk_mat;
        if (has_mirror)
            K_blk_mat = gpflash_test::build_K_mirror_blk_mat(at_case, x_i_vec, x_j_vec, hp_gamma_at_vec);
        else
            K_blk_mat = build_K_blk_mat(at_case, x_i_vec, x_j_vec, hp_gamma_at_vec);
        return arma::accu(adjoint_read_mat % K_blk_mat.submat(0, 0, arma::size(n_blk_row, n_blk_col)));
    };
    // A step relative to each hyperparameter: gamma spans decades in test_wide_gamma_range.
    double err = 0.0;
    for (arma::uword i_dim = 0; i_dim < n_dim; ++i_dim) {
        const double hp_gamma = hp_gamma_vec(i_dim);
        const double diff = gpflash_test::calc_fd4_derivative(
                hp_gamma, gpflash_test::kFdStepGrad * hp_gamma, [&](const double hp_gamma_at) {
                    arma::vec hp_gamma_at_vec = hp_gamma_vec;
                    hp_gamma_at_vec(i_dim) = hp_gamma_at;
                    return calc_blk_sum(kernel_case, hp_gamma_at_vec);
                });
        err = calc_max_err(err, calc_rel_diff(contraction_vec(i_dim), diff));
    }
    for (arma::uword i_extra = 0; i_extra < extra_contraction_vec.n_elem; ++i_extra) {
        const double hp_extra = kernel_case.hp_kern_extra_vec(i_extra);
        const double diff = gpflash_test::calc_fd4_derivative(
                hp_extra, gpflash_test::kFdStepGrad * hp_extra, [&](const double hp_extra_at) {
                    KernelCase at_case = kernel_case;
                    at_case.hp_kern_extra_vec(i_extra) = hp_extra_at;
                    return calc_blk_sum(at_case, hp_gamma_vec);
                });
        err = calc_max_err(err, calc_rel_diff(extra_contraction_vec(i_extra), diff));
    }
    return err;
}

bool test_block_contraction(const KernelCase& kernel_case) {
    const std::string name = std::string("block_contraction: ") + kernel_case.label;
    const int n_dim = 3;
    const int n_train = 4;
    const arma::mat X_ndim_ntrain_mat = make_points(n_dim, n_train);
    const gpflash::kernel::HpGradInputs hp_grad_inputs = make_hp_grad_inputs(
            kernel_case,
            X_ndim_ntrain_mat,
            kernel_case.make_gamma_vec(n_dim),
            make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/true));

    // A general adjoint block: nothing here is symmetric, which is what Psi's blocks are like.
    const arma::mat adjoint_blk_mat = make_points(n_dim + 1, n_dim + 1) + 0.3;

    // The nugget term's adjoint block: zero but for one row, a value row and a derivative row in turn.
    arma::mat adjoint_f_val_row_mat(n_dim + 1, n_dim + 1, arma::fill::zeros);
    adjoint_f_val_row_mat.row(0) = adjoint_blk_mat.row(1);
    arma::mat adjoint_f_der_row_mat(n_dim + 1, n_dim + 1, arma::fill::zeros);
    adjoint_f_der_row_mat.row(2) = adjoint_blk_mat.row(3);

    double err = 0.0;
    err = calc_max_err(err, calc_contraction_err(kernel_case, hp_grad_inputs, 2, 0, adjoint_blk_mat));
    err = calc_max_err(err, calc_contraction_err(kernel_case, hp_grad_inputs, 0, 2, adjoint_blk_mat));
    err = calc_max_err(err, calc_contraction_err(kernel_case, hp_grad_inputs, 3, 1, adjoint_f_val_row_mat));
    err = calc_max_err(err, calc_contraction_err(kernel_case, hp_grad_inputs, 1, 3, adjoint_f_der_row_mat));
    // A mirrored block on the diagonal is a function of the hyperparameters too.
    if (!kernel_case.mirror_sign_vec.is_empty())
        err = calc_max_err(err, calc_contraction_err(kernel_case, hp_grad_inputs, 2, 2, adjoint_blk_mat));

    // Points 0 and 1 with derivatives in the first two inputs: a pair of them, one of them on either side of a point
    // without, and two points without.
    const gpflash::kernel::HpGradInputs partial_inputs = make_hp_grad_inputs(
            kernel_case,
            X_ndim_ntrain_mat,
            kernel_case.make_gamma_vec(n_dim),
            make_der_case_layout({"some of both", 2, 2}, n_train, n_dim));
    const arma::mat adjoint_partial_blk_mat = make_points(3, 3) + 0.3;
    for (const std::pair<int, int>& pair :
         {std::make_pair(1, 0), std::make_pair(2, 0), std::make_pair(0, 2), std::make_pair(3, 2)})
        err = calc_max_err(
                err,
                calc_contraction_err(kernel_case, partial_inputs, pair.first, pair.second, adjoint_partial_blk_mat));
    if (!kernel_case.mirror_sign_vec.is_empty())
        for (const int i_train : {1, 3})
            err = calc_max_err(
                    err, calc_contraction_err(kernel_case, partial_inputs, i_train, i_train, adjoint_partial_blk_mat));

    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "err %.1e", err);
    return report(name.c_str(), err <= kTolReferenceImpl, detail);
}

// Duplicate points give rdot_norm = 0 off the diagonal. Each stage must stay finite, and match the block's limit.
bool test_duplicate_points(const KernelCase& kernel_case) {
    const std::string name = std::string("duplicate_points: ") + kernel_case.label;
    const int n_dim = 2;
    const arma::mat X_ndim_ntrain_mat = {{0.1, 0.1, 0.8}, {0.4, 0.4, -0.2}};
    const arma::vec hp_gamma_vec = kernel_case.make_gamma_vec(n_dim);

    const arma::mat buffer_mat =
            build_buffer_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec, /*store_hp_grad_factors=*/true);
    arma::mat K_blk_mat(n_dim + 1, n_dim + 1);
    for (int i_col = 0; i_col <= n_dim; ++i_col)
        for (int i_row = 0; i_row <= n_dim; ++i_row) K_blk_mat(i_row, i_col) = buffer_mat(3 + i_row, i_col);
    arma::mat K_blk_limit_mat(n_dim + 1, n_dim + 1, arma::fill::zeros);
    K_blk_limit_mat(0, 0) = 1.0;
    const arma::vec d_hr_d_r_vec =
            gpflash_test::calc_d_hr_d_r_vec(kernel_case, arma::zeros<arma::vec>(n_dim), hp_gamma_vec);
    for (int i_dim = 0; i_dim < n_dim; ++i_dim)
        K_blk_limit_mat(1 + i_dim, 1 + i_dim) = kernel_case.f_grad_diag_scale * d_hr_d_r_vec(i_dim);
    const bool is_block_right = arma::approx_equal(K_blk_mat, K_blk_limit_mat, "absdiff", kTolExact);

    // The contraction at r_vec = 0 is the derivative of the diagonal block against the adjoint block's diagonal.
    const gpflash::kernel::HpGradInputs hp_grad_inputs = make_hp_grad_inputs(
            kernel_case,
            X_ndim_ntrain_mat,
            hp_gamma_vec,
            make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/true));
    const arma::mat adjoint_blk_mat = make_points(n_dim + 1, n_dim + 1) + 0.3;
    double zero_val = 0.0, kern_common_rdot = 0.0, kern_common_rdot2 = 0.0, kern_common_rdot3 = 0.0;
    kernel_case.kern_fun.calc_kern_val_and_common_rdot_with_f_grad_inplace(
            &zero_val, 1, kernel_case.hp_kern_extra_ptr(), &kern_common_rdot, &kern_common_rdot2, &kern_common_rdot3);
    arma::vec scratch_vec(3 * n_dim);
    arma::vec contraction_vec(n_dim, arma::fill::zeros);
    kernel_case.kern_fun.add_hp_grad_contribution_with_f_grad(
            hp_grad_inputs,
            1,
            0,
            adjoint_blk_mat.memptr(),
            kern_common_rdot,
            kern_common_rdot2,
            kern_common_rdot3,
            scratch_vec.memptr(),
            contraction_vec.memptr(),
            /*d_mll_d_hp_kern_extra_ptr=*/nullptr);
    arma::vec expected_vec(n_dim);
    for (int i_dim = 0; i_dim < n_dim; ++i_dim)
        expected_vec(i_dim) = 2.0 * K_blk_limit_mat(1 + i_dim, 1 + i_dim) / hp_gamma_vec(i_dim)
                * adjoint_blk_mat(1 + i_dim, 1 + i_dim);
    const bool is_contraction_right =
            contraction_vec.is_finite() && arma::approx_equal(contraction_vec, expected_vec, "absdiff", kTolExact);

    return report(name.c_str(), is_block_right && is_contraction_right);
}

bool test_post_cross_covariance(const KernelCase& kernel_case) {
    const std::string name = std::string("post_cross_covariance: ") + kernel_case.label;
    const int n_dim = 3;
    const int n_train = 4;
    const int n_post = 3;
    const int n_row_per_point = n_dim + 1;
    const arma::mat X_ndim_ntrain_mat = make_points(n_dim, n_train);
    const arma::mat X_ndim_npost_mat = make_points(n_dim, n_post) * 0.8 + 0.15;
    const arma::vec hp_gamma_vec = kernel_case.make_gamma_vec(n_dim);
    const arma::mat Ydot_ntrain_nfeature_mat = make_scaled_points_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec).t();
    const KernMatRowLayout kern_mat_row_layout = make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/true);
    const arma::mat Ydot_nfeature_npost_mat = make_scaled_points_mat(kernel_case, X_ndim_npost_mat, hp_gamma_vec);

    arma::mat kern_common_rdot_ntrain_npost_mat, kern_common_rdot2_ntrain_npost_mat;
    const arma::mat K_nrow_npost_mat = kernel_case.kern_fun.calc_cross_kern_with_f_grad_mat(
            kern_mat_row_layout,
            Ydot_ntrain_nfeature_mat,
            Ydot_nfeature_npost_mat,
            hp_gamma_vec,
            kernel_case.hp_kern_extra_ptr(),
            &kern_common_rdot_ntrain_npost_mat,
            &kern_common_rdot2_ntrain_npost_mat);

    double diff_err = 0.0;
    double batch_err = 0.0;
    for (int i_post = 0; i_post < n_post; ++i_post) {
        const arma::vec x_post_vec = X_ndim_npost_mat.col(i_post);
        arma::vec kern_common_rdot_vec, kern_common_rdot2_vec;
        const arma::vec kern_post_vec = kernel_case.kern_fun.calc_cross_kern_with_f_grad_vec(
                kern_mat_row_layout,
                Ydot_ntrain_nfeature_mat,
                Ydot_nfeature_npost_mat.col(i_post),
                hp_gamma_vec,
                kernel_case.hp_kern_extra_ptr(),
                &kern_common_rdot_vec,
                &kern_common_rdot2_vec);
        batch_err = calc_max_err(batch_err, calc_max_abs_diff(kern_post_vec, K_nrow_npost_mat.col(i_post)));
        batch_err = calc_max_err(
                batch_err, calc_max_abs_diff(kern_common_rdot_vec, kern_common_rdot_ntrain_npost_mat.col(i_post)));
        batch_err = calc_max_err(
                batch_err, calc_max_abs_diff(kern_common_rdot2_vec, kern_common_rdot2_ntrain_npost_mat.col(i_post)));

        for (int i_train = 0; i_train < n_train; ++i_train) {
            const arma::vec x_train_vec = X_ndim_ntrain_mat.col(i_train);
            const auto calc_kern = [&](const arma::vec& x_vec) {
                return kernel_case.calc_kern_val(
                        calc_rdot_sq_norm(kernel_case, x_post_vec - x_vec, hp_gamma_vec),
                        kernel_case.hp_kern_extra_ptr());
            };
            diff_err = calc_max_err(
                    diff_err, std::fabs(kern_post_vec(i_train * n_row_per_point) - calc_kern(x_train_vec)));
            for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
                arma::vec x_plus_vec = x_train_vec, x_minus_vec = x_train_vec;
                x_plus_vec(i_dim) += kDiffStep;
                x_minus_vec(i_dim) -= kDiffStep;
                const double diff = (calc_kern(x_plus_vec) - calc_kern(x_minus_vec)) / (2.0 * kDiffStep);
                diff_err =
                        calc_max_err(diff_err, std::fabs(kern_post_vec(i_train * n_row_per_point + 1 + i_dim) - diff));
            }
        }
    }

    // Without the optional outputs, the same matrix.
    const arma::mat K_no_outputs_mat = kernel_case.kern_fun.calc_cross_kern_with_f_grad_mat(
            kern_mat_row_layout,
            Ydot_ntrain_nfeature_mat,
            Ydot_nfeature_npost_mat,
            hp_gamma_vec,
            kernel_case.hp_kern_extra_ptr(),
            nullptr,
            nullptr);
    const bool is_no_outputs_right = arma::approx_equal(K_no_outputs_mat, K_nrow_npost_mat, "absdiff", kTolExact);

    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "differences %.1e  batch %.1e", diff_err, batch_err);
    return report(name.c_str(), diff_err <= kTolFd && batch_err <= kTolExact && is_no_outputs_right, detail);
}

// (d(k_*)/d(x'))^T lin_sol_vec at one query against differences of lin_sol_vec^T k_*, relative as its size varies.
double calc_x_post_diff_err(
        const KernelCase& kernel_case,
        const arma::mat& X_ndim_ntrain_mat,
        const arma::vec& x_post_vec,
        const arma::vec& hp_gamma_vec,
        const arma::vec& lin_sol_vec) {
    const KernelBase& kern_fun = kernel_case.kern_fun;
    const arma::mat Ydot_ntrain_nfeature_mat = make_scaled_points_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec).t();
    const KernMatRowLayout kern_mat_row_layout = make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/true);
    const auto calc_lin_sol_kern_prod = [&](const arma::vec& x_vec) {
        const arma::vec ydot_vec = make_scaled_points_mat(kernel_case, x_vec, hp_gamma_vec);
        return arma::dot(
                lin_sol_vec,
                kern_fun.calc_cross_kern_with_f_grad_vec(
                        kern_mat_row_layout,
                        Ydot_ntrain_nfeature_mat,
                        ydot_vec,
                        hp_gamma_vec,
                        kernel_case.hp_kern_extra_ptr(),
                        nullptr,
                        nullptr));
    };

    const arma::vec ydot_post_vec = make_scaled_points_mat(kernel_case, x_post_vec, hp_gamma_vec);
    arma::vec kern_common_rdot_vec, kern_common_rdot2_vec;
    kern_fun.calc_cross_kern_with_f_grad_vec(
            kern_mat_row_layout,
            Ydot_ntrain_nfeature_mat,
            ydot_post_vec,
            hp_gamma_vec,
            kernel_case.hp_kern_extra_ptr(),
            &kern_common_rdot_vec,
            &kern_common_rdot2_vec);
    const arma::vec d_kern_sum_vec = kern_fun.calc_d_kern_sum_d_x_post_with_f_grad(
            kern_mat_row_layout,
            Ydot_ntrain_nfeature_mat,
            ydot_post_vec,
            hp_gamma_vec,
            kern_common_rdot_vec,
            kern_common_rdot2_vec,
            lin_sol_vec);

    double err = 0.0;
    for (arma::uword i_dim = 0; i_dim < x_post_vec.n_elem; ++i_dim) {
        arma::vec x_plus_vec = x_post_vec, x_minus_vec = x_post_vec;
        x_plus_vec(i_dim) += kDiffStep;
        x_minus_vec(i_dim) -= kDiffStep;
        const double diff =
                (calc_lin_sol_kern_prod(x_plus_vec) - calc_lin_sol_kern_prod(x_minus_vec)) / (2.0 * kDiffStep);
        err = calc_max_err(err, calc_rel_diff(d_kern_sum_vec(i_dim), diff));
    }
    return err;
}

// The batch against the single query, column by column. lin_sol_nrow_npost_mat is one solve per query, or the single
// column every query shares.
double calc_x_post_batch_err(
        const KernelCase& kernel_case,
        const arma::mat& X_ndim_ntrain_mat,
        const arma::mat& X_ndim_npost_mat,
        const arma::vec& hp_gamma_vec,
        const arma::mat& lin_sol_nrow_npost_mat) {
    const KernelBase& kern_fun = kernel_case.kern_fun;
    const arma::mat Ydot_ntrain_nfeature_mat = make_scaled_points_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec).t();
    const KernMatRowLayout kern_mat_row_layout = make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/true);
    const arma::mat Ydot_nfeature_ntrain_mat = Ydot_ntrain_nfeature_mat.t();
    const arma::mat Ydot_nfeature_npost_mat = make_scaled_points_mat(kernel_case, X_ndim_npost_mat, hp_gamma_vec);

    arma::mat kern_common_rdot_ntrain_npost_mat, kern_common_rdot2_ntrain_npost_mat;
    kern_fun.calc_cross_kern_with_f_grad_mat(
            kern_mat_row_layout,
            Ydot_ntrain_nfeature_mat,
            Ydot_nfeature_npost_mat,
            hp_gamma_vec,
            kernel_case.hp_kern_extra_ptr(),
            &kern_common_rdot_ntrain_npost_mat,
            &kern_common_rdot2_ntrain_npost_mat);
    const arma::mat batch_mat = kern_fun.calc_d_kern_sum_d_x_post_with_f_grad_batch(
            kern_mat_row_layout,
            Ydot_ntrain_nfeature_mat,
            Ydot_nfeature_ntrain_mat,
            Ydot_nfeature_npost_mat,
            hp_gamma_vec,
            kern_common_rdot_ntrain_npost_mat,
            kern_common_rdot2_ntrain_npost_mat,
            lin_sol_nrow_npost_mat);

    double err = 0.0;
    for (arma::uword i_post = 0; i_post < X_ndim_npost_mat.n_cols; ++i_post) {
        const arma::vec single_vec = kern_fun.calc_d_kern_sum_d_x_post_with_f_grad(
                kern_mat_row_layout,
                Ydot_ntrain_nfeature_mat,
                Ydot_nfeature_npost_mat.col(i_post),
                hp_gamma_vec,
                kern_common_rdot_ntrain_npost_mat.col(i_post),
                kern_common_rdot2_ntrain_npost_mat.col(i_post),
                lin_sol_nrow_npost_mat.col(lin_sol_nrow_npost_mat.n_cols == 1 ? 0 : i_post));
        err = calc_max_err(err, calc_max_abs_diff(single_vec, batch_mat.col(i_post)));
    }
    return err;
}

bool test_x_post_contraction(const KernelCase& kernel_case) {
    const std::string name = std::string("x_post_contraction: ") + kernel_case.label;
    const int n_dim = 3;
    const int n_train = 4;
    const int n_post = 3;
    const int n_row_per_point = n_dim + 1;
    const KernelBase& kern_fun = kernel_case.kern_fun;
    const arma::mat X_ndim_ntrain_mat = make_points(n_dim, n_train);
    const arma::mat X_ndim_npost_mat = make_points(n_dim, n_post) * 0.8 + 0.15;
    const arma::vec hp_gamma_vec = kernel_case.make_gamma_vec(n_dim);
    const arma::mat Ydot_ntrain_nfeature_mat = make_scaled_points_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec).t();
    const KernMatRowLayout kern_mat_row_layout = make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/true);
    const arma::mat Ydot_nfeature_npost_mat = make_scaled_points_mat(kernel_case, X_ndim_npost_mat, hp_gamma_vec);
    const arma::mat lin_sol_nrow_npost_mat = make_points(n_post, n_train * n_row_per_point).t();

    arma::mat kern_common_rdot_ntrain_npost_mat, kern_common_rdot2_ntrain_npost_mat;
    kern_fun.calc_cross_kern_with_f_grad_mat(
            kern_mat_row_layout,
            Ydot_ntrain_nfeature_mat,
            Ydot_nfeature_npost_mat,
            hp_gamma_vec,
            kernel_case.hp_kern_extra_ptr(),
            &kern_common_rdot_ntrain_npost_mat,
            &kern_common_rdot2_ntrain_npost_mat);

    double diff_err = 0.0;
    for (int i_post = 0; i_post < n_post; ++i_post)
        diff_err = calc_max_err(
                diff_err,
                calc_x_post_diff_err(
                        kernel_case,
                        X_ndim_ntrain_mat,
                        X_ndim_npost_mat.col(i_post),
                        hp_gamma_vec,
                        lin_sol_nrow_npost_mat.col(i_post)));
    double batch_err = calc_x_post_batch_err(
            kernel_case, X_ndim_ntrain_mat, X_ndim_npost_mat, hp_gamma_vec, lin_sol_nrow_npost_mat);
    batch_err = calc_max_err(
            batch_err,
            calc_x_post_batch_err(
                    kernel_case, X_ndim_ntrain_mat, X_ndim_npost_mat, hp_gamma_vec, lin_sol_nrow_npost_mat.col(0)));

    // With nothing on the derivative rows it is the gradient-free sum, q_vec = lin_sol_val_vec .* c^(rdot).
    arma::vec lin_sol_val_only_vec(n_train * n_row_per_point, arma::fill::zeros);
    arma::vec q_vec(n_train);
    for (int i_train = 0; i_train < n_train; ++i_train) {
        const double lin_sol_val = lin_sol_nrow_npost_mat(i_train * n_row_per_point, 0);
        lin_sol_val_only_vec(i_train * n_row_per_point) = lin_sol_val;
        q_vec(i_train) = lin_sol_val * kern_common_rdot_ntrain_npost_mat(i_train, 0);
    }
    const arma::vec reduced_vec = kern_fun.calc_d_kern_sum_d_x_post_with_f_grad(
            kern_mat_row_layout,
            Ydot_ntrain_nfeature_mat,
            Ydot_nfeature_npost_mat.col(0),
            hp_gamma_vec,
            kern_common_rdot_ntrain_npost_mat.col(0),
            kern_common_rdot2_ntrain_npost_mat.col(0),
            lin_sol_val_only_vec);
    const arma::vec grad_free_vec = kern_fun.calc_kern_q_Hr_prod_vec(
            Ydot_ntrain_nfeature_mat, Ydot_nfeature_npost_mat.col(0), hp_gamma_vec, q_vec);
    const double limit_err = calc_max_abs_diff(reduced_vec, grad_free_vec);

    const bool pass = diff_err <= kTolFd && batch_err <= gpflash_test::kTolAltPath && limit_err <= kTolExact;
    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "differences %.1e  batch %.1e  limit %.1e", diff_err, batch_err, limit_err);
    return report(name.c_str(), pass, detail);
}

// A batch large enough to run its queries on threads, each query against its own serial evaluation.
bool test_threaded_batch(const KernelCase& kernel_case) {
    const std::string name = std::string("threaded_batch: ") + kernel_case.label;
    const int n_dim = 3;
    const int n_train = 12;
    const int n_post = 1000;
    const int n_row = n_train * (n_dim + 1);
    if (n_row * n_post < 2 * gpflash::PERF_OMP_POST_ENTRY_PER_THREAD)
        return report(name.c_str(), false, "the batch is serial");
    const KernelBase& kern_fun = kernel_case.kern_fun;
    const arma::mat X_ndim_ntrain_mat = make_points(n_dim, n_train);
    const arma::mat X_ndim_npost_mat = make_points(n_dim, n_post) * 0.8 + 0.15;
    const arma::mat lin_sol_nrow_npost_mat = make_points(n_row, n_post);
    const arma::vec hp_gamma_vec = kernel_case.make_gamma_vec(n_dim);
    const arma::mat Ydot_ntrain_nfeature_mat = make_scaled_points_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec).t();
    const KernMatRowLayout kern_mat_row_layout = make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/true);
    const arma::mat Ydot_nfeature_npost_mat = make_scaled_points_mat(kernel_case, X_ndim_npost_mat, hp_gamma_vec);

    // No outputs, so the factors go to each thread's scratch.
    const arma::mat K_nrow_npost_mat = kern_fun.calc_cross_kern_with_f_grad_mat(
            kern_mat_row_layout,
            Ydot_ntrain_nfeature_mat,
            Ydot_nfeature_npost_mat,
            hp_gamma_vec,
            kernel_case.hp_kern_extra_ptr(),
            nullptr,
            nullptr);
    double kern_err = 0.0;
    for (int i_post = 0; i_post < n_post; ++i_post)
        kern_err = calc_max_err(
                kern_err,
                calc_max_abs_diff(
                        K_nrow_npost_mat.col(i_post),
                        kern_fun.calc_cross_kern_with_f_grad_vec(
                                kern_mat_row_layout,
                                Ydot_ntrain_nfeature_mat,
                                Ydot_nfeature_npost_mat.col(i_post),
                                hp_gamma_vec,
                                kernel_case.hp_kern_extra_ptr(),
                                nullptr,
                                nullptr)));

    double batch_err = calc_x_post_batch_err(
            kernel_case, X_ndim_ntrain_mat, X_ndim_npost_mat, hp_gamma_vec, lin_sol_nrow_npost_mat);
    batch_err = calc_max_err(
            batch_err,
            calc_x_post_batch_err(
                    kernel_case, X_ndim_ntrain_mat, X_ndim_npost_mat, hp_gamma_vec, lin_sol_nrow_npost_mat.col(0)));

    const bool pass = kern_err <= kTolExact && batch_err <= gpflash_test::kTolAltPath;
    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "cross-covariance %.1e  gradient %.1e", kern_err, batch_err);
    return report(name.c_str(), pass, detail);
}

// A partial model's k_* is the full one's kept rows, and its contraction the full one's with zeros on the others.
bool test_partial_post(const KernelCase& kernel_case) {
    const std::string name = std::string("partial_post: ") + kernel_case.label;
    const int n_dim = 3;
    const int n_train = 5;
    const int n_post = 3;
    const KernelBase& kern_fun = kernel_case.kern_fun;
    const arma::mat X_ndim_ntrain_mat = make_points(n_dim, n_train);
    const arma::vec hp_gamma_vec = kernel_case.make_gamma_vec(n_dim);
    const arma::mat Ydot_ntrain_nfeature_mat = make_scaled_points_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec).t();
    const arma::mat Ydot_nfeature_npost_mat =
            make_scaled_points_mat(kernel_case, make_points(n_dim, n_post) * 0.8 + 0.15, hp_gamma_vec);

    const auto calc_cross_kern_mat =
            [&](const DerCase& der_case, arma::mat& kern_common_rdot_mat, arma::mat& kern_common_rdot2_mat) {
                return kern_fun.calc_cross_kern_with_f_grad_mat(
                        make_der_case_layout(der_case, n_train, n_dim),
                        Ydot_ntrain_nfeature_mat,
                        Ydot_nfeature_npost_mat,
                        hp_gamma_vec,
                        kernel_case.hp_kern_extra_ptr(),
                        &kern_common_rdot_mat,
                        &kern_common_rdot2_mat);
            };
    const auto calc_contraction_mat = [&](const DerCase& der_case,
                                          const arma::mat& kern_common_rdot_mat,
                                          const arma::mat& kern_common_rdot2_mat,
                                          const arma::mat& lin_sol_mat) {
        return kern_fun.calc_d_kern_sum_d_x_post_with_f_grad_batch(
                make_der_case_layout(der_case, n_train, n_dim),
                Ydot_ntrain_nfeature_mat,
                arma::mat(Ydot_ntrain_nfeature_mat.t()),
                Ydot_nfeature_npost_mat,
                hp_gamma_vec,
                kern_common_rdot_mat,
                kern_common_rdot2_mat,
                lin_sol_mat);
    };
    arma::mat kern_common_rdot_mat, kern_common_rdot2_mat;
    const arma::mat K_full_mat = calc_cross_kern_mat(kDerCases[0], kern_common_rdot_mat, kern_common_rdot2_mat);

    double cross_err = 0.0;
    double contraction_err = 0.0;
    for (const DerCase& der_case : kDerCases) {
        const arma::uvec idx_kept_row_vec = make_kept_row_vec(der_case, n_train, n_dim);
        arma::mat case_common_rdot_mat, case_common_rdot2_mat;
        const arma::mat K_case_mat = calc_cross_kern_mat(der_case, case_common_rdot_mat, case_common_rdot2_mat);
        if (K_case_mat.n_rows != idx_kept_row_vec.n_elem) return report(name.c_str(), false, "row count");
        cross_err = calc_max_err(cross_err, calc_max_abs_diff(K_case_mat, K_full_mat.rows(idx_kept_row_vec)));

        const arma::mat lin_sol_case_mat = make_points(n_post, static_cast<int>(idx_kept_row_vec.n_elem)).t();
        arma::mat lin_sol_full_mat(K_full_mat.n_rows, n_post, arma::fill::zeros);
        lin_sol_full_mat.rows(idx_kept_row_vec) = lin_sol_case_mat;
        contraction_err = calc_max_err(
                contraction_err,
                calc_max_abs_diff(
                        calc_contraction_mat(der_case, case_common_rdot_mat, case_common_rdot2_mat, lin_sol_case_mat),
                        calc_contraction_mat(
                                kDerCases[0], kern_common_rdot_mat, kern_common_rdot2_mat, lin_sol_full_mat)));
    }

    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "cross-covariance %.1e  contraction %.1e", cross_err, contraction_err);
    return report(name.c_str(), cross_err <= kTolExact && contraction_err <= gpflash_test::kTolAltPath, detail);
}

bool test_diag_derivative(const KernelCase& kernel_case) {
    const std::string name = std::string("diag_derivative: ") + kernel_case.label;
    const int n_dim = 2;
    const int n_train = 3;
    const arma::mat X_ndim_ntrain_mat = make_points(n_dim, n_train);
    const arma::vec hp_gamma_vec = kernel_case.make_gamma_vec(n_dim);

    const gpflash::kernel::HpGradInputs f_grad_inputs = make_hp_grad_inputs(
            kernel_case,
            X_ndim_ntrain_mat,
            hp_gamma_vec,
            make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/true));
    const arma::mat d_kern_diag_d_hp_gamma_nrow_ndim_mat =
            kernel_case.kern_fun.calc_d_kern_diag_d_hp_gamma_mat(f_grad_inputs);

    // Against differences of the dense diagonal.
    double err = 0.0;
    bool is_shape_right =
            d_kern_diag_d_hp_gamma_nrow_ndim_mat.n_rows == 9 && d_kern_diag_d_hp_gamma_nrow_ndim_mat.n_cols == 2;
    for (int i_dim = 0; is_shape_right && i_dim < n_dim; ++i_dim) {
        arma::vec gamma_plus_vec = hp_gamma_vec, gamma_minus_vec = hp_gamma_vec;
        gamma_plus_vec(i_dim) += kDiffStep;
        gamma_minus_vec(i_dim) -= kDiffStep;
        const arma::vec diff_vec = (arma::vec(build_K_mat(kernel_case, X_ndim_ntrain_mat, gamma_plus_vec).diag())
                                    - arma::vec(build_K_mat(kernel_case, X_ndim_ntrain_mat, gamma_minus_vec).diag()))
                / (2.0 * kDiffStep);
        err = calc_max_err(err, calc_max_abs_diff(d_kern_diag_d_hp_gamma_nrow_ndim_mat.col(i_dim), diff_vec));
    }

    // The extras move the diagonal of Periodic alone. Its amplitudes are the case's first n_dim extras.
    const arma::mat d_kern_diag_d_hp_kern_extra_nrow_nextra_mat =
            kernel_case.kern_fun.calc_d_kern_diag_d_hp_kern_extra_mat(f_grad_inputs);
    if (!kernel_case.is_periodic())
        is_shape_right = is_shape_right && d_kern_diag_d_hp_kern_extra_nrow_nextra_mat.is_empty();
    for (int i_extra = 0; kernel_case.is_periodic() && i_extra < n_dim; ++i_extra) {
        KernelCase plus_case = kernel_case, minus_case = kernel_case;
        plus_case.hp_kern_extra_vec(i_extra) += kDiffStep;
        minus_case.hp_kern_extra_vec(i_extra) -= kDiffStep;
        const arma::vec diff_vec = (arma::vec(build_K_mat(plus_case, X_ndim_ntrain_mat, hp_gamma_vec).diag())
                                    - arma::vec(build_K_mat(minus_case, X_ndim_ntrain_mat, hp_gamma_vec).diag()))
                / (2.0 * kDiffStep);
        err = calc_max_err(err, calc_max_abs_diff(d_kern_diag_d_hp_kern_extra_nrow_nextra_mat.col(i_extra), diff_vec));
    }

    const gpflash::kernel::HpGradInputs no_f_grad_inputs = make_hp_grad_inputs(
            kernel_case,
            X_ndim_ntrain_mat,
            hp_gamma_vec,
            make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/false));
    const bool is_grad_free_empty = kernel_case.kern_fun.calc_d_kern_diag_d_hp_gamma_mat(no_f_grad_inputs).is_empty()
            && kernel_case.kern_fun.calc_d_kern_diag_d_hp_kern_extra_mat(no_f_grad_inputs).is_empty();

    return report(name.c_str(), is_shape_right && err <= kTolFd && is_grad_free_empty);
}

// One point has only its diagonal block, and one dimension the smallest block with a gradient.
bool test_small_sizes(const KernelCase& kernel_case) {
    const std::string name = std::string("small_sizes: ") + kernel_case.label;
    const arma::mat X_one_point_ndim_ntrain_mat = make_points(3, 1);
    const arma::vec gamma_3_vec = kernel_case.make_gamma_vec(3);
    const arma::mat one_point_mat =
            build_buffer_mat(kernel_case, X_one_point_ndim_ntrain_mat, gamma_3_vec, /*store_hp_grad_factors=*/true);
    const bool is_one_point_right =
            calc_lower_err(one_point_mat, build_K_mat(kernel_case, X_one_point_ndim_ntrain_mat, gamma_3_vec))
                    <= kTolExact
            && is_strict_upper_unwritten(one_point_mat);

    const arma::mat X_ndim_ntrain_mat = make_points(1, 4);
    const arma::vec hp_gamma_vec = kernel_case.make_gamma_vec(1);
    const arma::mat buffer_mat =
            build_buffer_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec, /*store_hp_grad_factors=*/false);
    const double fill_err = calc_lower_err(buffer_mat, build_K_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec));

    const gpflash::kernel::HpGradInputs hp_grad_inputs = make_hp_grad_inputs(
            kernel_case,
            X_ndim_ntrain_mat,
            hp_gamma_vec,
            make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/true));
    const double contraction_err = calc_contraction_err(kernel_case, hp_grad_inputs, 2, 1, make_points(2, 2) + 0.3);
    const arma::vec x_post_vec = {0.2};
    const double x_post_err =
            calc_x_post_diff_err(kernel_case, X_ndim_ntrain_mat, x_post_vec, hp_gamma_vec, make_points(1, 8).t());

    // The query paths at each edge, a single and a batch.
    const arma::mat X_post_one_dim_mat = {{0.2, -0.3}};
    const double batch_err = calc_x_post_batch_err(
            kernel_case, X_ndim_ntrain_mat, X_post_one_dim_mat, hp_gamma_vec, make_points(2, 8).t());
    const arma::vec x_post_one_point_vec = X_one_point_ndim_ntrain_mat.col(0) + 0.1;
    const double one_point_x_post_err = calc_x_post_diff_err(
            kernel_case, X_one_point_ndim_ntrain_mat, x_post_one_point_vec, gamma_3_vec, make_points(1, 4).t());

    const bool pass = is_one_point_right && fill_err <= kTolExact && contraction_err <= kTolReferenceImpl
            && x_post_err <= kTolFd && batch_err <= gpflash_test::kTolAltPath && one_point_x_post_err <= kTolFd;
    return report(name.c_str(), pass);
}

// At a training point, k_* holds k = 1 and no first derivative, and its derivative in x' still has its value.
bool test_query_on_training_point(const KernelCase& kernel_case) {
    const std::string name = std::string("query_on_training_point: ") + kernel_case.label;
    const int n_dim = 2;
    const int n_train = 3;
    const int n_row_per_point = n_dim + 1;
    const arma::mat X_ndim_ntrain_mat = make_points(n_dim, n_train);
    const arma::vec hp_gamma_vec = kernel_case.make_gamma_vec(n_dim);
    const arma::mat Ydot_ntrain_nfeature_mat = make_scaled_points_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec).t();
    const KernMatRowLayout kern_mat_row_layout = make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/true);
    const arma::vec x_post_vec = X_ndim_ntrain_mat.col(1);
    const arma::vec ydot_post_vec = make_scaled_points_mat(kernel_case, x_post_vec, hp_gamma_vec);
    const arma::vec kern_post_vec = kernel_case.kern_fun.calc_cross_kern_with_f_grad_vec(
            kern_mat_row_layout,
            Ydot_ntrain_nfeature_mat,
            ydot_post_vec,
            hp_gamma_vec,
            kernel_case.hp_kern_extra_ptr(),
            nullptr,
            nullptr);

    bool is_point_right = kern_post_vec(n_row_per_point) == 1.0;
    for (int i_dim = 0; i_dim < n_dim; ++i_dim)
        is_point_right = is_point_right && std::fabs(kern_post_vec(n_row_per_point + 1 + i_dim)) <= kTolExact;
    const double diff_err = calc_x_post_diff_err(
            kernel_case, X_ndim_ntrain_mat, x_post_vec, hp_gamma_vec, make_points(1, n_train * n_row_per_point).t());

    return report(name.c_str(), is_point_right && diff_err <= kTolFd);
}

// A pair just apart stays finite and accurate. Matern 5/2's c^(rdot3) is large here, and its term is still tiny.
bool test_near_duplicate_pair(const KernelCase& kernel_case) {
    const std::string name = std::string("near_duplicate_pair: ") + kernel_case.label;
    const int n_dim = 2;
    const arma::mat X_ndim_ntrain_mat = {{0.1, 0.1 + 1e-7, 0.8}, {0.4, 0.4 - 1e-7, -0.2}};
    const arma::vec hp_gamma_vec = kernel_case.make_gamma_vec(n_dim);
    const arma::mat buffer_mat =
            build_buffer_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec, /*store_hp_grad_factors=*/false);
    const double fill_err = calc_lower_err(buffer_mat, build_K_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec));

    const gpflash::kernel::HpGradInputs hp_grad_inputs = make_hp_grad_inputs(
            kernel_case,
            X_ndim_ntrain_mat,
            hp_gamma_vec,
            make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/true));
    const double contraction_err =
            calc_contraction_err(kernel_case, hp_grad_inputs, 1, 0, make_points(n_dim + 1, n_dim + 1) + 0.3);

    return report(name.c_str(), fill_err <= kTolExact && contraction_err <= kTolFd);
}

// The points are drawn in, so that the largest inverse length scale still leaves k well above zero.
bool test_wide_gamma_range(const KernelCase& kernel_case) {
    const std::string name = std::string("wide_gamma_range: ") + kernel_case.label;
    const int n_dim = 3;
    const int n_train = 4;
    const int n_row_per_point = n_dim + 1;
    const arma::mat X_ndim_ntrain_mat = 0.05 * make_points(n_dim, n_train);
    const arma::vec hp_gamma_vec = kernel_case.calc_hp_gamma_factor() * arma::vec{0.01, 1.0, 30.0};

    const arma::mat buffer_mat =
            build_buffer_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec, /*store_hp_grad_factors=*/false);
    const arma::mat dense_mat = build_K_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec);
    const double fill_err = calc_lower_err(buffer_mat, dense_mat) / arma::abs(dense_mat).max();

    const gpflash::kernel::HpGradInputs hp_grad_inputs = make_hp_grad_inputs(
            kernel_case,
            X_ndim_ntrain_mat,
            hp_gamma_vec,
            make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/true));
    const double contraction_err = calc_contraction_err(
            kernel_case, hp_grad_inputs, 2, 0, make_points(n_row_per_point, n_row_per_point) + 0.3);
    const arma::vec x_post_vec = X_ndim_ntrain_mat.col(0) + 0.01;
    const double x_post_err = calc_x_post_diff_err(
            kernel_case, X_ndim_ntrain_mat, x_post_vec, hp_gamma_vec, make_points(1, n_train * n_row_per_point).t());

    const bool pass = fill_err <= kTolExact && contraction_err <= kTolFd && x_post_err <= kTolFd;
    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail, sizeof(detail), "fill %.1e  contraction %.1e  x_post %.1e", fill_err, contraction_err, x_post_err);
    return report(name.c_str(), pass, detail);
}

// Every factor of a pair is zero, while a square overflows: hr_vec's where gamma is large, and r_vec's and rdot_norm
// where the points are far apart. A product in the wrong order, or an infinite rdot_norm^2, gives NaN. Periodic has no
// far pair, since its distance is bounded.
bool test_far_pair(const KernelCase& kernel_case, const double hp_gamma, const double separation) {
    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "gamma %.0e  separation %.0e", hp_gamma, separation);
    const std::string name = std::string("far_pair: ") + kernel_case.label;
    const int n_dim = 2;
    const int n_train = 3;
    const int n_row_per_point = n_dim + 1;
    const arma::mat X_ndim_ntrain_mat = separation * arma::mat{{0.0, 1.0, -1.0}, {0.0, -1.0, 1.0}};
    const arma::vec hp_gamma_vec(n_dim, arma::fill::value(hp_gamma));

    // With every derivative, and with the first point's alone, where a column holds values only.
    bool is_fill_zero = true;
    for (const DerCase& der_case : {kDerCases[0], DerCase{"one point", 1, 0}}) {
        const arma::mat buffer_mat = build_buffer_mat(
                kernel_case, X_ndim_ntrain_mat, hp_gamma_vec, /*store_hp_grad_factors=*/false, der_case);
        for (arma::uword i_col = 0; i_col < buffer_mat.n_cols; ++i_col)
            for (arma::uword i_row = i_col + 1; i_row < buffer_mat.n_rows; ++i_row)
                is_fill_zero = is_fill_zero && buffer_mat(i_row, i_col) == 0.0;
    }

    const gpflash::kernel::HpGradInputs hp_grad_inputs = make_hp_grad_inputs(
            kernel_case,
            X_ndim_ntrain_mat,
            hp_gamma_vec,
            make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/true));
    const arma::mat adjoint_blk_mat = make_points(n_row_per_point, n_row_per_point) + 0.3;
    arma::vec scratch_vec(3 * n_dim);
    arma::vec contraction_vec(n_dim, arma::fill::zeros);
    arma::vec extra_contraction_vec(kernel_case.hp_kern_extra_vec.n_elem, arma::fill::zeros);
    double* extra_contraction_ptr = extra_contraction_vec.is_empty() ? nullptr : extra_contraction_vec.memptr();
    kernel_case.kern_fun.add_hp_grad_contribution_with_f_grad(
            hp_grad_inputs,
            1,
            0,
            adjoint_blk_mat.memptr(),
            /*kern_common_rdot=*/0.0,
            /*kern_common_rdot2=*/0.0,
            /*kern_common_rdot3=*/0.0,
            scratch_vec.memptr(),
            contraction_vec.memptr(),
            extra_contraction_ptr);
    const bool is_contraction_zero = arma::all(contraction_vec == 0.0) && arma::all(extra_contraction_vec == 0.0);

    // A query on the first point sees that point alone.
    const arma::vec lin_sol_vec(n_train * n_row_per_point, arma::fill::ones);
    const arma::mat Ydot_ntrain_nfeature_mat = make_scaled_points_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec).t();
    const KernMatRowLayout kern_mat_row_layout = make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/true);
    const arma::vec ydot_post_vec = make_scaled_points_mat(kernel_case, X_ndim_ntrain_mat.col(0), hp_gamma_vec);
    arma::vec kern_common_rdot_post_vec, kern_common_rdot2_post_vec;
    const arma::vec kern_post_vec = kernel_case.kern_fun.calc_cross_kern_with_f_grad_vec(
            kern_mat_row_layout,
            Ydot_ntrain_nfeature_mat,
            ydot_post_vec,
            hp_gamma_vec,
            kernel_case.hp_kern_extra_ptr(),
            &kern_common_rdot_post_vec,
            &kern_common_rdot2_post_vec);
    arma::vec kern_post_ref_vec(n_train * n_row_per_point, arma::fill::zeros);
    kern_post_ref_vec(0) = 1.0;
    const arma::vec d_kern_sum_vec = kernel_case.kern_fun.calc_d_kern_sum_d_x_post_with_f_grad(
            kern_mat_row_layout,
            Ydot_ntrain_nfeature_mat,
            ydot_post_vec,
            hp_gamma_vec,
            kern_common_rdot_post_vec,
            kern_common_rdot2_post_vec,
            lin_sol_vec);
    const bool is_query_right = arma::all(kern_post_vec == kern_post_ref_vec) && d_kern_sum_vec.is_finite();

    return report(name.c_str(), is_fill_zero && is_contraction_zero && is_query_right, detail);
}

// Validation reads is_f_grad_capable. Past it, a method that reaches a kernel's own factors refuses; the two sums that
// take those factors as arguments are the family's chain rules, so on a radial kernel they have nothing to refuse.
bool test_unsupported_kernels() {
    const int n_dim = 2;
    const int n_train = 3;
    const arma::mat X_ndim_ntrain_mat = make_points(n_dim, n_train);
    const arma::vec hp_gamma_vec = gpflash_test::make_gamma_vec(n_dim);
    const arma::mat Ydot_ntrain_nfeature_mat = arma::mat(X_ndim_ntrain_mat.each_col() % hp_gamma_vec).t();
    const KernMatRowLayout kern_mat_row_layout = make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/true);
    const arma::mat Ydot_nfeature_ntrain_mat = Ydot_ntrain_nfeature_mat.t();
    const arma::vec ydot_post_vec = Ydot_nfeature_ntrain_mat.col(0) + 0.1;
    const arma::vec hp_kern_extra_vec(1, arma::fill::ones);
    const arma::vec lin_sol_vec(n_train * (n_dim + 1), arma::fill::ones);
    const arma::vec factor_vec(n_train, arma::fill::ones);
    const arma::mat adjoint_blk_mat(n_dim + 1, n_dim + 1, arma::fill::ones);
    const gpflash::kernel::HpGradInputs hp_grad_inputs = gpflash::kernel::make_hp_grad_inputs(
            X_ndim_ntrain_mat,
            arma::mat(),
            hp_gamma_vec,
            arma::vec(),
            make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/true));

    bool pass = true;
    for (const KernelId kernel_id : {KernelId::Matern32, KernelId::Linear, KernelId::Quadratic}) {
        const KernelBase& kern_fun = gpflash::kernel::kernel_by_id(kernel_id);
        const double* hp_kern_extra_ptr = hp_kern_extra_vec.memptr();
        arma::mat buffer_mat(n_train * (n_dim + 1), n_train * (n_dim + 1), arma::fill::zeros);
        arma::vec scratch_vec(n_train * (n_dim + 3));
        double rdot_sq_norm = 1.0, kern_common_rdot = 0.0, kern_common_rdot2 = 0.0;

        pass = pass && !kern_fun.is_f_grad_capable();
        pass = pass && throws_not_implemented([&] { kern_fun.calc_f_grad_diag_scale(); });
        pass = pass && throws_not_implemented([&] {
                   kern_fun.calc_kern_val_and_common_rdot_with_f_grad_inplace(
                           &rdot_sq_norm, 1, hp_kern_extra_ptr, &kern_common_rdot, &kern_common_rdot2, nullptr);
               });
        pass = pass && throws_not_implemented([&] {
                   kern_fun.calc_kmat_point_column_with_f_grad_inplace(
                           kern_mat_row_layout,
                           Ydot_ntrain_nfeature_mat,
                           hp_gamma_vec,
                           0,
                           hp_kern_extra_ptr,
                           buffer_mat.memptr(),
                           scratch_vec.memptr(),
                           /*store_hp_grad_factors=*/false);
               });
        pass = pass && throws_not_implemented([&] {
                   kern_fun.calc_cross_kern_with_f_grad_vec(
                           kern_mat_row_layout,
                           Ydot_ntrain_nfeature_mat,
                           ydot_post_vec,
                           hp_gamma_vec,
                           hp_kern_extra_ptr,
                           nullptr,
                           nullptr);
               });
        pass = pass && throws_not_implemented([&] {
                   kern_fun.calc_cross_kern_with_f_grad_mat(
                           kern_mat_row_layout,
                           Ydot_ntrain_nfeature_mat,
                           Ydot_nfeature_ntrain_mat,
                           hp_gamma_vec,
                           hp_kern_extra_ptr,
                           nullptr,
                           nullptr);
               });

        // A stationary kernel reaches the diagonal scale. An inner product kernel has its own varying diagonal.
        if (kernel_id != KernelId::Linear && kernel_id != KernelId::Quadratic)
            pass = pass && throws_not_implemented([&] { kern_fun.calc_d_kern_diag_d_hp_gamma_mat(hp_grad_inputs); });

        // Off the radial family, the base's defaults refuse the two sums as well.
        if (kernel_id == KernelId::Matern32) continue;
        pass = pass && throws_not_implemented([&] {
                   kern_fun.add_hp_grad_contribution_with_f_grad(
                           hp_grad_inputs,
                           1,
                           0,
                           adjoint_blk_mat.memptr(),
                           1.0,
                           1.0,
                           1.0,
                           scratch_vec.memptr(),
                           &kern_common_rdot,
                           nullptr);
               });
        pass = pass && throws_not_implemented([&] {
                   kern_fun.calc_d_kern_sum_d_x_post_with_f_grad(
                           kern_mat_row_layout,
                           Ydot_ntrain_nfeature_mat,
                           ydot_post_vec,
                           hp_gamma_vec,
                           factor_vec,
                           factor_vec,
                           lin_sol_vec);
               });
        pass = pass && throws_not_implemented([&] {
                   kern_fun.calc_d_kern_sum_d_x_post_with_f_grad_batch(
                           kern_mat_row_layout,
                           Ydot_ntrain_nfeature_mat,
                           Ydot_nfeature_ntrain_mat,
                           Ydot_nfeature_ntrain_mat,
                           hp_gamma_vec,
                           arma::mat(n_train, n_train, arma::fill::ones),
                           arma::mat(n_train, n_train, arma::fill::ones),
                           arma::mat(lin_sol_vec.n_elem, n_train, arma::fill::ones));
               });
    }
    return report("unsupported_kernels", pass);
}

}  // namespace

int main() {
    std::printf("== GpFlash gradient-enhanced kernel methods ==\n");
    bool ok = true;
    for (const KernelCase& kernel_case :
         {make_sq_exp_case(),
          make_matern_case(),
          gpflash_test::make_rat_quad_case(),
          gpflash_test::make_periodic_case()}) {
        ok &= test_shape_factors(kernel_case);
        ok &= test_block_differences(kernel_case);
        ok &= test_point_column_fill(kernel_case);
        ok &= test_factor_placement(kernel_case);
        ok &= test_block_contraction(kernel_case);
        ok &= test_duplicate_points(kernel_case);
        ok &= test_post_cross_covariance(kernel_case);
        ok &= test_x_post_contraction(kernel_case);
        ok &= test_threaded_batch(kernel_case);
        ok &= test_partial_post(kernel_case);
        ok &= test_diag_derivative(kernel_case);
        ok &= test_small_sizes(kernel_case);
        ok &= test_query_on_training_point(kernel_case);
        ok &= test_near_duplicate_pair(kernel_case);
        ok &= test_wide_gamma_range(kernel_case);
        if (!kernel_case.is_periodic()) {
            ok &= test_far_pair(kernel_case, /*hp_gamma=*/1e100, /*separation=*/1.0);
            ok &= test_far_pair(kernel_case, /*hp_gamma=*/1.0, /*separation=*/1e160);
        }
    }
    // The dense mirrored block, and its contraction. The assembled K is checked through the MLL.
    for (const KernelCase& kernel_case : gpflash_test::make_symmetry_cases()) {
        ok &= test_block_differences(kernel_case);
        ok &= test_block_contraction(kernel_case);
    }
    ok &= test_unsupported_kernels();
    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");

    return ok ? 0 : 1;
}
