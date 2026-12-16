// The kernel methods of a gradient-enhanced (GE) model, each called directly. Every expected value comes from outside
// the method: the dense block written out entry by entry, or central differences of the kernel value itself. Each
// behavior in its own function:
//
//    1) shape_factors            the three factors against their unfactored forms and differences of k, and the guard
//    2) block_differences        the dense block used below, against mixed differences of k
//    3) point_column_fill        K's lower triangle against the dense block, and no entry of the upper one written
//    4) factor_placement         the factor runs at their documented places, in two layouts, with every other upper
//                                entry left alone
//    5) block_contraction        <adjoint_blk, d(K_blk)/d(gamma)> against differences, for a general adjoint block,
//                                either order, and one row
//    6) duplicate_points         a pair at rdot_norm = 0 fills and contracts to finite values
//    7) post_cross_covariance    k_* against differences of k, single and batch alike
//    8) x_post_contraction       (d(k_*)/d(x'))^T lin_sol_vec against differences, its limit, and the batch with a
//                                solve per query and with one shared
//    9) diag_derivative          d(diag(K))/d(gamma) on the gradient rows, and empty for a gradient-free model
//   10) small_sizes              one point, and one dimension
//   11) query_on_training_point  a query at a training point
//   12) near_duplicate_pair      a pair just apart, which stays finite and accurate
//   13) wide_gamma_range         inverse length scales orders of magnitude apart
//   14) far_pair                 a pair so far apart that every factor is zero and the squares overflow if formed first
//   15) unsupported_kernels      every other kernel says so, and its methods refuse
//   16) threaded_batch           a batch large enough to run its queries on threads, each query against its own
//                                serial evaluation
//
// Every case is a few points in at most three dimensions, and threaded_batch alone issues a thousand queries, so the
// file runs in well under a second.
#include <algorithm>
#include <armadillo>
#include <cmath>
#include <cstdio>
#include <string>

#include "GpFlashGradEnhTestSupport.hpp"
#include "GpFlashTestSupport.hpp"
#include "gpflash/kernels/HpGradInputs.hpp"  // make_hp_grad_inputs

using gpflash::kernel::KernelBase;
using gpflash::kernel::KernelId;
using gpflash_test::build_K_blk_mat;
using gpflash_test::build_K_mat;
using gpflash_test::calc_max_abs_diff;
using gpflash_test::calc_max_err;
using gpflash_test::calc_rdot_sq_norm;
using gpflash_test::calc_rel_diff;
using gpflash_test::FactorFun;
using gpflash_test::KernelCase;
using gpflash_test::kTolExact;
using gpflash_test::kTolFd;
using gpflash_test::kTolReferenceImpl;
using gpflash_test::make_gamma_vec;
using gpflash_test::make_matern_case;
using gpflash_test::make_points;
using gpflash_test::make_sq_exp_case;
using gpflash_test::report;
using gpflash_test::throws_not_implemented;

namespace {

constexpr double kDiffStep = gpflash_test::kFdStepKern;
constexpr double kMixedDiffStep = 1e-4;  // a second difference divides rounding by the step squared
constexpr double kTolMixedDiff = 1e-6;   // and so leaves less accuracy

arma::mat make_Xdot_ntrain_ndim_mat(const arma::mat& X_ndim_ntrain_mat, const arma::vec& hp_gamma_vec) {
    arma::mat Xdot_ndim_ntrain_mat = X_ndim_ntrain_mat;
    Xdot_ndim_ntrain_mat.each_col() %= hp_gamma_vec;
    return Xdot_ndim_ntrain_mat.t();
}

// Every point column into a NaN-filled buffer, so an entry that should not have been written shows.
arma::mat build_buffer_mat(
        const KernelBase& kern_fun,
        const arma::mat& X_ndim_ntrain_mat,
        const arma::vec& hp_gamma_vec,
        const bool store_hp_grad_factors) {
    const arma::uword n_dim = X_ndim_ntrain_mat.n_rows;
    const arma::uword n_train = X_ndim_ntrain_mat.n_cols;
    const arma::uword n_row = n_train * (n_dim + 1);
    const arma::mat Xdot_ntrain_ndim_mat = make_Xdot_ntrain_ndim_mat(X_ndim_ntrain_mat, hp_gamma_vec);
    arma::mat buffer_mat(n_row, n_row);
    buffer_mat.fill(arma::datum::nan);
    arma::vec scratch_vec(n_train * (n_dim + 3));
    for (arma::uword i_col = 0; i_col < n_train; ++i_col)
        kern_fun.calc_kmat_point_column_with_f_grad_inplace(
                Xdot_ntrain_ndim_mat,
                hp_gamma_vec,
                static_cast<int>(i_col),
                nullptr,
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
            nullptr,
            kern_common_rdot_vec.memptr(),
            kern_common_rdot2_vec.memptr(),
            kern_common_rdot3_vec.memptr());

    // Without c^(rdot3) the other outputs are the same, and the values are the gradient-free loop's exactly.
    arma::vec val_without_rdot3_vec = arma::square(rdot_norm_vec);
    arma::vec kern_common_rdot_without_vec(n_elem), kern_common_rdot2_without_vec(n_elem);
    kernel_case.kern_fun.calc_kern_val_and_common_rdot_with_f_grad_inplace(
            val_without_rdot3_vec.memptr(),
            n_elem,
            nullptr,
            kern_common_rdot_without_vec.memptr(),
            kern_common_rdot2_without_vec.memptr(),
            nullptr);
    arma::vec gradient_free_val_vec = arma::square(rdot_norm_vec);
    kernel_case.kern_fun.calc_kern_val_inplace(gradient_free_val_vec.memptr(), n_elem, nullptr);
    // To kTolExact: vectorized math can differ from scalar in the last bits, and these loops may vectorize differently.
    const bool is_loop_consistent =
            arma::approx_equal(val_without_rdot3_vec, gradient_free_val_vec, "absdiff", kTolExact)
            && arma::approx_equal(kern_val_vec, gradient_free_val_vec, "absdiff", kTolExact)
            && arma::approx_equal(kern_common_rdot_without_vec, kern_common_rdot_vec, "absdiff", kTolExact)
            && arma::approx_equal(kern_common_rdot2_without_vec, kern_common_rdot2_vec, "absdiff", kTolExact);

    double unfactored_err = 0.0;
    double diff_err = 0.0;
    for (arma::uword i_elem = 0; i_elem < n_elem; ++i_elem) {
        const double rdot_norm = rdot_norm_vec(i_elem);
        const double rdot_sq_norm = rdot_norm * rdot_norm;
        unfactored_err = calc_max_err(
                unfactored_err,
                calc_rel_diff(kern_common_rdot_vec(i_elem), kernel_case.calc_kern_common_rdot(rdot_sq_norm, nullptr)));
        unfactored_err = calc_max_err(
                unfactored_err,
                calc_rel_diff(
                        kern_common_rdot2_vec(i_elem), kernel_case.calc_kern_common_rdot2(rdot_sq_norm, nullptr)));
        unfactored_err = calc_max_err(
                unfactored_err,
                calc_rel_diff(
                        kern_common_rdot3_vec(i_elem), kernel_case.calc_kern_common_rdot3(rdot_sq_norm, nullptr)));

        // Each factor is the derivative in rdot_norm of the one before it, over rdot_norm.
        const auto calc_diff_over_rdot_norm = [&](const FactorFun factor_fun) {
            const double rdot_norm_plus = rdot_norm + kDiffStep;
            const double rdot_norm_minus = rdot_norm - kDiffStep;
            const double diff = factor_fun(rdot_norm_plus * rdot_norm_plus, nullptr)
                    - factor_fun(rdot_norm_minus * rdot_norm_minus, nullptr);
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
            &zero_val, 1, nullptr, &zero_kern_common_rdot, &zero_kern_common_rdot2, &zero_kern_common_rdot3);
    const bool is_zero_right = zero_val == 1.0 && zero_kern_common_rdot == -kernel_case.f_grad_diag_scale
            && zero_kern_common_rdot2 == kernel_case.kern_common_rdot2_at_zero
            && zero_kern_common_rdot3 == kernel_case.kern_common_rdot3_at_zero
            && kernel_case.kern_fun.calc_f_grad_diag_scale() == kernel_case.f_grad_diag_scale;

    // The smallest squared distance a double can hold still gives finite factors, so a near-duplicate pair forms no
    // infinity.
    double tiny_val = 5e-324, tiny_kern_common_rdot = 0.0, tiny_kern_common_rdot2 = 0.0,
           tiny_kern_common_rdot3 = arma::datum::nan;
    kernel_case.kern_fun.calc_kern_val_and_common_rdot_with_f_grad_inplace(
            &tiny_val, 1, nullptr, &tiny_kern_common_rdot, &tiny_kern_common_rdot2, &tiny_kern_common_rdot3);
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
    const arma::vec hp_gamma_vec = make_gamma_vec(n_dim);
    const arma::vec x_i_vec = {0.4, -0.2, 0.9};
    const arma::vec x_j_vec = {-0.1, 0.5, 0.3};
    const arma::mat K_blk_mat = build_K_blk_mat(kernel_case, x_i_vec - x_j_vec, hp_gamma_vec);

    const auto calc_kern = [&](const arma::vec& x_a_vec, const arma::vec& x_b_vec) {
        return kernel_case.calc_kern_val(calc_rdot_sq_norm(x_a_vec - x_b_vec, hp_gamma_vec), nullptr);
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
    const arma::vec hp_gamma_vec = make_gamma_vec(n_dim);
    const arma::mat dense_mat = build_K_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec);
    const arma::mat buffer_mat =
            build_buffer_mat(kernel_case.kern_fun, X_ndim_ntrain_mat, hp_gamma_vec, /*store_hp_grad_factors=*/false);
    const double lower_err = calc_lower_err(buffer_mat, dense_mat);

    // With the factors stored, the lower triangle is the same.
    const arma::mat stored_mat =
            build_buffer_mat(kernel_case.kern_fun, X_ndim_ntrain_mat, hp_gamma_vec, /*store_hp_grad_factors=*/true);
    const double stored_err = calc_lower_err(stored_mat, buffer_mat);

    // The value-value entries are the gradient-free K.
    double value_err = 0.0;
    for (int i_train = 0; i_train < n_train; ++i_train)
        for (int j_train = 0; j_train < i_train; ++j_train) {
            const double rdot_sq_norm =
                    calc_rdot_sq_norm(X_ndim_ntrain_mat.col(i_train) - X_ndim_ntrain_mat.col(j_train), hp_gamma_vec);
            arma::vec kern_val_vec = {rdot_sq_norm};
            kernel_case.kern_fun.calc_kern_val_inplace(kern_val_vec.memptr(), 1, nullptr);
            value_err = calc_max_err(
                    value_err, std::fabs(buffer_mat(i_train * (n_dim + 1), j_train * (n_dim + 1)) - kern_val_vec(0)));
        }

    const bool pass = lower_err <= kTolExact && stored_err == 0.0 && value_err <= kTolExact
            && is_strict_upper_unwritten(buffer_mat);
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
    const double rdot_sq_norm =
            calc_rdot_sq_norm(X_ndim_ntrain_mat.col(i_train) - X_ndim_ntrain_mat.col(j_train), hp_gamma_vec);
    return PairFactors{
            kernel_case.calc_kern_common_rdot(rdot_sq_norm, nullptr),
            kernel_case.calc_kern_common_rdot2(rdot_sq_norm, nullptr),
            kernel_case.calc_kern_common_rdot3(rdot_sq_norm, nullptr)};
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

    // The worked example, literally: points 0, 1, 2 own rows {0, 1}, {2, 3}, {4, 5}.
    const arma::mat X_worked_ndim_ntrain_mat = {{0.0, 0.3, 1.0}};
    const arma::vec hp_gamma_worked_vec = {1.2};
    arma::mat worked_mat = build_buffer_mat(
            kernel_case.kern_fun, X_worked_ndim_ntrain_mat, hp_gamma_worked_vec, /*store_hp_grad_factors=*/true);
    const PairFactors pair_10 = calc_pair_factors(kernel_case, X_worked_ndim_ntrain_mat, hp_gamma_worked_vec, 1, 0);
    const PairFactors pair_20 = calc_pair_factors(kernel_case, X_worked_ndim_ntrain_mat, hp_gamma_worked_vec, 2, 0);
    const PairFactors pair_21 = calc_pair_factors(kernel_case, X_worked_ndim_ntrain_mat, hp_gamma_worked_vec, 2, 1);
    bool is_worked_right = take_entry(worked_mat, 0, 2, pair_21.kern_common_rdot);
    is_worked_right = take_entry(worked_mat, 1, 2, pair_21.kern_common_rdot2) && is_worked_right;
    is_worked_right = take_entry(worked_mat, 0, 3, pair_21.kern_common_rdot3) && is_worked_right;
    is_worked_right = take_entry(worked_mat, 0, 4, pair_10.kern_common_rdot) && is_worked_right;
    is_worked_right = take_entry(worked_mat, 1, 4, pair_20.kern_common_rdot) && is_worked_right;
    is_worked_right = take_entry(worked_mat, 2, 4, pair_10.kern_common_rdot2) && is_worked_right;
    is_worked_right = take_entry(worked_mat, 3, 4, pair_20.kern_common_rdot2) && is_worked_right;
    is_worked_right = take_entry(worked_mat, 0, 5, pair_10.kern_common_rdot3) && is_worked_right;
    is_worked_right = take_entry(worked_mat, 1, 5, pair_20.kern_common_rdot3) && is_worked_right;
    is_worked_right = is_worked_right && is_strict_upper_unwritten(worked_mat);

    // The rule, at a larger size.
    const int n_dim = 2;
    const int n_train = 4;
    const int n_row_per_point = n_dim + 1;
    const arma::mat X_ndim_ntrain_mat = make_points(n_dim, n_train);
    const arma::vec hp_gamma_vec = make_gamma_vec(n_dim);
    arma::mat buffer_mat =
            build_buffer_mat(kernel_case.kern_fun, X_ndim_ntrain_mat, hp_gamma_vec, /*store_hp_grad_factors=*/true);
    bool is_rule_right = true;
    for (int j_train = 0; j_train < n_train; ++j_train) {
        const int n_below = n_train - 1 - j_train;
        const int idx_col_factor = n_below * n_row_per_point;
        for (int i_below = 0; i_below < n_below; ++i_below) {
            const PairFactors pair =
                    calc_pair_factors(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec, j_train + 1 + i_below, j_train);
            is_rule_right = take_entry(buffer_mat, i_below, idx_col_factor, pair.kern_common_rdot) && is_rule_right;
            is_rule_right =
                    take_entry(buffer_mat, n_below + i_below, idx_col_factor, pair.kern_common_rdot2) && is_rule_right;
            is_rule_right =
                    take_entry(buffer_mat, i_below, idx_col_factor + 1, pair.kern_common_rdot3) && is_rule_right;
        }
    }
    is_rule_right = is_rule_right && is_strict_upper_unwritten(buffer_mat);

    return report(name.c_str(), is_worked_right && is_rule_right);
}

// <adjoint_blk_mat, K_blk(gamma)>, differenced in each gamma_l, against the contraction, relative as its size varies.
double calc_contraction_err(
        const KernelCase& kernel_case,
        const gpflash::kernel::HpGradInputs& hp_grad_inputs,
        const int idx_point_i,
        const int idx_point_j,
        const arma::mat& adjoint_blk_mat) {
    const arma::mat& X_ndim_ntrain_mat = *hp_grad_inputs.X_ndim_ntrain_mat_ptr;
    const arma::vec& hp_gamma_vec = hp_grad_inputs.hp_gamma_vec;
    const arma::uword n_dim = X_ndim_ntrain_mat.n_rows;
    const arma::vec r_vec = X_ndim_ntrain_mat.col(idx_point_i) - X_ndim_ntrain_mat.col(idx_point_j);

    const double rdot_sq_norm = calc_rdot_sq_norm(r_vec, hp_gamma_vec);
    arma::vec scratch_vec(3 * n_dim);
    arma::vec contraction_vec(n_dim, arma::fill::zeros);
    kernel_case.kern_fun.add_hp_gradient_contribution_with_f_grad(
            hp_grad_inputs,
            idx_point_i,
            idx_point_j,
            adjoint_blk_mat.memptr(),
            kernel_case.calc_kern_common_rdot(rdot_sq_norm, nullptr),
            kernel_case.calc_kern_common_rdot2(rdot_sq_norm, nullptr),
            kernel_case.calc_kern_common_rdot3(rdot_sq_norm, nullptr),
            scratch_vec.memptr(),
            contraction_vec.memptr());

    // A step relative to each gamma, which spans decades in test_wide_gamma_range.
    double err = 0.0;
    for (arma::uword i_dim = 0; i_dim < n_dim; ++i_dim) {
        const double hp_gamma = hp_gamma_vec(i_dim);
        const double diff = gpflash_test::calc_fd4_derivative(
                hp_gamma, gpflash_test::kFdStepGrad * hp_gamma, [&](const double hp_gamma_at) {
                    arma::vec hp_gamma_at_vec = hp_gamma_vec;
                    hp_gamma_at_vec(i_dim) = hp_gamma_at;
                    return arma::accu(adjoint_blk_mat % build_K_blk_mat(kernel_case, r_vec, hp_gamma_at_vec));
                });
        err = calc_max_err(err, calc_rel_diff(contraction_vec(i_dim), diff));
    }
    return err;
}

bool test_block_contraction(const KernelCase& kernel_case) {
    const std::string name = std::string("block_contraction: ") + kernel_case.label;
    const int n_dim = 3;
    const int n_train = 4;
    const arma::mat X_ndim_ntrain_mat = make_points(n_dim, n_train);
    const gpflash::kernel::HpGradInputs hp_grad_inputs = gpflash::kernel::make_hp_grad_inputs(
            X_ndim_ntrain_mat, arma::mat(), make_gamma_vec(n_dim), arma::vec(), true);

    // A general adjoint block: nothing here is symmetric, which is what Psi's blocks are like.
    const arma::mat adjoint_blk_mat = make_points(n_dim + 1, n_dim + 1) + 0.3;

    // The nugget term's adjoint block: zero but for one row, a value row and a gradient row in turn.
    arma::mat adjoint_f_val_row_mat(n_dim + 1, n_dim + 1, arma::fill::zeros);
    adjoint_f_val_row_mat.row(0) = adjoint_blk_mat.row(1);
    arma::mat adjoint_f_grad_row_mat(n_dim + 1, n_dim + 1, arma::fill::zeros);
    adjoint_f_grad_row_mat.row(2) = adjoint_blk_mat.row(3);

    double err = 0.0;
    err = calc_max_err(err, calc_contraction_err(kernel_case, hp_grad_inputs, 2, 0, adjoint_blk_mat));
    err = calc_max_err(err, calc_contraction_err(kernel_case, hp_grad_inputs, 0, 2, adjoint_blk_mat));
    err = calc_max_err(err, calc_contraction_err(kernel_case, hp_grad_inputs, 3, 1, adjoint_f_val_row_mat));
    err = calc_max_err(err, calc_contraction_err(kernel_case, hp_grad_inputs, 1, 3, adjoint_f_grad_row_mat));

    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "err %.1e", err);
    return report(name.c_str(), err <= kTolReferenceImpl, detail);
}

// Duplicate points give rdot_norm = 0 off the diagonal. Each stage must stay finite, and match the block's limit.
bool test_duplicate_points(const KernelCase& kernel_case) {
    const std::string name = std::string("duplicate_points: ") + kernel_case.label;
    const int n_dim = 2;
    const arma::mat X_ndim_ntrain_mat = {{0.1, 0.1, 0.8}, {0.4, 0.4, -0.2}};
    const arma::vec hp_gamma_vec = make_gamma_vec(n_dim);

    const arma::mat buffer_mat =
            build_buffer_mat(kernel_case.kern_fun, X_ndim_ntrain_mat, hp_gamma_vec, /*store_hp_grad_factors=*/true);
    arma::mat K_blk_mat(n_dim + 1, n_dim + 1);
    for (int i_col = 0; i_col <= n_dim; ++i_col)
        for (int i_row = 0; i_row <= n_dim; ++i_row) K_blk_mat(i_row, i_col) = buffer_mat(3 + i_row, i_col);
    arma::mat K_blk_limit_mat(n_dim + 1, n_dim + 1, arma::fill::zeros);
    K_blk_limit_mat(0, 0) = 1.0;
    for (int i_dim = 0; i_dim < n_dim; ++i_dim)
        K_blk_limit_mat(1 + i_dim, 1 + i_dim) =
                kernel_case.f_grad_diag_scale * hp_gamma_vec(i_dim) * hp_gamma_vec(i_dim);
    const bool is_block_right = arma::approx_equal(K_blk_mat, K_blk_limit_mat, "absdiff", kTolExact);

    // The contraction at r_vec = 0 is the derivative of the diagonal block against the adjoint block's diagonal.
    const gpflash::kernel::HpGradInputs hp_grad_inputs =
            gpflash::kernel::make_hp_grad_inputs(X_ndim_ntrain_mat, arma::mat(), hp_gamma_vec, arma::vec(), true);
    const arma::mat adjoint_blk_mat = make_points(n_dim + 1, n_dim + 1) + 0.3;
    double zero_val = 0.0, kern_common_rdot = 0.0, kern_common_rdot2 = 0.0, kern_common_rdot3 = 0.0;
    kernel_case.kern_fun.calc_kern_val_and_common_rdot_with_f_grad_inplace(
            &zero_val, 1, nullptr, &kern_common_rdot, &kern_common_rdot2, &kern_common_rdot3);
    arma::vec scratch_vec(3 * n_dim);
    arma::vec contraction_vec(n_dim, arma::fill::zeros);
    kernel_case.kern_fun.add_hp_gradient_contribution_with_f_grad(
            hp_grad_inputs,
            1,
            0,
            adjoint_blk_mat.memptr(),
            kern_common_rdot,
            kern_common_rdot2,
            kern_common_rdot3,
            scratch_vec.memptr(),
            contraction_vec.memptr());
    arma::vec expected_vec(n_dim);
    for (int i_dim = 0; i_dim < n_dim; ++i_dim)
        expected_vec(i_dim) =
                2.0 * kernel_case.f_grad_diag_scale * hp_gamma_vec(i_dim) * adjoint_blk_mat(1 + i_dim, 1 + i_dim);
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
    const arma::vec hp_gamma_vec = make_gamma_vec(n_dim);
    const arma::mat Xdot_ntrain_ndim_mat = make_Xdot_ntrain_ndim_mat(X_ndim_ntrain_mat, hp_gamma_vec);
    arma::mat Xdot_ndim_npost_mat = X_ndim_npost_mat;
    Xdot_ndim_npost_mat.each_col() %= hp_gamma_vec;

    arma::mat kern_common_rdot_ntrain_npost_mat, kern_common_rdot2_ntrain_npost_mat;
    const arma::mat K_nrow_npost_mat = kernel_case.kern_fun.calc_cross_kern_with_f_grad_mat(
            Xdot_ntrain_ndim_mat,
            Xdot_ndim_npost_mat,
            hp_gamma_vec,
            nullptr,
            &kern_common_rdot_ntrain_npost_mat,
            &kern_common_rdot2_ntrain_npost_mat);

    double diff_err = 0.0;
    double batch_err = 0.0;
    for (int i_post = 0; i_post < n_post; ++i_post) {
        const arma::vec x_post_vec = X_ndim_npost_mat.col(i_post);
        arma::vec kern_common_rdot_vec, kern_common_rdot2_vec;
        const arma::vec kern_post_vec = kernel_case.kern_fun.calc_cross_kern_with_f_grad_vec(
                Xdot_ntrain_ndim_mat,
                Xdot_ndim_npost_mat.col(i_post),
                hp_gamma_vec,
                nullptr,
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
                return kernel_case.calc_kern_val(calc_rdot_sq_norm(x_post_vec - x_vec, hp_gamma_vec), nullptr);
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
            Xdot_ntrain_ndim_mat, Xdot_ndim_npost_mat, hp_gamma_vec, nullptr, nullptr, nullptr);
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
    const arma::mat Xdot_ntrain_ndim_mat = make_Xdot_ntrain_ndim_mat(X_ndim_ntrain_mat, hp_gamma_vec);
    const auto calc_lin_sol_kern_prod = [&](const arma::vec& x_vec) {
        const arma::vec xdot_vec = hp_gamma_vec % x_vec;
        return arma::dot(
                lin_sol_vec,
                kern_fun.calc_cross_kern_with_f_grad_vec(
                        Xdot_ntrain_ndim_mat, xdot_vec, hp_gamma_vec, nullptr, nullptr, nullptr));
    };

    const arma::vec xdot_post_vec = hp_gamma_vec % x_post_vec;
    arma::vec kern_common_rdot_vec, kern_common_rdot2_vec;
    kern_fun.calc_cross_kern_with_f_grad_vec(
            Xdot_ntrain_ndim_mat, xdot_post_vec, hp_gamma_vec, nullptr, &kern_common_rdot_vec, &kern_common_rdot2_vec);
    const arma::vec d_kern_sum_vec = kern_fun.calc_d_kern_sum_d_x_post_with_f_grad(
            Xdot_ntrain_ndim_mat,
            xdot_post_vec,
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
    const arma::mat Xdot_ntrain_ndim_mat = make_Xdot_ntrain_ndim_mat(X_ndim_ntrain_mat, hp_gamma_vec);
    const arma::mat Xdot_ndim_ntrain_mat = Xdot_ntrain_ndim_mat.t();
    arma::mat Xdot_ndim_npost_mat = X_ndim_npost_mat;
    Xdot_ndim_npost_mat.each_col() %= hp_gamma_vec;

    arma::mat kern_common_rdot_ntrain_npost_mat, kern_common_rdot2_ntrain_npost_mat;
    kern_fun.calc_cross_kern_with_f_grad_mat(
            Xdot_ntrain_ndim_mat,
            Xdot_ndim_npost_mat,
            hp_gamma_vec,
            nullptr,
            &kern_common_rdot_ntrain_npost_mat,
            &kern_common_rdot2_ntrain_npost_mat);
    const arma::mat batch_mat = kern_fun.calc_d_kern_sum_d_x_post_with_f_grad_batch(
            Xdot_ntrain_ndim_mat,
            Xdot_ndim_ntrain_mat,
            Xdot_ndim_npost_mat,
            hp_gamma_vec,
            kern_common_rdot_ntrain_npost_mat,
            kern_common_rdot2_ntrain_npost_mat,
            lin_sol_nrow_npost_mat);

    double err = 0.0;
    for (arma::uword i_post = 0; i_post < X_ndim_npost_mat.n_cols; ++i_post) {
        const arma::vec single_vec = kern_fun.calc_d_kern_sum_d_x_post_with_f_grad(
                Xdot_ntrain_ndim_mat,
                Xdot_ndim_npost_mat.col(i_post),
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
    const arma::vec hp_gamma_vec = make_gamma_vec(n_dim);
    const arma::mat Xdot_ntrain_ndim_mat = make_Xdot_ntrain_ndim_mat(X_ndim_ntrain_mat, hp_gamma_vec);
    arma::mat Xdot_ndim_npost_mat = X_ndim_npost_mat;
    Xdot_ndim_npost_mat.each_col() %= hp_gamma_vec;
    const arma::mat lin_sol_nrow_npost_mat = make_points(n_post, n_train * n_row_per_point).t();

    arma::mat kern_common_rdot_ntrain_npost_mat, kern_common_rdot2_ntrain_npost_mat;
    kern_fun.calc_cross_kern_with_f_grad_mat(
            Xdot_ntrain_ndim_mat,
            Xdot_ndim_npost_mat,
            hp_gamma_vec,
            nullptr,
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

    // With nothing on the gradient rows it is the gradient-free sum, q_vec = lin_sol_val_vec .* c^(rdot).
    arma::vec lin_sol_val_only_vec(n_train * n_row_per_point, arma::fill::zeros);
    arma::vec q_vec(n_train);
    for (int i_train = 0; i_train < n_train; ++i_train) {
        const double lin_sol_val = lin_sol_nrow_npost_mat(i_train * n_row_per_point, 0);
        lin_sol_val_only_vec(i_train * n_row_per_point) = lin_sol_val;
        q_vec(i_train) = lin_sol_val * kern_common_rdot_ntrain_npost_mat(i_train, 0);
    }
    const arma::vec reduced_vec = kern_fun.calc_d_kern_sum_d_x_post_with_f_grad(
            Xdot_ntrain_ndim_mat,
            Xdot_ndim_npost_mat.col(0),
            hp_gamma_vec,
            kern_common_rdot_ntrain_npost_mat.col(0),
            kern_common_rdot2_ntrain_npost_mat.col(0),
            lin_sol_val_only_vec);
    const arma::vec gradient_free_vec =
            kern_fun.calc_kern_q_Hr_prod_vec(Xdot_ntrain_ndim_mat, Xdot_ndim_npost_mat.col(0), hp_gamma_vec, q_vec);
    const double limit_err = calc_max_abs_diff(reduced_vec, gradient_free_vec);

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
    const arma::vec hp_gamma_vec = make_gamma_vec(n_dim);
    const arma::mat Xdot_ntrain_ndim_mat = make_Xdot_ntrain_ndim_mat(X_ndim_ntrain_mat, hp_gamma_vec);
    arma::mat Xdot_ndim_npost_mat = X_ndim_npost_mat;
    Xdot_ndim_npost_mat.each_col() %= hp_gamma_vec;

    // No outputs, so the factors go to each thread's scratch.
    const arma::mat K_nrow_npost_mat = kern_fun.calc_cross_kern_with_f_grad_mat(
            Xdot_ntrain_ndim_mat, Xdot_ndim_npost_mat, hp_gamma_vec, nullptr, nullptr, nullptr);
    double kern_err = 0.0;
    for (int i_post = 0; i_post < n_post; ++i_post)
        kern_err = calc_max_err(
                kern_err,
                calc_max_abs_diff(
                        K_nrow_npost_mat.col(i_post),
                        kern_fun.calc_cross_kern_with_f_grad_vec(
                                Xdot_ntrain_ndim_mat,
                                Xdot_ndim_npost_mat.col(i_post),
                                hp_gamma_vec,
                                nullptr,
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

bool test_diag_derivative(const KernelCase& kernel_case) {
    const std::string name = std::string("diag_derivative: ") + kernel_case.label;
    const int n_dim = 2;
    const int n_train = 3;
    const arma::mat X_ndim_ntrain_mat = make_points(n_dim, n_train);
    const arma::vec hp_gamma_vec = make_gamma_vec(n_dim);

    const gpflash::kernel::HpGradInputs f_grad_inputs =
            gpflash::kernel::make_hp_grad_inputs(X_ndim_ntrain_mat, arma::mat(), hp_gamma_vec, arma::vec(), true);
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

    const gpflash::kernel::HpGradInputs no_f_grad_inputs =
            gpflash::kernel::make_hp_grad_inputs(X_ndim_ntrain_mat, arma::mat(), hp_gamma_vec, arma::vec(), false);
    const bool is_grad_free_empty = kernel_case.kern_fun.calc_d_kern_diag_d_hp_gamma_mat(no_f_grad_inputs).is_empty();

    return report(name.c_str(), is_shape_right && err <= kTolFd && is_grad_free_empty);
}

// One point has only its diagonal block, and one dimension the smallest block with a gradient.
bool test_small_sizes(const KernelCase& kernel_case) {
    const std::string name = std::string("small_sizes: ") + kernel_case.label;
    const arma::mat X_one_point_ndim_ntrain_mat = make_points(3, 1);
    const arma::vec gamma_3_vec = make_gamma_vec(3);
    const arma::mat one_point_mat = build_buffer_mat(
            kernel_case.kern_fun, X_one_point_ndim_ntrain_mat, gamma_3_vec, /*store_hp_grad_factors=*/true);
    const bool is_one_point_right =
            calc_lower_err(one_point_mat, build_K_mat(kernel_case, X_one_point_ndim_ntrain_mat, gamma_3_vec))
                    <= kTolExact
            && is_strict_upper_unwritten(one_point_mat);

    const arma::mat X_ndim_ntrain_mat = make_points(1, 4);
    const arma::vec hp_gamma_vec = make_gamma_vec(1);
    const arma::mat buffer_mat =
            build_buffer_mat(kernel_case.kern_fun, X_ndim_ntrain_mat, hp_gamma_vec, /*store_hp_grad_factors=*/false);
    const double fill_err = calc_lower_err(buffer_mat, build_K_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec));

    const gpflash::kernel::HpGradInputs hp_grad_inputs =
            gpflash::kernel::make_hp_grad_inputs(X_ndim_ntrain_mat, arma::mat(), hp_gamma_vec, arma::vec(), true);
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
    const arma::vec hp_gamma_vec = make_gamma_vec(n_dim);
    const arma::mat Xdot_ntrain_ndim_mat = make_Xdot_ntrain_ndim_mat(X_ndim_ntrain_mat, hp_gamma_vec);
    const arma::vec x_post_vec = X_ndim_ntrain_mat.col(1);
    const arma::vec xdot_post_vec = hp_gamma_vec % x_post_vec;
    const arma::vec kern_post_vec = kernel_case.kern_fun.calc_cross_kern_with_f_grad_vec(
            Xdot_ntrain_ndim_mat, xdot_post_vec, hp_gamma_vec, nullptr, nullptr, nullptr);

    bool is_point_right = kern_post_vec(n_row_per_point) == 1.0;
    for (int i_dim = 0; i_dim < n_dim; ++i_dim)
        is_point_right = is_point_right && kern_post_vec(n_row_per_point + 1 + i_dim) == 0.0;
    const double diff_err = calc_x_post_diff_err(
            kernel_case, X_ndim_ntrain_mat, x_post_vec, hp_gamma_vec, make_points(1, n_train * n_row_per_point).t());

    return report(name.c_str(), is_point_right && diff_err <= kTolFd);
}

// A pair just apart stays finite and accurate. Matern 5/2's c^(rdot3) is large here, and its term is still tiny.
bool test_near_duplicate_pair(const KernelCase& kernel_case) {
    const std::string name = std::string("near_duplicate_pair: ") + kernel_case.label;
    const int n_dim = 2;
    const arma::mat X_ndim_ntrain_mat = {{0.1, 0.1 + 1e-7, 0.8}, {0.4, 0.4 - 1e-7, -0.2}};
    const arma::vec hp_gamma_vec = make_gamma_vec(n_dim);
    const arma::mat buffer_mat =
            build_buffer_mat(kernel_case.kern_fun, X_ndim_ntrain_mat, hp_gamma_vec, /*store_hp_grad_factors=*/false);
    const double fill_err = calc_lower_err(buffer_mat, build_K_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec));

    const gpflash::kernel::HpGradInputs hp_grad_inputs =
            gpflash::kernel::make_hp_grad_inputs(X_ndim_ntrain_mat, arma::mat(), hp_gamma_vec, arma::vec(), true);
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
    const arma::vec hp_gamma_vec = {0.01, 1.0, 30.0};

    const arma::mat buffer_mat =
            build_buffer_mat(kernel_case.kern_fun, X_ndim_ntrain_mat, hp_gamma_vec, /*store_hp_grad_factors=*/false);
    const arma::mat dense_mat = build_K_mat(kernel_case, X_ndim_ntrain_mat, hp_gamma_vec);
    const double fill_err = calc_lower_err(buffer_mat, dense_mat) / arma::abs(dense_mat).max();

    const gpflash::kernel::HpGradInputs hp_grad_inputs =
            gpflash::kernel::make_hp_grad_inputs(X_ndim_ntrain_mat, arma::mat(), hp_gamma_vec, arma::vec(), true);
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

// Every factor underflows to zero, and gamma_sq_r_vec squared would overflow: a product in the wrong order gives NaN.
bool test_far_pair(const KernelCase& kernel_case) {
    const std::string name = std::string("far_pair: ") + kernel_case.label;
    const int n_dim = 2;
    const arma::mat X_ndim_ntrain_mat = {{0.0, 1.0}, {0.0, -1.0}};
    const arma::vec hp_gamma_vec = {1e80, 1e80};
    const gpflash::kernel::HpGradInputs hp_grad_inputs =
            gpflash::kernel::make_hp_grad_inputs(X_ndim_ntrain_mat, arma::mat(), hp_gamma_vec, arma::vec(), true);

    const double rdot_sq_norm = calc_rdot_sq_norm(X_ndim_ntrain_mat.col(1) - X_ndim_ntrain_mat.col(0), hp_gamma_vec);
    double kern_val = rdot_sq_norm, kern_common_rdot = 0.0, kern_common_rdot2 = 0.0, kern_common_rdot3 = 0.0;
    kernel_case.kern_fun.calc_kern_val_and_common_rdot_with_f_grad_inplace(
            &kern_val, 1, nullptr, &kern_common_rdot, &kern_common_rdot2, &kern_common_rdot3);
    const bool is_factors_zero =
            kern_val == 0.0 && kern_common_rdot == 0.0 && kern_common_rdot2 == 0.0 && kern_common_rdot3 == 0.0;

    const arma::mat adjoint_blk_mat = make_points(n_dim + 1, n_dim + 1) + 0.3;
    arma::vec scratch_vec(3 * n_dim);
    arma::vec contraction_vec(n_dim, arma::fill::zeros);
    kernel_case.kern_fun.add_hp_gradient_contribution_with_f_grad(
            hp_grad_inputs,
            1,
            0,
            adjoint_blk_mat.memptr(),
            kern_common_rdot,
            kern_common_rdot2,
            kern_common_rdot3,
            scratch_vec.memptr(),
            contraction_vec.memptr());

    // The fill and the query reach the same products. Only the diagonal blocks' gamma^2 is left.
    const arma::mat buffer_mat =
            build_buffer_mat(kernel_case.kern_fun, X_ndim_ntrain_mat, hp_gamma_vec, /*store_hp_grad_factors=*/false);
    const bool is_blk_zero = arma::all(arma::vectorise(buffer_mat.submat(n_dim + 1, 0, 2 * n_dim + 1, n_dim)) == 0.0);
    const arma::vec lin_sol_vec(2 * (n_dim + 1), arma::fill::ones);
    const arma::mat Xdot_ntrain_ndim_mat = make_Xdot_ntrain_ndim_mat(X_ndim_ntrain_mat, hp_gamma_vec);
    const arma::vec xdot_post_vec = hp_gamma_vec % X_ndim_ntrain_mat.col(0);
    arma::vec kern_common_rdot_post_vec, kern_common_rdot2_post_vec;
    kernel_case.kern_fun.calc_cross_kern_with_f_grad_vec(
            Xdot_ntrain_ndim_mat,
            xdot_post_vec,
            hp_gamma_vec,
            nullptr,
            &kern_common_rdot_post_vec,
            &kern_common_rdot2_post_vec);
    const arma::vec d_kern_sum_vec = kernel_case.kern_fun.calc_d_kern_sum_d_x_post_with_f_grad(
            Xdot_ntrain_ndim_mat,
            xdot_post_vec,
            hp_gamma_vec,
            kern_common_rdot_post_vec,
            kern_common_rdot2_post_vec,
            lin_sol_vec);

    return report(
            name.c_str(),
            is_factors_zero && arma::all(contraction_vec == 0.0) && is_blk_zero && d_kern_sum_vec.is_finite());
}

// Validation reads is_f_grad_capable. Past it, a method that reaches a kernel's own factors refuses; the two sums that
// take those factors as arguments are the family's chain rules, so on a radial kernel they have nothing to refuse.
bool test_unsupported_kernels() {
    const int n_dim = 2;
    const int n_train = 3;
    const arma::mat X_ndim_ntrain_mat = make_points(n_dim, n_train);
    const arma::vec hp_gamma_vec = make_gamma_vec(n_dim);
    const arma::mat Xdot_ntrain_ndim_mat = make_Xdot_ntrain_ndim_mat(X_ndim_ntrain_mat, hp_gamma_vec);
    const arma::mat Xdot_ndim_ntrain_mat = Xdot_ntrain_ndim_mat.t();
    const arma::vec xdot_post_vec = Xdot_ndim_ntrain_mat.col(0) + 0.1;
    const arma::vec hp_kern_extra_vec(1, arma::fill::ones);
    const arma::vec lin_sol_vec(n_train * (n_dim + 1), arma::fill::ones);
    const arma::vec factor_vec(n_train, arma::fill::ones);
    const arma::mat adjoint_blk_mat(n_dim + 1, n_dim + 1, arma::fill::ones);
    const gpflash::kernel::HpGradInputs hp_grad_inputs =
            gpflash::kernel::make_hp_grad_inputs(X_ndim_ntrain_mat, arma::mat(), hp_gamma_vec, arma::vec(), true);

    bool pass = true;
    for (const KernelId kernel_id :
         {KernelId::Matern32, KernelId::RatQuad, KernelId::Periodic, KernelId::Linear, KernelId::Quadratic}) {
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
                           Xdot_ntrain_ndim_mat,
                           hp_gamma_vec,
                           0,
                           hp_kern_extra_ptr,
                           buffer_mat.memptr(),
                           scratch_vec.memptr(),
                           /*store_hp_grad_factors=*/false);
               });
        pass = pass && throws_not_implemented([&] {
                   kern_fun.calc_cross_kern_with_f_grad_vec(
                           Xdot_ntrain_ndim_mat, xdot_post_vec, hp_gamma_vec, hp_kern_extra_ptr, nullptr, nullptr);
               });
        pass = pass && throws_not_implemented([&] {
                   kern_fun.calc_cross_kern_with_f_grad_mat(
                           Xdot_ntrain_ndim_mat,
                           Xdot_ndim_ntrain_mat,
                           hp_gamma_vec,
                           hp_kern_extra_ptr,
                           nullptr,
                           nullptr);
               });

        // A stationary kernel reaches the diagonal scale. An inner product kernel has its own varying diagonal.
        if (kernel_id != KernelId::Linear && kernel_id != KernelId::Quadratic)
            pass = pass && throws_not_implemented([&] { kern_fun.calc_d_kern_diag_d_hp_gamma_mat(hp_grad_inputs); });

        // Off the radial family, the base's defaults refuse the two sums as well.
        if (kernel_id == KernelId::Matern32 || kernel_id == KernelId::RatQuad) continue;
        pass = pass && throws_not_implemented([&] {
                   kern_fun.add_hp_gradient_contribution_with_f_grad(
                           hp_grad_inputs,
                           1,
                           0,
                           adjoint_blk_mat.memptr(),
                           1.0,
                           1.0,
                           1.0,
                           scratch_vec.memptr(),
                           &kern_common_rdot);
               });
        pass = pass && throws_not_implemented([&] {
                   kern_fun.calc_d_kern_sum_d_x_post_with_f_grad(
                           Xdot_ntrain_ndim_mat, xdot_post_vec, hp_gamma_vec, factor_vec, factor_vec, lin_sol_vec);
               });
        pass = pass && throws_not_implemented([&] {
                   kern_fun.calc_d_kern_sum_d_x_post_with_f_grad_batch(
                           Xdot_ntrain_ndim_mat,
                           Xdot_ndim_ntrain_mat,
                           Xdot_ndim_ntrain_mat,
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
    for (const KernelCase& kernel_case : {make_sq_exp_case(), make_matern_case()}) {
        ok &= test_shape_factors(kernel_case);
        ok &= test_block_differences(kernel_case);
        ok &= test_point_column_fill(kernel_case);
        ok &= test_factor_placement(kernel_case);
        ok &= test_block_contraction(kernel_case);
        ok &= test_duplicate_points(kernel_case);
        ok &= test_post_cross_covariance(kernel_case);
        ok &= test_x_post_contraction(kernel_case);
        ok &= test_threaded_batch(kernel_case);
        ok &= test_diag_derivative(kernel_case);
        ok &= test_small_sizes(kernel_case);
        ok &= test_query_on_training_point(kernel_case);
        ok &= test_near_duplicate_pair(kernel_case);
        ok &= test_wide_gamma_range(kernel_case);
        ok &= test_far_pair(kernel_case);
    }
    ok &= test_unsupported_kernels();
    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");

    return ok ? 0 : 1;
}
