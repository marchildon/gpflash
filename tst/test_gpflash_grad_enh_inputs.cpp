// The inputs of a gradient-enhanced (GE) model and the shared stages generalized for it, with GF for a gradient-free
// model. Each behavior in its own function:
//
//    1) row_counts, row_maps    the rows per point, the order of Sigma, and which row holds what
//    2) f_data_train_vec        the data vector in point-major order: each point's value, then its gradient
//    3) basis_grad_rows         the mean model basis's derivative rows for a constant and for degrees 1 and 2, and
//                               the value rows the optimizer's residual variance reads back
//    4) training_data_checks    the gradient data's shape and finiteness, and no gradient noise without gradient data
//    5) select_sig2_f_grad      the gradient noise in force, known or estimated
//    6) sigma_noise_pattern     Sigma's diagonal: sigma_f^2 on the value rows, sigma_f_grad^2 on the derivative rows
//    7) noise_derivatives       diag(Psi) summed by row kind, d(MLL)/d(sigma_k^2) with V on both row kinds, and
//                               the noise-free test and check on the two variances
//    8) hp_optz_layout_block    the appended Sig2FGrad block, Sig2K searched for gradient noise alone, and its
//                               bounds checked only where it is searched
//    9) hp_at_bound_report      a GF fit report unchanged, and the gradient noise's line where it was searched
//   10) input_hash              the gradient data and its noise enter the cache hash and the training data hash, and
//                               the cache hashes are pinned, so a file saved by an earlier release still matches
//
// Stages 1 to 7 and 10 also run with partial gradients. Every case is a few points in two dimensions, so the file runs
// in milliseconds.
#include <armadillo>
#include <cmath>
#include <cstdio>
#include <utility>  // std::pair

#include "GpFlashGradEnhTestSupport.hpp"
#include "GpFlashTestSupport.hpp"
#include "gpflash/assembly/SigmaGrad.hpp"                      // calc_psi_diag_row_sums
#include "gpflash/assembly/SigmaMatrix.hpp"                    // build_sigma_corr_inplace
#include "gpflash/mean/MeanModel.hpp"                          // MeanModel, calc_train_basis_mat
#include "gpflash/optimization/HpOptimizer.hpp"                // calc_training_data_hash
#include "gpflash/optimization/search_space/HpAtBound.hpp"     // to_hp_at_bound, to_summary_string
#include "gpflash/optimization/search_space/HpOptzLayout.hpp"  // the appended block
#include "gpflash/optimization/search_space/OptzOptions.hpp"   // check_optz_options
#include "gpflash/posterior_cache/CacheInputHash.hpp"          // calc_posterior_input_hash
#include "gpflash/training/EvalMll.hpp"                        // eval_mll
#include "gpflash/training/EvalVariances.hpp"                  // EvalVariances, is_noise_free
#include "gpflash/training/MllTrainInputs.hpp"                 // build_f_data_train_vec, build_f_val_row_basis_mat

using gpflash::KernMatRowLayout;
using gpflash::detail::make_kern_mat_row_layout;
using gpflash_test::rejects;
using gpflash_test::report;

namespace {

// Three points in two dimensions, with values and gradients that are all distinct, so a misplaced entry shows.
gpflash::TrainingData make_grad_enh_data() {
    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat = {{0.1, 0.5, 0.9}, {0.2, 0.4, 0.7}};
    train_data.f_val_train_vec = {1.0, 2.0, 3.0};
    train_data.f_grad_train_nder_ntrainwder_mat = {{10.0, 20.0, 30.0}, {11.0, 21.0, 31.0}};
    return train_data;
}

// The same points with one derivative, in the first input, at the first two.
gpflash::TrainingData make_partial_data() {
    gpflash::TrainingData train_data = make_grad_enh_data();
    train_data.f_grad_train_nder_ntrainwder_mat = {{10.0, 20.0}};
    train_data.n_train_w_der = 2;
    train_data.n_der = 1;
    return train_data;
}

bool test_row_counts(const char* name) {
    gpflash::TrainingData train_data = make_grad_enh_data();
    const KernMatRowLayout grad_enh_layout = make_kern_mat_row_layout(train_data);
    const bool is_grad_enh_right = grad_enh_layout.has_f_grad() && grad_enh_layout.n_train == 3
            && grad_enh_layout.n_dim == 2 && grad_enh_layout.n_row_per_point_w_der() == 3
            && grad_enh_layout.n_row() == 9;

    train_data.f_grad_train_nder_ntrainwder_mat.reset();
    const KernMatRowLayout grad_free_layout = make_kern_mat_row_layout(train_data);
    const bool is_grad_free_right = !grad_free_layout.has_f_grad() && grad_free_layout.n_row() == 3;

    const KernMatRowLayout partial_layout = make_kern_mat_row_layout(make_partial_data());
    const bool is_partial_right = partial_layout.has_f_grad() && partial_layout.n_train == 3
            && partial_layout.n_dim == 2 && partial_layout.n_row_per_point_w_der() == 2 && partial_layout.n_row() == 5;

    return report(name, is_grad_enh_right && is_grad_free_right && is_partial_right);
}

// Every row has one owner: counting the rows point by point meets each row once, in order, and the way back agrees.
bool test_row_maps(const char* name) {
    const int n_train = 5;
    const int n_dim = 4;
    bool pass = true;
    // Gradient-free, every derivative, some of the points, some of the inputs, and some of both.
    for (const std::pair<int, int>& counts :
         {std::make_pair(0, 0),
          std::make_pair(n_train, n_dim),
          std::make_pair(2, n_dim),
          std::make_pair(n_train, 3),
          std::make_pair(2, 3)}) {
        KernMatRowLayout kern_mat_row_layout;
        kern_mat_row_layout.n_train = n_train;
        kern_mat_row_layout.n_dim = n_dim;
        kern_mat_row_layout.n_train_w_der = counts.first;
        kern_mat_row_layout.n_der = counts.second;

        int idx_row = 0;
        for (int i_train = 0; i_train < n_train; ++i_train) {
            pass = pass && kern_mat_row_layout.idx_val_row(i_train) == idx_row;
            const int n_row_in_blk = i_train < counts.first ? counts.second + 1 : 1;
            for (int i_blk_row = 0; i_blk_row < n_row_in_blk; ++i_blk_row, ++idx_row)
                pass = pass && kern_mat_row_layout.idx_point(idx_row) == i_train
                        && kern_mat_row_layout.idx_row_in_blk(idx_row) == i_blk_row
                        && kern_mat_row_layout.is_val_row(idx_row) == (i_blk_row == 0);
        }
        pass = pass && kern_mat_row_layout.n_row() == idx_row;
    }
    return report(name, pass);
}

bool test_f_data_train_vec(const char* name) {
    const gpflash::TrainingData train_data = make_grad_enh_data();
    const arma::vec f_data_train_vec =
            gpflash::detail::build_f_data_train_vec(train_data, gpflash::detail::make_kern_mat_row_layout(train_data));
    const arma::vec expected_vec = {1.0, 10.0, 11.0, 2.0, 20.0, 21.0, 3.0, 30.0, 31.0};
    const bool is_grad_enh_right = arma::approx_equal(f_data_train_vec, expected_vec, "absdiff", 0.0);

    // Gradient-free: the values themselves.
    gpflash::TrainingData grad_free_data = train_data;
    grad_free_data.f_grad_train_nder_ntrainwder_mat.reset();
    const arma::vec grad_free_f_data_vec = gpflash::detail::build_f_data_train_vec(
            grad_free_data, gpflash::detail::make_kern_mat_row_layout(grad_free_data));
    const bool is_grad_free_right =
            arma::approx_equal(grad_free_f_data_vec, train_data.f_val_train_vec, "absdiff", 0.0);

    const gpflash::TrainingData partial_data = make_partial_data();
    const bool is_partial_right = arma::approx_equal(
            gpflash::detail::build_f_data_train_vec(
                    partial_data, gpflash::detail::make_kern_mat_row_layout(partial_data)),
            arma::vec{1.0, 10.0, 2.0, 20.0, 3.0},
            "absdiff",
            0.0);

    return report(name, is_grad_enh_right && is_grad_free_right && is_partial_right);
}

bool test_basis_grad_rows(const char* name) {
    const gpflash::TrainingData train_data = make_grad_enh_data();
    const arma::mat& X_ndim_ntrain_mat = train_data.X_ndim_ntrain_mat;

    // A constant, x_0^1 and x_1^2: basis = [1, x_0, x_1^2], derivative rows [0, 1, 0] and [0, 0, 2 x_1].
    gpflash::mean::MeanModel mean_model;
    mean_model.has_constant = true;
    mean_model.degree_vec = {1, 2};
    const arma::mat Basis_nrow_nbasis_mat = gpflash::mean::calc_train_basis_mat(
            mean_model, X_ndim_ntrain_mat, make_kern_mat_row_layout(train_data), "test");

    arma::mat expected_mat(9, 3, arma::fill::zeros);
    for (arma::uword i_train = 0; i_train < 3; ++i_train) {
        const double x_0 = X_ndim_ntrain_mat(0, i_train), x_1 = X_ndim_ntrain_mat(1, i_train);
        expected_mat.row(3 * i_train) = arma::rowvec{1.0, x_0, x_1 * x_1};
        expected_mat.row(3 * i_train + 1) = arma::rowvec{0.0, 1.0, 0.0};
        expected_mat.row(3 * i_train + 2) = arma::rowvec{0.0, 0.0, 2.0 * x_1};
    }
    const bool is_basis_right = Basis_nrow_nbasis_mat.n_rows == 9 && Basis_nrow_nbasis_mat.n_cols == 3
            && arma::approx_equal(Basis_nrow_nbasis_mat, expected_mat, "absdiff", 1e-15);

    // The gradient-free basis is unchanged: the value rows alone.
    const arma::mat Basis_ntrain_nbasis_mat = gpflash::mean::calc_train_basis_mat(
            mean_model, X_ndim_ntrain_mat, make_kern_mat_row_layout(X_ndim_ntrain_mat, /*has_f_grad=*/false), "test");
    const bool is_grad_free_right =
            arma::approx_equal(Basis_ntrain_nbasis_mat, mean_model.calc_basis_mat(X_ndim_ntrain_mat), "absdiff", 0.0);

    // The partial basis has the rows above that its data keeps.
    const KernMatRowLayout partial_layout = make_kern_mat_row_layout(make_partial_data());
    const arma::mat Partial_basis_mat =
            gpflash::mean::calc_train_basis_mat(mean_model, X_ndim_ntrain_mat, partial_layout, "test");
    const arma::uvec idx_kept_row_vec = {0, 1, 3, 4, 6};
    const bool is_partial_right = Partial_basis_mat.n_rows == 5
            && arma::approx_equal(Partial_basis_mat, expected_mat.rows(idx_kept_row_vec), "absdiff", 1e-15);

    // The value rows read back, as the optimizer's residual variance takes them.
    gpflash::detail::MllTrainInputs mll_train_inputs;
    mll_train_inputs.kern_mat_row_layout = make_kern_mat_row_layout(train_data);
    mll_train_inputs.Basis_nrow_nbasis_mat = Basis_nrow_nbasis_mat;
    bool is_f_val_rows_right = arma::approx_equal(
            gpflash::detail::build_f_val_row_basis_mat(mll_train_inputs), Basis_ntrain_nbasis_mat, "absdiff", 0.0);
    mll_train_inputs.kern_mat_row_layout = partial_layout;
    mll_train_inputs.Basis_nrow_nbasis_mat = Partial_basis_mat;
    is_f_val_rows_right = is_f_val_rows_right
            && arma::approx_equal(gpflash::detail::build_f_val_row_basis_mat(mll_train_inputs),
                                  Basis_ntrain_nbasis_mat,
                                  "absdiff",
                                  0.0);

    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "grad_enh %d  grad_free %d  partial %d  f_val_rows %d",
            is_basis_right,
            is_grad_free_right,
            is_partial_right,
            is_f_val_rows_right);
    return report(name, is_basis_right && is_grad_free_right && is_partial_right && is_f_val_rows_right, detail);
}
bool test_training_data_checks(const char* name) {
    using gpflash::detail::check_training_data;
    const gpflash::TrainingData train_data = make_grad_enh_data();
    const bool accepted = gpflash_test::accepts([&] { check_training_data(train_data, "test"); });

    const bool rejected[] = {
            rejects([&] {
                gpflash::TrainingData broken = train_data;
                broken.f_grad_train_nder_ntrainwder_mat = arma::ones<arma::mat>(2, 2);  // one point short
                check_training_data(broken, "test");
            }),
            rejects([&] {
                gpflash::TrainingData broken = train_data;
                broken.f_grad_train_nder_ntrainwder_mat = arma::ones<arma::mat>(3, 3);  // one dimension too many
                check_training_data(broken, "test");
            }),
            rejects([&] {
                gpflash::TrainingData broken = train_data;
                broken.f_grad_train_nder_ntrainwder_mat(1, 2) = arma::datum::nan;
                check_training_data(broken, "test");
            }),
            rejects([&] {
                gpflash::TrainingData broken = train_data;
                broken.f_grad_train_nder_ntrainwder_mat(0, 1) = arma::datum::inf;
                check_training_data(broken, "test");
            }),
            rejects([&] {
                gpflash::TrainingData broken = train_data;
                broken.sig2_f_grad = arma::datum::nan;
                check_training_data(broken, "test");
            }),
            rejects([&] {
                gpflash::TrainingData broken = train_data;
                broken.f_grad_train_nder_ntrainwder_mat.reset();
                broken.sig2_f_grad = 1e-3;  // gradient noise without gradient data
                check_training_data(broken, "test");
            }),
            rejects([&] {
                gpflash::TrainingData broken = train_data;
                broken.sig2_f_val = arma::ones<arma::vec>(9);  // one per row of Sigma, not one per point
                check_training_data(broken, "test");
            }),
    };
    bool all_rejected = true;
    for (const bool is_rejected : rejected) all_rejected = all_rejected && is_rejected;

    // The counts, and the noise per input, against the matrix and against X.
    const auto partial_rejects = [&](const auto& break_data) {
        gpflash::TrainingData broken = make_partial_data();
        break_data(broken);
        return rejects([&] { check_training_data(broken, "test"); });
    };
    using gpflash::TrainingData;
    const bool partial_rejected[] = {
            partial_rejects([](TrainingData& broken) { broken.n_train_w_der = 0; }),  // all, but the matrix has two
            partial_rejects([](TrainingData& broken) { broken.n_train_w_der = 1; }),
            partial_rejects([](TrainingData& broken) { broken.n_der = 2; }),
            partial_rejects([](TrainingData& broken) { broken.n_train_w_der = -1; }),
            partial_rejects([](TrainingData& broken) { broken.n_der = -1; }),
            partial_rejects([](TrainingData& broken) {  // one point more than X has
                broken.n_train_w_der = 4;
                broken.f_grad_train_nder_ntrainwder_mat.ones(1, 4);
            }),
            partial_rejects([](TrainingData& broken) {  // one input more than X has
                broken.n_der = 3;
                broken.f_grad_train_nder_ntrainwder_mat.ones(3, 2);
            }),
            partial_rejects([](TrainingData& broken) {
                broken.sig2_f_grad = {0.1, 0.2};
            }),  // one per input of X
            partial_rejects([](TrainingData& broken) { broken.sig2_f_grad = {-0.1}; }),
            partial_rejects([](TrainingData& broken) { broken.sig2_f_grad = -0.1; }),
            // Each field that describes the gradient data, without it.
            partial_rejects([](TrainingData& broken) {
                broken.f_grad_train_nder_ntrainwder_mat.reset();
                broken.n_der = 0;
            }),
            partial_rejects([](TrainingData& broken) {
                broken.f_grad_train_nder_ntrainwder_mat.reset();
                broken.n_train_w_der = 0;
            }),
            partial_rejects([](TrainingData& broken) {
                broken = make_grad_enh_data();
                broken.f_grad_train_nder_ntrainwder_mat.reset();
                broken.sig2_f_grad = {0.1, 0.1};
            }),
    };
    for (const bool is_rejected : partial_rejected) all_rejected = all_rejected && is_rejected;
    gpflash::TrainingData partial_data = make_partial_data();
    partial_data.sig2_f_grad = {0.1};
    const bool partial_accepted = gpflash_test::accepts([&] { check_training_data(partial_data, "test"); });

    // Per-point noise stays one variance per point with gradient data.
    gpflash::TrainingData per_point_data = train_data;
    per_point_data.sig2_f_val = {0.1, 0.2, 0.3};
    const bool per_point_accepted = gpflash_test::accepts([&] { check_training_data(per_point_data, "test"); });
    return report(name, accepted && all_rejected && per_point_accepted && partial_accepted);
}

bool test_select_sig2_f_grad(const char* name) {
    using gpflash::detail::select_sig2_f_grad;
    gpflash::TrainingData train_data = make_grad_enh_data();
    const double unset = -1.0;

    train_data.sig2_f_grad = 0.0;
    const bool is_noise_free_zero = select_sig2_f_grad(train_data, unset, "test") == 0.0;
    train_data.sig2_f_grad = 2e-3;
    const bool is_fixed_kept = select_sig2_f_grad(train_data, unset, "test") == 2e-3;
    const bool fixed_with_estimate_rejected = rejects([&] { select_sig2_f_grad(train_data, 5e-3, "test"); });
    train_data.sig2_f_grad = gpflash::NoiseSpec::estimated();
    const bool is_estimate_read = select_sig2_f_grad(train_data, 5e-3, "test") == 5e-3;
    const bool missing_estimate_rejected = rejects([&] { select_sig2_f_grad(train_data, unset, "test"); });

    // Known noise per input leaves nothing to estimate.
    train_data.sig2_f_grad = {0.1, 0.2};
    const bool is_per_input_right = select_sig2_f_grad(train_data, unset, "test") == 0.0
            && rejects([&] { select_sig2_f_grad(train_data, 5e-3, "test"); });

    // Without gradient data the variance is 0, and an estimate in the hyperparameters is refused.
    gpflash::TrainingData grad_free_data = make_grad_enh_data();
    grad_free_data.f_grad_train_nder_ntrainwder_mat.reset();
    const bool is_grad_free_zero = select_sig2_f_grad(grad_free_data, unset, "test") == 0.0;
    const bool grad_free_estimate_rejected = rejects([&] { select_sig2_f_grad(grad_free_data, 5e-3, "test"); });

    const bool pass = is_noise_free_zero && is_fixed_kept && fixed_with_estimate_rejected && is_estimate_read
            && missing_estimate_rejected && is_per_input_right && is_grad_free_zero && grad_free_estimate_rejected;
    return report(name, pass);
}

bool test_sigma_noise_pattern(const char* name) {
    // Two points in two dimensions, three rows each. Off-diagonal entries are untouched, so the buffer starts at zero.
    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat = arma::zeros<arma::mat>(2, 2);
    train_data.f_grad_train_nder_ntrainwder_mat = arma::zeros<arma::mat>(2, 2);  // present, so three rows per point
    const double eta = 0.5, hp_sig2_k = 2.0, sig2_f_val = 0.1, sig2_f_grad = 0.3;
    const arma::vec noise_var_vec = gpflash::detail::calc_noise_var_vec(train_data, sig2_f_val, sig2_f_grad);
    const arma::vec expected_noise_var_vec = {
            sig2_f_val, sig2_f_grad, sig2_f_grad, sig2_f_val, sig2_f_grad, sig2_f_grad};
    const bool is_noise_right = arma::approx_equal(noise_var_vec, expected_noise_var_vec, "absdiff", 0.0);

    // A noise variance per point takes sig2_f_val's place on that point's value row.
    train_data.sig2_f_val = {0.7, 0.9};
    const arma::vec per_point_noise_var_vec = gpflash::detail::calc_noise_var_vec(train_data, sig2_f_val, sig2_f_grad);
    const bool is_per_point_right =
            arma::approx_equal(per_point_noise_var_vec, arma::vec{0.7, 0.3, 0.3, 0.9, 0.3, 0.3}, "absdiff", 0.0);

    // A noise variance per input takes sig2_f_grad's place, and a point without derivatives has its value row alone.
    train_data.sig2_f_val = sig2_f_val;
    train_data.sig2_f_grad = {0.3, 0.4};
    bool is_per_input_right = arma::approx_equal(
            gpflash::detail::calc_noise_var_vec(train_data, sig2_f_val, 0.0),
            arma::vec{0.1, 0.3, 0.4, 0.1, 0.3, 0.4},
            "absdiff",
            0.0);
    train_data.n_train_w_der = 1;
    is_per_input_right = is_per_input_right
            && arma::approx_equal(
                                 gpflash::detail::calc_noise_var_vec(train_data, sig2_f_val, 0.0),
                                 arma::vec{0.1, 0.3, 0.4, 0.1},
                                 "absdiff",
                                 0.0);

    // V goes into K_corr, so Sigma_corr adds only the nugget. One noise variance on a unit diagonal stays out of it.
    const arma::vec kern_diag_noise_vec = gpflash::detail::calc_kern_diag_noise_vec(noise_var_vec, hp_sig2_k, false);
    const bool is_kern_diag_noise_right =
            arma::approx_equal(kern_diag_noise_vec, expected_noise_var_vec / hp_sig2_k, "absdiff", 1e-15)
            && gpflash::detail::calc_kern_diag_noise_vec(
                       arma::vec(sig2_f_val * arma::ones<arma::vec>(6)), hp_sig2_k, true)
                       .is_empty();
    arma::mat Sigma_corr_mat_lower(6, 6, arma::fill::zeros);
    gpflash::detail::build_sigma_corr_inplace(
            Sigma_corr_mat_lower, eta, noise_var_vec, hp_sig2_k, /*has_noise_in_K_corr=*/true);
    const bool is_diag_right = arma::all(arma::abs(Sigma_corr_mat_lower.diag() - hp_sig2_k * eta) <= 1e-15);
    const bool is_off_diag_untouched =
            arma::accu(arma::abs(Sigma_corr_mat_lower)) == arma::accu(arma::abs(Sigma_corr_mat_lower.diag()));
    return report(
            name,
            is_noise_right && is_per_point_right && is_per_input_right && is_kern_diag_noise_right && is_diag_right
                    && is_off_diag_untouched);
}

bool test_noise_derivatives(const char* name) {
    // Two points in two dimensions; powers of two, so every sum below is exact.
    const arma::vec psi_diag_vec = {1.0, 2.0, 4.0, 8.0, 16.0, 32.0};
    const gpflash::detail::PsiDiagRowSums sums = gpflash::detail::calc_psi_diag_row_sums(
            psi_diag_vec, make_kern_mat_row_layout(/*n_train=*/2, /*n_dim=*/2, /*has_f_grad=*/true));
    const gpflash::detail::PsiDiagRowSums partial_sums = gpflash::detail::calc_psi_diag_row_sums(
            arma::vec(psi_diag_vec.head(5)), make_kern_mat_row_layout(make_partial_data()));
    const bool is_sums_right = sums.f_val_row_sum == 9.0 && sums.f_der_row_sum == 54.0
            && partial_sums.f_val_row_sum == 21.0 && partial_sums.f_der_row_sum == 10.0;

    // (<Psi, Sigma> - sigma_f^2 value sum - sigma_f_grad^2 gradient sum) / sigma_k^2 = (1 - 0.5 9 - 0.25 54) / 2,
    // with the noise of each row (calc_noise_var_vec) on the diagonal of V.
    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat = arma::zeros<arma::mat>(2, 2);
    train_data.f_grad_train_nder_ntrainwder_mat = arma::zeros<arma::mat>(2, 2);
    const arma::vec noise_var_vec = gpflash::detail::calc_noise_var_vec(train_data, 0.5, 0.25);
    const double d_mll_d_hp_sig2_k = gpflash::detail::calc_d_mll_d_hp_sig2_k(1.0, psi_diag_vec, noise_var_vec, 2.0);
    const bool is_sig2_k_right = d_mll_d_hp_sig2_k == -8.5;

    // Noise-free only with neither noise, and a negative (unresolved) gradient noise is refused.
    gpflash::detail::EvalVariances eval_variances;
    const bool is_noise_free_without_noise = gpflash::detail::is_noise_free(train_data, eval_variances);
    eval_variances.sig2_f_grad = 1e-3;
    const bool is_noisy_with_grad_noise = !gpflash::detail::is_noise_free(train_data, eval_variances);
    eval_variances.sig2_f_grad = 0.0;
    gpflash::TrainingData per_input_data = train_data;
    per_input_data.sig2_f_grad = {0.0, 0.0};
    const bool is_noise_free_with_zeros = gpflash::detail::is_noise_free(per_input_data, eval_variances);
    per_input_data.sig2_f_grad = {0.0, 1e-3};
    const bool is_noisy_per_input = !gpflash::detail::is_noise_free(per_input_data, eval_variances);
    eval_variances.sig2_f_grad = -1.0;
    const bool unresolved_rejected = rejects([&] { gpflash::detail::check_eval_variances(eval_variances, "test"); });

    const bool pass = is_sums_right && is_sig2_k_right && is_noise_free_without_noise && is_noisy_with_grad_noise
            && is_noise_free_with_zeros && is_noisy_per_input && unresolved_rejected;
    return report(name, pass);
}

bool test_hp_optz_layout_block(const char* name) {
    using gpflash::HpBlock;
    using gpflash::NoiseRequest;
    // Both noises estimated: gamma (2), sigma_k^2, sigma_f^2, then the appended sigma_f_grad^2.
    const gpflash::HpOptzLayout both_layout = gpflash_test::build_hp_optz_layout(
            2, 0, NoiseRequest::Estimate, NoiseRequest::Estimate, /*is_hp_sig2_k_fixed=*/false, "test");
    const bool is_both_right = both_layout.n_hp_optz() == 5 && both_layout.offset(HpBlock::Sig2K) == 2
            && both_layout.offset(HpBlock::Sig2FVal) == 3 && both_layout.offset(HpBlock::Sig2FGrad) == 4;

    // Noise on the gradient data alone still leaves sigma_k^2 without a closed form, so it is searched.
    const gpflash::HpOptzLayout grad_only_layout = gpflash_test::build_hp_optz_layout(
            2, 0, NoiseRequest::NoiseFree, NoiseRequest::Fixed, /*is_hp_sig2_k_fixed=*/false, "test");
    const bool is_grad_only_right = grad_only_layout.is_searched(HpBlock::Sig2K)
            && !grad_only_layout.is_searched(HpBlock::Sig2FVal) && !grad_only_layout.is_searched(HpBlock::Sig2FGrad);

    // The codec round-trips the Sig2FGrad block.
    gpflash::HpVal hp_val_struct;
    hp_val_struct.hp_gamma_vec = {1.5, 2.5};
    hp_val_struct.hp_sig2_k = 3.0;
    hp_val_struct.hp_sig2_f_val = 0.1;
    hp_val_struct.hp_sig2_f_grad = 0.2;
    const gpflash::HpVal round_trip_struct =
            gpflash::detail::to_hp_val(both_layout, gpflash::detail::to_hp_optz_vec(both_layout, hp_val_struct));
    const bool is_round_trip_right = round_trip_struct.hp_sig2_f_grad == 0.2 && round_trip_struct.hp_sig2_f_val == 0.1
            && round_trip_struct.hp_sig2_k == 3.0
            && std::string(gpflash::to_hp_block_name(HpBlock::Sig2FGrad)) == "hp_sig2_f_grad";

    // The block's bounds and start are checked where it is searched, and ignored where it is not.
    gpflash::OptzOptions bad_bounds_opts;
    bad_bounds_opts.hp_sig2_f_grad.lb_vec = 1.0;
    bad_bounds_opts.hp_sig2_f_grad.ub_vec = 1e-3;
    gpflash::OptzOptions bad_init_opts;
    bad_init_opts.hp_sig2_f_grad.init_val_vec = -1.0;
    const bool bad_bounds_rejected =
            rejects([&] { gpflash::detail::check_optz_options(bad_bounds_opts, both_layout, "test"); });
    const bool bad_init_rejected =
            rejects([&] { gpflash::detail::check_optz_options(bad_init_opts, both_layout, "test"); });
    const bool unsearched_ignored = gpflash_test::accepts(
            [&] { gpflash::detail::check_optz_options(bad_bounds_opts, grad_only_layout, "test"); });

    // A set starting point counts by hp_sig2_f_grad alone, and must carry it where the block is searched.
    gpflash::OptzOptions init_opts;
    init_opts.hp_val_init_struct.hp_sig2_f_grad = 0.2;
    const bool is_init_seen = gpflash::detail::is_hp_val_init_set(init_opts);
    hp_val_struct.hp_sig2_f_grad = -1.0;
    const bool missing_init_rejected =
            rejects([&] { gpflash::detail::check_hp_val_init(hp_val_struct, both_layout, "test"); });

    const bool pass = is_both_right && is_grad_only_right && is_round_trip_right && bad_bounds_rejected
            && bad_init_rejected && unsearched_ignored && is_init_seen && missing_init_rejected;
    return report(name, pass);
}

bool test_hp_at_bound_report(const char* name) {
    using gpflash::NoiseRequest;
    // A GF fit with an estimated noise: no line for the gradient noise, which was never searched.
    const gpflash::HpOptzLayout grad_free_layout = gpflash_test::build_hp_optz_layout(
            2, 0, NoiseRequest::Estimate, NoiseRequest::NoiseFree, /*is_hp_sig2_k_fixed=*/false, "test");
    const std::string grad_free_str = gpflash::to_summary_string(gpflash::detail::to_hp_at_bound(
            grad_free_layout, arma::uvec(grad_free_layout.n_hp_optz(), arma::fill::zeros)));
    const bool is_grad_free_line_absent = grad_free_str.find("hp_sig2_f_grad") == std::string::npos
            && grad_free_str.find("hp_sig2_f_val") != std::string::npos;

    // A GE fit with the gradient noise held at a bound: its line, reading yes.
    const gpflash::HpOptzLayout grad_enh_layout = gpflash_test::build_hp_optz_layout(
            2, 0, NoiseRequest::NoiseFree, NoiseRequest::Estimate, /*is_hp_sig2_k_fixed=*/false, "test");
    arma::uvec flags_vec(grad_enh_layout.n_hp_optz(), arma::fill::zeros);
    flags_vec(grad_enh_layout.offset(gpflash::HpBlock::Sig2FGrad)) = 1;
    const gpflash::HpAtBound grad_enh_at_bound = gpflash::detail::to_hp_at_bound(grad_enh_layout, flags_vec);
    const std::string grad_enh_str = gpflash::to_summary_string(grad_enh_at_bound);
    const bool is_grad_enh_line_present =
            grad_enh_str.find("hp_sig2_f_grad at bound  yes") != std::string::npos && grad_enh_at_bound.has_any();

    return report(name, is_grad_free_line_absent && is_grad_enh_line_present);
}

bool test_input_hash(const char* name) {
    const gpflash::TrainingData grad_enh_data = make_grad_enh_data();
    gpflash::TrainingData grad_free_data = grad_enh_data;
    grad_free_data.f_grad_train_nder_ntrainwder_mat.reset();
    const gpflash::ModelOptions model_opts;
    const gpflash::mean::MeanModel mean_model = gpflash::mean::make_mean_model(model_opts, 2, "test");
    gpflash::HpVal hp_val_struct;
    hp_val_struct.hp_gamma_vec = {1.0, 1.0};
    hp_val_struct.hp_sig2_k = 1.0;
    const auto calc_hash = [&](const gpflash::TrainingData& train_data, const double sig2_f_grad) {
        return gpflash::cache::calc_posterior_input_hash(
                gpflash::kernel::KernelId::SqExp,
                mean_model,
                train_data,
                hp_val_struct,
                model_opts,
                /*n_post_cond_obs_max=*/0,
                0.0,
                sig2_f_grad);
    };

    // GF: the gradient noise argument is not read, and the hash of these inputs is pinned: changing it refuses every
    // saved file.
    gpflash::TrainingData pinned_data;
    pinned_data.X_ndim_ntrain_mat = {{0.0, 1.0, 2.0}, {3.0, 4.0, 5.0}};
    pinned_data.f_val_train_vec = {1.0, 2.0, 3.0};
    const bool is_grad_free_unaffected = calc_hash(grad_free_data, 0.0) == calc_hash(grad_free_data, 0.5)
            && calc_hash(pinned_data, 0.0) == 4241055936512073196ULL;
    // GE: the gradient data and its noise are both in it.
    gpflash::TrainingData other_grad_data = grad_enh_data;
    other_grad_data.f_grad_train_nder_ntrainwder_mat(1, 2) += 1.0;
    const bool is_grad_enh_distinct = calc_hash(grad_enh_data, 0.0) != calc_hash(grad_free_data, 0.0)
            && calc_hash(grad_enh_data, 0.0) != calc_hash(other_grad_data, 0.0)
            && calc_hash(grad_enh_data, 0.0) != calc_hash(grad_enh_data, 0.5);

    // The hash the processes sharing a fit compare sees them too.
    using gpflash::detail::calc_training_data_hash;
    gpflash::TrainingData other_noise_data = grad_enh_data;
    other_noise_data.sig2_f_grad = 0.5;
    const bool is_training_hash_distinct =
            calc_training_data_hash(grad_enh_data) != calc_training_data_hash(other_grad_data)
            && calc_training_data_hash(grad_enh_data) != calc_training_data_hash(other_noise_data)
            && calc_training_data_hash(grad_enh_data) != calc_training_data_hash(grad_free_data);

    // The counts in force are in it, 0 and the largest alike, so one matrix read as 2 x 3 and as 3 x 2 differs.
    gpflash::TrainingData explicit_data = grad_enh_data;
    explicit_data.n_train_w_der = 3;
    explicit_data.n_der = 2;
    gpflash::TrainingData per_input_data = grad_enh_data;
    per_input_data.sig2_f_grad = {0.1, 0.2};
    gpflash::TrainingData wide_data;
    wide_data.X_ndim_ntrain_mat = arma::ones<arma::mat>(3, 3);
    wide_data.f_val_train_vec = {1.0, 2.0, 3.0};
    wide_data.f_grad_train_nder_ntrainwder_mat = arma::ones<arma::mat>(2, 3);
    wide_data.n_der = 2;
    gpflash::TrainingData tall_data = wide_data;
    tall_data.f_grad_train_nder_ntrainwder_mat = arma::ones<arma::mat>(3, 2);
    tall_data.n_der = 0;
    tall_data.n_train_w_der = 2;
    const bool is_count_hash_right = calc_training_data_hash(grad_enh_data) == calc_training_data_hash(explicit_data)
            && calc_training_data_hash(grad_enh_data) != calc_training_data_hash(per_input_data)
            && calc_training_data_hash(wide_data) != calc_training_data_hash(tall_data);

    // The cache's hash sees them the same way. It is pinned, since saved files hold it: with every derivative, as from
    // format 1.2 on, and with some of them and their noise per input, as from 1.3 on.
    gpflash::TrainingData pinned_grad_data = pinned_data;
    pinned_grad_data.f_grad_train_nder_ntrainwder_mat = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
    gpflash::TrainingData pinned_partial_data = pinned_data;
    pinned_partial_data.f_grad_train_nder_ntrainwder_mat = {{1.0, 2.0}};
    pinned_partial_data.n_train_w_der = 2;
    pinned_partial_data.n_der = 1;
    pinned_partial_data.sig2_f_grad = {0.25};
    const bool is_cache_hash_right = calc_hash(pinned_grad_data, 0.5) == 3490555474072816328ULL
            && calc_hash(pinned_partial_data, 0.0) == 11712992190584950283ULL
            && calc_hash(grad_enh_data, 0.0) == calc_hash(explicit_data, 0.0)
            && calc_hash(grad_enh_data, 0.0) != calc_hash(per_input_data, 0.0)
            && calc_hash(wide_data, 0.0) != calc_hash(tall_data, 0.0);

    return report(
            name,
            is_grad_free_unaffected && is_grad_enh_distinct && is_training_hash_distinct && is_count_hash_right
                    && is_cache_hash_right);
}

}  // namespace

int main() {
    std::printf("== GpFlash gradient-enhanced inputs and shared stages ==\n");
    bool ok = true;
    ok &= test_row_counts("row_counts");
    ok &= test_row_maps("row_maps");
    ok &= test_f_data_train_vec("f_data_train_vec");
    ok &= test_basis_grad_rows("basis_grad_rows");
    ok &= test_training_data_checks("training_data_checks");
    ok &= test_select_sig2_f_grad("select_sig2_f_grad");
    ok &= test_sigma_noise_pattern("sigma_noise_pattern");
    ok &= test_noise_derivatives("noise_derivatives");
    ok &= test_hp_optz_layout_block("hp_optz_layout_block");
    ok &= test_hp_at_bound_report("hp_at_bound_report");
    ok &= test_input_hash("input_hash");
    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return ok ? 0 : 1;
}
