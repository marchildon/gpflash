// The dense forms a gradient-enhanced test compares against, built entry by entry from the definition of K_blk, the
// kernels that define it, and the comparison and error helpers. Shared so each test reads one reference.
#pragma once

#include <algorithm>
#include <armadillo>
#include <cmath>

#include "gpflash/core/Errors.hpp"             // ErrorNotImplemented
#include "gpflash/inputs/EigMaxUbMethod.hpp"   // EigMaxUbMethod
#include "gpflash/inputs/HpVal.hpp"            // HpVal
#include "gpflash/inputs/TrainingData.hpp"     // TrainingData
#include "gpflash/kernels/KernelDispatch.hpp"  // kernel_by_id
#include "gpflash/kernels/radial/Matern52.hpp"
#include "gpflash/kernels/radial/SqExp.hpp"

namespace gpflash_test {

using gpflash::kernel::KernelBase;
using gpflash::kernel::KernelId;

using FactorFun = double (*)(double, const double*);

// A kernel, with its unfactored forms, the static functions the factored loops are checked against, and its factors at
// rdot_norm = 0.
struct KernelCase {
    const char* label;
    const KernelBase& kern_fun;
    FactorFun calc_kern_val;
    FactorFun calc_kern_common_rdot;
    FactorFun calc_kern_common_rdot2;
    FactorFun calc_kern_common_rdot3;
    double f_grad_diag_scale;
    double kern_common_rdot2_at_zero;
    double kern_common_rdot3_at_zero;
};

inline KernelCase make_sq_exp_case() {
    using gpflash::kernel::SqExp;
    return KernelCase{
            "sq_exp",
            gpflash::kernel::kernel_by_id(KernelId::SqExp),
            SqExp::calc_kern_val_unfactored,
            SqExp::calc_kern_common_rdot_unfactored,
            SqExp::calc_kern_common_rdot2_unfactored,
            SqExp::calc_kern_common_rdot3_unfactored,
            1.0,
            1.0,
            -1.0};
}

inline KernelCase make_matern_case() {
    using gpflash::kernel::Matern52;
    return KernelCase{
            "matern_5_2",
            gpflash::kernel::kernel_by_id(KernelId::Matern52),
            Matern52::calc_kern_val_unfactored,
            Matern52::calc_kern_common_rdot_unfactored,
            Matern52::calc_kern_common_rdot2_unfactored,
            Matern52::calc_kern_common_rdot3_unfactored,
            5.0 / 3.0,
            25.0 / 3.0,
            0.0};
}

inline arma::vec make_gamma_vec(const int n_dim) {
    arma::vec hp_gamma_vec(n_dim);
    for (int i_dim = 0; i_dim < n_dim; ++i_dim) hp_gamma_vec(i_dim) = 0.7 + 0.45 * i_dim;
    return hp_gamma_vec;
}

inline double calc_rdot_sq_norm(const arma::vec& r_vec, const arma::vec& hp_gamma_vec) {
    const arma::vec rdot_vec = hp_gamma_vec % r_vec;
    return arma::dot(rdot_vec, rdot_vec);
}

// K_blk of a pair off the diagonal, from its definition: (n_dim + 1) square, for r_vec = x_i - x_j.
inline arma::mat build_K_blk_mat(const KernelCase& kernel_case, const arma::vec& r_vec, const arma::vec& hp_gamma_vec) {
    const int n_dim = static_cast<int>(r_vec.n_elem);
    const double rdot_sq_norm = calc_rdot_sq_norm(r_vec, hp_gamma_vec);
    const double kern_val = kernel_case.calc_kern_val(rdot_sq_norm, nullptr);
    const double kern_common_rdot = kernel_case.calc_kern_common_rdot(rdot_sq_norm, nullptr);
    const double kern_common_rdot2 = kernel_case.calc_kern_common_rdot2(rdot_sq_norm, nullptr);
    const arma::vec gamma_sq_r_vec = arma::square(hp_gamma_vec) % r_vec;

    arma::mat K_blk_mat(n_dim + 1, n_dim + 1);
    K_blk_mat(0, 0) = kern_val;
    for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
        K_blk_mat(0, 1 + i_dim) = -kern_common_rdot * gamma_sq_r_vec(i_dim);
        K_blk_mat(1 + i_dim, 0) = kern_common_rdot * gamma_sq_r_vec(i_dim);
        for (int i_dim_col = 0; i_dim_col < n_dim; ++i_dim_col)
            K_blk_mat(1 + i_dim, 1 + i_dim_col) =
                    -kern_common_rdot2 * gamma_sq_r_vec(i_dim) * gamma_sq_r_vec(i_dim_col);
        K_blk_mat(1 + i_dim, 1 + i_dim) -= kern_common_rdot * hp_gamma_vec(i_dim) * hp_gamma_vec(i_dim);
    }
    return K_blk_mat;
}

// K's lower triangle, point-major.
inline arma::mat build_K_mat(
        const KernelCase& kernel_case, const arma::mat& X_ndim_ntrain_mat, const arma::vec& hp_gamma_vec) {
    const int n_dim = static_cast<int>(X_ndim_ntrain_mat.n_rows);
    const int n_train = static_cast<int>(X_ndim_ntrain_mat.n_cols);
    const int n_row_per_point = n_dim + 1;
    arma::mat K_mat_lower(n_train * n_row_per_point, n_train * n_row_per_point, arma::fill::zeros);
    for (int i_train = 0; i_train < n_train; ++i_train) {
        const arma::uword idx_row_i = i_train * n_row_per_point;
        K_mat_lower(idx_row_i, idx_row_i) = 1.0;
        for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
            const double hp_gamma = hp_gamma_vec(i_dim);
            K_mat_lower(idx_row_i + 1 + i_dim, idx_row_i + 1 + i_dim) =
                    kernel_case.f_grad_diag_scale * hp_gamma * hp_gamma;
        }
        for (int j_train = 0; j_train < i_train; ++j_train) {
            const arma::uword idx_row_j = j_train * n_row_per_point;
            const arma::vec r_vec = X_ndim_ntrain_mat.col(i_train) - X_ndim_ntrain_mat.col(j_train);
            K_mat_lower.submat(idx_row_i, idx_row_j, idx_row_i + n_dim, idx_row_j + n_dim) =
                    build_K_blk_mat(kernel_case, r_vec, hp_gamma_vec);
        }
    }
    return K_mat_lower;
}

// The model's nugget from K: eta = bound on lambda_max(K_corr) / (cond_max - 1).
inline double calc_eta_ref(const arma::mat& K_mat, const gpflash::EigMaxUbMethod method, const double cond_max) {
    const arma::vec precon_scale_vec = arma::sqrt(arma::vec(K_mat.diag()));
    const arma::mat K_corr_mat = K_mat / (precon_scale_vec * precon_scale_vec.t());
    const double eig_max_ub = method == gpflash::EigMaxUbMethod::Gershgorin ? arma::sum(arma::abs(K_corr_mat), 1).max()
                                                                            : static_cast<double>(K_mat.n_rows);
    return eig_max_ub / (cond_max - 1.0);
}

// The evaluations of the target function in row order: each point's value row, then its gradient rows.
inline arma::vec build_f_data_vec(const arma::vec& f_val_train_vec, const arma::mat& f_grad_train_ndim_ntrain_mat) {
    const arma::uword n_dim = f_grad_train_ndim_ntrain_mat.n_rows;
    const arma::uword n_row_per_point = n_dim + 1;
    arma::vec f_data_train_vec(f_val_train_vec.n_elem * n_row_per_point);
    for (arma::uword i_train = 0; i_train < f_val_train_vec.n_elem; ++i_train) {
        f_data_train_vec(i_train * n_row_per_point) = f_val_train_vec(i_train);
        f_data_train_vec.subvec(i_train * n_row_per_point + 1, i_train * n_row_per_point + n_dim) =
                f_grad_train_ndim_ntrain_mat.col(i_train);
    }
    return f_data_train_vec;
}

// Relative where a value is large and absolute where it is small, so one tolerance reads the same at either end.
inline double calc_rel_diff(const double actual, const double expected) {
    return std::fabs(actual - expected) / std::max(1.0, std::fabs(expected));
}

// The larger error, and infinity for a NaN: std::max(err, NaN) returns err, so a NaN would pass every tolerance.
inline double calc_max_err(const double err, const double new_err) {
    return std::isnan(new_err) ? arma::datum::inf : std::max(err, new_err);
}

// The largest absolute difference, with the same treatment of a NaN.
inline double calc_max_abs_diff(const arma::mat& actual_mat, const arma::mat& expected_mat) {
    double err = 0.0;
    for (arma::uword i_elem = 0; i_elem < actual_mat.n_elem; ++i_elem)
        err = calc_max_err(err, std::fabs(actual_mat(i_elem) - expected_mat(i_elem)));
    return err;
}

// Whether function threw ErrorNotImplemented specifically, as rejects does for ErrorInvalidInput.
template <class Function>
bool throws_not_implemented(Function&& function) {
    try {
        function();
    } catch (const gpflash::ErrorNotImplemented&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

}  // namespace gpflash_test
