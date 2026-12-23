// The dense forms a gradient-enhanced test compares against, built entry by entry from the definition of K_blk, the
// kernels that define it, and the comparison and error helpers. Shared so each test reads one reference.
#pragma once

#include <algorithm>
#include <armadillo>
#include <cmath>
#include <vector>

#include "gpflash/core/Errors.hpp"              // ErrorNotImplemented
#include "gpflash/inputs/EigMaxUbMethod.hpp"    // EigMaxUbMethod
#include "gpflash/inputs/HpVal.hpp"             // HpVal
#include "gpflash/inputs/KernMatRowLayout.hpp"  // KernMatRowLayout
#include "gpflash/inputs/ModelOptions.hpp"      // ModelOptions
#include "gpflash/inputs/SymmetrySpec.hpp"      // SymmetrySpec
#include "gpflash/inputs/TrainingData.hpp"      // TrainingData
#include "gpflash/kernels/KernelDispatch.hpp"   // kernel_by_id
#include "gpflash/kernels/radial/Matern52.hpp"
#include "gpflash/kernels/radial/RatQuad.hpp"
#include "gpflash/kernels/radial/SqExp.hpp"
#include "gpflash/kernels/stationary/Periodic.hpp"

namespace gpflash_test {

using gpflash::kernel::KernelBase;
using gpflash::kernel::KernelId;

using FactorFun = double (*)(double, const double*);

inline arma::vec make_gamma_vec(const int n_dim) {
    arma::vec hp_gamma_vec(n_dim);
    for (int i_dim = 0; i_dim < n_dim; ++i_dim) hp_gamma_vec(i_dim) = 0.7 + 0.45 * i_dim;
    return hp_gamma_vec;
}

// A kernel, with its unfactored forms, the static functions the factored loops are checked against, its factors at
// rdot_norm = 0, its extras, and the mirror of a symmetry model built on it.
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
    arma::vec hp_kern_extra_vec = arma::vec();
    arma::vec mirror_sign_vec = arma::vec();  // the first dimensions' signs, empty without symmetry
    bool is_even_symmetry = true;

    const double* hp_kern_extra_ptr() const {
        return hp_kern_extra_vec.is_empty() ? nullptr : hp_kern_extra_vec.memptr();
    }

    bool is_periodic() const { return kern_fun.kernel_id() == KernelId::Periodic; }

    // Of one size for every kernel in how fast the scaled points change with x: Periodic's phase changes by 2 pi gamma.
    double calc_hp_gamma_factor() const { return is_periodic() ? 0.5 / arma::datum::pi : 1.0; }
    arma::vec make_gamma_vec(const int n_dim) const {
        return calc_hp_gamma_factor() * gpflash_test::make_gamma_vec(n_dim);
    }

    // The extras of a model in n_dim dimensions: Periodic's case has one for each of up to three.
    arma::vec make_hp_kern_extra_vec(const arma::uword n_dim) const {
        return is_periodic() ? arma::vec(hp_kern_extra_vec.head(n_dim)) : hp_kern_extra_vec;
    }

    // The mirror in n_dim dimensions, the ones past mirror_sign_vec left as they are.
    gpflash::SymmetrySpec make_symmetry_spec(const arma::uword n_dim) const {
        gpflash::SymmetrySpec symmetry_spec;
        symmetry_spec.is_even_symmetry = is_even_symmetry;
        if (mirror_sign_vec.is_empty()) return symmetry_spec;
        symmetry_spec.mirror_sign_vec.ones(n_dim);
        symmetry_spec.mirror_sign_vec.head(mirror_sign_vec.n_elem) = mirror_sign_vec;
        return symmetry_spec;
    }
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

// Non-integer, and large enough that a derivative's row can be the one the Gershgorin bound is reached on: at a small
// hp_rho the slow decay of k keeps it on a value's row.
constexpr double kRatQuadHpRhoGradEnh = 5.7;

inline KernelCase make_rat_quad_case() {
    using gpflash::kernel::RatQuad;
    const double hp_rho = kRatQuadHpRhoGradEnh;
    KernelCase kernel_case{
            "rat_quad",
            gpflash::kernel::kernel_by_id(KernelId::RatQuad),
            RatQuad::calc_kern_val_unfactored,
            RatQuad::calc_kern_common_rdot_unfactored,
            RatQuad::calc_kern_common_rdot2_unfactored,
            RatQuad::calc_kern_common_rdot3_unfactored,
            1.0,
            (hp_rho + 1.0) / hp_rho,
            -(hp_rho + 1.0) * (hp_rho + 2.0) / (hp_rho * hp_rho)};
    kernel_case.hp_kern_extra_vec = {hp_rho};
    return kernel_case;
}

// Amplitudes large enough that a derivative's row can be the one the Gershgorin bound is reached on.
inline KernelCase make_periodic_case() {
    using gpflash::kernel::Periodic;
    KernelCase kernel_case{
            "periodic",
            gpflash::kernel::kernel_by_id(KernelId::Periodic),
            Periodic::calc_kern_val_unfactored,
            Periodic::calc_kern_common_rdot_unfactored,
            Periodic::calc_kern_common_rdot2_unfactored,
            Periodic::calc_kern_common_rdot3_unfactored,
            1.0,
            1.0,
            -1.0};
    kernel_case.hp_kern_extra_vec = {2.0, 1.7, 1.8};
    return kernel_case;
}

// kernel_case's symmetry model.
inline KernelCase make_symmetry_case(
        KernelCase kernel_case, const char* label, const arma::vec& mirror_sign_vec, const bool is_even_symmetry) {
    kernel_case.label = label;
    kernel_case.mirror_sign_vec = mirror_sign_vec;
    kernel_case.is_even_symmetry = is_even_symmetry;
    return kernel_case;
}

// Both parities, one and two flipped dimensions, and each kernel. make_points's first coordinate stays off zero, so no
// point is near a mirror plane.
inline std::vector<KernelCase> make_symmetry_cases() {
    return {make_symmetry_case(make_sq_exp_case(), "sq_exp_even", {-1.0, 1.0}, true),
            make_symmetry_case(make_matern_case(), "matern_5_2_odd", {-1.0, 1.0}, false),
            make_symmetry_case(make_rat_quad_case(), "rat_quad_even", {-1.0, -1.0}, true),
            make_symmetry_case(make_rat_quad_case(), "rat_quad_odd", {-1.0, -1.0}, false),
            make_symmetry_case(make_periodic_case(), "periodic_even", {-1.0, 1.0}, true),
            make_symmetry_case(make_periodic_case(), "periodic_odd", {-1.0, -1.0}, false)};
}

// The case's kernel and mirror, and the mean model with every term dropped that does not have the mirror's parity.
inline void set_kernel_and_mean_model(
        const KernelCase& kernel_case,
        const bool has_mean_model_constant,
        const arma::uvec& mean_model_degree_vec,
        gpflash::ModelOptions& model_opts) {
    model_opts.kernel_id = kernel_case.kern_fun.kernel_id();
    model_opts.symmetry_spec = kernel_case.make_symmetry_spec(mean_model_degree_vec.n_elem);
    model_opts.has_mean_model_constant = has_mean_model_constant && !model_opts.symmetry_spec.is_odd_symmetry();
    model_opts.mean_model_degree_vec = mean_model_degree_vec;
    if (!model_opts.symmetry_spec.is_on()) return;
    for (arma::uword i_dim = 0; i_dim < mean_model_degree_vec.n_elem; ++i_dim) {
        const bool is_odd_term =
                model_opts.symmetry_spec.mirror_sign_vec(i_dim) < 0.0 && mean_model_degree_vec(i_dim) % 2 == 1;
        if (is_odd_term != model_opts.symmetry_spec.is_odd_symmetry()) model_opts.mean_model_degree_vec(i_dim) = 0;
    }
}

// rdot_norm^2 in terms of r_vec, and the first and second derivatives of its half, input by input: gamma^2 r^2 / 2 for
// a radial kernel, 2 amplitude^2 sin^2(pi gamma r) for Periodic.
inline double calc_rdot_sq_norm(const KernelCase& kernel_case, const arma::vec& r_vec, const arma::vec& hp_gamma_vec) {
    if (kernel_case.is_periodic())
        return arma::accu(arma::square(
                2.0 * kernel_case.make_hp_kern_extra_vec(r_vec.n_elem)
                % arma::sin(arma::datum::pi * hp_gamma_vec % r_vec)));
    return arma::accu(arma::square(hp_gamma_vec % r_vec));
}

inline arma::vec calc_hr_vec(const KernelCase& kernel_case, const arma::vec& r_vec, const arma::vec& hp_gamma_vec) {
    if (!kernel_case.is_periodic()) return arma::square(hp_gamma_vec) % r_vec;
    const arma::vec phase_per_r_vec = 2.0 * arma::datum::pi * hp_gamma_vec;
    return arma::square(kernel_case.make_hp_kern_extra_vec(r_vec.n_elem)) % phase_per_r_vec
            % arma::sin(phase_per_r_vec % r_vec);
}

inline arma::vec calc_d_hr_d_r_vec(
        const KernelCase& kernel_case, const arma::vec& r_vec, const arma::vec& hp_gamma_vec) {
    if (!kernel_case.is_periodic()) return arma::square(hp_gamma_vec);
    const arma::vec phase_per_r_vec = 2.0 * arma::datum::pi * hp_gamma_vec;
    return arma::square(kernel_case.make_hp_kern_extra_vec(r_vec.n_elem) % phase_per_r_vec)
            % arma::cos(phase_per_r_vec % r_vec);
}

// The scaled points a kernel method takes, one per column, centered on zero.
inline arma::mat make_scaled_points_mat(
        const KernelCase& kernel_case, const arma::mat& X_ndim_npoint_mat, const arma::vec& hp_gamma_vec) {
    const arma::uword n_dim = X_ndim_npoint_mat.n_rows;
    return kernel_case.kern_fun.calc_scaled_feature_points_mat(
            X_ndim_npoint_mat, arma::zeros<arma::vec>(n_dim), hp_gamma_vec, kernel_case.make_hp_kern_extra_vec(n_dim));
}

// The base kernel's K_blk from its definition: (n_dim + 1) square, for r_vec = x_i - x_j.
inline arma::mat build_K_base_blk_mat(
        const KernelCase& kernel_case, const arma::vec& r_vec, const arma::vec& hp_gamma_vec) {
    const int n_dim = static_cast<int>(r_vec.n_elem);
    const double rdot_sq_norm = calc_rdot_sq_norm(kernel_case, r_vec, hp_gamma_vec);
    const double kern_val = kernel_case.calc_kern_val(rdot_sq_norm, kernel_case.hp_kern_extra_ptr());
    const double kern_common_rdot = kernel_case.calc_kern_common_rdot(rdot_sq_norm, kernel_case.hp_kern_extra_ptr());
    const double kern_common_rdot2 = kernel_case.calc_kern_common_rdot2(rdot_sq_norm, kernel_case.hp_kern_extra_ptr());
    const arma::vec hr_vec = calc_hr_vec(kernel_case, r_vec, hp_gamma_vec);
    const arma::vec d_hr_d_r_vec = calc_d_hr_d_r_vec(kernel_case, r_vec, hp_gamma_vec);

    arma::mat K_blk_mat(n_dim + 1, n_dim + 1);
    K_blk_mat(0, 0) = kern_val;
    for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
        K_blk_mat(0, 1 + i_dim) = -kern_common_rdot * hr_vec(i_dim);
        K_blk_mat(1 + i_dim, 0) = kern_common_rdot * hr_vec(i_dim);
        for (int i_dim_col = 0; i_dim_col < n_dim; ++i_dim_col)
            K_blk_mat(1 + i_dim, 1 + i_dim_col) = -kern_common_rdot2 * hr_vec(i_dim) * hr_vec(i_dim_col);
        K_blk_mat(1 + i_dim, 1 + i_dim) -= kern_common_rdot * d_hr_d_r_vec(i_dim);
    }
    return K_blk_mat;
}

// A symmetry model's mirrored block without its parity sign, K_blk(x_i, S x_j) diag(1, S).
inline arma::mat build_K_mirror_blk_mat(
        const KernelCase& kernel_case,
        const arma::vec& x_i_vec,
        const arma::vec& x_j_vec,
        const arma::vec& hp_gamma_vec) {
    const arma::vec mirror_sign_vec = kernel_case.make_symmetry_spec(x_i_vec.n_elem).mirror_sign_vec;
    arma::mat K_mirror_blk_mat = build_K_base_blk_mat(kernel_case, x_i_vec - mirror_sign_vec % x_j_vec, hp_gamma_vec);
    for (arma::uword i_dim = 0; i_dim < x_i_vec.n_elem; ++i_dim)
        K_mirror_blk_mat.col(1 + i_dim) *= mirror_sign_vec(i_dim);
    return K_mirror_blk_mat;
}

// The case's K_blk(x_i, x_j), the mirrored block included.
inline arma::mat build_K_blk_mat(
        const KernelCase& kernel_case,
        const arma::vec& x_i_vec,
        const arma::vec& x_j_vec,
        const arma::vec& hp_gamma_vec) {
    arma::mat K_blk_mat = build_K_base_blk_mat(kernel_case, x_i_vec - x_j_vec, hp_gamma_vec);
    if (!kernel_case.mirror_sign_vec.is_empty())
        K_blk_mat += (kernel_case.is_even_symmetry ? 1.0 : -1.0)
                * build_K_mirror_blk_mat(kernel_case, x_i_vec, x_j_vec, hp_gamma_vec);
    return K_blk_mat;
}

// K's lower triangle, point-major.
inline arma::mat build_K_mat(
        const KernelCase& kernel_case, const arma::mat& X_ndim_ntrain_mat, const arma::vec& hp_gamma_vec) {
    const arma::uword n_train = X_ndim_ntrain_mat.n_cols;
    const arma::uword n_row_per_point = X_ndim_ntrain_mat.n_rows + 1;
    arma::mat K_mat_lower(n_train * n_row_per_point, n_train * n_row_per_point, arma::fill::zeros);
    for (arma::uword i_train = 0; i_train < n_train; ++i_train)
        for (arma::uword j_train = 0; j_train <= i_train; ++j_train)
            K_mat_lower.submat(
                    i_train * n_row_per_point,
                    j_train * n_row_per_point,
                    arma::size(n_row_per_point, n_row_per_point)) =
                    build_K_blk_mat(
                            kernel_case, X_ndim_ntrain_mat.col(i_train), X_ndim_ntrain_mat.col(j_train), hp_gamma_vec);
    return arma::trimatl(K_mat_lower);
}

// Which derivatives a model has: those in the first n_dim_w_der inputs at the first n_train_w_der points, 0 for all.
struct DerCase {
    const char* label;
    int n_train_w_der;
    int n_dim_w_der;
};

// The counts of a case written out, for the kernel methods that take them.
inline gpflash::KernMatRowLayout make_der_case_layout(const DerCase& der_case, const int n_train, const int n_dim) {
    gpflash::KernMatRowLayout kern_mat_row_layout;
    kern_mat_row_layout.n_train = n_train;
    kern_mat_row_layout.n_dim = n_dim;
    kern_mat_row_layout.n_train_w_der = der_case.n_train_w_der > 0 ? der_case.n_train_w_der : n_train;
    kern_mat_row_layout.n_dim_w_der = der_case.n_dim_w_der > 0 ? der_case.n_dim_w_der : n_dim;
    return kern_mat_row_layout;
}

// The rows a case keeps of the model with every derivative. The references below are built for that model, so a partial
// one is checked against its rows and columns, without the library's own row arithmetic.
inline arma::uvec make_kept_row_vec(const DerCase& der_case, const int n_train, const int n_dim) {
    std::vector<arma::uword> kept_rows;
    arma::uword idx_row = 0;
    for (int i_train = 0; i_train < n_train; ++i_train)
        for (int i_blk_row = 0; i_blk_row < n_dim + 1; ++i_blk_row, ++idx_row) {
            const bool is_point_kept = der_case.n_train_w_der == 0 || i_train < der_case.n_train_w_der;
            const bool is_dim_kept = der_case.n_dim_w_der == 0 || i_blk_row <= der_case.n_dim_w_der;
            if (i_blk_row == 0 || (is_point_kept && is_dim_kept)) kept_rows.push_back(idx_row);
        }
    return arma::uvec(kept_rows);
}

// Gives train_data the case's part of the gradients at every point, with its counts.
inline void set_f_grad_train(
        const DerCase& der_case, const arma::mat& F_grad_ndim_ntrain_mat, gpflash::TrainingData& train_data) {
    train_data.n_train_w_der = der_case.n_train_w_der;
    train_data.n_dim_w_der = der_case.n_dim_w_der;
    train_data.f_grad_train_ndimwder_ntrainwder_mat = F_grad_ndim_ntrain_mat;
    if (der_case.n_train_w_der > 0)
        train_data.f_grad_train_ndimwder_ntrainwder_mat =
                arma::mat(train_data.f_grad_train_ndimwder_ntrainwder_mat.head_cols(der_case.n_train_w_der));
    if (der_case.n_dim_w_der > 0)
        train_data.f_grad_train_ndimwder_ntrainwder_mat =
                arma::mat(train_data.f_grad_train_ndimwder_ntrainwder_mat.head_rows(der_case.n_dim_w_der));
}

// The absolute row sums of K_corr, K with a unit diagonal. The largest is the Gershgorin bound on lambda_max(K_corr).
inline arma::vec calc_K_corr_abs_row_sum_vec(const arma::mat& K_mat) {
    const arma::vec precon_scale_vec = arma::sqrt(arma::vec(K_mat.diag()));
    return arma::sum(arma::abs(K_mat / (precon_scale_vec * precon_scale_vec.t())), 1);
}

// The model's nugget from K: eta = bound on lambda_max(K_corr) / (cond_max - 1).
inline double calc_eta_ref(const arma::mat& K_mat, const gpflash::EigMaxUbMethod method, const double cond_max) {
    double eig_max_ub = static_cast<double>(K_mat.n_rows);
    if (method == gpflash::EigMaxUbMethod::Gershgorin) eig_max_ub = calc_K_corr_abs_row_sum_vec(K_mat).max();
    return eig_max_ub / (cond_max - 1.0);
}

// The evaluations of the target function in row order: each point's value row, then its derivative rows.
inline arma::vec build_f_data_vec(
        const arma::vec& f_val_train_vec, const arma::mat& f_grad_train_ndimwder_ntrainwder_mat) {
    const arma::uword n_dim = f_grad_train_ndimwder_ntrainwder_mat.n_rows;
    const arma::uword n_row_per_point = n_dim + 1;
    arma::vec f_data_train_vec(f_val_train_vec.n_elem * n_row_per_point);
    for (arma::uword i_train = 0; i_train < f_val_train_vec.n_elem; ++i_train) {
        f_data_train_vec(i_train * n_row_per_point) = f_val_train_vec(i_train);
        f_data_train_vec.subvec(i_train * n_row_per_point + 1, i_train * n_row_per_point + n_dim) =
                f_grad_train_ndimwder_ntrainwder_mat.col(i_train);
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
