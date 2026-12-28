/**
 * MeanModel.hpp -- the mean model: the mean model basis, basis(x), in the prior mean basis(x)^T hp_beta_vec, the
 * checks on it, what a query reads off it, its basis at the training points, and the variance its least-squares fit
 * leaves in f_val_train.
 *
 * The mean model basis is a constant, at most one power of each input dimension, then products of powers:
 *
 *   basis(x) = [1, x_1^degree_1, x_2^degree_2, ..., prod_d x_d^power_d1, prod_d x_d^power_d2, ...]
 *
 * The constant is present only when has_constant is set, and a dimension of degree 0 has no column of its own. With no
 * column at all it is the zero mean model. It reads raw points, not hp_gamma-scaled ones: a basis that moved with a
 * searched hyperparameter would add a term to the MLL gradient.
 *
 * Under a symmetry model every column must have the model's parity about the mirror plane, so that the prior mean has
 * it too. The constant is even, and a product of powers is odd only where the powers of the dimensions the mirror flips
 * sum to an odd number.
 */
#pragma once

#include <armadillo>
#include <string>

#include "gpflash/core/Errors.hpp"              // ErrorInvalidInput, ErrorNumericalFailure, the field checks
#include "gpflash/inputs/KernMatRowLayout.hpp"  // KernMatRowLayout
#include "gpflash/inputs/ModelOptions.hpp"      // ModelOptions, MEAN_MODEL_DEGREE_MAX
#include "gpflash/inputs/SymmetrySpec.hpp"      // SymmetrySpec

namespace gpflash {
namespace mean {

struct MeanModel {
    bool has_constant = true;  // whether basis(x) starts with the constant column
    arma::uvec degree_vec;     // (n_dim) the power in each input dimension's one column; 0 for no column
    // The power of each input dimension in each product, one column per product; empty for none.
    arma::umat power_ndim_nterm_mat;
    bool has_fixed_weights = false;  // whether the weights were given (ModelOptions::hp_beta_fixed_vec), not solved

    int n_basis() const {
        const int n_degree_col = static_cast<int>(arma::accu(degree_vec > 0));
        return (has_constant ? 1 : 0) + n_degree_col + static_cast<int>(power_ndim_nterm_mat.n_cols);
    }

    // The weights solved from the data, which alone carry uncertainty and need the basis solved against the factor.
    int n_weight_solved() const { return has_fixed_weights ? 0 : n_basis(); }

    // Whether the prior mean varies with x.
    bool has_x_dependence() const { return n_basis() > (has_constant ? 1 : 0); }

    // The mean model basis, (n_point, n_basis), one row per point with columns in basis(x)'s order. n_point is n_train
    // or n_post depending on the caller.
    arma::mat calc_basis_mat(const arma::mat& X_ndim_npoint_mat) const {
        const arma::uword n_point = X_ndim_npoint_mat.n_cols;
        arma::mat Basis_npoint_nbasis_mat(n_point, static_cast<arma::uword>(n_basis()));
        // No points: a row of a matrix without columns is pointer arithmetic on null.
        if (n_point == 0) return Basis_npoint_nbasis_mat;

        if (has_constant) Basis_npoint_nbasis_mat.col(0).ones();
        for_each_power_col([&](const arma::uword i_basis, const PowerCol& power_col) {
            double* basis_col_ptr = Basis_npoint_nbasis_mat.colptr(i_basis);
            for (arma::uword i_point = 0; i_point < n_point; ++i_point)
                basis_col_ptr[i_point] = power_col.calc_val(X_ndim_npoint_mat.colptr(i_point));
        });

        return Basis_npoint_nbasis_mat;
    }

    // The prior mean basis(x_post_vec)^T hp_beta_vec at one query point.
    double calc_prior_mean_val(const arma::vec& x_post_vec, const arma::vec& hp_beta_vec) const {
        double prior_mean_val = has_constant ? hp_beta_vec(0) : 0.0;
        for_each_power_col([&](const arma::uword i_basis, const PowerCol& power_col) {
            prior_mean_val += hp_beta_vec(i_basis) * power_col.calc_val(x_post_vec.memptr());
        });
        return prior_mean_val;
    }

    // Batch counterpart, one value per column of X_ndim_npost_mat.
    arma::vec calc_prior_mean_val_vec(const arma::mat& X_ndim_npost_mat, const arma::vec& hp_beta_vec) const {
        // The constant alone, or no column, has no basis to build.
        if (!has_x_dependence()) {
            const double constant_val = has_constant ? hp_beta_vec(0) : 0.0;
            return arma::vec(X_ndim_npost_mat.n_cols).fill(constant_val);
        }
        return calc_basis_mat(X_ndim_npost_mat) * hp_beta_vec;
    }

    // Adds d(basis(x)^T hp_beta_vec)/dx at each query point into d_mean_post_d_x_post_ndim_npost_mat.
    void add_d_prior_mean_d_x_post_inplace(
            const arma::mat& X_ndim_npost_mat,
            const arma::vec& hp_beta_vec,
            arma::mat& d_mean_post_d_x_post_ndim_npost_mat) const {
        add_d_basis_prod_d_x_post_inplace(
                X_ndim_npost_mat,
                [&hp_beta_vec](const arma::uword i_basis, const arma::uword) { return hp_beta_vec(i_basis); },
                d_mean_post_d_x_post_ndim_npost_mat);
    }

    // The basis term of the mean model variance's gradient: adds d(basis(x_p)^T c_p)/d(x_p) at each query point x_p,
    // c_p being column p of basis_coef_nbasis_npost_mat (PosteriorEval.hpp).
    void add_d_mean_model_var_basis_term_d_x_post_inplace(
            const arma::mat& X_ndim_npost_mat,
            const arma::mat& basis_coef_nbasis_npost_mat,
            arma::mat& d_val_d_x_post_ndim_npost_mat) const {
        add_d_basis_prod_d_x_post_inplace(
                X_ndim_npost_mat,
                [&basis_coef_nbasis_npost_mat](const arma::uword i_basis, const arma::uword i_post) {
                    return basis_coef_nbasis_npost_mat(i_basis, i_post);
                },
                d_val_d_x_post_ndim_npost_mat);
    }

    // One basis function other than the constant: the product of x_d^power_ptr[d] over the dimensions from i_dim_begin
    // to i_dim_end - 1.
    struct PowerCol {
        const arma::uword* power_ptr;
        arma::uword i_dim_begin;
        arma::uword i_dim_end;

        // x^power by repeated products, exact at the powers MEAN_MODEL_DEGREE_MAX admits.
        static double calc_power(const double x_val, const arma::uword power) {
            double power_val = 1.0;
            for (arma::uword i_power = 0; i_power < power; ++i_power) power_val *= x_val;
            return power_val;
        }

        double calc_val(const double* x_ptr) const {
            double prod_val = 1.0;
            for (arma::uword i_dim = i_dim_begin; i_dim < i_dim_end; ++i_dim)
                prod_val *= calc_power(x_ptr[i_dim], power_ptr[i_dim]);
            return prod_val;
        }

        // d/dx_d = power_d x_d^(power_d - 1) times the other dimensions' powers.
        double calc_d_val_d_x(const double* x_ptr, const arma::uword i_dim_der) const {
            const arma::uword power_der = power_ptr[i_dim_der];
            if (power_der == 0) return 0.0;
            double d_prod_val = static_cast<double>(power_der) * calc_power(x_ptr[i_dim_der], power_der - 1);
            for (arma::uword i_dim = i_dim_begin; i_dim < i_dim_end; ++i_dim)
                if (i_dim != i_dim_der) d_prod_val *= calc_power(x_ptr[i_dim], power_ptr[i_dim]);
            return d_prod_val;
        }
    };

    // Calls col_operation(i_basis, power_col) on every basis function but the constant, in basis(x)'s order.
    template <class ColOperation>
    void for_each_power_col(ColOperation&& col_operation) const {
        arma::uword i_basis = has_constant ? 1 : 0;
        for (arma::uword i_dim = 0; i_dim < degree_vec.n_elem; ++i_dim)
            if (degree_vec(i_dim) > 0) col_operation(i_basis++, PowerCol{degree_vec.memptr(), i_dim, i_dim + 1});
        for (arma::uword i_term = 0; i_term < power_ndim_nterm_mat.n_cols; ++i_term)
            col_operation(i_basis++, PowerCol{power_ndim_nterm_mat.colptr(i_term), 0, power_ndim_nterm_mat.n_rows});
    }

   private:
    // Adds sum_i calc_coef(i, i_post) d(basis_i)/dx at each query point. The constant contributes nothing.
    template <class CalcCoef>
    void add_d_basis_prod_d_x_post_inplace(
            const arma::mat& X_ndim_npost_mat, CalcCoef&& calc_coef, arma::mat& d_val_d_x_post_ndim_npost_mat) const {
        for_each_power_col([&](const arma::uword i_basis, const PowerCol& power_col) {
            for (arma::uword i_post = 0; i_post < X_ndim_npost_mat.n_cols; ++i_post) {
                const double* x_post_ptr = X_ndim_npost_mat.colptr(i_post);
                const double coef = calc_coef(i_basis, i_post);
                for (arma::uword i_dim = power_col.i_dim_begin; i_dim < power_col.i_dim_end; ++i_dim)
                    d_val_d_x_post_ndim_npost_mat(i_dim, i_post) += coef * power_col.calc_d_val_d_x(x_post_ptr, i_dim);
            }
        });
    }
};

// Rejects a degree above MEAN_MODEL_DEGREE_MAX.
inline void check_mean_model_degree_vec(
        const arma::uvec& mean_model_degree_vec, const char* field_name, const char* caller) {
    if (mean_model_degree_vec.n_elem > 0 && mean_model_degree_vec.max() > MEAN_MODEL_DEGREE_MAX)
        throw ErrorInvalidInput(
                gpflash::detail::error_prefix(caller, field_name) + " holds a degree of "
                + std::to_string(mean_model_degree_vec.max()) + ", above the maximum of "
                + std::to_string(MEAN_MODEL_DEGREE_MAX) + ".");
}

// Rejects products the mean model cannot take: not one power per input dimension, a power above MEAN_MODEL_DEGREE_MAX,
// or a column that repeats another basis function, whose two weights the data could not tell apart. degree_vec is
// already checked.
inline void check_mean_model_power_mat(
        const arma::umat& power_ndim_nterm_mat,
        const arma::uvec& degree_vec,
        const char* field_name,
        const char* caller) {
    if (power_ndim_nterm_mat.n_cols == 0) return;
    const std::string error_prefix_str = gpflash::detail::error_prefix(caller, field_name);
    if (power_ndim_nterm_mat.n_rows != degree_vec.n_elem)
        throw ErrorInvalidInput(
                error_prefix_str + " has " + std::to_string(power_ndim_nterm_mat.n_rows)
                + " rows; give one per input dimension, " + std::to_string(degree_vec.n_elem) + ".");
    if (power_ndim_nterm_mat.max() > MEAN_MODEL_DEGREE_MAX)
        throw ErrorInvalidInput(
                error_prefix_str + " holds a power of " + std::to_string(power_ndim_nterm_mat.max())
                + ", above the maximum of " + std::to_string(MEAN_MODEL_DEGREE_MAX) + ".");

    for (arma::uword i_term = 0; i_term < power_ndim_nterm_mat.n_cols; ++i_term) {
        const arma::uvec power_vec = power_ndim_nterm_mat.col(i_term);
        const std::string col_prefix_str = error_prefix_str + " column " + std::to_string(i_term);
        const arma::uvec idx_dim_vec = arma::find(power_vec > 0);
        if (idx_dim_vec.is_empty())
            throw ErrorInvalidInput(
                    col_prefix_str + " is all zeros, the constant; set ModelOptions::has_mean_model_constant instead.");
        if (idx_dim_vec.n_elem == 1 && degree_vec(idx_dim_vec(0)) == power_vec(idx_dim_vec(0)))
            throw ErrorInvalidInput(
                    col_prefix_str + " is x_" + std::to_string(idx_dim_vec(0)) + "^"
                    + std::to_string(power_vec(idx_dim_vec(0)))
                    + ", which ModelOptions::mean_model_degree_vec already gives.");
        for (arma::uword i_other_term = 0; i_other_term < i_term; ++i_other_term)
            if (arma::all(power_vec == power_ndim_nterm_mat.col(i_other_term)))
                throw ErrorInvalidInput(col_prefix_str + " repeats column " + std::to_string(i_other_term) + ".");
    }
}

// Rejects a degree_vec whose length is not n_dim, and degrees or products the mean model cannot take.
inline void check_mean_model(const MeanModel& mean_model, const int n_dim, const char* caller) {
    gpflash::detail::check_vec_len(mean_model.degree_vec, n_dim, "MeanModel::degree_vec", caller);
    check_mean_model_degree_vec(mean_model.degree_vec, "MeanModel::degree_vec", caller);
    check_mean_model_power_mat(
            mean_model.power_ndim_nterm_mat, mean_model.degree_vec, "MeanModel::power_ndim_nterm_mat", caller);
}

// Rejects a mean model basis column without the symmetry model's parity about the mirror plane.
inline void check_mean_model_fits_symmetry(
        const MeanModel& mean_model, const SymmetrySpec& symmetry_spec, const char* caller) {
    const bool is_odd_symmetry = symmetry_spec.is_odd_symmetry();
    const char* model_parity_name = is_odd_symmetry ? "odd" : "even";

    if (mean_model.has_constant && is_odd_symmetry)
        throw ErrorInvalidInput(
                gpflash::detail::error_prefix(caller, "ModelOptions::has_mean_model_constant")
                + " is true, but the constant is even about the mirror plane and the odd symmetry model's prior mean "
                  "is odd. Set has_mean_model_constant to false.");

    for (arma::uword i_dim = 0; i_dim < mean_model.degree_vec.n_elem; ++i_dim) {
        const arma::uword degree = mean_model.degree_vec(i_dim);
        const bool is_flipped = symmetry_spec.mirror_sign_vec(i_dim) < 0.0;
        const bool is_odd_col = is_flipped && degree % 2 == 1;
        const bool is_parity_mismatch = degree > 0 && is_odd_col != is_odd_symmetry;
        if (is_parity_mismatch) {
            std::string fix_hint;
            if (is_flipped) {
                fix_hint = std::string("Use an ") + model_parity_name + " degree, or 0.";
            } else {
                fix_hint = "The mirror preserves that dimension, so its every power is even; set its degree to 0.";
            }
            const char* col_parity_name = is_odd_col ? "odd" : "even";
            throw ErrorInvalidInput(
                    gpflash::detail::error_prefix(caller, "ModelOptions::mean_model_degree_vec") + " gives dimension "
                    + std::to_string(i_dim) + " a degree of " + std::to_string(degree) + ", but x_"
                    + std::to_string(i_dim) + "^" + std::to_string(degree) + " is " + col_parity_name
                    + " about the mirror plane and the " + model_parity_name + " symmetry model's prior mean is "
                    + model_parity_name + ". " + fix_hint);
        }
    }

    const arma::uvec idx_flipped_vec = arma::find(symmetry_spec.mirror_sign_vec < 0.0);
    for (arma::uword i_term = 0; i_term < mean_model.power_ndim_nterm_mat.n_cols; ++i_term) {
        const arma::uvec power_vec = mean_model.power_ndim_nterm_mat.col(i_term);
        const bool is_odd_col = arma::accu(power_vec.elem(idx_flipped_vec)) % 2 == 1;
        const char* col_parity_name = is_odd_col ? "odd" : "even";
        if (is_odd_col != is_odd_symmetry)
            throw ErrorInvalidInput(
                    gpflash::detail::error_prefix(caller, "ModelOptions::mean_model_power_ndim_nterm_mat") + " column "
                    + std::to_string(i_term) + " is " + col_parity_name + " about the mirror plane, and the "
                    + model_parity_name + " symmetry model's prior mean is " + model_parity_name
                    + ". The powers of the dimensions the mirror flips must sum to an " + model_parity_name
                    + " number.");
    }
}

// The mean model model_opts asks for, with one degree per input dimension. The checks on the fields alone run here;
// calc_train_basis_mat checks them against the training points.
inline MeanModel make_mean_model(const ModelOptions& model_opts, const int n_dim, const char* caller) {
    const arma::uvec& mean_model_degree_vec = model_opts.mean_model_degree_vec;

    // Reported as ModelOptions::mean_model_degree_vec, the field the caller set. The length check also rejects an empty
    // one.
    if (mean_model_degree_vec.n_elem != 1 && static_cast<int>(mean_model_degree_vec.n_elem) != n_dim)
        throw ErrorInvalidInput(
                gpflash::detail::error_prefix(caller, "ModelOptions::mean_model_degree_vec") + " has "
                + std::to_string(mean_model_degree_vec.n_elem)
                + " entries; give 1 to apply to every input dimension, or " + std::to_string(n_dim)
                + ", one per dimension.");
    check_mean_model_degree_vec(mean_model_degree_vec, "ModelOptions::mean_model_degree_vec", caller);

    // A single degree applies to every dimension.
    MeanModel mean_model;
    mean_model.has_constant = model_opts.has_mean_model_constant;
    if (mean_model_degree_vec.n_elem == 1) {
        mean_model.degree_vec = arma::uvec(n_dim).fill(mean_model_degree_vec(0));
    } else {
        mean_model.degree_vec = mean_model_degree_vec;
    }
    mean_model.power_ndim_nterm_mat = model_opts.mean_model_power_ndim_nterm_mat;
    check_mean_model_power_mat(
            mean_model.power_ndim_nterm_mat,
            mean_model.degree_vec,
            "ModelOptions::mean_model_power_ndim_nterm_mat",
            caller);

    const arma::vec& hp_beta_fixed_vec = model_opts.hp_beta_fixed_vec;
    mean_model.has_fixed_weights = !hp_beta_fixed_vec.is_empty();
    if (mean_model.has_fixed_weights) {
        gpflash::detail::check_vec_len(
                hp_beta_fixed_vec,
                static_cast<arma::uword>(mean_model.n_basis()),
                "ModelOptions::hp_beta_fixed_vec",
                caller,
                "One weight per basis function: the constant if has_mean_model_constant is set, each dimension of "
                "nonzero mean_model_degree_vec, then each column of mean_model_power_ndim_nterm_mat.");
        gpflash::detail::check_all_finite_vals(hp_beta_fixed_vec, "ModelOptions::hp_beta_fixed_vec", caller);
    }

    // Matched against the mirror only once both have one entry per input dimension.
    if (model_opts.symmetry_spec.is_on()) {
        gpflash::detail::check_vec_len(
                model_opts.symmetry_spec.mirror_sign_vec,
                static_cast<arma::uword>(n_dim),
                "SymmetrySpec::mirror_sign_vec",
                caller,
                "One sign per input dimension, matching hp_gamma.");
        check_mean_model_fits_symmetry(mean_model, model_opts.symmetry_spec, caller);
    }

    return mean_model;
}

namespace detail {

// The gradient-enhanced design matrix, (n_row, n_basis): point i_train's value row holds basis(x_i), and its
// derivative row in dimension i_dim holds d(basis)/d(x_i_dim) at x_i. The constant column is zero in every derivative
// row, and every other column where the dimension has no power in it.
inline arma::mat calc_train_basis_with_f_grad_mat(
        const MeanModel& mean_model,
        const arma::mat& X_ndim_ntrain_mat,  // in the order of the rows, as the basis
        const KernMatRowLayout& kern_mat_row_layout,
        const arma::mat& Basis_ntrain_nbasis_mat) {
    const int n_train = kern_mat_row_layout.n_train;
    arma::mat Basis_nrow_nbasis_mat(kern_mat_row_layout.n_row(), Basis_ntrain_nbasis_mat.n_cols, arma::fill::zeros);
    if (Basis_nrow_nbasis_mat.is_empty()) return Basis_nrow_nbasis_mat;  // the zero mean model has no columns to fill

    for (int i_train = 0; i_train < n_train; ++i_train)
        Basis_nrow_nbasis_mat.row(kern_mat_row_layout.idx_val_row(i_train)) = Basis_ntrain_nbasis_mat.row(i_train);

    const DerInputMap der_input_map = kern_mat_row_layout.der_input_map();
    mean_model.for_each_power_col([&](const arma::uword i_basis, const MeanModel::PowerCol& power_col) {
        for (arma::uword i_dim = power_col.i_dim_begin; i_dim < power_col.i_dim_end; ++i_dim) {
            const int i_der = der_input_map.idx_der(static_cast<int>(i_dim));
            if (i_der < 0) continue;
            for (int i_train = 0; i_train < kern_mat_row_layout.n_train_w_der; ++i_train)
                Basis_nrow_nbasis_mat(kern_mat_row_layout.idx_val_row(i_train) + 1 + i_der, i_basis) =
                        power_col.calc_d_val_d_x(X_ndim_ntrain_mat.colptr(i_train), i_dim);
        }
    });
    return Basis_nrow_nbasis_mat;
}

}  // namespace detail

// The mean model basis at the training points, (n_row, n_basis): (n_train, n_basis) for a gradient-free model, and
// with its derivative rows for a gradient-enhanced one. Rejected where the mean model weights cannot be solved for:
// more weights than training points, a power that overflows, or a column that is zero at every training point. Nearly
// dependent columns are left to the mean model nugget. The count and the zero column read the value rows alone, so for
// a gradient-enhanced model they are stricter than the data require. Weights that are given need neither.
inline arma::mat calc_train_basis_mat(
        const MeanModel& mean_model,
        const arma::mat& X_ndim_ntrain_mat,
        const KernMatRowLayout& kern_mat_row_layout,
        const char* caller) {
    arma::mat Basis_ntrain_nbasis_mat = mean_model.calc_basis_mat(X_ndim_ntrain_mat);
    const arma::uword n_train = X_ndim_ntrain_mat.n_cols;
    const arma::uword n_basis = Basis_ntrain_nbasis_mat.n_cols;
    const bool has_zero_col = n_basis > 0 && arma::any(arma::all(Basis_ntrain_nbasis_mat == 0.0, 0));
    // The training points are finite, so only a power can overflow.
    const bool has_non_finite_val = !Basis_ntrain_nbasis_mat.is_finite();
    const bool has_solved_weights = mean_model.n_weight_solved() > 0;
    // Names the products only where there are any, since the caller may not know the field.
    const char* field_name = "ModelOptions::mean_model_degree_vec";
    if (!mean_model.power_ndim_nterm_mat.is_empty())
        field_name = "ModelOptions::mean_model_degree_vec with mean_model_power_ndim_nterm_mat";
    if (has_solved_weights && n_basis > n_train) {
        throw ErrorInvalidInput(
                gpflash::detail::error_prefix(caller, field_name) + " gives " + std::to_string(n_basis)
                + " mean model basis functions, more than the " + std::to_string(n_train)
                + " training points. Use fewer basis functions, or add training points.");
    } else if (has_non_finite_val) {
        throw ErrorInvalidInput(
                gpflash::detail::error_prefix(caller, field_name)
                + " gives a mean model basis function that overflows at a training point. Scale the inputs, or lower "
                  "its powers.");
    } else if (has_solved_weights && has_zero_col) {
        // A zero column carries no information about its weight, and would zero the preconditioner.
        throw ErrorInvalidInput(
                gpflash::detail::error_prefix(caller, field_name)
                + " gives a mean model basis function that is zero at every training point. Remove it, by setting that "
                  "dimension's degree to 0 or dropping that product.");
    } else if (kern_mat_row_layout.has_f_grad()) {
        return detail::calc_train_basis_with_f_grad_mat(
                mean_model, X_ndim_ntrain_mat, kern_mat_row_layout, Basis_ntrain_nbasis_mat);
    } else {
        return Basis_ntrain_nbasis_mat;
    }
}

namespace detail {

// f_val_train's variance about the mean model basis's least-squares fit, over n_train - rank(Basis) degrees of freedom:
// the part of f_val_train left for the kernel and the noise. Zero where the basis spans every training point.
//
// Basis_ntrain_nbasis_mat is the value rows of calc_train_basis_mat's: finite, no zero column, and no more columns
// than points.
inline double calc_least_squares_residual_var(
        const arma::mat& Basis_ntrain_nbasis_mat,
        const arma::vec& f_val_train_vec,
        const bool has_mean_model_constant) {
    const arma::uword n_train = f_val_train_vec.n_elem;
    const arma::uword n_basis = Basis_ntrain_nbasis_mat.n_cols;
    const bool is_constant_only = has_mean_model_constant && n_basis == 1;
    double residual_var = 0.0;

    if (n_basis == 0) {
        // The zero mean model fits nothing, so the residual is f_val_train, over n_train degrees of freedom.
        residual_var = arma::dot(f_val_train_vec, f_val_train_vec) / static_cast<double>(n_train);
    } else if (is_constant_only) {
        // The least-squares constant is the sample mean, over n_train - 1 degrees of freedom; zero for one point.
        residual_var = arma::var(f_val_train_vec);
    } else {
        // Through the SVD, so dependent columns, which calc_train_basis_mat accepts, count once toward the rank.
        arma::mat U_ntrain_nbasis_mat;
        arma::vec singular_val_vec;
        arma::mat V_nbasis_nbasis_mat;
        if (!arma::svd_econ(U_ntrain_nbasis_mat, singular_val_vec, V_nbasis_nbasis_mat, Basis_ntrain_nbasis_mat))
            throw ErrorNumericalFailure(
                    gpflash::detail::error_prefix("calc_least_squares_residual_var", "the mean model basis")
                    + " has no singular value decomposition.");

        // arma::pinv's default tolerance; the singular values are in decreasing order.
        const double rank_tol = static_cast<double>(n_train) * singular_val_vec(0) * arma::datum::eps;
        const arma::uword basis_rank = arma::accu(singular_val_vec > rank_tol);
        const arma::uword n_dof = n_train - basis_rank;

        // The fit projects f_val_train onto the basis's column space, spanned by the leading columns of U.
        if (n_dof > 0) {
            const arma::mat U_range_mat = U_ntrain_nbasis_mat.head_cols(basis_rank);
            const arma::vec U_range_f_val_train_inner_prod_vec = U_range_mat.t() * f_val_train_vec;
            const arma::vec least_squares_fit_vec = U_range_mat * U_range_f_val_train_inner_prod_vec;
            const arma::vec residual_vec = f_val_train_vec - least_squares_fit_vec;
            residual_var = arma::dot(residual_vec, residual_vec) / static_cast<double>(n_dof);
        }
    }

    return residual_var;
}

}  // namespace detail
}  // namespace mean
}  // namespace gpflash
