/**
 * ModelOptions.hpp -- which model is being evaluated.
 */
#pragma once

#include <armadillo>

#include "gpflash/core/Errors.hpp"            // the field checks check_model_options composes
#include "gpflash/inputs/EigMaxUbMethod.hpp"  // EigMaxUbMethod
#include "gpflash/inputs/KernelSpec.hpp"      // KernelSpec, check_kernel_spec
#include "gpflash/inputs/SymmetrySpec.hpp"    // SymmetrySpec, check_symmetry_spec

namespace gpflash {

// ── The choices that define which model is being evaluated. ──────────────────
// The upper bound for the condition number that sizes the nugget eta.
constexpr double COND_MAX_DEFAULT = 1.0e10;

// Upper limit for the condition number that can be selected before an error is raised.
constexpr double COND_MAX_LIMIT = 1.0e13;

// Lower limit. The nugget eta is about lambda_max / (cond_max - 1), so as cond_max nears 1 it outweighs the kernel and
// the posterior mean flattens to the prior's. At 10 it is a ninth of lambda_max.
constexpr double COND_MAX_MIN = 10.0;

// The highest power of an input dimension the mean model basis may carry: a supported limit, not one the basis code
// needs. The mean model is for a constant, linear or quadratic trend, and the kernel models what remains.
constexpr arma::uword MEAN_MODEL_DEGREE_MAX = 2;

struct ModelOptions {
    // A KernelId, for that kernel on every input, or a sum of products of kernels, each on its own inputs.
    KernelSpec kernel_spec = KernelId::Matern52;
    double cond_max = COND_MAX_DEFAULT;  // sizes the nuggets eta and mean_model_eta
    // The bound on lambda_max(K_corr) eta is sized from. Gershgorin's is tighter; the trace is constant, so
    // d(eta)/d(hp) is zero.
    EigMaxUbMethod kmat_eig_max_ub_method = EigMaxUbMethod::Gershgorin;

    // The mean model; see mean/MeanModel.hpp. Its weights are given or solved in closed form, never searched. With no
    // constant, every degree 0 and no products it is the zero mean model.
    bool has_mean_model_constant = true;
    // degree_d, 0 to MEAN_MODEL_DEGREE_MAX: the one power of x_d in the basis, or no column for 0. One entry applies to
    // every dimension.
    arma::uvec mean_model_degree_vec = {0};
    // (n_dim, n_term) further basis functions, one per column: the product of every x_d to the power in row d, each 0
    // to MEAN_MODEL_DEGREE_MAX. The column [0, 1, 1] is x_1 x_2, counting from 0. Empty for none.
    arma::umat mean_model_power_ndim_nterm_mat;
    // (n_basis) the mean model weights, held at these values: the constant's, those of the nonzero degrees in the order
    // of the dimensions, then those of the products. Empty, the default, to solve them.
    arma::vec hp_beta_fixed_vec;
    // The bound on lambda_max of the preconditioned mean model Gram matrix that mean_model_eta is sized from. The trace
    // by default: that matrix is small, so the looser bound costs little, and it is constant, so mean_model_eta is
    // fixed through a fit. Gershgorin's is tighter and moves with the hyperparameters.
    EigMaxUbMethod mean_model_eig_max_ub_method = EigMaxUbMethod::Trace;

    SymmetrySpec symmetry_spec;  // gives the kernel a mirror symmetry; off by default
};

namespace detail {

// make_mean_model checks the mean model fields together, since their length check needs n_dim.
inline void check_model_options(const ModelOptions& model_opts, const char* caller) {
    check_kernel_spec(model_opts.kernel_spec, "ModelOptions::kernel_spec", caller);
    check_finite_in_closed_range_val(
            model_opts.cond_max,
            COND_MAX_MIN,
            COND_MAX_LIMIT,
            "ModelOptions::cond_max",
            caller,
            "Outside these limits the nuggets it sizes change the model rather than regularizing it.");
    check_enum_val(model_opts.kmat_eig_max_ub_method, "EigMaxUbMethod", "ModelOptions::kmat_eig_max_ub_method", caller);
    check_enum_val(
            model_opts.mean_model_eig_max_ub_method,
            "EigMaxUbMethod",
            "ModelOptions::mean_model_eig_max_ub_method",
            caller);
    check_symmetry_spec(model_opts.symmetry_spec, caller);
}
}  // namespace detail
}  // namespace gpflash
