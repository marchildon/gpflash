/**
 * ModelKernel.hpp -- the kernel that a KernelSpec describes, and whether it fits the inputs of the data.
 */
#pragma once

#include <armadillo>
#include <memory>  // std::shared_ptr
#include <string>

#include "gpflash/core/Errors.hpp"              // ErrorInvalidInput, error_prefix
#include "gpflash/inputs/KernMatRowLayout.hpp"  // KernMatRowLayout
#include "gpflash/inputs/KernelSpec.hpp"        // KernelSpec
#include "gpflash/inputs/ModelOptions.hpp"      // ModelOptions
#include "gpflash/kernels/KernelBase.hpp"       // KernelBase
#include "gpflash/kernels/KernelDispatch.hpp"   // kernel_by_id
#include "gpflash/kernels/sum_of_products/KernelSumOfProducts.hpp"

namespace gpflash {
namespace kernel {

// The kernel that kernel_spec names: the registered instance, which the pointer does not own, for one kernel on every
// input, and otherwise a new KernelSumOfProducts.
inline std::shared_ptr<const KernelBase> make_model_kernel(const KernelSpec& kernel_spec, const int n_dim) {
    const auto make_unowned_ptr = [](const KernelId kernel_id) {
        return std::shared_ptr<const KernelBase>(std::shared_ptr<void>(), &kernel_by_id(kernel_id));
    };
    if (!kernel_spec.is_sum_of_products()) return make_unowned_ptr(kernel_spec.kernel_id());

    const auto kern_sum = std::make_shared<const KernelSumOfProducts>(kernel_spec, n_dim);
    const std::vector<PlacedKernelFactor>& placed_factor_vec = kern_sum->placed_factor_vec();
    if (placed_factor_vec.size() == 1 && placed_factor_vec.front().n_dim() == n_dim)
        return make_unowned_ptr(placed_factor_vec.front().kern_fun().kernel_id());
    return kern_sum;
}

// The inverse of make_model_kernel.
inline KernelSpec make_kernel_spec(const KernelBase& kern_fun) {
    if (const KernelSumOfProducts* kern_sum = kern_fun.sum_of_products()) return kern_sum->kernel_spec();
    return kern_fun.kernel_id();
}

}  // namespace kernel

namespace detail {

// Whether the kernel of a sum of products leaves out an input that the model needs. One kernel reads every input.
inline void check_kernel_reads_inputs(
        const kernel::KernelBase& kern_fun,
        const ModelOptions& model_opts,
        const KernMatRowLayout& kern_mat_row_layout,
        const char* caller) {
    const kernel::KernelSumOfProducts* kern_sum = kern_fun.sum_of_products();
    if (!kern_sum) return;

    const std::string field_name = error_prefix(caller, "ModelOptions::kernel_spec");
    const int n_dim = kern_mat_row_layout.n_dim;
    const arma::uvec idx_dim_of_hp_gamma_vec = kern_sum->calc_idx_dim_of_hp_gamma_vec(n_dim);
    for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
        const bool is_in_kernel = arma::any(idx_dim_of_hp_gamma_vec == static_cast<arma::uword>(i_dim));
        if (is_in_kernel) continue;
        if (kern_mat_row_layout.der_input_map().idx_der(i_dim) >= 0)
            throw ErrorInvalidInput(
                    field_name + " reads no input " + std::to_string(i_dim)
                    + ", counted from 0, but the training data has derivatives in it, which would have no variance.");

        const arma::uvec& degree_vec = model_opts.mean_model_degree_vec;
        arma::uword idx_degree = i_dim;
        if (degree_vec.n_elem == 1) idx_degree = 0;  // one degree applies to every input
        const bool is_in_mean_degrees = !degree_vec.is_empty() && degree_vec(idx_degree) > 0;
        const arma::umat& power_ndim_nterm_mat = model_opts.mean_model_power_ndim_nterm_mat;
        const bool is_in_mean_products =
                !power_ndim_nterm_mat.is_empty() && arma::any(power_ndim_nterm_mat.row(i_dim) > 0);
        if (!is_in_mean_degrees && !is_in_mean_products)
            throw ErrorInvalidInput(
                    field_name + " reads no input " + std::to_string(i_dim)
                    + ", counted from 0, and neither does the mean model. Give it to a kernel, or drop it from the data.");
    }

    // k(x, y) - k(x, S y) is zero for a term that S does not change.
    if (!model_opts.symmetry_spec.is_odd_symmetry()) return;
    arma::uvec has_flipped_input_vec(kern_sum->n_term(), arma::fill::zeros);
    for (const kernel::PlacedKernelFactor& factor : kern_sum->placed_factor_vec())
        if (arma::any(model_opts.symmetry_spec.mirror_sign_vec.elem(factor.idx_dim_vec) < 0.0))
            has_flipped_input_vec(factor.idx_term) = 1;
    if (!arma::all(has_flipped_input_vec))
        throw ErrorInvalidInput(
                field_name + ": term " + std::to_string(has_flipped_input_vec.index_min())
                + ", counted from 0, reads no input that the mirror of the odd symmetry model flips, so the term is zero.");
}

}  // namespace detail
}  // namespace gpflash
