/**
 * CacheInputHash.hpp -- the staleness key: one 64-bit hash over everything a factorization depends on.
 *
 * Also the default cache filename, which is not built from the hash. Nothing here reads or writes a
 * file. README.md covers how the hash is checked and what it does not guard against.
 */
#pragma once

#include <armadillo>
#include <cstddef>
#include <string>
#include <vector>

#include "gpflash/core/Platform.hpp"                       // GPFLASH_HAVE_POSTERIOR_CACHE
#include "gpflash/inputs/HpVal.hpp"                        // HpVal
#include "gpflash/inputs/KernelSpec.hpp"                   // kernel::KernelSpec
#include "gpflash/inputs/ModelOptions.hpp"                 // ModelOptions
#include "gpflash/inputs/SymmetrySpec.hpp"                 // SymmetrySpec
#include "gpflash/inputs/TrainingData.hpp"                 // TrainingData
#include "gpflash/kernels/KernelDispatch.hpp"              // kernel::to_kernel_name
#include "gpflash/mean/MeanModel.hpp"                      // mean::MeanModel, whose resolved degrees are hashed
#include "gpflash/posterior_cache/KernelTermEncoding.hpp"  // to_kern_term_code_vec
#if GPFLASH_HAVE_POSTERIOR_CACHE
#include "gpflash/posterior_cache/Hdf5Store.hpp"  // store_file_extension
#endif

namespace gpflash {
namespace cache {
namespace detail {

// FNV-1a's 64-bit offset basis and prime: the algorithm's specification, not tuning parameters. Changing either
// rewrites every hash ever written.
constexpr arma::u64 fnv1a_offset_basis = 0xcbf29ce484222325ULL;
constexpr arma::u64 fnv1a_prime = 0x100000001b3ULL;

// One pass over n_bytes. Chained by passing the running value back in, so a sequence of fields hashes as one
// stream.
inline arma::u64 fnv1a_bytes(const void* data_ptr, const std::size_t n_bytes, arma::u64 hash_val = fnv1a_offset_basis) {
    const auto* byte_ptr = static_cast<const unsigned char*>(data_ptr);
    for (std::size_t i_byte = 0; i_byte < n_bytes; ++i_byte) {
        hash_val ^= byte_ptr[i_byte];
        hash_val *= fnv1a_prime;
    }

    return hash_val;
}

// The mirror and its parity, folded into one value. The parity is read only where a mirror is set, so without one
// it hashes the same whatever the field holds.
inline arma::u64 calc_symmetry_spec_hash(const SymmetrySpec& symmetry_spec) {
    const arma::vec& mirror_sign_vec = symmetry_spec.mirror_sign_vec;
    const arma::u64 n_mirror_sign = mirror_sign_vec.n_elem;
    const arma::u64 is_odd_symmetry_u64 = symmetry_spec.is_odd_symmetry() ? 1u : 0u;
    arma::u64 hash_val = fnv1a_bytes(&n_mirror_sign, sizeof(n_mirror_sign));
    hash_val = fnv1a_bytes(mirror_sign_vec.memptr(), mirror_sign_vec.n_elem * sizeof(double), hash_val);

    return fnv1a_bytes(&is_odd_symmetry_u64, sizeof(is_odd_symmetry_u64), hash_val);
}

// The mean model's products and given weights fed into hash_val, each after its size, so neither reads as the other.
inline arma::u64 add_mean_model_extras_hash(
        const arma::umat& power_ndim_nterm_mat, const arma::vec& hp_beta_fixed_vec, arma::u64 hash_val) {
    const arma::Mat<arma::u64> power_ndim_nterm_u64_mat =
            arma::conv_to<arma::Mat<arma::u64>>::from(power_ndim_nterm_mat);
    const arma::u64 n_term = power_ndim_nterm_u64_mat.n_cols;
    const arma::u64 n_fixed_weight = hp_beta_fixed_vec.n_elem;
    hash_val = fnv1a_bytes(&n_term, sizeof(n_term), hash_val);
    hash_val = fnv1a_bytes(
            power_ndim_nterm_u64_mat.memptr(), power_ndim_nterm_u64_mat.n_elem * sizeof(arma::u64), hash_val);
    hash_val = fnv1a_bytes(&n_fixed_weight, sizeof(n_fixed_weight), hash_val);
    return fnv1a_bytes(hp_beta_fixed_vec.memptr(), hp_beta_fixed_vec.n_elem * sizeof(double), hash_val);
}

// The lists of the points and inputs with derivatives, each after its length. A list of the first ones says no more
// than its count, so it is fed in as no list, of length 0. The lists need not be checked yet.
inline arma::u64 add_idx_w_der_vec_hash(const arma::uvec& idx_w_der_vec, arma::u64 hash_val) {
    arma::u64_vec idx_u64_vec;
    if (!gpflash::detail::is_identity_order(idx_w_der_vec))
        idx_u64_vec = arma::conv_to<arma::u64_vec>::from(idx_w_der_vec);
    const arma::u64 n_idx = idx_u64_vec.n_elem;
    hash_val = fnv1a_bytes(&n_idx, sizeof(n_idx), hash_val);
    return fnv1a_bytes(idx_u64_vec.memptr(), idx_u64_vec.n_elem * sizeof(arma::u64), hash_val);
}

// The structure of a sum of products of kernels fed into hash_val, after its length.
inline arma::u64 add_kernel_spec_hash(const kernel::KernelSpec& kernel_spec, arma::u64 hash_val) {
    const arma::u64_vec code_vec = to_kern_term_code_vec(kernel_spec);
    const arma::u64 n_code = code_vec.n_elem;
    hash_val = fnv1a_bytes(&n_code, sizeof(n_code), hash_val);
    return fnv1a_bytes(code_vec.memptr(), code_vec.n_elem * sizeof(arma::u64), hash_val);
}

}  // namespace detail

// What a posterior is stamped with, and what a caller still holding the fit inputs recomputes to check a file. The feed
// order is part of the hash: adding, removing or reordering an input changes every stored hash, so a verified load then
// refuses every existing file.
inline arma::u64 calc_posterior_input_hash(
        const kernel::KernelSpec& kernel_spec,
        const mean::MeanModel& mean_model,
        const TrainingData& train_data,
        const HpVal& hp_val_struct,
        const ModelOptions& model_opts,
        const int n_post_cond_obs_max,
        const double sig2_f_val,
        const double sig2_f_grad) {
    const arma::mat& X_ndim_ntrain_mat = train_data.X_ndim_ntrain_mat;
    const arma::vec& sig2_f_val_vec = train_data.sig2_f_val.sig2_vec();
    // Fixed widths, so the digest cannot change with ARMA_64BIT_WORD or an enum's underlying type.
    const arma::u64 kernel_id_u64 = detail::to_stored_kernel_id(kernel_spec);
    const arma::u64 kmat_eig_max_ub_method_u64 = static_cast<arma::u64>(model_opts.kmat_eig_max_ub_method);
    const arma::u64 has_mean_model_constant_u64 = mean_model.has_constant ? 1u : 0u;
    const arma::u64_vec mean_model_degree_u64_vec = arma::conv_to<arma::u64_vec>::from(mean_model.degree_vec);
    const arma::u64 mean_model_eig_max_ub_method_u64 = static_cast<arma::u64>(model_opts.mean_model_eig_max_ub_method);
    const arma::u64 n_dim = X_ndim_ntrain_mat.n_rows, n_train = X_ndim_ntrain_mat.n_cols;

    arma::u64 hash_val = detail::fnv1a_bytes(&kernel_id_u64, sizeof(kernel_id_u64));
    // Shape as well as contents, so the same values in a different layout do not collide.
    hash_val = detail::fnv1a_bytes(&n_dim, sizeof(n_dim), hash_val);
    hash_val = detail::fnv1a_bytes(&n_train, sizeof(n_train), hash_val);
    hash_val = detail::fnv1a_bytes(X_ndim_ntrain_mat.memptr(), X_ndim_ntrain_mat.n_elem * sizeof(double), hash_val);
    hash_val = detail::fnv1a_bytes(
            train_data.f_val_train_vec.memptr(), train_data.f_val_train_vec.n_elem * sizeof(double), hash_val);
    hash_val = detail::fnv1a_bytes(
            hp_val_struct.hp_gamma_vec.memptr(), hp_val_struct.hp_gamma_vec.n_elem * sizeof(double), hash_val);
    hash_val = detail::fnv1a_bytes(
            hp_val_struct.hp_kern_extra_vec.memptr(),
            hp_val_struct.hp_kern_extra_vec.n_elem * sizeof(double),
            hash_val);
    hash_val = detail::fnv1a_bytes(&sig2_f_val, sizeof(sig2_f_val), hash_val);
    // An empty vector feeds no bytes, so a fit with one noise variance hashes as in format 1.0 and those files verify.
    hash_val = detail::fnv1a_bytes(sig2_f_val_vec.memptr(), sig2_f_val_vec.n_elem * sizeof(double), hash_val);
    hash_val = detail::fnv1a_bytes(&model_opts.cond_max, sizeof(model_opts.cond_max), hash_val);
    hash_val = detail::fnv1a_bytes(&hp_val_struct.hp_sig2_k, sizeof(hp_val_struct.hp_sig2_k), hash_val);
    hash_val = detail::fnv1a_bytes(&kmat_eig_max_ub_method_u64, sizeof(kmat_eig_max_ub_method_u64), hash_val);
    hash_val = detail::fnv1a_bytes(&has_mean_model_constant_u64, sizeof(has_mean_model_constant_u64), hash_val);
    hash_val = detail::fnv1a_bytes(
            mean_model_degree_u64_vec.memptr(), mean_model_degree_u64_vec.n_elem * sizeof(arma::u64), hash_val);
    hash_val =
            detail::fnv1a_bytes(&mean_model_eig_max_ub_method_u64, sizeof(mean_model_eig_max_ub_method_u64), hash_val);
    const arma::u64 symmetry_spec_hash = detail::calc_symmetry_spec_hash(model_opts.symmetry_spec);
    hash_val = detail::fnv1a_bytes(&symmetry_spec_hash, sizeof(symmetry_spec_hash), hash_val);
    // Each part below is folded in only where the model has it, so the hash of a model without it is unchanged and its
    // existing files still verify.
    if (kernel_spec.is_sum_of_products()) {
        hash_val = detail::add_kernel_spec_hash(kernel_spec, hash_val);
        hash_val = detail::fnv1a_bytes(
                hp_val_struct.hp_kern_weight_vec.memptr(),
                hp_val_struct.hp_kern_weight_vec.n_elem * sizeof(double),
                hash_val);
    }
    // The mean model's products and given weights.
    if (mean_model.power_ndim_nterm_mat.n_cols > 0 || mean_model.has_fixed_weights)
        hash_val = detail::add_mean_model_extras_hash(
                mean_model.power_ndim_nterm_mat, model_opts.hp_beta_fixed_vec, hash_val);
    // The gradients of the target function and their noise.
    if (has_f_grad_train(train_data)) {
        const arma::mat& f_grad_train_nder_ntrainwder_mat = train_data.f_grad_train_nder_ntrainwder_mat;
        hash_val = detail::fnv1a_bytes(
                f_grad_train_nder_ntrainwder_mat.memptr(),
                f_grad_train_nder_ntrainwder_mat.n_elem * sizeof(double),
                hash_val);
        // The counts in force, only where some derivative is missing, so 0 and the largest count hash alike and the
        // files of format 1.2 still verify.
        const KernMatRowLayout kern_mat_row_layout = gpflash::detail::make_kern_mat_row_layout(train_data);
        if (!kern_mat_row_layout.has_every_der()) {
            const arma::u64 n_train_w_der = static_cast<arma::u64>(kern_mat_row_layout.n_train_w_der);
            const arma::u64 n_der = static_cast<arma::u64>(kern_mat_row_layout.n_der);
            hash_val = detail::fnv1a_bytes(&n_train_w_der, sizeof(n_train_w_der), hash_val);
            hash_val = detail::fnv1a_bytes(&n_der, sizeof(n_der), hash_val);
        }
        // The lists, only where one says more than the counts do.
        if (kern_mat_row_layout.idx_point_given_ptr || kern_mat_row_layout.der_inputs_ptr) {
            hash_val = detail::add_idx_w_der_vec_hash(train_data.idx_train_w_der_vec, hash_val);
            hash_val = detail::add_idx_w_der_vec_hash(train_data.idx_dim_w_der_vec, hash_val);
        }
        hash_val = detail::fnv1a_bytes(&sig2_f_grad, sizeof(sig2_f_grad), hash_val);
        // Empty, and so without effect, unless the noise was given per input.
        const arma::vec& sig2_f_grad_vec = train_data.sig2_f_grad.sig2_vec();
        hash_val = detail::fnv1a_bytes(sig2_f_grad_vec.memptr(), sig2_f_grad_vec.n_elem * sizeof(double), hash_val);
    }
    // The nugget's margin, which moves eta.
    if (n_post_cond_obs_max > 0) {
        const arma::u64 n_post_cond_obs_max_u64 = static_cast<arma::u64>(n_post_cond_obs_max);
        hash_val = detail::fnv1a_bytes(&n_post_cond_obs_max_u64, sizeof(n_post_cond_obs_max_u64), hash_val);
    }
    return hash_val;
}

#if GPFLASH_HAVE_POSTERIOR_CACHE
// A readable default cache filename. The staleness check is the hash stored inside the file, not the name, so
// two fits that differ only in their values share this name and the second overwrites the first. Every sum of products
// of kernels is named kernel_sum, as its own name has characters that a filename should not.
inline std::string calc_default_cache_path(
        const kernel::KernelSpec& kernel_spec, const TrainingData& train_data, const std::string& directory = "") {
    std::string kernel_name = "kernel_sum";
    if (!kernel_spec.is_sum_of_products()) kernel_name = kernel::to_kernel_name(kernel_spec);
    // A separator only where the caller left one off, so "out" and "out/" both work.
    std::string prefix = directory;
    if (!directory.empty() && directory.back() != '/' && directory.back() != '\\') prefix += "/";

    return prefix + "gpflash_" + kernel_name + "_ntrain" + std::to_string(train_data.X_ndim_ntrain_mat.n_cols) + "_ndim"
            + std::to_string(train_data.X_ndim_ntrain_mat.n_rows) + store_file_extension;
}
#endif

}  // namespace cache
}  // namespace gpflash
