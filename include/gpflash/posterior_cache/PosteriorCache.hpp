/**
 * PosteriorCache.hpp -- the cache file API: peek, save, load. These free functions are the whole of it; a
 * posterior class only marshals its members through them.
 *
 * Reading never creates, modifies, or removes a file -- every failure is a throw. Only save_precompute writes,
 * and it writes one file, removing nothing but its own scratch file.
 *
 * Safe to call from several threads: each entry point holds detail::cache_mutex for its whole call, since HDF5 is not
 * built thread-safe (Hdf5Store.hpp). A second call waits for the first, even on another file. The caller's own HDF5
 * calls take no part in the lock and must not overlap these.
 */
#pragma once

#include <algorithm>  // std::max
#include <armadillo>
#include <cstdio>     // std::remove
#include <exception>  // std::exception
#include <limits>     // std::numeric_limits
#include <memory>     // std::shared_ptr
#include <mutex>      // std::lock_guard
#include <string>
#include <utility>  // std::move
#include <vector>   // the open-file list

#include "gpflash/assembly/SigmaMatrix.hpp"                 // calc_kern_diag_noise_vec
#include "gpflash/kernels/ModelKernel.hpp"                  // kernel::make_kernel_spec, make_model_kernel
#include "gpflash/mean/MeanModelWeights.hpp"                // calc_L_mean_model_gram_mat_lower
#include "gpflash/posterior_cache/CacheInfo.hpp"            // CacheInfo
#include "gpflash/posterior_cache/CacheLayout.hpp"          // the header packing and the named-array list
#include "gpflash/posterior_cache/Hdf5Store.hpp"            // the file and named-array primitives, the errors
#include "gpflash/posterior_cache/PosteriorContents.hpp"    // PosteriorContents, check_posterior_contents
#include "gpflash/posterior_cache/PosteriorModelInfo.hpp"   // PosteriorModelInfo
#include "gpflash/posterior_cache/PosteriorPrecompute.hpp"  // PosteriorPrecompute

namespace gpflash {
namespace cache {

// What the file says about itself, without loading the arrays. Raises on an unreadable file, one another format
// version wrote, or an impossible stored value; the kernel and hash checks need what only the load path is given.
inline CacheInfo peek_info(const std::string& path) {
    const std::lock_guard<std::mutex> cache_lock(detail::cache_mutex());
    return detail::load_cache_info(path, "peek_info");
}

// The kernel a file was written with.
inline KernelSpec peek_kernel_spec(const std::string& path) { return peek_info(path).post_model_info.kernel_spec; }

namespace detail {

// The gate on the file a save would replace: one that is not a GpFlash cache, or cannot be read to tell, makes the
// save throw with nothing touched, so a mistyped path cannot destroy unrelated data.
inline void check_destination_replaceable(const std::string& dest_path, const char* caller) {
    if (has_file(dest_path) && !is_gpflash_cache_file(dest_path))
        throw cache_error(
                caller,
                "refusing to replace " + dest_path
                        + ": it exists but is not a GpFlash cache file, or cannot be read; remove it, or choose another "
                          "path");
}

// file_has_variance_data sets both the stored flag and whether the packed L_Sigma is written, so a file cannot
// claim the factor without holding it. Written to a sibling scratch file of its own and renamed over the destination,
// so an interrupted save leaves the previous file intact -- a sibling because rename is atomic only within a
// filesystem.
inline void write_precompute_file(
        const std::string& path,
        const PosteriorModelInfo& post_model_info,
        const gpflash::detail::PosteriorPrecompute& post_precompute,
        const std::string& note,
        const bool file_has_variance_data) {
    check_destination_replaceable(path, "save_precompute");
    // A conditioned posterior's nugget is its build's, not the one make_posterior gives its enlarged data, so no
    // input hash describes it.
    if (post_precompute.n_cond_obs > 0)
        throw cache_error(
                "save_precompute",
                "a posterior conditioned on observations since its build cannot be saved; save it before conditioning, "
                "or build it again from the enlarged data");
    CacheInfo cache_info = make_cache_info(post_model_info, post_precompute, note, file_has_variance_data);
    // The check the load path makes, so a file that would not load is never written.
    check_cache_info(cache_info, "save_precompute");
    cache_info.content_hash = calc_content_hash(cache_info, post_precompute);

    const std::string temp_path = make_scratch_path(path);

    // Headers, then arrays. Armadillo closes the file after every array but reports only the write, not the close,
    // so a file this save left open marks a write that did not reach the disk, and is refused before the rename. A
    // throw closes what this save left open and removes the scratch file, so a failed save leaves nothing behind.
    const std::vector<hid_t> open_before_vec = list_open_files();
    try {
        save_cache_info(temp_path, cache_info, "save_precompute");
        apply_to_named_arrays(post_precompute, [&temp_path](const char* array_name, const auto& data_array) {
            save_array(temp_path, array_name, data_array, "save_precompute");
        });
        if (cache_info.has_idx_train_w_der_vec)
            save_array(
                    temp_path,
                    idx_train_w_der_vec_name,
                    to_idx_train_w_der_u64_vec(post_precompute),
                    "save_precompute");
        if (cache_info.has_idx_dim_w_der_vec)
            save_array(temp_path, idx_dim_w_der_vec_name, to_idx_dim_w_der_u64_vec(post_precompute), "save_precompute");
        if (cache_info.n_mean_model_term > 0)
            save_array(
                    temp_path,
                    mean_model_power_mat_name,
                    post_precompute.mean_model.power_ndim_nterm_mat,
                    "save_precompute");
        if (cache_info.n_kern_term > 0)
            save_array(temp_path, hp_kern_weight_vec_name, post_precompute.hp_kern_weight_vec, "save_precompute");
        // The factor's lower triangle straight from its buffer, so the save holds no copy of it.
        if (file_has_variance_data) {
            const gpflash::detail::ReservedCholFactor& L_factor = post_precompute.L_Sigma_factor;
            save_lower_packed_from(
                    temp_path,
                    L_Sigma_packed_name,
                    L_factor.buffer_mat.memptr(),
                    L_factor.n_row,
                    L_factor.n_capacity(),
                    "save_precompute");
        }
        // L_Zt is not stored: the load forms it from this and the recorded mean model nugget.
        if (cache_info.has_mean_model_var_data)
            save_array(
                    temp_path,
                    lin_sol_L_Basis_name,
                    post_precompute.lin_sol_L_Basis_nrow_nbasis_mat,
                    "save_precompute");
        if (!list_files_opened_since(open_before_vec).empty())
            throw file_access_error("save_precompute", "cannot finish writing " + temp_path);
    } catch (...) {
        close_files_opened_since(open_before_vec);
        std::remove(temp_path.c_str());
        throw;
    }

    std::string stranded_path;
    if (!replace_file(temp_path, path, stranded_path)) {
        std::remove(temp_path.c_str());
        std::string what_failed = "cannot replace " + path;
        if (!stranded_path.empty()) what_failed += "; the previous file is now " + stranded_path;
        throw file_access_error("save_precompute", what_failed);
    }
}

}  // namespace detail

// Writes one file at path, carrying L_Sigma only when include_variance_data is set and the precompute holds the
// factor. Removes nothing but the sibling scratch file it creates.
inline void save_precompute(
        const std::string& path,
        const PosteriorModelInfo& post_model_info,
        const gpflash::detail::PosteriorPrecompute& post_precompute,
        const std::string& note = "",
        const bool include_variance_data = true) {
    const std::lock_guard<std::mutex> cache_lock(detail::cache_mutex());
    detail::write_precompute_file(
            path,
            post_model_info,
            post_precompute,
            note,
            /*file_has_variance_data=*/include_variance_data && post_precompute.has_variance_data());
}

namespace detail {

// Whether the noise joined K_corr's diagonal, as the build decided it from the training noise the header records
// (calc_kern_diag_noise_vec), with the header's symmetry kind standing in for the mirror the arrays hold.
inline bool calc_has_noise_in_K_corr(const kernel::KernelBase& kern_fun, const CacheInfo& cache_info) {
    const PosteriorModelInfo& post_model_info = cache_info.post_model_info;
    const arma::vec noise_var_vec = gpflash::detail::build_noise_var_vec(
            cache_info.kern_mat_row_layout(),
            post_model_info.sig2_f_val,
            post_model_info.sig2_f_val_vec,
            post_model_info.sig2_f_grad,
            post_model_info.sig2_f_grad_vec);
    // As is_model_kern_diag_unity decides it, with the header's symmetry kind standing in for the mirror.
    const bool is_kern_diag_unity =
            kern_fun.is_kern_diag_unity() && cache_info.symmetry_kind == SymmetryKind::None && !cache_info.has_f_grad;
    return !gpflash::detail::calc_kern_diag_noise_vec(noise_var_vec, cache_info.hp_sig2_k, is_kern_diag_unity)
                    .is_empty();
}

// The values a file's arrays hold, which the shape checks leave alone: each finite, the length scales positive, and the
// squared norms those of the stored points, so a file edited or corrupted in place is refused rather than served.
inline void check_loaded_array_values(
        const gpflash::detail::PosteriorPrecompute& post_precompute, const std::string& path, const char* caller) {
    using gpflash::detail::check_all_finite_vals;
    check_all_finite_vals(
            post_precompute.Ydot_nfeature_ntrain_mat, "PosteriorPrecompute::Ydot_nfeature_ntrain_mat", caller);
    check_all_finite_vals(
            post_precompute.ydot_train_sq_norm_vec, "PosteriorPrecompute::ydot_train_sq_norm_vec", caller);
    check_all_finite_vals(
            post_precompute.lin_sol_sigma_residual_vec, "PosteriorPrecompute::lin_sol_sigma_residual_vec", caller);
    gpflash::detail::check_all_positive_vals(post_precompute.hp_gamma_vec, "PosteriorPrecompute::hp_gamma_vec", caller);
    gpflash::detail::check_all_positive_vals(
            post_precompute.hp_kern_extra_vec, "PosteriorPrecompute::hp_kern_extra_vec", caller);
    gpflash::detail::check_all_positive_vals(
            post_precompute.hp_kern_weight_vec, "PosteriorPrecompute::hp_kern_weight_vec", caller);

    // Recomputed in another order than the build's, so equal to rounding, far inside this tolerance; a changed norm is
    // off by its own size.
    constexpr double sq_norm_rel_tol = 1e-10;
    const arma::vec sq_norm_vec = arma::sum(arma::square(post_precompute.Ydot_nfeature_ntrain_mat), 0).t();
    const double sq_norm_scale = sq_norm_vec.is_empty() ? 0.0 : std::max(sq_norm_vec.max(), 1.0);
    if (arma::any(arma::abs(post_precompute.ydot_train_sq_norm_vec - sq_norm_vec) > sq_norm_rel_tol * sq_norm_scale))
        throw cache_error(
                caller,
                path + " holds squared norms that are not those of its points; it was probably corrupted or "
                       "hand-edited");

    const gpflash::detail::ReservedCholFactor& L_factor = post_precompute.L_Sigma_factor;
    for (arma::uword i_col = 0; i_col < L_factor.n_row; ++i_col) {
        const double* col_ptr = L_factor.buffer_mat.colptr(i_col) + i_col;
        if (!(col_ptr[0] > 0.0) || !gpflash::detail::is_all_finite(col_ptr, L_factor.n_row - i_col))
            throw cache_error(
                    caller,
                    path + " holds a Cholesky factor with a non-finite entry or a diagonal entry that is not positive; "
                           "it was probably corrupted or hand-edited");
    }
}

// load_precompute after its header read, for a caller that already holds the validated header. A non-null
// expected_n_post_cond_obs_max_ptr refuses a file whose reserve differs from it, before the hash check, since the
// reserve enters the hash and would otherwise be reported as an input mismatch.
inline PosteriorContents load_precompute_after_header(
        const std::string& path,
        const CacheInfo& cache_info,
        const kernel::KernelBase& kern_fun,
        const arma::u64* expected_input_hash_ptr,
        const int* expected_n_post_cond_obs_max_ptr,
        const char* caller) {
    // The refusals, all off the header and before any array is read.
    if (cache_info.post_model_info.kernel_spec != kernel::make_kernel_spec(kern_fun))
        throw detail::cache_error(
                caller,
                "kernel mismatch (file is " + kernel::to_kernel_name(cache_info.post_model_info.kernel_spec)
                        + ", expected " + kern_fun.kernel_name() + ")");
    if (expected_n_post_cond_obs_max_ptr != nullptr
        && cache_info.post_model_info.n_post_cond_obs_max != *expected_n_post_cond_obs_max_ptr)
        throw detail::cache_error(
                caller,
                path + " reserves room for " + std::to_string(cache_info.post_model_info.n_post_cond_obs_max)
                        + " observations, but PosteriorBuildOptions::n_post_cond_obs_max = "
                        + std::to_string(*expected_n_post_cond_obs_max_ptr)
                        + "; pass the reserve it was saved with, or build and save it again");
    if (expected_input_hash_ptr != nullptr && cache_info.post_model_info.input_hash != *expected_input_hash_ptr)
        throw detail::cache_error(caller, path + " was built from different inputs; refit and save it again");
    // Format 1.0 kept the noise out of K_corr for every model. This build preconditions it with K where k(x, x) is not
    // 1, which changes the posterior at the same inputs, so such a file of a noisy model would serve the old one.
    const bool has_noise_in_K_corr = calc_has_noise_in_K_corr(kern_fun, cache_info);
    if (cache_info.format_minor_version == 0 && has_noise_in_K_corr)
        throw detail::cache_error(
                caller,
                path + " was written by cache format 1.0 for a model whose k(x, x) is not 1, with noise; this build "
                        "places that noise differently, so the stored posterior is not the one it would build. Refit and "
                        "save it again");

    gpflash::detail::PosteriorPrecompute post_precompute;
    post_precompute.hp_sig2_k = cache_info.hp_sig2_k;
    post_precompute.has_noise_in_K_corr = has_noise_in_K_corr;
    post_precompute.mean_model.has_constant = cache_info.has_mean_model_constant;
    post_precompute.mean_model.has_fixed_weights = cache_info.has_fixed_mean_model_weights;
    // Read only where the mirror is set, which the arrays below decide.
    post_precompute.symmetry_spec.is_even_symmetry = cache_info.symmetry_kind != SymmetryKind::Odd;

    // The arrays, by the same list the writer walked.
    detail::apply_to_named_arrays(post_precompute, [&path, caller](const char* array_name, auto& data_array) {
        detail::load_array(path, array_name, data_array, caller);
    });

    if (cache_info.n_mean_model_term > 0) {
        arma::umat& power_ndim_nterm_mat = post_precompute.mean_model.power_ndim_nterm_mat;
        detail::load_array(path, detail::mean_model_power_mat_name, power_ndim_nterm_mat, caller);
        if (power_ndim_nterm_mat.n_cols != static_cast<arma::uword>(cache_info.n_mean_model_term))
            throw detail::cache_error(
                    caller,
                    path + " holds " + std::to_string(power_ndim_nterm_mat.n_cols)
                            + " mean model products, but its header records "
                            + std::to_string(cache_info.n_mean_model_term));
    }

    if (cache_info.n_kern_term > 0)
        detail::load_array(path, detail::hp_kern_weight_vec_name, post_precompute.hp_kern_weight_vec, caller);

    // Ydot_train defines the shape that every other array, and the file's own stored counts, are checked against.
    KernMatRowLayout& kern_mat_row_layout = post_precompute.kern_mat_row_layout;
    kern_mat_row_layout = gpflash::detail::make_kern_mat_row_layout(
            static_cast<int>(post_precompute.Ydot_nfeature_ntrain_mat.n_cols),
            cache_info.n_dim,
            cache_info.n_train_w_der,
            cache_info.n_der);
    post_precompute.n_feature = static_cast<int>(post_precompute.Ydot_nfeature_ntrain_mat.n_rows);
    if (cache_info.has_idx_train_w_der_vec)
        kern_mat_row_layout.idx_point_given_ptr = gpflash::detail::make_idx_point_given_ptr(
                cache_info.n_train,
                detail::load_idx_w_der_vec(
                        path, detail::idx_train_w_der_vec_name, cache_info.n_train_w_der, cache_info.n_train, caller));
    if (cache_info.has_idx_dim_w_der_vec)
        kern_mat_row_layout.der_inputs_ptr = gpflash::detail::make_der_inputs_ptr(
                cache_info.n_dim,
                detail::load_idx_w_der_vec(
                        path, detail::idx_dim_w_der_vec_name, cache_info.n_der, cache_info.n_dim, caller));
    detail::check_loaded_array_shapes(
            kern_fun, post_precompute, cache_info.n_train, cache_info.n_feature, cache_info.symmetry_kind, caller);

    // The factor, at the n_row just checked, so a packed length the file disagrees with is caught before unpacking.
    if (cache_info.has_variance_data) {
        const arma::uword n_row_uword = static_cast<arma::uword>(kern_mat_row_layout.n_row());
        // Read and unpacked in the leading entries of a buffer with the build's reserve, then moved to its leading
        // dimension, so the load holds no second copy of the factor. A corrupt reserve beyond the order BLAS can index
        // is refused first, which also keeps n_capacity^2 inside arma::uword; one too large to allocate is refused by
        // the allocation.
        const arma::uword n_capacity =
                n_row_uword + static_cast<arma::uword>(cache_info.post_model_info.n_post_cond_obs_max);
        if (n_capacity > static_cast<arma::uword>(std::numeric_limits<arma::blas_int>::max()))
            throw detail::cache_error(
                    caller,
                    path + " reserves room for " + std::to_string(cache_info.post_model_info.n_post_cond_obs_max)
                            + " observations, beyond the largest factor BLAS can index");
        arma::mat L_Sigma_buffer_mat;
        try {
            L_Sigma_buffer_mat.set_size(n_capacity, n_capacity);
        } catch (const std::exception&) {  // std::bad_alloc, or Armadillo's refusal of the size
            // A reserve the file states, so a refusal of this type rather than the allocation's own.
            throw cache_error(
                    caller,
                    path + " reserves room for " + std::to_string(cache_info.post_model_info.n_post_cond_obs_max)
                            + " observations, whose factor buffer of "
                            + std::to_string(n_capacity * n_capacity * sizeof(double)) + " bytes cannot be allocated");
        }
        {
            arma::mat L_Sigma_mat_lower = gpflash::detail::view_leading_entries(L_Sigma_buffer_mat, n_row_uword);
            detail::load_doubles_into(
                    path,
                    detail::L_Sigma_packed_name,
                    L_Sigma_mat_lower.memptr(),
                    detail::calc_n_lower_packed(n_row_uword),
                    caller);
            detail::unpack_lower_inplace(L_Sigma_mat_lower);
        }
        post_precompute.L_Sigma_factor =
                gpflash::detail::make_reserved_chol_factor_in_buffer(std::move(L_Sigma_buffer_mat), n_row_uword);
    }

    // Before the mean model variance's data, which is solved against the factor.
    check_loaded_array_values(post_precompute, path, caller);

    // The mean model variance's data: L_Sigma^-1 Basis as stored, and L_Zt and Sigma^-1 Basis formed from it as a
    // build forms them.
    if (cache_info.has_mean_model_var_data) {
        detail::load_array(path, detail::lin_sol_L_Basis_name, post_precompute.lin_sol_L_Basis_nrow_nbasis_mat, caller);
        const arma::mat& lin_sol_L_Basis_nrow_nbasis_mat = post_precompute.lin_sol_L_Basis_nrow_nbasis_mat;
        if (lin_sol_L_Basis_nrow_nbasis_mat.n_rows != static_cast<arma::uword>(kern_mat_row_layout.n_row())
            || lin_sol_L_Basis_nrow_nbasis_mat.n_cols != static_cast<arma::uword>(post_precompute.mean_model.n_basis()))
            throw detail::cache_error(
                    caller,
                    path + " holds a " + detail::lin_sol_L_Basis_name + " of "
                            + std::to_string(lin_sol_L_Basis_nrow_nbasis_mat.n_rows) + " by "
                            + std::to_string(lin_sol_L_Basis_nrow_nbasis_mat.n_cols) + ", not n_row by n_basis, "
                            + std::to_string(kern_mat_row_layout.n_row()) + " by "
                            + std::to_string(post_precompute.mean_model.n_basis())
                            + "; the file's parts disagree, so it was probably truncated or hand-edited");
        gpflash::detail::check_all_finite_vals(
                lin_sol_L_Basis_nrow_nbasis_mat, "PosteriorPrecompute::lin_sol_L_Basis_nrow_nbasis_mat", caller);
        post_precompute.L_mean_model_gram_mat_lower = mean::detail::calc_L_mean_model_gram_mat_lower(
                lin_sol_L_Basis_nrow_nbasis_mat,
                cache_info.post_model_info.cond_max,
                cache_info.post_model_info.mean_model_eta);
        post_precompute.lin_sol_sigma_Basis_nrow_nbasis_mat = lin_sol_L_Basis_nrow_nbasis_mat;
        gpflash::detail::solve_chol_transpose_mat_inplace(
                post_precompute.L_Sigma_factor, post_precompute.lin_sol_sigma_Basis_nrow_nbasis_mat);
    }

    // Last, over everything read: the checks above give a damaged file a more specific refusal, and a changed value
    // that passes them is caught here.
    if (cache_info.content_hash != 0
        && detail::calc_content_hash(cache_info, post_precompute) != cache_info.content_hash)
        throw detail::cache_error(
                caller,
                path + " does not hold what was saved: its contents no longer match the hash written with them, so it "
                       "was changed or damaged since. Save it again");

    // Derived rather than stored, and rebuilt because a reloaded posterior serves gradients and the
    // gradient-enhanced mean too.
    gpflash::detail::fill_derived_fields(kern_fun, post_precompute);

    return PosteriorContents{std::move(post_precompute), cache_info.post_model_info};
}

}  // namespace detail

// Reads a file back. Refuses an unknown format version, a kernel other than expected_kernel_spec, and arrays that do
// not agree on one shape. With expected_input_hash_ptr, also refuses a file built from other inputs.
inline PosteriorContents load_precompute(
        const std::string& path,
        const KernelSpec& expected_kernel_spec,
        const arma::u64* expected_input_hash_ptr = nullptr) {
    const std::lock_guard<std::mutex> cache_lock(detail::cache_mutex());
    // The same validated header read peek_info uses, so neither can accept a file the other rejects. A NaN
    // mll or a negative hp_sig2_k throws here, in release as well as debug.
    const CacheInfo cache_info = detail::load_cache_info(path, "load_precompute");

    return detail::load_precompute_after_header(
            path,
            cache_info,
            *kernel::make_model_kernel(expected_kernel_spec, cache_info.n_dim),
            expected_input_hash_ptr,
            /*expected_n_post_cond_obs_max_ptr=*/nullptr,
            "load_precompute");
}

// load_precompute, then the check of the arrays against kern_fun's declared widths, which the format cannot make
// without the kernel. Both run before anything is returned, so a rejected file never yields a half-built posterior.
// expected_n_post_cond_obs_max_ptr, if set, is the reserve the caller asked for, refused by name where the file's
// differs.
inline PosteriorContents load_precompute_for_kernel(
        const kernel::KernelBase& kern_fun,
        const std::string& path,
        const char* caller,
        const arma::u64* expected_input_hash_ptr = nullptr,
        const int* expected_n_post_cond_obs_max_ptr = nullptr) {
    const std::lock_guard<std::mutex> cache_lock(detail::cache_mutex());
    const CacheInfo cache_info = detail::load_cache_info(path, caller);
    PosteriorContents post_contents = detail::load_precompute_after_header(
            path, cache_info, kern_fun, expected_input_hash_ptr, expected_n_post_cond_obs_max_ptr, caller);
    check_posterior_contents(kern_fun, post_contents, caller);

    return post_contents;
}

namespace detail {

// load_precompute_for_kernel at the kernel the file names, its header read once.
inline PosteriorContents load_precompute_for_file_kernel(const std::string& path, const char* caller) {
    const std::lock_guard<std::mutex> cache_lock(cache_mutex());
    const CacheInfo cache_info = load_cache_info(path, caller);
    const std::shared_ptr<const kernel::KernelBase> kern_fun_ptr =
            kernel::make_model_kernel(cache_info.post_model_info.kernel_spec, cache_info.n_dim);
    PosteriorContents post_contents = load_precompute_after_header(
            path,
            cache_info,
            *kern_fun_ptr,
            /*expected_input_hash_ptr=*/nullptr,
            /*expected_n_post_cond_obs_max_ptr=*/nullptr,
            caller);
    check_posterior_contents(*kern_fun_ptr, post_contents, caller);

    return post_contents;
}

}  // namespace detail

}  // namespace cache
}  // namespace gpflash
