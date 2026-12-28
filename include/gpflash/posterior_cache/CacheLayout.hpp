/**
 * CacheLayout.hpp -- what a cache file holds: the format version, the stored names, the header packing, and the
 * checks a loaded file must pass. Names no storage format, and decides nothing about what to do with a file.
 *
 * The scalars share three header arrays -- an integer vector, a real vector, the note -- since every stored
 * array costs a file open and its own metadata. Each remaining array gets its own name, which makes the data
 * self-describing.
 */
#pragma once

#include <algorithm>  // std::all_of, std::find, is_gpflash_cache_file
#include <armadillo>
#include <cstring>  // std::memcpy, ContentHasher
#include <ctime>    // std::time, for the save stamp
#include <limits>   // std::numeric_limits
#include <string>
#include <type_traits>  // std::enable_if, std::is_enum, for the integer slot overloads; std::extent
#include <vector>

#include "gpflash/Version.hpp"                              // GPFLASH_VERSION_* (macros only; header-safe)
#include "gpflash/posterior_cache/CacheInfo.hpp"            // CacheInfo, check_cache_info
#include "gpflash/posterior_cache/CacheInputHash.hpp"       // fnv1a_bytes, fnv1a_offset_basis, fnv1a_prime
#include "gpflash/posterior_cache/Hdf5Store.hpp"            // cache_error, the array and string helpers
#include "gpflash/posterior_cache/KernelTermEncoding.hpp"   // to_kern_term_code_vec, to_kernel_spec
#include "gpflash/posterior_cache/PosteriorModelInfo.hpp"   // PosteriorModelInfo
#include "gpflash/posterior_cache/PosteriorPrecompute.hpp"  // the arrays named below

namespace gpflash {
namespace cache {

// The format version is major.minor. A build loads a file of its own major version and a minor version no higher than
// its own, reading the header slots the file lacks as 0, and refuses every other file, and any older file whose stored
// factor this build would not make (load_precompute_after_header). Which to bump (README.md, "Format versions"):
//   - minor: an addition a file can do without, a slot at the end of either header where 0 means what its absence
//     means, or an array such a slot marks present. Add the new lengths to cache_header_lengths_by_minor_version.
//   - major, resetting the minor to 0: any other change, numerics that change L_Sigma at the same inputs included,
//     unless the loader can identify and refuse the affected older files, as 1.1 does for 1.0 files of noisy models
//     whose k(x, x) is not 1.
//
// Two things never change: the header_u64 array name and slot 0 holding the major version. They are how a reader of
// any version recognizes a GpFlash cache and reports a foreign one.
constexpr int cache_format_version = 1;
constexpr int cache_format_minor_version = 4;

// A "slot" is a scalar's fixed position in a header vector: slot_x indexes the element carrying x. The trailing
// entry counts the slots, so no length is hand-written. Every value stores as u64 or double whatever its C++
// type, so neither ARMA_64BIT_WORD nor an enum's underlying type can change the file.
enum CacheIntegerIndex : arma::uword {
    // What the file is.
    slot_format_version = 0,
    slot_kernel_id,

    // How big the model is.
    slot_n_dim,
    slot_n_train,
    slot_n_feature,

    // Where it came from.
    slot_version_major,
    slot_version_minor,
    slot_version_patch,
    slot_saved_unix_time_s,

    // What it was fitted to, and whether L_Sigma is in the file.
    slot_input_hash,
    slot_has_variance_data,
    // How the kernel nugget was sized, beside slot_cond_max in the real header.
    slot_kmat_eig_max_ub_method,

    // The mean model, and how its nugget was sized.
    slot_has_mean_model_constant,
    slot_mean_model_eig_max_ub_method,

    // The symmetry's kind; its mirror is an array.
    slot_symmetry_kind,

    // Slots a file of a lower minor version lacks, which then read as 0 (cache_header_lengths_by_minor_version).
    slot_format_minor_version,
    slot_has_sig2_f_val_vec,        // whether the noise variances were given per point, then stored as sig2_f_val_vec
    slot_n_post_cond_obs_max,       // observations the kernel nugget leaves room for (PosteriorBuildOptions)
    slot_has_mean_model_var_data,   // whether L_Sigma^-1 Basis is stored, as lin_sol_L_Basis_nrow_nbasis_mat
    slot_has_f_grad,                // 1.2: whether the model is gradient-enhanced
    slot_is_sig2_f_val_estimated,   // 1.2: whether the fit estimated the noise variance on the values
    slot_is_sig2_f_grad_estimated,  // 1.2: and on the gradients
    slot_content_hash,              // 1.2: the hash of the rest of the file, CacheInfo::content_hash
    slot_n_train_w_der,             // 1.3: the points with derivatives, 0 for all n_train
    slot_n_der,                     // 1.3: the inputs with derivatives, 0 for all n_dim
    slot_has_sig2_f_grad_vec,       // 1.3: whether the derivatives' noise was given per input, as sig2_f_grad_vec
    slot_n_mean_model_term,         // 1.4: the mean model's products, stored as mean_model_power_ndim_nterm_mat
    slot_has_fixed_mean_model_weights,  // 1.4: whether hp_beta_vec was given rather than solved
    slot_n_kern_term,  // 1.4: the terms of a sum of products of kernels, 0 for the one kernel of slot_kernel_id
    slot_has_idx_train_w_der_vec,  // 1.4: whether the points with derivatives are listed, as idx_train_w_der_vec
    slot_has_idx_dim_w_der_vec,    // 1.4: whether the inputs with derivatives are listed, as idx_dim_w_der_vec

    n_cache_integer_slots
};

enum CacheRealIndex : arma::uword {
    // Fitted.
    slot_hp_sig2_k = 0,
    slot_mll,

    // What the fit was configured with.
    slot_sig2_f_val,
    slot_cond_max,

    // Slots a file of a lower minor version lacks, which then read as 0 (cache_header_lengths_by_minor_version).
    slot_kmat_eta,
    slot_mean_model_eta,
    slot_sig2_f_grad,  // 1.2: the noise variance on the gradients of the target function, 0 without them

    n_cache_real_slots
};

// The header lengths of each minor version, indexed by it. A reader checks a file's headers against the lengths of the
// minor version the file states, then pads them with 0 to this build's lengths.
struct CacheHeaderLengths {
    arma::uword n_integer_slots;
    arma::uword n_real_slots;
};
constexpr CacheHeaderLengths cache_header_lengths_by_minor_version[] = {
        {slot_format_minor_version, slot_kmat_eta},    // 1.0: no minor version slot, no nugget slots
        {slot_has_f_grad, slot_sig2_f_grad},           // 1.1: no gradient slots
        {slot_n_train_w_der, n_cache_real_slots},      // 1.2: every derivative, with one noise variance
        {slot_n_mean_model_term, n_cache_real_slots},  // 1.3: one kernel, no products of powers, and solved weights
        {n_cache_integer_slots, n_cache_real_slots},   // 1.4
};
static_assert(
        std::extent<decltype(cache_header_lengths_by_minor_version)>::value == cache_format_minor_version + 1
                && cache_header_lengths_by_minor_version[cache_format_minor_version].n_integer_slots
                        == n_cache_integer_slots
                && cache_header_lengths_by_minor_version[cache_format_minor_version].n_real_slots == n_cache_real_slots,
        "one entry per minor version, the last this build's headers");

// ════════════════ implementation ═════════════════════════════════════════════
namespace detail {

// Named because save and load both reach for them, and the recognition probe for header_u64.
constexpr const char* header_u64_name = "header_u64";
constexpr const char* header_real_name = "header_real";
constexpr const char* note_name = "note";
constexpr const char* sig2_f_val_vec_name = "sig2_f_val_vec";
constexpr const char* sig2_f_grad_vec_name = "sig2_f_grad_vec";
constexpr const char* idx_train_w_der_vec_name = "idx_train_w_der_vec";
constexpr const char* idx_dim_w_der_vec_name = "idx_dim_w_der_vec";
constexpr const char* kern_term_code_vec_name = "kern_term_code_vec";
constexpr const char* hp_kern_weight_vec_name = "hp_kern_weight_vec";
constexpr const char* mean_model_power_mat_name = "mean_model_power_ndim_nterm_mat";
constexpr const char* lin_sol_L_Basis_name = "lin_sol_L_Basis_ntrain_nbasis_mat";

// ── CacheInfo <-> the file ───────────────────────────────────────────────────
// Gather it from a fit, write it, read it back.

// file_has_variance_data is the caller's, since it depends on what that caller is about to write.
inline CacheInfo make_cache_info(
        const PosteriorModelInfo& post_model_info,
        const gpflash::detail::PosteriorPrecompute& post_precompute,
        const std::string& note,
        const bool file_has_variance_data) {
    const KernMatRowLayout& kern_mat_row_layout = post_precompute.kern_mat_row_layout;
    CacheInfo cache_info;
    cache_info.post_model_info = post_model_info;
    cache_info.format_version = cache_format_version;
    cache_info.format_minor_version = cache_format_minor_version;
    cache_info.has_sig2_f_val_vec = !post_model_info.sig2_f_val_vec.is_empty();
    cache_info.has_sig2_f_grad_vec = !post_model_info.sig2_f_grad_vec.is_empty();
    cache_info.n_dim = kern_mat_row_layout.n_dim;
    cache_info.n_train = kern_mat_row_layout.n_train;
    cache_info.n_feature = post_precompute.n_feature;
    cache_info.has_f_grad = kern_mat_row_layout.has_f_grad();
    cache_info.n_train_w_der = kern_mat_row_layout.n_train_w_der;
    cache_info.n_der = kern_mat_row_layout.n_der;
    cache_info.has_idx_train_w_der_vec = kern_mat_row_layout.idx_point_given_ptr != nullptr;
    cache_info.has_idx_dim_w_der_vec = kern_mat_row_layout.der_inputs_ptr != nullptr;
    cache_info.version_major = GPFLASH_VERSION_MAJOR;
    cache_info.version_minor = GPFLASH_VERSION_MINOR;
    cache_info.version_patch = GPFLASH_VERSION_PATCH;
    // Stamped here rather than by the caller, so every file carries one.
    cache_info.saved_unix_time_s = static_cast<arma::u64>(std::time(nullptr));
    cache_info.has_variance_data = file_has_variance_data;
    // Absent from a precompute loaded from a file of format 1.0, which cannot regain it.
    cache_info.has_mean_model_var_data = file_has_variance_data && post_precompute.mean_model.n_weight_solved() > 0
            && !post_precompute.L_mean_model_gram_mat_lower.is_empty();
    cache_info.hp_sig2_k = post_precompute.hp_sig2_k;
    cache_info.n_kern_term = calc_n_stored_kern_term(post_model_info.kernel_spec);
    cache_info.has_mean_model_constant = post_precompute.mean_model.has_constant;
    cache_info.n_mean_model_term = static_cast<int>(post_precompute.mean_model.power_ndim_nterm_mat.n_cols);
    cache_info.has_fixed_mean_model_weights = post_precompute.mean_model.has_fixed_weights;
    cache_info.symmetry_kind = to_symmetry_kind(post_precompute.symmetry_spec);
    cache_info.note = note;

    return cache_info;
}

// Every header slot beside the CacheInfo field it carries, so the writer and the reader walk one list. slot_kernel_id
// is apart, as a KernelSpec has no field for it. integer_slot_operation(slot, field) takes each integer slot, whatever
// the field's C++ type, and real_slot_operation(slot, field) each real one.
template <class CacheInfoT, class IntegerSlotOperation, class RealSlotOperation>
inline void apply_to_header_slots(
        CacheInfoT& cache_info,
        IntegerSlotOperation&& integer_slot_operation,
        RealSlotOperation&& real_slot_operation) {
    integer_slot_operation(slot_format_version, cache_info.format_version);
    integer_slot_operation(slot_n_dim, cache_info.n_dim);
    integer_slot_operation(slot_n_train, cache_info.n_train);
    integer_slot_operation(slot_n_feature, cache_info.n_feature);
    integer_slot_operation(slot_version_major, cache_info.version_major);
    integer_slot_operation(slot_version_minor, cache_info.version_minor);
    integer_slot_operation(slot_version_patch, cache_info.version_patch);
    integer_slot_operation(slot_saved_unix_time_s, cache_info.saved_unix_time_s);
    integer_slot_operation(slot_input_hash, cache_info.post_model_info.input_hash);
    integer_slot_operation(slot_has_variance_data, cache_info.has_variance_data);
    integer_slot_operation(slot_kmat_eig_max_ub_method, cache_info.post_model_info.kmat_eig_max_ub_method);
    integer_slot_operation(slot_has_mean_model_constant, cache_info.has_mean_model_constant);
    integer_slot_operation(slot_mean_model_eig_max_ub_method, cache_info.post_model_info.mean_model_eig_max_ub_method);
    integer_slot_operation(slot_symmetry_kind, cache_info.symmetry_kind);
    integer_slot_operation(slot_format_minor_version, cache_info.format_minor_version);
    integer_slot_operation(slot_has_sig2_f_val_vec, cache_info.has_sig2_f_val_vec);
    integer_slot_operation(slot_n_post_cond_obs_max, cache_info.post_model_info.n_post_cond_obs_max);
    integer_slot_operation(slot_has_mean_model_var_data, cache_info.has_mean_model_var_data);
    integer_slot_operation(slot_has_f_grad, cache_info.has_f_grad);
    integer_slot_operation(slot_is_sig2_f_val_estimated, cache_info.post_model_info.is_sig2_f_val_estimated);
    integer_slot_operation(slot_is_sig2_f_grad_estimated, cache_info.post_model_info.is_sig2_f_grad_estimated);
    integer_slot_operation(slot_content_hash, cache_info.content_hash);
    integer_slot_operation(slot_n_train_w_der, cache_info.n_train_w_der);
    integer_slot_operation(slot_n_der, cache_info.n_der);
    integer_slot_operation(slot_has_sig2_f_grad_vec, cache_info.has_sig2_f_grad_vec);
    integer_slot_operation(slot_n_mean_model_term, cache_info.n_mean_model_term);
    integer_slot_operation(slot_has_fixed_mean_model_weights, cache_info.has_fixed_mean_model_weights);
    integer_slot_operation(slot_n_kern_term, cache_info.n_kern_term);
    integer_slot_operation(slot_has_idx_train_w_der_vec, cache_info.has_idx_train_w_der_vec);
    integer_slot_operation(slot_has_idx_dim_w_der_vec, cache_info.has_idx_dim_w_der_vec);

    real_slot_operation(slot_hp_sig2_k, cache_info.hp_sig2_k);
    real_slot_operation(slot_mll, cache_info.post_model_info.mll);
    real_slot_operation(slot_sig2_f_val, cache_info.post_model_info.sig2_f_val);
    real_slot_operation(slot_cond_max, cache_info.post_model_info.cond_max);
    real_slot_operation(slot_kmat_eta, cache_info.post_model_info.kmat_eta);
    real_slot_operation(slot_mean_model_eta, cache_info.post_model_info.mean_model_eta);
    real_slot_operation(slot_sig2_f_grad, cache_info.post_model_info.sig2_f_grad);
}

// An integer slot's value back as its field's type, one overload per type a slot may carry, so a field of any other
// type fails to compile until its conversion is written here. A count or an enum was stored from an int, so it
// reads back through one; a hash or a time needs all 64 bits. A corrupt slot too large for an int reads as -1, which
// every count and enum check refuses.
inline int to_int_slot_val(const arma::u64 slot_val) {
    return slot_val > static_cast<arma::u64>(std::numeric_limits<int>::max()) ? -1 : static_cast<int>(slot_val);
}
inline void fill_from_integer_slot(const arma::u64 slot_val, int& field_out) { field_out = to_int_slot_val(slot_val); }
template <class EnumT, typename std::enable_if<std::is_enum<EnumT>::value, int>::type = 0>
inline void fill_from_integer_slot(const arma::u64 slot_val, EnumT& field_out) {
    field_out = static_cast<EnumT>(to_int_slot_val(slot_val));
}
inline void fill_from_integer_slot(const arma::u64 slot_val, arma::u64& field_out) { field_out = slot_val; }
inline void fill_from_integer_slot(const arma::u64 slot_val, bool& field_out) { field_out = slot_val != 0; }

// The two header vectors as a file of cache_info's minor version stores them.
inline void fill_header_vecs(
        const CacheInfo& cache_info, arma::u64_vec& integer_header_vec_out, arma::vec& real_header_vec_out) {
    integer_header_vec_out.zeros(n_cache_integer_slots);
    real_header_vec_out.zeros(n_cache_real_slots);
    apply_to_header_slots(
            cache_info,
            [&integer_header_vec_out](const CacheIntegerIndex slot, const auto& field) {
                integer_header_vec_out(slot) = static_cast<arma::u64>(field);
            },
            [&real_header_vec_out](const CacheRealIndex slot, const double field) {
                real_header_vec_out(slot) = field;
            });
    // A count that covers every point or every input is stored as 0, as a file without the slot reads.
    if (cache_info.n_train_w_der == cache_info.n_train) integer_header_vec_out(slot_n_train_w_der) = 0;
    if (cache_info.n_der == cache_info.n_dim) integer_header_vec_out(slot_n_der) = 0;

    integer_header_vec_out(slot_kernel_id) = to_stored_kernel_id(cache_info.post_model_info.kernel_spec);

    // An older file's content hash is over its own, shorter headers.
    const CacheHeaderLengths& header_lengths = cache_header_lengths_by_minor_version[cache_info.format_minor_version];
    integer_header_vec_out.resize(header_lengths.n_integer_slots);
    real_header_vec_out.resize(header_lengths.n_real_slots);
}

// The inverse of load_cache_info, so the two stay in step. Validating the CacheInfo first is the caller's job.
inline void save_cache_info(const std::string& path, const CacheInfo& cache_info, const char* caller) {
    arma::u64_vec integer_header_vec;
    arma::vec real_header_vec;
    fill_header_vecs(cache_info, integer_header_vec, real_header_vec);

    save_array(path, header_u64_name, integer_header_vec, caller);
    save_array(path, header_real_name, real_header_vec, caller);
    save_string(path, note_name, cache_info.note, caller);
    if (cache_info.has_sig2_f_val_vec)
        save_array(path, sig2_f_val_vec_name, cache_info.post_model_info.sig2_f_val_vec, caller);
    if (cache_info.has_sig2_f_grad_vec)
        save_array(path, sig2_f_grad_vec_name, cache_info.post_model_info.sig2_f_grad_vec, caller);
    if (cache_info.n_kern_term > 0)
        save_array(
                path, kern_term_code_vec_name, to_kern_term_code_vec(cache_info.post_model_info.kernel_spec), caller);
}

// Every scalar the file carries, read and validated. The only place they are read, so all readers agree.
inline CacheInfo load_cache_info(const std::string& path, const char* caller) {
    check_file_readable(path, caller);

    arma::u64_vec integer_header_vec;
    load_array(path, header_u64_name, integer_header_vec, caller);
    // The major version first: every version keeps it in slot 0, so a file of another major version is refused with
    // its version named, before a length check could refuse it for a reason that hides the real one.
    if (integer_header_vec.is_empty()) throw cache_error(caller, "the integer header of " + path + " is empty");
    if (integer_header_vec(slot_format_version) != static_cast<arma::u64>(cache_format_version))
        throw cache_error(
                caller,
                path + " was written by cache format version " + std::to_string(integer_header_vec(slot_format_version))
                        + "; this build reads version " + std::to_string(cache_format_version));

    // Then the minor version, for the same reason: a file of a higher minor version has longer headers. A header that
    // ends before the minor version slot is minor version 0.
    const arma::u64 format_minor_version =
            integer_header_vec.n_elem > slot_format_minor_version ? integer_header_vec(slot_format_minor_version) : 0;
    if (format_minor_version > static_cast<arma::u64>(cache_format_minor_version))
        throw cache_error(
                caller,
                path + " was written by cache format version " + std::to_string(cache_format_version) + "."
                        + std::to_string(format_minor_version) + "; this build reads up to "
                        + std::to_string(cache_format_version) + "." + std::to_string(cache_format_minor_version));
    arma::vec real_header_vec;
    load_array(path, header_real_name, real_header_vec, caller);

    // Each header must have its minor version's length; padding it to this build's length reads the slots it does not
    // have as 0.
    const CacheHeaderLengths& header_lengths = cache_header_lengths_by_minor_version[format_minor_version];
    const auto check_header_length = [&](const char* header_name,
                                         const arma::uword n_slots,
                                         const arma::uword n_expected) {
        if (n_slots != n_expected)
            throw cache_error(
                    caller,
                    std::string("the ") + header_name + " header of " + path + " holds " + std::to_string(n_slots)
                            + " slots, not the " + std::to_string(n_expected) + " of format "
                            + std::to_string(cache_format_version) + "." + std::to_string(format_minor_version));
    };
    check_header_length("integer", integer_header_vec.n_elem, header_lengths.n_integer_slots);
    check_header_length("real", real_header_vec.n_elem, header_lengths.n_real_slots);
    integer_header_vec.resize(n_cache_integer_slots);
    real_header_vec.resize(n_cache_real_slots);

    CacheInfo cache_info;
    apply_to_header_slots(
            cache_info,
            [&integer_header_vec](const CacheIntegerIndex slot, auto& field) {
                fill_from_integer_slot(integer_header_vec(slot), field);
            },
            [&real_header_vec](const CacheRealIndex slot, double& field) { field = real_header_vec(slot); });
    // CacheInfo holds actual counts, so the 0 that fill_header_vecs writes for all is resolved.
    if (cache_info.has_f_grad && cache_info.n_train_w_der == 0) cache_info.n_train_w_der = cache_info.n_train;
    if (cache_info.has_f_grad && cache_info.n_der == 0) cache_info.n_der = cache_info.n_dim;
    cache_info.note = load_string(path, note_name);
    if (cache_info.has_sig2_f_val_vec)
        load_array(path, sig2_f_val_vec_name, cache_info.post_model_info.sig2_f_val_vec, caller);
    if (cache_info.has_sig2_f_grad_vec)
        load_array(path, sig2_f_grad_vec_name, cache_info.post_model_info.sig2_f_grad_vec, caller);
    if (cache_info.n_kern_term == 0) {
        kernel::KernelId kernel_id = kernel::KernelId::End;
        fill_from_integer_slot(integer_header_vec(slot_kernel_id), kernel_id);
        cache_info.post_model_info.kernel_spec = kernel_id;
    } else {
        arma::u64_vec kern_term_code_vec;
        load_array(path, kern_term_code_vec_name, kern_term_code_vec, caller);
        cache_info.post_model_info.kernel_spec = to_kernel_spec(kern_term_code_vec, caller);
    }

    // Unwrapped: these came off disk, so this is input validation and must run in release too.
    check_cache_info(cache_info, caller);
    return cache_info;
}

// ── The lists of the points and inputs with derivatives ──────────────────────
// As TrainingData gives them, from the form a posterior keeps them in. The caller has checked that there is a list.
inline arma::u64_vec to_idx_train_w_der_u64_vec(const gpflash::detail::PosteriorPrecompute& post_precompute) {
    const KernMatRowLayout& kern_mat_row_layout = post_precompute.kern_mat_row_layout;
    const arma::uvec idx_train_w_der_vec =
            kern_mat_row_layout.idx_point_given_ptr->head(static_cast<arma::uword>(kern_mat_row_layout.n_train_w_der));
    return arma::conv_to<arma::u64_vec>::from(idx_train_w_der_vec);
}
inline arma::u64_vec to_idx_dim_w_der_u64_vec(const gpflash::detail::PosteriorPrecompute& post_precompute) {
    return arma::conv_to<arma::u64_vec>::from(post_precompute.kern_mat_row_layout.der_inputs_ptr->idx_dim_vec);
}

// One of the lists, read and checked: different indices of the n_point_or_dim points or inputs, and not the first ones
// in order, for which a file holds no list.
inline arma::uvec load_idx_w_der_vec(
        const std::string& path,
        const char* array_name,
        const int n_w_der,
        const int n_point_or_dim,
        const char* caller) {
    arma::u64_vec idx_u64_vec;
    load_array(path, array_name, idx_u64_vec, caller);
    const arma::u64_vec idx_unique_vec = arma::unique(idx_u64_vec);
    const arma::uvec idx_vec = arma::conv_to<arma::uvec>::from(idx_u64_vec);
    if (idx_vec.n_elem != static_cast<arma::uword>(n_w_der) || idx_unique_vec.n_elem != idx_vec.n_elem
        || arma::any(idx_u64_vec >= static_cast<arma::u64>(n_point_or_dim))
        || gpflash::detail::is_identity_order(idx_vec))
        throw cache_error(
                caller,
                path + " holds an " + array_name + " that does not fit its header; it was probably corrupted or "
                       "hand-edited");
    return idx_vec;
}

// ── The array list ───────────────────────────────────────────────────────────
// The record of which arrays a file holds and what each is called. array_operation(array_name, data_array) is
// applied to every array, save and load passing their own, so neither can carry a name the other does not, and
// each stored name sits beside the member it carries. Beside the list rather than in it, each written only where a
// header flag marks it: L_Sigma, stored packed, lin_sol_L_Basis_ntrain_nbasis_mat, mean_model_power_ndim_nterm_mat,
// kern_term_code_vec, hp_kern_weight_vec, sig2_f_val_vec, sig2_f_grad_vec, idx_train_w_der_vec and idx_dim_w_der_vec.
template <class PrecomputeT, class ArrayOperation>
inline void apply_to_named_arrays(PrecomputeT& post_precompute, ArrayOperation&& array_operation) {
    array_operation("x_center_vec", post_precompute.x_center_vec);
    array_operation("hp_gamma_vec", post_precompute.hp_gamma_vec);
    array_operation("hp_kern_extra_vec", post_precompute.hp_kern_extra_vec);
    array_operation("hp_beta_vec", post_precompute.hp_beta_vec);
    array_operation("mean_model_degree_vec", post_precompute.mean_model.degree_vec);
    array_operation("ydot_train_sq_norm_vec", post_precompute.ydot_train_sq_norm_vec);
    array_operation("lin_sol_sigma_residual_vec", post_precompute.lin_sol_sigma_residual_vec);
    array_operation("Ydot_nfeature_ntrain_mat", post_precompute.Ydot_nfeature_ntrain_mat);
    array_operation("mirror_sign_vec", post_precompute.symmetry_spec.mirror_sign_vec);
}

// ── The factor, packed ───────────────────────────────────────────────────────
// L_Sigma's lower triangle, column by column: (n_row (n_row + 1) / 2) entries where the full matrix has
// n_row^2. No solve reads the strict upper triangle, so it is neither stored nor restored. Stored only where the
// file holds the variance data.
constexpr const char* L_Sigma_packed_name = "L_Sigma_lower_packed_vec";

// True when path holds a file this format wrote, at any version: the integer header under its never-renamed name, and
// no name this format does not write, so a foreign file that shares the header's name is not taken for a cache.
// Version-blind, since a caller about to replace a file needs that; a newer format's added array also reads as
// foreign, which errs on the side of keeping the file.
inline bool is_gpflash_cache_file(const std::string& path) {
    std::vector<std::string> root_name_vec;
    if (!list_root_names(path, root_name_vec)) return false;
    std::vector<std::string> known_name_vec{
            header_u64_name,
            header_real_name,
            note_name,
            sig2_f_val_vec_name,
            sig2_f_grad_vec_name,
            idx_train_w_der_vec_name,
            idx_dim_w_der_vec_name,
            mean_model_power_mat_name,
            kern_term_code_vec_name,
            hp_kern_weight_vec_name,
            lin_sol_L_Basis_name,
            L_Sigma_packed_name};
    const gpflash::detail::PosteriorPrecompute names_only_precompute;
    apply_to_named_arrays(names_only_precompute, [&known_name_vec](const char* array_name, const auto&) {
        known_name_vec.push_back(array_name);
    });
    const auto is_known = [&known_name_vec](const std::string& name) {
        return std::find(known_name_vec.begin(), known_name_vec.end(), name) != known_name_vec.end();
    };
    return std::find(root_name_vec.begin(), root_name_vec.end(), header_u64_name) != root_name_vec.end()
            && std::all_of(root_name_vec.begin(), root_name_vec.end(), is_known);
}

inline arma::uword calc_n_lower_packed(const arma::uword n_row) { return n_row * (n_row + 1) / 2; }

// ── The content hash ─────────────────────────────────────────────────────────
// Over what the file holds, each part preceded by its sizes, so moved or resized data changes the hash too. A large
// factor makes this the costly part, so the 8-byte words go through four independent lanes of FNV-1a's multiply, xored
// in a word at a time, which keeps pace with reading the file.
struct ContentHasher {
    arma::u64 lane_arr[4] = {
            fnv1a_offset_basis, fnv1a_offset_basis ^ 1u, fnv1a_offset_basis ^ 2u, fnv1a_offset_basis ^ 3u};
    arma::u64 n_word = 0;

    void add_word(const arma::u64 word) {
        arma::u64& lane = lane_arr[n_word % 4];
        lane = (lane ^ word) * fnv1a_prime;
        ++n_word;
    }
    // n_byte bytes, a word at a time, the tail padded with zeros; the sizes added beside them tell the padding apart.
    void add_bytes(const void* data_ptr, const std::size_t n_byte) {
        const auto* byte_ptr = static_cast<const unsigned char*>(data_ptr);
        std::size_t i_byte = 0;
        for (; i_byte + 8 <= n_byte; i_byte += 8) {
            arma::u64 word;
            std::memcpy(&word, byte_ptr + i_byte, 8);
            add_word(word);
        }
        if (i_byte < n_byte) {
            arma::u64 word = 0;
            std::memcpy(&word, byte_ptr + i_byte, n_byte - i_byte);
            add_word(word);
        }
    }
    template <class ArrayT>
    void add_array(const ArrayT& data_array) {
        add_word(data_array.n_rows);
        add_word(data_array.n_cols);
        add_bytes(data_array.memptr(), data_array.n_elem * sizeof(typename ArrayT::elem_type));
    }
    // Never 0, which marks a file without the hash.
    arma::u64 finish() const {
        arma::u64 hash_val = fnv1a_bytes(lane_arr, sizeof(lane_arr));
        hash_val = fnv1a_bytes(&n_word, sizeof(n_word), hash_val);
        return hash_val == 0 ? 1 : hash_val;
    }
};

// cache_info's own content_hash is left out, as is everything the file does not hold. Save and load each call this
// on what they hold, so the two meet only if the file is as written.
inline arma::u64 calc_content_hash(
        const CacheInfo& cache_info, const gpflash::detail::PosteriorPrecompute& post_precompute) {
    ContentHasher hasher;
    arma::u64_vec integer_header_vec;
    arma::vec real_header_vec;
    fill_header_vecs(cache_info, integer_header_vec, real_header_vec);
    integer_header_vec(slot_content_hash) = 0;
    hasher.add_array(integer_header_vec);
    hasher.add_array(real_header_vec);
    hasher.add_word(cache_info.note.size());
    hasher.add_bytes(cache_info.note.data(), cache_info.note.size());
    if (cache_info.has_sig2_f_val_vec) hasher.add_array(cache_info.post_model_info.sig2_f_val_vec);
    if (cache_info.has_sig2_f_grad_vec) hasher.add_array(cache_info.post_model_info.sig2_f_grad_vec);
    apply_to_named_arrays(
            post_precompute, [&hasher](const char*, const auto& data_array) { hasher.add_array(data_array); });
    if (cache_info.has_idx_train_w_der_vec) hasher.add_array(to_idx_train_w_der_u64_vec(post_precompute));
    if (cache_info.has_idx_dim_w_der_vec) hasher.add_array(to_idx_dim_w_der_u64_vec(post_precompute));
    if (cache_info.n_mean_model_term > 0) hasher.add_array(post_precompute.mean_model.power_ndim_nterm_mat);
    if (cache_info.n_kern_term > 0) {
        hasher.add_array(to_kern_term_code_vec(cache_info.post_model_info.kernel_spec));
        hasher.add_array(post_precompute.hp_kern_weight_vec);
    }
    // The factor's lower triangle, column by column, as it is packed, from wherever its buffer holds it.
    if (cache_info.has_variance_data) {
        const gpflash::detail::ReservedCholFactor& L_factor = post_precompute.L_Sigma_factor;
        hasher.add_word(L_factor.n_row);
        for (arma::uword i_col = 0; i_col < L_factor.n_row; ++i_col)
            hasher.add_bytes(L_factor.buffer_mat.colptr(i_col) + i_col, (L_factor.n_row - i_col) * sizeof(double));
    }
    if (cache_info.has_mean_model_var_data) hasher.add_array(post_precompute.lin_sol_L_Basis_nrow_nbasis_mat);
    return hasher.finish();
}

inline arma::vec to_lower_packed_vec(const arma::mat& mat_lower) {
    const arma::uword n_row = mat_lower.n_rows;
    arma::vec packed_vec(calc_n_lower_packed(n_row));
    arma::uword i_packed = 0;
    for (arma::uword i_col = 0; i_col < n_row; ++i_col)
        for (arma::uword i_row = i_col; i_row < n_row; ++i_row) packed_vec(i_packed++) = mat_lower(i_row, i_col);

    return packed_vec;
}

// The inverse of to_lower_packed_vec, in place: mat_lower's first calc_n_lower_packed entries hold the packed
// triangle on entry, and each moves to its column-major position. The strict upper triangle is left unset, as the
// factorization leaves it.
//
// Backward, from the last entry: (i_row, i_col) sits i_col (i_col + 1) / 2 entries after its packed position, so a
// destination is never an entry still to be read.
inline void unpack_lower_inplace(arma::mat& mat_lower) {
    const arma::uword n_row = mat_lower.n_rows;
    double* const mat_ptr = mat_lower.memptr();
    arma::uword i_packed = calc_n_lower_packed(n_row);
    for (arma::uword i_col = n_row; i_col-- > 0;)
        for (arma::uword i_row = n_row; i_row-- > i_col;) mat_ptr[i_col * n_row + i_row] = mat_ptr[--i_packed];
}

// ── Cross-checks ─────────────────────────────────────────────────────────────

// The arrays load one at a time, so these confirm they describe one model: a file whose parts disagree would
// otherwise index out of bounds with Armadillo's checks off. One check per rule, so a failure names what is wrong.
inline void check_loaded_array_shapes(
        const kernel::KernelBase& kern_fun,
        const gpflash::detail::PosteriorPrecompute& post_precompute,
        const int n_train_stored,
        const int n_feature_stored,
        const SymmetryKind symmetry_kind_stored,
        const char* caller) {
    const KernMatRowLayout& kern_mat_row_layout = post_precompute.kern_mat_row_layout;
    const arma::uword n_train_uword = kern_mat_row_layout.n_train;  // the declared type does the conversion
    const arma::uword n_row_uword = static_cast<arma::uword>(kern_mat_row_layout.n_row());

    // The counts read off the arrays.
    gpflash::detail::check_positive_count(
            kern_mat_row_layout.n_train, "PosteriorPrecompute::kern_mat_row_layout.n_train", caller);
    gpflash::detail::check_positive_count(post_precompute.n_feature, "PosteriorPrecompute::n_feature", caller);

    // The file's own copy of the shape against what the arrays actually are.
    if (kern_mat_row_layout.n_train != n_train_stored)
        throw cache_error(
                caller,
                "stored n_train of " + std::to_string(n_train_stored) + " but the arrays hold "
                        + std::to_string(kern_mat_row_layout.n_train));
    if (post_precompute.n_feature != n_feature_stored)
        throw cache_error(
                caller,
                "stored n_feature of " + std::to_string(n_feature_stored) + " but the arrays hold "
                        + std::to_string(post_precompute.n_feature));

    // Every vector against the count that sets its length.
    const auto check_len = [caller](const arma::vec& data_vec, const arma::uword n_expected, const char* vec_name) {
        constexpr const char* stale_hint = "The file's parts disagree, so it was probably truncated or hand-edited.";
        gpflash::detail::check_vec_len(data_vec, n_expected, vec_name, caller, stale_hint);
    };
    check_len(post_precompute.x_center_vec, kern_mat_row_layout.n_dim, "PosteriorPrecompute::x_center_vec");
    check_len(
            post_precompute.hp_gamma_vec,
            kern_fun.n_hp_gamma(kern_mat_row_layout.n_dim),
            "PosteriorPrecompute::hp_gamma_vec");
    // A sum of products of kernels reads these during the load, before check_posterior_precompute sees them.
    if (kern_fun.sum_of_products()) {
        const int n_feature_expected = kern_fun.calc_n_feature(kern_mat_row_layout.n_dim);
        if (post_precompute.n_feature != n_feature_expected)
            throw cache_error(
                    caller,
                    "the arrays hold n_feature of " + std::to_string(post_precompute.n_feature) + " but "
                            + kern_fun.kernel_name() + " has " + std::to_string(n_feature_expected));
        check_len(
                post_precompute.hp_kern_extra_vec,
                kern_fun.n_hp_kern_extra(kern_mat_row_layout.n_dim),
                "PosteriorPrecompute::hp_kern_extra_vec");
        check_len(
                post_precompute.hp_kern_weight_vec,
                kern_fun.n_hp_kern_weight(),
                "PosteriorPrecompute::hp_kern_weight_vec");
    }
    // The mean model sets its weights' length, so it is validated first.
    mean::check_mean_model(post_precompute.mean_model, kern_mat_row_layout.n_dim, caller);
    check_len(post_precompute.hp_beta_vec, post_precompute.mean_model.n_basis(), "PosteriorPrecompute::hp_beta_vec");
    check_len(post_precompute.ydot_train_sq_norm_vec, n_train_uword, "PosteriorPrecompute::ydot_train_sq_norm_vec");
    check_len(
            post_precompute.lin_sol_sigma_residual_vec, n_row_uword, "PosteriorPrecompute::lin_sol_sigma_residual_vec");
    // A mirror exactly where the header records a symmetry, one sign per input dimension.
    const bool has_mirror_stored = symmetry_kind_stored != SymmetryKind::None;
    const arma::uword n_mirror_sign_expected = has_mirror_stored ? kern_mat_row_layout.n_dim : 0;
    check_len(
            post_precompute.symmetry_spec.mirror_sign_vec,
            n_mirror_sign_expected,
            "PosteriorPrecompute::symmetry_spec.mirror_sign_vec");
}
}  // namespace detail

}  // namespace cache
}  // namespace gpflash
