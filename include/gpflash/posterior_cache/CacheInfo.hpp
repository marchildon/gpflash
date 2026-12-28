/**
 * CacheInfo.hpp -- what a cache file says about itself, readable without loading the arrays.
 */
#pragma once

#include <armadillo>
#include <cstddef>  // std::size_t
#include <cstdio>   // std::fputs
#include <ctime>    // std::tm, std::strftime
#include <string>

#include "gpflash/core/Errors.hpp"                         // the field checks check_cache_info composes
#include "gpflash/core/Platform.hpp"                       // GPFLASH_HAVE_GMTIME_S
#include "gpflash/core/StringFormat.hpp"                   // to_formatted_string
#include "gpflash/inputs/KernMatRowLayout.hpp"             // KernMatRowLayout, make_kern_mat_row_layout
#include "gpflash/inputs/SymmetrySpec.hpp"                 // SymmetrySpec, which to_symmetry_kind reads
#include "gpflash/posterior_cache/KernelTermEncoding.hpp"  // calc_n_stored_kern_term
#include "gpflash/posterior_cache/PosteriorModelInfo.hpp"  // PosteriorModelInfo, its checker and its summary

namespace gpflash {
namespace cache {

// The symmetry a file records, as an integer header slot rather than as the parity sign.
// End is one past the last, for check_enum_val.
enum class SymmetryKind { None, Even, Odd, End };

// A reader overwrites every field, so the initializers below show only on a default-constructed instance.
struct CacheInfo {
    // Which model produced the file. Its scalars are header slots and its two noise vectors arrays of their own, so it
    // is stored whole rather than copied field by field.
    PosteriorModelInfo post_model_info;

    // What the file is, and what it can serve. The format version is major.minor (CacheLayout.hpp).
    int format_version = 0;
    int format_minor_version = 0;
    // Whether the noise variances were given per point, so the file holds post_model_info.sig2_f_val_vec.
    bool has_sig2_f_val_vec = false;
    // Whether the derivatives' noise was given per input, so the file holds post_model_info.sig2_f_grad_vec.
    bool has_sig2_f_grad_vec = false;
    // False for a mean-only cache file.
    bool has_variance_data = false;
    // Whether the file holds L_Sigma^-1 Basis, which the mean model variance reads. False for a file without the
    // variance data or without solved mean model weights, and for one of format 1.0 or saved again from one. It says
    // what the file holds: GpPosterior::has_mean_model_var_data() is true with none solved, which leaves that variance
    // zero.
    bool has_mean_model_var_data = false;

    // The model's size, so the cost of a refit is readable without loading the arrays.
    int n_train = 0;
    int n_dim = 0;      // a query point's dimension
    int n_feature = 0;  // rows the kernel evaluates on, as GpPosterior::n_feature
    // Whether the model is gradient-enhanced. A file of a minor version before 1.2 has no such slot and reads as false.
    bool has_f_grad = false;
    // The points and the inputs with derivatives, as counted by KernMatRowLayout: both 0 for a gradient-free model, and
    // n_train and n_dim from a gradient-enhanced file of format 1.2.
    int n_train_w_der = 0;
    int n_der = 0;
    // Whether the file lists the points or the inputs with derivatives, as TrainingData does, because they are not the
    // first ones. Both are false in a file of a minor version before 1.4.
    bool has_idx_train_w_der_vec = false;
    bool has_idx_dim_w_der_vec = false;

    // The writing GpFlash release, for diagnostics only: never compared on load.
    int version_major = 0;
    int version_minor = 0;
    int version_patch = 0;
    // Seconds since the Unix epoch. In the file because a filesystem timestamp does not survive a copy.
    arma::u64 saved_unix_time_s = 0;
    // The hash of everything else the file holds (calc_content_hash), checked on load. It catches damage and edits,
    // not a deliberate forgery. 0 in a file before format 1.2, which then loads unchecked.
    arma::u64 content_hash = 0;

    // The fitted signal variance, which the load path reads from here rather than recomputing.
    double hp_sig2_k = 0.0;

    // The terms of a sum of products of kernels, held in post_model_info.kernel_spec; 0 for one kernel, as in a file
    // of a minor version before 1.4.
    int n_kern_term = 0;

    // The mean model's constant column; its degrees are stored with the arrays.
    bool has_mean_model_constant = true;
    // The mean model's products of powers, and whether its weights were given rather than solved. Both are 0 in a file
    // of a minor version before 1.4.
    int n_mean_model_term = 0;
    bool has_fixed_mean_model_weights = false;

    SymmetryKind symmetry_kind = SymmetryKind::None;  // the mirror itself is stored with the arrays

    std::string note;  // whatever the writer passed to save_precompute; empty when none

    // The rows of the saved model's Sigma: how many, not which points and inputs they are of, which the arrays hold.
    KernMatRowLayout kern_mat_row_layout() const {
        return gpflash::detail::make_kern_mat_row_layout(n_train, n_dim, n_train_w_der, n_der);
    }
};

inline void check_cache_info(const CacheInfo& cache_info, const char* caller) {
    check_posterior_model_info(cache_info.post_model_info, caller);

    gpflash::detail::check_positive_count(cache_info.format_version, "CacheInfo::format_version", caller);
    gpflash::detail::check_non_negative_count(
            cache_info.format_minor_version, "CacheInfo::format_minor_version", caller);
    gpflash::detail::check_positive_count(cache_info.n_train, "CacheInfo::n_train", caller);
    gpflash::detail::check_non_negative_count(cache_info.n_mean_model_term, "CacheInfo::n_mean_model_term", caller);
    if (cache_info.n_kern_term != detail::calc_n_stored_kern_term(cache_info.post_model_info.kernel_spec))
        throw ErrorInvalidInput(
                gpflash::detail::error_prefix(caller, "CacheInfo::n_kern_term") + " is "
                + std::to_string(cache_info.n_kern_term) + ", but PosteriorModelInfo::kernel_spec holds "
                + std::to_string(detail::calc_n_stored_kern_term(cache_info.post_model_info.kernel_spec)) + ".");
    if (cache_info.has_mean_model_var_data && !cache_info.has_variance_data)
        throw ErrorInvalidInput(
                gpflash::detail::error_prefix(caller, "CacheInfo::has_mean_model_var_data")
                + " is set on a file without the variance data, which the mean model variance needs.");
    // The flag and the vector agree, and the vector has one variance per training point.
    if (cache_info.has_sig2_f_val_vec != !cache_info.post_model_info.sig2_f_val_vec.is_empty())
        throw ErrorInvalidInput(
                gpflash::detail::error_prefix(caller, "CacheInfo::has_sig2_f_val_vec")
                + " disagrees with whether PosteriorModelInfo::sig2_f_val_vec is set.");
    if (cache_info.has_sig2_f_val_vec)
        gpflash::detail::check_vec_len(
                cache_info.post_model_info.sig2_f_val_vec,
                static_cast<arma::uword>(cache_info.n_train),
                "PosteriorModelInfo::sig2_f_val_vec",
                caller);
    gpflash::detail::check_positive_count(cache_info.n_dim, "CacheInfo::n_dim", caller);
    if (!cache_info.has_f_grad) {
        const auto refuse_without_f_grad = [caller](const bool is_set, const char* field_name) {
            if (is_set)
                throw ErrorInvalidInput(
                        gpflash::detail::error_prefix(caller, field_name)
                        + " is set, but CacheInfo::has_f_grad says the model has no gradient data.");
        };
        refuse_without_f_grad(cache_info.post_model_info.sig2_f_grad != 0.0, "PosteriorModelInfo::sig2_f_grad");
        refuse_without_f_grad(
                cache_info.post_model_info.is_sig2_f_grad_estimated, "PosteriorModelInfo::is_sig2_f_grad_estimated");
        refuse_without_f_grad(cache_info.has_sig2_f_grad_vec, "CacheInfo::has_sig2_f_grad_vec");
        refuse_without_f_grad(cache_info.n_train_w_der != 0, "CacheInfo::n_train_w_der");
        refuse_without_f_grad(cache_info.n_der != 0, "CacheInfo::n_der");
        refuse_without_f_grad(cache_info.has_idx_train_w_der_vec, "CacheInfo::has_idx_train_w_der_vec");
        refuse_without_f_grad(cache_info.has_idx_dim_w_der_vec, "CacheInfo::has_idx_dim_w_der_vec");
    } else {
        const auto check_count_w_der = [caller](const int count, const int count_max, const char* field_name) {
            if (count < 1 || count > count_max)
                throw ErrorInvalidInput(
                        gpflash::detail::error_prefix(caller, field_name) + " is " + std::to_string(count)
                        + "; expected 1 to " + std::to_string(count_max) + ".");
        };
        check_count_w_der(cache_info.n_train_w_der, cache_info.n_train, "CacheInfo::n_train_w_der");
        check_count_w_der(cache_info.n_der, cache_info.n_dim, "CacheInfo::n_der");
    }
    // The derivatives' flag and vector agree too, and the vector has one variance per input with derivatives.
    if (cache_info.has_sig2_f_grad_vec != !cache_info.post_model_info.sig2_f_grad_vec.is_empty())
        throw ErrorInvalidInput(
                gpflash::detail::error_prefix(caller, "CacheInfo::has_sig2_f_grad_vec")
                + " disagrees with whether PosteriorModelInfo::sig2_f_grad_vec is set.");
    if (cache_info.has_sig2_f_grad_vec) {
        gpflash::detail::check_vec_len(
                cache_info.post_model_info.sig2_f_grad_vec,
                static_cast<arma::uword>(cache_info.n_der),
                "PosteriorModelInfo::sig2_f_grad_vec",
                caller);
        if (cache_info.post_model_info.is_sig2_f_grad_estimated)
            throw ErrorInvalidInput(
                    gpflash::detail::error_prefix(caller, "PosteriorModelInfo::is_sig2_f_grad_estimated")
                    + " is set, but the noise variances were given per input, in sig2_f_grad_vec.");
    }
    if (cache_info.has_sig2_f_val_vec && cache_info.post_model_info.is_sig2_f_val_estimated)
        throw ErrorInvalidInput(
                gpflash::detail::error_prefix(caller, "PosteriorModelInfo::is_sig2_f_val_estimated")
                + " is set, but the noise variances were given per point, in sig2_f_val_vec.");
    gpflash::detail::check_positive_count(cache_info.n_feature, "CacheInfo::n_feature", caller);

    // Recorded for diagnostics, so any released triple is admissible.
    gpflash::detail::check_non_negative_count(cache_info.version_major, "CacheInfo::version_major", caller);
    gpflash::detail::check_non_negative_count(cache_info.version_minor, "CacheInfo::version_minor", caller);
    gpflash::detail::check_non_negative_count(cache_info.version_patch, "CacheInfo::version_patch", caller);

    gpflash::detail::check_finite_positive_val(
            cache_info.hp_sig2_k, "CacheInfo::hp_sig2_k", caller, "A negative one means it was never set.");
    gpflash::detail::check_enum_val(cache_info.symmetry_kind, "SymmetryKind", "CacheInfo::symmetry_kind", caller);
}

// The kind a file records for symmetry_spec.
inline SymmetryKind to_symmetry_kind(const SymmetrySpec& symmetry_spec) {
    if (!symmetry_spec.is_on()) {
        return SymmetryKind::None;
    } else if (symmetry_spec.is_even_symmetry) {
        return SymmetryKind::Even;
    } else {
        return SymmetryKind::Odd;
    }
}

namespace detail {
// "YYYY-MM-DD HH:MM:SS UTC", or "unknown" for 0, the unset value, and for a time gmtime cannot convert.
inline std::string to_utc_time_string(const arma::u64 unix_time_s) {
    if (unix_time_s == 0) return "unknown";

    const std::time_t time_s = static_cast<std::time_t>(unix_time_s);
    std::tm utc_tm{};
#if GPFLASH_HAVE_GMTIME_S
    const bool is_converted = ::gmtime_s(&utc_tm, &time_s) == 0;
#else
    const bool is_converted = ::gmtime_r(&time_s, &utc_tm) != nullptr;
#endif
    if (!is_converted) return "unknown";

    char utc_time_str[32];  // the format's 23 characters, with room for a longer year
    const std::size_t n_char = std::strftime(utc_time_str, sizeof(utc_time_str), "%Y-%m-%d %H:%M:%S UTC", &utc_tm);
    if (n_char == 0) return "unknown";

    return utc_time_str;
}

// The summary's word for a stored kind.
inline const char* to_symmetry_name(const SymmetryKind symmetry_kind) {
    switch (symmetry_kind) {
        case SymmetryKind::None:
            return "none";
        case SymmetryKind::Even:
            return "even";
        case SymmetryKind::Odd:
            return "odd";
        case SymmetryKind::End:
            break;
    }
    // Only End, or a value cast in from outside the enum, which check_cache_info rejects first.
    throw ErrorInvalidInput("to_symmetry_name: unknown SymmetryKind.");
}

// The gradient data line of a summary: which derivatives, where some are missing, and their noise. The noise is printed
// here, beside what says whether it means anything, rather than in PosteriorModelInfo's block, which cannot tell a
// noise-free gradient-enhanced model from a gradient-free one.
inline std::string to_f_grad_summary_string(const CacheInfo& cache_info) {
    using gpflash::detail::to_formatted_string;
    if (!cache_info.has_f_grad) return "no";
    const PosteriorModelInfo& post_model_info = cache_info.post_model_info;
    std::string count_str = "yes";
    if (!cache_info.kern_mat_row_layout().has_every_der())
        count_str = to_formatted_string(
                "%d of %d inputs at %d of %d points",
                cache_info.n_der,
                cache_info.n_dim,
                cache_info.n_train_w_der,
                cache_info.n_train);
    if (post_model_info.sig2_f_grad_vec.is_empty())
        return count_str + to_formatted_string(", noise variance %.6g", post_model_info.sig2_f_grad);
    return count_str
            + to_formatted_string(
                    ", noise variance per input, %.6g to %.6g",
                    post_model_info.sig2_f_grad_vec.min(),
                    post_model_info.sig2_f_grad_vec.max());
}
}  // namespace detail

// A human-readable overview of a cache file's scalars.
inline std::string to_summary_string(const CacheInfo& cache_info, const std::string& label = "") {
    const std::string utc_time_str = detail::to_utc_time_string(cache_info.saved_unix_time_s);
    const std::string f_grad_str = detail::to_f_grad_summary_string(cache_info);
    const std::string body_str = gpflash::detail::to_formatted_string(
            "  cache format        %d.%d\n"
            "  training points     %d\n"
            "  input dimension     %d\n"
            "  feature dimension   %d\n"
            "  gradient data       %s\n"
            "  variance data       %s\n"
            "  mean model var data %s\n"
            "  mean model constant %s\n"
            "  mean model products %d\n"
            "  mean model weights  %s\n"
            "  symmetry            %s\n"
            "  signal variance     %.6g\n"
            "  written by GpFlash  %d.%d.%d\n"
            "  written at          %s\n"
            "  note                %s\n",
            cache_info.format_version,
            cache_info.format_minor_version,
            cache_info.n_train,
            cache_info.n_dim,
            cache_info.n_feature,
            f_grad_str.c_str(),
            cache_info.has_variance_data ? "yes (mean, variance, both gradients)" : "no (mean and its gradient only)",
            cache_info.has_mean_model_var_data ? "yes" : "no",
            cache_info.has_mean_model_constant ? "yes" : "no",
            cache_info.n_mean_model_term,
            cache_info.has_fixed_mean_model_weights ? "given" : "solved",
            detail::to_symmetry_name(cache_info.symmetry_kind),
            cache_info.hp_sig2_k,
            cache_info.version_major,
            cache_info.version_minor,
            cache_info.version_patch,
            utc_time_str.c_str(),
            cache_info.note.empty() ? "(none)" : cache_info.note.c_str());

    // post_model_info prints its own block, so a field added there needs no change here.
    const std::string summary_str = "GpFlash cache" + (label.empty() ? std::string() : ": " + label) + "\n"
            + to_summary_string(cache_info.post_model_info) + body_str;

    return summary_str;
}

inline void print_cache_info(const CacheInfo& cache_info, const std::string& label = "") {
    std::fputs(to_summary_string(cache_info, label).c_str(), stdout);
}

}  // namespace cache
}  // namespace gpflash
