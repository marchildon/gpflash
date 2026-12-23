/**
 * PosteriorModelInfo.hpp -- the model a posterior was fitted to, and what that fit scored, so a saved file can say
 * what produced its arrays. A mean or variance query reads none of it; the joint posterior reads cond_max, a load reads
 * the noise record and the reserve, and conditioning reads kmat_eta and the noise variances.
 *
 * CacheInfo holds one of these beside the file's other header scalars.
 */
#pragma once

#include <armadillo>
#include <string>

#include "gpflash/core/Errors.hpp"             // the field checks check_posterior_model_info composes
#include "gpflash/core/StringFormat.hpp"       // to_formatted_string
#include "gpflash/inputs/EigMaxUbMethod.hpp"   // EigMaxUbMethod, to_eig_max_ub_method_name
#include "gpflash/kernels/KernelDispatch.hpp"  // kernel::KernelId, to_kernel_name

namespace gpflash {
namespace cache {

struct PosteriorModelInfo {
    // The kernel the model was built with.
    kernel::KernelId kernel_id = kernel::KernelId::End;  // no "unset" value exists, so End marks one here

    // Which inputs it was fitted to. Compared on a verified load, so a file from other inputs is refused rather than
    // served.
    arma::u64 input_hash = 0;

    // The marginal log likelihood at these hyperparameters. Ranks several fits, and only where input_hash matches.
    double mll = 0.0;
    // The nuggets the posterior was built with, as MllResult reports them. Both read as 0 from a file of format 1.0,
    // which did not record them, and from a file saved again from one.
    double kmat_eta = 0.0;        // the kernel nugget, on K's diagonal in Sigma
    double mean_model_eta = 0.0;  // the mean model nugget, on its Gram matrix's diagonal; 0 with one weight or none

    // How the fit was configured.
    // The resolved noise variance, whichever sign rule supplied it: 0 where the build was given sig2_f_val_vec. Once
    // conditioning on observations of another noise fills sig2_f_val_vec, this keeps the build's value, which
    // sig2_f_val_vec then supersedes.
    double sig2_f_val = 0.0;
    arma::vec sig2_f_val_vec;  // (n_train) the per-point noise variances where those were given; empty otherwise
    // The resolved noise variance on the gradients of the target function: 0 without them, or where the build was given
    // sig2_f_grad_vec.
    double sig2_f_grad = 0.0;
    arma::vec sig2_f_grad_vec;  // (n_dim_w_der) the noise variances per input where those were given; empty otherwise
    // Whether the fit estimated sig2_f_val or sig2_f_grad, which the data asks for by a negative value, rather than
    // being given it. Both read as false from a file before format 1.2.
    bool is_sig2_f_val_estimated = false;
    bool is_sig2_f_grad_estimated = false;
    double cond_max = 0.0;                                              // the conditioning limit that sized the nugget
    EigMaxUbMethod kmat_eig_max_ub_method = EigMaxUbMethod::End;        // the bound it was sized from; End marks unset
    EigMaxUbMethod mean_model_eig_max_ub_method = EigMaxUbMethod::End;  // the mean model nugget's; End marks unset
    // The observations its kernel nugget leaves room for (PosteriorBuildOptions); 0 from a file of format 1.0.
    int n_post_cond_obs_max = 0;
};

// The ranges the header requires of these fields. check_cache_info delegates here, so a value this rejects is one
// no file can carry, on the way in or out.
inline void check_posterior_model_info(const PosteriorModelInfo& post_model_info, const char* caller) {
    // End, the unset value, and any integer a file's slot holds that names no kernel.
    gpflash::detail::check_enum_val(post_model_info.kernel_id, "KernelId", "PosteriorModelInfo::kernel_id", caller);

    // Fits are ranked on this, so it must be a real number.
    gpflash::detail::check_finite_val(post_model_info.mll, "PosteriorModelInfo::mll", caller);
    gpflash::detail::check_finite_non_negative_val(post_model_info.kmat_eta, "PosteriorModelInfo::kmat_eta", caller);
    gpflash::detail::check_finite_non_negative_val(
            post_model_info.mean_model_eta, "PosteriorModelInfo::mean_model_eta", caller);
    // Zero is the noise-free case, so non-negative rather than positive.
    gpflash::detail::check_finite_non_negative_val(
            post_model_info.sig2_f_val, "PosteriorModelInfo::sig2_f_val", caller);
    gpflash::detail::check_all_non_negative_vals(
            post_model_info.sig2_f_val_vec, "PosteriorModelInfo::sig2_f_val_vec", caller);
    gpflash::detail::check_finite_non_negative_val(
            post_model_info.sig2_f_grad, "PosteriorModelInfo::sig2_f_grad", caller);
    gpflash::detail::check_all_non_negative_vals(
            post_model_info.sig2_f_grad_vec, "PosteriorModelInfo::sig2_f_grad_vec", caller);
    gpflash::detail::check_finite_above_val(post_model_info.cond_max, 1.0, "PosteriorModelInfo::cond_max", caller);
    gpflash::detail::check_non_negative_count(
            post_model_info.n_post_cond_obs_max, "PosteriorModelInfo::n_post_cond_obs_max", caller);
    gpflash::detail::check_enum_val(
            post_model_info.kmat_eig_max_ub_method,
            "EigMaxUbMethod",
            "PosteriorModelInfo::kmat_eig_max_ub_method",
            caller);
    gpflash::detail::check_enum_val(
            post_model_info.mean_model_eig_max_ub_method,
            "EigMaxUbMethod",
            "PosteriorModelInfo::mean_model_eig_max_ub_method",
            caller);
}

// The noise variance line of a summary: the one noise variance, or the range of the per-point ones.
inline std::string to_noise_var_summary_string(const PosteriorModelInfo& post_model_info) {
    if (post_model_info.sig2_f_val_vec.is_empty())
        return gpflash::detail::to_formatted_string("%.6g", post_model_info.sig2_f_val);
    return gpflash::detail::to_formatted_string(
            "per point, %.6g to %.6g", post_model_info.sig2_f_val_vec.min(), post_model_info.sig2_f_val_vec.max());
}

// The model block of a cache summary.
inline std::string to_summary_string(const PosteriorModelInfo& post_model_info) {
    return gpflash::detail::to_formatted_string(
            "  kernel             %s\n"
            "  marginal log lik   %.6g\n"
            "  noise variance     %s\n"
            "  conditioning limit %.6g\n"
            "  eig_max bound      %s\n"
            "  kernel nugget      %.6g\n"
            "  reserved obs       %d\n"
            "  mean model bound   %s\n"
            "  mean model nugget  %.6g\n"
            "  input hash         0x%016llx\n",
            kernel::to_kernel_name(post_model_info.kernel_id),
            post_model_info.mll,
            to_noise_var_summary_string(post_model_info).c_str(),
            post_model_info.cond_max,
            to_eig_max_ub_method_name(post_model_info.kmat_eig_max_ub_method),
            post_model_info.kmat_eta,
            post_model_info.n_post_cond_obs_max,
            to_eig_max_ub_method_name(post_model_info.mean_model_eig_max_ub_method),
            post_model_info.mean_model_eta,
            static_cast<unsigned long long>(post_model_info.input_hash));
}

}  // namespace cache
}  // namespace gpflash
