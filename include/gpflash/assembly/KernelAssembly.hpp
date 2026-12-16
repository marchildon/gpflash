/**
 * KernelAssembly.hpp -- K_corr and the conditioning data measured on it, from one call.
 *
 * build_eta_terms preconditions K -> K_corr in place, so the matrix and the terms measured on it only exist
 * together: hence one struct rather than two calls. X_train is an input, not a product, so it stays with the
 * caller. The matrix comes back in Buffer_mat, named for the reuse every later stage makes of that memory.
 *
 * K_corr is preconditioning/ConditionedCholesky.hpp's M_precon with M = K, or M = K + V / hp_sig2_k where the noise is
 * preconditioned too (calc_kern_diag_noise_vec), and a _corr suffix marks those coordinates, so Sigma_corr is Sigma's
 * counterpart. eta bounds kappa(K_corr + eta I), which kappa(Sigma) can exceed by up to a factor of kappa(P)^2.
 */
#pragma once

#include <armadillo>

#include "gpflash/assembly/KernelMatrix.hpp"                // the fills of K
#include "gpflash/assembly/SigmaMatrix.hpp"                 // calc_kern_diag_noise_vec
#include "gpflash/assembly/SymmetryMatrix.hpp"              // fill_symmetry_kmat_lower_tri, calc_packed_lower_n_elem
#include "gpflash/core/Errors.hpp"                          // the field checks below compose
#include "gpflash/core/Platform.hpp"                        // GPFLASH_CHECK
#include "gpflash/inputs/EigMaxUbMethod.hpp"                // EigMaxUbMethod
#include "gpflash/inputs/HpVal.hpp"                         // calc_hp_kern_extra_ptr
#include "gpflash/inputs/SymmetrySpec.hpp"                  // SymmetrySpec
#include "gpflash/inputs/TrainingData.hpp"                  // calc_n_row
#include "gpflash/kernels/KernelBase.hpp"                   // the kernel contract
#include "gpflash/linear_algebra/InnerProducts.hpp"         // fill_inner_prod_self_lower_tri
#include "gpflash/preconditioning/ConditionedCholesky.hpp"  // build_eta_terms
#include "gpflash/preconditioning/EtaTerms.hpp"             // EtaTerms

namespace gpflash {
namespace detail {

// Everything assembly produces, returned by value rather than through out-params.
struct KernelAssembly {
    // The points, and whether the model is gradient-enhanced, which gives each point n_dim + 1 rows of the buffer.
    int n_train = 0;
    int n_dim = 0;
    bool has_f_grad = false;

    // The one n_row by n_row buffer: K_corr on return, then overwritten in place by the later stages, which
    // differ by path. No _lower suffix: both triangles are live. Those stages write below the diagonal, while the
    // strict upper holds the kernel's c^(rdot) when the MLL gradient follows, so lower-triangle work must leave it
    // intact.
    arma::mat Buffer_mat;
    EtaTerms kmat_eta_terms;
    // The unscaled feature points, which only the MLL gradient reads, to differentiate the map. Empty where
    // the kernel runs no map, and where eval_grad was false.
    arma::mat Y_nfeature_ntrain_mat;

    // The scaled points K was built from and their per-point squared norms; the posterior stores both.
    arma::mat Ydot_nfeature_ntrain_mat;
    arma::vec ydot_train_sq_norm_vec;

    // The mirrored term's c^(rdot), packed over the lower triangle with the diagonal, the base term's having
    // taken the buffer's strict upper. Empty without symmetry, or without an MLL gradient to read it.
    arma::vec kern_common_rdot_mirror_packed_vec;
};

// Postcondition. Buffer_mat's contents are not scanned: without the MLL gradient its strict upper is never written.
inline void check_kernel_assembly(const KernelAssembly& kern_assembly, const char* caller) {
    check_mat_not_empty(kern_assembly.Buffer_mat, "KernelAssembly::Buffer_mat", caller);
    check_mat_is_square(kern_assembly.Buffer_mat, "KernelAssembly::Buffer_mat", caller);
    check_positive_count(kern_assembly.n_train, "KernelAssembly::n_train", caller);
    check_positive_count(kern_assembly.n_dim, "KernelAssembly::n_dim", caller);
    check_mat_n_rows(
            kern_assembly.Buffer_mat,
            static_cast<arma::uword>(calc_n_row(kern_assembly.n_train, kern_assembly.n_dim, kern_assembly.has_f_grad)),
            "KernelAssembly::Buffer_mat",
            caller,
            "One row per point, or n_dim + 1 in a gradient-enhanced model.");

    // The arrays below hold one entry per training point, not per row.
    const arma::uword n_train = static_cast<arma::uword>(kern_assembly.n_train);

    // One column per training point, or the MLL gradient's map derivative reads past the points it was built from.
    // Y is empty where the kernel runs no map, or where no MLL gradient follows.
    if (!kern_assembly.Y_nfeature_ntrain_mat.is_empty())
        check_mat_n_cols(kern_assembly.Y_nfeature_ntrain_mat, n_train, "KernelAssembly::Y_nfeature_ntrain_mat", caller);
    check_mat_not_empty(kern_assembly.Ydot_nfeature_ntrain_mat, "KernelAssembly::Ydot_nfeature_ntrain_mat", caller);
    check_mat_n_cols(
            kern_assembly.Ydot_nfeature_ntrain_mat, n_train, "KernelAssembly::Ydot_nfeature_ntrain_mat", caller);

    // One norm per training point.
    check_vec_len(kern_assembly.ydot_train_sq_norm_vec, n_train, "KernelAssembly::ydot_train_sq_norm_vec", caller);

    // Empty without symmetry, or without an MLL gradient to read it; present, it spans the lower triangle exactly.
    if (!kern_assembly.kern_common_rdot_mirror_packed_vec.is_empty())
        check_vec_len(
                kern_assembly.kern_common_rdot_mirror_packed_vec,
                static_cast<arma::uword>(calc_packed_lower_n_elem(static_cast<int>(n_train))),
                "KernelAssembly::kern_common_rdot_mirror_packed_vec",
                caller);
    check_all_finite_vals(
            kern_assembly.kern_common_rdot_mirror_packed_vec,
            "KernelAssembly::kern_common_rdot_mirror_packed_vec",
            caller);

    check_eta_terms(kern_assembly.kmat_eta_terms, caller);
}

// Whether K has a unit diagonal: a symmetry sum varies it whatever the base kernel's own diagonal is, and so do
// gradient rows, at f_grad_diag_scale gamma_d^2.
inline bool is_model_kern_diag_unity(
        const kernel::KernelBase& kern_fun, const SymmetrySpec& symmetry_spec, const bool has_f_grad) {
    return kern_fun.is_kern_diag_unity() && !symmetry_spec.is_on() && !has_f_grad;
}

// calc_kern_diag_noise_vec under this model's diagonal rule (is_model_kern_diag_unity). A posterior keeps its build's
// decision for the rows conditioning adds (PosteriorPrecompute::has_noise_in_K_corr).
inline arma::vec calc_model_kern_diag_noise_vec(
        const kernel::KernelBase& kern_fun,
        const SymmetrySpec& symmetry_spec,
        const bool has_f_grad,
        const arma::vec& noise_var_vec,
        const double hp_sig2_k) {
    return calc_kern_diag_noise_vec(
            noise_var_vec, hp_sig2_k, is_model_kern_diag_unity(kern_fun, symmetry_spec, has_f_grad));
}

// Builds K_corr, K plus any kern_diag_noise_vec on its diagonal and scaled to a unit diagonal where needed, and the
// nugget's terms on it. has_f_grad adds each point's gradient rows, so K_corr is (n_row, n_row). eval_grad keeps what
// only the MLL gradient reads. n_post_cond_obs_max widens the nugget's bound by that many rows; a fit passes 0.
// buffer_ptr, if set, holds at least n_row^2 doubles that Buffer_mat uses instead of allocating: a posterior's reserved
// factor buffer, or the buffer a fit's evaluations share.
inline KernelAssembly build_kern_assembly(
        const kernel::KernelBase& kern_fun,
        const arma::mat& X_ndim_ntrain_mat,
        const arma::vec& x_center_vec,
        const arma::vec& hp_gamma_vec,
        const arma::vec& hp_kern_extra_vec,
        const SymmetrySpec& symmetry_spec,
        const double cond_max,
        const EigMaxUbMethod kmat_eig_max_ub_method,
        const int n_post_cond_obs_max,
        const bool has_f_grad,
        const bool eval_grad,
        const arma::vec& kern_diag_noise_vec,
        double* const buffer_ptr = nullptr) {
    KernelAssembly kern_assembly;
    kern_assembly.n_train = static_cast<int>(X_ndim_ntrain_mat.n_cols);
    kern_assembly.n_dim = static_cast<int>(X_ndim_ntrain_mat.n_rows);
    kern_assembly.has_f_grad = has_f_grad;
    const arma::uword n_row =
            static_cast<arma::uword>(calc_n_row(kern_assembly.n_train, kern_assembly.n_dim, has_f_grad));
    // Strict, so no fill below can reallocate it away from the caller's memory. Current Armadillo moves the view
    // itself; an older release may copy it here, so Buffer_mat is then a buffer of its own and a caller relying on the
    // view (build_posterior_precompute) checks for that.
    if (buffer_ptr != nullptr)
        kern_assembly.Buffer_mat = arma::mat(buffer_ptr, n_row, n_row, /*copy_aux_mem=*/false, /*strict=*/true);

    // Same center and hyperparameters to both calls, so Ydot is the scaled form of this Y.
    if (eval_grad)
        kern_assembly.Y_nfeature_ntrain_mat =
                kern_fun.calc_feature_points_mat(X_ndim_ntrain_mat, x_center_vec, hp_gamma_vec, hp_kern_extra_vec);
    kern_assembly.Ydot_nfeature_ntrain_mat =
            kern_fun.calc_scaled_feature_points_mat(X_ndim_ntrain_mat, x_center_vec, hp_gamma_vec, hp_kern_extra_vec);

    const double* hp_kern_extra_ptr = calc_hp_kern_extra_ptr(hp_kern_extra_vec);
    if (symmetry_spec.is_on()) {
        fill_symmetry_kmat_lower_tri(
                kern_fun,
                kern_assembly.Ydot_nfeature_ntrain_mat,
                symmetry_spec,
                hp_kern_extra_ptr,
                kern_assembly.ydot_train_sq_norm_vec,
                eval_grad ? &kern_assembly.kern_common_rdot_mirror_packed_vec : nullptr,
                kern_assembly.Buffer_mat);
    } else if (has_f_grad) {
        // The fill takes differences and forms no norms, and the assembly's check requires them.
        kern_assembly.ydot_train_sq_norm_vec = arma::sum(arma::square(kern_assembly.Ydot_nfeature_ntrain_mat), 0).t();
        kern_assembly.Buffer_mat.set_size(n_row, n_row);
        fill_kmat_with_f_grad_lower_tri(
                kern_fun,
                kern_assembly.Ydot_nfeature_ntrain_mat,
                hp_gamma_vec,
                hp_kern_extra_ptr,
                /*store_hp_grad_factors=*/eval_grad,
                kern_assembly.Buffer_mat);
    } else {
        // The norms are copied off the Gram diagonal before K's own diagonal replaces it, so a later query's k_*
        // reads the norms K was built from.
        fill_inner_prod_self_lower_tri(kern_assembly.Ydot_nfeature_ntrain_mat, kern_assembly.Buffer_mat);
        kern_assembly.ydot_train_sq_norm_vec = kern_assembly.Buffer_mat.diag();
        calc_gram_to_kmat_inplace(
                kern_fun,
                kern_assembly.Buffer_mat,
                kern_assembly.ydot_train_sq_norm_vec,
                hp_kern_extra_ptr,
                /*store_hp_grad_factors=*/eval_grad);
    }

    // Adds any noise to K's diagonal, then preconditions the buffer to K_corr in place, the state it is returned in.
    // A unit diagonal skips the scaling; test_gpflash_kernel_contract and build_eta_terms check that claim.
    const bool has_noise_in_K_corr = !kern_diag_noise_vec.is_empty();
    if (has_noise_in_K_corr) kern_assembly.Buffer_mat.diag() += kern_diag_noise_vec;

    const bool is_kern_diag_unity =
            is_model_kern_diag_unity(kern_fun, symmetry_spec, has_f_grad) && !has_noise_in_K_corr;
    kern_assembly.kmat_eta_terms = build_eta_terms(
            is_kern_diag_unity,
            kern_assembly.Buffer_mat,
            cond_max,
            kmat_eig_max_ub_method,
            /*eig_max_ub_margin=*/static_cast<double>(n_post_cond_obs_max),  // one row per observation
            /*want_active_row=*/eval_grad);

    GPFLASH_CHECK(check_kernel_assembly(kern_assembly, "build_kern_assembly"));
    return kern_assembly;
}

}  // namespace detail
}  // namespace gpflash
