/**
 * EvalMllGrad.hpp -- d(MLL)/d(alpha), assembled from the matrix-gradient terms. Alpha is any one
 * hyperparameter the kernel exposes -- a length scale gamma_l, or one of its extras -- since every term below
 * takes the same form whichever it is. It is the same alpha as KernelMatrixGrad.hpp's h^(alpha,l).
 *
 *   d(MLL)/d(alpha)   = <Psi, d(Sigma)/d(alpha)>
 *   d(Sigma)/d(alpha) = sigma_k^2 [d(K)/d(alpha) + d(eta)/d(alpha) W + eta d(W)/d(alpha)]
 *
 * Where K_corr holds the noise, W also holds V / sigma_k^2, which alpha does not move (MllFactorization.hpp).
 *
 * KernelMatrixGrad.hpp supplies d(K)/d(alpha) and d(W)/d(alpha), KmatNuggetGrad.hpp supplies
 * d(eta)/d(alpha), and SigmaGrad.hpp supplies Psi and the two variance derivatives. This file combines them.
 */
#pragma once

#include <armadillo>

#include "gpflash/assembly/KernHpGrad.hpp"           // KernHpGrad
#include "gpflash/assembly/KernTermHpGrad.hpp"       // KernTermHpGrad
#include "gpflash/assembly/KernelMatrixGrad.hpp"     // calc_kern_term_hp_grad, calc_kern_diag_hp_grad_vec
#include "gpflash/assembly/KmatNuggetGrad.hpp"       // calc_eta_term_hp_grad
#include "gpflash/assembly/SigmaGrad.hpp"            // Psi and variance gradients
#include "gpflash/assembly/SumKernelMatrixGrad.hpp"  // calc_sum_kern_hp_grad
#include "gpflash/assembly/SymmetryMatrix.hpp"       // calc_symmetry_kern_diag_hp_grad_mat
#include "gpflash/inputs/SymmetrySpec.hpp"           // SymmetrySpec
#include "gpflash/kernels/HpGradInputs.hpp"          // kernel::HpGradInputs
#include "gpflash/kernels/KernelBase.hpp"            // kernel::KernelBase
#include "gpflash/preconditioning/EtaTerms.hpp"      // EtaTerms
#include "gpflash/training/MllHpGrad.hpp"            // MllHpGrad

namespace gpflash {
namespace detail {

// Sigma_inv_mat_lower is read only: Psi's Sigma^-1 (SigmaGrad.hpp) is in its lower triangle and diagonal, c^(rdot) in
// its strict upper. psi_diag_vec is diag(Psi).
inline void fill_mll_hp_kern_grad(
        const kernel::KernelBase& kern_fun,
        const kernel::HpGradInputs& hp_grad_inputs,
        const arma::vec& lin_sol_sigma_residual_vec,
        const arma::mat& Sigma_inv_mat_lower,
        const EtaTerms& kmat_eta_terms,
        const arma::vec& psi_diag_vec,
        const double trace_psi_w,
        const double hp_sig2_k,
        const SymmetrySpec& symmetry_spec,
        const arma::vec& kern_common_mirror_packed_vec,
        MllHpGrad& mll_hp_grad_out) {
    const int n_dim = static_cast<int>(hp_grad_inputs.hp_gamma_vec.n_elem);

    // Term 1: d(K)/d(alpha), plus each term's active row of factors for d(eta)/d(alpha).
    KernTermHpGrad kern_term_hp_grad;
    if (hp_grad_inputs.kern_mat_row_layout.has_f_grad()) {
        kern_term_hp_grad = calc_kern_term_hp_grad_with_f_grad(
                kern_fun,
                hp_grad_inputs,
                lin_sol_sigma_residual_vec,
                Sigma_inv_mat_lower,
                kmat_eta_terms.idx_M_precon_max_abs_row_sum,
                symmetry_spec,
                kern_common_mirror_packed_vec);
    } else {
        kern_term_hp_grad = calc_kern_term_hp_grad(
                kern_fun,
                hp_grad_inputs,
                lin_sol_sigma_residual_vec,
                Sigma_inv_mat_lower,
                kmat_eta_terms.idx_M_precon_max_abs_row_sum,
                symmetry_spec,
                kern_common_mirror_packed_vec);
    }
    mll_hp_grad_out.d_mll_d_hp_gamma_vec = kern_term_hp_grad.kern_hp_grad.d_mll_d_hp_gamma_vec;
    mll_hp_grad_out.d_mll_d_hp_kern_extra_vec = kern_term_hp_grad.kern_hp_grad.d_mll_d_hp_kern_extra_vec;

    // Terms 2, 3 and 4 all read d(W)/d(alpha) = d(diag K)/d(alpha). Where W = I these two stay empty, which is how
    // Terms 3 and 4 below come out zero.
    arma::mat d_kern_diag_d_hp_gamma_nrow_ndim_mat;
    arma::mat d_kern_diag_d_hp_kern_extra_nrow_nextra_mat;
    // Whether the matrix needed preconditioning, which a symmetry sum or noise in K_corr forces whatever the base
    // kernel's own diagonal is. Read off the scales assembly produced rather than asked of the kernel.
    if (!kmat_eta_terms.precon_scales.is_identity()) {
        // A symmetry model's varying diagonal is the mirrored term's, which the kernel cannot report: it is
        // built from the mirrored factor assembly packed away.
        if (symmetry_spec.is_on()) {
            arma::mat d_kern_diag_d_hp_nrow_nhp_mat;
            if (hp_grad_inputs.kern_mat_row_layout.has_f_grad())
                d_kern_diag_d_hp_nrow_nhp_mat = calc_symmetry_kern_diag_hp_grad_with_f_grad_mat(
                        kern_fun, hp_grad_inputs, symmetry_spec, kern_common_mirror_packed_vec);
            else
                d_kern_diag_d_hp_nrow_nhp_mat = calc_symmetry_kern_diag_hp_grad_mat(
                        kern_fun, hp_grad_inputs, symmetry_spec, kern_common_mirror_packed_vec);
            d_kern_diag_d_hp_gamma_nrow_ndim_mat = d_kern_diag_d_hp_nrow_nhp_mat.head_cols(n_dim);
            d_kern_diag_d_hp_kern_extra_nrow_nextra_mat =
                    d_kern_diag_d_hp_nrow_nhp_mat.tail_cols(d_kern_diag_d_hp_nrow_nhp_mat.n_cols - n_dim);
        } else {
            d_kern_diag_d_hp_gamma_nrow_ndim_mat = kern_fun.calc_d_kern_diag_d_hp_gamma_mat(hp_grad_inputs);
            d_kern_diag_d_hp_kern_extra_nrow_nextra_mat = kern_fun.calc_d_kern_diag_d_hp_kern_extra_mat(hp_grad_inputs);
        }
    }

    // Term 2: d(eta)/d(alpha)
    KernHpGrad eta_term_hp_grad;
    if (hp_grad_inputs.kern_mat_row_layout.has_f_grad()) {
        eta_term_hp_grad = calc_eta_term_hp_grad_with_f_grad(
                kern_fun,
                hp_grad_inputs,
                kmat_eta_terms,
                d_kern_diag_d_hp_gamma_nrow_ndim_mat,
                d_kern_diag_d_hp_kern_extra_nrow_nextra_mat,
                kern_term_hp_grad,
                trace_psi_w,
                symmetry_spec,
                kern_common_mirror_packed_vec);
    } else {
        eta_term_hp_grad = calc_eta_term_hp_grad(
                kern_fun,
                hp_grad_inputs,
                kmat_eta_terms,
                d_kern_diag_d_hp_gamma_nrow_ndim_mat,
                d_kern_diag_d_hp_kern_extra_nrow_nextra_mat,
                kern_term_hp_grad,
                trace_psi_w,
                symmetry_spec);
    }
    mll_hp_grad_out.d_mll_d_hp_gamma_vec += eta_term_hp_grad.d_mll_d_hp_gamma_vec;
    mll_hp_grad_out.d_mll_d_hp_kern_extra_vec += eta_term_hp_grad.d_mll_d_hp_kern_extra_vec;

    // Terms 3 and 4: d(diag K)/d(alpha) + eta d(W)/d(alpha), one (1 + eta) diagonal pass. Unbranched because
    // calc_kern_diag_hp_grad_vec reads the empty matrix above as zeros, so W = I already costs nothing here.
    const arma::vec kern_diag_hp_grad_vec =
            calc_kern_diag_hp_grad_vec(d_kern_diag_d_hp_gamma_nrow_ndim_mat, psi_diag_vec, n_dim);
    mll_hp_grad_out.d_mll_d_hp_gamma_vec += (1.0 + kmat_eta_terms.eta) * kern_diag_hp_grad_vec;
    if (!d_kern_diag_d_hp_kern_extra_nrow_nextra_mat.is_empty())
        mll_hp_grad_out.d_mll_d_hp_kern_extra_vec +=
                (1.0 + kmat_eta_terms.eta) * (d_kern_diag_d_hp_kern_extra_nrow_nextra_mat.t() * psi_diag_vec);

    mll_hp_grad_out.d_mll_d_hp_gamma_vec *= hp_sig2_k;
    mll_hp_grad_out.d_mll_d_hp_kern_extra_vec *= hp_sig2_k;
}

// tr(Psi W), zeta in NOTATION.md: tr(Psi) where W = I.
inline double calc_trace_psi_w(const arma::vec& psi_diag_vec, const EtaTerms& kmat_eta_terms) {
    if (kmat_eta_terms.precon_scales.is_identity()) return arma::accu(psi_diag_vec);
    return arma::dot(psi_diag_vec, kmat_eta_terms.precon_scales.M_diag_vec);
}

// The variance derivatives, which read the kernel only through K's diagonal and eta. noise_var_vec is diag(V), and
// has_noise_in_K_corr says it was preconditioned with K (calc_kern_diag_noise_vec).
inline void fill_mll_variance_grad(
        const KernMatRowLayout& kern_mat_row_layout,
        const EtaTerms& kmat_eta_terms,
        const arma::vec& psi_diag_vec,
        const double trace_psi_w,
        const double trace_psi_sigma,
        const arma::vec& noise_var_vec,
        const bool has_noise_in_K_corr,
        const double hp_sig2_k,
        MllHpGrad& mll_hp_grad_out) {
    const double trace_psi = arma::accu(psi_diag_vec);
    if (!has_noise_in_K_corr && !kern_mat_row_layout.has_f_grad()) {
        mll_hp_grad_out.d_mll_d_hp_sig2_f_val = calc_d_mll_d_hp_sig2_f_val(trace_psi);
        mll_hp_grad_out.d_mll_d_hp_sig2_k =
                calc_d_mll_d_hp_sig2_k(trace_psi_sigma, psi_diag_vec, noise_var_vec, hp_sig2_k);
        return;
    }
    // Sigma holds (1 + eta) V, each noise variance covers its own rows, and eta moves with every variance.
    const double noise_scale = 1.0 + kmat_eta_terms.eta;
    const arma::vec scaled_noise_var_vec = noise_scale * noise_var_vec;
    const EtaTermVarianceGrad eta_term_variance_grad =
            calc_eta_term_variance_grad(kmat_eta_terms, noise_var_vec, hp_sig2_k, kern_mat_row_layout, trace_psi_w);
    PsiDiagRowSums psi_diag_row_sums;
    if (kern_mat_row_layout.has_f_grad())
        psi_diag_row_sums = calc_psi_diag_row_sums(psi_diag_vec, kern_mat_row_layout);
    else
        psi_diag_row_sums.f_val_row_sum = trace_psi;
    mll_hp_grad_out.d_mll_d_hp_sig2_f_val =
            noise_scale * psi_diag_row_sums.f_val_row_sum + eta_term_variance_grad.d_mll_d_hp_sig2_f_val;
    mll_hp_grad_out.d_mll_d_hp_sig2_f_grad =
            noise_scale * psi_diag_row_sums.f_der_row_sum + eta_term_variance_grad.d_mll_d_hp_sig2_f_grad;
    mll_hp_grad_out.d_mll_d_hp_sig2_k =
            calc_d_mll_d_hp_sig2_k(trace_psi_sigma, psi_diag_vec, scaled_noise_var_vec, hp_sig2_k)
            + eta_term_variance_grad.d_mll_d_hp_sig2_k;
}

// The kernel hyperparameters' share for a sum of products of kernels (SumKernelMatrixGrad.hpp), in place of
// fill_mll_hp_kern_grad.
inline void fill_mll_hp_sum_kern_grad(
        const kernel::KernelSumOfProducts& kern_sum,
        const arma::mat& X_ndim_ntrain_mat,
        const arma::vec& x_center_vec,
        const HpVal& hp_val_struct,
        const SymmetrySpec& symmetry_spec,
        const KernMatRowLayout& kern_mat_row_layout,
        const KmatAdjoint& kmat_adjoint,
        const SumTermValues& sum_term_vals,
        const arma::mat& Sigma_inv_mat_lower,
        const double hp_sig2_k,
        MllHpGrad& mll_hp_grad_out) {
    const arma::mat Ydot_nfeature_ntrain_mat = kern_sum.calc_scaled_feature_points_mat(
            X_ndim_ntrain_mat, x_center_vec, hp_val_struct.hp_gamma_vec, hp_val_struct.hp_kern_extra_vec);
    const kernel::BoundSumOfProducts bound = kernel::bind_sum_of_products(
            kern_sum, Ydot_nfeature_ntrain_mat, hp_val_struct, symmetry_spec, kern_mat_row_layout);
    const SumHpGradInputs sum_hp_grad_inputs(bound, X_ndim_ntrain_mat, x_center_vec);
    const KernHpGrad sum_kern_hp_grad =
            calc_sum_kern_hp_grad(bound, sum_hp_grad_inputs, kmat_adjoint, sum_term_vals, Sigma_inv_mat_lower);
    mll_hp_grad_out.d_mll_d_hp_gamma_vec = hp_sig2_k * sum_kern_hp_grad.d_mll_d_hp_gamma_vec;
    mll_hp_grad_out.d_mll_d_hp_kern_extra_vec = hp_sig2_k * sum_kern_hp_grad.d_mll_d_hp_kern_extra_vec;
    mll_hp_grad_out.d_mll_d_hp_kern_weight_vec = hp_sig2_k * sum_kern_hp_grad.d_mll_d_hp_kern_weight_vec;
}

}  // namespace detail
}  // namespace gpflash
