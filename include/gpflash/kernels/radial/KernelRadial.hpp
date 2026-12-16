/**
 * KernelRadial.hpp -- what every radial kernel shares beyond the squared-distance machinery, as the KernelBase
 * methods a radial kernel does not write.
 *
 * A radial kernel reads its inputs only through the scaled distance ||rdot_vec||, where
 *
 *     rdot_vec = hp_gamma_vec .* (x_i_vec - x_j_vec)
 *
 * Radial here does not mean isotropic: hp_gamma_vec carries one inverse length scale per dimension, so these
 * kernels are anisotropic, as is every kernel in the package unless its own header says otherwise. Depending on
 * nothing else lets the GpFlash paper factor the kernel and both of its derivatives into a per-pair part and a
 * per-dimension part:
 *
 *     k               = s^(k) c^(k)
 *     c^(rdot)        = s^(rdot) c^(k)
 *     d(k)/d(r_l)     = h^(r,l) c^(rdot)
 *     d(k)/d(gamma_l) = h^(gamma,l) c^(rdot)
 *
 * The h terms are shared by every radial kernel, so the chain rules that use them are written once here. The s
 * and c terms are each kernel's own, so a derived kernel writes:
 *
 *     calc_kern_val_inplace                    values alone, over a run
 *     calc_kern_val_and_common_rdot_inplace    values and c^(rdot), over a run
 *     kernel_name, kernel_id
 *
 * and, where it carries extras, n_hp_kern_extra and add_hp_kern_extra_gradient_contribution with its _mirrored
 * counterpart -- only RatQuad does. The squared-distance machinery is on the KernelStationary base; the MLL gradient
 * and posterior chain rules specific to a radial kernel are here and `final`.
 *
 * A kernel that fits the gradients of the target function also writes is_f_grad_capable, calc_f_grad_diag_scale and
 * calc_kern_val_and_common_rdot_with_f_grad_inplace; the chain rules of K's blocks are on the KernelRadialFGrad base.
 *
 * This family runs no feature map, so Y is X, n_feature is n_dim, and Ydot is Xdot = hp_gamma .* X. It inherits
 * KernelBase's feature-point defaults, which is why only X appears below.
 */
#pragma once

#include <algorithm>  // std::min
#include <armadillo>  // arma::mat, arma::vec, arma::rowvec
#include <cmath>      // std::sqrt
#include <cstddef>    // std::ptrdiff_t
#include <random>     // std::mt19937_64

#include "gpflash/core/Platform.hpp"         // GPFLASH_RESTRICT, GPFLASH_OMP_SIMD, GPFLASH_SIMD_CLONES, PERF_*
#include "gpflash/core/RandomDraw.hpp"       // draw_gamma_val
#include "gpflash/kernels/HpGradInputs.hpp"  // HpGradInputs
#include "gpflash/kernels/radial/KernelRadialFGrad.hpp"  // KernelRadialFGrad
#include "gpflash/linear_algebra/InnerProducts.hpp"      // fill_mat_transpose_vec_prod
#include "gpflash/linear_algebra/VectorMath.hpp"         // fill_exp

namespace gpflash {
namespace kernel {

class KernelRadial : public KernelRadialFGrad {
   public:
    bool is_symmetrizable() const final { return true; }

    // A radial kernel runs no feature map, so the mirror acts on Ydot as it does on the inputs.
    arma::vec calc_feature_mirror_sign_vec(const arma::vec& mirror_sign_vec) const final { return mirror_sign_vec; }

    // ── The MLL gradient ──────────────────────────────────────────────────────
    // For an arbitrary hyperparameter alpha_l:
    //
    //     d(ln L)/d(alpha_l)  = sigma_k^2 ( <A, H^(alpha,l)>_F + zeta d(eta)/d(alpha_l) )
    //     A                   = Psi .* C^(rdot)
    //     Psi                 = (v_res v_res^T - Sigma^-1) / 2
    //     <A, H^(alpha,l)>_F  = sum_a sum_row_a
    //     sum_row_a           = sum_b A_ab h^(alpha,l)_ab
    //
    // <A, B>_F is the Frobenius inner product. One call adds sum_row_a for every hyperparameter at once. A and
    // H^(alpha,l) are both symmetric, so the caller walks only the strict lower triangle and owns the resulting
    // factor of two, along with sigma_k^2 and the zeta term.
    //
    // Neither matrix is formed: H^(alpha,l) never exists, A arrives one column at a time, and A carries
    // c^(rdot), so no kernel value, exponential or square root is evaluated here.
    //
    // alpha = gamma, all n_dim at once, with the h term every radial kernel shares:
    //
    //     h^(gamma,l)_ab = gamma_l (x_al - x_bl)^2
    //
    // The eta gradient reuses this with A_ptr built from sign(K_corr) over its active row rather than from Psi.
    void add_hp_gradient_contribution(
            const HpGradInputs& hp_grad_inputs,
            const int idx_a,
            const int idx_b_begin,
            const int idx_b_end,
            const double* GPFLASH_RESTRICT A_ptr,
            double* GPFLASH_RESTRICT d_mll_d_hp_gamma_ptr,
            double* GPFLASH_RESTRICT d_mll_d_hp_kern_extra_ptr) const final {
        add_hp_gamma_gradient_contribution</*kHasMirror=*/false>(
                hp_grad_inputs, idx_a, idx_b_begin, idx_b_end, A_ptr, nullptr, d_mll_d_hp_gamma_ptr);

        // Reached only by a kernel that has hp_kern_extra, and only when the caller asks for its MLL gradient.
        if (d_mll_d_hp_kern_extra_ptr)
            add_hp_kern_extra_gradient_contribution(
                    hp_grad_inputs, idx_a, idx_b_begin, idx_b_end, A_ptr, d_mll_d_hp_kern_extra_ptr);
    }

    // The mirrored term of a symmetry model, which differs from the sum above only in the sign the second
    // point's coordinate carries.
    void add_hp_gradient_contribution_mirrored(
            const HpGradInputs& hp_grad_inputs,
            const int idx_a,
            const int idx_b_begin,
            const int idx_b_end,
            const double* GPFLASH_RESTRICT A_ptr,
            const arma::vec& mirror_sign_vec,
            double* GPFLASH_RESTRICT d_mll_d_hp_gamma_ptr,
            double* GPFLASH_RESTRICT d_mll_d_hp_kern_extra_ptr) const final {
        add_hp_gamma_gradient_contribution</*kHasMirror=*/true>(
                hp_grad_inputs, idx_a, idx_b_begin, idx_b_end, A_ptr, mirror_sign_vec.memptr(), d_mll_d_hp_gamma_ptr);

        if (d_mll_d_hp_kern_extra_ptr)
            add_hp_kern_extra_gradient_contribution_mirrored(
                    hp_grad_inputs, idx_a, idx_b_begin, idx_b_end, A_ptr, mirror_sign_vec, d_mll_d_hp_kern_extra_ptr);
    }

    // ── The posterior input-space gradient ────────────────────────────────────
    // Both methods below compute q^T H^(r), the factor the posterior mean and variance gradients share, and
    // differ only in how the sum over training points is taken. The paper gives, for radial kernels:
    //
    //     d(mean)/d(x')      = sigma_k^2 q_mu^T H^(r)
    //     d(variance)/d(x')  = -2 sigma_k^4 q_sigma^T H^(r)
    //     (q^T H^(r))_l      = sum_i q_i h^(r,l)_i
    //     h^(r,l)_i          = gamma_l^2 (x'_l - x_il)
    //
    // The caller passes q_mu or q_sigma, so one method serves both. H^(r) is never formed.
    //
    // One query point. The difference is split out of the sum, as in the batch form below, so one product covers every
    // dimension; the two aggregates it subtracts round to within eps of the larger, so a query far from the training
    // points' center loses digits in proportion to its distance from it.
    arma::vec calc_kern_q_Hr_prod_vec(
            const arma::mat& Xdot_ntrain_ndim_mat,  // so each dimension is unit-stride
            const arma::vec& xdot_post_vec,
            const arma::vec& hp_gamma_vec,
            const arma::vec& q_vec) const final {
        const int n_dim = static_cast<int>(Xdot_ntrain_ndim_mat.n_cols);
        const double* GPFLASH_RESTRICT xdot_post_ptr = xdot_post_vec.memptr();

        // sum_i q_i rdot_i = xdot' sum_i q_i - Xdot^T q: one product for all dimensions, as in the batch form below.
        arma::vec q_Hr_prod_vec(n_dim, arma::fill::none);
        double* GPFLASH_RESTRICT q_Hr_prod_ptr = q_Hr_prod_vec.memptr();
        detail::fill_mat_transpose_vec_prod(Xdot_ntrain_ndim_mat, q_vec.memptr(), q_Hr_prod_ptr);
        const double q_sum = arma::accu(q_vec);

        // The remaining hp_gamma of h^(r,l); the points carry the other one already.
        const double* GPFLASH_RESTRICT hp_gamma_ptr = hp_gamma_vec.memptr();
        for (int i_dim = 0; i_dim < n_dim; ++i_dim)
            q_Hr_prod_ptr[i_dim] = hp_gamma_ptr[i_dim] * (xdot_post_ptr[i_dim] * q_sum - q_Hr_prod_ptr[i_dim]);
        return q_Hr_prod_vec;
    }

    // Many query points, returned as (n_dim, n_post). Splitting the difference lets the sum over training points
    // become one DGEMM, which the caller has already done. For query point p and dimension l:
    //
    //     sum_i q_ip (x'_pl - x_il) = x'_pl sum_i q_ip - sum_i q_ip x_il
    //     returned(l, p)            = gamma_l ( xdot'_pl q_sum_row_p - q_xdot_sum_mat_lp )
    //
    // so each entry is a difference of two precomputed aggregates rather than a dot product.
    arma::mat calc_kern_q_Hr_prod_mat(
            const arma::mat& Xdot_ndim_npost_mat,
            const arma::mat& q_xdot_sum_ndim_npost_mat,
            const arma::rowvec& q_sum_row,
            const arma::vec& hp_gamma_vec) const final {
        arma::mat q_Hr_prod_ndim_npost_mat = Xdot_ndim_npost_mat;

        // Each query point times its own q sum, less the training aggregate: sum_i q_i rdot.
        q_Hr_prod_ndim_npost_mat.each_row() %= q_sum_row;
        q_Hr_prod_ndim_npost_mat -= q_xdot_sum_ndim_npost_mat;

        // The remaining hp_gamma of h^(r,l).
        q_Hr_prod_ndim_npost_mat.each_col() %= hp_gamma_vec;
        return q_Hr_prod_ndim_npost_mat;
    }

   protected:
    KernelRadial() = default;

    // The Matern kernels' draw_spectral_var: a Matern kernel of smoothness nu is the mixture over lambda = nu / g,
    // g ~ Gamma(nu, 1), so its frequencies are Student t with 2 nu degrees of freedom.
    static double draw_matern_spectral_var(std::mt19937_64& rng, const double smoothness) {
        return smoothness / detail::draw_gamma_val(rng, smoothness);
    }

    // The Matern kernels' loop: per chunk of PERF_EXP_CHUNK_LEN entries, forms
    // s = sqrt(rdot_sq_norm_factor ||rdot_vec||^2) and c^(k) = exp(-s), the exponentials as one array, then calls
    // entry_fun(i_elem, s, c^(k)). entry_fun may overwrite rdot_sq_norm_ptr[i_elem].
    template <class EntryFun>
    GPFLASH_SIMD_CLONES static void apply_in_exp_chunks(
            const double* rdot_sq_norm_ptr,
            const std::ptrdiff_t n_elem,
            const double rdot_sq_norm_factor,
            EntryFun&& entry_fun) {
        double scaled_rdot_norm_chunk[PERF_EXP_CHUNK_LEN];
        double kern_common_k_chunk[PERF_EXP_CHUNK_LEN];
        for (std::ptrdiff_t i_first = 0; i_first < n_elem; i_first += PERF_EXP_CHUNK_LEN) {
            const std::ptrdiff_t n_elem_chunk = std::min(n_elem - i_first, PERF_EXP_CHUNK_LEN);
            GPFLASH_OMP_SIMD
            for (std::ptrdiff_t i_chunk = 0; i_chunk < n_elem_chunk; ++i_chunk) {
                const double scaled_rdot_norm = std::sqrt(rdot_sq_norm_factor * rdot_sq_norm_ptr[i_first + i_chunk]);
                scaled_rdot_norm_chunk[i_chunk] = scaled_rdot_norm;
                kern_common_k_chunk[i_chunk] = -scaled_rdot_norm;
            }
            detail::fill_exp(kern_common_k_chunk, n_elem_chunk, kern_common_k_chunk);
            for (std::ptrdiff_t i_chunk = 0; i_chunk < n_elem_chunk; ++i_chunk)
                entry_fun(i_first + i_chunk, scaled_rdot_norm_chunk[i_chunk], kern_common_k_chunk[i_chunk]);
        }
    }

   private:
    // h^(gamma,l) = hp_gamma_l r_l^2, with r_l the separation in dimension l: x_bl - x_al, or x_bl s_l - x_al
    // for the mirrored term of a symmetry model. The mirror is a template parameter so the unmirrored
    // path, which every kernel takes, carries none of its arithmetic.
    template <bool kHasMirror>
    static void add_hp_gamma_gradient_contribution(
            const HpGradInputs& hp_grad_inputs,
            const int idx_a,
            const int idx_b_begin,
            const int idx_b_end,
            const double* GPFLASH_RESTRICT A_ptr,
            const double* GPFLASH_RESTRICT mirror_sign_ptr,
            double* GPFLASH_RESTRICT d_mll_d_hp_gamma_ptr) {
        const int n_dim = static_cast<int>(hp_grad_inputs.X_ntrain_ndim_mat.n_cols);
        const int n_pair = idx_b_end - idx_b_begin;
        const double* GPFLASH_RESTRICT hp_gamma_ptr = hp_grad_inputs.hp_gamma_vec.memptr();

        // The inner loop runs over pairs where there are enough of them, and otherwise over dimensions.
        if (n_pair >= PERF_GRAD_MIN_PAIR_PER_DIM * n_dim) {
            // Each dimension a unit-stride column of the transposed points; hp_gamma_l factors out of the sum.
            for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
                const double* GPFLASH_RESTRICT x_dim_ptr = hp_grad_inputs.X_ntrain_ndim_mat.colptr(i_dim);
                const double x_a = x_dim_ptr[idx_a];

                double sum_row_a = 0.0;
                GPFLASH_OMP_SIMD_REDUCTION(+ : sum_row_a)
                for (int i_pair = 0; i_pair < n_pair; ++i_pair) {
                    const double x_b = x_dim_ptr[idx_b_begin + i_pair];
                    const double r_dim = kHasMirror ? (mirror_sign_ptr[i_dim] * x_b - x_a) : (x_b - x_a);

                    // Scaled by A before squaring: A's C^(rdot) vanishes for a far pair, which keeps r_dim^2 finite.
                    sum_row_a += (A_ptr[i_pair] * r_dim) * r_dim;
                }
                d_mll_d_hp_gamma_ptr[i_dim] += hp_gamma_ptr[i_dim] * sum_row_a;
            }
        } else {
            // Each point a unit-stride column of the untransposed points.
            const arma::mat& X_ndim_ntrain_mat = *hp_grad_inputs.X_ndim_ntrain_mat_ptr;
            const double* GPFLASH_RESTRICT x_a_ptr = X_ndim_ntrain_mat.colptr(idx_a);
            for (int i_pair = 0; i_pair < n_pair; ++i_pair) {
                const double* GPFLASH_RESTRICT x_b_ptr = X_ndim_ntrain_mat.colptr(idx_b_begin + i_pair);
                const double A_val = A_ptr[i_pair];

                GPFLASH_OMP_SIMD
                for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
                    const double x_b = x_b_ptr[i_dim];
                    const double r_dim =
                            kHasMirror ? (mirror_sign_ptr[i_dim] * x_b - x_a_ptr[i_dim]) : (x_b - x_a_ptr[i_dim]);

                    // Scaled by A before squaring, as above.
                    d_mll_d_hp_gamma_ptr[i_dim] += (A_val * hp_gamma_ptr[i_dim] * r_dim) * r_dim;
                }
            }
        }
    }
};

}  // namespace kernel
}  // namespace gpflash
