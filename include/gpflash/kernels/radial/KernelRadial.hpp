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
 * and, where it carries extras, n_hp_kern_extra and add_hp_kern_extra_grad_contribution with its _mirrored
 * counterpart -- only RatQuad does. The squared-distance machinery is on the KernelStationary base; the MLL gradient
 * and posterior chain rules specific to a radial kernel are here and `final`.
 *
 * A kernel that fits the gradients of the target function also writes is_f_grad_capable, calc_f_grad_diag_scale and
 * calc_kern_val_and_common_rdot_with_f_grad_inplace; the chain rules of K's blocks are on the KernelStationaryFGrad
 * base, which reads the h terms from RadialHrTerms.
 *
 * This family runs no feature map, so Y is X, n_feature is n_dim, and Ydot is Xdot = hp_gamma .* X. It inherits
 * KernelBase's feature-point defaults, which is why only X appears below.
 */
#pragma once

#include <algorithm>    // std::min
#include <armadillo>    // arma::mat, arma::vec
#include <cmath>        // std::sqrt
#include <cstddef>      // std::ptrdiff_t
#include <random>       // std::mt19937_64
#include <type_traits>  // std::false_type

#include "gpflash/core/Platform.hpp"                  // GPFLASH_RESTRICT, GPFLASH_OMP_SIMD, GPFLASH_SIMD_CLONES, PERF_*
#include "gpflash/core/RandomDraw.hpp"                // draw_gamma_val
#include "gpflash/kernels/HpGradInputs.hpp"           // HpGradInputs
#include "gpflash/kernels/KernelStationaryFGrad.hpp"  // KernelStationaryFGrad
#include "gpflash/linear_algebra/VectorMath.hpp"      // fill_exp

namespace gpflash {
namespace kernel {

// KernelStationaryFGrad.hpp's terms of a radial kernel: rdot_vec = hp_gamma_vec .* r_vec, so
//
//     hr_l = gamma_l^2 r_l = gamma_l rdot_l,   d_hr_d_r_l = gamma_l^2
//     h^(gamma,l) = gamma_l r_l^2,   d(hr_l)/d(gamma_l) = 2 gamma_l r_l,   d(d_hr_d_r_l)/d(gamma_l) = 2 gamma_l
struct RadialHrTerms {
    using HasExtrasInHr = std::false_type;

    // xdot_shared_ptr[i_dim shared_stride] is the coordinate of the point every pair shares, or of its mirror
    // image where mirror_sign is -1.
    class InputPairs {
       public:
        InputPairs(
                const arma::mat& Xdot_ntrain_ndim_mat,
                const double* hp_gamma_ptr,
                const std::ptrdiff_t /*n_dim*/,
                const std::ptrdiff_t i_dim,
                const double* xdot_shared_ptr,
                const std::ptrdiff_t shared_stride,
                const double mirror_sign)
                : xdot_ptr_(Xdot_ntrain_ndim_mat.colptr(static_cast<arma::uword>(i_dim))),
                  xdot_shared_(mirror_sign * xdot_shared_ptr[i_dim * shared_stride]),
                  hp_gamma_(hp_gamma_ptr[i_dim]) {}

        double calc_hr(const std::ptrdiff_t i_train) const { return hp_gamma_ * (xdot_ptr_[i_train] - xdot_shared_); }
        double calc_d_hr_d_r(const std::ptrdiff_t /*i_train*/) const { return hp_gamma_ * hp_gamma_; }
        double calc_rdot_sq(const std::ptrdiff_t i_train) const {
            const double rdot = xdot_ptr_[i_train] - xdot_shared_;
            return rdot * rdot;
        }

       private:
        const double* xdot_ptr_;
        double xdot_shared_;
        double hp_gamma_;
    };

    template <bool kHasMirror>
    class HpPair : public InputDifference<kHasMirror> {
       public:
        HpPair(const HpGradInputs& hp_grad_inputs,
               const int idx_point_i,
               const int idx_point_j,
               const double* mirror_sign_ptr)
                : InputDifference<kHasMirror>(hp_grad_inputs, idx_point_i, idx_point_j, mirror_sign_ptr),
                  hp_gamma_ptr_(hp_grad_inputs.hp_gamma_vec.memptr()) {}

        double calc_hr(const int i_dim, const double r_dim) const {
            return hp_gamma_ptr_[i_dim] * hp_gamma_ptr_[i_dim] * r_dim;
        }
        double calc_d_hr_d_r(const int i_dim) const { return hp_gamma_ptr_[i_dim] * hp_gamma_ptr_[i_dim]; }
        double calc_rdot_sq(const int i_dim) const {
            const double rdot = hp_gamma_ptr_[i_dim] * this->calc_r(i_dim);
            return rdot * rdot;
        }

        // The extras of a radial kernel move its factors alone.
        void add_hp_grad(
                const int i_dim,
                const double r_dim,
                const double A_val,
                const double A_hr,
                const double A_d_hr_d_r,
                double* d_mll_d_hp_gamma_ptr,
                double* /*d_mll_d_hp_kern_extra_ptr*/) const {
            d_mll_d_hp_gamma_ptr[i_dim] +=
                    hp_gamma_ptr_[i_dim] * ((A_val * r_dim) * r_dim + 2.0 * r_dim * A_hr + 2.0 * A_d_hr_d_r);
        }

       private:
        const double* hp_gamma_ptr_;
    };

    static double calc_d_hr_d_r_at_zero(
            const double hp_gamma, const double* /*hp_kern_extra_ptr*/, const std::ptrdiff_t /*i_dim*/) {
        return hp_gamma * hp_gamma;
    }
    static double calc_d2_hr_d_r_d_hp_gamma_at_zero(
            const double hp_gamma, const double* /*hp_kern_extra_ptr*/, const std::ptrdiff_t /*i_dim*/) {
        return 2.0 * hp_gamma;
    }
    // Compiled but never called, since HasExtrasInHr is false.
    static double calc_d2_hr_d_r_d_hp_kern_extra_at_zero(
            const double /*hp_gamma*/, const double* /*hp_kern_extra_ptr*/, const std::ptrdiff_t /*i_dim*/) {
        return 0.0;
    }

    // hr_vec . lin_sol_der = (xdot' - xdot_i) . b_i, with b_i = hp_gamma_vec .* lin_sol_der.
    static void fill_mean_post_b(
            const int n_dim,
            const int n_dim_w_der,
            const double* /*xdot_train_ptr*/,
            const double* hp_gamma_ptr,
            const double* lin_sol_der_ptr,
            double* b_ptr) {
        for (int i_dim = 0; i_dim < n_dim; ++i_dim)
            b_ptr[i_dim] = i_dim < n_dim_w_der ? hp_gamma_ptr[i_dim] * lin_sol_der_ptr[i_dim] : 0.0;
    }
    // sum_i q_i gamma_l (xdot'_l - xdot_il).
    static double calc_q_hr_sum(
            const double hp_gamma,
            const double* xdot_post_ptr,
            const double q_sum,
            const double* q_xdot_sum_ptr,
            const int i_dim,
            const int /*n_dim*/) {
        return hp_gamma * (xdot_post_ptr[i_dim] * q_sum - q_xdot_sum_ptr[i_dim]);
    }
};

class KernelRadial : public KernelStationaryFGrad<RadialHrTerms> {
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
    void add_hp_grad_contribution(
            const HpGradInputs& hp_grad_inputs,
            const int idx_a,
            const int idx_b_begin,
            const int idx_b_end,
            const double* GPFLASH_RESTRICT A_ptr,
            double* GPFLASH_RESTRICT d_mll_d_hp_gamma_ptr,
            double* GPFLASH_RESTRICT d_mll_d_hp_kern_extra_ptr) const final {
        add_hp_gamma_grad_contribution</*kHasMirror=*/false>(
                hp_grad_inputs, idx_a, idx_b_begin, idx_b_end, A_ptr, nullptr, d_mll_d_hp_gamma_ptr);

        // Reached only by a kernel that has hp_kern_extra, and only when the caller asks for its MLL gradient.
        if (d_mll_d_hp_kern_extra_ptr)
            add_hp_kern_extra_grad_contribution(
                    hp_grad_inputs, idx_a, idx_b_begin, idx_b_end, A_ptr, d_mll_d_hp_kern_extra_ptr);
    }

    // The mirrored term of a symmetry model, which differs from the sum above only in the sign the second
    // point's coordinate carries.
    void add_hp_grad_contribution_mirrored(
            const HpGradInputs& hp_grad_inputs,
            const int idx_a,
            const int idx_b_begin,
            const int idx_b_end,
            const double* GPFLASH_RESTRICT A_ptr,
            const arma::vec& mirror_sign_vec,
            double* GPFLASH_RESTRICT d_mll_d_hp_gamma_ptr,
            double* GPFLASH_RESTRICT d_mll_d_hp_kern_extra_ptr) const final {
        add_hp_gamma_grad_contribution</*kHasMirror=*/true>(
                hp_grad_inputs, idx_a, idx_b_begin, idx_b_end, A_ptr, mirror_sign_vec.memptr(), d_mll_d_hp_gamma_ptr);

        if (d_mll_d_hp_kern_extra_ptr)
            add_hp_kern_extra_grad_contribution_mirrored(
                    hp_grad_inputs, idx_a, idx_b_begin, idx_b_end, A_ptr, mirror_sign_vec, d_mll_d_hp_kern_extra_ptr);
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
    GPFLASH_SIMD_CLONES static void add_hp_gamma_grad_contribution(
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
