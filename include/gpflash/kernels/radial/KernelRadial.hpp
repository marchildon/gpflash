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
 * The h terms are shared by every radial kernel, so the chain rules that use them are written once here and are
 * `final`. The s and c terms are each kernel's own, and it writes them entry by entry as a profile, for which
 * ProfileLoops.hpp has every loop. So a radial kernel is
 *
 *     class Name final : public ProfileLoops<KernelRadial, NameProfile>
 *
 * with kernel_name, kernel_id and, for sample paths, draw_spectral_var; Matern52.hpp is an example. One with
 * hyperparameters of its own derives from KernelRadialWithExtras<NameProfile> instead, as RatQuad does.
 *
 * The squared-distance machinery is on the KernelStationary base, and the chain rules of a gradient-enhanced model on
 * the KernelStationaryFGrad base, which reads the h terms from RadialHrTerms.
 *
 * This family runs no feature map, so Y is X, n_feature is n_dim, and Ydot is Xdot = hp_gamma .* X. It inherits
 * KernelBase's feature-point defaults, which is why only X appears below.
 */
#pragma once

#include <armadillo>    // arma::mat, arma::vec
#include <cstddef>      // std::ptrdiff_t
#include <random>       // std::mt19937_64
#include <type_traits>  // std::false_type

#include "gpflash/core/PerformanceConstants.hpp"      // PERF_GRAD_MIN_PAIR_PER_DIM
#include "gpflash/core/Platform.hpp"                  // GPFLASH_RESTRICT, GPFLASH_OMP_SIMD, GPFLASH_SIMD_CLONES
#include "gpflash/core/RandomDraw.hpp"                // draw_gamma_val
#include "gpflash/kernels/HpGradInputs.hpp"           // HpGradInputs
#include "gpflash/kernels/KernelStationaryFGrad.hpp"  // KernelStationaryFGrad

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
    GPFLASH_SIMD_CLONES static void fill_mean_post_b(
            const arma::mat& /*Xdot_npoint_ndim_mat*/,
            const arma::vec& hp_gamma_vec,
            const int i_dim,
            const double* GPFLASH_RESTRICT lin_sol_der_ptr,
            const std::ptrdiff_t lin_sol_stride,
            const std::ptrdiff_t n_point_w_der,
            double* b_ptr_out,
            const std::ptrdiff_t feature_stride) {
        const double hp_gamma = hp_gamma_vec(static_cast<arma::uword>(i_dim));
        double* GPFLASH_RESTRICT b_col_ptr = b_ptr_out + i_dim * feature_stride;
        GPFLASH_OMP_SIMD
        for (std::ptrdiff_t i_point = 0; i_point < n_point_w_der; ++i_point)
            b_col_ptr[i_point] = hp_gamma * lin_sol_der_ptr[i_point * lin_sol_stride];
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
    bool is_radial() const final { return true; }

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
            const double* A_ptr,
            const double* mirror_sign_ptr,
            double* d_mll_d_hp_gamma_ptr,
            double* d_mll_d_hp_kern_extra_ptr) const final {
        if (mirror_sign_ptr)
            add_hp_gamma_grad_contribution</*kHasMirror=*/true>(
                    hp_grad_inputs, idx_a, idx_b_begin, idx_b_end, A_ptr, mirror_sign_ptr, d_mll_d_hp_gamma_ptr);
        else
            add_hp_gamma_grad_contribution</*kHasMirror=*/false>(
                    hp_grad_inputs, idx_a, idx_b_begin, idx_b_end, A_ptr, nullptr, d_mll_d_hp_gamma_ptr);

        // Reached only by a kernel that has hp_kern_extra, and only when the caller asks for its MLL gradient.
        if (d_mll_d_hp_kern_extra_ptr)
            add_hp_kern_extra_grad_contribution(
                    hp_grad_inputs, idx_a, idx_b_begin, idx_b_end, A_ptr, mirror_sign_ptr, d_mll_d_hp_kern_extra_ptr);
    }

   protected:
    KernelRadial() = default;

    // The Matern kernels' draw_spectral_var: a Matern kernel of smoothness nu is the mixture over lambda = nu / g,
    // g ~ Gamma(nu, 1), so its frequencies are Student t with 2 nu degrees of freedom.
    static double draw_matern_spectral_var(std::mt19937_64& rng, const double smoothness) {
        return smoothness / detail::draw_gamma_val(rng, smoothness);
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
