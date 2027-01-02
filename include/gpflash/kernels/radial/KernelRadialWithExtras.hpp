/**
 * KernelRadialWithExtras.hpp -- a radial kernel with hyperparameters of its own beside hp_gamma, whose MLL gradient is
 * written once for a profile (ProfileLoops.hpp) that adds
 *
 *     N_EXTRA                              how many
 *     calc_extra_der_terms(i_extra, u)     the ExtraDerTerms of one of them
 */
#pragma once

#include <algorithm>  // std::fill_n, std::min
#include <armadillo>  // arma::vec
#include <cstddef>    // std::ptrdiff_t

#include "gpflash/core/PerformanceConstants.hpp"  // PERF_EXP_CHUNK_LEN
#include "gpflash/core/Platform.hpp"              // GPFLASH_RESTRICT, GPFLASH_OMP_SIMD(_REDUCTION), GPFLASH_SIMD_CLONES
#include "gpflash/kernels/HpGradInputs.hpp"       // HpGradInputs
#include "gpflash/kernels/ProfileLoops.hpp"       // ProfileLoops
#include "gpflash/kernels/radial/KernelRadial.hpp"  // KernelRadial

namespace gpflash {
namespace kernel {

// How one extra alpha moves the kernel at one pair of points.
struct ExtraDerTerms {
    double h_alpha;            // d(k)/d(alpha) / c^(rdot), KernelRadial's h^(alpha)
    double d_ln_common_rdot;   // d(ln|c^(rdot)|)/d(alpha)
    double d_ln_common_rdot2;  // d(ln|c^(rdot2)|)/d(alpha), which only a gradient-enhanced model reads
};

template <class Profile>
class KernelRadialWithExtras : public ProfileLoops<KernelRadial, Profile> {
   public:
    int n_hp_kern_extra(const int /*n_dim_input*/) const final { return Profile::N_EXTRA; }

    // KernelRadial::add_hp_grad_contribution documents A, the index range and what the caller owns. u is rebuilt from
    // the points rather than cached: arithmetic, but no extra memory.
    void add_hp_kern_extra_grad_contribution(
            const HpGradInputs& hp_grad_inputs,
            const int idx_a,
            const int idx_b_begin,
            const int idx_b_end,
            const double* A_ptr,
            const double* mirror_sign_ptr,
            double* d_mll_d_hp_kern_extra_ptr) const final {
        if (mirror_sign_ptr)
            add_extra_der_contribution</*kHasMirror=*/true>(
                    hp_grad_inputs, idx_a, idx_b_begin, idx_b_end, A_ptr, mirror_sign_ptr, d_mll_d_hp_kern_extra_ptr);
        else
            add_extra_der_contribution</*kHasMirror=*/false>(
                    hp_grad_inputs, idx_a, idx_b_begin, idx_b_end, A_ptr, nullptr, d_mll_d_hp_kern_extra_ptr);
    }

    void add_hp_kern_extra_grad_contribution_with_f_grad(
            const HpGradInputs& hp_grad_inputs,
            const double rdot_sq_norm,
            const double A_val_val,
            const double A_rdot,
            const double A_rdot2,
            double* d_mll_d_hp_kern_extra_ptr) const final {
        const Profile profile(hp_grad_inputs.hp_kern_extra_vec.memptr());
        const double u_val = profile.calc_u(rdot_sq_norm);
        for (int i_extra = 0; i_extra < Profile::N_EXTRA; ++i_extra) {
            const ExtraDerTerms terms = profile.calc_extra_der_terms(i_extra, u_val);
            d_mll_d_hp_kern_extra_ptr[i_extra] +=
                    A_val_val * terms.h_alpha + A_rdot * terms.d_ln_common_rdot + A_rdot2 * terms.d_ln_common_rdot2;
        }
    }

   private:
    // The separation in dimension l is x_bl - x_al, or s_l x_bl - x_al for the mirrored term. The mirror is a
    // template parameter so the unmirrored path carries none of its arithmetic.
    template <bool kHasMirror>
    GPFLASH_SIMD_CLONES static void add_extra_der_contribution(
            const HpGradInputs& hp_grad_inputs,
            const int idx_a,
            const int idx_b_begin,
            const int idx_b_end,
            const double* GPFLASH_RESTRICT A_ptr,
            const double* GPFLASH_RESTRICT mirror_sign_ptr,
            double* GPFLASH_RESTRICT d_mll_d_hp_kern_extra_ptr) {
        const Profile profile(hp_grad_inputs.hp_kern_extra_vec.memptr());
        const int n_dim = static_cast<int>(hp_grad_inputs.X_ntrain_ndim_mat.n_cols);
        const std::ptrdiff_t n_pair = idx_b_end - idx_b_begin;

        // A chunk of pairs at a time: their distances, a dimension at a time, then the extras' terms, so both loops
        // vectorize over pairs.
        double rdot_sq_norm_chunk[PERF_EXP_CHUNK_LEN];
        for (std::ptrdiff_t i_first = 0; i_first < n_pair; i_first += PERF_EXP_CHUNK_LEN) {
            const std::ptrdiff_t n_chunk = std::min(n_pair - i_first, PERF_EXP_CHUNK_LEN);
            std::fill_n(rdot_sq_norm_chunk, n_chunk, 0.0);
            for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
                const double* GPFLASH_RESTRICT x_dim_ptr = hp_grad_inputs.X_ntrain_ndim_mat.colptr(i_dim);
                const double* GPFLASH_RESTRICT x_b_ptr = x_dim_ptr + idx_b_begin + i_first;
                const double x_a = x_dim_ptr[idx_a];
                const double hp_gamma = hp_grad_inputs.hp_gamma_vec(i_dim);
                const double mirror_sign = kHasMirror ? mirror_sign_ptr[i_dim] : 1.0;
                GPFLASH_OMP_SIMD
                for (std::ptrdiff_t i_chunk = 0; i_chunk < n_chunk; ++i_chunk) {
                    const double x_b = kHasMirror ? mirror_sign * x_b_ptr[i_chunk] : x_b_ptr[i_chunk];
                    const double rdot_dim = hp_gamma * (x_b - x_a);
                    rdot_sq_norm_chunk[i_chunk] += rdot_dim * rdot_dim;
                }
            }
            for (int i_extra = 0; i_extra < Profile::N_EXTRA; ++i_extra) {
                double sum_row_a = 0.0;
                GPFLASH_OMP_SIMD_REDUCTION(+ : sum_row_a)
                for (std::ptrdiff_t i_chunk = 0; i_chunk < n_chunk; ++i_chunk) {
                    const double u_val = profile.calc_u(rdot_sq_norm_chunk[i_chunk]);
                    sum_row_a += A_ptr[i_first + i_chunk] * profile.calc_extra_der_terms(i_extra, u_val).h_alpha;
                }
                d_mll_d_hp_kern_extra_ptr[i_extra] += sum_row_a;
            }
        }
    }
};

}  // namespace kernel
}  // namespace gpflash
