/** RatQuad.hpp -- rational quadratic kernel and its shape derivatives. */
#pragma once

#include <algorithm>  // std::fill_n, std::min
#include <armadillo>  // arma::vec
#include <cmath>      // std::log, std::pow
#include <cstddef>    // std::ptrdiff_t, std::size_t

#include "gpflash/core/Platform.hpp"         // GPFLASH_RESTRICT, GPFLASH_OMP_SIMD(_REDUCTION), GPFLASH_SIMD_CLONES
#include "gpflash/core/RandomDraw.hpp"       // draw_gamma_val
#include "gpflash/kernels/HpGradInputs.hpp"  // HpGradInputs
#include "gpflash/kernels/radial/KernelRadial.hpp"  // KernelRadial

namespace gpflash {
namespace kernel {

// Every loop below overwrites the buffer it reads: IN: the scaled squared distance, OUT: the kernel value. Each
// forms this kernel's factors (see private) and multiplies them as KernelRadial.hpp writes them:
//
//     k = s^(k) c^(k),   c^(rdot) = s^(rdot) c^(k)
class RatQuad final : public KernelRadial {
   public:
    const char* kernel_name() const override { return "rat_quad"; }
    KernelId kernel_id() const override { return KernelId::RatQuad; }

    // hp_rho > 0, the shape.
    int n_hp_kern_extra(const int /*n_dim_input*/) const override { return 1; }

    void calc_kern_val_inplace(
            double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const std::ptrdiff_t n_elem,
            const double* hp_kern_extra_ptr) const override {
        calc_kern_val_inplace_loop(rdot_sq_norm_ptr, n_elem, hp_kern_extra_ptr);
    }

    void calc_kern_val_and_common_rdot_inplace(
            double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const std::ptrdiff_t n_elem,
            const double* hp_kern_extra_ptr,
            double* GPFLASH_RESTRICT kern_common_rdot_ptr_out) const override {
        calc_kern_val_and_common_rdot_inplace_loop(
                rdot_sq_norm_ptr, n_elem, hp_kern_extra_ptr, kern_common_rdot_ptr_out);
    }

    // alpha = hp_rho, whose h term is
    //
    //     h^(rho)_ab = s^(k) ln s^(k) - (s^(k) - 1)
    //
    // KernelRadial documents A, the index range and what the caller owns. s^(k) is rebuilt from the points
    // rather than cached: arithmetic, but no extra memory.
    void add_hp_kern_extra_grad_contribution(
            const HpGradInputs& hp_grad_inputs,
            const int idx_a,
            const int idx_b_begin,
            const int idx_b_end,
            const double* GPFLASH_RESTRICT A_ptr,
            double* GPFLASH_RESTRICT d_mll_d_hp_kern_extra_ptr) const override {
        add_hp_rho_der_contribution</*kHasMirror=*/false>(
                hp_grad_inputs, idx_a, idx_b_begin, idx_b_end, A_ptr, nullptr, d_mll_d_hp_kern_extra_ptr);
    }

    // The same at the pair (x_a, S x_b), for the mirrored term of a symmetry model.
    void add_hp_kern_extra_grad_contribution_mirrored(
            const HpGradInputs& hp_grad_inputs,
            const int idx_a,
            const int idx_b_begin,
            const int idx_b_end,
            const double* GPFLASH_RESTRICT A_ptr,
            const arma::vec& mirror_sign_vec,
            double* GPFLASH_RESTRICT d_mll_d_hp_kern_extra_ptr) const override {
        add_hp_rho_der_contribution</*kHasMirror=*/true>(
                hp_grad_inputs,
                idx_a,
                idx_b_begin,
                idx_b_end,
                A_ptr,
                mirror_sign_vec.memptr(),
                d_mll_d_hp_kern_extra_ptr);
    }

    // (1 + ||rdot_vec||^2 / (2 rho))^-rho is the mixture over lambda = g / rho, g ~ Gamma(rho, 1).
    double draw_spectral_var(std::mt19937_64& rng, const double* hp_kern_extra_ptr) const override {
        const double hp_rho = hp_kern_extra_ptr[0];
        return detail::draw_gamma_val(rng, hp_rho) / hp_rho;
    }

    bool is_f_grad_capable() const override { return true; }

    double calc_f_grad_diag_scale() const override { return -KERN_STATIC_RDOT; }

    void calc_kern_val_and_common_rdot_with_f_grad_inplace(
            double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const std::ptrdiff_t n_elem,
            const double* hp_kern_extra_ptr,
            double* GPFLASH_RESTRICT kern_common_rdot_ptr_out,
            double* GPFLASH_RESTRICT kern_common_rdot2_ptr_out,
            double* GPFLASH_RESTRICT kern_common_rdot3_ptr_out) const override {
        calc_kern_val_and_common_rdot_with_f_grad_inplace_loop(
                rdot_sq_norm_ptr,
                n_elem,
                hp_kern_extra_ptr,
                kern_common_rdot_ptr_out,
                kern_common_rdot2_ptr_out,
                kern_common_rdot3_ptr_out);
    }

    // k takes the h^(rho) of add_hp_kern_extra_grad_contribution. The factors, with s = s^(k) and
    // kern_static_ratio = (s - 1) / (rho s), take
    //
    //     d(ln|c^(rdot)|)/d(rho)  = (rho + 1) kern_static_ratio - ln s
    //     d(ln|c^(rdot2)|)/d(rho) = (rho + 2) kern_static_ratio - ln s - 1 / (rho (rho + 1))
    void add_hp_kern_extra_grad_contribution_with_f_grad(
            const HpGradInputs& hp_grad_inputs,
            const double rdot_sq_norm,
            const double A_val_val,
            const double A_rdot,
            const double A_rdot2,
            double* GPFLASH_RESTRICT d_mll_d_hp_kern_extra_ptr) const override {
        const double hp_rho = hp_grad_inputs.hp_kern_extra_vec(0);
        const double kern_static_k = calc_kern_static_k(rdot_sq_norm, hp_rho);
        const double ln_kern_static_k = std::log(kern_static_k);
        const double kern_static_ratio = (kern_static_k - 1.0) / (hp_rho * kern_static_k);
        d_mll_d_hp_kern_extra_ptr[0] += A_val_val * calc_kern_h_hp_rho(kern_static_k)
                + A_rdot * ((hp_rho + 1.0) * kern_static_ratio - ln_kern_static_k)
                + A_rdot2 * ((hp_rho + 2.0) * kern_static_ratio - ln_kern_static_k - 1.0 / (hp_rho * (hp_rho + 1.0)));
    }

    // pow dominates this loop and the next, so splitting either into passes over scratch_ptr would gain nothing.
    double calc_mean_post_sum_with_f_grad(
            const double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const double* GPFLASH_RESTRICT t_ptr,
            const std::ptrdiff_t n_elem,
            const double* hp_kern_extra_ptr,
            const double* GPFLASH_RESTRICT lin_sol_val_ptr,
            double* GPFLASH_RESTRICT /*scratch_ptr*/) const override {
        return calc_mean_post_sum_with_f_grad_loop(rdot_sq_norm_ptr, t_ptr, n_elem, hp_kern_extra_ptr, lin_sol_val_ptr);
    }

    double calc_mean_post_sum_and_grad_factors_with_f_grad_inplace(
            double* GPFLASH_RESTRICT rdot_sq_norm_in_q_out_ptr,
            double* GPFLASH_RESTRICT t_in_kern_common_rdot_out_ptr,
            const std::ptrdiff_t n_elem,
            const double* hp_kern_extra_ptr,
            const double* GPFLASH_RESTRICT lin_sol_val_ptr,
            double* GPFLASH_RESTRICT /*scratch_ptr*/,
            double& q_sum_out) const override {
        return calc_mean_post_sum_and_grad_factors_with_f_grad_inplace_loop(
                rdot_sq_norm_in_q_out_ptr,
                t_in_kern_common_rdot_out_ptr,
                n_elem,
                hp_kern_extra_ptr,
                lin_sol_val_ptr,
                q_sum_out);
    }

    // The four functions below have no production caller; the unit tests use them to check the products above.
    // kern_val = s^(k) c^(k)
    static double calc_kern_val_unfactored(const double rdot_sq_norm, const double* hp_kern_extra_ptr) {
        const double hp_rho = hp_kern_extra_ptr[0];
        return std::pow(1.0 + rdot_sq_norm / (2.0 * hp_rho), -hp_rho);
    }

    // kern_common_rdot = s^(rdot) c^(k)
    static double calc_kern_common_rdot_unfactored(const double rdot_sq_norm, const double* hp_kern_extra_ptr) {
        const double hp_rho = hp_kern_extra_ptr[0];
        return -std::pow(1.0 + rdot_sq_norm / (2.0 * hp_rho), -hp_rho - 1.0);
    }

    // kern_common_rdot2 = ((rho + 1) / rho) s^(k)^(-rho - 2)
    static double calc_kern_common_rdot2_unfactored(const double rdot_sq_norm, const double* hp_kern_extra_ptr) {
        const double hp_rho = hp_kern_extra_ptr[0];
        return (hp_rho + 1.0) / hp_rho * std::pow(1.0 + rdot_sq_norm / (2.0 * hp_rho), -hp_rho - 2.0);
    }

    // kern_common_rdot3 = -((rho + 1) (rho + 2) / rho^2) s^(k)^(-rho - 3)
    static double calc_kern_common_rdot3_unfactored(const double rdot_sq_norm, const double* hp_kern_extra_ptr) {
        const double hp_rho = hp_kern_extra_ptr[0];
        return -(hp_rho + 1.0) * (hp_rho + 2.0) / (hp_rho * hp_rho)
                * std::pow(1.0 + rdot_sq_norm / (2.0 * hp_rho), -hp_rho - 3.0);
    }

   private:
    GPFLASH_SIMD_CLONES static void calc_kern_val_and_common_rdot_with_f_grad_inplace_loop(
            double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const std::ptrdiff_t n_elem,
            const double* hp_kern_extra_ptr,
            double* GPFLASH_RESTRICT kern_common_rdot_ptr_out,
            double* GPFLASH_RESTRICT kern_common_rdot2_ptr_out,
            double* GPFLASH_RESTRICT kern_common_rdot3_ptr_out) {
        const double hp_rho = hp_kern_extra_ptr[0];
        const double rdot2_coef = calc_rdot2_coef(hp_rho);
        const double rdot3_coef = calc_rdot3_coef(hp_rho);
        GPFLASH_OMP_SIMD
        for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) {
            const double kern_static_k = calc_kern_static_k(rdot_sq_norm_ptr[i_elem], hp_rho);
            const double kern_common_k = calc_kern_common_k(kern_static_k, hp_rho);
            rdot_sq_norm_ptr[i_elem] = kern_static_k * kern_common_k;
            kern_common_rdot_ptr_out[i_elem] = KERN_STATIC_RDOT * kern_common_k;
            kern_common_rdot2_ptr_out[i_elem] = rdot2_coef * kern_common_k / kern_static_k;
            if (kern_common_rdot3_ptr_out)
                kern_common_rdot3_ptr_out[i_elem] = rdot3_coef * kern_common_k / kern_static_k / kern_static_k;
        }
    }

    GPFLASH_SIMD_CLONES static void calc_kern_val_and_common_rdot_inplace_loop(
            double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const std::ptrdiff_t n_elem,
            const double* hp_kern_extra_ptr,
            double* GPFLASH_RESTRICT kern_common_rdot_ptr_out) {
        const double hp_rho = hp_kern_extra_ptr[0];
        GPFLASH_OMP_SIMD
        for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) {
            const double kern_static_k = calc_kern_static_k(rdot_sq_norm_ptr[i_elem], hp_rho);
            const double kern_common_k = calc_kern_common_k(kern_static_k, hp_rho);
            rdot_sq_norm_ptr[i_elem] = kern_static_k * kern_common_k;
            kern_common_rdot_ptr_out[i_elem] = KERN_STATIC_RDOT * kern_common_k;
        }
    }

    GPFLASH_SIMD_CLONES static void calc_kern_val_inplace_loop(
            double* GPFLASH_RESTRICT rdot_sq_norm_ptr, const std::ptrdiff_t n_elem, const double* hp_kern_extra_ptr) {
        const double hp_rho = hp_kern_extra_ptr[0];
        GPFLASH_OMP_SIMD
        for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) {
            const double kern_static_k = calc_kern_static_k(rdot_sq_norm_ptr[i_elem], hp_rho);
            rdot_sq_norm_ptr[i_elem] = kern_static_k * calc_kern_common_k(kern_static_k, hp_rho);
        }
    }

    GPFLASH_SIMD_CLONES static double calc_mean_post_sum_and_grad_factors_with_f_grad_inplace_loop(
            double* GPFLASH_RESTRICT rdot_sq_norm_in_q_out_ptr,
            double* GPFLASH_RESTRICT t_in_kern_common_rdot_out_ptr,
            const std::ptrdiff_t n_elem,
            const double* hp_kern_extra_ptr,
            const double* GPFLASH_RESTRICT lin_sol_val_ptr,
            double& q_sum_out) {
        const double hp_rho = hp_kern_extra_ptr[0];
        const double rdot2_coef = calc_rdot2_coef(hp_rho);
        double mean_post_sum = 0.0;
        double q_sum = 0.0;
        GPFLASH_OMP_SIMD_REDUCTION(+ : mean_post_sum, q_sum)
        for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) {
            const double kern_static_k = calc_kern_static_k(rdot_sq_norm_in_q_out_ptr[i_elem], hp_rho);
            const double kern_common_k = calc_kern_common_k(kern_static_k, hp_rho);
            const double kern_common_rdot = KERN_STATIC_RDOT * kern_common_k;
            const double lin_sol_val = lin_sol_val_ptr[i_elem];
            const double t_val = t_in_kern_common_rdot_out_ptr[i_elem];
            const double q_val = lin_sol_val * kern_common_rdot - (rdot2_coef * kern_common_k / kern_static_k) * t_val;
            mean_post_sum += kern_static_k * kern_common_k * lin_sol_val - kern_common_rdot * t_val;
            q_sum += q_val;
            rdot_sq_norm_in_q_out_ptr[i_elem] = q_val;
            t_in_kern_common_rdot_out_ptr[i_elem] = kern_common_rdot;
        }
        q_sum_out = q_sum;
        return mean_post_sum;
    }

    GPFLASH_SIMD_CLONES static double calc_mean_post_sum_with_f_grad_loop(
            const double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const double* GPFLASH_RESTRICT t_ptr,
            const std::ptrdiff_t n_elem,
            const double* hp_kern_extra_ptr,
            const double* GPFLASH_RESTRICT lin_sol_val_ptr) {
        const double hp_rho = hp_kern_extra_ptr[0];
        double mean_post_sum = 0.0;
        GPFLASH_OMP_SIMD_REDUCTION(+ : mean_post_sum)
        for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) {
            const double kern_static_k = calc_kern_static_k(rdot_sq_norm_ptr[i_elem], hp_rho);
            mean_post_sum += calc_kern_common_k(kern_static_k, hp_rho)
                    * (kern_static_k * lin_sol_val_ptr[i_elem] - KERN_STATIC_RDOT * t_ptr[i_elem]);
        }
        return mean_post_sum;
    }

    // The separation in dimension l is x_bl - x_al, or s_l x_bl - x_al for the mirrored term. The mirror is a
    // template parameter so the unmirrored path carries none of its arithmetic.
    template <bool kHasMirror>
    GPFLASH_SIMD_CLONES static void add_hp_rho_der_contribution(
            const HpGradInputs& hp_grad_inputs,
            const int idx_a,
            const int idx_b_begin,
            const int idx_b_end,
            const double* GPFLASH_RESTRICT A_ptr,
            const double* GPFLASH_RESTRICT mirror_sign_ptr,
            double* GPFLASH_RESTRICT d_mll_d_hp_kern_extra_ptr) {
        const double inv_2_hp_rho = 0.5 / hp_grad_inputs.hp_kern_extra_vec(0);
        const int n_dim = static_cast<int>(hp_grad_inputs.X_ntrain_ndim_mat.n_cols);
        // Column i_dim starts at X + i_dim * n_train.
        const double* GPFLASH_RESTRICT X_ptr = hp_grad_inputs.X_ntrain_ndim_mat.memptr();
        const std::size_t n_train_stride = hp_grad_inputs.X_ntrain_ndim_mat.n_rows;
        const double* GPFLASH_RESTRICT hp_gamma_ptr = hp_grad_inputs.hp_gamma_vec.memptr();
        const int n_pair = idx_b_end - idx_b_begin;

        // A chunk of pairs at a time: their distances, a dimension at a time, then the logarithms, so both loops
        // vectorize over pairs.
        constexpr int N_CHUNK = static_cast<int>(PERF_EXP_CHUNK_LEN);
        double rdot_sq_norm_chunk[N_CHUNK];
        double sum_row_a = 0.0;
        for (int i_first = 0; i_first < n_pair; i_first += N_CHUNK) {
            const int n_pair_chunk = std::min(n_pair - i_first, N_CHUNK);
            std::fill_n(rdot_sq_norm_chunk, n_pair_chunk, 0.0);
            for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
                const double* GPFLASH_RESTRICT x_dim_ptr = X_ptr + static_cast<std::size_t>(i_dim) * n_train_stride;
                const double* GPFLASH_RESTRICT x_b_ptr = x_dim_ptr + idx_b_begin + i_first;
                const double x_a = x_dim_ptr[idx_a];
                const double hp_gamma = hp_gamma_ptr[i_dim];
                const double mirror_sign = kHasMirror ? mirror_sign_ptr[i_dim] : 1.0;
                GPFLASH_OMP_SIMD
                for (int i_chunk = 0; i_chunk < n_pair_chunk; ++i_chunk) {
                    const double x_b = kHasMirror ? mirror_sign * x_b_ptr[i_chunk] : x_b_ptr[i_chunk];
                    const double rdot_dim = hp_gamma * (x_b - x_a);
                    rdot_sq_norm_chunk[i_chunk] += rdot_dim * rdot_dim;
                }
            }
            GPFLASH_OMP_SIMD_REDUCTION(+ : sum_row_a)
            for (int i_chunk = 0; i_chunk < n_pair_chunk; ++i_chunk)
                sum_row_a +=
                        A_ptr[i_first + i_chunk] * calc_kern_h_hp_rho(1.0 + rdot_sq_norm_chunk[i_chunk] * inv_2_hp_rho);
        }
        d_mll_d_hp_kern_extra_ptr[0] += sum_row_a;
    }

    // k = s^(k)^(-hp_rho), as the factors the loops above read: s^(k) comes first, one pow over it gives c^(k),
    // and the value is then one more multiply.
    static double calc_kern_static_k(const double rdot_sq_norm, const double hp_rho) {
        return 1.0 + rdot_sq_norm / (2.0 * hp_rho);
    }

    static double calc_kern_common_k(const double kern_static_k, const double hp_rho) {
        return std::pow(kern_static_k, -hp_rho - 1.0);
    }

    // h^(rho) = s^(k) ln s^(k) - (s^(k) - 1), where d(k)/d(rho) = h^(rho) c^(rdot).
    static double calc_kern_h_hp_rho(const double kern_static_k) {
        return kern_static_k * std::log(kern_static_k) - (kern_static_k - 1.0);
    }

    // c^(rdot2) = rdot2_coef c^(k) / s^(k) and c^(rdot3) = rdot3_coef c^(k) / s^(k)^2: each derivative takes one more
    // power of s^(k), so the one pow serves every factor.
    static double calc_rdot2_coef(const double hp_rho) { return (hp_rho + 1.0) / hp_rho; }
    static double calc_rdot3_coef(const double hp_rho) { return -(hp_rho + 1.0) * (hp_rho + 2.0) / (hp_rho * hp_rho); }

    static constexpr double KERN_STATIC_RDOT = -1.0;  // s^(rdot), the same for every pair
};

}  // namespace kernel
}  // namespace gpflash
