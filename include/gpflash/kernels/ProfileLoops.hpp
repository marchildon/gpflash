/**
 * ProfileLoops.hpp -- every loop over a stationary kernel's values and factors, written once for a profile: a struct
 * that holds the kernel's formulas alone, entry by entry.
 *
 * With c^(k) the part of k that costs an exponential or a power, k and its factors (KernelBase.hpp) are c^(k) times
 * terms that cost arithmetic alone,
 *
 *     k = s^(k) c^(k),   c^(rdot) = s^(rdot) c^(k),   c^(rdot2) = s^(rdot2) c^(k),   c^(rdot3) = s^(rdot3) c^(k)
 *
 * and a profile writes them in one variable u of its choice:
 *
 *     Profile(hp_kern_extra_ptr)             reads the extras, if any, which the formulas below may use
 *     calc_u(rdot_sq_norm)                   u from ||rdot_vec||^2
 *     calc_common_k_argument(u)              c^(k)'s argument, which
 *     fill_common_k_inplace(arg_ptr, n)      turns into c^(k) for an array of them
 *     calc_static_k, calc_static_rdot, calc_static_rdot2, calc_static_rdot3    s^(k) and the others at u
 *     HAS_F_GRAD                             whether the kernel can fit gradients
 *     F_GRAD_DIAG_SCALE                      -c^(rdot) at ||rdot_vec|| = 0
 *
 * ExpProfile and NoFGradProfile hold what most of them share. The formulas are inlined into the loops here, which take
 * the CPU's vector width, so they must have no branch but a ?: between two values, neither of which divides.
 */
#pragma once

#include <algorithm>  // std::min
#include <cstddef>    // std::ptrdiff_t

#include "gpflash/core/PerformanceConstants.hpp"  // PERF_EXP_CHUNK_LEN
#include "gpflash/core/Platform.hpp"              // GPFLASH_RESTRICT, GPFLASH_OMP_SIMD(_REDUCTION), GPFLASH_SIMD_CLONES
#include "gpflash/linear_algebra/VectorMath.hpp"  // fill_exp

namespace gpflash {
namespace kernel {

// A profile whose c^(k) is exp of its argument.
struct ExpProfile {
    static void fill_common_k_inplace(double* arg_ptr, const std::ptrdiff_t n_elem) {
        detail::fill_exp(arg_ptr, n_elem, arg_ptr);
    }
};

// A profile without c^(rdot2) and c^(rdot3). The loops compile their formulas but refuse to run them.
struct NoFGradProfile {
    static constexpr bool HAS_F_GRAD = false;
    static constexpr double F_GRAD_DIAG_SCALE = 0.0;
    static double calc_static_rdot2(const double /*u_val*/) { return 0.0; }
    static double calc_static_rdot3(const double /*u_val*/) { return 0.0; }
};

// Base with the methods of KernelBase that Profile's formulas give. Base says how the inputs map to ||rdot_vec||.
template <class Base, class Profile>
class ProfileLoops : public Base {
   public:
    void calc_kern_val_inplace(
            double* rdot_sq_norm_ptr, const std::ptrdiff_t n_elem, const double* hp_kern_extra_ptr) const final {
        fill_val_and_factors</*kNFactor=*/0>(
                rdot_sq_norm_ptr,
                n_elem,
                hp_kern_extra_ptr,
                /*kern_common_rdot_ptr_out=*/nullptr,
                /*kern_common_rdot2_ptr_out=*/nullptr,
                /*kern_common_rdot3_ptr_out=*/nullptr);
    }

    void calc_kern_val_and_common_rdot_inplace(
            double* rdot_sq_norm_ptr,
            const std::ptrdiff_t n_elem,
            const double* hp_kern_extra_ptr,
            double* kern_common_rdot_ptr_out) const final {
        fill_val_and_factors</*kNFactor=*/1>(
                rdot_sq_norm_ptr,
                n_elem,
                hp_kern_extra_ptr,
                kern_common_rdot_ptr_out,
                /*kern_common_rdot2_ptr_out=*/nullptr,
                /*kern_common_rdot3_ptr_out=*/nullptr);
    }

    void fill_kern_common_ratios(
            const double* rdot_sq_norm_ptr,
            const std::ptrdiff_t n_elem,
            const double* hp_kern_extra_ptr,
            double* ratio_rdot_ptr_out,
            double* ratio_rdot2_ptr_out,
            double* ratio_rdot3_ptr_out) const final {
        if (ratio_rdot2_ptr_out || ratio_rdot3_ptr_out) check_has_f_grad("fill_kern_common_ratios");
        if (ratio_rdot3_ptr_out)
            fill_ratios</*kNRatio=*/3>(
                    rdot_sq_norm_ptr,
                    n_elem,
                    hp_kern_extra_ptr,
                    ratio_rdot_ptr_out,
                    ratio_rdot2_ptr_out,
                    ratio_rdot3_ptr_out);
        else if (ratio_rdot2_ptr_out)
            fill_ratios</*kNRatio=*/2>(
                    rdot_sq_norm_ptr,
                    n_elem,
                    hp_kern_extra_ptr,
                    ratio_rdot_ptr_out,
                    ratio_rdot2_ptr_out,
                    /*ratio_rdot3_ptr_out=*/nullptr);
        else
            fill_ratios</*kNRatio=*/1>(
                    rdot_sq_norm_ptr,
                    n_elem,
                    hp_kern_extra_ptr,
                    ratio_rdot_ptr_out,
                    /*ratio_rdot2_ptr_out=*/nullptr,
                    /*ratio_rdot3_ptr_out=*/nullptr);
    }

    bool is_f_grad_capable() const final { return Profile::HAS_F_GRAD; }

    double calc_f_grad_diag_scale() const final {
        check_has_f_grad("calc_f_grad_diag_scale");
        return Profile::F_GRAD_DIAG_SCALE;
    }

    void calc_kern_val_and_common_rdot_with_f_grad_inplace(
            double* rdot_sq_norm_ptr,
            const std::ptrdiff_t n_elem,
            const double* hp_kern_extra_ptr,
            double* kern_common_rdot_ptr_out,
            double* kern_common_rdot2_ptr_out,
            double* kern_common_rdot3_ptr_out) const final {
        check_has_f_grad("calc_kern_val_and_common_rdot_with_f_grad_inplace");
        if (kern_common_rdot3_ptr_out)
            fill_val_and_factors</*kNFactor=*/3>(
                    rdot_sq_norm_ptr,
                    n_elem,
                    hp_kern_extra_ptr,
                    kern_common_rdot_ptr_out,
                    kern_common_rdot2_ptr_out,
                    kern_common_rdot3_ptr_out);
        else
            fill_val_and_factors</*kNFactor=*/2>(
                    rdot_sq_norm_ptr,
                    n_elem,
                    hp_kern_extra_ptr,
                    kern_common_rdot_ptr_out,
                    kern_common_rdot2_ptr_out,
                    /*kern_common_rdot3_ptr_out=*/nullptr);
    }

    double calc_mean_post_sum_with_f_grad(
            const double* rdot_sq_norm_ptr,
            const double* t_ptr,
            const std::ptrdiff_t n_elem,
            const double* hp_kern_extra_ptr,
            const double* lin_sol_val_ptr) const final {
        check_has_f_grad("calc_mean_post_sum_with_f_grad");
        return calc_mean_post_sum(rdot_sq_norm_ptr, t_ptr, n_elem, hp_kern_extra_ptr, lin_sol_val_ptr);
    }

    double calc_mean_post_sum_and_grad_factors_with_f_grad_inplace(
            double* rdot_sq_norm_in_q_out_ptr,
            double* t_in_kern_common_rdot_out_ptr,
            const std::ptrdiff_t n_elem,
            const double* hp_kern_extra_ptr,
            const double* lin_sol_val_ptr,
            double& q_sum_out) const final {
        check_has_f_grad("calc_mean_post_sum_and_grad_factors_with_f_grad_inplace");
        return calc_mean_post_sum_and_grad_factors(
                rdot_sq_norm_in_q_out_ptr,
                t_in_kern_common_rdot_out_ptr,
                n_elem,
                hp_kern_extra_ptr,
                lin_sol_val_ptr,
                q_sum_out);
    }

   private:
    void check_has_f_grad(const char* method_name) const {
        if (!Profile::HAS_F_GRAD) this->throw_f_grad_not_implemented(method_name);
    }

    // Every loop below but the ratios' works in chunks of PERF_EXP_CHUNK_LEN entries, whose exponentials are taken as
    // one array.
    GPFLASH_SIMD_CLONES static void fill_u_and_common_k(
            const Profile profile,
            const double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const std::ptrdiff_t n_elem,
            double* GPFLASH_RESTRICT u_ptr_out,
            double* GPFLASH_RESTRICT kern_common_k_ptr_out) {
        GPFLASH_OMP_SIMD
        for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) {
            const double u_val = profile.calc_u(rdot_sq_norm_ptr[i_elem]);
            u_ptr_out[i_elem] = u_val;
            kern_common_k_ptr_out[i_elem] = profile.calc_common_k_argument(u_val);
        }
        profile.fill_common_k_inplace(kern_common_k_ptr_out, n_elem);
    }

    // The kernel values and the first kNFactor of c^(rdot), c^(rdot2) and c^(rdot3).
    //
    // rdot_sq_norm_ptr memory: IN: ||rdot_vec||^2, OUT: kernel values
    template <int kNFactor>
    GPFLASH_SIMD_CLONES static void fill_val_and_factors(
            double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const std::ptrdiff_t n_elem,
            const double* hp_kern_extra_ptr,
            double* GPFLASH_RESTRICT kern_common_rdot_ptr_out,
            double* GPFLASH_RESTRICT kern_common_rdot2_ptr_out,
            double* GPFLASH_RESTRICT kern_common_rdot3_ptr_out) {
        const Profile profile(hp_kern_extra_ptr);
        double u_chunk[PERF_EXP_CHUNK_LEN];
        double kern_common_k_chunk[PERF_EXP_CHUNK_LEN];
        for (std::ptrdiff_t i_first = 0; i_first < n_elem; i_first += PERF_EXP_CHUNK_LEN) {
            const std::ptrdiff_t n_chunk = std::min(n_elem - i_first, PERF_EXP_CHUNK_LEN);
            fill_u_and_common_k(profile, rdot_sq_norm_ptr + i_first, n_chunk, u_chunk, kern_common_k_chunk);
            GPFLASH_OMP_SIMD
            for (std::ptrdiff_t i_chunk = 0; i_chunk < n_chunk; ++i_chunk) {
                const std::ptrdiff_t i_elem = i_first + i_chunk;
                const double u_val = u_chunk[i_chunk];
                const double kern_common_k = kern_common_k_chunk[i_chunk];
                rdot_sq_norm_ptr[i_elem] = profile.calc_static_k(u_val) * kern_common_k;
                if (kNFactor >= 1) kern_common_rdot_ptr_out[i_elem] = profile.calc_static_rdot(u_val) * kern_common_k;
                if (kNFactor >= 2) kern_common_rdot2_ptr_out[i_elem] = profile.calc_static_rdot2(u_val) * kern_common_k;
                if (kNFactor >= 3) kern_common_rdot3_ptr_out[i_elem] = profile.calc_static_rdot3(u_val) * kern_common_k;
            }
        }
    }

    // The first kNRatio of the factors over k, which leaves c^(k) out.
    template <int kNRatio>
    GPFLASH_SIMD_CLONES static void fill_ratios(
            const double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const std::ptrdiff_t n_elem,
            const double* hp_kern_extra_ptr,
            double* GPFLASH_RESTRICT ratio_rdot_ptr_out,
            double* GPFLASH_RESTRICT ratio_rdot2_ptr_out,
            double* GPFLASH_RESTRICT ratio_rdot3_ptr_out) {
        const Profile profile(hp_kern_extra_ptr);
        GPFLASH_OMP_SIMD
        for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) {
            const double u_val = profile.calc_u(rdot_sq_norm_ptr[i_elem]);
            const double inv_kern_static_k = 1.0 / profile.calc_static_k(u_val);
            ratio_rdot_ptr_out[i_elem] = profile.calc_static_rdot(u_val) * inv_kern_static_k;
            if (kNRatio >= 2) ratio_rdot2_ptr_out[i_elem] = profile.calc_static_rdot2(u_val) * inv_kern_static_k;
            if (kNRatio >= 3) ratio_rdot3_ptr_out[i_elem] = profile.calc_static_rdot3(u_val) * inv_kern_static_k;
        }
    }

    // sum_i ( k_i lin_sol_val_i - c^(rdot)_i t_i )
    GPFLASH_SIMD_CLONES static double calc_mean_post_sum(
            const double* GPFLASH_RESTRICT rdot_sq_norm_ptr,
            const double* GPFLASH_RESTRICT t_ptr,
            const std::ptrdiff_t n_elem,
            const double* hp_kern_extra_ptr,
            const double* GPFLASH_RESTRICT lin_sol_val_ptr) {
        const Profile profile(hp_kern_extra_ptr);
        double u_chunk[PERF_EXP_CHUNK_LEN];
        double kern_common_k_chunk[PERF_EXP_CHUNK_LEN];
        double mean_post_sum = 0.0;
        for (std::ptrdiff_t i_first = 0; i_first < n_elem; i_first += PERF_EXP_CHUNK_LEN) {
            const std::ptrdiff_t n_chunk = std::min(n_elem - i_first, PERF_EXP_CHUNK_LEN);
            fill_u_and_common_k(profile, rdot_sq_norm_ptr + i_first, n_chunk, u_chunk, kern_common_k_chunk);
            GPFLASH_OMP_SIMD_REDUCTION(+ : mean_post_sum)
            for (std::ptrdiff_t i_chunk = 0; i_chunk < n_chunk; ++i_chunk) {
                const double u_val = u_chunk[i_chunk];
                mean_post_sum += kern_common_k_chunk[i_chunk]
                        * (profile.calc_static_k(u_val) * lin_sol_val_ptr[i_first + i_chunk]
                           - profile.calc_static_rdot(u_val) * t_ptr[i_first + i_chunk]);
            }
        }
        return mean_post_sum;
    }

    // The same sum, with q_i = lin_sol_val_i c^(rdot)_i - c^(rdot2)_i t_i, its sum, and c^(rdot)_i.
    GPFLASH_SIMD_CLONES static double calc_mean_post_sum_and_grad_factors(
            double* GPFLASH_RESTRICT rdot_sq_norm_in_q_out_ptr,
            double* GPFLASH_RESTRICT t_in_kern_common_rdot_out_ptr,
            const std::ptrdiff_t n_elem,
            const double* hp_kern_extra_ptr,
            const double* GPFLASH_RESTRICT lin_sol_val_ptr,
            double& q_sum_out) {
        const Profile profile(hp_kern_extra_ptr);
        double u_chunk[PERF_EXP_CHUNK_LEN];
        double kern_common_k_chunk[PERF_EXP_CHUNK_LEN];
        double mean_post_sum = 0.0, q_sum = 0.0;
        for (std::ptrdiff_t i_first = 0; i_first < n_elem; i_first += PERF_EXP_CHUNK_LEN) {
            const std::ptrdiff_t n_chunk = std::min(n_elem - i_first, PERF_EXP_CHUNK_LEN);
            fill_u_and_common_k(profile, rdot_sq_norm_in_q_out_ptr + i_first, n_chunk, u_chunk, kern_common_k_chunk);
            GPFLASH_OMP_SIMD_REDUCTION(+ : mean_post_sum, q_sum)
            for (std::ptrdiff_t i_chunk = 0; i_chunk < n_chunk; ++i_chunk) {
                const std::ptrdiff_t i_elem = i_first + i_chunk;
                const double u_val = u_chunk[i_chunk];
                const double kern_common_k = kern_common_k_chunk[i_chunk];
                const double kern_static_rdot = profile.calc_static_rdot(u_val);
                const double lin_sol_val = lin_sol_val_ptr[i_elem];
                const double t_val = t_in_kern_common_rdot_out_ptr[i_elem];
                const double q_val =
                        kern_common_k * (kern_static_rdot * lin_sol_val - profile.calc_static_rdot2(u_val) * t_val);
                mean_post_sum +=
                        kern_common_k * (profile.calc_static_k(u_val) * lin_sol_val - kern_static_rdot * t_val);
                q_sum += q_val;
                rdot_sq_norm_in_q_out_ptr[i_elem] = q_val;
                t_in_kern_common_rdot_out_ptr[i_elem] = kern_static_rdot * kern_common_k;
            }
        }
        q_sum_out = q_sum;
        return mean_post_sum;
    }
};

}  // namespace kernel
}  // namespace gpflash
