/** Periodic.hpp -- periodic kernel: its feature map onto circles, and its derivatives. */
#pragma once

#include <armadillo>    // arma::mat, arma::vec
#include <cmath>        // std::cos, std::sin
#include <cstddef>      // std::ptrdiff_t
#include <random>       // std::mt19937_64, for draw_spectral_var
#include <type_traits>  // std::true_type

#include "gpflash/core/Platform.hpp"                  // GPFLASH_RESTRICT, GPFLASH_OMP_SIMD_REDUCTION
#include "gpflash/kernels/HpGradInputs.hpp"           // HpGradInputs
#include "gpflash/kernels/KernelStationaryFGrad.hpp"  // KernelStationaryFGrad
#include "gpflash/kernels/ProfileLoops.hpp"           // ProfileLoops
#include "gpflash/kernels/SqExpProfile.hpp"           // SqExpProfile

namespace gpflash {
namespace kernel {

// KernelStationaryFGrad.hpp's terms of the periodic kernel. With amp = hp_amplitude_l, theta = pi gamma_l r_l and the
// scaled features ydot = amp [cos, sin] of the phase 2 pi gamma_l (x_l - center_l), rdot_norm^2 is the sum over l of
// 4 amp^2 sin^2(theta), so
//
//     hr_l       = 2 pi gamma_l amp^2 sin(2 theta)
//     d_hr_d_r_l = (2 pi gamma_l)^2 amp^2 cos(2 theta)
//
// Its sine and cosine come from the two points' features by the angle-difference identities:
//
//     amp^2 sin(2 theta) = ydot_sin_i ydot_cos_j - ydot_cos_i ydot_sin_j
//     amp^2 cos(2 theta) = ydot_cos_i ydot_cos_j + ydot_sin_i ydot_sin_j
struct PeriodicHrTerms {
    using HasExtrasInHr = std::true_type;

    // d(2 theta_l)/d(r_l).
    static double calc_phase_per_r(const double hp_gamma) { return 2.0 * arma::datum::pi * hp_gamma; }

    // ydot_shared_ptr[i_feature shared_stride] is the feature of the point every pair shares. Its mirror image keeps
    // the cosine and negates the sine.
    class InputPairs {
       public:
        InputPairs(
                const arma::mat& Ydot_ntrain_nfeature_mat,
                const double* hp_gamma_ptr,
                const std::ptrdiff_t n_dim,
                const std::ptrdiff_t i_dim,
                const double* ydot_shared_ptr,
                const std::ptrdiff_t shared_stride,
                const double mirror_sign)
                : ydot_cos_ptr_(Ydot_ntrain_nfeature_mat.colptr(static_cast<arma::uword>(i_dim))),
                  ydot_sin_ptr_(Ydot_ntrain_nfeature_mat.colptr(static_cast<arma::uword>(n_dim + i_dim))),
                  ydot_cos_shared_(ydot_shared_ptr[i_dim * shared_stride]),
                  ydot_sin_shared_(mirror_sign * ydot_shared_ptr[(n_dim + i_dim) * shared_stride]),
                  phase_per_r_(calc_phase_per_r(hp_gamma_ptr[i_dim])) {}

        double calc_hr(const std::ptrdiff_t i_train) const {
            return phase_per_r_
                    * (ydot_sin_ptr_[i_train] * ydot_cos_shared_ - ydot_cos_ptr_[i_train] * ydot_sin_shared_);
        }
        double calc_d_hr_d_r(const std::ptrdiff_t i_train) const {
            return phase_per_r_ * phase_per_r_
                    * (ydot_cos_ptr_[i_train] * ydot_cos_shared_ + ydot_sin_ptr_[i_train] * ydot_sin_shared_);
        }
        double calc_rdot_sq(const std::ptrdiff_t i_train) const {
            const double rdot_cos = ydot_cos_ptr_[i_train] - ydot_cos_shared_;
            const double rdot_sin = ydot_sin_ptr_[i_train] - ydot_sin_shared_;
            return rdot_cos * rdot_cos + rdot_sin * rdot_sin;
        }

       private:
        const double* ydot_cos_ptr_;
        const double* ydot_sin_ptr_;
        double ydot_cos_shared_;
        double ydot_sin_shared_;
        double phase_per_r_;
    };

    // From the features before hp_amplitude scales them.
    template <bool kHasMirror>
    class HpPair : public InputDifference<kHasMirror> {
       public:
        HpPair(const HpGradInputs& hp_grad_inputs,
               const int idx_point_i,
               const int idx_point_j,
               const double* mirror_sign_ptr)
                : InputDifference<kHasMirror>(hp_grad_inputs, idx_point_i, idx_point_j, mirror_sign_ptr),
                  hp_gamma_ptr_(hp_grad_inputs.hp_gamma_vec.memptr()),
                  hp_amplitude_ptr_(hp_grad_inputs.hp_kern_extra_vec.memptr()),
                  y_i_ptr_(hp_grad_inputs.Y_ntrain_nfeature_mat.memptr() + idx_point_i),
                  y_j_ptr_(hp_grad_inputs.Y_ntrain_nfeature_mat.memptr() + idx_point_j),
                  sin_offset_(
                          static_cast<std::ptrdiff_t>(hp_grad_inputs.Y_ntrain_nfeature_mat.n_rows)
                          * static_cast<std::ptrdiff_t>(hp_grad_inputs.hp_gamma_vec.n_elem)),
                  n_train_(static_cast<std::ptrdiff_t>(hp_grad_inputs.Y_ntrain_nfeature_mat.n_rows)),
                  mirror_sign_ptr_(mirror_sign_ptr) {}

        double calc_hr(const int i_dim, const double /*r_dim*/) const {
            return calc_phase_per_r(hp_gamma_ptr_[i_dim]) * calc_amplitude_sq(i_dim) * calc_sin_2theta(i_dim);
        }
        double calc_d_hr_d_r(const int i_dim) const {
            const double phase_per_r = calc_phase_per_r(hp_gamma_ptr_[i_dim]);
            return phase_per_r * phase_per_r * calc_amplitude_sq(i_dim) * calc_cos_2theta(i_dim);
        }
        // Compiled but never called: only a kernel whose extras move its factors needs a pair's rdot_norm^2.
        double calc_rdot_sq(const int i_dim) const {
            return 2.0 * calc_amplitude_sq(i_dim) * (1.0 - calc_cos_2theta(i_dim));
        }

        // The derivative of 2 theta in gamma is 2 pi r, and hr and d_hr_d_r are proportional to amp^2. For input l:
        //
        //     h^(gamma,l) = r hr / gamma
        //     d(hr)/d(gamma)       = hr / gamma + r d_hr_d_r / gamma
        //     d(d_hr_d_r)/d(gamma) = 2 d_hr_d_r / gamma - (2 pi gamma)^2 r hr / gamma
        //
        //     h^(amp,l) = 2 amp (1 - cos(2 theta))
        //     d(hr)/d(amp)       = 2 hr / amp
        //     d(d_hr_d_r)/d(amp) = 2 d_hr_d_r / amp
        void add_hp_grad(
                const int i_dim,
                const double r_dim,
                const double A_val,
                const double A_hr,
                const double A_d_hr_d_r,
                double* d_mll_d_hp_gamma_ptr,
                double* d_mll_d_hp_kern_extra_ptr) const {
            const double two_pi = 2.0 * arma::datum::pi;
            const double phase_per_r = calc_phase_per_r(hp_gamma_ptr_[i_dim]);
            const double hp_amplitude = hp_amplitude_ptr_[i_dim];
            const double sin_2theta = calc_sin_2theta(i_dim);
            const double cos_2theta = calc_cos_2theta(i_dim);
            const double amplitude_sq = calc_amplitude_sq(i_dim);
            const double hr_over_hp_gamma = two_pi * amplitude_sq * sin_2theta;
            const double d_hr_d_r_over_hp_gamma = two_pi * phase_per_r * amplitude_sq * cos_2theta;
            d_mll_d_hp_gamma_ptr[i_dim] += A_val * (r_dim * hr_over_hp_gamma)
                    + A_hr * (hr_over_hp_gamma + r_dim * d_hr_d_r_over_hp_gamma)
                    + A_d_hr_d_r
                            * (2.0 * d_hr_d_r_over_hp_gamma - r_dim * (phase_per_r * phase_per_r) * hr_over_hp_gamma);
            if (d_mll_d_hp_kern_extra_ptr)
                d_mll_d_hp_kern_extra_ptr[i_dim] += 2.0 * hp_amplitude
                        * (A_val * (1.0 - cos_2theta) + A_hr * (phase_per_r * sin_2theta)
                           + A_d_hr_d_r * (phase_per_r * phase_per_r * cos_2theta));
        }

       private:
        double calc_amplitude_sq(const int i_dim) const { return hp_amplitude_ptr_[i_dim] * hp_amplitude_ptr_[i_dim]; }
        double calc_y_sin_j(const int i_dim) const {
            const double y_sin_j = y_j_ptr_[sin_offset_ + i_dim * n_train_];
            return kHasMirror ? mirror_sign_ptr_[i_dim] * y_sin_j : y_sin_j;
        }
        double calc_sin_2theta(const int i_dim) const {
            return y_i_ptr_[sin_offset_ + i_dim * n_train_] * y_j_ptr_[i_dim * n_train_]
                    - y_i_ptr_[i_dim * n_train_] * calc_y_sin_j(i_dim);
        }
        double calc_cos_2theta(const int i_dim) const {
            return y_i_ptr_[i_dim * n_train_] * y_j_ptr_[i_dim * n_train_]
                    + y_i_ptr_[sin_offset_ + i_dim * n_train_] * calc_y_sin_j(i_dim);
        }

        const double* hp_gamma_ptr_;
        const double* hp_amplitude_ptr_;
        const double* y_i_ptr_;  // point i's row of Y_ntrain_nfeature_mat, a feature every n_train_ entries
        const double* y_j_ptr_;
        std::ptrdiff_t sin_offset_;  // from an input's cosine to its sine
        std::ptrdiff_t n_train_;
        const double* mirror_sign_ptr_;
    };

    static double calc_d_hr_d_r_at_zero(
            const double hp_gamma, const double* hp_amplitude_ptr, const std::ptrdiff_t i_dim) {
        const double scaled_phase_per_r = calc_phase_per_r(hp_gamma) * hp_amplitude_ptr[i_dim];
        return scaled_phase_per_r * scaled_phase_per_r;
    }
    static double calc_d2_hr_d_r_d_hp_gamma_at_zero(
            const double hp_gamma, const double* hp_amplitude_ptr, const std::ptrdiff_t i_dim) {
        const double hp_amplitude = hp_amplitude_ptr[i_dim];
        return 4.0 * arma::datum::pi * calc_phase_per_r(hp_gamma) * hp_amplitude * hp_amplitude;
    }
    static double calc_d2_hr_d_r_d_hp_kern_extra_at_zero(
            const double hp_gamma, const double* hp_amplitude_ptr, const std::ptrdiff_t i_dim) {
        const double phase_per_r = calc_phase_per_r(hp_gamma);
        return 2.0 * phase_per_r * phase_per_r * hp_amplitude_ptr[i_dim];
    }

    // hr_vec at r_vec = x' - x_i is linear in ydot', so hr_vec . lin_sol_der = ydot' . b_i, and ydot_i . b_i = 0.
    GPFLASH_SIMD_CLONES static void fill_mean_post_b(
            const arma::mat& Ydot_npoint_nfeature_mat,
            const arma::vec& hp_gamma_vec,
            const int i_dim,
            const double* GPFLASH_RESTRICT lin_sol_der_ptr,
            const std::ptrdiff_t lin_sol_stride,
            const std::ptrdiff_t n_point_w_der,
            double* b_ptr_out,
            const std::ptrdiff_t feature_stride) {
        const arma::uword idx_cos = static_cast<arma::uword>(i_dim);
        const arma::uword idx_sin = hp_gamma_vec.n_elem + idx_cos;
        const double phase_per_r = calc_phase_per_r(hp_gamma_vec(idx_cos));
        const double* GPFLASH_RESTRICT ydot_cos_ptr = Ydot_npoint_nfeature_mat.colptr(idx_cos);
        const double* GPFLASH_RESTRICT ydot_sin_ptr = Ydot_npoint_nfeature_mat.colptr(idx_sin);
        double* GPFLASH_RESTRICT b_cos_ptr = b_ptr_out + static_cast<std::ptrdiff_t>(idx_cos) * feature_stride;
        double* GPFLASH_RESTRICT b_sin_ptr = b_ptr_out + static_cast<std::ptrdiff_t>(idx_sin) * feature_stride;
        GPFLASH_OMP_SIMD
        for (std::ptrdiff_t i_point = 0; i_point < n_point_w_der; ++i_point) {
            const double scaled_lin_sol_der = phase_per_r * lin_sol_der_ptr[i_point * lin_sol_stride];
            b_cos_ptr[i_point] = -scaled_lin_sol_der * ydot_sin_ptr[i_point];
            b_sin_ptr[i_point] = scaled_lin_sol_der * ydot_cos_ptr[i_point];
        }
    }
    // sum_i q_i hr_l, of which each term is a product of the query and the point: q_sum is not read.
    static double calc_q_hr_sum(
            const double hp_gamma,
            const double* ydot_post_ptr,
            const double /*q_sum*/,
            const double* q_ydot_sum_ptr,
            const int i_dim,
            const int n_dim) {
        return calc_phase_per_r(hp_gamma)
                * (ydot_post_ptr[n_dim + i_dim] * q_ydot_sum_ptr[i_dim]
                   - ydot_post_ptr[i_dim] * q_ydot_sum_ptr[n_dim + i_dim]);
    }
};

// k = exp(-2 sum_d hp_amplitude_d^2 sin^2(theta_d)),   theta_d = pi hp_gamma_d r_d,   r_d = x_id - x_jd.
//
// In raw x that sum is no function of the scaled distance. Placing each coordinate on a circle of radius
// hp_amplitude_d, at the per-point phase 2 pi hp_gamma_d x_d, makes it one: k = exp(-0.5 ||rdot_vec||^2), so the
// formulas are the squared exponential's. The feature map and the derivatives through it (PeriodicHrTerms) are the
// kernel's own.
class Periodic final : public ProfileLoops<KernelStationaryFGrad<PeriodicHrTerms>, SqExpProfile> {
   public:
    const char* kernel_name() const override { return "periodic"; }
    KernelId kernel_id() const override { return KernelId::Periodic; }

    bool is_symmetrizable() const override { return true; }

    // Negating x_d keeps its cosine axis, row d, and negates its sine axis, row n_dim + d.
    arma::vec calc_feature_mirror_sign_vec(const arma::vec& mirror_sign_vec) const override {
        return arma::join_cols(arma::ones<arma::vec>(mirror_sign_vec.n_elem), mirror_sign_vec);
    }

    // On the circles this is the squared exponential, whose lambda is 1.
    double draw_spectral_var(std::mt19937_64& /*rng*/, const double* /*hp_kern_extra_ptr*/) const override {
        return 1.0;
    }

    // One amplitude per input dimension.
    int n_hp_kern_extra(const int n_dim_input) const override { return n_dim_input; }

    // One cosine and one sine axis per input dimension.
    int calc_n_feature(const int n_dim_input) const override { return 2 * n_dim_input; }

    // ── Seeding this kernel's fit ─────────────────────────────────────────────
    // hp_gamma is an inverse period and the MLL is multimodal in it, so the shared start 1 / stddev(X_d) is
    // meaningless and sampling the whole bound range wastes restarts.
    OptzSeeding calc_optz_seeding(const arma::mat& X_ndim_ntrain_mat) const override {
        const arma::vec data_range_vec = calc_data_range_vec(X_ndim_ntrain_mat);

        OptzSeeding optz_seeding;
        // One period across the data: a longer one cannot be identified from it.
        optz_seeding.hp_gamma_start_vec = calc_inv_period_vec(data_range_vec, 1.0);
        optz_seeding.hp_gamma_sample_lb_vec = optz_seeding.hp_gamma_start_vec;
        optz_seeding.hp_gamma_sample_ub_vec = calc_inv_period_vec(data_range_vec, SAMPLE_N_PERIOD_ACROSS_DATA_MAX);
        optz_seeding.hp_kern_extra_sample_factor = SAMPLE_HP_AMPLITUDE_FACTOR;

        return optz_seeding;
    }

    // ── The points, once each coordinate is on a circle ───────────────────────
    // Y: rows d and n_dim + d hold dimension d's cosine and sine axes at the per-point phase
    // 2 pi hp_gamma_d (x_d - x_center_d).
    arma::mat calc_feature_points_mat(
            const arma::mat& X_ndim_npoint_mat,
            const arma::vec& x_center_vec,
            const arma::vec& hp_gamma_vec,
            const arma::vec& /*hp_amplitude_vec*/) const override {
        const int n_dim = static_cast<int>(X_ndim_npoint_mat.n_rows);
        const int n_point = static_cast<int>(X_ndim_npoint_mat.n_cols);
        arma::mat Y_nfeature_npoint_mat(2 * n_dim, n_point, arma::fill::none);  // every entry is written below

        for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
            const double phase_per_x = 2.0 * arma::datum::pi * hp_gamma_vec(i_dim);
            const double x_center = x_center_vec(i_dim);
            for (int i_point = 0; i_point < n_point; ++i_point) {
                const double phase = phase_per_x * (X_ndim_npoint_mat(i_dim, i_point) - x_center);
                // The std:: pair, which GCC joins into one sincos call: this loop does not vectorize.
                Y_nfeature_npoint_mat(i_dim, i_point) = std::cos(phase);
                Y_nfeature_npoint_mat(n_dim + i_dim, i_point) = std::sin(phase);
            }
        }

        return Y_nfeature_npoint_mat;
    }

    // Ydot: those features scaled by hp_amplitude in place, so the scaling costs no second matrix. Both axes of
    // dimension d take the amplitude hp_amplitude_d, so the scale vector repeats it across the cosine and sine axes.
    arma::mat calc_scaled_feature_points_mat(
            const arma::mat& X_ndim_npoint_mat,
            const arma::vec& x_center_vec,
            const arma::vec& hp_gamma_vec,
            const arma::vec& hp_amplitude_vec) const override {
        arma::mat Ydot_nfeature_npoint_mat =
                calc_feature_points_mat(X_ndim_npoint_mat, x_center_vec, hp_gamma_vec, hp_amplitude_vec);
        Ydot_nfeature_npoint_mat.each_col() %= arma::join_cols(hp_amplitude_vec, hp_amplitude_vec);

        return Ydot_nfeature_npoint_mat;
    }

    // Single-point counterpart to the two above, fused: same phase, same hp_amplitude scaling, written straight
    // into the (2 n_dim) result so the one-query path allocates nothing rectangular. Must produce the same
    // features as the matrix forms above, since the single- and batch-query paths must agree.
    arma::vec calc_scaled_feature_point_vec(
            const arma::vec& x_ndim_vec,
            const arma::vec& x_center_vec,
            const arma::vec& hp_gamma_vec,
            const arma::vec& hp_amplitude_vec) const override {
        const int n_dim = static_cast<int>(x_ndim_vec.n_elem);
        arma::vec ydot_nfeature_vec(2 * n_dim, arma::fill::none);  // every entry is written below
        for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
            const double phase =
                    2.0 * arma::datum::pi * hp_gamma_vec(i_dim) * (x_ndim_vec(i_dim) - x_center_vec(i_dim));
            const double hp_amplitude = hp_amplitude_vec(i_dim);
            ydot_nfeature_vec(i_dim) = hp_amplitude * std::cos(phase);
            ydot_nfeature_vec(n_dim + i_dim) = hp_amplitude * std::sin(phase);
        }

        return ydot_nfeature_vec;
    }

    // ── The MLL gradient ──────────────────────────────────────────────────────
    // alpha = gamma and alpha = amp, the hp_amplitude, both accumulated in one pass over [idx_b_begin, idx_b_end), with
    // A_ptr already carrying c^(rdot):
    //
    //     sum_row_a = sum_b A_ab h^(gamma,l)_ab   into d_mll_d_hp_gamma_ptr
    //     sum_row_a = sum_b A_ab h^(amp,l)_ab     into d_mll_d_hp_kern_extra_ptr
    //
    //     h^(gamma,l) = 2 pi hp_amplitude_l^2 r_l sin(2 theta_l),   h^(amp,l) = 4 hp_amplitude_l sin^2(theta_l)
    //
    // from the two points' stored cosines and sines, calling no trigonometric function (PeriodicHrTerms). This kernel
    // always declares hp_amplitude, so the caller always provides d_mll_d_hp_kern_extra_ptr.
    void add_hp_grad_contribution(
            const HpGradInputs& hp_grad_inputs,
            const int idx_a,
            const int idx_b_begin,
            const int idx_b_end,
            const double* A_ptr,
            const double* mirror_sign_ptr,
            double* d_mll_d_hp_gamma_ptr,
            double* d_mll_d_hp_kern_extra_ptr) const override {
        if (mirror_sign_ptr)
            add_hp_gamma_and_amplitude_grad_contribution</*kHasMirror=*/true>(
                    hp_grad_inputs,
                    idx_a,
                    idx_b_begin,
                    idx_b_end,
                    A_ptr,
                    mirror_sign_ptr,
                    d_mll_d_hp_gamma_ptr,
                    d_mll_d_hp_kern_extra_ptr);
        else
            add_hp_gamma_and_amplitude_grad_contribution</*kHasMirror=*/false>(
                    hp_grad_inputs,
                    idx_a,
                    idx_b_begin,
                    idx_b_end,
                    A_ptr,
                    nullptr,
                    d_mll_d_hp_gamma_ptr,
                    d_mll_d_hp_kern_extra_ptr);
    }

   private:
    // Both sums over [idx_b_begin, idx_b_end), the second point mirrored where kHasMirror is set: negating x_bl keeps
    // its cosine and negates its sine, so only the sine and the separation take the sign. The mirror is a
    // template parameter so the unmirrored path carries none of its arithmetic.
    template <bool kHasMirror>
    GPFLASH_SIMD_CLONES static void add_hp_gamma_and_amplitude_grad_contribution(
            const HpGradInputs& hp_grad_inputs,
            const int idx_a,
            const int idx_b_begin,
            const int idx_b_end,
            const double* GPFLASH_RESTRICT A_ptr,
            const double* GPFLASH_RESTRICT mirror_sign_ptr,
            double* GPFLASH_RESTRICT d_mll_d_hp_gamma_ptr,
            double* GPFLASH_RESTRICT d_mll_d_hp_kern_extra_ptr) {
        const int n_dim = static_cast<int>(hp_grad_inputs.X_ntrain_ndim_mat.n_cols);
        const int n_pair = idx_b_end - idx_b_begin;

        // One hp_gamma and one hp_amplitude per dimension, from its raw column and its cosine and sine columns.
        for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
            const double* GPFLASH_RESTRICT x_dim_ptr = hp_grad_inputs.X_ntrain_ndim_mat.colptr(i_dim);
            const double* GPFLASH_RESTRICT cos_ptr = hp_grad_inputs.Y_ntrain_nfeature_mat.colptr(i_dim);
            const double* GPFLASH_RESTRICT sin_ptr = hp_grad_inputs.Y_ntrain_nfeature_mat.colptr(n_dim + i_dim);
            const double x_a = x_dim_ptr[idx_a];
            const double cos_a = cos_ptr[idx_a];
            const double sin_a = sin_ptr[idx_a];
            const double mirror_sign = kHasMirror ? mirror_sign_ptr[i_dim] : 1.0;

            // The two per-dimension constants the factors carry.
            const double four_hp_amplitude = 4.0 * hp_grad_inputs.hp_kern_extra_vec(i_dim);
            const double two_pi_hp_amplitude_sq = 2.0 * arma::datum::pi * hp_grad_inputs.hp_kern_extra_vec(i_dim)
                    * hp_grad_inputs.hp_kern_extra_vec(i_dim);

            double sum_row_a_hp_amplitude = 0.0, sum_row_a_hp_gamma = 0.0;
            GPFLASH_OMP_SIMD_REDUCTION(+ : sum_row_a_hp_amplitude, sum_row_a_hp_gamma)
            for (int i_pair = 0; i_pair < n_pair; ++i_pair) {
                const int idx_b = idx_b_begin + i_pair;

                // sin(2 theta) and cos(2 theta) of the phase difference, from the two points' cosine and sine.
                const double sin_b = kHasMirror ? mirror_sign * sin_ptr[idx_b] : sin_ptr[idx_b];
                const double x_b = kHasMirror ? mirror_sign * x_dim_ptr[idx_b] : x_dim_ptr[idx_b];
                const double cos_2theta = cos_ptr[idx_b] * cos_a + sin_b * sin_a;
                const double sin_2theta = sin_b * cos_a - cos_ptr[idx_b] * sin_a;
                const double r_dim = x_b - x_a;
                const double sin_sq_theta = 0.5 * (1.0 - cos_2theta);

                sum_row_a_hp_amplitude += A_ptr[i_pair] * (four_hp_amplitude * sin_sq_theta);
                sum_row_a_hp_gamma += A_ptr[i_pair] * (two_pi_hp_amplitude_sq * r_dim * sin_2theta);
            }
            d_mll_d_hp_gamma_ptr[i_dim] += sum_row_a_hp_gamma;
            d_mll_d_hp_kern_extra_ptr[i_dim] += sum_row_a_hp_amplitude;
        }
    }

    // Restart sampling spans from one period across the data up to this many periods across it. A period longer
    // than the data range gives a near-constant kernel that cannot be identified; far shorter and it aliases.
    static constexpr double SAMPLE_N_PERIOD_ACROSS_DATA_MAX = 20.0;
    // Amplitudes are sampled within this factor either side of their start, not across the whole constraint region.
    static constexpr double SAMPLE_HP_AMPLITUDE_FACTOR = 3.0;

    // Per-dimension data range; a constant dimension falls back to 1.
    static arma::vec calc_data_range_vec(const arma::mat& X_ndim_ntrain_mat) {
        const int n_dim = static_cast<int>(X_ndim_ntrain_mat.n_rows);
        arma::vec data_range_vec(n_dim);
        for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
            const double data_range = arma::range(X_ndim_ntrain_mat.row(i_dim));
            data_range_vec(i_dim) = (data_range > 0.0) ? data_range : 1.0;
        }

        return data_range_vec;
    }

    // n_period_across_data periods across each dimension's range.
    static arma::vec calc_inv_period_vec(const arma::vec& data_range_vec, const double n_period_across_data) {
        return n_period_across_data / data_range_vec;
    }
};

}  // namespace kernel
}  // namespace gpflash
