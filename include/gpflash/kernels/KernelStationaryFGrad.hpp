/**
 * KernelStationaryFGrad.hpp -- the chain rules through a stationary kernel's scaled points, as the KernelBase methods
 * such a kernel does not write: the posterior gradient's, for every model, and a gradient-enhanced model's.
 *
 * KernelBase.hpp defines K_blk(i, j) from two parts. The factors c^(rdot), c^(rdot2) and c^(rdot3) are the kernel's, in
 * calc_kern_val_and_common_rdot_with_f_grad_inplace. hr_vec, the chain-rule factor h^(r,l) that KernelBase.hpp defines,
 * and its derivative d_hr_d_r_vec depend on how the inputs map to the scaled points, and are the template parameter's,
 * HrTerms.
 *
 * RadialHrTerms (KernelRadial.hpp) and PeriodicHrTerms (Periodic.hpp) define, with calc_hr for hr_l and calc_d_hr_d_r
 * for d_hr_d_r_l:
 *
 *     InputPairs             one input's terms at the pairs of one point with each training point
 *     HpPair                 one pair's terms in every input, and the share of a hyperparameter gradient in each
 *     calc_d_hr_d_r_at_zero  d_hr_d_r_l at r_vec = 0, for K's diagonal
 *     calc_d2_hr_d_r_d_hp_gamma_at_zero, calc_d2_hr_d_r_d_hp_kern_extra_at_zero
 *                            its derivatives in the hyperparameters of input l
 *     fill_mean_post_b       what the posterior mean reads in place of k_*
 *     calc_q_hr_sum          the posterior gradient's sum of q_i hr_l over the training points
 *     HasExtrasInHr          std::true_type where the kernel's extras move hr_vec rather than the factors
 */
#pragma once

#include <algorithm>  // std::copy_n, std::fill_n
#include <armadillo>  // arma::mat, arma::vec, arma::rowvec
#include <cstddef>    // std::ptrdiff_t
#include <utility>    // std::move

#include "gpflash/core/PerformanceConstants.hpp"     // PERF_OMP_POST_ENTRY_PER_THREAD
#include "gpflash/core/Platform.hpp"                 // GPFLASH_RESTRICT, GPFLASH_OMP_SIMD
#include "gpflash/core/ThreadLimit.hpp"              // calc_n_thread_post_batch
#include "gpflash/kernels/HpGradInputs.hpp"          // HpGradInputs
#include "gpflash/kernels/KernelStationary.hpp"      // KernelStationary
#include "gpflash/linear_algebra/InnerProducts.hpp"  // clamp_sq_dist

namespace gpflash {
namespace kernel {

// r_vec = x_i - x_j, or x_i - S x_j with a mirror, of one pair of training points. HrTerms::HpPair derives from it.
template <bool kHasMirror>
class InputDifference {
   public:
    double calc_r(const int i_dim) const {
        return x_i_ptr_[i_dim] - (kHasMirror ? mirror_sign_ptr_[i_dim] * x_j_ptr_[i_dim] : x_j_ptr_[i_dim]);
    }

   protected:
    InputDifference(
            const HpGradInputs& hp_grad_inputs,
            const int idx_point_i,
            const int idx_point_j,
            const double* mirror_sign_ptr)
            : x_i_ptr_(hp_grad_inputs.X_ndim_ntrain_mat_ptr->colptr(idx_point_i)),
              x_j_ptr_(hp_grad_inputs.X_ndim_ntrain_mat_ptr->colptr(idx_point_j)),
              mirror_sign_ptr_(mirror_sign_ptr) {}

   private:
    const double* x_i_ptr_;
    const double* x_j_ptr_;
    const double* mirror_sign_ptr_;
};

template <class HrTerms>
class KernelStationaryFGrad : public KernelStationary {
   public:
    // The fill takes direct differences of the scaled points, not the polarization identity: the blocks need rdot_vec
    // itself, so the differences are free, and they lose no digits to cancellation.
    //
    // buffer_ptr is unqualified since K and the factor runs share it, and so are the pointers to the runs. Only a
    // pointer into a part of the buffer or of scratch_ptr that no other pointer here reaches is qualified.
    void calc_kmat_point_column_with_f_grad_inplace(
            const KernMatRowLayout& kern_mat_row_layout,
            const arma::mat& Ydot_ntrain_nfeature_mat,
            const arma::vec& hp_gamma_vec,
            const int idx_point_col,
            const double* hp_kern_extra_ptr,
            double* buffer_ptr,
            double* scratch_ptr,
            const bool store_hp_grad_factors) const final {
        const std::ptrdiff_t n_train = static_cast<std::ptrdiff_t>(Ydot_ntrain_nfeature_mat.n_rows);
        const std::ptrdiff_t n_row_per_point_w_der = kern_mat_row_layout.n_row_per_point_w_der();
        const std::ptrdiff_t n_row = kern_mat_row_layout.n_row();
        const std::ptrdiff_t n_der = kern_mat_row_layout.n_der;
        const std::ptrdiff_t n_below = n_train - 1 - idx_point_col;
        const std::ptrdiff_t idx_row_point_col = kern_mat_row_layout.idx_val_row(idx_point_col);
        const std::ptrdiff_t idx_col_factor = kern_mat_row_layout.idx_col_factor(idx_point_col);

        if (!kern_mat_row_layout.is_point_w_der(idx_point_col)) {
            // No point below has derivatives either, so the column is a gradient-free model's.
            double* GPFLASH_RESTRICT diag_ptr = buffer_ptr + idx_row_point_col * n_row + idx_row_point_col;
            double* GPFLASH_RESTRICT val_col_ptr = diag_ptr + 1;
            diag_ptr[0] = 1.0;
            fill_hr_and_rdot_sq_norm(
                    Ydot_ntrain_nfeature_mat,
                    hp_gamma_vec.memptr(),
                    static_cast<std::ptrdiff_t>(hp_gamma_vec.n_elem),
                    Ydot_ntrain_nfeature_mat.memptr() + idx_point_col,
                    /*shared_stride=*/n_train,
                    /*mirror_sign_ptr=*/nullptr,
                    /*idx_point_first=*/idx_point_col + 1,
                    /*hr_input_map=*/DerInputMap(),
                    /*hr_ptr=*/nullptr,
                    val_col_ptr);
            if (store_hp_grad_factors)
                calc_kern_val_and_common_rdot_inplace(
                        val_col_ptr, n_below, hp_kern_extra_ptr, buffer_ptr + idx_col_factor * n_row);
            else
                calc_kern_val_inplace(val_col_ptr, n_below, hp_kern_extra_ptr);
            return;
        }
        const DerInputMap der_input_map = kern_mat_row_layout.der_input_map();
        const std::ptrdiff_t n_below_w_der = kern_mat_row_layout.n_train_w_der - 1 - idx_point_col;
        const std::ptrdiff_t n_below_val_only = n_below - n_below_w_der;

        // The diagonal block's lower triangle: k(x, x) = 1, then each derivative row's variance, zero elsewhere.
        const double f_grad_diag_scale = calc_f_grad_diag_scale();
        double* point_col_ptr = buffer_ptr + idx_row_point_col * n_row;
        double* GPFLASH_RESTRICT diag_val_col_ptr = point_col_ptr + idx_row_point_col;
        diag_val_col_ptr[0] = 1.0;
        std::fill_n(diag_val_col_ptr + 1, n_der, 0.0);
        for (std::ptrdiff_t i_der = 0; i_der < n_der; ++i_der) {
            const int idx_dim = der_input_map.idx_dim(static_cast<int>(i_der));
            double* GPFLASH_RESTRICT diag_der_col_ptr = point_col_ptr + (1 + i_der) * n_row + idx_row_point_col;
            diag_der_col_ptr[1 + i_der] = f_grad_diag_scale
                    * HrTerms::calc_d_hr_d_r_at_zero(hp_gamma_vec(idx_dim), hp_kern_extra_ptr, idx_dim);
            std::fill_n(diag_der_col_ptr + 2 + i_der, n_der - 1 - i_der, 0.0);
        }
        if (n_below == 0) return;

        // hr_vec per pair, then the squared scaled distance and the factors. Stored factors are written where
        // the MLL gradient reads them.
        double* GPFLASH_RESTRICT hr_ptr = scratch_ptr;
        double* GPFLASH_RESTRICT kern_val_ptr = scratch_ptr + n_der * n_below;
        double* kern_common_rdot_ptr = scratch_ptr + (n_der + 1) * n_below;
        double* kern_common_rdot2_ptr = scratch_ptr + (n_der + 2) * n_below;
        double* kern_common_rdot3_ptr = nullptr;
        if (store_hp_grad_factors) {
            kern_common_rdot_ptr = buffer_ptr + idx_col_factor * n_row;
            kern_common_rdot3_ptr = buffer_ptr + idx_col_factor * n_row + n_below;
            kern_common_rdot2_ptr = buffer_ptr + (idx_col_factor + 1) * n_row;
        }

        fill_hr_and_rdot_sq_norm(
                Ydot_ntrain_nfeature_mat,
                hp_gamma_vec.memptr(),
                static_cast<std::ptrdiff_t>(hp_gamma_vec.n_elem),
                Ydot_ntrain_nfeature_mat.memptr() + idx_point_col,
                /*shared_stride=*/n_train,
                /*mirror_sign_ptr=*/nullptr,
                /*idx_point_first=*/idx_point_col + 1,
                der_input_map,
                hr_ptr,
                kern_val_ptr);
        calc_kern_val_and_common_rdot_with_f_grad_inplace(
                kern_val_ptr,
                n_below_w_der,
                hp_kern_extra_ptr,
                kern_common_rdot_ptr,
                kern_common_rdot2_ptr,
                kern_common_rdot3_ptr);
        calc_kern_val_and_common_rdot_with_f_grad_inplace(
                kern_val_ptr + n_below_w_der,
                n_below_val_only,
                hp_kern_extra_ptr,
                kern_common_rdot_ptr + n_below_w_der,
                kern_common_rdot2_ptr + n_below_w_der,
                nullptr);

        // The blocks below, one buffer column at a time, so the stores stream down each column: the points with
        // derivatives, then the others, one row each. The value column:
        double* GPFLASH_RESTRICT val_col_ptr = point_col_ptr + idx_row_point_col + n_row_per_point_w_der;
        for (std::ptrdiff_t i_below = 0; i_below < n_below_w_der; ++i_below) {
            const double* GPFLASH_RESTRICT hr_pair_ptr = hr_ptr + i_below * n_der;
            const double kern_common_rdot = kern_common_rdot_ptr[i_below];
            val_col_ptr[0] = kern_val_ptr[i_below];
            GPFLASH_OMP_SIMD
            for (std::ptrdiff_t i_der = 0; i_der < n_der; ++i_der)
                val_col_ptr[1 + i_der] = kern_common_rdot * hr_pair_ptr[i_der];
            val_col_ptr += n_row_per_point_w_der;
        }
        std::copy_n(kern_val_ptr + n_below_w_der, n_below_val_only, val_col_ptr);

        // The columns of the derivatives.
        for (std::ptrdiff_t i_der_col = 0; i_der_col < n_der; ++i_der_col) {
            const typename HrTerms::InputPairs input_pairs = make_train_input_pairs(
                    Ydot_ntrain_nfeature_mat,
                    hp_gamma_vec,
                    der_input_map.idx_dim(static_cast<int>(i_der_col)),
                    idx_point_col,
                    /*mirror_sign=*/1.0);
            double* GPFLASH_RESTRICT der_col_ptr =
                    point_col_ptr + (1 + i_der_col) * n_row + idx_row_point_col + n_row_per_point_w_der;
            for (std::ptrdiff_t i_below = 0; i_below < n_below_w_der; ++i_below) {
                const double* GPFLASH_RESTRICT hr_pair_ptr = hr_ptr + i_below * n_der;
                const double hr_col = hr_pair_ptr[i_der_col];
                const double kern_common_rdot = kern_common_rdot_ptr[i_below];
                const double minus_rdot2_hr_col = -kern_common_rdot2_ptr[i_below] * hr_col;
                der_col_ptr[0] = -kern_common_rdot * hr_col;
                GPFLASH_OMP_SIMD
                for (std::ptrdiff_t i_der = 0; i_der < n_der; ++i_der)
                    der_col_ptr[1 + i_der] = minus_rdot2_hr_col * hr_pair_ptr[i_der];
                der_col_ptr[1 + i_der_col] -= kern_common_rdot * input_pairs.calc_d_hr_d_r(idx_point_col + 1 + i_below);
                der_col_ptr += n_row_per_point_w_der;
            }
            for (std::ptrdiff_t i_val_only = 0; i_val_only < n_below_val_only; ++i_val_only) {
                const std::ptrdiff_t i_below = n_below_w_der + i_val_only;
                der_col_ptr[i_val_only] = -kern_common_rdot_ptr[i_below] * hr_ptr[i_below * n_der + i_der_col];
            }
        }
    }

    // Adds <adjoint_blk, d(K_blk)/d(gamma_l)>_F, every l formed at once in O(n_dim^2), and the kernel's extras' share.
    // K_blk depends on gamma_l through its factors, hr_l and d_hr_d_r_l, and the chain rule moves each factor one step
    // along its series:
    //
    //     d(k)/d(gamma_l)         = h^(gamma,l) c^(rdot)
    //     d(c^(rdot))/d(gamma_l)  = h^(gamma,l) c^(rdot2)
    //     d(c^(rdot2))/d(gamma_l) = h^(gamma,l) c^(rdot3)
    //
    // A_val gathers the terms on h^(gamma,l). It is the A of add_hp_grad_contribution, adjoint_val_val c^(rdot) with no
    // derivative rows. With adjoint_diff_vec = adjoint_grad_val_vec - adjoint_val_grad_vec and adjoint_sym_prod_vec =
    // (Adjoint_grad_grad_mat + Adjoint_grad_grad_mat^T) hr_vec, the derivative in gamma_l is
    //
    //     A_val h^(gamma,l) + A_hr_l d(hr_l)/d(gamma_l) + A_d_hr_d_r_l d(d_hr_d_r_l)/d(gamma_l)
    //
    //     A_hr_l       = c^(rdot) adjoint_diff_l - c^(rdot2) adjoint_sym_prod_l
    //     A_d_hr_d_r_l = -c^(rdot) Adjoint_grad_grad_mat(l, l)
    //
    // and the same holds for an extra of input l that moves hr_vec. HrTerms::HpPair adds these. The adjoint block is
    // not symmetric for i != j, so nothing here assumes it. Each factor multiplies one entry of hr_vec before a second
    // one does: the factor is zero for a far pair, whose squares would overflow.
    //
    // The mirrored block has r_vec = x_i - S x_j, and its trailing diag(1, S) moves onto the adjoint, whose derivative
    // columns each take their dimension's sign.
    void add_hp_grad_contribution_with_f_grad(
            const HpGradInputs& hp_grad_inputs,
            const int idx_point_i,
            const int idx_point_j,
            const double* adjoint_blk_ptr,
            const double kern_common_rdot,
            const double kern_common_rdot2,
            const double kern_common_rdot3,
            const double* mirror_sign_ptr,
            double* scratch_ptr,
            double* d_mll_d_hp_gamma_ptr,
            double* d_mll_d_hp_kern_extra_ptr) const final {
        if (mirror_sign_ptr)
            add_hp_grad_contribution_for_blk</*kHasMirror=*/true>(
                    hp_grad_inputs,
                    idx_point_i,
                    idx_point_j,
                    adjoint_blk_ptr,
                    kern_common_rdot,
                    kern_common_rdot2,
                    kern_common_rdot3,
                    mirror_sign_ptr,
                    scratch_ptr,
                    d_mll_d_hp_gamma_ptr,
                    d_mll_d_hp_kern_extra_ptr);
        else
            add_hp_grad_contribution_for_blk</*kHasMirror=*/false>(
                    hp_grad_inputs,
                    idx_point_i,
                    idx_point_j,
                    adjoint_blk_ptr,
                    kern_common_rdot,
                    kern_common_rdot2,
                    kern_common_rdot3,
                    nullptr,
                    scratch_ptr,
                    d_mll_d_hp_gamma_ptr,
                    d_mll_d_hp_kern_extra_ptr);
    }

    // The fill above at r_vec = x_i - S x_j, each derivative column taking its dimension's sign from diag(1, S). A
    // flipped dimension is centered on 0 (calc_x_center_vec), so S changes only signs in the scaled points too.
    void add_kmat_point_column_mirrored_with_f_grad_inplace(
            const KernMatRowLayout& kern_mat_row_layout,
            const arma::mat& Ydot_ntrain_nfeature_mat,
            const arma::vec& hp_gamma_vec,
            const arma::vec& mirror_sign_vec,
            const double parity_sign,
            const int idx_point_col,
            const double* hp_kern_extra_ptr,
            double* buffer_ptr,
            double* scratch_ptr,
            double* kern_common_rdot_mirror_ptr_out,
            double* kern_common_rdot2_mirror_ptr_out,
            double* kern_common_rdot3_mirror_ptr_out) const final {
        const std::ptrdiff_t n_train = static_cast<std::ptrdiff_t>(Ydot_ntrain_nfeature_mat.n_rows);
        const std::ptrdiff_t n_row_per_point_w_der = kern_mat_row_layout.n_row_per_point_w_der();
        const std::ptrdiff_t n_row = kern_mat_row_layout.n_row();
        const std::ptrdiff_t n_pair = n_train - idx_point_col;  // the point itself first
        // Every pair of a point without derivatives is one value.
        const bool is_col_w_der = kern_mat_row_layout.is_point_w_der(idx_point_col);
        const DerInputMap der_input_map = is_col_w_der ? kern_mat_row_layout.der_input_map() : DerInputMap();
        const std::ptrdiff_t n_der = der_input_map.n_der();
        const std::ptrdiff_t n_pair_w_der = is_col_w_der ? kern_mat_row_layout.n_train_w_der - idx_point_col : 0;
        const std::ptrdiff_t idx_row_point_col = kern_mat_row_layout.idx_val_row(idx_point_col);

        double* GPFLASH_RESTRICT hr_ptr = scratch_ptr;
        double* GPFLASH_RESTRICT kern_val_ptr = scratch_ptr + n_der * n_pair;
        double* kern_common_rdot_ptr = scratch_ptr + (n_der + 1) * n_pair;
        double* kern_common_rdot2_ptr = scratch_ptr + (n_der + 2) * n_pair;
        if (kern_common_rdot_mirror_ptr_out) kern_common_rdot_ptr = kern_common_rdot_mirror_ptr_out;
        if (kern_common_rdot2_mirror_ptr_out) kern_common_rdot2_ptr = kern_common_rdot2_mirror_ptr_out;

        fill_hr_and_rdot_sq_norm(
                Ydot_ntrain_nfeature_mat,
                hp_gamma_vec.memptr(),
                static_cast<std::ptrdiff_t>(hp_gamma_vec.n_elem),
                Ydot_ntrain_nfeature_mat.memptr() + idx_point_col,
                /*shared_stride=*/n_train,
                mirror_sign_vec.memptr(),
                /*idx_point_first=*/idx_point_col,
                der_input_map,
                hr_ptr,
                kern_val_ptr);
        if (is_col_w_der)
            calc_kern_val_and_common_rdot_with_f_grad_inplace(
                    kern_val_ptr,
                    n_pair,
                    hp_kern_extra_ptr,
                    kern_common_rdot_ptr,
                    kern_common_rdot2_ptr,
                    kern_common_rdot3_mirror_ptr_out);
        else
            calc_kern_val_and_common_rdot_inplace(kern_val_ptr, n_pair, hp_kern_extra_ptr, kern_common_rdot_ptr);

        // One buffer column at a time, as in the fill above. The point's own block stops at the diagonal: the buffer's
        // strict upper triangle holds the base term's factors.
        double* GPFLASH_RESTRICT val_col_ptr = buffer_ptr + idx_row_point_col * n_row + idx_row_point_col;
        for (std::ptrdiff_t i_pair = 0; i_pair < n_pair_w_der; ++i_pair) {
            const double* GPFLASH_RESTRICT hr_pair_ptr = hr_ptr + i_pair * n_der;
            const double signed_common_rdot = parity_sign * kern_common_rdot_ptr[i_pair];
            val_col_ptr[0] += parity_sign * kern_val_ptr[i_pair];
            GPFLASH_OMP_SIMD
            for (std::ptrdiff_t i_der = 0; i_der < n_der; ++i_der)
                val_col_ptr[1 + i_der] += signed_common_rdot * hr_pair_ptr[i_der];
            val_col_ptr += n_row_per_point_w_der;
        }
        for (std::ptrdiff_t i_pair = n_pair_w_der; i_pair < n_pair; ++i_pair)
            val_col_ptr[i_pair - n_pair_w_der] += parity_sign * kern_val_ptr[i_pair];
        for (std::ptrdiff_t i_der_col = 0; i_der_col < n_der; ++i_der_col) {
            const int idx_dim_col = der_input_map.idx_dim(static_cast<int>(i_der_col));
            const double col_sign = parity_sign * mirror_sign_vec(idx_dim_col);
            const typename HrTerms::InputPairs input_pairs = make_train_input_pairs(
                    Ydot_ntrain_nfeature_mat, hp_gamma_vec, idx_dim_col, idx_point_col, mirror_sign_vec(idx_dim_col));
            double* GPFLASH_RESTRICT der_col_ptr =
                    buffer_ptr + (idx_row_point_col + 1 + i_der_col) * n_row + idx_row_point_col;
            for (std::ptrdiff_t i_pair = 0; i_pair < n_pair_w_der; ++i_pair) {
                const double* GPFLASH_RESTRICT hr_pair_ptr = hr_ptr + i_pair * n_der;
                const double hr_col = hr_pair_ptr[i_der_col];
                const double signed_common_rdot = col_sign * kern_common_rdot_ptr[i_pair];
                const double minus_rdot2_hr_col = -col_sign * kern_common_rdot2_ptr[i_pair] * hr_col;
                const bool is_diag_blk = i_pair == 0;
                if (!is_diag_blk) der_col_ptr[0] -= signed_common_rdot * hr_col;
                GPFLASH_OMP_SIMD
                for (std::ptrdiff_t i_der = is_diag_blk ? i_der_col : 0; i_der < n_der; ++i_der)
                    der_col_ptr[1 + i_der] += minus_rdot2_hr_col * hr_pair_ptr[i_der];
                der_col_ptr[1 + i_der_col] -= signed_common_rdot * input_pairs.calc_d_hr_d_r(idx_point_col + i_pair);
                der_col_ptr += n_row_per_point_w_der;
            }
            for (std::ptrdiff_t i_pair = n_pair_w_der; i_pair < n_pair; ++i_pair)
                der_col_ptr[i_pair - n_pair_w_der] -=
                        col_sign * kern_common_rdot_ptr[i_pair] * hr_ptr[i_pair * n_der + i_der_col];
        }
    }

    // One exponential per training point, and direct differences for the reason the fill takes them.
    arma::vec calc_cross_kern_with_f_grad_vec(
            const KernMatRowLayout& kern_mat_row_layout,
            const arma::mat& Ydot_ntrain_nfeature_mat,
            const arma::vec& ydot_post_vec,
            const arma::vec& hp_gamma_vec,
            const double* hp_kern_extra_ptr,
            arma::vec* kern_common_rdot_post_vec_out,
            arma::vec* kern_common_rdot2_post_vec_out) const final {
        const arma::uword n_train = Ydot_ntrain_nfeature_mat.n_rows;
        arma::vec kern_post_vec(kern_mat_row_layout.n_row(), arma::fill::none);
        arma::vec kern_val_vec(n_train, arma::fill::none);
        arma::vec kern_common_rdot_post_vec(n_train, arma::fill::none);
        arma::vec kern_common_rdot2_post_vec(n_train, arma::fill::none);
        fill_post_col_with_f_grad(
                kern_mat_row_layout,
                Ydot_ntrain_nfeature_mat,
                ydot_post_vec.memptr(),
                hp_gamma_vec.memptr(),
                hp_kern_extra_ptr,
                kern_val_vec.memptr(),
                kern_common_rdot_post_vec.memptr(),
                kern_common_rdot2_post_vec.memptr(),
                kern_post_vec.memptr());
        if (kern_common_rdot_post_vec_out) *kern_common_rdot_post_vec_out = std::move(kern_common_rdot_post_vec);
        if (kern_common_rdot2_post_vec_out) *kern_common_rdot2_post_vec_out = std::move(kern_common_rdot2_post_vec);
        return kern_post_vec;
    }

    arma::mat calc_cross_kern_with_f_grad_mat(
            const KernMatRowLayout& kern_mat_row_layout,
            const arma::mat& Ydot_ntrain_nfeature_mat,
            const arma::mat& Ydot_nfeature_npost_mat,
            const arma::vec& hp_gamma_vec,
            const double* hp_kern_extra_ptr,
            arma::mat* kern_common_rdot_ntrain_npost_mat_out,
            arma::mat* kern_common_rdot2_ntrain_npost_mat_out) const final {
        // The factors would throw inside the region below, and an exception escaping an OpenMP block terminates.
        if (!is_f_grad_capable()) throw_f_grad_not_implemented("calc_cross_kern_with_f_grad_mat");

        const arma::uword n_train = Ydot_ntrain_nfeature_mat.n_rows;
        const arma::uword n_post = Ydot_nfeature_npost_mat.n_cols;
        const arma::uword n_row = static_cast<arma::uword>(kern_mat_row_layout.n_row());
        arma::mat K_nrow_npost_mat(n_row, n_post, arma::fill::none);
        if (kern_common_rdot_ntrain_npost_mat_out) kern_common_rdot_ntrain_npost_mat_out->set_size(n_train, n_post);
        if (kern_common_rdot2_ntrain_npost_mat_out) kern_common_rdot2_ntrain_npost_mat_out->set_size(n_train, n_post);

        // Each thread's scratch, three columns: kern_val, then the factors no caller asked for.
        const int n_thread = calc_n_thread_post_batch(
                static_cast<std::ptrdiff_t>(n_row),
                static_cast<std::ptrdiff_t>(n_post),
                PERF_OMP_POST_ENTRY_PER_THREAD);
        arma::mat scratch_ntrain_nslice_mat(n_train, static_cast<arma::uword>(3 * n_thread), arma::fill::none);

        // Guided: cores of unequal speed leave equal queries unequal, and it needs no chunk constant.
#pragma omp parallel for schedule(guided) if (n_thread > 1) num_threads(n_thread)
        for (int i_post = 0; i_post < static_cast<int>(n_post); ++i_post) {
            const arma::uword idx_post = static_cast<arma::uword>(i_post);
            const arma::uword idx_scratch = static_cast<arma::uword>(3 * GPFLASH_OMP_THREAD_NUM());
            double* kern_common_rdot_ptr = scratch_ntrain_nslice_mat.colptr(idx_scratch + 1);
            double* kern_common_rdot2_ptr = scratch_ntrain_nslice_mat.colptr(idx_scratch + 2);
            if (kern_common_rdot_ntrain_npost_mat_out)
                kern_common_rdot_ptr = kern_common_rdot_ntrain_npost_mat_out->colptr(idx_post);
            if (kern_common_rdot2_ntrain_npost_mat_out)
                kern_common_rdot2_ptr = kern_common_rdot2_ntrain_npost_mat_out->colptr(idx_post);
            fill_post_col_with_f_grad(
                    kern_mat_row_layout,
                    Ydot_ntrain_nfeature_mat,
                    Ydot_nfeature_npost_mat.colptr(idx_post),
                    hp_gamma_vec.memptr(),
                    hp_kern_extra_ptr,
                    scratch_ntrain_nslice_mat.colptr(idx_scratch),
                    kern_common_rdot_ptr,
                    kern_common_rdot2_ptr,
                    K_nrow_npost_mat.colptr(idx_post));
        }
        return K_nrow_npost_mat;
    }

    // With r_vec = x' - x_i, k_* holds k and -d_kern_d_r_vec for point i, so its derivative in x' holds d_kern_d_r_vec
    // and -d2_kern_d_r_d_r_mat. With lin_sol_val_vec(i) the value entry of point i in lin_sol_vec and
    // lin_sol_grad_ndim_ntrain_mat.col(i) its gradient entries:
    //
    //     d_kern_sum_vec = sum_i ( lin_sol_val_vec(i) d_kern_d_r_vec
    //                              - d2_kern_d_r_d_r_mat lin_sol_grad_ndim_ntrain_mat.col(i) )
    //
    // q_vec(i) gathers the terms on hr_vec, whose entries are the h^(r,l). It is the q of
    // calc_kern_q_Hr_prod_vec, lin_sol_val_vec .* c^(rdot) with no derivative rows, so that method takes those terms.
    // The diag(d_hr_d_r_vec) part of d2_kern_d_r_d_r_mat is what is left.
    arma::vec calc_d_kern_sum_d_x_post_with_f_grad(
            const KernMatRowLayout& kern_mat_row_layout,
            const arma::mat& Ydot_ntrain_nfeature_mat,
            const arma::vec& ydot_post_vec,
            const arma::vec& hp_gamma_vec,
            const arma::vec& kern_common_rdot_post_vec,
            const arma::vec& kern_common_rdot2_post_vec,
            const arma::vec& lin_sol_vec) const final {
        arma::vec q_vec(Ydot_ntrain_nfeature_mat.n_rows, arma::fill::none);
        fill_post_q_with_f_grad(
                kern_mat_row_layout,
                Ydot_ntrain_nfeature_mat,
                ydot_post_vec.memptr(),
                hp_gamma_vec.memptr(),
                kern_common_rdot_post_vec.memptr(),
                kern_common_rdot2_post_vec.memptr(),
                lin_sol_vec.memptr(),
                q_vec.memptr());

        arma::vec d_kern_sum_vec =
                calc_kern_q_Hr_prod_vec(Ydot_ntrain_nfeature_mat, ydot_post_vec, hp_gamma_vec, q_vec);
        add_lin_sol_grad_term_with_f_grad_inplace(
                kern_mat_row_layout,
                Ydot_ntrain_nfeature_mat,
                ydot_post_vec.memptr(),
                hp_gamma_vec.memptr(),
                kern_common_rdot_post_vec.memptr(),
                lin_sol_vec.memptr(),
                d_kern_sum_vec.memptr());
        return d_kern_sum_vec;
    }

    // calc_kern_q_Hr_prod_mat takes the first term; the sum over the training points is the one DGEMM below.
    arma::mat calc_d_kern_sum_d_x_post_with_f_grad_batch(
            const KernMatRowLayout& kern_mat_row_layout,
            const arma::mat& Ydot_ntrain_nfeature_mat,
            const arma::mat& Ydot_nfeature_ntrain_mat,
            const arma::mat& Ydot_nfeature_npost_mat,
            const arma::vec& hp_gamma_vec,
            const arma::mat& kern_common_rdot_ntrain_npost_mat,
            const arma::mat& kern_common_rdot2_ntrain_npost_mat,
            const arma::mat& lin_sol_nrow_npost_mat) const final {
        const arma::uword n_post = Ydot_nfeature_npost_mat.n_cols;
        // A single column is every query's, so it is read in place rather than replicated n_post times.
        const arma::uword lin_sol_col_step = lin_sol_nrow_npost_mat.n_cols == 1 ? 0 : 1;
        const int n_thread = calc_n_thread_post_batch(
                static_cast<std::ptrdiff_t>(lin_sol_nrow_npost_mat.n_rows),
                static_cast<std::ptrdiff_t>(n_post),
                PERF_OMP_POST_ENTRY_PER_THREAD);
        arma::mat q_ntrain_npost_mat(Ydot_ntrain_nfeature_mat.n_rows, n_post, arma::fill::none);

        // Guided: cores of unequal speed leave equal queries unequal, and it needs no chunk constant.
#pragma omp parallel for schedule(guided) if (n_thread > 1) num_threads(n_thread)
        for (int i_post = 0; i_post < static_cast<int>(n_post); ++i_post) {
            const arma::uword idx_post = static_cast<arma::uword>(i_post);
            fill_post_q_with_f_grad(
                    kern_mat_row_layout,
                    Ydot_ntrain_nfeature_mat,
                    Ydot_nfeature_npost_mat.colptr(idx_post),
                    hp_gamma_vec.memptr(),
                    kern_common_rdot_ntrain_npost_mat.colptr(idx_post),
                    kern_common_rdot2_ntrain_npost_mat.colptr(idx_post),
                    lin_sol_nrow_npost_mat.colptr(idx_post * lin_sol_col_step),
                    q_ntrain_npost_mat.colptr(idx_post));
        }

        const arma::mat q_ydot_sum_nfeature_npost_mat = Ydot_nfeature_ntrain_mat * q_ntrain_npost_mat;
        const arma::rowvec q_sum_row = arma::sum(q_ntrain_npost_mat, 0);
        arma::mat d_kern_sum_ndim_npost_mat = calc_kern_q_Hr_prod_mat(
                Ydot_nfeature_npost_mat, q_ydot_sum_nfeature_npost_mat, q_sum_row, hp_gamma_vec);

        // Guided: cores of unequal speed leave equal queries unequal, and it needs no chunk constant.
#pragma omp parallel for schedule(guided) if (n_thread > 1) num_threads(n_thread)
        for (int i_post = 0; i_post < static_cast<int>(n_post); ++i_post) {
            const arma::uword idx_post = static_cast<arma::uword>(i_post);
            add_lin_sol_grad_term_with_f_grad_inplace(
                    kern_mat_row_layout,
                    Ydot_ntrain_nfeature_mat,
                    Ydot_nfeature_npost_mat.colptr(idx_post),
                    hp_gamma_vec.memptr(),
                    kern_common_rdot_ntrain_npost_mat.colptr(idx_post),
                    lin_sol_nrow_npost_mat.colptr(idx_post * lin_sol_col_step),
                    d_kern_sum_ndim_npost_mat.colptr(idx_post));
        }
        return d_kern_sum_ndim_npost_mat;
    }

    // The derivative rows of K's diagonal, f_grad_diag_scale d_hr_d_r_l at r_vec = 0.
    arma::mat calc_d_kern_diag_d_hp_gamma_mat(const HpGradInputs& hp_grad_inputs) const final {
        const double* hp_kern_extra_ptr = hp_grad_inputs.hp_kern_extra_vec.memptr();
        return calc_d_kern_diag_d_hp_mat(hp_grad_inputs, [&](const int i_dim) {
            return HrTerms::calc_d2_hr_d_r_d_hp_gamma_at_zero(
                    hp_grad_inputs.hp_gamma_vec(i_dim), hp_kern_extra_ptr, i_dim);
        });
    }

    arma::mat calc_d_kern_diag_d_hp_kern_extra_mat(const HpGradInputs& hp_grad_inputs) const final {
        if (!HrTerms::HasExtrasInHr::value) return arma::mat{};
        const double* hp_kern_extra_ptr = hp_grad_inputs.hp_kern_extra_vec.memptr();
        return calc_d_kern_diag_d_hp_mat(hp_grad_inputs, [&](const int i_dim) {
            return HrTerms::calc_d2_hr_d_r_d_hp_kern_extra_at_zero(
                    hp_grad_inputs.hp_gamma_vec(i_dim), hp_kern_extra_ptr, i_dim);
        });
    }

    // See KernelBase.hpp.
    void fill_pair_terms(
            const arma::mat& Ydot_ntrain_nfeature_mat,
            const arma::vec& hp_gamma_vec,
            const double* ydot_shared_ptr,
            const std::ptrdiff_t shared_stride,
            const double* mirror_sign_ptr,
            const std::ptrdiff_t idx_point_first,
            const DerInputMap& hr_input_map,
            double* hr_ptr_out,
            double* GPFLASH_RESTRICT d_hr_d_r_ptr_out,
            double* rdot_sq_norm_ptr_out) const final {
        fill_hr_and_rdot_sq_norm(
                Ydot_ntrain_nfeature_mat,
                hp_gamma_vec.memptr(),
                static_cast<std::ptrdiff_t>(hp_gamma_vec.n_elem),
                ydot_shared_ptr,
                shared_stride,
                mirror_sign_ptr,
                idx_point_first,
                hr_input_map,
                hr_ptr_out,
                rdot_sq_norm_ptr_out);
        const std::ptrdiff_t n_dim = static_cast<std::ptrdiff_t>(hp_gamma_vec.n_elem);
        const std::ptrdiff_t n_pair = static_cast<std::ptrdiff_t>(Ydot_ntrain_nfeature_mat.n_rows) - idx_point_first;
        const std::ptrdiff_t n_der = hr_input_map.n_der();
        for (std::ptrdiff_t i_der = 0; i_der < n_der; ++i_der) {
            const std::ptrdiff_t idx_dim = hr_input_map.idx_dim(static_cast<int>(i_der));
            const double mirror_sign = mirror_sign_ptr ? mirror_sign_ptr[idx_dim] : 1.0;
            const typename HrTerms::InputPairs input_pairs(
                    Ydot_ntrain_nfeature_mat,
                    hp_gamma_vec.memptr(),
                    n_dim,
                    idx_dim,
                    ydot_shared_ptr,
                    shared_stride,
                    mirror_sign);
            GPFLASH_OMP_SIMD
            for (std::ptrdiff_t i_pair = 0; i_pair < n_pair; ++i_pair)
                d_hr_d_r_ptr_out[i_pair * n_der + i_der] = input_pairs.calc_d_hr_d_r(idx_point_first + i_pair);
        }
    }

    void fill_mean_post_b(
            const arma::mat& Ydot_npoint_nfeature_mat,
            const arma::vec& hp_gamma_vec,
            const int i_dim,
            const double* lin_sol_der_ptr,
            const std::ptrdiff_t lin_sol_stride,
            const std::ptrdiff_t n_point_w_der,
            double* b_ptr_out,
            const std::ptrdiff_t feature_stride) const final {
        HrTerms::fill_mean_post_b(
                Ydot_npoint_nfeature_mat,
                hp_gamma_vec,
                i_dim,
                lin_sol_der_ptr,
                lin_sol_stride,
                n_point_w_der,
                b_ptr_out,
                feature_stride);
    }

    void fill_hr_run(
            const arma::mat& Ydot_npoint_nfeature_mat,
            const arma::vec& hp_gamma_vec,
            const double* ydot_post_ptr,
            const int i_dim,
            const std::ptrdiff_t n_point,
            double* hr_ptr_out) const final {
        fill_hr_run_loop(Ydot_npoint_nfeature_mat, hp_gamma_vec, ydot_post_ptr, i_dim, n_point, hr_ptr_out);
    }

    void fill_q_Hr_prod(
            const double* ydot_post_ptr,
            const arma::vec& hp_gamma_vec,
            const double q_sum,
            const double* q_ydot_sum_ptr,
            double* q_Hr_prod_ptr_out) const final {
        const int n_dim = static_cast<int>(hp_gamma_vec.n_elem);
        const double* hp_gamma_ptr = hp_gamma_vec.memptr();
        for (int i_dim = 0; i_dim < n_dim; ++i_dim)
            q_Hr_prod_ptr_out[i_dim] =
                    HrTerms::calc_q_hr_sum(hp_gamma_ptr[i_dim], ydot_post_ptr, q_sum, q_ydot_sum_ptr, i_dim, n_dim);
    }

   protected:
    KernelStationaryFGrad() = default;

   private:
    // d(K_ii)/d(hp_l), (n_row, n_dim), for a hyperparameter of each input. A derivative row of input l holds
    // f_grad_diag_scale calc_d2_hr_d_r_d_hp_at_zero(l) in column l, and every other entry is zero. Empty for a
    // gradient-free model, whose diagonal is constant.
    template <class D2HrAtZeroFun>
    arma::mat calc_d_kern_diag_d_hp_mat(
            const HpGradInputs& hp_grad_inputs, D2HrAtZeroFun&& calc_d2_hr_d_r_d_hp_at_zero) const {
        const KernMatRowLayout& kern_mat_row_layout = hp_grad_inputs.kern_mat_row_layout;
        if (!kern_mat_row_layout.has_f_grad()) return arma::mat{};

        const double f_grad_diag_scale = calc_f_grad_diag_scale();
        arma::mat d_kern_diag_d_hp_nrow_ndim_mat(
                kern_mat_row_layout.n_row(), kern_mat_row_layout.n_dim, arma::fill::zeros);
        for (int i_der = 0; i_der < kern_mat_row_layout.n_der; ++i_der) {
            const int idx_dim = kern_mat_row_layout.idx_dim_of_der(i_der);
            const double d_kern_diag_d_hp = f_grad_diag_scale * calc_d2_hr_d_r_d_hp_at_zero(idx_dim);
            for (int i_train = 0; i_train < kern_mat_row_layout.n_train_w_der; ++i_train)
                d_kern_diag_d_hp_nrow_ndim_mat(kern_mat_row_layout.idx_val_row(i_train) + 1 + i_der, idx_dim) =
                        d_kern_diag_d_hp;
        }
        return d_kern_diag_d_hp_nrow_ndim_mat;
    }

    // Input i_dim's terms at the pairs of each training point with the point idx_point, or with its mirror image.
    static typename HrTerms::InputPairs make_train_input_pairs(
            const arma::mat& Ydot_ntrain_nfeature_mat,
            const arma::vec& hp_gamma_vec,
            const std::ptrdiff_t i_dim,
            const std::ptrdiff_t idx_point,
            const double mirror_sign) {
        const std::ptrdiff_t n_train = static_cast<std::ptrdiff_t>(Ydot_ntrain_nfeature_mat.n_rows);
        return typename HrTerms::InputPairs(
                Ydot_ntrain_nfeature_mat,
                hp_gamma_vec.memptr(),
                static_cast<std::ptrdiff_t>(hp_gamma_vec.n_elem),
                i_dim,
                Ydot_ntrain_nfeature_mat.memptr() + idx_point,
                n_train,
                mirror_sign);
    }

    // The same with a query, whose features are contiguous. r_vec is x_i - x', the opposite of the query methods'.
    static typename HrTerms::InputPairs make_post_input_pairs(
            const arma::mat& Ydot_ntrain_nfeature_mat,
            const double* hp_gamma_ptr,
            const std::ptrdiff_t n_dim,
            const std::ptrdiff_t i_dim,
            const double* ydot_post_ptr) {
        return typename HrTerms::InputPairs(
                Ydot_ntrain_nfeature_mat,
                hp_gamma_ptr,
                n_dim,
                i_dim,
                ydot_post_ptr,
                /*shared_stride=*/1,
                /*mirror_sign=*/1.0);
    }

    GPFLASH_SIMD_CLONES static void fill_hr_run_loop(
            const arma::mat& Ydot_npoint_nfeature_mat,
            const arma::vec& hp_gamma_vec,
            const double* ydot_post_ptr,
            const int i_dim,
            const std::ptrdiff_t n_point,
            double* GPFLASH_RESTRICT hr_ptr_out) {
        const typename HrTerms::InputPairs input_pairs = make_post_input_pairs(
                Ydot_npoint_nfeature_mat,
                hp_gamma_vec.memptr(),
                static_cast<std::ptrdiff_t>(hp_gamma_vec.n_elem),
                i_dim,
                ydot_post_ptr);
        GPFLASH_OMP_SIMD
        for (std::ptrdiff_t i_point = 0; i_point < n_point; ++i_point)
            hr_ptr_out[i_point] = input_pairs.calc_hr(i_point);
    }

    // hr_vec's entries in the inputs of hr_input_map, per pair, and rdot_norm^2 of the points from idx_point_first on
    // with the shared point, or with its mirror image where mirror_sign_ptr is not null. rdot_norm^2 is held to the
    // range the kernels' factors take, past which they would form infinity times zero.
    GPFLASH_SIMD_CLONES static void fill_hr_and_rdot_sq_norm(
            const arma::mat& Ydot_ntrain_nfeature_mat,
            const double* hp_gamma_ptr,
            const std::ptrdiff_t n_dim,
            const double* ydot_shared_ptr,
            const std::ptrdiff_t shared_stride,
            const double* GPFLASH_RESTRICT mirror_sign_ptr,
            const std::ptrdiff_t idx_point_first,
            const DerInputMap& hr_input_map,
            double* GPFLASH_RESTRICT hr_ptr,
            double* GPFLASH_RESTRICT rdot_sq_norm_ptr) {
        const std::ptrdiff_t n_pair = static_cast<std::ptrdiff_t>(Ydot_ntrain_nfeature_mat.n_rows) - idx_point_first;
        const std::ptrdiff_t n_der = hr_input_map.n_der();
        std::fill_n(rdot_sq_norm_ptr, n_pair, 0.0);
        for (std::ptrdiff_t i_dim = 0; i_dim < n_dim; ++i_dim) {
            const double mirror_sign = mirror_sign_ptr ? mirror_sign_ptr[i_dim] : 1.0;
            const typename HrTerms::InputPairs input_pairs(
                    Ydot_ntrain_nfeature_mat, hp_gamma_ptr, n_dim, i_dim, ydot_shared_ptr, shared_stride, mirror_sign);
            const std::ptrdiff_t idx_der = hr_input_map.idx_der(static_cast<int>(i_dim));
            if (idx_der < 0) {
                GPFLASH_OMP_SIMD
                for (std::ptrdiff_t i_pair = 0; i_pair < n_pair; ++i_pair)
                    rdot_sq_norm_ptr[i_pair] += input_pairs.calc_rdot_sq(idx_point_first + i_pair);
                continue;
            }
            GPFLASH_OMP_SIMD
            for (std::ptrdiff_t i_pair = 0; i_pair < n_pair; ++i_pair) {
                rdot_sq_norm_ptr[i_pair] += input_pairs.calc_rdot_sq(idx_point_first + i_pair);
                hr_ptr[i_pair * n_der + idx_der] = input_pairs.calc_hr(idx_point_first + i_pair);
            }
        }
        GPFLASH_OMP_SIMD
        for (std::ptrdiff_t i_pair = 0; i_pair < n_pair; ++i_pair)
            rdot_sq_norm_ptr[i_pair] = detail::clamp_sq_dist(rdot_sq_norm_ptr[i_pair]);
    }

    // add_hp_grad_contribution_with_f_grad. The mirror is a template parameter so the
    // unmirrored path carries none of its arithmetic.
    template <bool kHasMirror>
    void add_hp_grad_contribution_for_blk(
            const HpGradInputs& hp_grad_inputs,
            const int idx_point_i,
            const int idx_point_j,
            const double* GPFLASH_RESTRICT adjoint_blk_ptr,
            const double kern_common_rdot,
            const double kern_common_rdot2,
            const double kern_common_rdot3,
            const double* GPFLASH_RESTRICT mirror_sign_ptr,
            double* scratch_ptr,
            double* GPFLASH_RESTRICT d_mll_d_hp_gamma_ptr,
            double* GPFLASH_RESTRICT d_mll_d_hp_kern_extra_ptr) const {
        const KernMatRowLayout& kern_mat_row_layout = hp_grad_inputs.kern_mat_row_layout;
        const int n_dim = kern_mat_row_layout.n_dim;
        const DerInputMap der_input_map = kern_mat_row_layout.der_input_map();
        const int n_der = der_input_map.n_der();
        const int n_row_per_point_w_der = kern_mat_row_layout.n_row_per_point_w_der();
        const typename HrTerms::template HpPair<kHasMirror> hp_pair(
                hp_grad_inputs, idx_point_i, idx_point_j, mirror_sign_ptr);
        double* GPFLASH_RESTRICT r_ptr = scratch_ptr;
        double* GPFLASH_RESTRICT hr_ptr = scratch_ptr + n_dim;
        double* GPFLASH_RESTRICT adjoint_sym_prod_ptr = scratch_ptr + 2 * n_dim;

        const bool is_i_w_der = kern_mat_row_layout.is_point_w_der(idx_point_i);
        const bool is_j_w_der = kern_mat_row_layout.is_point_w_der(idx_point_j);
        if (!(is_i_w_der && is_j_w_der)) {
            add_hp_grad_contribution_for_val_only_blk<kHasMirror>(
                    hp_grad_inputs,
                    hp_pair,
                    is_i_w_der,
                    is_j_w_der,
                    adjoint_blk_ptr,
                    kern_common_rdot,
                    kern_common_rdot2,
                    mirror_sign_ptr,
                    d_mll_d_hp_gamma_ptr,
                    d_mll_d_hp_kern_extra_ptr);
            return;
        }

        // r_vec in every input. hr_vec, and all that follows from it, are in the order of the derivatives.
        if (der_input_map.is_identity()) {
            GPFLASH_OMP_SIMD
            for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
                r_ptr[i_dim] = hp_pair.calc_r(i_dim);
                hr_ptr[i_dim] = hp_pair.calc_hr(i_dim, r_ptr[i_dim]);
            }
        } else {
            GPFLASH_OMP_SIMD
            for (int i_dim = 0; i_dim < n_dim; ++i_dim) r_ptr[i_dim] = hp_pair.calc_r(i_dim);
            for (int i_der = 0; i_der < n_der; ++i_der) {
                const int idx_dim = der_input_map.idx_dim(i_der);
                hr_ptr[i_der] = hp_pair.calc_hr(idx_dim, r_ptr[idx_dim]);
            }
        }
        std::fill_n(adjoint_sym_prod_ptr, n_der, 0.0);

        // adjoint_sym_prod_vec, a column of Adjoint_grad_grad_mat at a time: column l adds its product with
        // hr_vec(l) to the whole sum, and its inner product with hr_vec to entry l.
        for (int i_der_col = 0; i_der_col < n_der; ++i_der_col) {
            const double* GPFLASH_RESTRICT adjoint_grad_grad_col_ptr =
                    adjoint_blk_ptr + (1 + i_der_col) * n_row_per_point_w_der + 1;
            const double col_sign = kHasMirror ? mirror_sign_ptr[der_input_map.idx_dim(i_der_col)] : 1.0;
            const double hr_col = col_sign * hr_ptr[i_der_col];
            double adjoint_col_hr_prod = 0.0;
            GPFLASH_OMP_SIMD_REDUCTION(+ : adjoint_col_hr_prod)
            for (int i_der = 0; i_der < n_der; ++i_der) {
                adjoint_sym_prod_ptr[i_der] += adjoint_grad_grad_col_ptr[i_der] * hr_col;
                adjoint_col_hr_prod += adjoint_grad_grad_col_ptr[i_der] * hr_ptr[i_der];
            }
            adjoint_sym_prod_ptr[i_der_col] += col_sign * adjoint_col_hr_prod;
        }

        // The adjoint's entries for derivative i_der, each derivative column with its mirror sign: adjoint_diff_l, and
        // Adjoint_grad_grad_mat(l, l).
        const auto calc_signed_col_entry = [&](const int i_der, const int i_blk_row) {
            const double col_sign = kHasMirror ? mirror_sign_ptr[der_input_map.idx_dim(i_der)] : 1.0;
            return col_sign * adjoint_blk_ptr[(1 + i_der) * n_row_per_point_w_der + i_blk_row];
        };
        const auto calc_adjoint_diff = [&](const int i_der) {
            return adjoint_blk_ptr[1 + i_der] - calc_signed_col_entry(i_der, 0);
        };
        const auto calc_adjoint_der_der_diag = [&](const int i_der) { return calc_signed_col_entry(i_der, 1 + i_der); };

        // The parts of A_val, with hr_vec^T Adjoint_grad_grad_mat hr_vec = hr_vec . adjoint_sym_prod_vec / 2.
        double adjoint_diff_hr_prod = 0.0;
        double rdot3_hr_adjoint_sym_prod = 0.0;
        double d_hr_d_r_adjoint_trace = 0.0;
        for (int i_der = 0; i_der < n_der; ++i_der) {
            adjoint_diff_hr_prod += calc_adjoint_diff(i_der) * hr_ptr[i_der];
            rdot3_hr_adjoint_sym_prod += (kern_common_rdot3 * hr_ptr[i_der]) * adjoint_sym_prod_ptr[i_der];
            d_hr_d_r_adjoint_trace +=
                    hp_pair.calc_d_hr_d_r(der_input_map.idx_dim(i_der)) * calc_adjoint_der_der_diag(i_der);
        }
        const double A_val = adjoint_blk_ptr[0] * kern_common_rdot + kern_common_rdot2 * adjoint_diff_hr_prod
                - 0.5 * rdot3_hr_adjoint_sym_prod - kern_common_rdot2 * d_hr_d_r_adjoint_trace;

        for (int i_der = 0; i_der < n_der; ++i_der) {
            const int idx_dim = der_input_map.idx_dim(i_der);
            const double A_hr =
                    kern_common_rdot * calc_adjoint_diff(i_der) - kern_common_rdot2 * adjoint_sym_prod_ptr[i_der];
            hp_pair.add_hp_grad(
                    idx_dim,
                    r_ptr[idx_dim],
                    A_val,
                    A_hr,
                    /*A_d_hr_d_r=*/-kern_common_rdot * calc_adjoint_der_der_diag(i_der),
                    d_mll_d_hp_gamma_ptr,
                    d_mll_d_hp_kern_extra_ptr);
        }
        // The inputs without derivatives, which come after the others where those are the first ones.
        for (int i_dim = der_input_map.is_identity() ? n_der : 0; i_dim < n_dim; ++i_dim) {
            if (der_input_map.idx_der(i_dim) >= 0) continue;
            hp_pair.add_hp_grad(
                    i_dim,
                    r_ptr[i_dim],
                    A_val,
                    /*A_hr=*/0.0,
                    /*A_d_hr_d_r=*/0.0,
                    d_mll_d_hp_gamma_ptr,
                    d_mll_d_hp_kern_extra_ptr);
        }

        if (d_mll_d_hp_kern_extra_ptr && !HrTerms::HasExtrasInHr::value) {
            double rdot2_hr_adjoint_sym_prod = 0.0;
            for (int i_der = 0; i_der < n_der; ++i_der)
                rdot2_hr_adjoint_sym_prod += (kern_common_rdot2 * hr_ptr[i_der]) * adjoint_sym_prod_ptr[i_der];
            add_hp_kern_extra_grad_contribution_with_f_grad(
                    hp_grad_inputs,
                    calc_pair_rdot_sq_norm(hp_pair, n_dim),
                    adjoint_blk_ptr[0] * kern_common_rdot,
                    kern_common_rdot * (adjoint_diff_hr_prod - d_hr_d_r_adjoint_trace),
                    -0.5 * rdot2_hr_adjoint_sym_prod,
                    d_mll_d_hp_kern_extra_ptr);
        }
    }

    // rdot_norm^2 of one pair, held to the range the kernel's factors take.
    template <class HpPair>
    static double calc_pair_rdot_sq_norm(const HpPair& hp_pair, const int n_dim) {
        double rdot_sq_norm = 0.0;
        for (int i_dim = 0; i_dim < n_dim; ++i_dim) rdot_sq_norm += hp_pair.calc_rdot_sq(i_dim);
        return detail::clamp_sq_dist(rdot_sq_norm);
    }

    // The same where at most one of the two points has derivatives. Adjoint_grad_grad_mat, and c^(rdot3) with it, drops
    // out, and so does adjoint_grad_val_vec or adjoint_val_grad_vec.
    template <bool kHasMirror>
    void add_hp_grad_contribution_for_val_only_blk(
            const HpGradInputs& hp_grad_inputs,
            const typename HrTerms::template HpPair<kHasMirror>& hp_pair,
            const bool is_i_w_der,
            const bool is_j_w_der,
            const double* GPFLASH_RESTRICT adjoint_blk_ptr,
            const double kern_common_rdot,
            const double kern_common_rdot2,
            const double* GPFLASH_RESTRICT mirror_sign_ptr,
            double* GPFLASH_RESTRICT d_mll_d_hp_gamma_ptr,
            double* GPFLASH_RESTRICT d_mll_d_hp_kern_extra_ptr) const {
        const int n_dim = hp_grad_inputs.kern_mat_row_layout.n_dim;
        const DerInputMap der_input_map =
                (is_i_w_der || is_j_w_der) ? hp_grad_inputs.kern_mat_row_layout.der_input_map() : DerInputMap();
        const int n_der = der_input_map.n_der();
        const int n_row_per_point_w_der = hp_grad_inputs.kern_mat_row_layout.n_row_per_point_w_der();
        const auto calc_adjoint_diff = [&](const int i_der) {
            if (is_i_w_der) return adjoint_blk_ptr[1 + i_der];
            const double col_sign = kHasMirror ? mirror_sign_ptr[der_input_map.idx_dim(i_der)] : 1.0;
            return -col_sign * adjoint_blk_ptr[(1 + i_der) * n_row_per_point_w_der];
        };

        double adjoint_diff_hr_prod = 0.0;
        for (int i_der = 0; i_der < n_der; ++i_der) {
            const int idx_dim = der_input_map.idx_dim(i_der);
            adjoint_diff_hr_prod += calc_adjoint_diff(i_der) * hp_pair.calc_hr(idx_dim, hp_pair.calc_r(idx_dim));
        }
        double A_val = adjoint_blk_ptr[0] * kern_common_rdot;
        if (n_der > 0) A_val += kern_common_rdot2 * adjoint_diff_hr_prod;

        for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
            const int idx_der = der_input_map.idx_der(i_dim);
            const double A_hr = idx_der >= 0 ? kern_common_rdot * calc_adjoint_diff(idx_der) : 0.0;
            hp_pair.add_hp_grad(
                    i_dim,
                    hp_pair.calc_r(i_dim),
                    A_val,
                    A_hr,
                    /*A_d_hr_d_r=*/0.0,
                    d_mll_d_hp_gamma_ptr,
                    d_mll_d_hp_kern_extra_ptr);
        }

        if (d_mll_d_hp_kern_extra_ptr && !HrTerms::HasExtrasInHr::value)
            add_hp_kern_extra_grad_contribution_with_f_grad(
                    hp_grad_inputs,
                    calc_pair_rdot_sq_norm(hp_pair, n_dim),
                    adjoint_blk_ptr[0] * kern_common_rdot,
                    kern_common_rdot * adjoint_diff_hr_prod,
                    /*A_rdot2=*/0.0,
                    d_mll_d_hp_kern_extra_ptr);
    }

    // One query's column of the cross-covariance, kern_post_col_ptr (n_row), and its factors, each (n_train).
    // kern_val_ptr is scratch, (n_train).
    void fill_post_col_with_f_grad(
            const KernMatRowLayout& kern_mat_row_layout,
            const arma::mat& Ydot_ntrain_nfeature_mat,
            const double* GPFLASH_RESTRICT ydot_post_ptr,
            const double* GPFLASH_RESTRICT hp_gamma_ptr,
            const double* hp_kern_extra_ptr,
            double* GPFLASH_RESTRICT kern_val_ptr,
            double* GPFLASH_RESTRICT kern_common_rdot_ptr,
            double* GPFLASH_RESTRICT kern_common_rdot2_ptr,
            double* GPFLASH_RESTRICT kern_post_col_ptr) const {
        const std::ptrdiff_t n_train = static_cast<std::ptrdiff_t>(Ydot_ntrain_nfeature_mat.n_rows);
        const std::ptrdiff_t n_dim = kern_mat_row_layout.n_dim;
        const std::ptrdiff_t n_row_per_point_w_der = kern_mat_row_layout.n_row_per_point_w_der();
        const std::ptrdiff_t n_train_w_der = kern_mat_row_layout.n_train_w_der;
        const DerInputMap der_input_map = kern_mat_row_layout.der_input_map();

        fill_hr_and_rdot_sq_norm(
                Ydot_ntrain_nfeature_mat,
                hp_gamma_ptr,
                n_dim,
                ydot_post_ptr,
                /*shared_stride=*/1,
                /*mirror_sign_ptr=*/nullptr,
                /*idx_point_first=*/0,
                /*hr_input_map=*/DerInputMap(),
                /*hr_ptr=*/nullptr,
                kern_val_ptr);
        calc_kern_val_and_common_rdot_with_f_grad_inplace(
                kern_val_ptr, n_train, hp_kern_extra_ptr, kern_common_rdot_ptr, kern_common_rdot2_ptr, nullptr);

        for (std::ptrdiff_t i_train = 0; i_train < n_train_w_der; ++i_train)
            kern_post_col_ptr[i_train * n_row_per_point_w_der] = kern_val_ptr[i_train];
        std::copy_n(
                kern_val_ptr + n_train_w_der,
                n_train - n_train_w_der,
                kern_post_col_ptr + kern_mat_row_layout.n_row_w_der());
        for (int i_der = 0; i_der < der_input_map.n_der(); ++i_der) {
            const typename HrTerms::InputPairs input_pairs = make_post_input_pairs(
                    Ydot_ntrain_nfeature_mat, hp_gamma_ptr, n_dim, der_input_map.idx_dim(i_der), ydot_post_ptr);
            for (std::ptrdiff_t i_train = 0; i_train < n_train_w_der; ++i_train)
                kern_post_col_ptr[i_train * n_row_per_point_w_der + 1 + i_der] =
                        kern_common_rdot_ptr[i_train] * input_pairs.calc_hr(i_train);
        }
    }

    // q_vec of calc_d_kern_sum_d_x_post_with_f_grad, q_ptr (n_train). lin_sol_ptr is (n_row).
    GPFLASH_SIMD_CLONES static void fill_post_q_with_f_grad(
            const KernMatRowLayout& kern_mat_row_layout,
            const arma::mat& Ydot_ntrain_nfeature_mat,
            const double* GPFLASH_RESTRICT ydot_post_ptr,
            const double* GPFLASH_RESTRICT hp_gamma_ptr,
            const double* GPFLASH_RESTRICT kern_common_rdot_ptr,
            const double* GPFLASH_RESTRICT kern_common_rdot2_ptr,
            const double* GPFLASH_RESTRICT lin_sol_ptr,
            double* GPFLASH_RESTRICT q_ptr) {
        const std::ptrdiff_t n_row_per_point_w_der = kern_mat_row_layout.n_row_per_point_w_der();
        const std::ptrdiff_t n_train_w_der = kern_mat_row_layout.n_train_w_der;
        const std::ptrdiff_t n_val_only = kern_mat_row_layout.n_train - n_train_w_der;

        // q_ptr first holds hr_vec . lin_sol_grad_ndim_ntrain_mat.col(i), a dimension at a time.
        std::fill_n(q_ptr, n_train_w_der, 0.0);
        const DerInputMap der_input_map = kern_mat_row_layout.der_input_map();
        for (int i_der = 0; i_der < der_input_map.n_der(); ++i_der) {
            const typename HrTerms::InputPairs input_pairs = make_post_input_pairs(
                    Ydot_ntrain_nfeature_mat,
                    hp_gamma_ptr,
                    kern_mat_row_layout.n_dim,
                    der_input_map.idx_dim(i_der),
                    ydot_post_ptr);
            const double* GPFLASH_RESTRICT lin_sol_der_ptr = lin_sol_ptr + 1 + i_der;
            for (std::ptrdiff_t i_train = 0; i_train < n_train_w_der; ++i_train)
                q_ptr[i_train] -= input_pairs.calc_hr(i_train) * lin_sol_der_ptr[i_train * n_row_per_point_w_der];
        }
        for (std::ptrdiff_t i_train = 0; i_train < n_train_w_der; ++i_train)
            q_ptr[i_train] = lin_sol_ptr[i_train * n_row_per_point_w_der] * kern_common_rdot_ptr[i_train]
                    - kern_common_rdot2_ptr[i_train] * q_ptr[i_train];
        // A point without derivatives has its value's term alone.
        const double* GPFLASH_RESTRICT lin_sol_val_only_ptr = lin_sol_ptr + kern_mat_row_layout.n_row_w_der();
        for (std::ptrdiff_t i_val_only = 0; i_val_only < n_val_only; ++i_val_only)
            q_ptr[n_train_w_der + i_val_only] =
                    lin_sol_val_only_ptr[i_val_only] * kern_common_rdot_ptr[n_train_w_der + i_val_only];
    }

    // The term of d_kern_sum_vec beyond q^T H^(r), from the diag(d_hr_d_r_vec) part of d2_kern_d_r_d_r_mat.
    static void add_lin_sol_grad_term_with_f_grad_inplace(
            const KernMatRowLayout& kern_mat_row_layout,
            const arma::mat& Ydot_ntrain_nfeature_mat,
            const double* GPFLASH_RESTRICT ydot_post_ptr,
            const double* GPFLASH_RESTRICT hp_gamma_ptr,
            const double* GPFLASH_RESTRICT kern_common_rdot_ptr,
            const double* GPFLASH_RESTRICT lin_sol_ptr,
            double* GPFLASH_RESTRICT d_kern_sum_ptr) {
        const arma::uword n_train_w_der = static_cast<arma::uword>(kern_mat_row_layout.n_train_w_der);
        const DerInputMap der_input_map = kern_mat_row_layout.der_input_map();
        const arma::uword n_row_per_point_w_der = static_cast<arma::uword>(kern_mat_row_layout.n_row_per_point_w_der());
        for (int i_der = 0; i_der < der_input_map.n_der(); ++i_der) {
            const int idx_dim = der_input_map.idx_dim(i_der);
            const typename HrTerms::InputPairs input_pairs = make_post_input_pairs(
                    Ydot_ntrain_nfeature_mat, hp_gamma_ptr, kern_mat_row_layout.n_dim, idx_dim, ydot_post_ptr);
            const double* GPFLASH_RESTRICT lin_sol_der_ptr = lin_sol_ptr + 1 + i_der;
            double rdot_lin_sol_der_sum = 0.0;
            for (arma::uword i_train = 0; i_train < n_train_w_der; ++i_train)
                rdot_lin_sol_der_sum += kern_common_rdot_ptr[i_train]
                        * (input_pairs.calc_d_hr_d_r(i_train) * lin_sol_der_ptr[i_train * n_row_per_point_w_der]);
            d_kern_sum_ptr[idx_dim] -= rdot_lin_sol_der_sum;
        }
    }
};

}  // namespace kernel
}  // namespace gpflash
