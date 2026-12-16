/**
 * KernelStationary.hpp -- the squared-distance machinery for a kernel that reads its points only through the
 * scaled distance ||rdot_vec|| in the space it evaluates on.
 *
 * This base owns the path from points to the kernel's input scalar and back:
 *
 *     the scaled squared distance as the input, over a matrix, a run, and a K column
 *     the unit diagonal every such kernel has, k(x, x) = 1
 *
 * A derived kernel still writes the value loops that turn that distance into k and c^(rdot):
 *
 *     calc_kern_val_inplace, calc_kern_val_and_common_rdot_inplace
 *
 * so K assembly makes a fixed number of virtual calls per column, with the per-element math inlined inside the
 * kernel.
 */
#pragma once

#include <armadillo>  // arma::mat, arma::vec

#include "gpflash/core/Platform.hpp"                 // GPFLASH_RESTRICT, GPFLASH_OMP_SIMD, GPFLASH_SIMD_CLONES
#include "gpflash/kernels/KernelBase.hpp"            // KernelBase
#include "gpflash/linear_algebra/InnerProducts.hpp"  // clamp_sq_dist

namespace gpflash {
namespace kernel {

class KernelStationary : public KernelBase {
   public:
    bool is_stationary() const final { return true; }

    // k(0) == 1 for every kernel on this base, so K is a correlation matrix where it has no gradient rows.
    bool is_kern_diag_unity() const final { return true; }

    // ── The scalar every stationary kernel reads ──────────────────────────────
    // A run of pairs sharing one point: the training points against one query.
    void calc_kern_input_inplace(
            double* kern_input_ptr,
            const int n_elem,
            const double* sq_norm_ptr,
            const double sq_norm_shared) const final {
        calc_sq_dist_run_inplace(kern_input_ptr, n_elem, sq_norm_ptr, sq_norm_shared);
    }

    // One column of K: the scaled distances, then this kernel's value loop, written once here for every kernel on
    // this base.
    void calc_kmat_column_inplace(
            double* GPFLASH_RESTRICT ydot_inner_prod_col_ptr,
            const int n_below,
            const double sq_norm_col,
            const double* GPFLASH_RESTRICT sq_norm_below_ptr,
            const double* hp_kern_extra_ptr,
            double* GPFLASH_RESTRICT kern_common_rdot_col_ptr_out) const final {
        calc_sq_dist_run_inplace(ydot_inner_prod_col_ptr, n_below, sq_norm_below_ptr, sq_norm_col);
        if (kern_common_rdot_col_ptr_out)
            calc_kern_val_and_common_rdot_inplace(
                    ydot_inner_prod_col_ptr, n_below, hp_kern_extra_ptr, kern_common_rdot_col_ptr_out);
        else
            calc_kern_val_inplace(ydot_inner_prod_col_ptr, n_below, hp_kern_extra_ptr);
    }

    // ── The diagonal ──────────────────────────────────────────────────────────
    double calc_kern_diag_val(const double /*ydot_sq_norm*/, const double* /*hp_kern_extra_ptr*/) const final {
        return 1.0;
    }

    arma::vec calc_kern_diag_val_vec(
            const arma::vec& ydot_sq_norm_vec, const double* /*hp_kern_extra_ptr*/) const final {
        return arma::ones<arma::vec>(ydot_sq_norm_vec.n_elem);
    }

    // Empty for a gradient-free model, whose diagonal is constant. For a gradient-enhanced model, K's diagonal block is
    // diag(1, f_grad_diag_scale gamma_d^2, ...), so the (n_row, n_dim) result is 2 f_grad_diag_scale gamma_d on the
    // gradient rows of dimension d and zero elsewhere.
    arma::mat calc_d_kern_diag_d_hp_gamma_mat(const HpGradInputs& hp_grad_inputs) const final {
        if (!hp_grad_inputs.has_f_grad) return arma::mat{};

        const arma::uword n_train = hp_grad_inputs.X_ntrain_ndim_mat.n_rows;
        const arma::uword n_dim = hp_grad_inputs.X_ntrain_ndim_mat.n_cols;
        const arma::uword n_row_per_point = n_dim + 1;
        const double f_grad_diag_scale = calc_f_grad_diag_scale();
        arma::mat d_kern_diag_d_hp_gamma_nrow_ndim_mat(n_train * n_row_per_point, n_dim, arma::fill::zeros);
        for (arma::uword i_dim = 0; i_dim < n_dim; ++i_dim) {
            const double d_kern_diag_d_hp_gamma = 2.0 * f_grad_diag_scale * hp_grad_inputs.hp_gamma_vec(i_dim);
            for (arma::uword i_train = 0; i_train < n_train; ++i_train)
                d_kern_diag_d_hp_gamma_nrow_ndim_mat(i_train * n_row_per_point + 1 + i_dim, i_dim) =
                        d_kern_diag_d_hp_gamma;
        }
        return d_kern_diag_d_hp_gamma_nrow_ndim_mat;
    }

   protected:
    KernelStationary() = default;

    // The scaled squared distance, by the polarization identity, over a run of pairs sharing one point, clamped by
    // detail::clamp_sq_dist. Non-virtual, so a kernel's column inlines it.
    //
    // kern_input_ptr memory: IN: ydot_inner_prod, OUT: the scaled squared distance
    GPFLASH_SIMD_CLONES static void calc_sq_dist_run_inplace(
            double* GPFLASH_RESTRICT kern_input_ptr,
            const int n_elem,
            const double* GPFLASH_RESTRICT sq_norm_ptr,
            const double sq_norm_shared) {
        GPFLASH_OMP_SIMD
        for (int i_elem = 0; i_elem < n_elem; ++i_elem)
            kern_input_ptr[i_elem] =
                    detail::clamp_sq_dist(sq_norm_ptr[i_elem] + sq_norm_shared - 2.0 * kern_input_ptr[i_elem]);
    }
};

}  // namespace kernel
}  // namespace gpflash
