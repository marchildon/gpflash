/**
 * KernelInnerProduct.hpp -- what every inner-product kernel shares, as the KernelBase methods it does not write.
 *
 * An inner-product kernel is a function of the scaled inner product alone,
 *
 *   xdot_inner_prod = dot(xdot_i_vec, xdot_j_vec) = sum_d hp_gamma_d^2 x_id x_jd,   k_ij = k(xdot_inner_prod),
 *
 * and one DSYRK produces every xdot_inner_prod at once, so assembly hands the kernel that scalar rather than the
 * two points. The kernel's input scalar is that inner product, so the input step is the identity.
 *
 * This family runs no feature map: Y is X, n_feature is n_dim, Ydot is hp_gamma .* X. It inherits KernelBase's
 * feature-point defaults, which is why only X appears below.
 *
 * A kernel writes its formulas alone, entry by entry, as a profile, and a class with kernel_name and kernel_id;
 * Quadratic.hpp is an example. With g = xdot_inner_prod, the profile has
 *
 *     Profile(hp_kern_extra_ptr)    reads the extras, if any, which the formulas may use
 *     calc_k(g)                     k
 *     calc_common_rdot(g)           c^(rdot) = dk/dg
 *
 * These are a subset of the non-stationary kernels: one that also needs the two self-norms, not their inner
 * product alone, needs a family of its own.
 */
#pragma once

#include <armadillo>  // arma::mat, arma::vec
#include <cstddef>    // std::ptrdiff_t

#include "gpflash/core/Platform.hpp"         // GPFLASH_RESTRICT, GPFLASH_OMP_SIMD(_REDUCTION), GPFLASH_SIMD_CLONES
#include "gpflash/inputs/HpVal.hpp"          // calc_hp_kern_extra_ptr
#include "gpflash/kernels/HpGradInputs.hpp"  // HpGradInputs
#include "gpflash/kernels/KernelBase.hpp"    // KernelBase

namespace gpflash {
namespace kernel {

// Added to xdot_inner_prod by an inhomogeneous kernel, k = (xdot_inner_prod + XDOT_INNER_PROD_OFFSET)^p. Fixed,
// not fitted: (g + c)^p = c^p (g/c + 1)^p, which hp_sig2_k and hp_gamma absorb, so 1 loses no generality.
constexpr double XDOT_INNER_PROD_OFFSET = 1.0;

template <class Profile>
class KernelInnerProduct : public KernelBase {
   public:
    // k(x, x) = k(||xdot_vec||^2) varies with the point.
    bool is_kern_diag_unity() const final { return false; }

    // ── The kernel values ─────────────────────────────────────────────────────
    // A no-op: the kernel's input is the inner product itself.
    void calc_kern_input_inplace(
            double* /*kern_input_ptr*/,
            const int /*n_elem*/,
            const double* /*sq_norm_ptr*/,
            const double /*sq_norm_shared*/) const final {}

    void calc_kern_val_inplace(
            double* xdot_inner_prod_ptr, const std::ptrdiff_t n_elem, const double* hp_kern_extra_ptr) const final {
        fill_val_and_common_rdot</*kWithRdot=*/false>(xdot_inner_prod_ptr, n_elem, hp_kern_extra_ptr, nullptr);
    }

    void calc_kern_val_and_common_rdot_inplace(
            double* xdot_inner_prod_ptr,
            const std::ptrdiff_t n_elem,
            const double* hp_kern_extra_ptr,
            double* kern_common_rdot_ptr_out) const final {
        fill_val_and_common_rdot</*kWithRdot=*/true>(
                xdot_inner_prod_ptr, n_elem, hp_kern_extra_ptr, kern_common_rdot_ptr_out);
    }

    double calc_kern_diag_val(const double xdot_sq_norm, const double* hp_kern_extra_ptr) const final {
        return Profile(hp_kern_extra_ptr).calc_k(xdot_sq_norm);
    }

    arma::vec calc_kern_diag_val_vec(const arma::vec& xdot_sq_norm_vec, const double* hp_kern_extra_ptr) const final {
        arma::vec kern_diag_val_vec = xdot_sq_norm_vec;
        calc_kern_val_inplace(
                kern_diag_val_vec.memptr(), static_cast<std::ptrdiff_t>(kern_diag_val_vec.n_elem), hp_kern_extra_ptr);
        return kern_diag_val_vec;
    }

    // ── The MLL gradient ──────────────────────────────────────────────────────
    // Accumulates sum_b A_ab h^(gamma,l)_ab into d_mll_d_hp_gamma_ptr over [idx_b_begin, idx_b_end), with A_ptr
    // already carrying c^(rdot) and the inner-product h term
    //
    //     h^(gamma,l)_ab = 2 hp_gamma_l x_al x_bl
    //
    // so each dimension is one inner product over the range times a per-a constant.
    void add_hp_grad_contribution(
            const HpGradInputs& hp_grad_inputs,
            const int idx_a,
            const int idx_b_begin,
            const int idx_b_end,
            const double* GPFLASH_RESTRICT A_ptr,
            const double* mirror_sign_ptr,
            double* GPFLASH_RESTRICT d_mll_d_hp_gamma_ptr,
            double* GPFLASH_RESTRICT d_mll_d_hp_kern_extra_ptr) const final {
        if (mirror_sign_ptr) throw_not_symmetrizable("add_hp_grad_contribution");
        const int n_dim = static_cast<int>(hp_grad_inputs.X_ntrain_ndim_mat.n_cols);
        const int n_pair = idx_b_end - idx_b_begin;

        for (int i_dim = 0; i_dim < n_dim; ++i_dim) {
            const double* GPFLASH_RESTRICT x_dim_ptr = hp_grad_inputs.X_ntrain_ndim_mat.colptr(i_dim);

            double a_x_sum = 0.0;
            GPFLASH_OMP_SIMD_REDUCTION(+ : a_x_sum)
            for (int i_pair = 0; i_pair < n_pair; ++i_pair) a_x_sum += A_ptr[i_pair] * x_dim_ptr[idx_b_begin + i_pair];

            d_mll_d_hp_gamma_ptr[i_dim] += 2.0 * hp_grad_inputs.hp_gamma_vec(i_dim) * x_dim_ptr[idx_a] * a_x_sum;
        }

        // Reached only by a kernel that has hp_kern_extra, and only when the caller asks for its MLL gradient. The
        // KernelBase default throws for a kernel that declares extras without defining it.
        if (d_mll_d_hp_kern_extra_ptr)
            add_hp_kern_extra_grad_contribution(
                    hp_grad_inputs, idx_a, idx_b_begin, idx_b_end, A_ptr, mirror_sign_ptr, d_mll_d_hp_kern_extra_ptr);
    }

    // d(K_ii)/d(hp_gamma_l) = dk/d(xdot_inner_prod) 2 hp_gamma_l x_il^2, (n_train, n_dim), with dk/d(xdot_inner_prod)
    // taken at each point's own inner product g_ii = ||xdot_i_vec||^2.
    arma::mat calc_d_kern_diag_d_hp_gamma_mat(const HpGradInputs& hp_grad_inputs) const final {
        const arma::vec& hp_gamma_vec = hp_grad_inputs.hp_gamma_vec;
        const arma::mat X_sq_ntrain_ndim_mat = arma::square(hp_grad_inputs.X_ntrain_ndim_mat);

        // g_ii = sum_d hp_gamma_d^2 x_id^2, one matrix-vector product for every point.
        const arma::vec g_self_vec = X_sq_ntrain_ndim_mat * arma::square(hp_gamma_vec);
        const double* hp_kern_extra_ptr = detail::calc_hp_kern_extra_ptr(hp_grad_inputs.hp_kern_extra_vec);
        const arma::vec d_kern_val_d_inner_prod_vec = calc_d_kern_val_d_inner_prod_vec(g_self_vec, hp_kern_extra_ptr);

        arma::mat d_kern_diag_d_hp_gamma_ntrain_ndim_mat = X_sq_ntrain_ndim_mat;
        d_kern_diag_d_hp_gamma_ntrain_ndim_mat.each_row() %= 2.0 * hp_gamma_vec.t();
        d_kern_diag_d_hp_gamma_ntrain_ndim_mat.each_col() %= d_kern_val_d_inner_prod_vec;

        return d_kern_diag_d_hp_gamma_ntrain_ndim_mat;
    }

    // ── The prior variance term of the posterior variance gradient ────────────
    // d(k(x', x'))/d(x'_l) = dk/d(xdot_inner_prod) 2 hp_gamma_l xdot'_l, needed because k(x', x') moves with the
    // query point, unlike a stationary kernel's constant diagonal. (n_dim, n_post).
    arma::mat calc_d_kern_diag_val_d_x_post_mat(
            const arma::mat& Xdot_ndim_npost_mat,
            const arma::vec& hp_gamma_vec,
            const double* hp_kern_extra_ptr) const final {
        // g_tt for every query point, the column sums of the squared scaled points.
        const arma::vec g_self_vec = arma::vectorise(arma::sum(arma::square(Xdot_ndim_npost_mat), 0));
        const arma::vec d_kern_val_d_inner_prod_vec = calc_d_kern_val_d_inner_prod_vec(g_self_vec, hp_kern_extra_ptr);

        arma::mat d_kern_diag_val_ndim_npost_mat = Xdot_ndim_npost_mat;
        d_kern_diag_val_ndim_npost_mat.each_row() %= 2.0 * d_kern_val_d_inner_prod_vec.t();
        d_kern_diag_val_ndim_npost_mat.each_col() %= hp_gamma_vec;

        return d_kern_diag_val_ndim_npost_mat;
    }

    // ── The posterior input-space gradient ────────────────────────────────────
    // h^(r,l)_i = hp_gamma_l xdot_il, the inner product being linear in the query, which so does not enter.
    void fill_q_Hr_prod(
            const double* /*xdot_post_ptr*/,
            const arma::vec& hp_gamma_vec,
            const double /*q_sum*/,
            const double* q_xdot_sum_ptr,
            double* q_Hr_prod_ptr_out) const final {
        for (arma::uword i_dim = 0; i_dim < hp_gamma_vec.n_elem; ++i_dim)
            q_Hr_prod_ptr_out[i_dim] = hp_gamma_vec(i_dim) * q_xdot_sum_ptr[i_dim];
    }

   protected:
    KernelInnerProduct() = default;

   private:
    // xdot_inner_prod_ptr memory: IN: xdot_inner_prod, OUT: kernel values
    template <bool kWithRdot>
    GPFLASH_SIMD_CLONES static void fill_val_and_common_rdot(
            double* GPFLASH_RESTRICT xdot_inner_prod_ptr,
            const std::ptrdiff_t n_elem,
            const double* hp_kern_extra_ptr,
            double* GPFLASH_RESTRICT kern_common_rdot_ptr_out) {
        const Profile profile(hp_kern_extra_ptr);
        GPFLASH_OMP_SIMD
        for (std::ptrdiff_t i_elem = 0; i_elem < n_elem; ++i_elem) {
            const double xdot_inner_prod = xdot_inner_prod_ptr[i_elem];
            xdot_inner_prod_ptr[i_elem] = profile.calc_k(xdot_inner_prod);
            if (kWithRdot) kern_common_rdot_ptr_out[i_elem] = profile.calc_common_rdot(xdot_inner_prod);
        }
    }

    // dk/d(xdot_inner_prod) at each entry of g_vec.
    static arma::vec calc_d_kern_val_d_inner_prod_vec(const arma::vec& g_vec, const double* hp_kern_extra_ptr) {
        const Profile profile(hp_kern_extra_ptr);
        arma::vec d_kern_val_d_inner_prod_vec(g_vec.n_elem, arma::fill::none);
        for (arma::uword i_elem = 0; i_elem < g_vec.n_elem; ++i_elem)
            d_kern_val_d_inner_prod_vec(i_elem) = profile.calc_common_rdot(g_vec(i_elem));
        return d_kern_val_d_inner_prod_vec;
    }
};

}  // namespace kernel
}  // namespace gpflash
