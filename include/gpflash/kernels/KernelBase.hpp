/**
 * KernelBase.hpp -- the kernel interface every tier above kernels/ names.
 *
 * A kernel is an object: every tier takes `const KernelBase&`, and kernel_by_id in KernelDispatch.hpp turns a
 * KernelId into one. A concrete kernel derives a family (KernelRadial, ...), which supplies every method but
 * the kernel's own.
 *
 * Every method takes a whole column, run or matrix of points, so one virtual call covers it and the loop over
 * points stays inside the kernel, beside the per-element math it calls and open to vectorization. Some
 * quantities also have a single-point form, which the one-query posterior path reaches once per call.
 *
 * Past the methods that build the kernel's own space from raw X, points arrive in that space, so the declarations
 * spell them Ydot and n_feature. A family that runs no feature map spells the same arguments Xdot and n_dim, where
 * the two coincide.
 *
 * Instances hold no mutable state: one is shared across every OpenMP thread. Hyperparameters stay in HpVal and
 * arrive as arguments.
 */
#pragma once

#include <armadillo>  // arma::mat, arma::vec, arma::rowvec
#include <cstddef>    // std::ptrdiff_t
#include <random>     // std::mt19937_64, for draw_spectral_var
#include <string>     // std::string, for the not-implemented message

#include "gpflash/core/Errors.hpp"                   // ErrorNotImplemented, for the defaults that throw
#include "gpflash/inputs/KernelId.hpp"               // KernelId
#include "gpflash/inputs/SymmetrySpec.hpp"           // SymmetrySpec, which calc_x_center_vec reads
#include "gpflash/kernels/HpGradInputs.hpp"          // HpGradInputs
#include "gpflash/kernels/OptzSeeding.hpp"           // OptzSeeding
#include "gpflash/linear_algebra/InnerProducts.hpp"  // fill_mat_transpose_vec_prod

namespace gpflash {
namespace kernel {

class KernelBase {
   public:
    virtual ~KernelBase() = default;

    // ── Identity ──────────────────────────────────────────────────────────────
    // The one name accepted for this kernel, and its cache-file integer.
    virtual const char* kernel_name() const = 0;
    virtual KernelId kernel_id() const = 0;

    // ── What the kernel declares ──────────────────────────────────────────────
    // Extra hyperparameters beyond hp_gamma's n_dim entries, in the order the kernel unpacks them. The count is
    // constant or grows with the dimension, so n_hp_kern_extra(1) == 0 means "none at all".
    virtual int n_hp_kern_extra(int /*n_dim_input*/) const { return 0; }

    // Whether k(x, x) == 1 for every point, so K is a correlation matrix and assembly skips the scaling to a unit
    // diagonal. A kernel returning false overrides the diagonal-derivative defaults below.
    virtual bool is_kern_diag_unity() const = 0;
    // Whether k(x, y) depends on x - y alone, so the points can be measured from any origin.
    virtual bool is_stationary() const { return false; }
    // Whether a symmetry model may wrap this kernel: it is stationary, and it defines the mirror in its feature space
    // and the mirrored gradients below.
    virtual bool is_symmetrizable() const { return false; }

    // The input dimension behind a feature count. The identity unless the kernel maps its points.
    virtual int calc_n_dim_input(const int n_feature) const { return n_feature; }

    // Where a fit of this kernel should start and sample; an unset OptzSeeding asks for the shared default start.
    virtual OptzSeeding calc_optz_seeding(const arma::mat& /*X_ndim_ntrain_mat*/) const { return OptzSeeding(); }

    // ── The points the kernel is evaluated on ─────────────────────────────────
    // Every point is measured from x_center_vec before the map: a stationary kernel's squared distances lose digits
    // to cancellation where the data sits far from 0 (KernelStationary.hpp), and its model is the same from any
    // origin. Any other kernel's model depends on the origin, so its center is 0.
    //
    // The training points' per-dimension median, so one extreme point does not move the center. A dimension the
    // mirror flips keeps 0, on the mirror plane; the mirror is checked against the data before this.
    arma::vec calc_x_center_vec(const arma::mat& X_ndim_ntrain_mat, const SymmetrySpec& symmetry_spec) const {
        if (!is_stationary()) return arma::vec(X_ndim_ntrain_mat.n_rows, arma::fill::zeros);

        arma::vec x_center_vec = arma::median(X_ndim_ntrain_mat, 1);
        if (symmetry_spec.is_on()) x_center_vec.elem(arma::find(symmetry_spec.mirror_sign_vec < 0.0)).zeros();
        return x_center_vec;
    }

    // Y: the centered points in the kernel's own space, unscaled, or empty where the kernel runs no map -- which is
    // what callers test. These defaults run no map, so Ydot = Xdot = hp_gamma .* (X - x_center).
    virtual arma::mat calc_feature_points_mat(
            const arma::mat& /*X_ndim_npoint_mat*/,
            const arma::vec& /*x_center_vec*/,
            const arma::vec& /*hp_gamma_vec*/,
            const arma::vec& /*hp_kern_extra_vec*/) const {
        return arma::mat{};
    }

    // Ydot: those points scaled by their own space's length scales, which every kernel value is computed from.
    virtual arma::mat calc_scaled_feature_points_mat(
            const arma::mat& X_ndim_npoint_mat,
            const arma::vec& x_center_vec,
            const arma::vec& hp_gamma_vec,
            const arma::vec& /*hp_kern_extra_vec*/) const {
        // Centered into the one result matrix, then scaled in place, so no second matrix is formed.
        arma::mat Ydot_ndim_npoint_mat = X_ndim_npoint_mat.each_col() - x_center_vec;
        Ydot_ndim_npoint_mat.each_col() %= hp_gamma_vec;
        return Ydot_ndim_npoint_mat;
    }

    // The mirror S of a symmetry model as it acts on Ydot, one sign per feature: Ydot(S x) = feature signs .* Ydot(x).
    // mirror_sign_vec is S in input dimensions. A kernel that does not define it cannot be symmetrized.
    virtual arma::vec calc_feature_mirror_sign_vec(const arma::vec& /*mirror_sign_vec*/) const {
        throw ErrorNotImplemented(
                std::string("gpflash::kernel::") + kernel_name()
                + " does not define calc_feature_mirror_sign_vec, so it cannot be the base kernel of a symmetry "
                  "model.");
    }

    // Single-point counterpart, for the one-query posterior path.
    virtual arma::vec calc_scaled_feature_point_vec(
            const arma::vec& x_ndim_vec,
            const arma::vec& x_center_vec,
            const arma::vec& hp_gamma_vec,
            const arma::vec& /*hp_kern_extra_vec*/) const {
        return (x_ndim_vec - x_center_vec) % hp_gamma_vec;
    }

    // ── From points to the scalar the kernel reads ────────────────────────────
    // The family decides what that scalar is: the scaled squared distance for a stationary kernel, the Gram
    // cross term for a non-stationary one.

    // A contiguous run of pairs sharing one of their two points: the training points against one query.
    // sq_norm_shared is that one point's norm, the same for every entry.
    //
    // kern_input_ptr memory: IN: ydot_inner_prod, OUT: the kernel's input scalar
    virtual void calc_kern_input_inplace(
            double* kern_input_ptr, int n_elem, const double* sq_norm_ptr, double sq_norm_shared) const = 0;

    // ── From that scalar to the kernel value ──────────────────────────────────
    // Two methods, one per caller: the values alone where no gradient follows, the values and c^(rdot) for an MLL or
    // posterior gradient. Both count in std::ptrdiff_t, not int: the batch posterior hands them a whole
    // (n_train, n_post) block at once, and that product can exceed int.

    // kern_input_ptr memory: IN: the kernel's input scalar, OUT: kernel values
    virtual void calc_kern_val_inplace(
            double* kern_input_ptr, std::ptrdiff_t n_elem, const double* hp_kern_extra_ptr) const = 0;

    // The same, also writing c^(rdot), the per-pair factor every derivative of k carries. It falls out of the
    // value, so an MLL or posterior gradient costs no second kernel evaluation.
    //
    // kern_input_ptr memory: IN: the kernel's input scalar, OUT: kernel values
    virtual void calc_kern_val_and_common_rdot_inplace(
            double* kern_input_ptr,
            std::ptrdiff_t n_elem,
            const double* hp_kern_extra_ptr,
            double* kern_common_rdot_ptr_out) const = 0;

    // One column of K's strict lower triangle: n_below kernel inputs, overwritten with n_below kernel values.
    // kern_common_rdot_col_ptr_out receives c^(rdot) for the same pairs; null asks for the values alone.
    //
    // ydot_inner_prod_col_ptr memory: IN: ydot_inner_prod, OUT: kernel values
    virtual void calc_kmat_column_inplace(
            double* ydot_inner_prod_col_ptr,
            int n_below,
            double sq_norm_col,
            const double* sq_norm_below_ptr,
            const double* hp_kern_extra_ptr,
            double* kern_common_rdot_col_ptr_out) const = 0;

    // ── The diagonal ──────────────────────────────────────────────────────────
    // k(x, x): K's diagonal, and the posterior's prior variance, at one point or at many. The two must agree, which
    // test_gpflash_kernel_contract.cpp checks.
    virtual double calc_kern_diag_val(double ydot_sq_norm, const double* hp_kern_extra_ptr) const = 0;
    virtual arma::vec calc_kern_diag_val_vec(
            const arma::vec& ydot_sq_norm_vec, const double* hp_kern_extra_ptr) const = 0;

    // ── The MLL gradient ──────────────────────────────────────────────────────
    // Accumulates sum_row_a into the running sums, for point idx_a against the contiguous range
    // [idx_b_begin, idx_b_end). A_ptr holds the caller's adjoint with c^(rdot) already folded in, entry zero at
    // idx_b_begin. d_mll_d_hp_kern_extra_ptr is null to skip the extras.
    virtual void add_hp_grad_contribution(
            const HpGradInputs& hp_grad_inputs,
            int idx_a,
            int idx_b_begin,
            int idx_b_end,
            const double* A_ptr,
            double* d_mll_d_hp_gamma_ptr,
            double* d_mll_d_hp_kern_extra_ptr) const = 0;

    // The same sums with the second point mirrored, which a symmetry model's mirrored term needs: every h^(alpha,l)
    // is taken at the pair (x_a, S x_b). With idx_b_begin = idx_a it is the pair (x_a, S x_a), whose value is the
    // mirrored diagonal. A kernel that does not define it cannot be symmetrized.
    virtual void add_hp_grad_contribution_mirrored(
            const HpGradInputs& /*hp_grad_inputs*/,
            int /*idx_a*/,
            int /*idx_b_begin*/,
            int /*idx_b_end*/,
            const double* /*A_ptr*/,
            const arma::vec& /*mirror_sign_vec*/,
            double* /*d_mll_d_hp_gamma_ptr*/,
            double* /*d_mll_d_hp_kern_extra_ptr*/) const {
        throw ErrorNotImplemented(
                std::string("gpflash::kernel::") + kernel_name()
                + " does not define add_hp_grad_contribution_mirrored, so it cannot be the base kernel "
                  "of a symmetry model.");
    }

    // The same for the kernel's own extras, whose derivative is not the family's chain rule. A kernel declaring
    // extras and not overriding this throws on its first MLL gradient evaluation.
    virtual void add_hp_kern_extra_grad_contribution(
            const HpGradInputs& /*hp_grad_inputs*/,
            int /*idx_a*/,
            int /*idx_b_begin*/,
            int /*idx_b_end*/,
            const double* /*A_ptr*/,
            double* /*d_mll_d_hp_kern_extra_ptr*/) const {
        throw ErrorNotImplemented(
                std::string("gpflash::kernel::") + kernel_name()
                + " declares extra hyperparameters but does not define add_hp_kern_extra_grad_contribution: "
                  "their derivative is not the family's chain rule, so the kernel must supply it.");
    }

    // Its mirrored counterpart, at the pair (x_a, S x_b), for a kernel whose family defines the mirrored hp_gamma sum.
    virtual void add_hp_kern_extra_grad_contribution_mirrored(
            const HpGradInputs& /*hp_grad_inputs*/,
            int /*idx_a*/,
            int /*idx_b_begin*/,
            int /*idx_b_end*/,
            const double* /*A_ptr*/,
            const arma::vec& /*mirror_sign_vec*/,
            double* /*d_mll_d_hp_kern_extra_ptr*/) const {
        throw ErrorNotImplemented(
                std::string("gpflash::kernel::") + kernel_name()
                + " declares extra hyperparameters but does not define "
                  "add_hp_kern_extra_grad_contribution_mirrored, so it cannot be the base kernel of a symmetry "
                  "model.");
    }

    // d(K_ii)/d(hp_gamma_l), (n_row, n_dim), empty where K's diagonal is constant -- which callers read as zero. A
    // kernel whose diagonal varies must override it, so the throw is what keeps that zero from being assumed.
    virtual arma::mat calc_d_kern_diag_d_hp_gamma_mat(const HpGradInputs& /*hp_grad_inputs*/) const {
        if (!is_kern_diag_unity()) throw_varying_diag_not_implemented("calc_d_kern_diag_d_hp_gamma_mat");

        return arma::mat{};
    }

    // The same for the kernel's extras, (n_row, n_hp_kern_extra), empty where no extra moves K's diagonal.
    virtual arma::mat calc_d_kern_diag_d_hp_kern_extra_mat(const HpGradInputs& hp_grad_inputs) const {
        if (!is_kern_diag_unity() && !hp_grad_inputs.hp_kern_extra_vec.is_empty())
            throw_varying_diag_not_implemented("calc_d_kern_diag_d_hp_kern_extra_mat");

        return arma::mat{};
    }

    // ── The posterior input-space gradient ────────────────────────────────────
    // q^T H^(r), the factor the posterior mean and variance gradients share (PosteriorGrad.hpp), entry l being
    // sum_i q_i h^(r,l)_i. The caller passes q_mu or q_sigma and applies the leading factor: sigma_k^2 for the mean,
    // -2 sigma_k^4 for the variance.
    //
    // A kernel writes the one method below, for one query, q_Hr_prod_ptr_out being (n_dim). h^(r,l) splits into a part
    // of the query and a part of the training point, so the sums over the training points come first:
    //
    //     q_sum = sum_i q_i,   q_ydot_sum = sum_i q_i ydot_i, (n_feature)
    //
    // The split rounds to within eps of the larger part, so a query far from the training points' center loses digits
    // in proportion to its distance from it.
    virtual void fill_q_Hr_prod(
            const double* ydot_post_ptr,
            const arma::vec& hp_gamma_vec,
            double q_sum,
            const double* q_ydot_sum_ptr,
            double* q_Hr_prod_ptr_out) const = 0;

    arma::vec calc_kern_q_Hr_prod_vec(
            const arma::mat& Ydot_ntrain_nfeature_mat,
            const arma::vec& ydot_post_vec,
            const arma::vec& hp_gamma_vec,
            const arma::vec& q_vec) const {
        arma::vec q_ydot_sum_vec(Ydot_ntrain_nfeature_mat.n_cols, arma::fill::none);
        detail::fill_mat_transpose_vec_prod(Ydot_ntrain_nfeature_mat, q_vec.memptr(), q_ydot_sum_vec.memptr());
        arma::vec q_Hr_prod_vec(hp_gamma_vec.n_elem, arma::fill::none);
        fill_q_Hr_prod(
                ydot_post_vec.memptr(),
                hp_gamma_vec,
                arma::accu(q_vec),
                q_ydot_sum_vec.memptr(),
                q_Hr_prod_vec.memptr());
        return q_Hr_prod_vec;
    }

    // The same for many queries, (n_dim, n_post), from sums the caller formed.
    arma::mat calc_kern_q_Hr_prod_mat(
            const arma::mat& Ydot_nfeature_npost_mat,
            const arma::mat& q_ydot_sum_nfeature_npost_mat,
            const arma::rowvec& q_sum_row,
            const arma::vec& hp_gamma_vec) const {
        arma::mat q_Hr_prod_ndim_npost_mat(hp_gamma_vec.n_elem, Ydot_nfeature_npost_mat.n_cols, arma::fill::none);
        for (arma::uword i_post = 0; i_post < Ydot_nfeature_npost_mat.n_cols; ++i_post)
            fill_q_Hr_prod(
                    Ydot_nfeature_npost_mat.colptr(i_post),
                    hp_gamma_vec,
                    q_sum_row(i_post),
                    q_ydot_sum_nfeature_npost_mat.colptr(i_post),
                    q_Hr_prod_ndim_npost_mat.colptr(i_post));
        return q_Hr_prod_ndim_npost_mat;
    }

    // ── The prior variance term of the posterior variance gradient ────────────
    //     variance(x')       = sigma_k^2 ( k(x', x') - sigma_k^2 ||L_Sigma^-1 k_*||^2 )
    //     d(variance)/d(x')  = sigma_k^2 d(k(x', x'))/d(x') - 2 sigma_k^4 (Sigma^-1 k_*)^T J_k
    //
    // These two return d(k(x', x'))/d(x'), the first term without its sigma_k^2, empty where the diagonal is
    // constant so the caller skips it.
    virtual arma::vec calc_d_kern_diag_val_d_x_post_vec(
            const arma::vec& /*ydot_post_vec*/,
            const arma::vec& /*hp_gamma_vec*/,
            const double* /*hp_kern_extra_ptr*/) const {
        if (!is_kern_diag_unity()) throw_varying_diag_not_implemented("calc_d_kern_diag_val_d_x_post_vec");

        return arma::vec{};
    }

    virtual arma::mat calc_d_kern_diag_val_d_x_post_mat(
            const arma::mat& /*Ydot_nfeature_npost_mat*/,
            const arma::vec& /*hp_gamma_vec*/,
            const double* /*hp_kern_extra_ptr*/) const {
        if (!is_kern_diag_unity()) throw_varying_diag_not_implemented("calc_d_kern_diag_val_d_x_post_mat");

        return arma::mat{};
    }

    // ── The spectral frequencies, for sample paths (PosteriorSamplePaths.hpp) ──
    // A kernel that is a Gaussian scale mixture in its scaled points, k = E[exp(-lambda ||rdot_vec||^2 / 2)] over some
    // lambda >= 0, has spectral frequencies lambda^(1/2) z, z ~ N(0, I), in Ydot's coordinates. This draws one lambda.
    // A kernel that does not define it has no sample paths.
    virtual double draw_spectral_var(std::mt19937_64& /*rng*/, const double* /*hp_kern_extra_ptr*/) const {
        throw ErrorNotImplemented(
                std::string("gpflash::kernel::") + kernel_name()
                + " does not define draw_spectral_var, so it has no sample paths. The squared exponential, Matern and "
                  "rational quadratic kernels do.");
    }

    // ── A gradient-enhanced model ─────────────────────────────────────────────
    // K and k_* have n_row rows, laid out by kern_mat_row_layout: a point's value row holds f(x_i), and the row 1 + d
    // after it d(f)/d(x_d) at x_i. They need three factors of the kernel in the scaled distance rdot_norm =
    // ||rdot_vec||, with rdot_vec the difference of the two scaled points:
    //
    //     c^(rdot)  = (d(k)/d(rdot_norm)) / rdot_norm
    //     c^(rdot2) = (d(c^(rdot))/d(rdot_norm)) / rdot_norm
    //     c^(rdot3) = (d(c^(rdot2))/d(rdot_norm)) / rdot_norm
    //
    // Each divides by rdot_norm because the chain rule brings that division. c^(rdot) and c^(rdot2) stay finite as
    // rdot_norm goes to 0, where a derivative in rdot_norm alone gives no direction.
    //
    // hr_vec, read "h of r", is the chain-rule factor between the scaled distance and the separation r_vec of the two
    // points. Its entry l is the GpFlash paper's h^(r,l):
    //
    //     hr_l = d(rdot_norm^2 / 2)/d(r_l),   so d(k)/d(r_l) = c^(rdot) hr_l
    //
    // Entry l depends on r_l alone, so the Jacobian of hr_vec is diagonal, d_hr_d_r_vec. With r_vec = x_i - x_j, so
    // that d/d(x_i) is d/d(r_vec) and d/d(x_j) is -d/d(r_vec):
    //
    //     d_kern_d_r_vec      = c^(rdot) hr_vec
    //     d2_kern_d_r_d_r_mat = c^(rdot2) hr_vec hr_vec^T + c^(rdot) diag(d_hr_d_r_vec)
    //
    //     hr_vec = gamma^2 .* r_vec and d_hr_d_r_vec = gamma^2 for a radial kernel, where rdot_vec = gamma .* r_vec
    //
    // The block of K for the pair (i, j) is the covariance of the value and gradient at x_i with those at x_j:
    //
    //     K_blk(i, j) = [ k                -d_kern_d_r_vec^T    ]
    //                   [ d_kern_d_r_vec   -d2_kern_d_r_d_r_mat ]
    //
    // and every diagonal block is diag(1, f_grad_diag_scale d_hr_d_r_vec(0)), with f_grad_diag_scale = -c^(rdot)(0).
    //
    // A symmetry model with mirror S adds parity_sign times the mirrored block
    //
    //     K_mirror_blk(i, j) = K_blk(x_i, S x_j) diag(1, S)
    //
    // whose last factor is the chain rule d(S x_j)/d(x_j). Its factors are those of the pair (x_i, S x_j).
    //
    // K holds only the rows and columns of the derivatives that are given (KernMatRowLayout.hpp): those of the first
    // n_dim_w_der inputs, at the points that have them. A point without derivatives has its value's row and column
    // alone. r_vec and rdot_norm always span every input.
    //
    // An adjoint block is the (n_dim_w_der + 1) square block contracted with a derivative of K_blk. Its parts are named
    // row kind, then column kind: adjoint_val_val, adjoint_val_grad_vec, adjoint_grad_val_vec, Adjoint_grad_grad_mat.
    // The rows and columns that a point does not have are in the memory but never read.
    //
    // A kernel that does not define these cannot fit the gradients of the target function. is_f_grad_capable says so
    // before any matrix is allocated, and must be read first: the defaults throw, which must not happen inside a
    // parallel region.
    virtual bool is_f_grad_capable() const { return false; }

    // See above.
    virtual double calc_f_grad_diag_scale() const { throw_f_grad_not_implemented("calc_f_grad_diag_scale"); }

    // Values and the three factors over a run of pairs, with one exponential per pair. kern_common_rdot3_ptr_out is
    // null where it is not wanted: the MLL gradient alone reads c^(rdot3), and only for two points with derivatives.
    //
    // rdot_sq_norm_ptr memory: IN: rdot_norm^2, OUT: kernel values
    virtual void calc_kern_val_and_common_rdot_with_f_grad_inplace(
            double* /*rdot_sq_norm_ptr*/,
            std::ptrdiff_t /*n_elem*/,
            const double* /*hp_kern_extra_ptr*/,
            double* /*kern_common_rdot_ptr_out*/,
            double* /*kern_common_rdot2_ptr_out*/,
            double* /*kern_common_rdot3_ptr_out*/) const {
        throw_f_grad_not_implemented("calc_kern_val_and_common_rdot_with_f_grad_inplace");
    }

    // The posterior mean's sum over the training points for one query, which needs one c^(k) per point and no k_*
    // (MeanPostOperands in PosteriorPrecompute.hpp):
    //
    //     k_*^T Sigma^-1 r = sum_i ( k_i lin_sol_val_i - c^(rdot)_i t_i )
    //
    // The pointers hold, per training point, rdot_norm^2, lin_sol_val_i and t_i. A kernel takes its exponentials an
    // array at a time (VectorMath.hpp) in scratch_ptr, (2 n_elem).
    virtual double calc_mean_post_sum_with_f_grad(
            const double* /*rdot_sq_norm_ptr*/,
            const double* /*t_ptr*/,
            std::ptrdiff_t /*n_elem*/,
            const double* /*hp_kern_extra_ptr*/,
            const double* /*lin_sol_val_ptr*/,
            double* /*scratch_ptr*/) const {
        throw_f_grad_not_implemented("calc_mean_post_sum_with_f_grad");
    }

    // The same sum, and per training point the two factors its gradient in x' reads, all from the one c^(k) per point.
    // Each pointer is read at entry i before entry i is written:
    //
    //     rdot_sq_norm_in_q_out_ptr        IN rdot_norm^2,  OUT q_i = lin_sol_val_i c^(rdot)_i - c^(rdot2)_i t_i
    //     t_in_kern_common_rdot_out_ptr    IN t_i,  OUT c^(rdot)_i
    //
    // and q_sum_out is sum_i q_i.
    virtual double calc_mean_post_sum_and_grad_factors_with_f_grad_inplace(
            double* /*rdot_sq_norm_in_q_out_ptr*/,
            double* /*t_in_kern_common_rdot_out_ptr*/,
            std::ptrdiff_t /*n_elem*/,
            const double* /*hp_kern_extra_ptr*/,
            const double* /*lin_sol_val_ptr*/,
            double* /*scratch_ptr*/,
            double& /*q_sum_out*/) const {
        throw_f_grad_not_implemented("calc_mean_post_sum_and_grad_factors_with_f_grad_inplace");
    }

    // Training point i's b_i, (n_feature), with which its term t_i above is linear in the scaled query:
    //
    //     t_i = hr_vec . lin_sol_der = ydot' . b_i - ydot_i . b_i,   hr_vec at r_vec = x' - x_i
    //
    // lin_sol_der_ptr holds the point's n_dim_w_der derivative entries of Sigma^-1 r. The gradient of the mean's sum in
    // x' is then fill_q_Hr_prod with sum_i (q_i ydot_i + c^(rdot)_i b_i) in place of q_ydot_sum.
    virtual void fill_mean_post_b(
            const KernMatRowLayout& /*kern_mat_row_layout*/,
            const double* /*ydot_train_ptr*/,
            const arma::vec& /*hp_gamma_vec*/,
            const double* /*lin_sol_der_ptr*/,
            double* /*b_ptr*/) const {
        throw_f_grad_not_implemented("fill_mean_post_b");
    }

    // Point column idx_point_col of K's lower block triangle: its diagonal block and the blocks (i, j) for i > j, in
    // the (n_row, n_row) column-major buffer. With store_hp_grad_factors, the pairs' three factors also go to the
    // strict upper triangle for the MLL gradient, in the order of i. Of the n_below = n_train - 1 - idx_point_col
    // pairs, the first n_below_w_der have derivatives at both points, and idx_col_factor is
    // kern_mat_row_layout.idx_col_factor(idx_point_col):
    //
    //     c^(rdot):  column idx_col_factor,     rows 0 ... n_below - 1
    //     c^(rdot3): column idx_col_factor,     rows n_below ... n_below + n_below_w_der - 1
    //     c^(rdot2): column idx_col_factor + 1, rows 0 ... n_below - 1
    //
    // c^(rdot3) shares the first column because it has fewer entries: with n_dim_w_der = 1 there is no room there for
    // c^(rdot2). A point without derivatives stores c^(rdot) alone, which is all its pairs need.
    //
    // scratch_ptr is the calling thread's, n_train (n_dim_w_der + 3) doubles.
    //
    // buffer_ptr memory: IN: unread, OUT: this column's blocks, and its factors when stored; every other entry
    // unwritten
    virtual void calc_kmat_point_column_with_f_grad_inplace(
            const KernMatRowLayout& /*kern_mat_row_layout*/,
            const arma::mat& /*Ydot_ntrain_nfeature_mat*/,
            const arma::vec& /*hp_gamma_vec*/,
            int /*idx_point_col*/,
            const double* /*hp_kern_extra_ptr*/,
            double* /*buffer_ptr*/,
            double* /*scratch_ptr*/,
            bool /*store_hp_grad_factors*/) const {
        throw_f_grad_not_implemented("calc_kmat_point_column_with_f_grad_inplace");
    }

    // Adds parity_sign K_mirror_blk(i, j) to point column j = idx_point_col, for i >= j; of the block i = j, the lower
    // triangle alone. The three outputs receive the factors of these n_train - j pairs, starting with the pair
    // (j, j), without parity_sign. They are null where no MLL gradient follows, the last two also for a point without
    // derivatives. scratch_ptr is as above.
    virtual void add_kmat_point_column_mirrored_with_f_grad_inplace(
            const KernMatRowLayout& /*kern_mat_row_layout*/,
            const arma::mat& /*Ydot_ntrain_nfeature_mat*/,
            const arma::vec& /*hp_gamma_vec*/,
            const arma::vec& /*mirror_sign_vec*/,
            double /*parity_sign*/,
            int /*idx_point_col*/,
            const double* /*hp_kern_extra_ptr*/,
            double* /*buffer_ptr*/,
            double* /*scratch_ptr*/,
            double* /*kern_common_rdot_mirror_ptr_out*/,
            double* /*kern_common_rdot2_mirror_ptr_out*/,
            double* /*kern_common_rdot3_mirror_ptr_out*/) const {
        throw_f_grad_not_implemented("add_kmat_point_column_mirrored_with_f_grad_inplace");
    }

    // <adjoint_blk, d(K_blk(i, j))/d(hp_gamma_l)>_F for every l, added to d_mll_d_hp_gamma_ptr. adjoint_blk_ptr is
    // column-major; i and j are an ordered pair, either way round, and the factors are that pair's, with c^(rdot2) and
    // c^(rdot3) read only where K_blk(i, j) needs them. The caller owns any factor of two for the transposed block.
    // scratch_ptr is the calling thread's, 3 n_dim doubles.
    //
    // d_mll_d_hp_kern_extra_ptr receives the same for the kernel's extras, through
    // add_hp_kern_extra_grad_contribution_with_f_grad; null skips them.
    virtual void add_hp_grad_contribution_with_f_grad(
            const HpGradInputs& /*hp_grad_inputs*/,
            int /*idx_point_i*/,
            int /*idx_point_j*/,
            const double* /*adjoint_blk_ptr*/,
            double /*kern_common_rdot*/,
            double /*kern_common_rdot2*/,
            double /*kern_common_rdot3*/,
            double* /*scratch_ptr*/,
            double* /*d_mll_d_hp_gamma_ptr*/,
            double* /*d_mll_d_hp_kern_extra_ptr*/) const {
        throw_f_grad_not_implemented("add_hp_grad_contribution_with_f_grad");
    }

    // The same for K_mirror_blk(i, j), where i = j is allowed. The caller owns parity_sign.
    virtual void add_hp_grad_contribution_mirrored_with_f_grad(
            const HpGradInputs& /*hp_grad_inputs*/,
            int /*idx_point_i*/,
            int /*idx_point_j*/,
            const double* /*adjoint_blk_ptr*/,
            double /*kern_common_rdot*/,
            double /*kern_common_rdot2*/,
            double /*kern_common_rdot3*/,
            const arma::vec& /*mirror_sign_vec*/,
            double* /*scratch_ptr*/,
            double* /*d_mll_d_hp_gamma_ptr*/,
            double* /*d_mll_d_hp_kern_extra_ptr*/) const {
        throw_f_grad_not_implemented("add_hp_grad_contribution_mirrored_with_f_grad");
    }

    // One pair's share for the kernel's own extras, where K_blk reaches them only through k, c^(rdot) and c^(rdot2).
    // The three weights are the adjoint contracted with the terms each of them multiplies:
    //
    //     A_val_val = adjoint_val_val c^(rdot), as add_hp_kern_extra_grad_contribution takes it
    //     A_rdot    = c^(rdot)  times the terms of K_blk on c^(rdot),  which weights d(ln|c^(rdot)|)/d(hp_kern_extra)
    //     A_rdot2   = c^(rdot2) times the terms of K_blk on c^(rdot2), which weights d(ln|c^(rdot2)|)/d(hp_kern_extra)
    //
    // A radial kernel with extras that can fit gradients must define it.
    virtual void add_hp_kern_extra_grad_contribution_with_f_grad(
            const HpGradInputs& /*hp_grad_inputs*/,
            double /*rdot_sq_norm*/,
            double /*A_val_val*/,
            double /*A_rdot*/,
            double /*A_rdot2*/,
            double* /*d_mll_d_hp_kern_extra_ptr*/) const {
        throw_f_grad_not_implemented("add_hp_kern_extra_grad_contribution_with_f_grad");
    }

    // The covariance of the value at one query x' with everything observed, k_*, (n_row): with r_vec = x' - x_i, point
    // i's value row is k and its derivative rows, if any, are -d_kern_d_r_vec. The two optional outputs, (n_train),
    // receive c^(rdot) and c^(rdot2), which only a gradient in x' reads.
    virtual arma::vec calc_cross_kern_with_f_grad_vec(
            const KernMatRowLayout& /*kern_mat_row_layout*/,
            const arma::mat& /*Ydot_ntrain_nfeature_mat*/,
            const arma::vec& /*ydot_post_vec*/,
            const arma::vec& /*hp_gamma_vec*/,
            const double* /*hp_kern_extra_ptr*/,
            arma::vec* /*kern_common_rdot_post_vec_out*/,
            arma::vec* /*kern_common_rdot2_post_vec_out*/) const {
        throw_f_grad_not_implemented("calc_cross_kern_with_f_grad_vec");
    }

    // The same for many queries, (n_row, n_post), with the optional outputs (n_train, n_post).
    virtual arma::mat calc_cross_kern_with_f_grad_mat(
            const KernMatRowLayout& /*kern_mat_row_layout*/,
            const arma::mat& /*Ydot_ntrain_nfeature_mat*/,
            const arma::mat& /*Ydot_nfeature_npost_mat*/,
            const arma::vec& /*hp_gamma_vec*/,
            const double* /*hp_kern_extra_ptr*/,
            arma::mat* /*kern_common_rdot_ntrain_npost_mat_out*/,
            arma::mat* /*kern_common_rdot2_ntrain_npost_mat_out*/) const {
        throw_f_grad_not_implemented("calc_cross_kern_with_f_grad_mat");
    }

    // (d(k_*)/d(x'))^T lin_sol_vec, (n_dim), for one query. lin_sol_vec, (n_row), is v_res for the mean or Sigma^-1 k_*
    // for the variance. It leaves out sigma_k^2 or -2 sigma_k^4, as calc_kern_q_Hr_prod_vec does.
    virtual arma::vec calc_d_kern_sum_d_x_post_with_f_grad(
            const KernMatRowLayout& /*kern_mat_row_layout*/,
            const arma::mat& /*Ydot_ntrain_nfeature_mat*/,
            const arma::vec& /*ydot_post_vec*/,
            const arma::vec& /*hp_gamma_vec*/,
            const arma::vec& /*kern_common_rdot_post_vec*/,
            const arma::vec& /*kern_common_rdot2_post_vec*/,
            const arma::vec& /*lin_sol_vec*/) const {
        throw_f_grad_not_implemented("calc_d_kern_sum_d_x_post_with_f_grad");
    }

    // The same for many queries, (n_dim, n_post), with the training points in both layouts. lin_sol_nrow_npost_mat
    // holds one solve per query, or a single column that every query shares: v_res for the mean.
    virtual arma::mat calc_d_kern_sum_d_x_post_with_f_grad_batch(
            const KernMatRowLayout& /*kern_mat_row_layout*/,
            const arma::mat& /*Ydot_ntrain_nfeature_mat*/,
            const arma::mat& /*Ydot_nfeature_ntrain_mat*/,
            const arma::mat& /*Ydot_nfeature_npost_mat*/,
            const arma::vec& /*hp_gamma_vec*/,
            const arma::mat& /*kern_common_rdot_ntrain_npost_mat*/,
            const arma::mat& /*kern_common_rdot2_ntrain_npost_mat*/,
            const arma::mat& /*lin_sol_nrow_npost_mat*/) const {
        throw_f_grad_not_implemented("calc_d_kern_sum_d_x_post_with_f_grad_batch");
    }

   protected:
    // Only a family derives this; a kernel deriving it directly reimplements a family by accident.
    KernelBase() = default;

    [[noreturn]] void throw_f_grad_not_implemented(const char* method_name) const {
        throw ErrorNotImplemented(
                std::string("gpflash::kernel::") + kernel_name() + " does not define " + method_name
                + ", so it cannot fit the gradients of the target function "
                  "(TrainingData::f_grad_train_ndimwder_ntrainwder_mat). Use sq_exp, matern_5_2, rat_quad or periodic.");
    }

    // Consumers read the empty defaults that call this as zero, which holds only for a constant diagonal. A kernel
    // that inherits one while declaring a varying diagonal gets this instead of a wrong gradient.
    void throw_varying_diag_not_implemented(const char* method_name) const {
        throw ErrorNotImplemented(
                std::string("gpflash::kernel::") + kernel_name() + " declares a varying k(x, x) but does not define "
                + method_name + ": the empty default it would inherit means zero, which is true only of a constant "
                                "diagonal.");
    }
};

}  // namespace kernel
}  // namespace gpflash
