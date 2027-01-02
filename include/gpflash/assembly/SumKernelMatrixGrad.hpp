/**
 * SumKernelMatrixGrad.hpp -- the MLL gradient of a sum of products of kernels, in every kernel hyperparameter.
 *
 *   Sigma = sigma_k^2 (K + eta W) + V,   d(MLL)/d(alpha) = sum_ij Psi_ij d(Sigma_ij)/d(alpha),   Psi symmetric
 *
 * W is K's diagonal, with the noise where K_corr holds it, and eta depends on K_corr through its Gershgorin bound. Both
 * are linear in d(K), so their derivatives go into one adjoint of K rather than into passes of their own:
 *
 *   d(MLL)/d(alpha) = sigma_k^2 sum_{i >= j} Adjoint_ij d(K_ij)/d(alpha)
 *
 * With i* the active row of the bound, kappa = tr(Psi W) / (cond_max - 1) and p_i = sqrt(W_ii):
 *
 *   Adjoint_ij = 2 Psi_ij, i > j, plus kappa sign(K_corr_ij) / (p_i p_j) where i or j is i*
 *   Adjoint_ii = (1 + eta) Psi_ii - kappa |K_corr_{i* i}| / (2 W_ii), plus -kappa (bound - 1) / (2 W_ii) at i = i*
 *
 * One sweep over the point columns then contracts it with every term's derivatives.
 *
 * ── One factor at a time ──
 * Factor f's hyperparameters reach a term k = k_f k_rest through k_f alone, so its share of the contraction is that of
 * a model with the kernel k_f and another adjoint block. For points without derivatives that is k_rest times the
 * adjoint. With derivatives, the blocks K_blk = k [1, -g^T; g, -H] of the product give, with g_rest and H_rest the
 * terms of k_rest (PairRun.hpp) and A the adjoint block, its derivative columns already times S for a mirrored term:
 *
 *     d_vec = A_grad_val - A_val_grad,   A_sym = A_grad_grad + A_grad_grad^T
 *
 *     Effective A_val_val   = k_rest (A_val_val + d_vec . g_rest - <A_grad_grad, H_rest>)
 *     Effective A_grad_val  = k_rest (d_vec - A_sym g_rest), with A_val_grad then zero
 *     Effective A_grad_grad = k_rest A_grad_grad
 *
 * all on the inputs f reads. The kernel's own method for one pair contracts this block with its derivatives. It takes
 * k_rest through the factors c^(rdot) = k a_f, c^(rdot2) = k b_f and so on, k being the term's.
 */
#pragma once

#include <algorithm>  // std::copy_n, std::fill_n, std::max, std::min
#include <armadillo>
#include <cstddef>  // std::ptrdiff_t
#include <vector>

#include "gpflash/assembly/KernHpGrad.hpp"        // KernHpGrad
#include "gpflash/assembly/SumKernelMatrix.hpp"   // SumTermValues
#include "gpflash/core/PerformanceConstants.hpp"  // PERF_*
#include "gpflash/core/Platform.hpp"              // the OpenMP helpers
#include "gpflash/core/ThreadLimit.hpp"           // calc_n_elem_unshared
#include "gpflash/kernels/HpGradInputs.hpp"       // HpGradInputs
#include "gpflash/kernels/sum_of_products/BoundSumOfProducts.hpp"
#include "gpflash/kernels/sum_of_products/PairRun.hpp"
#include "gpflash/preconditioning/EtaTerms.hpp"  // EtaTerms

namespace gpflash {
namespace detail {

// The adjoint above, held as what its columns are formed from. Built after Sigma^-1 replaced K in the buffer.
class KmatAdjoint {
   public:
    KmatAdjoint(
            const arma::vec& lin_sol_sigma_residual_vec,
            const arma::mat& Sigma_inv_mat_lower,
            const arma::vec& psi_diag_vec,
            const EtaTerms& kmat_eta_terms,
            const double trace_psi_w)
            : lin_sol_vec_(lin_sol_sigma_residual_vec),
              Sigma_inv_mat_lower_(Sigma_inv_mat_lower),
              diag_vec_((1.0 + kmat_eta_terms.eta) * psi_diag_vec),
              idx_active_row_(kmat_eta_terms.idx_M_precon_max_abs_row_sum) {
        // No active row, from a single point or the trace bound: eta does not move with the hyperparameters.
        if (idx_active_row_ < 0) return;
        const double kappa = trace_psi_w / (kmat_eta_terms.cond_max - 1.0);
        const arma::vec& active_row_K_corr_vec = kmat_eta_terms.active_row_M_precon_vec;
        active_row_vec_.set_size(active_row_K_corr_vec.n_elem);
        // |x| has no derivative at an exact zero, where +1 is taken.
        active_row_vec_.fill(kappa);
        active_row_vec_.elem(arma::find(active_row_K_corr_vec < 0.0)).fill(-kappa);
        if (!kmat_eta_terms.precon_scales.is_identity()) {
            const arma::vec& inv_p_vec = kmat_eta_terms.precon_scales.inv_precon_scale_vec;
            const arma::vec& w_diag_vec = kmat_eta_terms.precon_scales.M_diag_vec;
            active_row_vec_ %= inv_p_vec * inv_p_vec(idx_active_row_);
            // Already zero at the active row's own entry, where the bound's sum does not run.
            diag_vec_ -= 0.5 * kappa * arma::abs(active_row_K_corr_vec) / w_diag_vec;
            diag_vec_(idx_active_row_) -=
                    0.5 * kappa * (kmat_eta_terms.eig_max_ub_M_precon - 1.0) / w_diag_vec(idx_active_row_);
        }
    }

    // Column idx_col from its diagonal entry down.
    void fill_col(const int idx_col, double* GPFLASH_RESTRICT col_ptr_out) const {
        const int n_below = static_cast<int>(lin_sol_vec_.n_elem) - 1 - idx_col;
        const double* GPFLASH_RESTRICT lin_sol_below_ptr = lin_sol_vec_.memptr() + idx_col + 1;
        const double* GPFLASH_RESTRICT sigma_inv_below_ptr = Sigma_inv_mat_lower_.colptr(idx_col) + idx_col + 1;
        const double lin_sol_col = lin_sol_vec_(idx_col);
        double* GPFLASH_RESTRICT below_ptr = col_ptr_out + 1;
        col_ptr_out[0] = diag_vec_(idx_col);
        GPFLASH_OMP_SIMD
        for (int i_below = 0; i_below < n_below; ++i_below)
            below_ptr[i_below] = lin_sol_below_ptr[i_below] * lin_sol_col - sigma_inv_below_ptr[i_below];

        // A column left of the active row holds one of its entries, and the active row's own column the rest.
        if (idx_col < idx_active_row_)
            below_ptr[idx_active_row_ - idx_col - 1] += active_row_vec_(idx_col);
        else if (idx_col == idx_active_row_)
            for (int i_below = 0; i_below < n_below; ++i_below)
                below_ptr[i_below] += active_row_vec_(idx_col + 1 + i_below);
    }

   private:
    const arma::vec& lin_sol_vec_;
    const arma::mat& Sigma_inv_mat_lower_;
    arma::vec diag_vec_;
    int idx_active_row_;
    arma::vec active_row_vec_;  // kappa sign(K_corr_{i* j}) / (p_i* p_j)
};

// Each factor's HpGradInputs, on its own inputs. They point at the compact points held beside them, so the object is
// neither copied nor moved.
class SumHpGradInputs {
   public:
    SumHpGradInputs(
            const kernel::BoundSumOfProducts& bound, const arma::mat& X_ndim_ntrain_mat, const arma::vec& x_center_vec)
            : X_factor_ndim_ntrain_mat_vec_(bound.factor_vec.size()) {
        for (std::size_t i_factor = 0; i_factor < bound.factor_vec.size(); ++i_factor) {
            const kernel::BoundFactor& factor = bound.factor_vec[i_factor];
            X_factor_ndim_ntrain_mat_vec_[i_factor] = X_ndim_ntrain_mat.rows(factor.placed.idx_dim_vec);
            const arma::mat Y_factor_nfeature_ntrain_mat = factor.kern_fun().calc_feature_points_mat(
                    X_factor_ndim_ntrain_mat_vec_[i_factor],
                    x_center_vec.elem(factor.placed.idx_dim_vec),
                    factor.hp_gamma_vec,
                    factor.hp_kern_extra_vec);
            hp_grad_inputs_vec_.push_back(kernel::make_hp_grad_inputs(
                    X_factor_ndim_ntrain_mat_vec_[i_factor],
                    Y_factor_nfeature_ntrain_mat,
                    factor.hp_gamma_vec,
                    factor.hp_kern_extra_vec,
                    factor.kern_mat_row_layout));
        }
    }
    SumHpGradInputs(const SumHpGradInputs&) = delete;
    SumHpGradInputs& operator=(const SumHpGradInputs&) = delete;

    const kernel::HpGradInputs& operator[](const int idx_factor) const { return hp_grad_inputs_vec_[idx_factor]; }

   private:
    std::vector<arma::mat> X_factor_ndim_ntrain_mat_vec_;
    std::vector<kernel::HpGradInputs> hp_grad_inputs_vec_;
};

// Where a sweep adds: the stacked hyperparameters of the factors, then <Adjoint, K_t> of each term t.
struct SumGradPtrs {
    double* hp_gamma_ptr;
    double* hp_kern_extra_ptr;
    double* term_contraction_ptr;

    double* calc_factor_extra_ptr(const kernel::PlacedKernelFactor& placed) const {
        if (placed.n_hp_kern_extra == 0) return nullptr;  // asks the kernel for no extras term
        return hp_kern_extra_ptr + placed.idx_hp_kern_extra;
    }
};

// One pair of points in the point column a sweep is at, and where its block sits in the column's adjoint.
struct PairBlock {
    int idx_point_col = 0;
    int i_pair = 0;         // the row's point is idx_point_col + i_pair
    int idx_row = 0;        // the block's first row, counted from the column's diagonal entry
    int n_row_blk = 0;      // 1 for a row point without derivatives
    double kern_val = 0.0;  // the term's value at the pair, without the term's scale

    int idx_point_row() const { return idx_point_col + i_pair; }
    bool is_diag_blk() const { return i_pair == 0; }
    bool is_row_w_der() const { return n_row_blk > 1; }
};

// The contraction of one thread, with its scratch. Everything is allocated in the constructor.
class SumGradSweep {
   public:
    SumGradSweep(
            const kernel::BoundSumOfProducts& bound,
            const SumHpGradInputs& sum_hp_grad_inputs,
            const KmatAdjoint& kmat_adjoint,
            const SumTermValues& term_vals,
            const arma::mat& Buffer_mat,
            const kernel::HrInputs hr_inputs_max)
            : bound_(bound),
              sum_hp_grad_inputs_(sum_hp_grad_inputs),
              kmat_adjoint_(kmat_adjoint),
              term_vals_(term_vals),
              Buffer_mat_(Buffer_mat),
              pair_run_(bound, hr_inputs_max),
              adjoint_col_mat_(bound.kern_mat_row_layout.n_row(), bound.kern_mat_row_layout.n_row_per_point_w_der()),
              prod_stationary_vec_(bound.n_point()),
              A_vec_(bound.n_point()) {
        const int n_der = bound.kern_mat_row_layout.n_der;
        int n_factor_max = 0, n_dim_max = 0;
        for (const kernel::EvalTerm& eval_term : bound.eval_term_vec)
            n_factor_max = std::max(n_factor_max, eval_term.n_factor());
        for (const kernel::BoundFactor& factor : bound.factor_vec)
            n_dim_max = std::max(n_dim_max, factor.placed.n_dim());
        A_blk_mat_.set_size(n_der + 1, n_der + 1);
        A_effective_vec_.set_size((n_der + 1) * (n_der + 1));
        d_vec_.set_size(n_der);
        A_sym_mat_.set_size(n_der, n_der);
        A_sym_hr_nder_nfactormax_mat_.set_size(n_der, n_factor_max);
        curvature_vec_.set_size(n_factor_max);
        d_vec_dot_g_vec_.set_size(n_factor_max);
        g_nder_nfactormax_mat_.set_size(n_der, n_factor_max);
        contraction_scratch_vec_.set_size(3 * n_dim_max);
    }

    void add_point_col_hp_grad(const int idx_point_col, const SumGradPtrs& grad_ptrs) {
        const KernMatRowLayout& layout = bound_.kern_mat_row_layout;
        const bool is_col_w_der = layout.is_point_w_der(idx_point_col);
        const int idx_row_col = layout.idx_val_row(idx_point_col);
        // The rows of column idx_row_col + i_blk_col above its diagonal stay unwritten.
        for (int i_blk_col = 0; i_blk_col < layout.n_row_of_point(idx_point_col); ++i_blk_col)
            kmat_adjoint_.fill_col(idx_row_col + i_blk_col, adjoint_col_mat_.colptr(i_blk_col) + i_blk_col);

        for (int i_eval = 0; i_eval < bound_.n_eval_term(); ++i_eval) {
            const kernel::EvalTerm& eval_term = bound_.eval_term_vec[i_eval];
            prod_stationary_vec_(0) = term_vals_.diag_ntrain_nevalterm_mat(idx_point_col, i_eval);
            std::copy_n(
                    term_vals_.calc_below_diag_ptr(Buffer_mat_, i_eval, idx_point_col),
                    bound_.n_point() - 1 - idx_point_col,
                    prod_stationary_vec_.memptr() + 1);
            const kernel::SharedPoint shared_point = kernel::SharedPoint::make_train(idx_point_col);
            if (is_col_w_der) {
                pair_run_.set_pairs(eval_term, shared_point, idx_point_col, kernel::HrInputs::WithDerivatives);
                pair_run_.fill_ratios(eval_term, /*n_ratio=*/3);
                add_term_hp_grad_with_f_grad(eval_term, idx_point_col, grad_ptrs);
            } else {
                pair_run_.set_pairs(eval_term, shared_point, idx_point_col, kernel::HrInputs::None);
                pair_run_.fill_ratios(eval_term, /*n_ratio=*/1);
                add_term_hp_grad(eval_term, idx_point_col, grad_ptrs);
            }
        }
    }

   private:
    // What a factor's kernel takes for the term: the mirror on the factor's inputs, or null.
    static const double* calc_mirror_sign_ptr(const kernel::EvalTerm& eval_term, const kernel::BoundFactor& factor) {
        if (!eval_term.is_mirrored) return nullptr;
        return factor.mirror_sign_vec.memptr();
    }

    // The mirror's sign on the input of the factor's derivative i_entry.
    static double calc_der_mirror_sign(const kernel::BoundFactor& factor, const int i_entry) {
        return factor.mirror_sign_vec(factor.kern_mat_row_layout.idx_dim_of_der(i_entry));
    }

    // A column of values alone, every factor over the whole run.
    void add_term_hp_grad(const kernel::EvalTerm& eval_term, const int idx_point_col, const SumGradPtrs& grad_ptrs) {
        const int n_train = bound_.n_point();
        const int n_pair = n_train - idx_point_col;
        const double* GPFLASH_RESTRICT adjoint_ptr = adjoint_col_mat_.memptr();
        const double* GPFLASH_RESTRICT prod_stationary_ptr = prod_stationary_vec_.memptr();
        double* GPFLASH_RESTRICT A_ptr = A_vec_.memptr();

        std::copy_n(prod_stationary_ptr, n_pair, A_ptr);
        pair_run_.multiply_by_prod_inner(eval_term, /*idx_factor_skip=*/-1, A_ptr);
        add_diag_contraction(eval_term, adjoint_ptr[0], A_ptr[0], grad_ptrs);
        double term_contraction = 0.0;
        GPFLASH_OMP_SIMD_REDUCTION(+ : term_contraction)
        for (int i_pair = 1; i_pair < n_pair; ++i_pair) term_contraction += adjoint_ptr[i_pair] * A_ptr[i_pair];
        grad_ptrs.term_contraction_ptr[eval_term.idx_term] += eval_term.parity_sign * term_contraction;

        for (int i_factor = eval_term.idx_factor_begin; i_factor < eval_term.idx_factor_end; ++i_factor) {
            const kernel::BoundFactor& factor = bound_.factor_vec[i_factor];
            pair_run_.fill_weighted_common_rdot(eval_term, i_factor, prod_stationary_ptr, adjoint_ptr, A_ptr);

            double* d_hp_gamma_ptr = grad_ptrs.hp_gamma_ptr + factor.placed.idx_hp_gamma;
            double* d_hp_kern_extra_ptr = grad_ptrs.calc_factor_extra_ptr(factor.placed);
            const kernel::HpGradInputs& hp_grad_inputs = sum_hp_grad_inputs_[i_factor];
            // k_f(x, x) is constant for a stationary factor, whose sums start below the diagonal. A mirrored one's
            // varies.
            int idx_begin = idx_point_col;
            if (factor.is_stationary() && !eval_term.is_mirrored) ++idx_begin;
            factor.kern_fun().add_hp_grad_contribution(
                    hp_grad_inputs,
                    idx_point_col,
                    idx_begin,
                    n_train,
                    A_ptr + (idx_begin - idx_point_col),
                    calc_mirror_sign_ptr(eval_term, factor),
                    d_hp_gamma_ptr,
                    d_hp_kern_extra_ptr);
        }
    }

    // <Adjoint, K_t> of a value on the diagonal. The derivative in a weight does not change if every term's K_ii loses
    // the same constant, and with 1 the unit diagonals cancel without rounding.
    static void add_diag_contraction(
            const kernel::EvalTerm& eval_term,
            const double adjoint_diag,
            const double kern_diag_val,
            const SumGradPtrs& grad_ptrs) {
        double diag_shift = 1.0;
        if (eval_term.is_mirrored) diag_shift = 0.0;
        grad_ptrs.term_contraction_ptr[eval_term.idx_term] +=
                eval_term.parity_sign * adjoint_diag * (kern_diag_val - diag_shift);
    }

    // A column of a point with derivatives, one block at a time.
    GPFLASH_SIMD_CLONES void add_term_hp_grad_with_f_grad(
            const kernel::EvalTerm& eval_term, const int idx_point_col, const SumGradPtrs& grad_ptrs) {
        const KernMatRowLayout& layout = bound_.kern_mat_row_layout;
        int idx_row = 0;
        for (int i_pair = 0; i_pair < pair_run_.n_pair(); ++i_pair) {
            PairBlock pair_blk;
            pair_blk.idx_point_col = idx_point_col;
            pair_blk.i_pair = i_pair;
            pair_blk.idx_row = idx_row;
            pair_blk.n_row_blk = layout.n_row_of_point(pair_blk.idx_point_row());
            pair_blk.kern_val = prod_stationary_vec_(i_pair);
            // A pair so far apart that its value is 0 contributes nothing, and its curvature terms may overflow.
            if (pair_blk.kern_val != 0.0 && eval_term.n_factor() == 1)
                add_one_factor_block_hp_grad(eval_term, pair_blk, grad_ptrs);
            else if (pair_blk.kern_val != 0.0)
                add_block_hp_grad(eval_term, pair_blk, grad_ptrs);
            idx_row += pair_blk.n_row_blk;
        }
    }

    // add_block_hp_grad for a term of one factor. There k_rest is 1, so the effective adjoint block is the adjoint
    // itself on the inputs the factor reads, and the block needs nothing of the others.
    void add_one_factor_block_hp_grad(
            const kernel::EvalTerm& eval_term, const PairBlock& pair_blk, const SumGradPtrs& grad_ptrs) {
        const int i_factor = eval_term.idx_factor_begin;
        const kernel::BoundFactor& factor = bound_.factor_vec[i_factor];
        const kernel::FactorRun& run = pair_run_.factor_run(i_factor);
        const arma::uword* idx_der_ptr = factor.idx_der_vec.memptr();
        const int n_entry = factor.n_der();
        const int n_blk = n_entry + 1;
        const bool is_row_w_der = pair_blk.is_row_w_der();
        const bool is_diag_blk = pair_blk.is_diag_blk();
        double* GPFLASH_RESTRICT A_ptr = A_effective_vec_.memptr();

        // The adjoint of the block on the diagonal is its lower triangle.
        for (int i_col = 0; i_col < n_blk; ++i_col) {
            const arma::uword idx_col = i_col == 0 ? 0 : 1 + idx_der_ptr[i_col - 1];
            const double* GPFLASH_RESTRICT adjoint_ptr = adjoint_col_mat_.colptr(idx_col) + pair_blk.idx_row;
            double* GPFLASH_RESTRICT A_col_ptr = A_ptr + i_col * n_blk;
            A_col_ptr[0] = is_diag_blk && i_col > 0 ? 0.0 : adjoint_ptr[0];
            if (!is_row_w_der) continue;
            for (int i_entry = 0; i_entry < n_entry; ++i_entry) {
                const bool is_above_diag = is_diag_blk && 1 + i_entry < i_col;
                A_col_ptr[1 + i_entry] = is_above_diag ? 0.0 : adjoint_ptr[1 + idx_der_ptr[i_entry]];
            }
        }

        // The term against the adjoint, for its weight: a sum of one term has none.
        if (bound_.weight_share_vec.n_elem > 1) {
            const double* GPFLASH_RESTRICT hr_ptr = run.hr_ptr(pair_blk.i_pair);
            const double* GPFLASH_RESTRICT d_hr_d_r_ptr = run.d_hr_d_r_ptr(pair_blk.i_pair);
            const double ratio_rdot = run.ratio_rdot_vec(pair_blk.i_pair);
            const double ratio_rdot2 = run.ratio_rdot2_vec(pair_blk.i_pair);
            double term_contraction = 0.0;
            for (int i_col = 0; i_col < n_entry; ++i_col) {
                const double sign = eval_term.is_mirrored ? calc_der_mirror_sign(factor, i_col) : 1.0;
                const double* GPFLASH_RESTRICT A_col_ptr = A_ptr + (1 + i_col) * n_blk;
                double col_contraction = -ratio_rdot * A_col_ptr[0];
                if (is_row_w_der) {
                    double A_hr = 0.0;
                    GPFLASH_OMP_SIMD_REDUCTION(+ : A_hr)
                    for (int i_entry = 0; i_entry < n_entry; ++i_entry)
                        A_hr += A_col_ptr[1 + i_entry] * hr_ptr[i_entry];
                    col_contraction -= ratio_rdot2 * A_hr;
                    term_contraction += ratio_rdot * A_ptr[1 + i_col] * hr_ptr[i_col]
                            - sign * ratio_rdot * A_col_ptr[1 + i_col] * d_hr_d_r_ptr[i_col];
                }
                term_contraction += sign * col_contraction * hr_ptr[i_col];
            }
            // The value on the diagonal is add_diag_contraction's.
            if (is_diag_blk)
                add_diag_contraction(eval_term, A_ptr[0], pair_blk.kern_val, grad_ptrs);
            else
                term_contraction += A_ptr[0];
            grad_ptrs.term_contraction_ptr[eval_term.idx_term] +=
                    eval_term.parity_sign * pair_blk.kern_val * term_contraction;
        }

        const double scaled_kern_val = eval_term.scale * pair_blk.kern_val;
        factor.kern_fun().add_hp_grad_contribution_with_f_grad(
                sum_hp_grad_inputs_[i_factor],
                pair_blk.idx_point_row(),
                pair_blk.idx_point_col,
                A_ptr,
                scaled_kern_val * run.ratio_rdot_vec(pair_blk.i_pair),
                scaled_kern_val * run.ratio_rdot2_vec(pair_blk.i_pair),
                scaled_kern_val * run.ratio_rdot3_vec(pair_blk.i_pair),
                calc_mirror_sign_ptr(eval_term, factor),
                contraction_scratch_vec_.memptr(),
                grad_ptrs.hp_gamma_ptr + factor.placed.idx_hp_gamma,
                grad_ptrs.calc_factor_extra_ptr(factor.placed));
    }

    void add_block_hp_grad(const kernel::EvalTerm& eval_term, const PairBlock& pair_blk, const SumGradPtrs& grad_ptrs) {
        const int n_der = bound_.kern_mat_row_layout.n_der;
        const bool is_row_w_der = pair_blk.is_row_w_der();
        fill_adjoint_blk(eval_term, pair_blk);

        // d_vec, A_sym, and of every factor h: g_h = a_h hr_h, A_sym hr_h, d_vec . g_h, and its share of
        // <A_grad_grad, H> beside g g^T, (b_h - a_h^2) hr_h^T A_grad_grad hr_h + a_h diag(A_grad_grad) . d_hr_h.
        for (int i_der = 0; i_der < n_der; ++i_der) d_vec_(i_der) = -A_blk_mat_(0, 1 + i_der);
        if (is_row_w_der) {
            for (int i_der = 0; i_der < n_der; ++i_der) d_vec_(i_der) += A_blk_mat_(1 + i_der, 0);
            for (int i_col = 0; i_col < n_der; ++i_col)
                for (int i_der = 0; i_der < n_der; ++i_der)
                    A_sym_mat_(i_der, i_col) = A_blk_mat_(1 + i_der, 1 + i_col) + A_blk_mat_(1 + i_col, 1 + i_der);
        }
        const int n_factor = eval_term.n_factor();
        for (int i_local = 0; i_local < n_factor; ++i_local) fill_factor_terms(eval_term, i_local, pair_blk);

        // The whole term against the adjoint, for its weight. The value on the diagonal is add_diag_contraction's.
        double term_contraction = calc_rest_contraction(n_factor, /*i_local_skip=*/-1, is_row_w_der);
        if (pair_blk.is_diag_blk())
            add_diag_contraction(eval_term, A_blk_mat_(0, 0), pair_blk.kern_val, grad_ptrs);
        else
            term_contraction += A_blk_mat_(0, 0);
        grad_ptrs.term_contraction_ptr[eval_term.idx_term] +=
                eval_term.parity_sign * pair_blk.kern_val * term_contraction;

        for (int i_local = 0; i_local < n_factor; ++i_local) {
            const int i_factor = eval_term.idx_factor_begin + i_local;
            const kernel::BoundFactor& factor = bound_.factor_vec[i_factor];
            const kernel::FactorRun& run = pair_run_.factor_run(i_factor);
            fill_effective_adjoint_blk(eval_term, i_local, is_row_w_der);

            const double scaled_kern_val = eval_term.scale * pair_blk.kern_val;
            const double kern_common_rdot = scaled_kern_val * run.ratio_rdot_vec(pair_blk.i_pair);
            const double kern_common_rdot2 = scaled_kern_val * run.ratio_rdot2_vec(pair_blk.i_pair);
            const double kern_common_rdot3 = scaled_kern_val * run.ratio_rdot3_vec(pair_blk.i_pair);
            double* d_hp_gamma_ptr = grad_ptrs.hp_gamma_ptr + factor.placed.idx_hp_gamma;
            double* d_hp_kern_extra_ptr = grad_ptrs.calc_factor_extra_ptr(factor.placed);
            factor.kern_fun().add_hp_grad_contribution_with_f_grad(
                    sum_hp_grad_inputs_[i_factor],
                    pair_blk.idx_point_row(),
                    pair_blk.idx_point_col,
                    A_effective_vec_.memptr(),
                    kern_common_rdot,
                    kern_common_rdot2,
                    kern_common_rdot3,
                    calc_mirror_sign_ptr(eval_term, factor),
                    contraction_scratch_vec_.memptr(),
                    d_hp_gamma_ptr,
                    d_hp_kern_extra_ptr);
        }
    }

    // A, its derivative columns times S. The adjoint of the block on the diagonal is its lower triangle.
    void fill_adjoint_blk(const kernel::EvalTerm& eval_term, const PairBlock& pair_blk) {
        const int n_col_blk = static_cast<int>(A_blk_mat_.n_cols);
        for (int i_col = 0; i_col < n_col_blk; ++i_col) {
            double sign = 1.0;
            if (eval_term.is_mirrored && i_col > 0)
                sign = bound_.mirror_sign_vec(bound_.kern_mat_row_layout.idx_dim_of_der(i_col - 1));
            const double* adjoint_ptr = adjoint_col_mat_.colptr(i_col) + pair_blk.idx_row;
            for (int i_row = 0; i_row < pair_blk.n_row_blk; ++i_row) {
                const bool is_above_diag = pair_blk.is_diag_blk() && i_row < i_col;
                A_blk_mat_(i_row, i_col) = is_above_diag ? 0.0 : sign * adjoint_ptr[i_row];
            }
        }
    }

    void fill_factor_terms(const kernel::EvalTerm& eval_term, const int i_local, const PairBlock& pair_blk) {
        const int i_factor = eval_term.idx_factor_begin + i_local;
        const kernel::FactorRun& run = pair_run_.factor_run(i_factor);
        const arma::uword* idx_der_ptr = pair_run_.factor(i_factor).idx_der_vec.memptr();
        const double* hr_ptr = run.hr_ptr(pair_blk.i_pair);
        const double* d_hr_d_r_ptr = run.d_hr_d_r_ptr(pair_blk.i_pair);
        const double ratio_rdot = run.ratio_rdot_vec(pair_blk.i_pair);

        double* g_ptr = g_nder_nfactormax_mat_.colptr(i_local);
        double* A_sym_hr_ptr = A_sym_hr_nder_nfactormax_mat_.colptr(i_local);
        std::fill_n(g_ptr, g_nder_nfactormax_mat_.n_rows, 0.0);
        std::fill_n(A_sym_hr_ptr, A_sym_hr_nder_nfactormax_mat_.n_rows, 0.0);
        double d_vec_dot_g = 0.0;
        for (int i_entry = 0; i_entry < run.n_dim_hr; ++i_entry) {
            const arma::uword idx_der = idx_der_ptr[i_entry];
            g_ptr[idx_der] = ratio_rdot * hr_ptr[i_entry];
            d_vec_dot_g += d_vec_(idx_der) * g_ptr[idx_der];
        }
        d_vec_dot_g_vec_(i_local) = d_vec_dot_g;
        curvature_vec_(i_local) = 0.0;
        if (!pair_blk.is_row_w_der()) return;

        double hr_A_sym_hr = 0.0, diag_A_d_hr = 0.0;
        for (int i_entry = 0; i_entry < run.n_dim_hr; ++i_entry) {
            const double* GPFLASH_RESTRICT A_sym_col_ptr = A_sym_mat_.colptr(idx_der_ptr[i_entry]);
            for (arma::uword i_dim = 0; i_dim < A_sym_mat_.n_rows; ++i_dim)
                A_sym_hr_ptr[i_dim] += hr_ptr[i_entry] * A_sym_col_ptr[i_dim];
        }
        for (int i_entry = 0; i_entry < run.n_dim_hr; ++i_entry) {
            const arma::uword idx_der = idx_der_ptr[i_entry];
            hr_A_sym_hr += hr_ptr[i_entry] * A_sym_hr_ptr[idx_der];
            diag_A_d_hr += A_blk_mat_(1 + idx_der, 1 + idx_der) * d_hr_d_r_ptr[i_entry];
        }
        curvature_vec_(i_local) =
                0.5 * run.calc_ratio_curvature(pair_blk.i_pair) * hr_A_sym_hr + ratio_rdot * diag_A_d_hr;
        // From here on it is A_sym g_h.
        for (arma::uword i_dim = 0; i_dim < A_sym_mat_.n_rows; ++i_dim) A_sym_hr_ptr[i_dim] *= ratio_rdot;
    }

    // d_vec . g - <A_grad_grad, H> of the product of every factor but i_local_skip.
    double calc_rest_contraction(const int n_factor, const int i_local_skip, const bool is_row_w_der) const {
        double contraction = 0.0;
        for (int i_local = 0; i_local < n_factor; ++i_local) {
            if (i_local == i_local_skip) continue;
            contraction += d_vec_dot_g_vec_(i_local) - curvature_vec_(i_local);
            if (!is_row_w_der) continue;
            for (int i_other = 0; i_other < n_factor; ++i_other) {
                if (i_other == i_local_skip) continue;
                double g_A_sym_g = 0.0;
                for (arma::uword i_dim = 0; i_dim < g_nder_nfactormax_mat_.n_rows; ++i_dim)
                    g_A_sym_g += g_nder_nfactormax_mat_(i_dim, i_other) * A_sym_hr_nder_nfactormax_mat_(i_dim, i_local);
                contraction -= 0.5 * g_A_sym_g;
            }
        }
        return contraction;
    }

    // The effective adjoint block of the header without its k_rest, on the inputs of the factor, with the derivative
    // columns times S again: the kernel's method takes the adjoint of the mirrored block itself.
    void fill_effective_adjoint_blk(const kernel::EvalTerm& eval_term, const int i_local, const bool is_row_w_der) {
        const kernel::BoundFactor& factor = bound_.factor_vec[eval_term.idx_factor_begin + i_local];
        const arma::uword* idx_der_ptr = factor.idx_der_vec.memptr();
        const int n_entry = factor.n_der();
        const int n_blk = n_entry + 1;
        double* A_ptr = A_effective_vec_.memptr();

        const int n_factor = eval_term.n_factor();
        A_ptr[0] = A_blk_mat_(0, 0) + calc_rest_contraction(n_factor, i_local, is_row_w_der);
        for (int i_entry = 0; i_entry < n_entry; ++i_entry) {
            const arma::uword idx_der = idx_der_ptr[i_entry];
            double sign = 1.0;
            if (eval_term.is_mirrored) sign = calc_der_mirror_sign(factor, i_entry);
            double* A_der_col_ptr = A_ptr + (1 + i_entry) * n_blk;
            if (!is_row_w_der) {
                // The point of the row has its value alone, so d_vec is all in the value row.
                A_der_col_ptr[0] = -sign * d_vec_(idx_der);
                continue;
            }
            double A_grad_val = d_vec_(idx_der);
            for (int i_other = 0; i_other < n_factor; ++i_other)
                if (i_other != i_local) A_grad_val -= A_sym_hr_nder_nfactormax_mat_(idx_der, i_other);
            A_ptr[1 + i_entry] = A_grad_val;
            A_der_col_ptr[0] = 0.0;
            for (int i_row = 0; i_row < n_entry; ++i_row)
                A_der_col_ptr[1 + i_row] = sign * A_blk_mat_(1 + idx_der_ptr[i_row], 1 + idx_der);
        }
    }

    const kernel::BoundSumOfProducts& bound_;
    const SumHpGradInputs& sum_hp_grad_inputs_;
    const KmatAdjoint& kmat_adjoint_;
    const SumTermValues& term_vals_;
    const arma::mat& Buffer_mat_;
    kernel::PairRun pair_run_;

    arma::mat adjoint_col_mat_;  // the adjoint's columns of the point, from its value row down
    arma::vec prod_stationary_vec_;
    arma::vec A_vec_;

    // One block's.
    arma::mat A_blk_mat_, A_sym_mat_;
    arma::vec A_effective_vec_;
    arma::vec d_vec_;
    arma::mat g_nder_nfactormax_mat_;         // (n_der, n_factor) a_h hr_h
    arma::mat A_sym_hr_nder_nfactormax_mat_;  // (n_der, n_factor) A_sym a_h hr_h
    arma::vec d_vec_dot_g_vec_, curvature_vec_;
    arma::vec contraction_scratch_vec_;
};

// The derivatives in every kernel hyperparameter, without sigma_k^2. Buffer_mat holds Sigma^-1 in its lower triangle,
// which kmat_adjoint reads, and in its strict upper one the first term's values of term_vals.
inline KernHpGrad calc_sum_kern_hp_grad(
        const kernel::BoundSumOfProducts& bound,
        const SumHpGradInputs& sum_hp_grad_inputs,
        const KmatAdjoint& kmat_adjoint,
        const SumTermValues& term_vals,
        const arma::mat& Buffer_mat) {
    const KernMatRowLayout& layout = bound.kern_mat_row_layout;
    const int n_train = layout.n_train;
    int n_hp_gamma = 0, n_hp_kern_extra = 0;
    for (const kernel::BoundFactor& factor : bound.factor_vec) {
        n_hp_gamma += factor.placed.n_dim();
        n_hp_kern_extra += factor.placed.n_hp_kern_extra;
    }
    const int n_term = static_cast<int>(bound.weight_share_vec.n_elem);

    const kernel::HrInputs hr_inputs_max = kernel::calc_kmat_hr_inputs(layout.has_f_grad());
    const int col_chunk = layout.has_f_grad() ? PERF_OMP_POINT_COL_CHUNK : PERF_OMP_COL_CHUNK;
    const int n_thread = (layout.n_row() >= PERF_OMP_MIN_N_POINT) ? GPFLASH_OMP_MAX_THREADS() : 1;
    std::vector<SumGradSweep> sweep_vec(
            n_thread, SumGradSweep(bound, sum_hp_grad_inputs, kmat_adjoint, term_vals, Buffer_mat, hr_inputs_max));

    // Each chunk of columns sums into a column of its own, added in order after the sweep, so the gradient is the same
    // at any thread count. Each is padded so that no two threads write one cache line.
    const int n_col_chunk = (n_train + col_chunk - 1) / col_chunk;
    const int n_grad = n_hp_gamma + n_hp_kern_extra + n_term;
    arma::mat grad_ngradstride_ncolchunk_mat(calc_n_elem_unshared(n_grad), n_col_chunk, arma::fill::zeros);

#pragma omp parallel for schedule(dynamic, 1) if (layout.n_row() >= PERF_OMP_MIN_N_POINT) num_threads(n_thread)
    for (int i_col_chunk = 0; i_col_chunk < n_col_chunk; ++i_col_chunk) {
        double* grad_ptr = grad_ngradstride_ncolchunk_mat.colptr(i_col_chunk);
        const SumGradPtrs grad_ptrs{grad_ptr, grad_ptr + n_hp_gamma, grad_ptr + n_hp_gamma + n_hp_kern_extra};
        const int i_col_end = std::min(n_train, (i_col_chunk + 1) * col_chunk);
        for (int i_col = i_col_chunk * col_chunk; i_col < i_col_end; ++i_col)
            sweep_vec[GPFLASH_OMP_THREAD_NUM()].add_point_col_hp_grad(i_col, grad_ptrs);
    }
    const arma::vec grad_vec = arma::sum(grad_ngradstride_ncolchunk_mat, 1);

    KernHpGrad kern_hp_grad;
    kern_hp_grad.d_mll_d_hp_gamma_vec = grad_vec.head(n_hp_gamma);
    if (n_hp_kern_extra > 0)
        kern_hp_grad.d_mll_d_hp_kern_extra_vec = grad_vec.subvec(n_hp_gamma, n_hp_gamma + n_hp_kern_extra - 1);
    // K = sum_t w_t K_t / sum(w), so d(K)/d(w_t) = (K_t - K) / sum(w).
    if (n_term > 1) {
        const arma::vec term_contraction_vec = grad_vec.subvec(n_grad - n_term, n_grad - 1);
        const double kern_contraction = arma::dot(bound.weight_share_vec, term_contraction_vec);
        kern_hp_grad.d_mll_d_hp_kern_weight_vec =
                (term_contraction_vec.tail(n_term - 1) - kern_contraction) / bound.weight_sum;
    }
    return kern_hp_grad;
}

}  // namespace detail
}  // namespace gpflash
