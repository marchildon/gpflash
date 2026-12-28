/**
 * KernelSumOfProducts.hpp -- a sum of products of the registered kernels, each on its own inputs (KernelSpec.hpp).
 *
 * This class holds the structure alone: which kernels, on which inputs, and where each one's entries sit in the
 * hyperparameter vectors and in the scaled points. All three hold the factors one after the other, in the order of
 * the terms:
 *
 *     hp_gamma_vec        one inverse length scale per input of each factor, so an input read by two factors has two
 *     hp_kern_extra_vec   the extras of each factor that has any
 *     ydot                the scaled point of each factor, in that factor's own space
 *
 * KernelBase's evaluation methods throw here, since they take one scalar per pair of points and a sum has one per
 * factor. The code that evaluates a model checks KernelBase::sum_of_products first.
 */
#pragma once

#include <algorithm>  // std::equal, std::is_permutation, std::max
#include <armadillo>
#include <cmath>  // std::pow
#include <string>
#include <vector>

#include "gpflash/core/Errors.hpp"             // ErrorInvalidInput, ErrorNotImplemented
#include "gpflash/inputs/KernelSpec.hpp"       // KernelSpec, check_kern_factor_vec
#include "gpflash/kernels/KernelBase.hpp"      // KernelBase
#include "gpflash/kernels/KernelDispatch.hpp"  // kernel_by_id, to_kernel_name

namespace gpflash {
namespace kernel {

// One factor, and where its entries sit in the stacked vectors.
struct PlacedKernelFactor {
    const KernelBase* kern_fun_ptr = nullptr;  // the registered instance, which outlives every model
    int idx_term = 0;                          // the term it belongs to
    arma::uvec idx_dim_vec;                    // the inputs it reads, never empty here

    int idx_hp_gamma = 0;  // its first entry of hp_gamma_vec, with n_dim() of them
    int idx_hp_kern_extra = 0;
    int n_hp_kern_extra = 0;
    int idx_feature = 0;  // its first entry of ydot
    int n_feature = 0;

    const KernelBase& kern_fun() const { return *kern_fun_ptr; }
    int n_dim() const { return static_cast<int>(idx_dim_vec.n_elem); }

    // The factor's own entries of the stacked vectors.
    arma::vec select_hp_gamma_vec(const arma::vec& hp_gamma_vec) const {
        return select_entries_vec(hp_gamma_vec, idx_hp_gamma, n_dim());
    }
    arma::vec select_hp_kern_extra_vec(const arma::vec& hp_kern_extra_vec) const {
        return select_entries_vec(hp_kern_extra_vec, idx_hp_kern_extra, n_hp_kern_extra);
    }

   private:
    // subvec refuses a range of no entries.
    static arma::vec select_entries_vec(const arma::vec& vec, const int idx_first, const int n_elem) {
        if (n_elem == 0) return arma::vec{};
        return vec.subvec(idx_first, idx_first + n_elem - 1);
    }
};

class KernelSumOfProducts final : public KernelBase {
   public:
    KernelSumOfProducts(const KernelSpec& kernel_spec, const int n_dim)
            : n_dim_(n_dim), n_term_(kernel_spec.n_term()), kernel_spec_(kernel_spec) {
        detail::check_kern_factor_vec(kernel_spec.kern_factor_vec(), n_dim, "KernelSumOfProducts");

        kernel_name_ = to_kernel_name(kernel_spec);
        for (const KernelFactor& kern_factor : kernel_spec.kern_factor_vec()) add_factor(kern_factor);
    }

    const KernelSumOfProducts* sum_of_products() const override { return this; }

    // ── The structure ─────────────────────────────────────────────────────────
    const KernelSpec& kernel_spec() const { return kernel_spec_; }
    int n_dim() const { return n_dim_; }
    int n_term() const { return n_term_; }
    const std::vector<PlacedKernelFactor>& placed_factor_vec() const { return placed_factor_vec_; }

    // The length of a scaled point.
    int n_feature() const { return n_feature_; }

    // ── What the kernel declares ──────────────────────────────────────────────
    const char* kernel_name() const override { return kernel_name_.c_str(); }
    KernelId kernel_id() const override {
        throw ErrorInvalidInput(
                "gpflash::kernel: " + kernel_name_ + " is a sum of products of kernels, so no one KernelId names it.");
    }

    int n_hp_gamma(int /*n_dim*/) const override { return static_cast<int>(idx_dim_of_hp_gamma_vec_.n_elem); }
    arma::uvec calc_idx_dim_of_hp_gamma_vec(int /*n_dim*/) const override { return idx_dim_of_hp_gamma_vec_; }
    int n_hp_kern_extra(int /*n_dim*/) const override { return n_hp_kern_extra_; }
    int n_hp_kern_weight() const override { return n_term_ - 1; }

    // A property of the sum holds where every factor has it.
    bool is_kern_diag_unity() const override { return is_true_of_every_factor(&KernelBase::is_kern_diag_unity); }
    bool is_stationary() const override { return is_true_of_every_factor(&KernelBase::is_stationary); }
    bool is_symmetrizable() const override { return is_true_of_every_factor(&KernelBase::is_symmetrizable); }
    bool is_f_grad_capable() const override { return is_true_of_every_factor(&KernelBase::is_f_grad_capable); }

    int calc_n_feature(int /*n_dim*/) const override { return n_feature_; }

    // Each factor's own seeding on the inputs it reads. The copies of a repeated term or factor start apart, since
    // equal ones would have equal gradients and stay equal.
    OptzSeeding calc_optz_seeding(const arma::mat& X_ndim_ntrain_mat) const override {
        constexpr double REPEAT_START_FACTOR = 3.0;

        OptzSeeding sum_seeding;
        sum_seeding.hp_gamma_start_vec.zeros(idx_dim_of_hp_gamma_vec_.n_elem);
        sum_seeding.hp_gamma_start_factor_vec.ones(idx_dim_of_hp_gamma_vec_.n_elem);
        sum_seeding.hp_gamma_sample_lb_vec.zeros(idx_dim_of_hp_gamma_vec_.n_elem);
        sum_seeding.hp_gamma_sample_ub_vec.zeros(idx_dim_of_hp_gamma_vec_.n_elem);
        // One band covers all the extras, so it is used only where every factor with extras asks for one, at the
        // widest.
        bool has_band_for_every_extra = true;
        for (std::size_t i_factor = 0; i_factor < placed_factor_vec_.size(); ++i_factor) {
            const PlacedKernelFactor& factor = placed_factor_vec_[i_factor];
            const arma::span gamma_span(factor.idx_hp_gamma, factor.idx_hp_gamma + factor.n_dim() - 1);
            const OptzSeeding seeding = factor.kern_fun().calc_optz_seeding(X_ndim_ntrain_mat.rows(factor.idx_dim_vec));
            if (!seeding.hp_gamma_start_vec.is_empty())
                sum_seeding.hp_gamma_start_vec(gamma_span) = seeding.hp_gamma_start_vec;
            if (!seeding.hp_gamma_sample_lb_vec.is_empty()) {
                sum_seeding.hp_gamma_sample_lb_vec(gamma_span) = seeding.hp_gamma_sample_lb_vec;
                sum_seeding.hp_gamma_sample_ub_vec(gamma_span) = seeding.hp_gamma_sample_ub_vec;
            }
            sum_seeding.hp_gamma_start_factor_vec(gamma_span)
                    .fill(std::pow(REPEAT_START_FACTOR, calc_n_earlier_copy(i_factor)));

            if (factor.n_hp_kern_extra == 0) continue;
            if (seeding.hp_kern_extra_sample_factor == 0.0) has_band_for_every_extra = false;
            sum_seeding.hp_kern_extra_sample_factor =
                    std::max(sum_seeding.hp_kern_extra_sample_factor, seeding.hp_kern_extra_sample_factor);
        }
        if (!has_band_for_every_extra) sum_seeding.hp_kern_extra_sample_factor = 0.0;

        return sum_seeding;
    }

    // ── The scaled points ─────────────────────────────────────────────────────
    arma::mat calc_scaled_feature_points_mat(
            const arma::mat& X_ndim_npoint_mat,
            const arma::vec& x_center_vec,
            const arma::vec& hp_gamma_vec,
            const arma::vec& hp_kern_extra_vec) const override {
        arma::mat Ydot_nfeature_npoint_mat(n_feature_, X_ndim_npoint_mat.n_cols, arma::fill::none);
        for (const PlacedKernelFactor& factor : placed_factor_vec_) {
            const arma::mat X_factor_ndim_npoint_mat = X_ndim_npoint_mat.rows(factor.idx_dim_vec);
            Ydot_nfeature_npoint_mat.rows(factor.idx_feature, factor.idx_feature + factor.n_feature - 1) =
                    factor.kern_fun().calc_scaled_feature_points_mat(
                            X_factor_ndim_npoint_mat,
                            x_center_vec.elem(factor.idx_dim_vec),
                            factor.select_hp_gamma_vec(hp_gamma_vec),
                            factor.select_hp_kern_extra_vec(hp_kern_extra_vec));
        }
        return Ydot_nfeature_npoint_mat;
    }

    arma::vec calc_scaled_feature_point_vec(
            const arma::vec& x_ndim_vec,
            const arma::vec& x_center_vec,
            const arma::vec& hp_gamma_vec,
            const arma::vec& hp_kern_extra_vec) const override {
        return calc_scaled_feature_points_mat(x_ndim_vec, x_center_vec, hp_gamma_vec, hp_kern_extra_vec);
    }

    arma::vec calc_feature_mirror_sign_vec(const arma::vec& mirror_sign_vec) const override {
        arma::vec feature_mirror_sign_vec(n_feature_, arma::fill::none);
        for (const PlacedKernelFactor& factor : placed_factor_vec_)
            feature_mirror_sign_vec.subvec(factor.idx_feature, factor.idx_feature + factor.n_feature - 1) =
                    factor.kern_fun().calc_feature_mirror_sign_vec(mirror_sign_vec.elem(factor.idx_dim_vec));
        return feature_mirror_sign_vec;
    }

    // ── The evaluation methods of one kernel, which do not apply ──────────────
    void calc_kern_input_inplace(double*, int, const double*, double) const override { throw_not_one_kernel(); }
    void calc_kern_val_inplace(double*, std::ptrdiff_t, const double*) const override { throw_not_one_kernel(); }
    void calc_kern_val_and_common_rdot_inplace(double*, std::ptrdiff_t, const double*, double*) const override {
        throw_not_one_kernel();
    }
    double calc_kern_diag_val(double, const double*) const override { throw_not_one_kernel(); }
    arma::vec calc_kern_diag_val_vec(const arma::vec&, const double*) const override { throw_not_one_kernel(); }
    void add_hp_grad_contribution(
            const HpGradInputs&, int, int, int, const double*, const double*, double*, double*) const override {
        throw_not_one_kernel();
    }
    void fill_q_Hr_prod(const double*, const arma::vec&, double, const double*, double*) const override {
        throw_not_one_kernel();
    }

   private:
    void add_factor(const KernelFactor& kern_factor) {
        PlacedKernelFactor factor;
        factor.kern_fun_ptr = &kernel_by_id(kern_factor.kernel_id);
        factor.idx_term = kern_factor.idx_term;
        if (kern_factor.idx_dim_vec.is_empty())
            factor.idx_dim_vec = arma::regspace<arma::uvec>(0, n_dim_ - 1);
        else
            factor.idx_dim_vec = kern_factor.idx_dim_vec;

        factor.idx_hp_gamma = static_cast<int>(idx_dim_of_hp_gamma_vec_.n_elem);
        factor.idx_hp_kern_extra = n_hp_kern_extra_;
        factor.n_hp_kern_extra = factor.kern_fun().n_hp_kern_extra(factor.n_dim());
        factor.idx_feature = n_feature_;
        factor.n_feature = factor.kern_fun().calc_n_feature(factor.n_dim());

        idx_dim_of_hp_gamma_vec_ = arma::join_cols(idx_dim_of_hp_gamma_vec_, factor.idx_dim_vec);
        n_hp_kern_extra_ += factor.n_hp_kern_extra;
        n_feature_ += factor.n_feature;

        placed_factor_vec_.push_back(factor);
    }

    // The factors of term idx_term, in order.
    std::vector<const PlacedKernelFactor*> select_term_factors(const int idx_term) const {
        std::vector<const PlacedKernelFactor*> term_factor_vec;
        for (const PlacedKernelFactor& factor : placed_factor_vec_)
            if (factor.idx_term == idx_term) term_factor_vec.push_back(&factor);
        return term_factor_vec;
    }

    // Whether two factors are the same kernel on the same inputs, so only their hyperparameters differ.
    static bool is_same_factor(const PlacedKernelFactor& factor_a, const PlacedKernelFactor& factor_b) {
        return factor_a.kern_fun_ptr == factor_b.kern_fun_ptr && factor_a.n_dim() == factor_b.n_dim()
                && std::equal(factor_a.idx_dim_vec.begin(), factor_a.idx_dim_vec.end(), factor_b.idx_dim_vec.begin());
    }

    // The earlier terms equal to this factor's, plus the earlier factors of its term equal to it. Terms are equal when
    // they have the same factors, in any order.
    int calc_n_earlier_copy(const std::size_t i_factor) const {
        const PlacedKernelFactor& factor = placed_factor_vec_[i_factor];
        const std::vector<const PlacedKernelFactor*> own_factor_vec = select_term_factors(factor.idx_term);

        int n_copy = 0;
        for (int i_term = 0; i_term < factor.idx_term; ++i_term) {
            const std::vector<const PlacedKernelFactor*> term_factor_vec = select_term_factors(i_term);
            if (term_factor_vec.size() == own_factor_vec.size()
                && std::is_permutation(
                        term_factor_vec.begin(),
                        term_factor_vec.end(),
                        own_factor_vec.begin(),
                        [](const PlacedKernelFactor* a, const PlacedKernelFactor* b) {
                            return is_same_factor(*a, *b);
                        }))
                ++n_copy;
        }
        for (std::size_t i_other = 0; i_other < i_factor; ++i_other) {
            const PlacedKernelFactor& other_factor = placed_factor_vec_[i_other];
            if (other_factor.idx_term == factor.idx_term && is_same_factor(other_factor, factor)) ++n_copy;
        }
        return n_copy;
    }

    bool is_true_of_every_factor(bool (KernelBase::*has_property)() const) const {
        for (const PlacedKernelFactor& factor : placed_factor_vec_)
            if (!(factor.kern_fun().*has_property)()) return false;
        return true;
    }

    [[noreturn]] void throw_not_one_kernel() const {
        throw ErrorNotImplemented(
                "gpflash::kernel: " + kernel_name_
                + " is a sum of products of kernels, which is not evaluated through the methods of one kernel "
                  "(KernelBase::sum_of_products).");
    }

    int n_dim_;
    int n_term_;
    std::vector<PlacedKernelFactor> placed_factor_vec_;
    arma::uvec idx_dim_of_hp_gamma_vec_;
    int n_hp_kern_extra_ = 0;
    int n_feature_ = 0;
    KernelSpec kernel_spec_;
    std::string kernel_name_;
};

}  // namespace kernel
}  // namespace gpflash
