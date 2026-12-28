/**
 * BoundSumOfProducts.hpp -- a sum of products of kernels with its hyperparameters, the points it is evaluated on and
 * its mirror, which is what every evaluation of one reads.
 *
 * A symmetry model adds parity_sign k(x, S y) to k(x, y). Each term then appears twice among the evaluated terms: once
 * as it is, and once with its second point mirrored and parity_sign in its scale. Nothing past that list treats a
 * symmetry model differently.
 *
 *     k_model(x, y) = sum_e scale_e prod_f k_f(x, y or S y),   scale_e = w_t / sum(w), times parity_sign if mirrored
 */
#pragma once

#include <armadillo>
#include <vector>

#include "gpflash/inputs/HpVal.hpp"             // HpVal, calc_hp_kern_extra_ptr
#include "gpflash/inputs/KernMatRowLayout.hpp"  // KernMatRowLayout
#include "gpflash/inputs/SymmetrySpec.hpp"      // SymmetrySpec
#include "gpflash/kernels/sum_of_products/KernelSumOfProducts.hpp"

namespace gpflash {
namespace kernel {

// One factor with its own hyperparameters, points and mirror.
struct BoundFactor {
    PlacedKernelFactor placed;
    arma::vec hp_gamma_vec;
    arma::vec hp_kern_extra_vec;
    arma::mat Ydot_npoint_nfeature_mat;  // its scaled points, one per row
    arma::vec mirror_sign_vec;           // the mirror's signs on its inputs, empty without symmetry
    arma::vec feature_mirror_sign_vec;   // and on the entries of its scaled points
    // The rows that the points would have in a model of this factor alone, on its own inputs. A row's derivative
    // i_entry is the sum's idx_der_vec(i_entry), which ascends.
    KernMatRowLayout kern_mat_row_layout;
    arma::uvec idx_der_vec;
    bool has_identity_der_order = false;  // whether idx_der_vec is 0, 1, 2, ..., so that it needs no index

    int n_der() const { return kern_mat_row_layout.n_der; }
    const KernelBase& kern_fun() const { return placed.kern_fun(); }
    bool is_stationary() const { return kern_fun().is_stationary(); }
    const double* hp_kern_extra_ptr() const { return gpflash::detail::calc_hp_kern_extra_ptr(hp_kern_extra_vec); }
};

// A term as it is evaluated: its factors are the entries [idx_factor_begin, idx_factor_end) of factor_vec.
struct EvalTerm {
    int idx_term = 0;
    double parity_sign = 1.0;  // 1 unless mirrored
    double scale = 0.0;
    bool is_mirrored = false;
    int idx_factor_begin = 0;
    int idx_factor_end = 0;

    int n_factor() const { return idx_factor_end - idx_factor_begin; }
};

struct BoundSumOfProducts {
    KernMatRowLayout kern_mat_row_layout;
    std::vector<BoundFactor> factor_vec;
    std::vector<EvalTerm> eval_term_vec;  // the terms, then their mirrored forms in a symmetry model
    arma::vec weight_share_vec;           // (n_term) w_t / sum(w)
    double weight_sum = 1.0;
    arma::vec mirror_sign_vec;  // (n_dim), empty without symmetry

    int n_eval_term() const { return static_cast<int>(eval_term_vec.size()); }
    int n_feature() const { return factor_vec.back().placed.idx_feature + factor_vec.back().placed.n_feature; }
    int n_point() const { return static_cast<int>(factor_vec.front().Ydot_npoint_nfeature_mat.n_rows); }
};

// Fills the factor's fields that say which of the sum's derivatives are in its inputs.
inline void fill_factor_der_fields(const KernMatRowLayout& kern_mat_row_layout, BoundFactor& factor) {
    const arma::uvec& idx_dim_vec = factor.placed.idx_dim_vec;
    arma::uvec idx_entry_vec(idx_dim_vec.n_elem);  // the factor's input that each of its derivatives is in
    factor.idx_der_vec.set_size(idx_dim_vec.n_elem);
    arma::uword n_der = 0;
    for (int i_der = 0; i_der < kern_mat_row_layout.n_der; ++i_der) {
        const arma::uword idx_dim = static_cast<arma::uword>(kern_mat_row_layout.idx_dim_of_der(i_der));
        const arma::uvec idx_found_vec = arma::find(idx_dim_vec == idx_dim, 1);
        if (idx_found_vec.is_empty()) continue;
        idx_entry_vec(n_der) = idx_found_vec(0);
        factor.idx_der_vec(n_der++) = static_cast<arma::uword>(i_der);
    }
    idx_entry_vec.resize(n_der);
    factor.idx_der_vec.resize(n_der);
    factor.has_identity_der_order = gpflash::detail::is_identity_order(factor.idx_der_vec);
    factor.kern_mat_row_layout = gpflash::detail::make_kern_mat_row_layout(
            kern_mat_row_layout.n_train,
            factor.placed.n_dim(),
            kern_mat_row_layout.n_train_w_der,
            static_cast<int>(n_der));
    factor.kern_mat_row_layout.der_inputs_ptr =
            gpflash::detail::make_der_inputs_ptr(factor.placed.n_dim(), idx_entry_vec);
}

// Ydot_nfeature_npoint_mat is KernelSumOfProducts::calc_scaled_feature_points_mat's, at the same hyperparameters.
inline BoundSumOfProducts bind_sum_of_products(
        const KernelSumOfProducts& kern_sum,
        const arma::mat& Ydot_nfeature_npoint_mat,
        const HpVal& hp_val_struct,
        const SymmetrySpec& symmetry_spec,
        const KernMatRowLayout& kern_mat_row_layout) {
    BoundSumOfProducts bound;
    bound.kern_mat_row_layout = kern_mat_row_layout;
    bound.mirror_sign_vec = symmetry_spec.mirror_sign_vec;
    bound.weight_share_vec = arma::join_cols(arma::vec{1.0}, hp_val_struct.hp_kern_weight_vec);
    bound.weight_sum = arma::accu(bound.weight_share_vec);
    bound.weight_share_vec /= bound.weight_sum;

    for (int i_term = 0; i_term < kern_sum.n_term(); ++i_term) {
        EvalTerm eval_term;
        eval_term.idx_term = i_term;
        eval_term.scale = bound.weight_share_vec(i_term);
        bound.eval_term_vec.push_back(eval_term);
    }

    int idx_factor = 0;
    for (const PlacedKernelFactor& placed : kern_sum.placed_factor_vec()) {
        BoundFactor factor;
        factor.placed = placed;
        factor.hp_gamma_vec = placed.select_hp_gamma_vec(hp_val_struct.hp_gamma_vec);
        factor.hp_kern_extra_vec = placed.select_hp_kern_extra_vec(hp_val_struct.hp_kern_extra_vec);
        factor.Ydot_npoint_nfeature_mat =
                Ydot_nfeature_npoint_mat.rows(placed.idx_feature, placed.idx_feature + placed.n_feature - 1).t();
        if (symmetry_spec.is_on()) {
            factor.mirror_sign_vec = symmetry_spec.mirror_sign_vec.elem(placed.idx_dim_vec);
            factor.feature_mirror_sign_vec = placed.kern_fun().calc_feature_mirror_sign_vec(factor.mirror_sign_vec);
        }
        fill_factor_der_fields(kern_mat_row_layout, factor);
        bound.factor_vec.push_back(factor);

        EvalTerm& eval_term = bound.eval_term_vec[placed.idx_term];
        if (eval_term.idx_factor_end == 0) eval_term.idx_factor_begin = idx_factor;
        eval_term.idx_factor_end = ++idx_factor;
    }

    if (symmetry_spec.is_on())
        for (int i_term = 0; i_term < kern_sum.n_term(); ++i_term) {
            EvalTerm eval_term = bound.eval_term_vec[i_term];
            eval_term.is_mirrored = true;
            eval_term.parity_sign = symmetry_spec.parity_sign();
            eval_term.scale *= eval_term.parity_sign;
            bound.eval_term_vec.push_back(eval_term);
        }
    return bound;
}

}  // namespace kernel
}  // namespace gpflash
