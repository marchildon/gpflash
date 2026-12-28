#pragma once

// Sums of products of kernels for the tests, and a reference value of one that shares none of the library's code for
// sums: each factor's own kernel at one pair of points.

#include <armadillo>
#include <string>
#include <vector>

#include "GpFlashTestSupport.hpp"
#include "gpflash/inputs/HpVal.hpp"
#include "gpflash/inputs/KernelSpec.hpp"
#include "gpflash/inputs/ModelOptions.hpp"
#include "gpflash/kernels/KernelDispatch.hpp"
#include "gpflash/kernels/sum_of_products/KernelSumOfProducts.hpp"

namespace gpflash_test {

using gpflash::kernel::KernelFactor;
using gpflash::kernel::KernelId;
using gpflash::kernel::KernelSpec;

// A structure in kKernSumNdim inputs with hyperparameters. Every term reads input 0, so a mirror that flips it alone
// carries an odd model too.
struct KernelSumCase {
    std::string label;
    KernelSpec kernel_spec;
    gpflash::HpVal hp_val_struct;
    bool is_stationary = true;
    bool is_f_grad_capable = true;
};

constexpr int kKernSumNdim = 3;
constexpr int kKernSumNtrain = 9;

// An input in two terms, a term of one factor and one of two, and extras in the second factor of a product.
inline KernelSumCase make_matern_plus_product_case() {
    KernelSumCase sum_case;
    sum_case.label = "matern_5_2[0,1] + sq_exp[2] * periodic[0]";
    sum_case.kernel_spec = KernelSpec(KernelId::Matern52, {0, 1})
            + KernelSpec(KernelId::SqExp, {2}) * KernelSpec(KernelId::Periodic, {0});
    sum_case.hp_val_struct.hp_gamma_vec = {0.6, 0.9, 0.8, 0.11};
    sum_case.hp_val_struct.hp_kern_extra_vec = {0.7};
    sum_case.hp_val_struct.hp_kern_weight_vec = {0.6};
    return sum_case;
}

// Two factors that share an input, three factors in one term, and a factor on every input.
inline KernelSumCase make_shared_input_case() {
    KernelSumCase sum_case;
    sum_case.label = "rat_quad[0,2] * matern_5_2[1,2] * periodic[0] + sq_exp";
    sum_case.kernel_spec = KernelSpec(KernelId::RatQuad, {0, 2}) * KernelSpec(KernelId::Matern52, {1, 2})
                    * KernelSpec(KernelId::Periodic, {0})
            + KernelSpec(KernelId::SqExp);
    sum_case.hp_val_struct.hp_gamma_vec = {0.5, 0.4, 0.7, 0.3, 0.09, 0.8, 0.6, 0.5};
    sum_case.hp_val_struct.hp_kern_extra_vec = {1.7, 0.6};
    sum_case.hp_val_struct.hp_kern_weight_vec = {1.8};
    return sum_case;
}

// Stationary, and with the one kernel that has no gradient-enhanced model.
inline KernelSumCase make_matern_3_2_case() {
    KernelSumCase sum_case;
    sum_case.label = "matern_3_2[0,1] + matern_3_2[0,2] * rat_quad[1]";
    sum_case.kernel_spec = KernelSpec(KernelId::Matern32, {0, 1})
            + KernelSpec(KernelId::Matern32, {0, 2}) * KernelSpec(KernelId::RatQuad, {1});
    sum_case.hp_val_struct.hp_gamma_vec = {0.6, 0.8, 0.5, 0.9, 0.7};
    sum_case.hp_val_struct.hp_kern_extra_vec = {1.7};
    sum_case.hp_val_struct.hp_kern_weight_vec = {0.7};
    sum_case.is_f_grad_capable = false;
    return sum_case;
}

// Inner-product kernels as a factor and as a term, so K's diagonal varies.
inline KernelSumCase make_inner_product_case() {
    KernelSumCase sum_case;
    sum_case.label = "matern_3_2[0] * linear[0,1] + quadratic[0,2] + sq_exp[0,1] * linear[2] * linear[1]";
    sum_case.kernel_spec = KernelSpec(KernelId::Matern32, {0}) * KernelSpec(KernelId::Linear, {0, 1})
            + KernelSpec(KernelId::Quadratic, {0, 2})
            + KernelSpec(KernelId::SqExp, {0, 1}) * KernelSpec(KernelId::Linear, {2})
                    * KernelSpec(KernelId::Linear, {1});
    sum_case.hp_val_struct.hp_gamma_vec = {0.7, 0.5, 0.8, 0.4, 0.6, 0.9, 0.7, 0.8, 0.5};
    sum_case.hp_val_struct.hp_kern_weight_vec = {0.3, 1.4};
    sum_case.is_stationary = false;
    sum_case.is_f_grad_capable = false;
    return sum_case;
}

inline std::vector<KernelSumCase> make_kernel_sum_cases() {
    return {make_matern_plus_product_case(),
            make_shared_input_case(),
            make_matern_3_2_case(),
            make_inner_product_case()};
}

// One symmetry setting: none, or a mirror that flips input 0 with either parity.
struct SymmetryCase {
    std::string label;
    gpflash::SymmetrySpec symmetry_spec;
};

inline std::vector<SymmetryCase> make_kernel_sum_symmetry_cases() {
    std::vector<SymmetryCase> symmetry_case_vec(3);
    symmetry_case_vec[0].label = "no symmetry";
    symmetry_case_vec[1].label = "even";
    symmetry_case_vec[1].symmetry_spec.mirror_sign_vec = {-1.0, 1.0, 1.0};
    symmetry_case_vec[2].label = "odd";
    symmetry_case_vec[2].symmetry_spec.mirror_sign_vec = {-1.0, 1.0, 1.0};
    symmetry_case_vec[2].symmetry_spec.is_even_symmetry = false;
    return symmetry_case_vec;
}

// k(x, y) of the structure, without the mirrored terms, measured from the origin.
inline double calc_kern_sum_ref(
        const KernelSpec& kernel_spec,
        const gpflash::HpVal& hp_val_struct,
        const arma::vec& x_vec,
        const arma::vec& y_vec) {
    arma::vec term_val_vec(kernel_spec.n_term(), arma::fill::ones);
    arma::uword idx_hp_gamma = 0, idx_hp_kern_extra = 0;
    for (const KernelFactor& kern_factor : kernel_spec.kern_factor_vec()) {
        const gpflash::kernel::KernelBase& kern_fun = gpflash::kernel::kernel_by_id(kern_factor.kernel_id);
        arma::uvec idx_dim_vec = kern_factor.idx_dim_vec;
        if (idx_dim_vec.is_empty()) idx_dim_vec = arma::regspace<arma::uvec>(0, x_vec.n_elem - 1);
        const arma::uword n_dim = idx_dim_vec.n_elem;
        const arma::uword n_extra = static_cast<arma::uword>(kern_fun.n_hp_kern_extra(static_cast<int>(n_dim)));
        const arma::vec hp_gamma_vec = hp_val_struct.hp_gamma_vec.subvec(idx_hp_gamma, arma::size(n_dim, 1));
        arma::vec hp_kern_extra_vec;
        if (n_extra > 0)
            hp_kern_extra_vec = hp_val_struct.hp_kern_extra_vec.subvec(idx_hp_kern_extra, arma::size(n_extra, 1));
        idx_hp_gamma += n_dim;
        idx_hp_kern_extra += n_extra;

        const arma::vec x_center_vec(n_dim, arma::fill::zeros);
        const arma::vec xdot_vec = kern_fun.calc_scaled_feature_point_vec(
                x_vec.elem(idx_dim_vec), x_center_vec, hp_gamma_vec, hp_kern_extra_vec);
        const arma::vec ydot_vec = kern_fun.calc_scaled_feature_point_vec(
                y_vec.elem(idx_dim_vec), x_center_vec, hp_gamma_vec, hp_kern_extra_vec);
        // The kernel's input scalar: a squared distance, or the inner product.
        double factor_val = arma::dot(xdot_vec, ydot_vec);
        if (kern_fun.is_stationary()) factor_val = arma::accu(arma::square(xdot_vec - ydot_vec));
        kern_fun.calc_kern_val_inplace(&factor_val, 1, gpflash::detail::calc_hp_kern_extra_ptr(hp_kern_extra_vec));
        term_val_vec(kern_factor.idx_term) *= factor_val;
    }
    const arma::vec weight_vec = arma::join_cols(arma::vec{1.0}, hp_val_struct.hp_kern_weight_vec);
    return arma::dot(weight_vec, term_val_vec) / arma::accu(weight_vec);
}

// The model's k(x, y): the above, plus the mirrored terms of a symmetry model.
inline double calc_model_kern_sum_ref(
        const KernelSumCase& sum_case,
        const gpflash::SymmetrySpec& symmetry_spec,
        const arma::vec& x_vec,
        const arma::vec& y_vec) {
    double kern_val = calc_kern_sum_ref(sum_case.kernel_spec, sum_case.hp_val_struct, x_vec, y_vec);
    if (symmetry_spec.is_on())
        kern_val += symmetry_spec.parity_sign()
                * calc_kern_sum_ref(
                            sum_case.kernel_spec, sum_case.hp_val_struct, x_vec, symmetry_spec.mirror_sign_vec % y_vec);
    return kern_val;
}

// Which derivatives the data has: none, all, the first two inputs' at the first five points, or two listed inputs' at
// five listed points.
struct DerCase {
    std::string label;
    int n_train_w_der;
    int n_der;
    arma::uvec idx_train_w_der_vec{};  // empty for the first points
    arma::uvec idx_dim_w_der_vec{};    // empty for the first inputs
};

inline std::vector<DerCase> make_der_cases(const KernelSumCase& sum_case) {
    std::vector<DerCase> der_case_vec = {{"values", 0, 0}};
    if (sum_case.is_f_grad_capable) {
        der_case_vec.push_back({"every derivative", kKernSumNtrain, kKernSumNdim});
        der_case_vec.push_back({"some derivatives", 5, 2});
        der_case_vec.push_back({"listed derivatives", 5, 2, {7, 2, 4, 0, 5}, {2, 0}});
    }
    return der_case_vec;
}

inline arma::mat make_kernel_sum_train_points_mat() {
    std::mt19937_64 rng(11);
    arma::mat X_ndim_ntrain_mat = draw_uniform_mat(rng, kKernSumNdim, kKernSumNtrain, -1.0, 1.0);
    X_ndim_ntrain_mat.row(0) += 1.4;  // off the plane that input 0's mirror leaves in place
    return X_ndim_ntrain_mat;
}

inline gpflash::TrainingData make_kernel_sum_train_data(const DerCase& der_case, const double sig2_f_val) {
    std::mt19937_64 rng(5);
    gpflash::TrainingData train_data =
            make_train_data(make_kernel_sum_train_points_mat(), draw_normal_vec(rng, kKernSumNtrain), sig2_f_val);
    if (der_case.n_train_w_der > 0) {
        train_data.f_grad_train_nder_ntrainwder_mat = arma::reshape(
                draw_normal_vec(rng, der_case.n_der * der_case.n_train_w_der), der_case.n_der, der_case.n_train_w_der);
        train_data.idx_train_w_der_vec = der_case.idx_train_w_der_vec;
        train_data.idx_dim_w_der_vec = der_case.idx_dim_w_der_vec;
        if (der_case.idx_train_w_der_vec.is_empty()) train_data.n_train_w_der = der_case.n_train_w_der;
        if (der_case.idx_dim_w_der_vec.is_empty()) train_data.n_der = der_case.n_der;
        train_data.sig2_f_grad = 2.0 * sig2_f_val;
    }
    return train_data;
}

// The input that a row of the layout is the derivative in, -1 for a value row.
inline int calc_idx_dim_of_row(const gpflash::KernMatRowLayout& layout, const int idx_row) {
    const int idx_row_in_blk = layout.idx_row_in_blk(idx_row);
    return idx_row_in_blk == 0 ? -1 : layout.idx_dim_of_der(idx_row_in_blk - 1);
}

// The column of X that a row of the layout is of.
inline arma::uword calc_idx_train_of_row(const gpflash::KernMatRowLayout& layout, const int idx_row) {
    return layout.idx_point_given(static_cast<arma::uword>(layout.idx_point(idx_row)));
}

// One model: a structure, a symmetry setting it admits, and the derivatives in its data.
struct ModelCase {
    std::string label;
    KernelSumCase sum_case;
    SymmetryCase symmetry_case;
    DerCase der_case;
};

inline std::vector<ModelCase> make_model_cases() {
    std::vector<ModelCase> model_case_vec;
    for (const KernelSumCase& sum_case : make_kernel_sum_cases())
        for (const SymmetryCase& symmetry_case : make_kernel_sum_symmetry_cases()) {
            if (symmetry_case.symmetry_spec.is_on() && !sum_case.is_stationary) continue;
            for (const DerCase& der_case : make_der_cases(sum_case))
                model_case_vec.push_back(
                        {symmetry_case.label + ", " + der_case.label + ", " + sum_case.label,
                         sum_case,
                         symmetry_case,
                         der_case});
        }
    return model_case_vec;
}

inline gpflash::HpVal make_hp_val(const ModelCase& model_case) {
    gpflash::HpVal hp_val_struct = model_case.sum_case.hp_val_struct;
    hp_val_struct.hp_sig2_k = 1.4;
    return hp_val_struct;
}

inline gpflash::ModelOptions make_model_opts(const ModelCase& model_case) {
    gpflash::ModelOptions model_opts;
    model_opts.kernel_spec = model_case.sum_case.kernel_spec;
    model_opts.symmetry_spec = model_case.symmetry_case.symmetry_spec;
    if (model_opts.symmetry_spec.is_odd_symmetry()) model_opts.has_mean_model_constant = false;
    return model_opts;
}

}  // namespace gpflash_test
