// The structure of a sum of products of kernels: what the terms may be, where each factor's entries sit in the stacked
// vectors, and what the sum declares about itself.
#include <string>
#include <vector>

#include "GpFlashKernelSumTestSupport.hpp"
#include "gpflash/core/Errors.hpp"
#include "gpflash/inputs/KernelSpec.hpp"
#include "gpflash/kernels/KernelDispatch.hpp"
#include "gpflash/kernels/sum_of_products/KernelSumOfProducts.hpp"

using gpflash::kernel::KernelFactor;
using gpflash::kernel::KernelId;
using gpflash::kernel::KernelSpec;
using gpflash::kernel::KernelSumOfProducts;
using gpflash::kernel::PlacedKernelFactor;
using gpflash_test::make_points;
using gpflash_test::rejects;
using gpflash_test::report;

namespace {

constexpr int kNdim = 4;

// Input 0 is read by two factors, periodic has two features and one extra per input, and rat_quad has one
// extra.
KernelSpec make_mixed_spec() {
    return KernelSpec(KernelId::RatQuad, {0, 2}) * KernelSpec(KernelId::Periodic, {1, 3})
            + KernelSpec(KernelId::Matern52, {0}) + KernelId::SqExp;
}

bool test_layout() {
    const KernelSumOfProducts kern_fun(make_mixed_spec(), kNdim);
    const std::vector<PlacedKernelFactor>& factor_vec = kern_fun.placed_factor_vec();

    bool pass = report("three terms, four factors", kern_fun.n_term() == 3 && factor_vec.size() == 4);
    pass &= report("two weights, the first term having none", kern_fun.n_hp_kern_weight() == 2);
    pass &= report("one hp_gamma per input of each factor", kern_fun.n_hp_gamma(kNdim) == 9);
    pass &= report("the extras of every factor", kern_fun.n_hp_kern_extra(kNdim) == 3);
    pass &= report("the features of every factor", kern_fun.n_feature() == 11);
    pass &=
            report("each hp_gamma names its input",
                   arma::all(kern_fun.calc_idx_dim_of_hp_gamma_vec(kNdim) == arma::uvec{0, 2, 1, 3, 0, 0, 1, 2, 3}));
    pass &=
            report("the name spells the structure",
                   std::string(kern_fun.kernel_name()) == "rat_quad[0,2] * periodic[1,3] + matern_5_2[0] + sq_exp");

    // Each factor starts where the one before it ends, in all three stacked vectors.
    bool is_contiguous = true;
    int idx_hp_gamma = 0, idx_hp_kern_extra = 0, idx_feature = 0;
    for (const PlacedKernelFactor& factor : factor_vec) {
        is_contiguous &= factor.idx_hp_gamma == idx_hp_gamma && factor.idx_hp_kern_extra == idx_hp_kern_extra
                && factor.idx_feature == idx_feature;
        idx_hp_gamma += factor.n_dim();
        idx_hp_kern_extra += factor.n_hp_kern_extra;
        idx_feature += factor.n_feature;
    }
    pass &= report("the factors are contiguous", is_contiguous);
    return pass;
}

bool test_declarations() {
    const KernelSumOfProducts kern_fun(make_mixed_spec(), kNdim);
    bool pass =
            report("stationary factors make a stationary sum",
                   kern_fun.is_stationary() && kern_fun.is_symmetrizable() && kern_fun.is_kern_diag_unity()
                           && kern_fun.is_f_grad_capable());

    const KernelSumOfProducts kern_fun_linear(KernelId::Matern52 + KernelSpec(KernelId::Linear, {1}), kNdim);
    pass &=
            report("one linear factor takes every declaration away",
                   !kern_fun_linear.is_stationary() && !kern_fun_linear.is_symmetrizable()
                           && !kern_fun_linear.is_kern_diag_unity() && !kern_fun_linear.is_f_grad_capable());

    pass &= report("a sum is told from one kernel", kern_fun.sum_of_products() == &kern_fun);
    pass &= report(
            "one kernel is not a sum", gpflash::kernel::kernel_by_id(KernelId::Matern52).sum_of_products() == nullptr);
    pass &= report("a sum has no KernelId", rejects([&] { kern_fun.kernel_id(); }));

    bool is_refused = false;
    try {
        kern_fun.calc_kern_diag_val(1.0, nullptr);
    } catch (const gpflash::ErrorNotImplemented&) {
        is_refused = true;
    }
    pass &= report("a sum refuses the methods of one kernel", is_refused);
    return pass;
}

// Each factor's rows are what its kernel makes of its own inputs, with its own hyperparameters.
bool test_scaled_points() {
    const KernelSumOfProducts kern_fun(make_mixed_spec(), kNdim);
    const arma::mat X_ndim_npoint_mat = make_points(kNdim, 5);
    const arma::vec x_center_vec = {0.1, -0.2, 0.3, 0.0};
    const arma::vec hp_gamma_vec = arma::linspace(0.5, 2.0, kern_fun.n_hp_gamma(kNdim));
    const arma::vec hp_kern_extra_vec = {gpflash_test::kRatQuadHpRho, 0.8, 1.3};
    const arma::mat Ydot_nfeature_npoint_mat =
            kern_fun.calc_scaled_feature_points_mat(X_ndim_npoint_mat, x_center_vec, hp_gamma_vec, hp_kern_extra_vec);

    // The Matern 5/2 on input 0, whose hp_gamma is the fifth, after rat_quad's two and periodic's four features.
    const arma::rowvec ydot_ref_row = hp_gamma_vec(4) * (X_ndim_npoint_mat.row(0) - x_center_vec(0));
    bool pass =
            report("a factor's scaled points are its own",
                   arma::abs(Ydot_nfeature_npoint_mat.row(6) - ydot_ref_row).max() <= gpflash_test::kTolExact);

    const arma::vec ydot_vec = kern_fun.calc_scaled_feature_point_vec(
            X_ndim_npoint_mat.col(3), x_center_vec, hp_gamma_vec, hp_kern_extra_vec);
    pass &=
            report("one point and many agree",
                   arma::abs(ydot_vec - Ydot_nfeature_npoint_mat.col(3)).max() <= gpflash_test::kTolExact);

    // The mirror acts on the scaled points as it does on the inputs, from a center on the mirror plane.
    const arma::vec mirror_sign_vec = {-1.0, 1.0, 1.0, -1.0};
    const arma::vec x_center_on_plane_vec = {0.0, -0.2, 0.3, 0.0};
    const arma::vec x_vec = X_ndim_npoint_mat.col(2);
    const arma::vec x_mirror_vec = mirror_sign_vec % x_vec;
    const arma::vec ydot_mirror_vec = kern_fun.calc_scaled_feature_point_vec(
            x_mirror_vec, x_center_on_plane_vec, hp_gamma_vec, hp_kern_extra_vec);
    const arma::vec ydot_mirror_ref_vec = kern_fun.calc_feature_mirror_sign_vec(mirror_sign_vec)
            % kern_fun.calc_scaled_feature_point_vec(x_vec, x_center_on_plane_vec, hp_gamma_vec, hp_kern_extra_vec);
    pass &=
            report("the mirror in the scaled points",
                   arma::abs(ydot_mirror_vec - ydot_mirror_ref_vec).max() <= gpflash_test::kTolExact);
    return pass;
}

// What + and * make, and what they and the constructors refuse.
bool test_kernel_spec() {
    const KernelSpec spec_a = KernelId::Matern52, spec_b(KernelId::SqExp, {1}), spec_c(KernelId::Linear, {0});
    bool pass = report("the default is matern_5_2", KernelSpec() == KernelId::Matern52);
    pass &= report(
            "a KernelId is one kernel", !spec_a.is_sum_of_products() && spec_a.kernel_id() == KernelId::Matern52);
    pass &= report("a kernel on some inputs has no one KernelId", rejects([&] { spec_b.kernel_id(); }));
    pass &=
            report("* binds before +",
                   gpflash::kernel::to_kernel_name(spec_a + spec_b * spec_c) == "matern_5_2 + sq_exp[1] * linear[0]");
    pass &= report("two KernelIds combine", KernelId::Matern52 + KernelId::Linear == spec_a + KernelId::Linear);
    pass &= report("the order of the terms counts", spec_a + spec_b != spec_b + spec_a);
    pass &= report("a sum as a factor", rejects([&] { (spec_a + spec_b) * spec_c; }));
    // A list of factors, whose terms are counted from 0 without a gap.
    const auto rejects_idx_terms = [](const std::vector<int>& idx_term_vec) {
        std::vector<KernelFactor> kern_factor_vec(idx_term_vec.size());
        for (std::size_t i_factor = 0; i_factor < idx_term_vec.size(); ++i_factor)
            kern_factor_vec[i_factor].idx_term = idx_term_vec[i_factor];
        return rejects([&] { const KernelSpec kernel_spec(kern_factor_vec); });
    };
    pass &= report("no factors", rejects_idx_terms({}));
    pass &= report("a first term that is not 0", rejects_idx_terms({1}) && rejects_idx_terms({-1}));
    pass &= report("a term left out, or out of order", rejects_idx_terms({0, 2}) && rejects_idx_terms({0, 1, 0}));
    pass &= report("terms in order", !rejects_idx_terms({0, 0, 1, 2, 2}));
    pass &= report("no inputs named", rejects([] { KernelSpec(KernelId::SqExp, arma::uvec{}); }));
    pass &= report("inputs out of order", rejects([] { KernelSpec(KernelId::SqExp, {2, 1}); }));
    pass &= report("an input given twice", rejects([] { KernelSpec(KernelId::SqExp, {1, 1}); }));
    return pass;
}

bool test_refusals() {
    const auto rejects_spec = [](const char* name, const KernelSpec& kernel_spec) {
        return report(name, rejects([&] { const KernelSumOfProducts kern_fun(kernel_spec, kNdim); }));
    };
    bool pass = rejects_spec("an input that does not exist", KernelSpec(KernelId::SqExp, {1, 4}));
    pass &= rejects_spec("an unknown kernel", KernelId::End);
    pass &= rejects_spec("two sq_exp in one term", KernelSpec(KernelId::SqExp, {0}) * KernelSpec(KernelId::SqExp, {1}));
    return pass;
}

}  // namespace

int main() {
    bool pass = test_layout();
    pass &= test_declarations();
    pass &= test_scaled_points();
    pass &= test_kernel_spec();
    pass &= test_refusals();
    return pass ? 0 : 1;
}
