// The kernel contract: what every registered kernel must answer consistently, and the KernelId <-> name mapping
// the cache reads.
//
// Most of the contract needs no test: a kernel missing a pure virtual does not compile, and a family's
// invariants are `final`. What is left is what a kernel can get wrong on its own -- agreement between the
// answers it gives -- so this sweeps every registered kernel at run time.
#include <cstdio>
#include <string>

#include "GpFlashTestSupport.hpp"
#include "gpflash/assembly/KernelMatrix.hpp"   // calc_kmat_lower, for the diagonal invariant
#include "gpflash/inputs/HpVal.hpp"            // calc_hp_kern_extra_ptr
#include "gpflash/kernels/KernelDispatch.hpp"  // kernel_by_id, to_kernel_name, parse_kernel_id

using gpflash::kernel::KernelBase;
using gpflash::kernel::KernelId;
using gpflash_test::kTolExact;
using gpflash_test::make_points;
using gpflash_test::report;

namespace {

constexpr int kNdim = 4;
constexpr int kNtrain = 24;

// The extras block a kernel declares, filled with a usable value so the sweep can evaluate it.
arma::vec make_hp_kern_extra_vec(const KernelBase& kern_fun) {
    const int n_hp_kern_extra = kern_fun.n_hp_kern_extra(kNdim);
    arma::vec hp_kern_extra_vec(n_hp_kern_extra);
    hp_kern_extra_vec.fill(gpflash_test::kRatQuadHpRho);  // every extra in the package is positive
    return hp_kern_extra_vec;
}

// ── Each kernel's answers must agree with one another ────────────────────────
// A kernel supplies two value loops and its diagonal (KernelBase.hpp), so every way of reaching a kernel value
// must agree: otherwise one overridden loop, or a diagonal that disagrees with its own matrix, slips by.
bool test_kernel_self_consistency(const KernelBase& kern_fun) {
    const std::string label = kern_fun.kernel_name();
    const arma::vec hp_kern_extra_vec = make_hp_kern_extra_vec(kern_fun);
    const double* hp_kern_extra_ptr = gpflash::detail::calc_hp_kern_extra_ptr(hp_kern_extra_vec);
    bool pass = true;
    char detail[gpflash_test::kDetailLen];

    // The value-only loop against the value-and-gradient one, over the range assembly produces.
    arma::vec kern_input_vec(kNtrain);
    for (int i_elem = 0; i_elem < kNtrain; ++i_elem)
        kern_input_vec(i_elem) = 4.0 * static_cast<double>(i_elem) / static_cast<double>(kNtrain - 1);

    arma::vec val_only_vec = kern_input_vec, val_and_rdot_vec = kern_input_vec;
    arma::vec kern_common_rdot_vec(kNtrain);
    kern_fun.calc_kern_val_inplace(val_only_vec.memptr(), kNtrain, hp_kern_extra_ptr);
    kern_fun.calc_kern_val_and_common_rdot_inplace(
            val_and_rdot_vec.memptr(), kNtrain, hp_kern_extra_ptr, kern_common_rdot_vec.memptr());

    const double loop_err = arma::abs(val_only_vec - val_and_rdot_vec).max();
    std::snprintf(detail, sizeof(detail), "err %.3e", loop_err);
    pass &= report((label + ": value loop == value-and-rdot loop").c_str(), loop_err <= kTolExact, detail);

    // The diagonal, three ways: the scalar, the vector, and the diagonal of an assembled K.
    const arma::mat Ydot_nfeature_ntrain_mat = make_points(kNdim, kNtrain);
    const arma::vec ydot_sq_norm_vec = arma::sum(arma::square(Ydot_nfeature_ntrain_mat), 0).t();
    const arma::vec kern_diag_val_vec = kern_fun.calc_kern_diag_val_vec(ydot_sq_norm_vec, hp_kern_extra_ptr);
    const arma::mat K_mat_lower = gpflash::detail::calc_kmat_lower(
            kern_fun, Ydot_nfeature_ntrain_mat, hp_kern_extra_ptr, /*store_hp_grad_factors=*/false);

    double scalar_err = 0.0;
    for (int i_train = 0; i_train < kNtrain; ++i_train)
        scalar_err = std::max(
                scalar_err,
                std::fabs(
                        kern_fun.calc_kern_diag_val(ydot_sq_norm_vec(i_train), hp_kern_extra_ptr)
                        - kern_diag_val_vec(i_train)));
    const double assembled_err = arma::abs(arma::vec(K_mat_lower.diag()) - kern_diag_val_vec).max();

    std::snprintf(detail, sizeof(detail), "scalar %.3e, assembled %.3e", scalar_err, assembled_err);
    pass &=
            report((label + ": diagonal agrees scalar/vector/assembled").c_str(),
                   std::max(scalar_err, assembled_err) <= kTolExact,
                   detail);

    // The declaration and the measured diagonal must agree in both directions, so the kernel cannot disable the
    // check by answering false: assembly's Gershgorin bound and its early return both rest on this.
    const double unity_err = arma::abs(kern_diag_val_vec - 1.0).max();
    std::snprintf(detail, sizeof(detail), "declared %d, err %.3e", kern_fun.is_kern_diag_unity() ? 1 : 0, unity_err);
    pass &=
            report((label + ": declared unit diagonal agrees with the measured one").c_str(),
                   kern_fun.is_kern_diag_unity() == (unity_err <= kTolExact),
                   detail);

    // A kernel must read no more extras than it declares. One NaN past the declared width turns the output NaN if
    // it does, which a bounds check on the pointer cannot catch and an exception-based probe would miss.
    arma::vec guarded_hp_kern_extra_vec(hp_kern_extra_vec.n_elem + 1);
    if (!hp_kern_extra_vec.is_empty()) guarded_hp_kern_extra_vec.head(hp_kern_extra_vec.n_elem) = hp_kern_extra_vec;
    guarded_hp_kern_extra_vec(hp_kern_extra_vec.n_elem) = arma::datum::nan;
    arma::vec guarded_val_vec = kern_input_vec;
    kern_fun.calc_kern_val_inplace(guarded_val_vec.memptr(), kNtrain, guarded_hp_kern_extra_vec.memptr());
    // The MLL gradient path's loop is separate code, so it is probed on the same guard.
    arma::vec guarded_val_and_rdot_vec = kern_input_vec;
    arma::vec guarded_kern_common_rdot_vec(kNtrain);
    kern_fun.calc_kern_val_and_common_rdot_inplace(
            guarded_val_and_rdot_vec.memptr(),
            kNtrain,
            guarded_hp_kern_extra_vec.memptr(),
            guarded_kern_common_rdot_vec.memptr());
    const bool is_val_only_finite = guarded_val_vec.is_finite();
    const bool is_val_and_rdot_finite =
            guarded_val_and_rdot_vec.is_finite() && guarded_kern_common_rdot_vec.is_finite();
    std::snprintf(
            detail,
            sizeof(detail),
            "NaN guard: value loop finite %d, value-and-rdot loop finite %d",
            static_cast<int>(is_val_only_finite),
            static_cast<int>(is_val_and_rdot_finite));
    pass &=
            report((label + ": reads no extras past its declared width").c_str(),
                   is_val_only_finite && is_val_and_rdot_finite,
                   detail);

    // The count is either constant or grows with the dimension; nothing in the package supports it shrinking.
    pass &=
            report((label + ": extras width does not shrink with n_dim").c_str(),
                   kern_fun.n_hp_kern_extra(2) >= kern_fun.n_hp_kern_extra(1));

    pass &=
            report((label + ": the feature count is a scaled point's length").c_str(),
                   static_cast<int>(kern_fun.calc_scaled_feature_point_vec(
                                                    arma::vec(kNdim, arma::fill::ones),
                                                    arma::vec(kNdim, arma::fill::zeros),
                                                    arma::vec(kNdim, arma::fill::ones),
                                                    arma::vec(kern_fun.n_hp_kern_extra(kNdim), arma::fill::ones))
                                            .n_elem)
                           == kern_fun.calc_n_feature(kNdim));

    return pass;
}

// Each factor is the derivative of the one before it: with s = rdot_norm^2, c^(rdot) = 2 d(k)/d(s), c^(rdot2) =
// 2 d(c^(rdot))/d(s) and c^(rdot3) = 2 d(c^(rdot2))/d(s), by central differences. The formulas a kernel writes by hand.
bool test_factors_are_derivatives(const KernelBase& kern_fun) {
    const std::string label = kern_fun.kernel_name();
    const arma::vec hp_kern_extra_vec = make_hp_kern_extra_vec(kern_fun);
    const double* hp_kern_extra_ptr = gpflash::detail::calc_hp_kern_extra_ptr(hp_kern_extra_vec);
    const int n_factor = kern_fun.is_f_grad_capable() ? 3 : 1;

    // One column for k and one per factor.
    const auto calc_factor_mat = [&](const arma::vec& rdot_sq_norm_vec) {
        arma::mat factor_mat(rdot_sq_norm_vec.n_elem, 1 + n_factor);
        factor_mat.col(0) = rdot_sq_norm_vec;
        const std::ptrdiff_t n_elem = static_cast<std::ptrdiff_t>(rdot_sq_norm_vec.n_elem);
        if (n_factor == 3)
            kern_fun.calc_kern_val_and_common_rdot_with_f_grad_inplace(
                    factor_mat.colptr(0),
                    n_elem,
                    hp_kern_extra_ptr,
                    factor_mat.colptr(1),
                    factor_mat.colptr(2),
                    factor_mat.colptr(3));
        else
            kern_fun.calc_kern_val_and_common_rdot_inplace(
                    factor_mat.colptr(0), n_elem, hp_kern_extra_ptr, factor_mat.colptr(1));
        return factor_mat;
    };

    // Away from 0, where an odd power of rdot_norm would spoil the differences.
    const arma::vec rdot_sq_norm_vec = arma::linspace(0.5, 12.0, kNtrain);
    const double fd_step = gpflash_test::kFdStepKern;
    const arma::mat factor_mat = calc_factor_mat(rdot_sq_norm_vec);
    const arma::mat factor_fd_mat =
            (calc_factor_mat(rdot_sq_norm_vec + fd_step) - calc_factor_mat(rdot_sq_norm_vec - fd_step)) / fd_step;
    double err = 0.0;
    for (int i_factor = 0; i_factor < n_factor; ++i_factor)
        err = std::max(err, gpflash_test::rel_err(factor_mat.col(i_factor + 1), factor_fd_mat.col(i_factor)));
    bool pass =
            report((label + ": factors against finite differences").c_str(),
                   err <= gpflash_test::kTolFd,
                   gpflash_test::format_err(err).c_str());

    if (n_factor == 3) {
        const double scale_err =
                std::fabs(calc_factor_mat(arma::vec(1, arma::fill::zeros))(0, 1) + kern_fun.calc_f_grad_diag_scale());
        pass &=
                report((label + ": declared diagonal scale is -c^(rdot) at 0").c_str(),
                       scale_err <= kTolExact,
                       gpflash_test::format_err(scale_err).c_str());
    }
    return pass;
}

// ── What a product of kernels reads of its factors ──────────────────────────
// The ratios are the kernel's own factors over its value, formed another way.
bool test_kern_common_ratios(const KernelBase& kern_fun) {
    const std::string label = kern_fun.kernel_name();
    const arma::vec hp_kern_extra_vec = make_hp_kern_extra_vec(kern_fun);
    const double* hp_kern_extra_ptr = gpflash::detail::calc_hp_kern_extra_ptr(hp_kern_extra_vec);

    // From 0, a pair of duplicate points, to where k is about 1e-4.
    const arma::vec rdot_sq_norm_vec = arma::linspace(0.0, 16.0, kNtrain);
    arma::vec kern_val_vec = rdot_sq_norm_vec;
    arma::vec rdot_vec(kNtrain), rdot2_vec(kNtrain), rdot3_vec(kNtrain);
    arma::vec ratio_rdot_vec(kNtrain), ratio_rdot2_vec(kNtrain), ratio_rdot3_vec(kNtrain);

    double err = 0.0;
    if (kern_fun.is_f_grad_capable()) {
        kern_fun.calc_kern_val_and_common_rdot_with_f_grad_inplace(
                kern_val_vec.memptr(),
                kNtrain,
                hp_kern_extra_ptr,
                rdot_vec.memptr(),
                rdot2_vec.memptr(),
                rdot3_vec.memptr());
        kern_fun.fill_kern_common_ratios(
                rdot_sq_norm_vec.memptr(),
                kNtrain,
                hp_kern_extra_ptr,
                ratio_rdot_vec.memptr(),
                ratio_rdot2_vec.memptr(),
                ratio_rdot3_vec.memptr());
        err = std::max(
                gpflash_test::rel_err(ratio_rdot2_vec % kern_val_vec, rdot2_vec),
                gpflash_test::rel_err(ratio_rdot3_vec % kern_val_vec, rdot3_vec));
    } else {
        kern_fun.calc_kern_val_and_common_rdot_inplace(
                kern_val_vec.memptr(), kNtrain, hp_kern_extra_ptr, rdot_vec.memptr());
        kern_fun.fill_kern_common_ratios(
                rdot_sq_norm_vec.memptr(), kNtrain, hp_kern_extra_ptr, ratio_rdot_vec.memptr(), nullptr, nullptr);
    }
    err = std::max(err, gpflash_test::rel_err(ratio_rdot_vec % kern_val_vec, rdot_vec));
    return report(
            (label + ": ratios times the value are the factors").c_str(),
            err <= kTolExact,
            gpflash_test::format_err(err).c_str());
}

// hr_vec = d(rdot_norm^2 / 2)/d(r_vec) and its derivative, against central differences in the shared point, whose
// coordinate enters r_vec with the sign -1, or -S with a mirror.
bool test_pair_terms(const KernelBase& kern_fun, const arma::vec& mirror_sign_vec) {
    const std::string label = std::string(kern_fun.kernel_name()) + (mirror_sign_vec.is_empty() ? "" : ", mirrored");
    const arma::vec hp_kern_extra_vec = make_hp_kern_extra_vec(kern_fun);
    const arma::vec x_center_vec(kNdim, arma::fill::zeros);
    const arma::vec hp_gamma_vec = {0.3, 0.2, 0.4, 0.1};
    const arma::mat X_ndim_ntrain_mat = make_points(kNdim, kNtrain);
    const arma::mat Ydot_ntrain_nfeature_mat =
            kern_fun.calc_scaled_feature_points_mat(X_ndim_ntrain_mat, x_center_vec, hp_gamma_vec, hp_kern_extra_vec)
                    .t();
    const int idx_point_first = 3, n_pair = kNtrain - idx_point_first;
    const double* mirror_sign_ptr = nullptr;
    if (!mirror_sign_vec.is_empty()) mirror_sign_ptr = mirror_sign_vec.memptr();

    struct PairTerms {
        arma::mat hr_mat, d_hr_d_r_mat;
        arma::vec rdot_sq_norm_vec;
    };
    const auto calc_pair_terms = [&](const arma::vec& x_shared_vec) {
        PairTerms pair_terms{arma::mat(kNdim, n_pair), arma::mat(kNdim, n_pair), arma::vec(n_pair)};
        const arma::vec ydot_shared_vec =
                kern_fun.calc_scaled_feature_point_vec(x_shared_vec, x_center_vec, hp_gamma_vec, hp_kern_extra_vec);
        kern_fun.fill_pair_terms(
                Ydot_ntrain_nfeature_mat,
                hp_gamma_vec,
                ydot_shared_vec.memptr(),
                /*shared_stride=*/1,
                mirror_sign_ptr,
                idx_point_first,
                /*hr_input_map=*/gpflash::DerInputMap(kNdim, nullptr),
                pair_terms.hr_mat.memptr(),
                pair_terms.d_hr_d_r_mat.memptr(),
                pair_terms.rdot_sq_norm_vec.memptr());
        return pair_terms;
    };

    const arma::vec x_shared_vec = {0.4, -0.3, 0.2, 0.6};
    const PairTerms pair_terms = calc_pair_terms(x_shared_vec);
    double hr_err = 0.0, d_hr_err = 0.0;
    for (int i_dim = 0; i_dim < kNdim; ++i_dim) {
        const double fd_step = gpflash_test::kFdStepKern;
        double d_r_d_x_shared = -1.0;
        if (mirror_sign_ptr) d_r_d_x_shared = -mirror_sign_ptr[i_dim];
        arma::vec x_up_vec = x_shared_vec, x_down_vec = x_shared_vec;
        x_up_vec(i_dim) += d_r_d_x_shared * fd_step;
        x_down_vec(i_dim) -= d_r_d_x_shared * fd_step;
        const PairTerms up = calc_pair_terms(x_up_vec), down = calc_pair_terms(x_down_vec);
        const arma::rowvec hr_fd_row = (up.rdot_sq_norm_vec - down.rdot_sq_norm_vec).t() / (4.0 * fd_step);
        const arma::rowvec d_hr_fd_row = (up.hr_mat.row(i_dim) - down.hr_mat.row(i_dim)) / (2.0 * fd_step);
        hr_err = std::max(hr_err, arma::abs(pair_terms.hr_mat.row(i_dim) - hr_fd_row).max());
        d_hr_err = std::max(d_hr_err, arma::abs(pair_terms.d_hr_d_r_mat.row(i_dim) - d_hr_fd_row).max());
    }
    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "hr %.3e, d_hr_d_r %.3e", hr_err, d_hr_err);
    return report(
            (label + ": pair terms against finite differences").c_str(),
            std::max(hr_err, d_hr_err) <= gpflash_test::kTolFd,
            detail);
}

// The forms of the chain-rule terms that run over the points one input at a time, against fill_pair_terms' pair by
// pair. hr_vec is odd in r_vec, so (ydot' - ydot_i) . b_i is -hr_vec . lin_sol_der at r_vec = x_i - x'.
bool test_input_runs(const KernelBase& kern_fun) {
    const arma::vec hp_kern_extra_vec = make_hp_kern_extra_vec(kern_fun);
    const arma::vec x_center_vec(kNdim, arma::fill::zeros);
    const arma::vec hp_gamma_vec = {0.3, 0.2, 0.4, 0.1};
    const arma::mat Ydot_ntrain_nfeature_mat =
            kern_fun.calc_scaled_feature_points_mat(
                            make_points(kNdim, kNtrain), x_center_vec, hp_gamma_vec, hp_kern_extra_vec)
                    .t();
    const arma::vec ydot_post_vec = kern_fun.calc_scaled_feature_point_vec(
            arma::vec{0.4, -0.3, 0.2, 0.6}, x_center_vec, hp_gamma_vec, hp_kern_extra_vec);

    arma::mat Hr_ndim_ntrain_mat(kNdim, kNtrain), D_hr_ndim_ntrain_mat(kNdim, kNtrain);
    arma::vec rdot_sq_norm_vec(kNtrain);
    kern_fun.fill_pair_terms(
            Ydot_ntrain_nfeature_mat,
            hp_gamma_vec,
            ydot_post_vec.memptr(),
            /*shared_stride=*/1,
            /*mirror_sign_ptr=*/nullptr,
            /*idx_point_first=*/0,
            /*hr_input_map=*/gpflash::DerInputMap(kNdim, nullptr),
            Hr_ndim_ntrain_mat.memptr(),
            D_hr_ndim_ntrain_mat.memptr(),
            rdot_sq_norm_vec.memptr());

    // Every input but the last has derivatives, at every point but the last two.
    const int n_der = kNdim - 1, n_point_w_der = kNtrain - 2;
    arma::mat Lin_sol_der_ndim_ntrain_mat = make_points(kNdim, kNtrain);
    arma::mat Hr_run_ntrain_ndim_mat(kNtrain, kNdim);
    arma::mat B_ntrain_nfeature_mat(arma::size(Ydot_ntrain_nfeature_mat), arma::fill::zeros);
    for (int i_dim = 0; i_dim < kNdim; ++i_dim)
        kern_fun.fill_hr_run(
                Ydot_ntrain_nfeature_mat,
                hp_gamma_vec,
                ydot_post_vec.memptr(),
                i_dim,
                kNtrain,
                Hr_run_ntrain_ndim_mat.colptr(i_dim));
    for (int i_dim = 0; i_dim < n_der; ++i_dim)
        kern_fun.fill_mean_post_b(
                Ydot_ntrain_nfeature_mat,
                hp_gamma_vec,
                i_dim,
                Lin_sol_der_ndim_ntrain_mat.memptr() + i_dim,
                /*lin_sol_stride=*/kNdim,
                n_point_w_der,
                B_ntrain_nfeature_mat.memptr(),
                /*feature_stride=*/kNtrain);

    Lin_sol_der_ndim_ntrain_mat.tail_rows(kNdim - n_der).zeros();
    Lin_sol_der_ndim_ntrain_mat.tail_cols(kNtrain - n_point_w_der).zeros();
    const arma::vec t_vec =
            B_ntrain_nfeature_mat * ydot_post_vec - arma::sum(Ydot_ntrain_nfeature_mat % B_ntrain_nfeature_mat, 1);
    const arma::vec t_pair_vec = -arma::sum(Hr_ndim_ntrain_mat % Lin_sol_der_ndim_ntrain_mat, 0).t();
    const double err = std::max(
            gpflash_test::rel_err(Hr_run_ntrain_ndim_mat.t().eval(), Hr_ndim_ntrain_mat),
            gpflash_test::rel_err(t_vec, t_pair_vec));
    return report(
            (std::string(kern_fun.kernel_name()) + ": input by input as pair by pair").c_str(),
            err <= kTolExact,
            gpflash_test::format_err(err).c_str());
}

// ── The registry and the name mapping ───────────────────────────────────────
bool test_kernel_id_mapping() {
    char detail[gpflash_test::kDetailLen];

    // Pinned integers: the cache stores the id, so inserting rather than appending would rename every existing
    // file's kernel, and the file would still load.
    bool pass = static_cast<int>(KernelId::SqExp) == 0 && static_cast<int>(KernelId::Matern52) == 1
            && static_cast<int>(KernelId::Matern32) == 2 && static_cast<int>(KernelId::RatQuad) == 3
            && static_cast<int>(KernelId::Periodic) == 4 && static_cast<int>(KernelId::Linear) == 5
            && static_cast<int>(KernelId::Quadratic) == 6;
    pass = report("kernel id integers are pinned", pass) && pass;

    // Pinned names, as literals: parse_kernel_id and the default cache path read them, so a rename would leave
    // existing cache files unfound. The round trip below derives every side from kernel_name() and cannot see one.
    struct PinnedKernelName {
        KernelId kernel_id;
        const char* kernel_name;
    };
    const PinnedKernelName pinned_kernel_name_arr[] = {
            {KernelId::SqExp, "sq_exp"},
            {KernelId::Matern52, "matern_5_2"},
            {KernelId::Matern32, "matern_3_2"},
            {KernelId::RatQuad, "rat_quad"},
            {KernelId::Periodic, "periodic"},
            {KernelId::Linear, "linear"},
            {KernelId::Quadratic, "quadratic"}};
    static_assert(
            sizeof(pinned_kernel_name_arr) / sizeof(pinned_kernel_name_arr[0]) == gpflash::kernel::N_KERNEL_ID,
            "every kernel needs its name pinned here");
    int first_unpinned_id = -1;
    for (const PinnedKernelName& pinned_kernel_name : pinned_kernel_name_arr) {
        KernelId parsed_kernel_id = KernelId::End;
        const bool is_name_parsed = gpflash_test::accepts(
                [&] { parsed_kernel_id = gpflash::kernel::parse_kernel_id(pinned_kernel_name.kernel_name); });
        const bool is_name_pinned = std::string(gpflash::kernel::to_kernel_name(pinned_kernel_name.kernel_id))
                        == pinned_kernel_name.kernel_name
                && is_name_parsed && parsed_kernel_id == pinned_kernel_name.kernel_id;
        if (!is_name_pinned && first_unpinned_id < 0)
            first_unpinned_id = static_cast<int>(pinned_kernel_name.kernel_id);
    }
    std::snprintf(detail, sizeof(detail), "first unpinned id %d", first_unpinned_id);
    pass = report("kernel names are pinned", first_unpinned_id < 0, detail) && pass;

    // Every id in [0, N_KERNEL_ID) resolves, names itself, agrees about its own id, and round-trips through the
    // name. N_KERNEL_ID is derived from KernelId::End, so this walks exactly the kernels the enum declares.
    int first_inconsistent_id = -1;
    for (int i_kernel = 0; i_kernel < gpflash::kernel::N_KERNEL_ID; ++i_kernel) {
        const KernelId kernel_id = static_cast<KernelId>(i_kernel);
        const KernelBase& kern_fun = gpflash::kernel::kernel_by_id(kernel_id);
        const std::string kernel_name = kern_fun.kernel_name();
        const bool is_consistent = kern_fun.kernel_id() == kernel_id
                && kernel_name == gpflash::kernel::to_kernel_name(kernel_id)
                && gpflash::kernel::parse_kernel_id(kernel_name) == kernel_id;
        if (!is_consistent && first_inconsistent_id < 0) first_inconsistent_id = i_kernel;
    }
    std::snprintf(detail, sizeof(detail), "first inconsistent id %d", first_inconsistent_id);
    pass = report("every id resolves, names itself and round-trips", first_inconsistent_id < 0, detail) && pass;

    // Exactly one instance per kernel: repeated lookups share an object, different ids do not. What
    // lets the registry hand out a reference, and safe to share across threads and MPI ranks only because a
    // kernel holds no state.
    int first_shared_instance_id = -1;
    for (int i_kernel = 0; i_kernel < gpflash::kernel::N_KERNEL_ID; ++i_kernel) {
        const KernelBase& kern_fun = gpflash::kernel::kernel_by_id(static_cast<KernelId>(i_kernel));
        bool is_one_instance = &kern_fun == &gpflash::kernel::kernel_by_id(static_cast<KernelId>(i_kernel));
        for (int i_other = 0; i_other < i_kernel; ++i_other)
            is_one_instance =
                    is_one_instance && &kern_fun != &gpflash::kernel::kernel_by_id(static_cast<KernelId>(i_other));
        if (!is_one_instance && first_shared_instance_id < 0) first_shared_instance_id = i_kernel;
    }
    std::snprintf(detail, sizeof(detail), "first failing id %d", first_shared_instance_id);
    pass = report("one instance per kernel, distinct across kernels", first_shared_instance_id < 0, detail) && pass;

    // End is a bound, not a kernel, so resolving it is an error rather than one more kernel.
    pass = report("End is not a kernel", gpflash_test::rejects([] { gpflash::kernel::kernel_by_id(KernelId::End); }))
            && pass;

    // Exactly one name per kernel: any other spelling is unknown, including plausible aliases.
    const char* first_accepted_alias = nullptr;
    for (const char* unknown_name : {"rbf", "mat52", "rq", "gaussian_process", "not_a_kernel", ""}) {
        const bool is_rejected = gpflash_test::rejects([&] { gpflash::kernel::parse_kernel_id(unknown_name); });
        if (!is_rejected && !first_accepted_alias) first_accepted_alias = unknown_name;
    }
    std::snprintf(
            detail,
            sizeof(detail),
            "first accepted alias \"%s\"",
            first_accepted_alias ? first_accepted_alias : "(none)");
    pass = report("only the one name per kernel parses", !first_accepted_alias, detail) && pass;

    return pass;
}

}  // namespace

int main() {
    std::printf("== GpFlash kernel contract ==\n");
    bool ok = true;

    // The sweep walks the registry, so a kernel added to GPFLASH_KERNEL_LIST is covered without editing this.
    for (int i_kernel = 0; i_kernel < gpflash::kernel::N_KERNEL_ID; ++i_kernel) {
        const KernelBase& kern_fun = gpflash::kernel::kernel_by_id(static_cast<KernelId>(i_kernel));
        ok &= test_kernel_self_consistency(kern_fun);
        if (kern_fun.is_stationary()) {
            ok &= test_factors_are_derivatives(kern_fun);
            ok &= test_kern_common_ratios(kern_fun);
        }
        if (kern_fun.is_f_grad_capable()) {
            ok &= test_pair_terms(kern_fun, /*mirror_sign_vec=*/arma::vec{});
            ok &= test_pair_terms(kern_fun, {-1.0, 1.0, -1.0, 1.0});
            ok &= test_input_runs(kern_fun);
        }
    }

    std::printf("\n");
    ok &= test_kernel_id_mapping();

    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return ok ? 0 : 1;
}
