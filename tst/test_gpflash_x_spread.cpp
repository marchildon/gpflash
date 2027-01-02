// The spread of the inputs the fit searches hp_gamma relative to (OptzOptions::x_spread_method and x_scale_vec,
// XSpread.hpp). What this file asserts, each behavior in its own function:
//
//   1) scale_invariance       with each method, and with x_scale_vec, the fit of inputs scaled per dimension by 2^13
//                             and 2^-13 is at least as good as the unscaled fit's optimum carried over to them, whose
//                             objective is the unscaled one's, a prior's included; no hp_gamma ends on a bound
//   2) off_hits_bound         the same scaled fit with the option off leaves hp_gamma on a bound, so test 1 can fail
//   3) spread_per_method      each method's value on evenly spaced points, written out; the fallbacks for a tied and
//                             a constant dimension; an outlier leaves the percentile range and the MAD unchanged and
//                             moves the standard deviation; x_scale_vec is taken in its place, broadcast from one entry
//   4) region_records_spread  the fit's region holds the spread and each entry's unit; off, both are empty
//   5) user_values_in_units   with every hp_gamma fixed the fit is the one with the option off, bit for bit, and a
//                             hp_val_init_struct start is taken as given, in the inputs' units
//   6) prior_on_scaled        the fit's log prior is length_scale_prior's at the length scale divided by the spread
//   7) auto_method            Auto, the default, is the standard deviation with the default options, and none once a
//                             bound or start of hp_gamma or length_scale_prior is set or use_bounds is cleared; it
//                             takes an x_scale_vec beside it
//   8) x_spread_refusals      x_scale_vec of the wrong length, not positive, not finite or beside a method,
//                             and a method outside the enum
#include <armadillo>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>

#include "GpFlashTestSupport.hpp"
#include "gpflash/optimization/HpOptimizer.hpp"           // select_hp_with_max_mll
#include "gpflash/optimization/MllOptzObjective.hpp"      // MllOptzObjective
#include "gpflash/optimization/search_space/XSpread.hpp"  // calc_x_spread_vec, calc_ln_hp_unit_vec

using gpflash::HpPrior;
using gpflash::HpPriorKind;
using gpflash::XSpreadMethod;
using gpflash::kernel::KernelId;
using gpflash_test::draw_normal;
using gpflash_test::format_err;
using gpflash_test::kTolAltPath;
using gpflash_test::rejects;
using gpflash_test::report;

namespace {

constexpr int kNdim = 2;
constexpr int kNtrain = 20;
constexpr double kSig2FVal = 0.01;
// Powers of two, so the scaled inputs, their center and their spread are the unscaled ones scaled exactly.
const arma::vec kScaleVec = {std::ldexp(1.0, 13), std::ldexp(1.0, -13)};
// The scaled fit may end anywhere on the objective's flat top: how far below the carried-over optimum it may stop,
// relative to the objective, from the optimizer's relative tolerances.
constexpr double kTolOptimum = 1e-6;

gpflash::TrainingData make_train_data(const unsigned seed) {
    std::mt19937_64 rng(seed);
    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat.set_size(kNdim, kNtrain);
    for (double& x_val : train_data.X_ndim_ntrain_mat) x_val = draw_normal(rng);
    train_data.f_val_train_vec =
            arma::sin(train_data.X_ndim_ntrain_mat.row(0).t()) + 0.5 * train_data.X_ndim_ntrain_mat.row(1).t();
    train_data.sig2_f_val = kSig2FVal;
    return train_data;
}

gpflash::TrainingData scale_inputs(const gpflash::TrainingData& train_data, const arma::vec& scale_vec) {
    gpflash::TrainingData scaled_data = train_data;
    scaled_data.X_ndim_ntrain_mat.each_col() %= scale_vec;
    return scaled_data;
}

gpflash::OptzOptions make_optz_opts(const XSpreadMethod x_spread_method, const bool has_prior) {
    gpflash::OptzOptions optz_opts;
    optz_opts.model_options.kernel_spec = KernelId::Matern52;
    optz_opts.x_spread_method = x_spread_method;
    if (has_prior) optz_opts.length_scale_prior = HpPrior::log_normal(/*ln_mean=*/std::log(2.0), /*ln_stddev=*/0.5);
    return optz_opts;
}

const char* method_name(const XSpreadMethod x_spread_method) {
    switch (x_spread_method) {
        case XSpreadMethod::Auto:
            return "auto";
        case XSpreadMethod::None:
            return "none";
        case XSpreadMethod::StdDev:
            return "std_dev";
        case XSpreadMethod::PercentileRange:
            return "percentile_range";
        case XSpreadMethod::Mad:
            return "mad";
        case XSpreadMethod::End:
            break;
    }
    return "?";
}

// The objective at ln_hp_optz_vec, built as the fit builds it.
double calc_objective_val(
        const gpflash::TrainingData& train_data,
        const gpflash::OptzOptions& optz_opts,
        const arma::vec& ln_hp_optz_vec) {
    const gpflash::detail::MllOptzObjective optz_objective(train_data, optz_opts, "test");
    return optz_objective.calc_objective_eval(ln_hp_optz_vec, /*eval_grad=*/false).objective_val;
}

bool has_hp_gamma_on_bound(const gpflash::MllOptzResult& mll_optz_result) {
    const arma::uvec at_bound_flags_vec = mll_optz_result.calc_at_bound_flags_vec(mll_optz_result.idx_best());
    return arma::any(at_bound_flags_vec.head(kNdim));
}

// 1) The fit of the scaled inputs against the unscaled optimum carried over to them: hp_gamma / scale.
// x_scale_vec_unscaled, where not empty, is the x_scale_vec of the unscaled fit, and the scaled fit's is it times the
// scale.
bool check_scale_invariance(
        const std::string& name, gpflash::OptzOptions optz_opts, const arma::vec& x_scale_vec_unscaled) {
    const gpflash::TrainingData train_data = make_train_data(11);
    const gpflash::TrainingData scaled_data = scale_inputs(train_data, kScaleVec);

    optz_opts.x_scale_vec = x_scale_vec_unscaled;
    const gpflash::MllOptzResult unscaled_result = gpflash::select_hp_with_max_mll(train_data, optz_opts);
    gpflash::OptzOptions scaled_optz_opts = optz_opts;
    if (!x_scale_vec_unscaled.is_empty()) scaled_optz_opts.x_scale_vec = x_scale_vec_unscaled % kScaleVec;
    const gpflash::MllOptzResult scaled_result = gpflash::select_hp_with_max_mll(scaled_data, scaled_optz_opts);

    const arma::vec ln_hp_carried_vec = unscaled_result.multistart_result.ln_hp_vec(unscaled_result.idx_best())
            - gpflash::detail::calc_ln_hp_unit_vec(unscaled_result.hp_optz_layout(), kScaleVec);
    const double objective_unscaled_val = -unscaled_result.mll_plus_ln_prior();
    const double objective_carried_val = calc_objective_val(scaled_data, scaled_optz_opts, ln_hp_carried_vec);
    const double objective_scale = 1.0 + std::abs(objective_unscaled_val);

    // The carried-over point is the same model, so only rounding separates the two objectives.
    const double carried_err = std::abs(objective_carried_val - objective_unscaled_val) / objective_scale;
    // Positive where the scaled fit is worse than the carried-over optimum.
    const double shortfall = (-scaled_result.mll_plus_ln_prior() - objective_carried_val) / objective_scale;
    const bool pass = carried_err <= kTolAltPath && shortfall <= kTolOptimum && !has_hp_gamma_on_bound(scaled_result)
            && !has_hp_gamma_on_bound(unscaled_result);

    char detail[160];
    std::snprintf(
            detail,
            sizeof(detail),
            "carried %s (tol %.0e), shortfall %s (tol %.0e)",
            format_err(carried_err).c_str(),
            kTolAltPath,
            format_err(shortfall).c_str(),
            kTolOptimum);
    return report(name.c_str(), pass, detail);
}

bool test_scale_invariance() {
    bool ok = true;
    for (const bool has_prior : {false, true}) {
        const std::string suffix = has_prior ? " with prior" : "";
        for (const XSpreadMethod x_spread_method :
             {XSpreadMethod::StdDev, XSpreadMethod::PercentileRange, XSpreadMethod::Mad})
            ok &= check_scale_invariance(
                    std::string("scale_invariance: ") + method_name(x_spread_method) + suffix,
                    make_optz_opts(x_spread_method, has_prior),
                    arma::vec());
        ok &= check_scale_invariance(
                "scale_invariance: x_scale_vec" + suffix,
                make_optz_opts(XSpreadMethod::None, has_prior),
                arma::vec(kNdim, arma::fill::ones));
    }
    return ok;
}

// 2) Without the option, the scaled inputs need hp_gamma outside its default bounds.
bool test_off_hits_bound(const char* name) {
    const gpflash::TrainingData scaled_data = scale_inputs(make_train_data(11), kScaleVec);
    const gpflash::MllOptzResult mll_optz_result =
            gpflash::select_hp_with_max_mll(scaled_data, make_optz_opts(XSpreadMethod::None, false));
    return report(name, has_hp_gamma_on_bound(mll_optz_result));
}

arma::vec calc_spread_vec(const arma::mat& X_ndim_ntrain_mat, const gpflash::OptzOptions& optz_opts) {
    const arma::vec x_center_vec = arma::median(X_ndim_ntrain_mat, 1);
    return gpflash::detail::calc_x_spread_vec(X_ndim_ntrain_mat, x_center_vec, optz_opts, "test");
}

gpflash::OptzOptions make_spread_opts(const XSpreadMethod x_spread_method) {
    gpflash::OptzOptions optz_opts;
    optz_opts.x_spread_method = x_spread_method;
    return optz_opts;
}

// 3) Row 0 is 0, 1, ..., 100: its 5th and 95th percentiles are 5 and 95 and its MAD 25. Row 1 is tied, 0 but for one
// 5 among 40, where the percentile range and the MAD are 0 and the standard deviation is taken. Row 2 is constant,
// where every spread is 0 and 1 is taken.
bool test_spread_per_method(const char* name) {
    const arma::uword n_point = 101;
    arma::mat X_ndim_ntrain_mat(3, n_point, arma::fill::zeros);
    X_ndim_ntrain_mat.row(0) = arma::regspace<arma::rowvec>(0.0, 100.0);
    X_ndim_ntrain_mat(1, 0) = 5.0;
    X_ndim_ntrain_mat.row(2).fill(3.0);
    const double stddev_row0 = arma::stddev(X_ndim_ntrain_mat.row(0));
    const double stddev_row1 = arma::stddev(X_ndim_ntrain_mat.row(1));

    const arma::vec std_dev_vec = calc_spread_vec(X_ndim_ntrain_mat, make_spread_opts(XSpreadMethod::StdDev));
    const arma::vec percentile_vec =
            calc_spread_vec(X_ndim_ntrain_mat, make_spread_opts(XSpreadMethod::PercentileRange));
    const arma::vec mad_vec = calc_spread_vec(X_ndim_ntrain_mat, make_spread_opts(XSpreadMethod::Mad));
    const arma::vec none_vec = calc_spread_vec(X_ndim_ntrain_mat, make_spread_opts(XSpreadMethod::None));

    const arma::vec std_dev_ref_vec = {stddev_row0, stddev_row1, 1.0};
    const arma::vec percentile_ref_vec = {
            90.0 / gpflash::detail::X_SPREAD_PERCENTILE_RANGE_PER_STDDEV, stddev_row1, 1.0};
    const arma::vec mad_ref_vec = {25.0 / gpflash::detail::X_SPREAD_MAD_PER_STDDEV, stddev_row1, 1.0};
    double method_err = gpflash_test::rel_err(std_dev_vec, std_dev_ref_vec);
    method_err = std::max(method_err, gpflash_test::rel_err(percentile_vec, percentile_ref_vec));
    method_err = std::max(method_err, gpflash_test::rel_err(mad_vec, mad_ref_vec));

    // The largest point moved far out: the 95th percentile and the median deviation are not at it.
    arma::mat outlier_mat = X_ndim_ntrain_mat;
    outlier_mat(0, n_point - 1) = 1e6;
    const arma::vec percentile_outlier_vec =
            calc_spread_vec(outlier_mat, make_spread_opts(XSpreadMethod::PercentileRange));
    const arma::vec mad_outlier_vec = calc_spread_vec(outlier_mat, make_spread_opts(XSpreadMethod::Mad));
    const arma::vec std_dev_outlier_vec = calc_spread_vec(outlier_mat, make_spread_opts(XSpreadMethod::StdDev));
    const bool is_robust = percentile_outlier_vec(0) == percentile_vec(0) && mad_outlier_vec(0) == mad_vec(0)
            && std_dev_outlier_vec(0) > 100.0 * std_dev_vec(0);

    // x_scale_vec, broadcast from one entry or taken as given.
    gpflash::OptzOptions scale_opts;
    scale_opts.x_scale_vec = {7.0};
    const arma::vec broadcast_vec = calc_spread_vec(X_ndim_ntrain_mat, scale_opts);
    scale_opts.x_scale_vec = {2.0, 3.0, 4.0};
    const arma::vec given_vec = calc_spread_vec(X_ndim_ntrain_mat, scale_opts);
    const bool is_scale_taken = arma::all(broadcast_vec == 7.0) && arma::all(given_vec == scale_opts.x_scale_vec);

    const bool pass = method_err <= gpflash_test::kTolExact && none_vec.is_empty() && is_robust && is_scale_taken;
    char detail[96];
    std::snprintf(
            detail, sizeof(detail), "method %s (tol %.0e)", format_err(method_err).c_str(), gpflash_test::kTolExact);
    return report(name, pass, detail);
}

// 4) The fit records the spread its objective read, and each entry's unit; off, neither.
bool test_region_records_spread(const char* name) {
    const gpflash::TrainingData train_data = make_train_data(12);
    const gpflash::OptzOptions on_opts = make_optz_opts(XSpreadMethod::PercentileRange, false);
    const gpflash::MllOptzResult on_result = gpflash::select_hp_with_max_mll(train_data, on_opts);
    const gpflash::MllOptzResult off_result =
            gpflash::select_hp_with_max_mll(train_data, make_optz_opts(XSpreadMethod::None, false));

    const gpflash::detail::MllOptzObjective optz_objective(train_data, on_opts, "test");
    const arma::vec& x_spread_vec = on_result.optz_region.x_spread_vec;
    const bool is_recorded = x_spread_vec.n_elem == kNdim && arma::all(x_spread_vec == optz_objective.x_spread_vec())
            && arma::all(on_result.optz_region.ln_hp_unit_vec
                         == gpflash::detail::calc_ln_hp_unit_vec(on_result.hp_optz_layout(), x_spread_vec));
    const bool is_off_empty =
            off_result.optz_region.x_spread_vec.is_empty() && off_result.optz_region.ln_hp_unit_vec.is_empty();
    return report(name, is_recorded && is_off_empty);
}

// 5) A fixed hp_gamma and a given start are in the inputs' units, whatever the spread.
bool test_user_values_in_units(const char* name) {
    const gpflash::TrainingData train_data = scale_inputs(make_train_data(13), kScaleVec);

    gpflash::OptzOptions off_opts = make_optz_opts(XSpreadMethod::None, false);
    off_opts.hp_gamma.fixed_val_vec = 1.0 / kScaleVec;
    gpflash::OptzOptions on_opts = off_opts;
    on_opts.x_spread_method = XSpreadMethod::Mad;
    const gpflash::MllOptzResult off_result = gpflash::select_hp_with_max_mll(train_data, off_opts);
    const gpflash::MllOptzResult on_result = gpflash::select_hp_with_max_mll(train_data, on_opts);
    const bool is_fixed_same = arma::all(on_result.hp_val_struct.hp_gamma_vec == off_result.hp_val_struct.hp_gamma_vec)
            && on_result.hp_val_struct.hp_sig2_k == off_result.hp_val_struct.hp_sig2_k
            && on_result.mll() == off_result.mll();

    gpflash::OptzOptions init_opts = make_optz_opts(XSpreadMethod::StdDev, false);
    init_opts.hp_val_init_struct.hp_gamma_vec = 0.5 / kScaleVec;
    init_opts.hp_val_init_struct.hp_sig2_k = 1.0;
    const gpflash::MllOptzResult init_result = gpflash::select_hp_with_max_mll(train_data, init_opts);
    const arma::vec ln_hp_init_vec = init_result.multistart_result.ln_hp_init_vec(0);
    const bool is_init_given =
            arma::all(ln_hp_init_vec.head(kNdim) == arma::log(init_opts.hp_val_init_struct.hp_gamma_vec));

    return report(name, is_fixed_same && is_init_given);
}

// 6) The prior reads the length scale in units of the spread: 1 / (hp_gamma_d s_d).
bool test_prior_on_scaled(const char* name) {
    const gpflash::TrainingData train_data = scale_inputs(make_train_data(14), kScaleVec);
    const gpflash::MllOptzResult mll_optz_result =
            gpflash::select_hp_with_max_mll(train_data, make_optz_opts(XSpreadMethod::StdDev, true));

    const HpPrior& hp_prior = mll_optz_result.hp_prior_by_block[static_cast<int>(gpflash::HpBlock::Gamma)];
    const arma::vec ln_len_scaled_vec =
            -arma::log(mll_optz_result.hp_val_struct.hp_gamma_vec % mll_optz_result.optz_region.x_spread_vec);
    // The log-normal density of the length scale l, written out: -ln(l) - z^2 / 2 - ln(sqrt(2 pi) ln_stddev).
    const arma::vec z_vec = (ln_len_scaled_vec - hp_prior.ln_mean) / hp_prior.ln_stddev;
    const double ln_prior_ref = arma::accu(
            -ln_len_scaled_vec - 0.5 * arma::square(z_vec)
            - std::log(hp_prior.ln_stddev * std::sqrt(2.0 * arma::datum::pi)));

    const double prior_err = std::abs(mll_optz_result.ln_prior_val - ln_prior_ref) / (1.0 + std::abs(ln_prior_ref));
    char detail[96];
    std::snprintf(detail, sizeof(detail), "err %s (tol %.0e)", format_err(prior_err).c_str(), kTolAltPath);
    return report(name, prior_err <= kTolAltPath, detail);
}

// 7) What Auto stands for, by the spread the fit records.
bool test_auto_method(const char* name) {
    const gpflash::TrainingData train_data = make_train_data(16);
    const auto calc_fit_spread_vec = [&train_data](gpflash::OptzOptions optz_opts) {
        optz_opts.local_optz.max_evals = 1;  // only the region is read
        return gpflash::select_hp_with_max_mll(train_data, optz_opts).optz_region.x_spread_vec;
    };
    const auto is_same = [](const arma::vec& a_vec, const arma::vec& b_vec) {
        return a_vec.n_elem == b_vec.n_elem && arma::all(a_vec == b_vec);
    };
    gpflash::OptzOptions std_dev_opts;
    std_dev_opts.x_spread_method = XSpreadMethod::StdDev;
    const bool is_std_dev_by_default =
            is_same(calc_fit_spread_vec(gpflash::OptzOptions()), calc_fit_spread_vec(std_dev_opts));

    const auto is_none_after = [&](void (*set_option)(gpflash::OptzOptions&)) {
        gpflash::OptzOptions optz_opts;
        set_option(optz_opts);
        return calc_fit_spread_vec(optz_opts).is_empty();
    };
    const bool is_none_once_set =
            is_none_after([](gpflash::OptzOptions& optz_opts) { optz_opts.hp_gamma.lb_vec = {1e-2}; })
            && is_none_after([](gpflash::OptzOptions& optz_opts) {
                   optz_opts.hp_gamma.ub_vec = {1e2, 1e3};
               })
            && is_none_after([](gpflash::OptzOptions& optz_opts) { optz_opts.hp_gamma.init_val_vec = {0.5}; })
            && is_none_after([](gpflash::OptzOptions& optz_opts) {
                   optz_opts.length_scale_prior = HpPrior::log_normal(/*ln_mean=*/0.0, /*ln_stddev=*/1.0);
               })
            && is_none_after([](gpflash::OptzOptions& optz_opts) { optz_opts.use_bounds = false; });

    gpflash::OptzOptions scale_opts;
    scale_opts.x_scale_vec = {2.0, 3.0};
    const bool is_scale_taken = is_same(calc_fit_spread_vec(scale_opts), scale_opts.x_scale_vec);
    return report(name, is_std_dev_by_default && is_none_once_set && is_scale_taken);
}

// 8) Every malformed spread option is refused up front.
bool test_x_spread_refusals(const char* name) {
    const gpflash::TrainingData train_data = make_train_data(15);
    const auto refuses = [&train_data](const gpflash::OptzOptions& optz_opts) {
        return rejects([&] { gpflash::select_hp_with_max_mll(train_data, optz_opts); });
    };
    gpflash::OptzOptions optz_opts;
    bool pass = true;
    optz_opts.x_scale_vec = {1.0, 2.0, 3.0};
    pass &= refuses(optz_opts);
    optz_opts.x_scale_vec = {1.0, 0.0};
    pass &= refuses(optz_opts);
    optz_opts.x_scale_vec = {-1.0};
    pass &= refuses(optz_opts);
    optz_opts.x_scale_vec = {arma::datum::inf};
    pass &= refuses(optz_opts);
    optz_opts.x_scale_vec = {2.0};
    optz_opts.x_spread_method = XSpreadMethod::StdDev;  // two spreads
    pass &= refuses(optz_opts);
    optz_opts.x_scale_vec.reset();
    optz_opts.x_spread_method = XSpreadMethod::End;
    pass &= refuses(optz_opts);
    return report(name, pass);
}

}  // namespace

int main() {
    std::printf("== GpFlash the spread of the inputs ==\n");
    bool ok = true;
    ok &= test_scale_invariance();
    ok &= test_off_hits_bound("off_hits_bound");
    ok &= test_spread_per_method("spread_per_method");
    ok &= test_region_records_spread("region_records_spread");
    ok &= test_user_values_in_units("user_values_in_units");
    ok &= test_prior_on_scaled("prior_on_scaled");
    ok &= test_auto_method("auto_method");
    ok &= test_x_spread_refusals("x_spread_refusals");
    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return ok ? 0 : 1;
}
