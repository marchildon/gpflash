/**
 * XSpread.hpp -- the spread s_d of each input dimension that the fit searches hp_gamma_d relative to
 * (OptzOptions::x_spread_method and x_scale_vec), and the unit it gives each entry of the optimizer's vector.
 *
 * The kernel reads the inputs only through Ydot = hp_gamma .* (X - x_center), so the inputs divided by s with hp_gamma
 * times s are the same model. Searching ln(hp_gamma_d s_d) rather than ln(hp_gamma_d) is therefore a fit on inputs
 * scaled by their spread, without scaling them: the data, the model and every result stay in the inputs' units, and
 * only the search region, the length-scale prior and the optimizer's coordinates read s_d.
 *
 * Each method is divided by its value for a standard normal, so it equals the standard deviation for normally
 * distributed points. With Phi^-1 the standard normal's quantile function, those values are Phi^-1(0.95) -
 * Phi^-1(0.05) = 2 Phi^-1(0.95) for the percentile range and Phi^-1(0.75) for the median absolute deviation.
 */
#pragma once

#include <armadillo>  // arma::vec, arma::rowvec, arma::sort, arma::median, arma::stddev, arma::log
#include <cmath>      // std::floor

#include "gpflash/core/Errors.hpp"                             // is_finite_val
#include "gpflash/optimization/search_space/HpOptzLayout.hpp"  // HpOptzLayout, fill_hp_block_inplace
#include "gpflash/optimization/search_space/OptzOptions.hpp"   // XSpreadMethod, resolve_x_spread_method

namespace gpflash {
namespace detail {

constexpr double X_SPREAD_PERCENTILE_LO = 0.05;
constexpr double X_SPREAD_PERCENTILE_HI = 0.95;
// 2 Phi^-1(X_SPREAD_PERCENTILE_HI), the standard normal's 5th to 95th percentile range.
constexpr double X_SPREAD_PERCENTILE_RANGE_PER_STDDEV = 3.289707253902945;
// Phi^-1(0.75), the standard normal's median absolute deviation: half of |z| lies below it.
constexpr double X_SPREAD_MAD_PER_STDDEV = 0.6744897501960817;

// The p-th quantile of sorted values, interpolated linearly between the two nearest, as numpy's default.
inline double calc_sorted_quantile_val(const arma::vec& sorted_vec, const double p) {
    const double pos = p * static_cast<double>(sorted_vec.n_elem - 1);
    const arma::uword i_lo = static_cast<arma::uword>(std::floor(pos));
    if (i_lo + 1 >= sorted_vec.n_elem) return sorted_vec(sorted_vec.n_elem - 1);
    const double frac = pos - static_cast<double>(i_lo);
    return sorted_vec(i_lo) + frac * (sorted_vec(i_lo + 1) - sorted_vec(i_lo));
}

// One dimension's spread by the method, before the fallbacks: 0 where the method finds none.
inline double calc_x_spread_method_val(const arma::rowvec& x_centered_rowvec, const XSpreadMethod x_spread_method) {
    switch (x_spread_method) {
        case XSpreadMethod::StdDev:
            return arma::stddev(x_centered_rowvec);
        case XSpreadMethod::PercentileRange: {
            const arma::vec sorted_vec = arma::sort(x_centered_rowvec.t());
            return (calc_sorted_quantile_val(sorted_vec, X_SPREAD_PERCENTILE_HI)
                    - calc_sorted_quantile_val(sorted_vec, X_SPREAD_PERCENTILE_LO))
                    / X_SPREAD_PERCENTILE_RANGE_PER_STDDEV;
        }
        case XSpreadMethod::Mad: {
            const double median_val = arma::median(x_centered_rowvec);
            return arma::median(arma::abs(x_centered_rowvec - median_val)) / X_SPREAD_MAD_PER_STDDEV;
        }
        case XSpreadMethod::Auto:  // resolved by the caller
        case XSpreadMethod::None:
        case XSpreadMethod::End:
            break;
    }
    return 0.0;
}

// s_d for every dimension, (n_dim), or empty where hp_gamma is searched in the inputs' units: x_scale_vec if set,
// otherwise the method's value, falling back to the standard deviation where that is 0 and to 1 where both are. The
// kernel's center is subtracted first, as for the default start (OptzRegion.hpp), so the roundoff of a large offset
// does not reach the spread.
inline arma::vec calc_x_spread_vec(
        const arma::mat& X_ndim_ntrain_mat,
        const arma::vec& x_center_vec,
        const OptzOptions& optz_opts,
        const char* caller) {
    const arma::uword n_dim = X_ndim_ntrain_mat.n_rows;
    check_x_spread_options(optz_opts, static_cast<int>(n_dim), caller);
    if (!optz_opts.x_scale_vec.is_empty()) {
        if (optz_opts.x_scale_vec.n_elem == n_dim) return optz_opts.x_scale_vec;
        return arma::vec(n_dim).fill(optz_opts.x_scale_vec(0));
    }
    const XSpreadMethod x_spread_method = resolve_x_spread_method(optz_opts);
    if (x_spread_method == XSpreadMethod::None) return arma::vec();

    arma::vec x_spread_vec(n_dim);
    for (arma::uword i_dim = 0; i_dim < n_dim; ++i_dim) {
        const arma::rowvec x_centered_rowvec = X_ndim_ntrain_mat.row(i_dim) - x_center_vec(i_dim);
        double x_spread = calc_x_spread_method_val(x_centered_rowvec, x_spread_method);
        if (!(x_spread > 0.0 && is_finite_val(x_spread))) x_spread = arma::stddev(x_centered_rowvec);
        if (!(x_spread > 0.0 && is_finite_val(x_spread))) x_spread = 1.0;
        x_spread_vec(i_dim) = x_spread;
    }
    return x_spread_vec;
}

// The unit of each entry of the optimizer's vector, as its logarithm: ln(s_d) for a searched hp_gamma component, 0
// for every other entry. Empty where x_spread_vec is: every entry in its natural units.
// x_spread_vec has the spread of each hp_gamma entry's input, (n_hp_gamma).
inline arma::vec calc_ln_hp_unit_vec(const HpOptzLayout& hp_optz_layout, const arma::vec& x_spread_vec) {
    if (x_spread_vec.is_empty()) return arma::vec();
    arma::vec ln_hp_unit_vec(hp_optz_layout.n_hp_optz(), arma::fill::zeros);
    fill_hp_block_inplace(hp_optz_layout, HpBlock::Gamma, arma::log(x_spread_vec), ln_hp_unit_vec);
    return ln_hp_unit_vec;
}

}  // namespace detail
}  // namespace gpflash
