/**
 * RandomDraw.hpp -- draws from std::mt19937_64 that are the same on every platform.
 *
 * std::normal_distribution and the other standard distributions differ between standard libraries, so a seed would
 * give different samples on each. These build every draw from the generator's raw 64-bit output, which the standard
 * fixes, so a seed gives the same draws everywhere, up to the rounding of std::log, std::cos and std::pow.
 */
#pragma once

#include <armadillo>  // arma::datum::pi
#include <cmath>      // std::sqrt, std::log, std::cos, std::ldexp, std::pow
#include <cstdint>    // std::uint64_t
#include <limits>     // std::numeric_limits
#include <random>     // std::mt19937_64

namespace gpflash {
namespace detail {

constexpr int RANDOM_DRAW_N_SIGNIFICAND_BIT = 53;  // a double holds every integer below 2^53 exactly

// A draw's top 53 bits, as many as a double holds exactly, times 2^-53: a uniform in [0, 1). The low bits, which a
// double cannot hold, are dropped.
inline double draw_uniform_val(std::mt19937_64& rng) {
    constexpr int n_dropped_bit = 64 - RANDOM_DRAW_N_SIGNIFICAND_BIT;
    const double uniform_step = std::ldexp(1.0, -RANDOM_DRAW_N_SIGNIFICAND_BIT);  // 2^-53, the uniforms' spacing
    return static_cast<double>(static_cast<std::uint64_t>(rng()) >> n_dropped_bit) * uniform_step;
}

// Uniform integer in [0, n_bound), n_bound >= 1, by rejection: draws at or above the largest multiple of n_bound
// that fits are redrawn, so there is no modulo bias. How many draws a call consumes varies with the values drawn,
// but the sequence decides it, so every platform consumes the same draws.
inline std::uint64_t draw_index_below_portable(std::mt19937_64& rng, const std::uint64_t n_bound) {
    const std::uint64_t draw_max = std::numeric_limits<std::uint64_t>::max();
    const std::uint64_t accept_limit = draw_max - draw_max % n_bound;  // a multiple of n_bound
    std::uint64_t draw = static_cast<std::uint64_t>(rng());
    while (draw >= accept_limit) draw = static_cast<std::uint64_t>(rng());
    return draw % n_bound;
}

// One standard normal from two draws of rng, by Box-Muller's cosine branch. Separate statements, as argument
// evaluation order is unspecified.
inline double draw_std_normal_val(std::mt19937_64& rng) {
    // In (0, 1], so its log is finite: one step up from [0, 1), exactly, since both terms are multiples of 2^-53.
    const double u_radius = draw_uniform_val(rng) + std::ldexp(1.0, -RANDOM_DRAW_N_SIGNIFICAND_BIT);
    // In [0, 1).
    const double u_angle = draw_uniform_val(rng);
    return std::sqrt(-2.0 * std::log(u_radius)) * std::cos(2.0 * arma::datum::pi * u_angle);
}

// One draw from the gamma distribution of this shape and rate 1, by Marsaglia and Tsang's method, which needs only
// normals and uniforms. A shape below 1 draws at shape + 1 and scales by u^(1 / shape).
inline double draw_gamma_val(std::mt19937_64& rng, const double shape) {
    if (shape < 1.0) {
        const double gamma_val = draw_gamma_val(rng, shape + 1.0);
        // In (0, 1], so the power is finite.
        const double u_val = 1.0 - draw_uniform_val(rng);
        return gamma_val * std::pow(u_val, 1.0 / shape);
    }
    const double d_val = shape - 1.0 / 3.0;
    const double c_val = 1.0 / std::sqrt(9.0 * d_val);
    while (true) {
        const double z_val = draw_std_normal_val(rng);
        const double v_root = 1.0 + c_val * z_val;
        if (v_root <= 0.0) continue;
        const double v_val = v_root * v_root * v_root;
        const double u_val = 1.0 - draw_uniform_val(rng);  // in (0, 1]
        if (std::log(u_val) < 0.5 * z_val * z_val + d_val - d_val * v_val + d_val * std::log(v_val))
            return d_val * v_val;
    }
}

}  // namespace detail
}  // namespace gpflash
