/**
 * PosteriorSample.hpp -- samples of the target function from the posterior, jointly at each group's points.
 *
 * For a group of points with joint posterior mean m and covariance C (JointPosterior.hpp), each sample is
 *
 *     m + L z,   L L^T = C,   z ~ N(0, I)
 *
 * The joint posterior's nugget keeps the factorization possible (JointPosterior.hpp). It costs O(n_joint^3) per group,
 * and the samples O(n_joint^2 n_sample).
 *
 * The standard normals come from std::mt19937_64 by Box-Muller, not from std::normal_distribution, whose output differs
 * between standard libraries, so a seed gives the same samples on every platform, up to the rounding of std::log and
 * std::cos. A caller can pass its own, for common random numbers or quasi-Monte Carlo points.
 */
#pragma once

#include <algorithm>  // std::max
#include <armadillo>
#include <cmath>    // std::sqrt, std::log, std::cos
#include <cstdint>  // std::uint64_t
#include <random>   // std::mt19937_64

#include "gpflash/core/Errors.hpp"                    // ErrorInvalidInput, the checks
#include "gpflash/linear_algebra/BlasLapack.hpp"      // blas::trmm
#include "gpflash/linear_algebra/Cholesky.hpp"        // factorize_chol_inplace
#include "gpflash/posterior_eval/JointPosterior.hpp"  // JointPosteriorEval, JointPosteriorResult

namespace gpflash {

// How a posterior is sampled: the two JointPosteriorOptions that change the covariance sampled from.
struct PosteriorSampleOptions {
    // Add eta_g to each group's covariance, which guarantees its factorization; clear it for the exact covariance.
    bool add_cov_nugget = true;
    // Add the mean model variance, the uncertainty in the mean model weights (PosteriorOptions).
    bool include_mean_model_var = false;
};

namespace detail {

// One standard normal from two draws of rng, by Box-Muller's cosine branch. Each uniform is a draw's top bits, as many
// as a double holds exactly, so it is the same on every platform. Separate statements, as argument evaluation order is
// unspecified.
inline double draw_std_normal_val(std::mt19937_64& rng) {
    constexpr int n_significand_bit = 53;                             // a double holds every integer below 2^53 exactly
    constexpr int n_dropped_bit = 64 - n_significand_bit;             // the draw's low bits, which a double cannot hold
    const double uniform_step = std::ldexp(1.0, -n_significand_bit);  // 2^-53, the spacing of the uniforms
    // In (0, 1], so its log is finite.
    const double u_radius =
            (static_cast<double>(static_cast<std::uint64_t>(rng()) >> n_dropped_bit) + 1.0) * uniform_step;
    // In [0, 1).
    const double u_angle = static_cast<double>(static_cast<std::uint64_t>(rng()) >> n_dropped_bit) * uniform_step;
    return std::sqrt(-2.0 * std::log(u_radius)) * std::cos(2.0 * arma::datum::pi * u_angle);
}

// (n_rows, n_cols, n_slices) standard normals from seed, filled in column-major order.
inline arma::cube calc_std_normal_cube(
        const arma::uword n_rows, const arma::uword n_cols, const arma::uword n_slices, const arma::u64 seed) {
    std::mt19937_64 rng(seed);
    arma::cube std_normal_cube(n_rows, n_cols, n_slices);
    for (arma::uword i_elem = 0; i_elem < std_normal_cube.n_elem; ++i_elem)
        std_normal_cube(i_elem) = draw_std_normal_val(rng);
    return std_normal_cube;
}

inline JointPosteriorOptions to_joint_post_opts(const PosteriorSampleOptions& post_sample_opts) {
    JointPosteriorOptions joint_post_opts;
    joint_post_opts.keep_gradient_data = false;  // samples are not differentiated
    joint_post_opts.add_cov_nugget = post_sample_opts.add_cov_nugget;
    joint_post_opts.include_mean_model_var = post_sample_opts.include_mean_model_var;
    return joint_post_opts;
}

// Each group's samples, (n_joint, n_sample, n_group), from its joint posterior and the standard normals, one slice per
// group of the same shape. The covariances are factorized in place, so the result is taken by value: a caller done
// with it moves it in.
inline arma::cube calc_sample_post_cube(
        JointPosteriorResult joint_post_result, const arma::cube& std_normal_njoint_nsample_ngroup_cube) {
    arma::cube& cov_ngrouppoint_ngrouppoint_ngroup_cube = joint_post_result.cov_ngrouppoint_ngrouppoint_ngroup_cube;
    // The covariance's order is n_joint because sampling has no shared points.
    const arma::uword n_joint = cov_ngrouppoint_ngrouppoint_ngroup_cube.n_rows;
    const arma::uword n_sample = std_normal_njoint_nsample_ngroup_cube.n_cols;

    // sample_post_cube memory: IN z, OUT m + L z, one slice per group.
    arma::cube sample_post_cube = std_normal_njoint_nsample_ngroup_cube;
    for (arma::uword i_group = 0; i_group < cov_ngrouppoint_ngrouppoint_ngroup_cube.n_slices; ++i_group) {
        // cov_mat memory: IN C, OUT its lower Cholesky factor L, a view of the cube's slice.
        arma::mat cov_mat(
                cov_ngrouppoint_ngrouppoint_ngroup_cube.slice_memptr(i_group),
                n_joint,
                n_joint,
                /*copy_aux_mem=*/false,
                /*strict=*/true);
        factorize_chol_inplace(cov_mat, "GpPosterior::calc_sample_post_cube/dpotrf");
        // L z, in place on z: DTRMM reads L's lower triangle alone.
        const arma::blas_int n_row_blas = static_cast<arma::blas_int>(n_joint);
        blas::trmm(
                'L',
                'L',
                'N',
                'N',
                n_row_blas,
                static_cast<arma::blas_int>(n_sample),
                1.0,
                cov_mat.memptr(),
                n_row_blas,
                sample_post_cube.slice_memptr(i_group),
                n_row_blas);
        sample_post_cube.slice(i_group).each_col() += joint_post_result.mean_ngrouppoint_ngroup_mat.col(i_group);
    }
    return sample_post_cube;
}

// The standard normals a caller passes: one per point, sample and group, and finite.
inline void check_std_normal_cube(
        const arma::cube& std_normal_njoint_nsample_ngroup_cube,
        const arma::uword n_joint,
        const arma::uword n_group,
        const char* field_name,
        const char* caller) {
    // Any number of samples, but at least one.
    check_cube_size(
            std_normal_njoint_nsample_ngroup_cube,
            n_joint,
            std::max<arma::uword>(std_normal_njoint_nsample_ngroup_cube.n_cols, 1),
            n_group,
            field_name,
            caller,
            "It is (n_joint, n_sample, n_group), with n_sample >= 1.");
    check_all_finite_vals(std_normal_njoint_nsample_ngroup_cube, field_name, caller);
}

}  // namespace detail
}  // namespace gpflash
