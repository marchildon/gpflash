/**
 * PosteriorBuildOptions.hpp -- how a posterior is built, beside the ModelOptions that define the model. A fit reads
 * none of these.
 */
#pragma once

#include "gpflash/core/Errors.hpp"  // check_non_negative_count

namespace gpflash {

struct PosteriorBuildOptions {
    // The most observations the posterior may be conditioned on (GpPosterior::condition_on_observations) with kappa
    // <= cond_max kept, when the noise is preconditioned with K or each observation has the training's one noise
    // variance. Each adds one row, raising lambda_max of the unit-diagonal matrix by at most 1, so the nugget is sized
    // for that many more rows, and the factor gets room for them. 0, the default, gives the fit's nugget and no room.
    int n_post_cond_obs_max = 0;
};

namespace detail {

inline void check_posterior_build_options(const PosteriorBuildOptions& post_build_opts, const char* caller) {
    check_non_negative_count(post_build_opts.n_post_cond_obs_max, "PosteriorBuildOptions::n_post_cond_obs_max", caller);
}

}  // namespace detail
}  // namespace gpflash
