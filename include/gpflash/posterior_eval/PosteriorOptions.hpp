/**
 * Which parts of a posterior query to compute, and whether to check its query points.
 */
#pragma once

namespace gpflash {

// One flag per PosteriorResult field, independently selectable, then what the variance includes, and whether the points
// are checked. Either variance quantity pays the triangular solve and the two gradients share one pass; unselected work
// is skipped, not discarded.
struct PosteriorOptions {
    // The values, both on by default.
    bool return_mean = true;
    bool return_var = true;

    // Their derivatives with respect to the query point, off by default. The variance's costs a further solve.
    bool return_mean_grad = false;
    bool return_var_grad = false;

    // Add the mean model variance, the uncertainty in the fitted mean model weights, to the variance and its gradient,
    // as universal Kriging does (PosteriorEval.hpp). Off by default, which treats the weights as known. Costs
    // O(n_train n_basis) per query. Refused by a conditioned posterior and by one loaded from a format 1.0 cache file,
    // or a file saved again from one, unless the mean model has no weights, which leave the term zero.
    bool include_mean_model_var = false;

    // Adds the noise variance, sig2_f_val or hp_sig2_f_val, for the variance of a new measurement f(x) + eps rather
    // than of the target function f(x). The mean and the gradients do not change. Refused where the noise was given per
    // training point, which does not give it at x.
    bool include_noise = false;

    // Whether to refuse a query with a coordinate that is not finite, on by default. Cleared, such a point is evaluated
    // and every field it fills is NaN, so a batch holding one still returns the rest. The row count is always checked,
    // since a wrong one would read out of bounds.
    bool check_query_finite = true;
};

namespace detail {

// Whether no quantity was asked for. Not an error: a query then returns an empty PosteriorResult, which is what every
// field already means when its flag is clear. Asked after the query points' checks, so a wrong row count still raises.
inline bool is_empty_request(const PosteriorOptions& post_opts) {
    return !post_opts.return_mean && !post_opts.return_var && !post_opts.return_mean_grad && !post_opts.return_var_grad;
}

}  // namespace detail
}  // namespace gpflash
