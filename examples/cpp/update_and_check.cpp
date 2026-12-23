// Adds observations to a posterior without a refit, and checks the model by leaving each point out in turn.
#include <armadillo>
#include <cmath>
#include <cstdio>

#include "gpflash/optimization/HpOptimizer.hpp"

namespace {

gpflash::TrainingData make_data(const arma::uword n_point) {
    gpflash::TrainingData data;
    data.X_ndim_ntrain_mat = arma::randu<arma::mat>(1, n_point);
    data.f_val_train_vec = arma::sin(6.0 * data.X_ndim_ntrain_mat.row(0).t()) + 0.05 * arma::randn<arma::vec>(n_point);
    data.sig2_f_val = 0.05 * 0.05;  // the noise variance, known here
    return data;
}

double calc_mean_var(const gpflash::GpPosterior& posterior) {
    const arma::mat X_post_mat = arma::linspace<arma::rowvec>(0.0, 1.0, 101);
    return arma::mean(posterior.eval(X_post_mat).var_post_vec);
}

}  // namespace

int main() {
    arma::arma_rng::set_seed(2);
    const gpflash::GpPosterior posterior = gpflash::fit_and_make_posterior(make_data(15), gpflash::OptzOptions());

    // The standardized residuals of a good model behave as standard normal draws.
    const gpflash::LeaveOneOutResult leave_one_out_result = posterior.calc_leave_one_out();
    std::printf(
            "standardized leave-one-out residuals: RMS %.2f, largest %.2f\n",
            std::sqrt(arma::mean(arma::square(leave_one_out_result.standardized_residual_vec))),
            arma::abs(leave_one_out_result.standardized_residual_vec).max());

    // The hyperparameters stay as fitted: only the factorization is extended.
    const gpflash::GpPosterior updated_posterior = posterior.condition_on_observations(make_data(10));
    std::printf(
            "mean posterior variance: %.2e with 15 points, %.2e with 10 more\n",
            calc_mean_var(posterior),
            calc_mean_var(updated_posterior));
    return 0;
}
