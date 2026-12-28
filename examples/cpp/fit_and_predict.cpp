// Fits a Gaussian process to noisy samples of a function, estimating the noise, and predicts at new points.
#include <armadillo>
#include <cmath>
#include <cstdio>

#include "gpflash/GpFlash.hpp"

namespace {

// The function to learn, at one point per column.
arma::vec eval_target(const arma::mat& X_mat) {
    return arma::sin(3.0 * X_mat.row(0).t()) + arma::square(X_mat.row(1).t());
}

}  // namespace

int main() {
    const arma::uword n_dim = 2, n_train = 80, n_post = 200;
    const double noise_stddev = 0.05;
    arma::arma_rng::set_seed(0);

    gpflash::TrainingData train_data;
    train_data.X_ndim_ntrain_mat = arma::randu<arma::mat>(n_dim, n_train);
    train_data.f_val_train_vec =
            eval_target(train_data.X_ndim_ntrain_mat) + noise_stddev * arma::randn<arma::vec>(n_train);
    train_data.sig2_f_val = gpflash::NoiseSpec::estimated();  // unknown, so the fit estimates it

    // The Matern 5/2 kernel and a constant mean, unless OptzOptions::model_options says otherwise.
    const gpflash::MllOptzResult mll_optz_result = gpflash::select_hp_with_max_mll(train_data, gpflash::OptzOptions());
    const gpflash::GpPosterior posterior = gpflash::make_posterior_from_fit(train_data, mll_optz_result);

    const arma::mat X_post_mat = arma::randu<arma::mat>(n_dim, n_post);
    const gpflash::PosteriorResult posterior_result = posterior.eval(X_post_mat);
    const arma::vec error_vec = posterior_result.mean_post_vec - eval_target(X_post_mat);
    const arma::vec stddev_vec = arma::sqrt(posterior_result.var_post_vec);
    const arma::uvec idx_within_vec = arma::find(arma::abs(error_vec) <= 2.0 * stddev_vec);

    std::printf(
            "noise standard deviation: %.3f estimated, %.3f true\n",
            std::sqrt(mll_optz_result.hp_val_struct.hp_sig2_f_val),
            noise_stddev);
    std::printf("prediction error (RMSE): %.4f\n", std::sqrt(arma::mean(arma::square(error_vec))));
    std::printf(
            "predictions within two standard deviations: %.0f%%\n",
            100.0 * static_cast<double>(idx_within_vec.n_elem) / static_cast<double>(n_post));
    return 0;
}
