// Fits the same few points twice, from their values alone and with their gradients, and compares the predictions.
#include <armadillo>
#include <cmath>
#include <cstdio>

#include "gpflash/optimization/HpOptimizer.hpp"

namespace {

arma::vec eval_target(const arma::mat& X_mat) {
    return arma::sin(5.0 * X_mat.row(0).t()) % arma::cos(3.0 * X_mat.row(1).t());
}

// (n_dim, n_point), one gradient per column.
arma::mat eval_target_grad(const arma::mat& X_mat) {
    const arma::rowvec angle_0_vec = 5.0 * X_mat.row(0), angle_1_vec = 3.0 * X_mat.row(1);
    arma::mat grad_mat(arma::size(X_mat));
    grad_mat.row(0) = 5.0 * arma::cos(angle_0_vec) % arma::cos(angle_1_vec);
    grad_mat.row(1) = -3.0 * arma::sin(angle_0_vec) % arma::sin(angle_1_vec);
    return grad_mat;
}

double calc_rmse(const gpflash::TrainingData& train_data, const arma::mat& X_post_mat) {
    const gpflash::GpPosterior posterior = gpflash::fit_and_make_posterior(train_data, gpflash::OptzOptions());
    const arma::vec error_vec = posterior.eval(X_post_mat).mean_post_vec - eval_target(X_post_mat);
    return std::sqrt(arma::mean(arma::square(error_vec)));
}

}  // namespace

int main() {
    arma::arma_rng::set_seed(1);
    const arma::mat X_post_mat = arma::randu<arma::mat>(2, 500);

    gpflash::TrainingData train_data;  // noise-free by default
    train_data.X_ndim_ntrain_mat = arma::randu<arma::mat>(2, 15);
    train_data.f_val_train_vec = eval_target(train_data.X_ndim_ntrain_mat);
    std::printf("RMSE from 15 values:                  %.4f\n", calc_rmse(train_data, X_post_mat));

    train_data.f_grad_train_ndimwder_ntrainwder_mat = eval_target_grad(train_data.X_ndim_ntrain_mat);
    std::printf("RMSE from 15 values and 15 gradients: %.4f\n", calc_rmse(train_data, X_post_mat));
    return 0;
}
