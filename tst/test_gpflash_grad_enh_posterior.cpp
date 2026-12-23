// The posterior of a gradient-enhanced (GE) model through the public entry points, against a dense form written from
// the model's definition and against finite differences. Each behavior in its own function:
//
//    1) dense_post        the mean and variance, with and without noise, and with noise per input
//    2) training_point    with no noise the mean and its derivatives match the data, and the variance is about zero
//    3) post_grad_vs_fd   both gradients against fourth-order differences, with a constant and a degree-2 mean model
//    4) batch_vs_single   the batch and single-query paths agree on all four quantities, and so does the batch taken
//                         in blocks of queries
//    5) cache             a round trip is bitwise and keeps which derivatives there are and their noise; a mean-only
//                         file serves the mean and refuses the variance; other gradient data fails the hash; and a
//                         hand-edited gradient-enhanced file is refused
//    6) joint_post        the means and covariances against the dense form, and the objective's gradient against
//                         differences; points shared by every group against their copies in each
//    7) mean_only         the mean alone, which forms no k_*, matches the mean beside the variance, single and batch,
//                         with blocks of queries over several threads, and at the training points
//    8) mean_grad_only    the mean and its gradient without the variance, which form no k_*, match the full request's,
//                         single and batch, over several blocks and threads; the gradient alone is the same gradient;
//                         and with no noise the gradient reproduces the data's at the training points
//    9) mean_model_var    with include_mean_model_var, the variance and the joint covariance against the dense form's
//                         u_a u_c / Z added, both gradients against differences, with a constant and a degree-2 mean
//                         model, shared points and the nugget, and a cache round trip that keeps it bitwise
//   10) conditioning      a posterior conditioned on values, in two calls with other noise, is the one built from all
//                         the data as partial gradients: its queries and its leave-one-out; also after a cache round
//                         trip that keeps the reserve
//   11) leave_one_out     each point's residual, variance and nugget against the dense form without all of its rows
//   12) unsupported       sample paths are refused, since they read one row per training point
//
// Each runs for the kernels that fit gradients and for symmetry models, with every derivative, those of some points,
// those in some inputs, and some of both, except mean_model_var for an odd symmetry model, which has no constant. Every
// case is a few points.
#include <algorithm>  // std::max of a list
#include <armadillo>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "GpFlashGradEnhTestSupport.hpp"
#include "GpFlashTestSupport.hpp"
#include "gpflash/inputs/KernelId.hpp"                 // KernelId
#include "gpflash/posterior_build/PosteriorBuild.hpp"  // make_posterior, load_posterior_verified
#include "gpflash/posterior_eval/GpPosterior.hpp"      // GpPosterior, load_posterior
#include "gpflash/posterior_eval/PosteriorQuery.hpp"   // detail::eval_precompute_in_blocks

using gpflash_test::build_f_data_vec;
using gpflash_test::build_K_blk_mat;
using gpflash_test::build_K_mat;
using gpflash_test::calc_max_abs_diff;
using gpflash_test::calc_max_err;
using gpflash_test::calc_rel_diff;
using gpflash_test::DerCase;
using gpflash_test::KernelCase;
using gpflash_test::make_kept_row_vec;
using gpflash_test::make_matern_case;
using gpflash_test::make_points;
using gpflash_test::make_sq_exp_case;
using gpflash_test::rejects;
using gpflash_test::report;

namespace {

constexpr double kCondMax = 1e10;
// The dense form's rounding goes with Sigma's condition number, which this leaves well below kTolDense.
constexpr double kCondMaxDense = 1e5;
constexpr double kTolDense = 1e-9;  // the library and the dense form solve in a different order
// The nugget keeps the fit from reaching the data exactly, by an amount proportional to 1 / cond_max: 3e-9 here at
// most, the same on every platform.
constexpr double kTolTrainPoint = 1e3 / kCondMax;
constexpr double kTolFdPost = 1e-7;  // the fourth-order difference's floor
constexpr double kTolBatch = 1e-11;  // the batch and single paths reassociate their sums
// The mean alone takes its squared distances from the polarization identity, which loses eps |ydot|^2 of each where
// k_* takes differences; these points' spread keeps that at the rounding of the reassociated sums, as kTolBatch.
constexpr double kTolMeanOnly = 1e-11;

// The noise variance of the derivatives in each of the two inputs, which make_post_inputs gives the data where it is
// asked for sig2_f_grad = kNoisePerInput. No case here estimates its noise, so no negative value means anything else.
const arma::vec kSig2FGradPerInputVec = {0.01, 0.03};
constexpr double kNoisePerInput = -1.0;

// F_grad_ndim_ntrain_mat holds every derivative, and train_data those of der_case.
struct PostInputs {
    DerCase der_case;
    arma::mat F_grad_ndim_ntrain_mat;
    gpflash::TrainingData train_data;
    gpflash::HpVal hp_val_struct;
    gpflash::ModelOptions model_opts;
};

PostInputs make_post_inputs(
        const KernelCase& kernel_case,
        const DerCase& der_case,
        const double sig2_f_val,
        const double sig2_f_grad,
        const arma::uvec& mean_model_degree_vec = {0, 0}) {
    const int n_dim = 2;
    const int n_train = 5;
    PostInputs post_inputs;
    post_inputs.train_data.X_ndim_ntrain_mat = make_points(n_dim, n_train);
    post_inputs.train_data.f_val_train_vec = make_points(1, n_train).t() + 0.4;
    post_inputs.der_case = der_case;
    post_inputs.F_grad_ndim_ntrain_mat = make_points(n_dim, n_train) - 0.2;
    gpflash_test::set_f_grad_train(der_case, post_inputs.F_grad_ndim_ntrain_mat, post_inputs.train_data);
    post_inputs.train_data.sig2_f_val = sig2_f_val;
    if (sig2_f_grad == kNoisePerInput)
        post_inputs.train_data.sig2_f_grad_vec =
                kSig2FGradPerInputVec.head(post_inputs.train_data.f_grad_train_ndimwder_ntrainwder_mat.n_rows);
    else
        post_inputs.train_data.sig2_f_grad = sig2_f_grad;
    post_inputs.hp_val_struct.hp_gamma_vec = kernel_case.make_gamma_vec(n_dim);
    post_inputs.hp_val_struct.hp_sig2_k = 1.7;
    post_inputs.hp_val_struct.hp_kern_extra_vec = kernel_case.make_hp_kern_extra_vec(n_dim);
    gpflash_test::set_kernel_and_mean_model(
            kernel_case, /*has_mean_model_constant=*/true, mean_model_degree_vec, post_inputs.model_opts);
    post_inputs.model_opts.cond_max = kCondMax;
    return post_inputs;
}

std::string make_test_name(const char* test_label, const KernelCase& kernel_case, const DerCase& der_case) {
    const std::string name = std::string(test_label) + ": " + kernel_case.label;
    return der_case.n_train_w_der > 0 || der_case.n_dim_w_der > 0 ? name + ", " + der_case.label : name;
}

// Points away from the training points, so no x' - x_i is near zero.
arma::mat make_post_points(const int n_post) { return make_points(2, n_post) + 0.37; }

// The model from its definition, for a constant mean model or, in an odd symmetry model, none: Sigma, its solve, and
// the cross-covariance. Each is built with every derivative, then cut to the rows the data has.
class DenseModel {
   public:
    DenseModel(const KernelCase& kernel_case, const PostInputs& post_inputs)
            : kernel_case_(kernel_case),
              X_ndim_ntrain_mat_(post_inputs.train_data.X_ndim_ntrain_mat),
              hp_gamma_vec_(post_inputs.hp_val_struct.hp_gamma_vec),
              hp_sig2_k_(post_inputs.hp_val_struct.hp_sig2_k),
              idx_kept_row_vec_(make_kept_row_vec(
                      post_inputs.der_case,
                      static_cast<int>(X_ndim_ntrain_mat_.n_cols),
                      static_cast<int>(X_ndim_ntrain_mat_.n_rows))) {
        const arma::uword n_row_per_point = X_ndim_ntrain_mat_.n_rows + 1;
        const arma::mat K_full_mat = arma::symmatl(build_K_mat(kernel_case, X_ndim_ntrain_mat_, hp_gamma_vec_));
        const arma::uword n_row_full = K_full_mat.n_rows;

        const bool has_per_input_noise = !post_inputs.train_data.sig2_f_grad_vec.is_empty();
        arma::vec noise_var_vec(n_row_full);
        arma::vec basis_vec(n_row_full, arma::fill::zeros);
        for (arma::uword idx_row = 0; idx_row < n_row_full; ++idx_row) {
            const arma::uword idx_row_in_blk = idx_row % n_row_per_point;
            if (idx_row_in_blk == 0) {
                noise_var_vec(idx_row) = post_inputs.train_data.sig2_f_val;
                basis_vec(idx_row) = 1.0;
            } else if (has_per_input_noise) {
                noise_var_vec(idx_row) = kSig2FGradPerInputVec(idx_row_in_blk - 1);
            } else {
                noise_var_vec(idx_row) = post_inputs.train_data.sig2_f_grad;
            }
        }
        const arma::mat K_mat = K_full_mat.submat(idx_kept_row_vec_, idx_kept_row_vec_);
        noise_var_vec = arma::vec(noise_var_vec.elem(idx_kept_row_vec_));
        basis_vec = arma::vec(basis_vec.elem(idx_kept_row_vec_));
        // The noise is preconditioned with K, so it is in the matrix eta is measured on and in W.
        arma::mat M_mat = K_mat;
        M_mat.diag() += noise_var_vec / hp_sig2_k_;
        const double eta =
                gpflash_test::calc_eta_ref(M_mat, gpflash::EigMaxUbMethod::Gershgorin, post_inputs.model_opts.cond_max);
        arma::mat Sigma_mat = M_mat;
        Sigma_mat.diag() += eta * M_mat.diag();
        Sigma_mat *= hp_sig2_k_;
        L_mat_ = arma::chol(Sigma_mat, "lower");

        const arma::vec f_data_vec =
                build_f_data_vec(post_inputs.train_data.f_val_train_vec, post_inputs.F_grad_ndim_ntrain_mat)
                        .elem(idx_kept_row_vec_);
        if (post_inputs.model_opts.has_mean_model_constant) {
            lin_sol_sigma_basis_vec_ = solve(basis_vec);
            mean_model_gram_val_ = arma::dot(lin_sol_sigma_basis_vec_, basis_vec);
            hp_beta_ = arma::dot(lin_sol_sigma_basis_vec_, f_data_vec) / mean_model_gram_val_;
        }
        residual_vec_ = f_data_vec - hp_beta_ * basis_vec;
        lin_sol_sigma_residual_vec_ = solve(residual_vec_);
    }

    arma::vec solve(const arma::vec& rhs_vec) const {
        const arma::vec half_solve_vec = arma::solve(arma::trimatl(L_mat_), rhs_vec);
        return arma::solve(arma::trimatu(L_mat_.t()), half_solve_vec);
    }

    // k_* holds the value row of each point's block against the query.
    arma::vec build_k_post_vec(const arma::vec& x_post_vec) const {
        const arma::uword n_row_per_point = X_ndim_ntrain_mat_.n_rows + 1;
        arma::vec k_post_vec(X_ndim_ntrain_mat_.n_cols * n_row_per_point);
        for (arma::uword i_train = 0; i_train < X_ndim_ntrain_mat_.n_cols; ++i_train) {
            const arma::mat K_blk_mat =
                    build_K_blk_mat(kernel_case_, x_post_vec, X_ndim_ntrain_mat_.col(i_train), hp_gamma_vec_);
            k_post_vec.subvec(i_train * n_row_per_point, (i_train + 1) * n_row_per_point - 1) = K_blk_mat.row(0).t();
        }
        return k_post_vec.elem(idx_kept_row_vec_);
    }

    // The value of point i_train given the rows of every other point, at this model's mean model weight.
    struct LeaveOneOutRef {
        double residual;
        double var_post;
        double nugget_noise;
    };
    LeaveOneOutRef calc_leave_one_out(const arma::uword i_train) const {
        const arma::uvec idx_point_vec = idx_kept_row_vec_ / (X_ndim_ntrain_mat_.n_rows + 1);
        const arma::uvec idx_other_vec = arma::find(idx_point_vec != i_train);
        const arma::uword idx_val_row = arma::find(idx_point_vec == i_train).eval()(0);
        const arma::mat Sigma_mat = L_mat_ * L_mat_.t();
        const arma::vec sigma_col_vec = Sigma_mat.col(idx_val_row);
        const arma::vec sigma_other_vec = sigma_col_vec.elem(idx_other_vec);
        const arma::vec weight_vec =
                arma::solve(arma::mat(Sigma_mat.submat(idx_other_vec, idx_other_vec)), sigma_other_vec);
        const arma::vec x_vec = X_ndim_ntrain_mat_.col(i_train);
        const double var_prior = hp_sig2_k_ * build_K_blk_mat(kernel_case_, x_vec, x_vec, hp_gamma_vec_)(0, 0);
        const arma::vec residual_other_vec = residual_vec_.elem(idx_other_vec);
        return {residual_vec_(idx_val_row) - arma::dot(weight_vec, residual_other_vec),
                var_prior - arma::dot(weight_vec, sigma_other_vec),
                sigma_col_vec(idx_val_row) - var_prior};
    }

    double calc_mean(const arma::vec& x_post_vec) const {
        return hp_beta_ + hp_sig2_k_ * arma::dot(build_k_post_vec(x_post_vec), lin_sol_sigma_residual_vec_);
    }

    double calc_cov(const arma::vec& x_post_a_vec, const arma::vec& x_post_c_vec) const {
        const double prior_cov = build_K_blk_mat(kernel_case_, x_post_a_vec, x_post_c_vec, hp_gamma_vec_)(0, 0);
        return hp_sig2_k_
                * (prior_cov
                   - hp_sig2_k_ * arma::dot(build_k_post_vec(x_post_a_vec), solve(build_k_post_vec(x_post_c_vec))));
    }

    // The mean model variance's share of a covariance, u_a u_c / Z with u = 1 - sigma_k^2 Basis^T Sigma^-1 k_* and
    // Z = Basis^T Sigma^-1 Basis, the constant mean model's one weight carrying no nugget.
    double calc_mean_model_cov(const arma::vec& x_post_a_vec, const arma::vec& x_post_c_vec) const {
        const double u_a = 1.0 - hp_sig2_k_ * arma::dot(lin_sol_sigma_basis_vec_, build_k_post_vec(x_post_a_vec));
        const double u_c = 1.0 - hp_sig2_k_ * arma::dot(lin_sol_sigma_basis_vec_, build_k_post_vec(x_post_c_vec));
        return u_a * u_c / mean_model_gram_val_;
    }

   private:
    KernelCase kernel_case_;
    arma::mat X_ndim_ntrain_mat_;
    arma::vec hp_gamma_vec_;
    double hp_sig2_k_;
    arma::uvec idx_kept_row_vec_;
    arma::mat L_mat_;
    double hp_beta_ = 0.0;
    arma::vec residual_vec_;
    arma::vec lin_sol_sigma_residual_vec_;
    arma::vec lin_sol_sigma_basis_vec_;
    double mean_model_gram_val_ = 0.0;
};

bool test_dense_post(const KernelCase& kernel_case, const DerCase& der_case) {
    const std::string name = make_test_name("dense_post", kernel_case, der_case);
    const arma::mat X_ndim_npost_mat = make_post_points(4);
    double max_err = 0.0;
    for (const double sig2_f_val : {0.0, 0.02})
        for (const double sig2_f_grad : {0.0, 0.03, kNoisePerInput}) {
            PostInputs post_inputs = make_post_inputs(kernel_case, der_case, sig2_f_val, sig2_f_grad);
            post_inputs.model_opts.cond_max = kCondMaxDense;
            const gpflash::GpPosterior posterior =
                    gpflash::make_posterior(post_inputs.train_data, post_inputs.hp_val_struct, post_inputs.model_opts);
            const DenseModel dense_model(kernel_case, post_inputs);
            const gpflash::PosteriorResult post_result = posterior.eval(X_ndim_npost_mat);
            for (arma::uword i_post = 0; i_post < X_ndim_npost_mat.n_cols; ++i_post) {
                const arma::vec x_post_vec = X_ndim_npost_mat.col(i_post);
                max_err = calc_max_err(
                        max_err, calc_rel_diff(post_result.mean_post_vec(i_post), dense_model.calc_mean(x_post_vec)));
                max_err = calc_max_err(
                        max_err,
                        calc_rel_diff(post_result.var_post_vec(i_post), dense_model.calc_cov(x_post_vec, x_post_vec)));
            }
        }

    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "err %.1e", max_err);
    return report(name.c_str(), max_err <= kTolDense, detail);
}

// A noise-free fit at its own data. Only the nugget separates the two, f_data - mean = sigma_k^2 eta W v, and v grows
// with K's conditioning, so gamma is scaled up to separate the points. At make_gamma_vec's scale sq_exp misses by 1e-4.
bool test_training_point(const KernelCase& kernel_case, const DerCase& der_case) {
    const std::string name = make_test_name("training_point", kernel_case, der_case);
    PostInputs post_inputs = make_post_inputs(kernel_case, der_case, 0.0, 0.0);
    post_inputs.hp_val_struct.hp_gamma_vec *= 3.0;
    const gpflash::GpPosterior posterior =
            gpflash::make_posterior(post_inputs.train_data, post_inputs.hp_val_struct, post_inputs.model_opts);
    gpflash::PosteriorOptions post_opts;
    post_opts.return_mean_grad = true;

    double max_err = 0.0;
    for (arma::uword i_train = 0; i_train < post_inputs.train_data.X_ndim_ntrain_mat.n_cols; ++i_train) {
        const arma::vec x_post_vec = post_inputs.train_data.X_ndim_ntrain_mat.col(i_train);
        const gpflash::PosteriorResult post_result = posterior.eval(x_post_vec, post_opts);
        max_err = calc_max_err(
                max_err, calc_rel_diff(post_result.mean_post_vec(0), post_inputs.train_data.f_val_train_vec(i_train)));
        const arma::mat& f_grad_train_mat = post_inputs.train_data.f_grad_train_ndimwder_ntrainwder_mat;
        if (i_train < f_grad_train_mat.n_cols)
            max_err = calc_max_err(
                    max_err,
                    calc_max_abs_diff(
                            post_result.d_mean_post_d_x_post_ndim_npost_mat.head_rows(f_grad_train_mat.n_rows),
                            f_grad_train_mat.col(i_train)));
        max_err = calc_max_err(max_err, std::fabs(post_result.var_post_vec(0)));
    }

    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "err %.1e", max_err);
    return report(name.c_str(), max_err <= kTolTrainPoint, detail);
}

// Fourth-order central difference of val_at along one coordinate of x_vec.
template <typename ValAt>
double calc_fd4_derivative_in_dim(const arma::vec& x_vec, const arma::uword i_dim, ValAt&& val_at) {
    return gpflash_test::calc_fd4_derivative(x_vec(i_dim), 1e-3, [&](const double x_dim_val) {
        arma::vec x_offset_vec = x_vec;
        x_offset_vec(i_dim) = x_dim_val;
        return val_at(x_offset_vec);
    });
}

bool test_post_grad_vs_fd(const KernelCase& kernel_case, const DerCase& der_case) {
    const std::string name = make_test_name("post_grad_vs_fd", kernel_case, der_case);
    const arma::mat X_ndim_npost_mat = make_post_points(3);
    gpflash::PosteriorOptions grad_opts;
    grad_opts.return_mean_grad = true;
    grad_opts.return_var_grad = true;

    double max_err = 0.0;
    for (const arma::uvec& degree_vec : {arma::uvec{0, 0}, arma::uvec{2, 1}}) {
        const PostInputs post_inputs = make_post_inputs(kernel_case, der_case, 0.02, 0.03, degree_vec);
        const gpflash::GpPosterior posterior =
                gpflash::make_posterior(post_inputs.train_data, post_inputs.hp_val_struct, post_inputs.model_opts);
        for (arma::uword i_post = 0; i_post < X_ndim_npost_mat.n_cols; ++i_post) {
            const arma::vec x_post_vec = X_ndim_npost_mat.col(i_post);
            const gpflash::PosteriorResult post_result = posterior.eval(x_post_vec, grad_opts);
            for (arma::uword i_dim = 0; i_dim < x_post_vec.n_elem; ++i_dim) {
                const double d_mean_fd = calc_fd4_derivative_in_dim(x_post_vec, i_dim, [&](const arma::vec& x_vec) {
                    return posterior.eval(x_vec).mean_post_vec(0);
                });
                const double d_var_fd = calc_fd4_derivative_in_dim(x_post_vec, i_dim, [&](const arma::vec& x_vec) {
                    return posterior.eval(x_vec).var_post_vec(0);
                });
                max_err = calc_max_err(
                        max_err, calc_rel_diff(post_result.d_mean_post_d_x_post_ndim_npost_mat(i_dim), d_mean_fd));
                max_err = calc_max_err(
                        max_err, calc_rel_diff(post_result.d_var_post_d_x_post_ndim_npost_mat(i_dim), d_var_fd));
            }
        }
    }

    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "err %.1e", max_err);
    return report(name.c_str(), max_err <= kTolFdPost, detail);
}

bool test_batch_vs_single(const KernelCase& kernel_case, const DerCase& der_case) {
    const std::string name = make_test_name("batch_vs_single", kernel_case, der_case);
    const PostInputs post_inputs = make_post_inputs(kernel_case, der_case, 0.02, 0.03, {2, 1});
    const gpflash::GpPosterior posterior =
            gpflash::make_posterior(post_inputs.train_data, post_inputs.hp_val_struct, post_inputs.model_opts);
    const arma::mat X_ndim_npost_mat = make_post_points(4);
    gpflash::PosteriorOptions post_opts;
    post_opts.return_mean_grad = true;
    post_opts.return_var_grad = true;

    const gpflash::PosteriorResult batch_result = posterior.eval(X_ndim_npost_mat, post_opts);
    double max_err = 0.0;
    for (arma::uword i_post = 0; i_post < X_ndim_npost_mat.n_cols; ++i_post) {
        const arma::vec x_post_vec = X_ndim_npost_mat.col(i_post);
        const gpflash::PosteriorResult single_result = posterior.eval(x_post_vec, post_opts);
        max_err = calc_max_err(max_err, std::fabs(batch_result.mean_post_vec(i_post) - single_result.mean_post_vec(0)));
        max_err = calc_max_err(max_err, std::fabs(batch_result.var_post_vec(i_post) - single_result.var_post_vec(0)));
        max_err = calc_max_err(
                max_err,
                calc_max_abs_diff(
                        batch_result.d_mean_post_d_x_post_ndim_npost_mat.col(i_post),
                        single_result.d_mean_post_d_x_post_ndim_npost_mat));
        max_err = calc_max_err(
                max_err,
                calc_max_abs_diff(
                        batch_result.d_var_post_d_x_post_ndim_npost_mat.col(i_post),
                        single_result.d_var_post_d_x_post_ndim_npost_mat));
    }

    // The batch in blocks of two queries, as a batch past PERF_POST_VAR_BLOCK_N_ELEM goes, against it taken at once.
    const gpflash::cache::PosteriorContents post_contents = gpflash::detail::build_posterior_precompute(
            kernel_case.kern_fun, post_inputs.train_data, post_inputs.hp_val_struct, post_inputs.model_opts);
    const gpflash::PosteriorResult block_result = gpflash::detail::eval_precompute_in_blocks(
            kernel_case.kern_fun, post_contents.post_precompute, X_ndim_npost_mat, post_opts, /*n_post_block=*/2);
    const double blocks_err = std::max(
            {calc_max_abs_diff(block_result.mean_post_vec, batch_result.mean_post_vec),
             calc_max_abs_diff(block_result.var_post_vec, batch_result.var_post_vec),
             calc_max_abs_diff(
                     block_result.d_mean_post_d_x_post_ndim_npost_mat,
                     batch_result.d_mean_post_d_x_post_ndim_npost_mat),
             calc_max_abs_diff(
                     block_result.d_var_post_d_x_post_ndim_npost_mat,
                     batch_result.d_var_post_d_x_post_ndim_npost_mat)});

    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "err %.1e  blocks %.1e", max_err, blocks_err);
    return report(name.c_str(), max_err <= kTolBatch && blocks_err <= kTolBatch, detail);
}

#if GPFLASH_HAVE_POSTERIOR_CACHE
bool test_cache(const KernelCase& kernel_case, const DerCase& der_case, const double sig2_f_grad) {
    const std::string name =
            make_test_name(sig2_f_grad == kNoisePerInput ? "cache/noise per input" : "cache", kernel_case, der_case);
    const PostInputs post_inputs = make_post_inputs(kernel_case, der_case, 0.02, sig2_f_grad, {2, 1});
    const gpflash::GpPosterior posterior =
            gpflash::make_posterior(post_inputs.train_data, post_inputs.hp_val_struct, post_inputs.model_opts);
    const arma::mat X_ndim_npost_mat = make_post_points(3);
    gpflash::PosteriorOptions post_opts;
    post_opts.return_mean_grad = true;
    post_opts.return_var_grad = true;
    const std::string path = "test_grad_enh_posterior_cache.h5";

    posterior.save_precompute(path);
    const gpflash::GpPosterior posterior_loaded = gpflash::load_posterior(path);
    const gpflash::PosteriorResult saved_result = posterior.eval(X_ndim_npost_mat, post_opts);
    const gpflash::PosteriorResult loaded_result = posterior_loaded.eval(X_ndim_npost_mat, post_opts);
    const bool is_bitwise = arma::all(saved_result.mean_post_vec == loaded_result.mean_post_vec)
            && arma::all(saved_result.var_post_vec == loaded_result.var_post_vec)
            && arma::all(arma::vectorise(
                    saved_result.d_mean_post_d_x_post_ndim_npost_mat
                    == loaded_result.d_mean_post_d_x_post_ndim_npost_mat))
            && arma::all(arma::vectorise(
                    saved_result.d_var_post_d_x_post_ndim_npost_mat
                    == loaded_result.d_var_post_d_x_post_ndim_npost_mat));

    gpflash::TrainingData other_data = post_inputs.train_data;
    other_data.f_grad_train_ndimwder_ntrainwder_mat(0, 0) += 1e-3;
    const auto load_verified = [&](const gpflash::TrainingData& train_data) {
        return gpflash::load_posterior_verified(path, train_data, post_inputs.hp_val_struct, post_inputs.model_opts);
    };
    const bool is_other_data_refused = rejects([&] { load_verified(other_data); });

    // The counts and the noise the build used are in the file, and it verifies whether all the derivatives are asked
    // for by 0 or by the largest count.
    const gpflash::cache::CacheInfo cache_info = gpflash::cache::peek_info(path);
    gpflash::TrainingData explicit_data = post_inputs.train_data;
    explicit_data.n_train_w_der = static_cast<int>(explicit_data.f_grad_train_ndimwder_ntrainwder_mat.n_cols);
    explicit_data.n_dim_w_der = static_cast<int>(explicit_data.f_grad_train_ndimwder_ntrainwder_mat.n_rows);
    const arma::vec& sig2_f_grad_vec = post_inputs.train_data.sig2_f_grad_vec;
    bool is_model_kept = cache_info.n_train_w_der == explicit_data.n_train_w_der
            && cache_info.n_dim_w_der == explicit_data.n_dim_w_der
            && cache_info.has_sig2_f_grad_vec == !sig2_f_grad_vec.is_empty()
            && arma::approx_equal(cache_info.post_model_info.sig2_f_grad_vec, sig2_f_grad_vec, "absdiff", 0.0)
            && !rejects([&] { load_verified(post_inputs.train_data); })
            && !rejects([&] { load_verified(explicit_data); });
    gpflash::make_posterior(explicit_data, post_inputs.hp_val_struct, post_inputs.model_opts).save_precompute(path);
    is_model_kept = is_model_kept && !rejects([&] { load_verified(post_inputs.train_data); });

    // The mean alone is its own path, so the file is compared on it, which it must serve without L_Sigma.
    posterior.save_precompute(path, "", /*include_variance_data=*/false);
    const gpflash::GpPosterior posterior_mean_only = gpflash::load_posterior(path);
    gpflash::PosteriorOptions mean_opts;
    mean_opts.return_var = false;
    const double mean_err = calc_max_abs_diff(
            posterior_mean_only.eval(X_ndim_npost_mat, mean_opts).mean_post_vec,
            posterior.eval(X_ndim_npost_mat, mean_opts).mean_post_vec);
    const bool is_var_refused = rejects([&] { posterior_mean_only.eval(X_ndim_npost_mat); });
    std::remove(path.c_str());

    // What a fit cannot produce, as only a hand-edited file could hold it.
    const gpflash::cache::PosteriorContents post_contents = gpflash::detail::build_posterior_precompute(
            kernel_case.kern_fun, post_inputs.train_data, post_inputs.hp_val_struct, post_inputs.model_opts);
    const bool is_other_kernel_refused = rejects([&] {
        gpflash::detail::check_posterior_precompute(
                gpflash::kernel::kernel_by_id(gpflash::kernel::KernelId::Matern32),
                post_contents.post_precompute,
                "test");
    });

    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "bitwise %d  hash %d  model %d  mean only %.1e  var %d  kernel %d",
            static_cast<int>(is_bitwise),
            static_cast<int>(is_other_data_refused),
            static_cast<int>(is_model_kept),
            mean_err,
            static_cast<int>(is_var_refused),
            static_cast<int>(is_other_kernel_refused));
    return report(
            name.c_str(),
            is_bitwise && is_other_data_refused && is_model_kept && mean_err == 0.0 && is_var_refused
                    && is_other_kernel_refused,
            detail);
}
#else
bool test_cache(const KernelCase& kernel_case, const DerCase& der_case, const double /*sig2_f_grad*/) {
    const std::string name = make_test_name("cache", kernel_case, der_case);
    std::printf("  %-42s SKIPPED  no posterior cache in this build\n", name.c_str());
    return true;
}
#endif

bool test_joint_post(const KernelCase& kernel_case, const DerCase& der_case) {
    const std::string name = make_test_name("joint_post", kernel_case, der_case);
    const int n_dim = 2;
    const int n_joint = 3;
    const int n_group = 2;
    const PostInputs post_inputs = make_post_inputs(kernel_case, der_case, 0.02, 0.03);
    const gpflash::GpPosterior posterior =
            gpflash::make_posterior(post_inputs.train_data, post_inputs.hp_val_struct, post_inputs.model_opts);
    const DenseModel dense_model(kernel_case, post_inputs);
    arma::cube X_ndim_njoint_ngroup_cube(n_dim, n_joint, n_group);
    X_ndim_njoint_ngroup_cube.slice(0) = make_post_points(n_joint);
    X_ndim_njoint_ngroup_cube.slice(1) = make_post_points(n_joint) - 0.61;

    // The exact covariance, so the dense form and a query both read it directly.
    gpflash::JointPosteriorOptions exact_opts;
    exact_opts.add_cov_nugget = false;
    const gpflash::JointPosteriorEval exact_eval = posterior.eval_joint_post(X_ndim_njoint_ngroup_cube, exact_opts);
    const gpflash::JointPosteriorResult& exact_result = exact_eval.result();
    double dense_err = 0.0;
    for (int i_group = 0; i_group < n_group; ++i_group)
        for (int i_joint = 0; i_joint < n_joint; ++i_joint) {
            const arma::vec x_post_a_vec = X_ndim_njoint_ngroup_cube.slice(i_group).col(i_joint);
            dense_err = calc_max_err(
                    dense_err,
                    calc_rel_diff(
                            exact_result.mean_ngrouppoint_ngroup_mat(i_joint, i_group),
                            dense_model.calc_mean(x_post_a_vec)));
            for (int j_joint = 0; j_joint < n_joint; ++j_joint) {
                const arma::vec x_post_c_vec = X_ndim_njoint_ngroup_cube.slice(i_group).col(j_joint);
                dense_err = calc_max_err(
                        dense_err,
                        calc_rel_diff(
                                exact_result.cov_ngrouppoint_ngrouppoint_ngroup_cube(i_joint, j_joint, i_group),
                                dense_model.calc_cov(x_post_a_vec, x_post_c_vec)));
            }
        }

    // A fixed objective, linear in the means and covariances, so its derivatives are these two arguments.
    const arma::mat d_obj_d_mean_mat = make_points(n_joint, n_group);
    arma::cube d_obj_d_cov_cube(n_joint, n_joint, n_group);
    for (int i_group = 0; i_group < n_group; ++i_group) d_obj_d_cov_cube.slice(i_group) = make_points(n_joint, n_joint);
    const auto calc_obj = [&](const arma::cube& X_cube) {
        const gpflash::JointPosteriorEval joint_eval = posterior.eval_joint_post(X_cube);
        return arma::accu(joint_eval.result().mean_ngrouppoint_ngroup_mat % d_obj_d_mean_mat)
                + arma::accu(joint_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube % d_obj_d_cov_cube);
    };
    const arma::cube d_obj_d_x_cube = posterior.eval_joint_post(X_ndim_njoint_ngroup_cube)
                                              .calc_d_obj_d_x_post(d_obj_d_mean_mat, d_obj_d_cov_cube)
                                              .d_obj_d_x_post_ndim_njoint_ngroup_cube;
    const arma::vec x_all_vec = arma::vectorise(X_ndim_njoint_ngroup_cube);
    double grad_err = 0.0;
    for (arma::uword i_dim = 0; i_dim < x_all_vec.n_elem; ++i_dim) {
        const double d_obj_fd = calc_fd4_derivative_in_dim(x_all_vec, i_dim, [&](const arma::vec& x_vec) {
            return calc_obj(arma::cube(
                    const_cast<double*>(x_vec.memptr()),
                    n_dim,
                    n_joint,
                    n_group,
                    /*copy_aux_mem=*/false,
                    /*strict=*/true));
        });
        grad_err = calc_max_err(grad_err, calc_rel_diff(d_obj_d_x_cube(i_dim), d_obj_fd));
    }

    // Two points shared by both groups, against their copies in each: the same values, the own points' gradient,
    // and the shared points' summed over the groups.
    const arma::mat X_shared_mat = make_post_points(2) + 0.3;
    arma::cube X_copies_cube(n_dim, 2 + n_joint, n_group);
    for (int i_group = 0; i_group < n_group; ++i_group)
        X_copies_cube.slice(i_group) = arma::join_horiz(X_shared_mat, X_ndim_njoint_ngroup_cube.slice(i_group));
    const arma::mat d_obj_d_mean_copies_mat = make_points(2 + n_joint, n_group);
    arma::cube d_obj_d_cov_copies_cube(2 + n_joint, 2 + n_joint, n_group);
    for (int i_group = 0; i_group < n_group; ++i_group)
        d_obj_d_cov_copies_cube.slice(i_group) = make_points(2 + n_joint, 2 + n_joint);
    const gpflash::JointPosteriorEval shared_eval = posterior.eval_joint_post(X_shared_mat, X_ndim_njoint_ngroup_cube);
    const gpflash::JointPosteriorEval copies_eval = posterior.eval_joint_post(X_copies_cube);
    const gpflash::JointPosteriorGrad shared_grad =
            shared_eval.calc_d_obj_d_x_post(d_obj_d_mean_copies_mat, d_obj_d_cov_copies_cube);
    const arma::cube copies_grad_cube =
            copies_eval.calc_d_obj_d_x_post(d_obj_d_mean_copies_mat, d_obj_d_cov_copies_cube)
                    .d_obj_d_x_post_ndim_njoint_ngroup_cube;
    arma::mat copies_shared_grad_mat(n_dim, 2, arma::fill::zeros);
    for (int i_group = 0; i_group < n_group; ++i_group)
        copies_shared_grad_mat += copies_grad_cube.slice(i_group).cols(0, 1);
    const double shared_err = std::max(
            {calc_max_abs_diff(
                     arma::vectorise(shared_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube),
                     arma::vectorise(copies_eval.result().cov_ngrouppoint_ngrouppoint_ngroup_cube)),
             calc_max_abs_diff(
                     arma::vectorise(shared_eval.result().mean_ngrouppoint_ngroup_mat),
                     arma::vectorise(copies_eval.result().mean_ngrouppoint_ngroup_mat)),
             calc_max_abs_diff(
                     arma::vectorise(shared_grad.d_obj_d_x_shared_ndim_nshared_mat),
                     arma::vectorise(copies_shared_grad_mat)),
             calc_max_abs_diff(
                     arma::vectorise(shared_grad.d_obj_d_x_post_ndim_njoint_ngroup_cube),
                     arma::vectorise(copies_grad_cube.cols(2, 1 + n_joint)))});

    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "dense %.1e  gradient %.1e  shared %.1e", dense_err, grad_err, shared_err);
    return report(name.c_str(), dense_err <= kTolDense && grad_err <= kTolFdPost && shared_err <= kTolBatch, detail);
}

// The mean alone against the mean a full request returns, one query and a batch, for a mean model with a slope so
// the prior mean is read too. The batch is long enough to run in several blocks on more than one thread, where the
// threads are there, and leaves a partial block.
bool test_mean_only(const KernelCase& kernel_case, const DerCase& der_case) {
    const std::string name = make_test_name("mean_only", kernel_case, der_case);
    const PostInputs post_inputs = make_post_inputs(kernel_case, der_case, 0.02, 0.03, {2, 1});
    const gpflash::GpPosterior posterior =
            gpflash::make_posterior(post_inputs.train_data, post_inputs.hp_val_struct, post_inputs.model_opts);
    gpflash::PosteriorOptions mean_opts;
    mean_opts.return_var = false;
    // Enough queries for four threads by the mean's rule, at make_post_inputs's 5 points in 2 dimensions, and not a
    // whole number of blocks.
    const int n_post = static_cast<int>(4 * gpflash::PERF_OMP_POST_MEAN_WORK_PER_THREAD)
                    / (5 * (3 + gpflash::PERF_POST_MEAN_KERN_PASS_TERMS))
            + 1;
    const arma::mat X_ndim_npost_mat = make_post_points(n_post);

    const gpflash::PosteriorResult full_result = posterior.eval(X_ndim_npost_mat);
    const gpflash::PosteriorResult batch_result = posterior.eval(X_ndim_npost_mat, mean_opts);
    double max_err = calc_max_abs_diff(batch_result.mean_post_vec, full_result.mean_post_vec);
    for (int i_post = 0; i_post < n_post; i_post += 97) {
        const arma::vec x_post_vec = X_ndim_npost_mat.col(static_cast<arma::uword>(i_post));
        max_err = calc_max_err(
                max_err,
                std::fabs(posterior.eval(x_post_vec, mean_opts).mean_post_vec(0) - full_result.mean_post_vec(i_post)));
    }
    const bool is_var_empty = batch_result.var_post_vec.is_empty();
    // An empty batch, which the full request answers with an empty mean.
    const arma::mat X_ndim_none_mat(2, 0);
    const bool is_empty_batch_empty = posterior.eval(X_ndim_none_mat, mean_opts).mean_post_vec.is_empty()
            && posterior.eval(X_ndim_none_mat).mean_post_vec.is_empty();

    // No noise: the mean alone reproduces the values at the training points, at test_training_point's scale.
    PostInputs exact_inputs = make_post_inputs(kernel_case, der_case, 0.0, 0.0);
    exact_inputs.hp_val_struct.hp_gamma_vec *= 3.0;
    const gpflash::GpPosterior exact_posterior =
            gpflash::make_posterior(exact_inputs.train_data, exact_inputs.hp_val_struct, exact_inputs.model_opts);
    const arma::vec train_mean_vec =
            exact_posterior.eval(exact_inputs.train_data.X_ndim_ntrain_mat, mean_opts).mean_post_vec;
    double train_err = 0.0;
    for (arma::uword i_train = 0; i_train < train_mean_vec.n_elem; ++i_train)
        train_err = calc_max_err(
                train_err, calc_rel_diff(train_mean_vec(i_train), exact_inputs.train_data.f_val_train_vec(i_train)));

    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "err %.1e  training points %.1e", max_err, train_err);
    return report(
            name.c_str(),
            max_err <= kTolMeanOnly && is_var_empty && is_empty_batch_empty && train_err <= kTolTrainPoint,
            detail);
}

// The mean and its gradient without the variance against a full request's, whose gradient forms k_*, as test_mean_only
// does for the mean. The gradient's sums reassociate, so the error is relative to its largest entry.
bool test_mean_grad_only(const KernelCase& kernel_case, const DerCase& der_case) {
    const std::string name = make_test_name("mean_grad_only", kernel_case, der_case);
    const PostInputs post_inputs = make_post_inputs(kernel_case, der_case, 0.02, 0.03, {2, 1});
    const gpflash::GpPosterior posterior =
            gpflash::make_posterior(post_inputs.train_data, post_inputs.hp_val_struct, post_inputs.model_opts);
    gpflash::PosteriorOptions mean_grad_opts;
    mean_grad_opts.return_var = false;
    mean_grad_opts.return_mean_grad = true;
    gpflash::PosteriorOptions grad_opts = mean_grad_opts;
    grad_opts.return_mean = false;
    gpflash::PosteriorOptions full_opts;
    full_opts.return_mean_grad = true;
    full_opts.return_var_grad = true;
    // Several blocks over several threads, as in test_mean_only, with the gradient's n_dim terms per point added.
    const int n_post = static_cast<int>(4 * gpflash::PERF_OMP_POST_MEAN_WORK_PER_THREAD)
                    / (5 * (3 + 2 + gpflash::PERF_POST_MEAN_KERN_PASS_TERMS))
            + 1;
    const arma::mat X_ndim_npost_mat = make_post_points(n_post);

    const gpflash::PosteriorResult full_result = posterior.eval(X_ndim_npost_mat, full_opts);
    const gpflash::PosteriorResult batch_result = posterior.eval(X_ndim_npost_mat, mean_grad_opts);
    const gpflash::PosteriorResult grad_result = posterior.eval(X_ndim_npost_mat, grad_opts);
    const double grad_scale = std::max(1.0, arma::abs(full_result.d_mean_post_d_x_post_ndim_npost_mat).max());
    double mean_err = calc_max_abs_diff(batch_result.mean_post_vec, full_result.mean_post_vec);
    double grad_err =
            arma::abs(
                    batch_result.d_mean_post_d_x_post_ndim_npost_mat - full_result.d_mean_post_d_x_post_ndim_npost_mat)
                    .max()
            / grad_scale;
    for (int i_post = 0; i_post < n_post; i_post += 97) {
        const arma::uword idx_post = static_cast<arma::uword>(i_post);
        const arma::vec x_post_vec = X_ndim_npost_mat.col(idx_post);
        const gpflash::PosteriorResult single_result = posterior.eval(x_post_vec, mean_grad_opts);
        mean_err =
                calc_max_err(mean_err, std::fabs(single_result.mean_post_vec(0) - full_result.mean_post_vec(idx_post)));
        grad_err = calc_max_err(
                grad_err,
                arma::abs(
                        single_result.d_mean_post_d_x_post_ndim_npost_mat
                        - full_result.d_mean_post_d_x_post_ndim_npost_mat.col(idx_post))
                                .max()
                        / grad_scale);
    }
    // The gradient alone is the same gradient, with no mean and no variance.
    const bool is_grad_only_same = grad_result.mean_post_vec.is_empty() && grad_result.var_post_vec.is_empty()
            && arma::approx_equal(grad_result.d_mean_post_d_x_post_ndim_npost_mat,
                                  batch_result.d_mean_post_d_x_post_ndim_npost_mat,
                                  "absdiff",
                                  0.0);

    // No noise: the gradient reproduces the data's gradients at the training points, at test_training_point's scale.
    PostInputs exact_inputs = make_post_inputs(kernel_case, der_case, 0.0, 0.0);
    exact_inputs.hp_val_struct.hp_gamma_vec *= 3.0;
    const gpflash::GpPosterior exact_posterior =
            gpflash::make_posterior(exact_inputs.train_data, exact_inputs.hp_val_struct, exact_inputs.model_opts);
    const arma::mat& f_grad_train_mat = exact_inputs.train_data.f_grad_train_ndimwder_ntrainwder_mat;
    const arma::mat train_grad_mat =
            exact_posterior.eval(exact_inputs.train_data.X_ndim_ntrain_mat, grad_opts)
                    .d_mean_post_d_x_post_ndim_npost_mat.submat(0, 0, arma::size(f_grad_train_mat));
    const double train_err =
            arma::abs(train_grad_mat - f_grad_train_mat).max() / std::max(1.0, arma::abs(f_grad_train_mat).max());

    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail, sizeof(detail), "mean %.1e  gradient %.1e  training points %.1e", mean_err, grad_err, train_err);
    return report(
            name.c_str(),
            mean_err <= kTolMeanOnly && grad_err <= kTolMeanOnly && is_grad_only_same && train_err <= kTolTrainPoint,
            detail);
}

bool test_mean_model_var(const KernelCase& kernel_case, const DerCase& der_case) {
    const std::string name = make_test_name("mean_model_var", kernel_case, der_case);
    const int n_dim = 2;
    gpflash::PosteriorOptions var_opts;
    var_opts.include_mean_model_var = true;
    gpflash::PosteriorOptions grad_opts = var_opts;
    grad_opts.return_var_grad = true;

    // The variance and the exact joint covariance against the dense form, for four noise cases.
    const arma::mat X_ndim_npost_mat = make_post_points(4);
    double dense_err = 0.0;
    double term_share_max = 0.0;
    for (const double sig2_f_val : {0.0, 0.02})
        for (const double sig2_f_grad : {0.0, 0.03}) {
            PostInputs post_inputs = make_post_inputs(kernel_case, der_case, sig2_f_val, sig2_f_grad);
            post_inputs.model_opts.cond_max = kCondMaxDense;
            const gpflash::GpPosterior posterior =
                    gpflash::make_posterior(post_inputs.train_data, post_inputs.hp_val_struct, post_inputs.model_opts);
            const DenseModel dense_model(kernel_case, post_inputs);
            const arma::vec var_vec = posterior.eval(X_ndim_npost_mat, var_opts).var_post_vec;
            gpflash::JointPosteriorOptions exact_opts;
            exact_opts.add_cov_nugget = false;
            exact_opts.include_mean_model_var = true;
            const arma::mat cov_mat = posterior.eval_joint_post(X_ndim_npost_mat, exact_opts)
                                              .result()
                                              .cov_ngrouppoint_ngrouppoint_ngroup_cube.slice(0);
            for (arma::uword i_post = 0; i_post < X_ndim_npost_mat.n_cols; ++i_post) {
                const arma::vec x_post_a_vec = X_ndim_npost_mat.col(i_post);
                const double var_ref = dense_model.calc_cov(x_post_a_vec, x_post_a_vec)
                        + dense_model.calc_mean_model_cov(x_post_a_vec, x_post_a_vec);
                dense_err = calc_max_err(dense_err, calc_rel_diff(var_vec(i_post), var_ref));
                dense_err = calc_max_err(
                        dense_err, calc_rel_diff(posterior.eval(x_post_a_vec, var_opts).var_post_vec(0), var_ref));
                term_share_max =
                        std::max(term_share_max, dense_model.calc_mean_model_cov(x_post_a_vec, x_post_a_vec) / var_ref);
                for (arma::uword j_post = 0; j_post < X_ndim_npost_mat.n_cols; ++j_post) {
                    const arma::vec x_post_c_vec = X_ndim_npost_mat.col(j_post);
                    dense_err = calc_max_err(
                            dense_err,
                            calc_rel_diff(
                                    cov_mat(i_post, j_post),
                                    dense_model.calc_cov(x_post_a_vec, x_post_c_vec)
                                            + dense_model.calc_mean_model_cov(x_post_a_vec, x_post_c_vec)));
                }
            }
        }

    // The variance gradient, and the joint objective's with the nugget and shared points, against differences.
    double grad_err = 0.0;
    for (const arma::uvec& degree_vec : {arma::uvec{0, 0}, arma::uvec{2, 1}}) {
        const PostInputs post_inputs = make_post_inputs(kernel_case, der_case, 0.02, 0.03, degree_vec);
        const gpflash::GpPosterior posterior =
                gpflash::make_posterior(post_inputs.train_data, post_inputs.hp_val_struct, post_inputs.model_opts);
        for (arma::uword i_post = 0; i_post < 3; ++i_post) {
            const arma::vec x_post_vec = X_ndim_npost_mat.col(i_post);
            const arma::mat d_var_mat = posterior.eval(x_post_vec, grad_opts).d_var_post_d_x_post_ndim_npost_mat;
            for (arma::uword i_dim = 0; i_dim < x_post_vec.n_elem; ++i_dim) {
                const double d_var_fd = calc_fd4_derivative_in_dim(x_post_vec, i_dim, [&](const arma::vec& x_vec) {
                    return posterior.eval(x_vec, var_opts).var_post_vec(0);
                });
                grad_err = calc_max_err(grad_err, calc_rel_diff(d_var_mat(i_dim), d_var_fd));
            }
        }

        const int n_joint = 3, n_group = 2, n_shared = 2;
        const arma::mat X_shared_mat = make_post_points(n_shared) + 0.3;
        arma::cube X_ndim_njoint_ngroup_cube(n_dim, n_joint, n_group);
        X_ndim_njoint_ngroup_cube.slice(0) = make_post_points(n_joint);
        X_ndim_njoint_ngroup_cube.slice(1) = make_post_points(n_joint) - 0.61;
        const arma::mat d_obj_d_mean_mat = make_points(n_shared + n_joint, n_group);
        arma::cube d_obj_d_cov_cube(n_shared + n_joint, n_shared + n_joint, n_group);
        for (int i_group = 0; i_group < n_group; ++i_group)
            d_obj_d_cov_cube.slice(i_group) = make_points(n_shared + n_joint, n_shared + n_joint);
        gpflash::JointPosteriorOptions joint_opts;
        joint_opts.include_mean_model_var = true;
        const auto calc_obj = [&](const arma::mat& X_shared_step_mat, const arma::cube& X_cube) {
            const gpflash::JointPosteriorEval joint_eval =
                    posterior.eval_joint_post(X_shared_step_mat, X_cube, joint_opts);
            const gpflash::JointPosteriorResult& joint_result = joint_eval.result();
            return arma::accu(joint_result.mean_ngrouppoint_ngroup_mat % d_obj_d_mean_mat)
                    + arma::accu(joint_result.cov_ngrouppoint_ngrouppoint_ngroup_cube % d_obj_d_cov_cube);
        };
        const gpflash::JointPosteriorGrad joint_grad =
                posterior.eval_joint_post(X_shared_mat, X_ndim_njoint_ngroup_cube, joint_opts)
                        .calc_d_obj_d_x_post(d_obj_d_mean_mat, d_obj_d_cov_cube);
        const arma::vec x_joint_vec = arma::vectorise(X_ndim_njoint_ngroup_cube);
        for (arma::uword i_dim = 0; i_dim < x_joint_vec.n_elem; ++i_dim) {
            const double d_obj_fd = calc_fd4_derivative_in_dim(x_joint_vec, i_dim, [&](const arma::vec& x_vec) {
                return calc_obj(
                        X_shared_mat,
                        arma::cube(
                                const_cast<double*>(x_vec.memptr()),
                                n_dim,
                                n_joint,
                                n_group,
                                /*copy_aux_mem=*/false,
                                /*strict=*/true));
            });
            grad_err = calc_max_err(
                    grad_err, calc_rel_diff(joint_grad.d_obj_d_x_post_ndim_njoint_ngroup_cube(i_dim), d_obj_fd));
        }
        const arma::vec x_shared_vec = arma::vectorise(X_shared_mat);
        for (arma::uword i_dim = 0; i_dim < x_shared_vec.n_elem; ++i_dim) {
            const double d_obj_fd = calc_fd4_derivative_in_dim(x_shared_vec, i_dim, [&](const arma::vec& x_vec) {
                return calc_obj(arma::reshape(x_vec, n_dim, n_shared), X_ndim_njoint_ngroup_cube);
            });
            grad_err = calc_max_err(
                    grad_err, calc_rel_diff(joint_grad.d_obj_d_x_shared_ndim_nshared_mat(i_dim), d_obj_fd));
        }
    }

    // A round trip keeps the term's data, so the variance with it comes back bitwise.
    bool is_round_trip_same = true;
#if GPFLASH_HAVE_POSTERIOR_CACHE
    {
        const PostInputs post_inputs = make_post_inputs(kernel_case, der_case, 0.02, 0.03, arma::uvec{2, 1});
        const gpflash::GpPosterior posterior =
                gpflash::make_posterior(post_inputs.train_data, post_inputs.hp_val_struct, post_inputs.model_opts);
        const std::string path = std::string("test_ge_mean_model_var_") + kernel_case.label + ".h5";
        std::remove(path.c_str());
        posterior.save_precompute(path);
        const gpflash::GpPosterior loaded = gpflash::load_posterior(path);
        std::remove(path.c_str());
        const gpflash::PosteriorResult built_result = posterior.eval(X_ndim_npost_mat, grad_opts);
        const gpflash::PosteriorResult loaded_result = loaded.eval(X_ndim_npost_mat, grad_opts);
        is_round_trip_same = loaded.has_mean_model_var_data()
                && arma::approx_equal(built_result.var_post_vec, loaded_result.var_post_vec, "absdiff", 0.0)
                && arma::approx_equal(
                                     built_result.d_var_post_d_x_post_ndim_npost_mat,
                                     loaded_result.d_var_post_d_x_post_ndim_npost_mat,
                                     "absdiff",
                                     0.0);
    }
#endif

    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "dense %.1e  gradient %.1e  term share %.1e  round trip %d",
            dense_err,
            grad_err,
            term_share_max,
            is_round_trip_same ? 1 : 0);
    const bool pass = dense_err <= kTolDense && grad_err <= kTolFdPost && term_share_max > 1e-3 && is_round_trip_same;
    return report(name.c_str(), pass, detail);
}

// The largest difference between two posteriors' queries, single and batch, the mean beside the variance and alone.
double calc_query_err(
        const gpflash::GpPosterior& posterior,
        const gpflash::GpPosterior& posterior_ref,
        const double mean_shift,
        const arma::mat& X_ndim_npost_mat) {
    gpflash::PosteriorOptions full_opts;
    full_opts.return_mean_grad = true;
    full_opts.return_var_grad = true;
    gpflash::PosteriorOptions mean_opts;
    mean_opts.return_var = false;
    mean_opts.return_mean_grad = true;
    const gpflash::PosteriorResult ref_result = posterior_ref.eval(X_ndim_npost_mat, full_opts);
    const arma::vec mean_ref_vec = ref_result.mean_post_vec + mean_shift;
    double max_err = 0.0;
    for (const gpflash::PosteriorOptions& post_opts : {full_opts, mean_opts}) {
        const gpflash::PosteriorResult batch_result = posterior.eval(X_ndim_npost_mat, post_opts);
        const gpflash::PosteriorResult single_result = posterior.eval(arma::vec(X_ndim_npost_mat.col(0)), post_opts);
        max_err = calc_max_err(max_err, calc_max_abs_diff(batch_result.mean_post_vec, mean_ref_vec));
        max_err = calc_max_err(max_err, std::fabs(single_result.mean_post_vec(0) - mean_ref_vec(0)));
        max_err = calc_max_err(
                max_err,
                calc_max_abs_diff(
                        arma::vectorise(batch_result.d_mean_post_d_x_post_ndim_npost_mat),
                        arma::vectorise(ref_result.d_mean_post_d_x_post_ndim_npost_mat)));
        if (!post_opts.return_var) continue;
        max_err = calc_max_err(max_err, calc_max_abs_diff(batch_result.var_post_vec, ref_result.var_post_vec));
        max_err = calc_max_err(
                max_err,
                calc_max_abs_diff(
                        arma::vectorise(batch_result.d_var_post_d_x_post_ndim_npost_mat),
                        arma::vectorise(ref_result.d_var_post_d_x_post_ndim_npost_mat)));
    }
    return max_err;
}

// Conditioning keeps the build's nugget and mean model weights. Under the trace bound the nugget is a function of the
// number of rows, so a reserve of n_obs gives the enlarged data's, and with the weights held the model is a zero-mean
// one on the values less the build's mean model. So the two posteriors compared have one and the same Sigma.
bool test_conditioning(const KernelCase& kernel_case, const DerCase& der_case) {
    const std::string name = make_test_name("conditioning", kernel_case, der_case);
    const int n_obs = 3;
    const arma::mat X_ndim_npost_mat = make_post_points(4);
    const arma::mat X_obs_mat = make_points(2, 5 + n_obs).tail_cols(n_obs) + 0.21;
    const arma::vec f_obs_vec = {0.3, -0.7, 1.1};
    const arma::vec sig2_obs_vec = {0.02, 0.05, 0.01};  // the training's 0.02, then others
    double query_err = 0.0, leave_one_out_err = 0.0;
    bool is_record_right = true;
    for (const double sig2_f_grad : {0.03, kNoisePerInput}) {
        PostInputs post_inputs = make_post_inputs(kernel_case, der_case, 0.02, sig2_f_grad);
        post_inputs.model_opts.cond_max = kCondMaxDense;
        post_inputs.model_opts.kmat_eig_max_ub_method = gpflash::EigMaxUbMethod::Trace;
        gpflash::PosteriorBuildOptions post_build_opts;
        post_build_opts.n_post_cond_obs_max = n_obs;
        const gpflash::GpPosterior base_posterior = gpflash::make_posterior(
                post_inputs.train_data, post_inputs.hp_val_struct, post_inputs.model_opts, post_build_opts);

        const auto make_obs_data = [&](const int i_first, const int i_last) {
            gpflash::TrainingData obs_data;
            obs_data.X_ndim_ntrain_mat = X_obs_mat.cols(i_first, i_last);
            obs_data.f_val_train_vec = f_obs_vec.subvec(i_first, i_last);
            obs_data.sig2_f_val_vec = sig2_obs_vec.subvec(i_first, i_last);
            return obs_data;
        };
        const auto condition = [&](const gpflash::GpPosterior& posterior) {
            gpflash::GpPosterior cond_posterior = posterior.condition_on_observations(make_obs_data(0, 0));
            cond_posterior.condition_on_observations_inplace(make_obs_data(1, n_obs - 1));
            return cond_posterior;
        };

        const double hp_beta = post_inputs.model_opts.has_mean_model_constant ? base_posterior.hp_beta_vec()(0) : 0.0;
        gpflash::TrainingData all_data = post_inputs.train_data;
        const int n_train = static_cast<int>(all_data.X_ndim_ntrain_mat.n_cols);
        all_data.X_ndim_ntrain_mat = arma::join_horiz(all_data.X_ndim_ntrain_mat, X_obs_mat);
        all_data.f_val_train_vec = arma::join_cols(all_data.f_val_train_vec, f_obs_vec) - hp_beta;
        all_data.sig2_f_val_vec = arma::join_cols(arma::vec(0.02 * arma::ones<arma::vec>(n_train)), sig2_obs_vec);
        all_data.sig2_f_val = 0.0;
        all_data.n_train_w_der = der_case.n_train_w_der > 0 ? der_case.n_train_w_der : n_train;
        gpflash::ModelOptions zero_mean_opts = post_inputs.model_opts;
        zero_mean_opts.has_mean_model_constant = false;
        const gpflash::GpPosterior ref_posterior =
                gpflash::make_posterior(all_data, post_inputs.hp_val_struct, zero_mean_opts);
        const gpflash::LeaveOneOutResult ref_leave_one_out_result = ref_posterior.calc_leave_one_out();

        std::vector<gpflash::GpPosterior> cond_posterior_vec = {condition(base_posterior)};
#if GPFLASH_HAVE_POSTERIOR_CACHE
        const std::string path = "test_grad_enh_conditioning.h5";
        base_posterior.save_precompute(path);
        cond_posterior_vec.push_back(condition(gpflash::load_posterior(path)));
        std::remove(path.c_str());
#endif
        for (const gpflash::GpPosterior& cond_posterior : cond_posterior_vec) {
            query_err =
                    calc_max_err(query_err, calc_query_err(cond_posterior, ref_posterior, hp_beta, X_ndim_npost_mat));
            const gpflash::LeaveOneOutResult leave_one_out_result = cond_posterior.calc_leave_one_out();
            leave_one_out_err = calc_max_err(
                    leave_one_out_err,
                    calc_max_abs_diff(leave_one_out_result.residual_vec, ref_leave_one_out_result.residual_vec));
            leave_one_out_err = calc_max_err(
                    leave_one_out_err,
                    calc_max_abs_diff(leave_one_out_result.var_post_vec, ref_leave_one_out_result.var_post_vec));
            // The noise record: the training's one variance, then each observation's own.
            is_record_right =
                    is_record_right
                    && arma::approx_equal(
                            cond_posterior.post_model_info().sig2_f_val_vec, all_data.sig2_f_val_vec, "absdiff", 0.0);
        }
    }
    char detail[gpflash_test::kDetailLen];
    std::snprintf(
            detail,
            sizeof(detail),
            "queries %.1e  leave-one-out %.1e  record %d",
            query_err,
            leave_one_out_err,
            static_cast<int>(is_record_right));
    return report(name.c_str(), query_err <= kTolDense && leave_one_out_err <= kTolDense && is_record_right, detail);
}

bool test_leave_one_out(const KernelCase& kernel_case, const DerCase& der_case) {
    const std::string name = make_test_name("leave_one_out", kernel_case, der_case);
    double max_err = 0.0;
    for (const double sig2_f_grad : {0.0, 0.03, kNoisePerInput}) {
        PostInputs post_inputs = make_post_inputs(kernel_case, der_case, 0.02, sig2_f_grad);
        post_inputs.model_opts.cond_max = kCondMaxDense;
        const gpflash::LeaveOneOutResult leave_one_out_result =
                gpflash::make_posterior(post_inputs.train_data, post_inputs.hp_val_struct, post_inputs.model_opts)
                        .calc_leave_one_out();
        const DenseModel dense_model(kernel_case, post_inputs);
        for (arma::uword i_train = 0; i_train < leave_one_out_result.residual_vec.n_elem; ++i_train) {
            const DenseModel::LeaveOneOutRef ref = dense_model.calc_leave_one_out(i_train);
            const double var_obs = ref.var_post + ref.nugget_noise;
            const double standardized_residual = ref.residual / std::sqrt(var_obs);
            max_err = calc_max_err(max_err, calc_rel_diff(leave_one_out_result.residual_vec(i_train), ref.residual));
            max_err = calc_max_err(max_err, calc_rel_diff(leave_one_out_result.var_post_vec(i_train), ref.var_post));
            max_err = calc_max_err(
                    max_err, calc_rel_diff(leave_one_out_result.nugget_noise_vec(i_train), ref.nugget_noise));
            max_err = calc_max_err(
                    max_err,
                    calc_rel_diff(leave_one_out_result.standardized_residual_vec(i_train), standardized_residual));
        }
    }
    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "err %.1e", max_err);
    return report(name.c_str(), max_err <= kTolDense, detail);
}

}  // namespace

// 12) The paths read one row per training point, where a gradient-enhanced one may own several.
bool test_unsupported(const KernelCase& kernel_case, const DerCase& der_case) {
    const std::string name = make_test_name("unsupported", kernel_case, der_case);
    const PostInputs post_inputs = make_post_inputs(kernel_case, der_case, 0.02, 0.03);
    const gpflash::GpPosterior posterior =
            gpflash::make_posterior(post_inputs.train_data, post_inputs.hp_val_struct, post_inputs.model_opts);
    const bool is_paths_refused = rejects([&] { posterior.make_sample_paths(2); });
    return report(name.c_str(), is_paths_refused);
}

int main() {
    std::printf("== GpFlash gradient-enhanced posterior ==\n");
    bool ok = true;
    const KernelCase sq_exp_case = make_sq_exp_case();
    const KernelCase matern_case = make_matern_case();
    std::vector<KernelCase> kernel_cases = {
            sq_exp_case, matern_case, gpflash_test::make_rat_quad_case(), gpflash_test::make_periodic_case()};
    for (const KernelCase& symmetry_case : gpflash_test::make_symmetry_cases()) kernel_cases.push_back(symmetry_case);
    const std::vector<DerCase> der_cases = {
            {"all", 0, 0}, {"some points", 3, 0}, {"some inputs", 0, 1}, {"some of both", 2, 1}};
    for (const KernelCase& kernel_case : kernel_cases)
        for (const DerCase& der_case : der_cases) {
            ok &= test_dense_post(kernel_case, der_case);
            ok &= test_training_point(kernel_case, der_case);
            ok &= test_post_grad_vs_fd(kernel_case, der_case);
            ok &= test_batch_vs_single(kernel_case, der_case);
            for (const double sig2_f_grad : {0.03, kNoisePerInput})
                ok &= test_cache(kernel_case, der_case, sig2_f_grad);
            ok &= test_joint_post(kernel_case, der_case);
            ok &= test_mean_only(kernel_case, der_case);
            ok &= test_mean_grad_only(kernel_case, der_case);
            if (kernel_case.is_even_symmetry)
                ok &= test_mean_model_var(kernel_case, der_case);  // an odd model has no constant
            ok &= test_conditioning(kernel_case, der_case);
            ok &= test_leave_one_out(kernel_case, der_case);
            ok &= test_unsupported(kernel_case, der_case);
        }
    std::printf("\n%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");

    return ok ? 0 : 1;
}
