/**
 * PosteriorSamplePaths.hpp -- functions drawn from the posterior. Each path is one function, which can be evaluated
 * anywhere, with its gradient, and optimized. By Matheron's rule (Wilson et al., 2020):
 *
 *     path(x) = basis(x)^T hp_beta_vec + f(x) + sigma_k^2 k(x, X)^T v,   v = Sigma^-1 (r - f(X) - eps)
 *
 * f is a draw from the GP prior, eps ~ N(0, D) a draw of what Sigma's diagonal adds to the signal's (the noise variance
 * and the nugget, PosteriorLeaveOneOut.hpp), and r = f_val_train - Basis hp_beta_vec the residual. Cov(f(X) + eps) =
 * Sigma, so the paths' mean is GpFlash's posterior mean and their covariance its posterior covariance, nugget included,
 * with the mean model weights held fixed: the paths leave out the mean model variance (include_mean_model_var). v =
 * Sigma^-1 r - Sigma^-1 (f(X) + eps) reuses the stored solve, so n_path paths cost O(n_train^2 n_path) beyond the prior
 * draws. Every row of the posterior counts, its conditioned observations included.
 *
 * The prior draw is a sum of n_fourier_term random Fourier features (Rahimi and Recht, 2007):
 *
 *     f(x) = sigma_k sqrt(2 / n_fourier_term) sum_t w_t cos(omega_t^T ydot(x) + phase_t),   w_t ~ N(0, 1)
 *
 * with ydot(x) = hp_gamma .* (x - x_center), the frequencies omega_t from the kernel's spectral density
 * (KernelBase::draw_spectral_var) and the phases uniform on [0, 2 pi). The paths' mean is exact; their covariance is
 * the posterior's up to the features' error, of order sigma_k^2 n_fourier_term^(-1/2). The error is at the prior's
 * scale, so where the posterior variance is far below sigma_k^2, as near dense data, the paths' variance can be off by
 * a large factor, either way, as any random Fourier feature path's can: at 1024 features, from a few percent to a few
 * times the posterior's where that is 1e-4 of sigma_k^2. A symmetry model's prior draw is
 * (f(x) + parity f(S x)) / sqrt(2), whose covariance is k(x, y) + parity k(S x, y), the symmetry kernel's.
 *
 * The paths share the frequencies and phases; each has its own w and eps. All are drawn from one std::mt19937_64 in a
 * fixed order (RandomDraw.hpp), so a seed gives the same paths on every platform, up to rounding. Kernels without a
 * spectral draw, and those that map their points (n_feature > n_dim), have no paths.
 */
#pragma once

#include <algorithm>  // std::max, calc_n_post_block
#include <armadillo>
#include <cmath>   // std::sqrt
#include <random>  // std::mt19937_64
#include <string>
#include <utility>  // std::move

#include "gpflash/core/Errors.hpp"                          // ErrorInvalidInput, ErrorNotImplemented, the checks
#include "gpflash/core/Platform.hpp"                        // ScopedThreadLimit
#include "gpflash/core/RandomDraw.hpp"                      // draw_std_normal_val, draw_uniform_val
#include "gpflash/inputs/HpVal.hpp"                         // calc_hp_kern_extra_ptr
#include "gpflash/kernels/KernelDispatch.hpp"               // kernel_by_id
#include "gpflash/linear_algebra/ReservedCholFactor.hpp"    // the solves against the factor
#include "gpflash/posterior_cache/PosteriorPrecompute.hpp"  // PosteriorPrecompute
#include "gpflash/posterior_eval/PosteriorGrad.hpp"         // calc_q_Hr_prod_batch_mat and its mirrored counterpart
#include "gpflash/posterior_eval/PosteriorLeaveOneOut.hpp"  // calc_train_nugget_noise_vec
#include "gpflash/posterior_eval/PosteriorQuery.hpp"        // build_post_cross_cov_batch, check_post_points

namespace gpflash {

struct SamplePathOptions {
    // Random Fourier features in the prior draw; the paths' covariance error is of order sigma_k^2
    // n_fourier_term^(-1/2), as the file comment above details.
    int n_fourier_term = 1024;
};

// Each point's value on its own path, and the gradient with respect to the point.
struct SamplePathResult {
    arma::vec path_val_vec;                        // (n_post)
    arma::mat d_path_val_d_x_post_ndim_npost_mat;  // one column per point; empty unless asked for
};

class PosteriorSamplePaths {
   public:
    // n_path paths of the posterior post_precompute holds, drawn from seed. The paths keep what they evaluate, so they
    // outlive the posterior and do not change with it.
    PosteriorSamplePaths(
            const kernel::KernelBase& kern_fun,
            const detail::PosteriorPrecompute& post_precompute,
            const int n_path,
            const arma::u64 seed,
            const SamplePathOptions& sample_path_opts)
            : kernel_id_(kern_fun.kernel_id()) {
        const char* caller = "GpPosterior::make_sample_paths";
        detail::check_positive_count(n_path, "n_path", caller);
        if (post_precompute.has_f_grad())
            throw ErrorInvalidInput(
                    detail::error_prefix(caller, "the posterior")
                    + " is gradient-enhanced, whose paths would need the derivative rows' features; sample paths of a "
                      "gradient-enhanced posterior are not supported.");
        detail::check_positive_count(sample_path_opts.n_fourier_term, "SamplePathOptions::n_fourier_term", caller);
        detail::check_has_variance_data(
                post_precompute, caller, "Sample paths solve against the factor: load a file with its variance data.");
        if (post_precompute.n_feature != post_precompute.n_dim)
            throw ErrorNotImplemented(
                    std::string("gpflash::GpPosterior::make_sample_paths: ") + kern_fun.kernel_name()
                    + " maps its points, so its sample paths are not implemented.");
        copy_mean_query_fields(post_precompute);

        const arma::uword n_feature = static_cast<arma::uword>(post_precompute.n_feature);
        const arma::uword n_train = static_cast<arma::uword>(post_precompute.n_train);
        const arma::uword n_fourier_term = static_cast<arma::uword>(sample_path_opts.n_fourier_term);
        const ScopedThreadLimit thread_limit(calc_n_thread_post_var(
                static_cast<std::ptrdiff_t>(n_train * (n_fourier_term + static_cast<arma::uword>(n_path)))));
        const double* hp_kern_extra_ptr = detail::calc_hp_kern_extra_ptr(post_precompute.hp_kern_extra_vec);
        std::mt19937_64 rng(seed);

        // 1. Each frequency is its own lambda^(1/2) times a standard normal per feature.
        frequency_nfeature_nfourierterm_mat_.set_size(n_feature, n_fourier_term);
        for (arma::uword i_term = 0; i_term < n_fourier_term; ++i_term) {
            const double frequency_scale = std::sqrt(kern_fun.draw_spectral_var(rng, hp_kern_extra_ptr));
            for (arma::uword i_feature = 0; i_feature < n_feature; ++i_feature)
                frequency_nfeature_nfourierterm_mat_(i_feature, i_term) =
                        frequency_scale * detail::draw_std_normal_val(rng);
        }
        // 2. The phases.
        phase_vec_.set_size(n_fourier_term);
        for (double& phase_val : phase_vec_) phase_val = 2.0 * arma::datum::pi * detail::draw_uniform_val(rng);
        // 3. The weights, scaled once by sigma_k sqrt(2 / n_fourier_term), and by 1 / sqrt(2) for a symmetry model's
        // two terms.
        double weight_scale = std::sqrt(post_precompute_.hp_sig2_k * 2.0 / static_cast<double>(n_fourier_term));
        if (post_precompute_.symmetry_spec.is_on()) weight_scale /= std::sqrt(2.0);
        fourier_weight_nfourierterm_npath_mat_.set_size(n_fourier_term, static_cast<arma::uword>(n_path));
        for (double& weight_val : fourier_weight_nfourierterm_npath_mat_)
            weight_val = weight_scale * detail::draw_std_normal_val(rng);
        // 4. eps, sqrt(D_i) times a standard normal per row and path.
        const arma::vec nugget_noise_stddev_vec =
                arma::sqrt(detail::calc_train_nugget_noise_vec(kern_fun, post_precompute));
        arma::mat rhs_ntrain_npath_mat(n_train, static_cast<arma::uword>(n_path));
        for (arma::uword i_path = 0; i_path < rhs_ntrain_npath_mat.n_cols; ++i_path)
            for (arma::uword i_train = 0; i_train < n_train; ++i_train)
                rhs_ntrain_npath_mat(i_train, i_path) =
                        nugget_noise_stddev_vec(i_train) * detail::draw_std_normal_val(rng);

        // rhs_ntrain_npath_mat memory: IN eps, then f(X) + eps, then Sigma^-1 (f(X) + eps), OUT v.
        rhs_ntrain_npath_mat += calc_prior_val_all_path_mat(post_precompute.Ydot_nfeature_ntrain_mat);
        detail::solve_chol_forward_mat_inplace(post_precompute.L_Sigma_factor, rhs_ntrain_npath_mat);
        detail::solve_chol_transpose_mat_inplace(post_precompute.L_Sigma_factor, rhs_ntrain_npath_mat);
        rhs_ntrain_npath_mat *= -1.0;
        rhs_ntrain_npath_mat.each_col() += post_precompute.lin_sol_sigma_residual_vec;
        update_weight_ntrain_npath_mat_ = std::move(rhs_ntrain_npath_mat);
    }

    int n_path() const { return static_cast<int>(update_weight_ntrain_npath_mat_.n_cols); }
    int n_dim() const { return post_precompute_.n_dim; }
    int n_fourier_term() const { return static_cast<int>(phase_vec_.n_elem); }

    // Every path at every (n_dim, n_post) point: (n_post, n_path).
    arma::mat eval(const arma::mat& X_ndim_npost_mat) const {
        detail::check_post_points(
                X_ndim_npost_mat,
                post_precompute_,
                /*check_finite=*/true,
                "X_ndim_npost_mat",
                "PosteriorSamplePaths::eval");
        // Past one block of points, one call per block.
        const arma::uword n_post = X_ndim_npost_mat.n_cols;
        const arma::uword n_post_block = calc_n_post_block();
        if (n_post > n_post_block) {
            arma::mat path_val_npost_npath_mat(n_post, update_weight_ntrain_npath_mat_.n_cols);
            detail::for_each_post_block(
                    n_post, n_post_block, [&](const arma::uword idx_begin, const arma::uword idx_last) {
                        path_val_npost_npath_mat.rows(idx_begin, idx_last) =
                                eval(arma::mat(X_ndim_npost_mat.cols(idx_begin, idx_last)));
                    });
            return path_val_npost_npath_mat;
        }
        const ScopedThreadLimit thread_limit(calc_n_thread_post_var(calc_n_eval_entry(n_post)));
        const kernel::KernelBase& kern_fun = kernel::kernel_by_id(kernel_id_);
        const detail::PostCrossCovBatch post_cross_cov =
                detail::build_post_cross_cov_batch(kern_fun, post_precompute_, X_ndim_npost_mat, false);
        arma::mat path_val_npost_npath_mat =
                post_precompute_.hp_sig2_k * (post_cross_cov.K_nrow_npost_mat.t() * update_weight_ntrain_npath_mat_);
        path_val_npost_npath_mat += calc_prior_val_all_path_mat(post_cross_cov.Ydot_nfeature_npost_mat);
        path_val_npost_npath_mat.each_col() +=
                post_precompute_.mean_model.calc_prior_mean_val_vec(X_ndim_npost_mat, post_precompute_.hp_beta_vec);
        return path_val_npost_npath_mat;
    }

    // Point p on path idx_path_vec(p), and with return_grad its gradient: for a caller whose points differ by path,
    // as each path's own optimization does.
    SamplePathResult eval_paired(
            const arma::mat& X_ndim_npost_mat, const arma::uvec& idx_path_vec, const bool return_grad) const {
        const char* caller = "PosteriorSamplePaths::eval_paired";
        detail::check_post_points(
                X_ndim_npost_mat, post_precompute_, /*check_finite=*/true, "X_ndim_npost_mat", caller);
        detail::check_vec_len(idx_path_vec, static_cast<int>(X_ndim_npost_mat.n_cols), "idx_path_vec", caller);
        if (!idx_path_vec.is_empty() && idx_path_vec.max() >= update_weight_ntrain_npath_mat_.n_cols)
            throw ErrorInvalidInput(
                    detail::error_prefix(caller, "idx_path_vec") + " holds a path index of "
                    + std::to_string(idx_path_vec.max()) + "; there are " + std::to_string(n_path()) + " paths.");
        // Past one block of points, one call per block.
        const arma::uword n_post = X_ndim_npost_mat.n_cols;
        const arma::uword n_post_block = calc_n_post_block();
        if (n_post > n_post_block) {
            SamplePathResult sample_path_result;
            sample_path_result.path_val_vec.set_size(n_post);
            if (return_grad)
                sample_path_result.d_path_val_d_x_post_ndim_npost_mat.set_size(X_ndim_npost_mat.n_rows, n_post);
            detail::for_each_post_block(
                    n_post, n_post_block, [&](const arma::uword idx_begin, const arma::uword idx_last) {
                        const SamplePathResult block_result = eval_paired(
                                arma::mat(X_ndim_npost_mat.cols(idx_begin, idx_last)),
                                arma::uvec(idx_path_vec.subvec(idx_begin, idx_last)),
                                return_grad);
                        sample_path_result.path_val_vec.subvec(idx_begin, idx_last) = block_result.path_val_vec;
                        if (return_grad)
                            sample_path_result.d_path_val_d_x_post_ndim_npost_mat.cols(idx_begin, idx_last) =
                                    block_result.d_path_val_d_x_post_ndim_npost_mat;
                    });
            return sample_path_result;
        }
        const ScopedThreadLimit thread_limit(calc_n_thread_post_var(calc_n_eval_entry(n_post)));
        const kernel::KernelBase& kern_fun = kernel::kernel_by_id(kernel_id_);
        // Not const: the gradient below scales its c^(rdot) in place.
        detail::PostCrossCovBatch post_cross_cov =
                detail::build_post_cross_cov_batch(kern_fun, post_precompute_, X_ndim_npost_mat, return_grad);
        const arma::mat& Ydot_nfeature_npost_mat = post_cross_cov.Ydot_nfeature_npost_mat;
        const double parity_sign = post_precompute_.symmetry_spec.parity_sign();
        const bool is_symmetry = post_precompute_.symmetry_spec.is_on();
        arma::vec feature_mirror_sign_vec;
        if (is_symmetry)
            feature_mirror_sign_vec =
                    kern_fun.calc_feature_mirror_sign_vec(post_precompute_.symmetry_spec.mirror_sign_vec);

        // The update term, sigma_k^2 k_*^T v per point, and the mean model. Each point reads its own path's columns of
        // v and w in place, rather than through a gathered copy per point.
        SamplePathResult sample_path_result;
        arma::vec& path_val_vec = sample_path_result.path_val_vec;
        path_val_vec = post_precompute_.hp_sig2_k
                * calc_paired_col_dot_vec(
                               post_cross_cov.K_nrow_npost_mat, update_weight_ntrain_npath_mat_, idx_path_vec);
        path_val_vec +=
                post_precompute_.mean_model.calc_prior_mean_val_vec(X_ndim_npost_mat, post_precompute_.hp_beta_vec);

        // The prior draw, f(x) = w^T cos(Omega^T ydot + phase), and its mirrored term.
        arma::mat sin_nfourierterm_npost_mat;
        arma::mat* sin_mat_ptr = return_grad ? &sin_nfourierterm_npost_mat : nullptr;
        path_val_vec += calc_paired_col_dot_vec(
                calc_fourier_cos_mat(Ydot_nfeature_npost_mat, sin_mat_ptr),
                fourier_weight_nfourierterm_npath_mat_,
                idx_path_vec);
        arma::mat Ydot_mirror_nfeature_npost_mat, sin_mirror_nfourierterm_npost_mat;
        if (is_symmetry) {
            Ydot_mirror_nfeature_npost_mat =
                    detail::calc_mirrored_points_mat(Ydot_nfeature_npost_mat, feature_mirror_sign_vec);
            arma::mat* sin_mirror_mat_ptr = return_grad ? &sin_mirror_nfourierterm_npost_mat : nullptr;
            path_val_vec += parity_sign
                    * calc_paired_col_dot_vec(
                                    calc_fourier_cos_mat(Ydot_mirror_nfeature_npost_mat, sin_mirror_mat_ptr),
                                    fourier_weight_nfourierterm_npath_mat_,
                                    idx_path_vec);
        }
        if (!return_grad) return sample_path_result;

        // The update term's gradient, as the posterior mean's with v in place of Sigma^-1 r (PosteriorGrad.hpp).
        // kern_common_rdot memory: IN c^(rdot), OUT q = c^(rdot) .* v, each point with its own path's v.
        mul_paired_cols_inplace(
                post_cross_cov.kern_common_rdot_ntrain_npost_mat, update_weight_ntrain_npath_mat_, idx_path_vec);
        arma::mat q_Hr_prod_ndim_npost_mat = detail::calc_q_Hr_prod_batch_mat(
                kern_fun, post_precompute_, Ydot_nfeature_npost_mat, post_cross_cov.kern_common_rdot_ntrain_npost_mat);
        if (is_symmetry) {
            mul_paired_cols_inplace(
                    post_cross_cov.kern_common_rdot_mirror_ntrain_npost_mat,
                    update_weight_ntrain_npath_mat_,
                    idx_path_vec);
            q_Hr_prod_ndim_npost_mat += detail::calc_q_Hr_prod_mirror_batch_mat(
                    kern_fun,
                    post_precompute_,
                    Ydot_nfeature_npost_mat,
                    post_cross_cov.kern_common_rdot_mirror_ntrain_npost_mat);
        }
        arma::mat& d_path_val_d_x_post_ndim_npost_mat = sample_path_result.d_path_val_d_x_post_ndim_npost_mat;
        d_path_val_d_x_post_ndim_npost_mat = post_precompute_.hp_sig2_k * q_Hr_prod_ndim_npost_mat;

        // The prior draw's: d(f)/d(ydot) = -Omega (sin .* w), and d(ydot)/d(x) = hp_gamma; sin is scaled by w in place.
        // The mirrored term's ydot is the feature signs times the point's, so its derivative carries them.
        mul_paired_cols_inplace(sin_nfourierterm_npost_mat, fourier_weight_nfourierterm_npath_mat_, idx_path_vec);
        arma::mat d_prior_d_ydot_nfeature_npost_mat =
                -frequency_nfeature_nfourierterm_mat_ * sin_nfourierterm_npost_mat;
        if (is_symmetry) {
            mul_paired_cols_inplace(
                    sin_mirror_nfourierterm_npost_mat, fourier_weight_nfourierterm_npath_mat_, idx_path_vec);
            arma::mat d_mirror_d_ydot_nfeature_npost_mat =
                    -frequency_nfeature_nfourierterm_mat_ * sin_mirror_nfourierterm_npost_mat;
            d_mirror_d_ydot_nfeature_npost_mat.each_col() %= feature_mirror_sign_vec;
            d_prior_d_ydot_nfeature_npost_mat += parity_sign * d_mirror_d_ydot_nfeature_npost_mat;
        }
        d_prior_d_ydot_nfeature_npost_mat.each_col() %= post_precompute_.hp_gamma_vec;
        d_path_val_d_x_post_ndim_npost_mat += d_prior_d_ydot_nfeature_npost_mat;

        post_precompute_.mean_model.add_d_prior_mean_d_x_post_inplace(
                X_ndim_npost_mat, post_precompute_.hp_beta_vec, d_path_val_d_x_post_ndim_npost_mat);
        detail::check_all_finite_vals(path_val_vec, "SamplePathResult::path_val_vec", caller);
        return sample_path_result;
    }

   private:
    // Points per block, for a query's (n_train, n_post) and (n_fourier_term, n_post) matrices.
    arma::uword calc_n_post_block() const {
        return detail::calc_n_post_block(std::max(update_weight_ntrain_npath_mat_.n_rows, phase_vec_.n_elem));
    }

    // The entries an evaluation at n_post points forms: the cross-covariance's and the Fourier features'.
    std::ptrdiff_t calc_n_eval_entry(const arma::uword n_post) const {
        return static_cast<std::ptrdiff_t>(n_post * (update_weight_ntrain_npath_mat_.n_rows + phase_vec_.n_elem));
    }

    kernel::KernelId kernel_id_;
    // The fields a mean query reads (build_post_cross_cov_batch, calc_q_Hr_prod_batch_mat, the mean model), without
    // the factor, which only the draws above solve against.
    detail::PosteriorPrecompute post_precompute_;
    arma::mat frequency_nfeature_nfourierterm_mat_;    // Omega
    arma::vec phase_vec_;                              // (n_fourier_term)
    arma::mat fourier_weight_nfourierterm_npath_mat_;  // w, scaled (step 3 of the constructor)
    arma::mat update_weight_ntrain_npath_mat_;         // v

    void copy_mean_query_fields(const detail::PosteriorPrecompute& post_precompute) {
        post_precompute_.n_dim = post_precompute.n_dim;
        post_precompute_.n_feature = post_precompute.n_feature;
        post_precompute_.n_train = post_precompute.n_train;
        post_precompute_.Ydot_nfeature_ntrain_mat = post_precompute.Ydot_nfeature_ntrain_mat;
        post_precompute_.ydot_train_sq_norm_vec = post_precompute.ydot_train_sq_norm_vec;
        post_precompute_.symmetry_spec = post_precompute.symmetry_spec;
        post_precompute_.x_center_vec = post_precompute.x_center_vec;
        post_precompute_.hp_gamma_vec = post_precompute.hp_gamma_vec;
        post_precompute_.hp_kern_extra_vec = post_precompute.hp_kern_extra_vec;
        post_precompute_.hp_sig2_k = post_precompute.hp_sig2_k;
        post_precompute_.mean_model = post_precompute.mean_model;
        post_precompute_.hp_beta_vec = post_precompute.hp_beta_vec;
    }

    // Column p of A dotted with column idx_path_vec(p) of B, (n_point).
    static arma::vec calc_paired_col_dot_vec(
            const arma::mat& A_mat, const arma::mat& B_mat, const arma::uvec& idx_path_vec) {
        arma::vec dot_vec(A_mat.n_cols, arma::fill::none);
        for (arma::uword i_col = 0; i_col < A_mat.n_cols; ++i_col)
            dot_vec(i_col) = arma::dot(A_mat.col(i_col), B_mat.col(idx_path_vec(i_col)));
        return dot_vec;
    }

    // Column p of A times column idx_path_vec(p) of B, elementwise, into A.
    static void mul_paired_cols_inplace(arma::mat& A_mat, const arma::mat& B_mat, const arma::uvec& idx_path_vec) {
        for (arma::uword i_col = 0; i_col < A_mat.n_cols; ++i_col) A_mat.col(i_col) %= B_mat.col(idx_path_vec(i_col));
    }

    // cos(Omega^T Ydot + phase), (n_fourier_term, n_point), and the sine of the same into sin_out where it is not null.
    arma::mat calc_fourier_cos_mat(const arma::mat& Ydot_nfeature_npoint_mat, arma::mat* sin_out) const {
        arma::mat arg_nfourierterm_npoint_mat = frequency_nfeature_nfourierterm_mat_.t() * Ydot_nfeature_npoint_mat;
        arg_nfourierterm_npoint_mat.each_col() += phase_vec_;
        if (sin_out != nullptr) *sin_out = arma::sin(arg_nfourierterm_npoint_mat);
        return arma::cos(arg_nfourierterm_npoint_mat);
    }

    // The prior draw of every path at (n_feature, n_point) scaled points, (n_point, n_path), its mirrored term
    // included.
    arma::mat calc_prior_val_all_path_mat(const arma::mat& Ydot_nfeature_npoint_mat) const {
        arma::mat prior_val_npoint_npath_mat =
                calc_fourier_cos_mat(Ydot_nfeature_npoint_mat, nullptr).t() * fourier_weight_nfourierterm_npath_mat_;
        if (post_precompute_.symmetry_spec.is_on()) {
            const kernel::KernelBase& kern_fun = kernel::kernel_by_id(kernel_id_);
            const arma::mat Ydot_mirror_nfeature_npoint_mat = detail::calc_mirrored_points_mat(
                    Ydot_nfeature_npoint_mat,
                    kern_fun.calc_feature_mirror_sign_vec(post_precompute_.symmetry_spec.mirror_sign_vec));
            prior_val_npoint_npath_mat += post_precompute_.symmetry_spec.parity_sign()
                    * (calc_fourier_cos_mat(Ydot_mirror_nfeature_npoint_mat, nullptr).t()
                       * fourier_weight_nfourierterm_npath_mat_);
        }
        return prior_val_npoint_npath_mat;
    }
};

}  // namespace gpflash
