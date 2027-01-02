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
 * draws. Every row of the posterior counts, its conditioned observations included, and in a gradient-enhanced model the
 * derivative rows, where f(X) is the draw's derivative.
 *
 * The prior draw is a sum of n_fourier_term random Fourier features (Rahimi and Recht, 2007):
 *
 *     f(x) = sigma_k sqrt(2 / n_fourier_term) sum_t w_t cos(omega_t^T ydot(x) + phase_t),   w_t ~ N(0, 1)
 *
 * with ydot(x) the kernel's scaled point, hp_gamma .* (x - x_center) for a radial kernel, the frequencies omega_t from
 * its spectral density (KernelBase::draw_spectral_var) and the phases uniform on [0, 2 pi). A sum of products of
 * kernels has n_fourier_term features for each term, whose weights take the term's share of sigma_k^2. The frequencies
 * of a product's factors are independent, each in its factor's part of ydot, since the factors multiply:
 *
 *     E[cos(omega_1^T rdot_1 + omega_2^T rdot_2)] = k_1 k_2   for symmetric densities
 *
 * The paths' mean is exact; their covariance is the posterior's up to the features' error, of order sigma_k^2
 * n_fourier_term^(-1/2). The error is at the prior's scale, so where the posterior variance is far below sigma_k^2, as
 * near dense data, the paths' variance can be off by a large factor, either way, as any random Fourier feature path's
 * can: at 1024 features, from a few percent to a few times the posterior's where that is 1e-4 of sigma_k^2. A symmetry
 * model's prior draw is (f(x) + parity f(S x)) / sqrt(2), whose covariance is k(x, y) + parity k(S x, y), the symmetry
 * kernel's.
 *
 * The paths share the frequencies and phases; each has its own w and eps. All are drawn from one std::mt19937_64 in a
 * fixed order (RandomDraw.hpp), so a seed gives the same paths on every platform, up to rounding. A kernel without a
 * spectral draw has no paths, alone or in a sum of products.
 */
#pragma once

#include <algorithm>  // std::max, calc_n_post_block
#include <armadillo>
#include <cmath>   // std::sqrt
#include <memory>  // std::shared_ptr
#include <random>  // std::mt19937_64
#include <string>
#include <utility>  // std::move

#include "gpflash/core/Errors.hpp"                // ErrorInvalidInput, the checks
#include "gpflash/core/PerformanceConstants.hpp"  // PERF_OMP_POST_ENTRY_PER_THREAD
#include "gpflash/core/RandomDraw.hpp"            // draw_std_normal_val, draw_uniform_val
#include "gpflash/core/ThreadLimit.hpp"           // ScopedThreadLimit, calc_n_thread_post_batch, calc_n_thread_post_var
#include "gpflash/inputs/HpVal.hpp"               // calc_hp_kern_extra_ptr
#include "gpflash/inputs/KernMatRowLayout.hpp"    // KernMatRowLayout
#include "gpflash/kernels/KernelBase.hpp"         // kernel::KernelBase
#include "gpflash/linear_algebra/InnerProducts.hpp"         // calc_dot_prod_simd
#include "gpflash/linear_algebra/ReservedCholFactor.hpp"    // the solves against the factor
#include "gpflash/linear_algebra/VecLoops.hpp"              // add_scaled_inplace, multiply_inplace
#include "gpflash/linear_algebra/VectorMath.hpp"            // fill_cos, fill_sin
#include "gpflash/posterior_cache/PosteriorModelInfo.hpp"   // PosteriorModelInfo
#include "gpflash/posterior_cache/PosteriorPrecompute.hpp"  // PosteriorPrecompute
#include "gpflash/posterior_eval/PosteriorGrad.hpp"         // calc_d_cross_kern_sum_d_x_post_mat
#include "gpflash/posterior_eval/PosteriorLeaveOneOut.hpp"  // calc_sigma_diag_vec, calc_train_nugget_noise_vec
#include "gpflash/posterior_eval/PosteriorQuery.hpp"        // build_post_cross_cov_batch, check_post_points

namespace gpflash {

struct SamplePathOptions {
    // Random Fourier features in the prior draw, for each term of a sum of kernels; the paths' covariance error is of
    // order sigma_k^2 n_fourier_term^(-1/2), as the file comment above details.
    int n_fourier_term = 1024;
};

// Each point's value on its own path, and the gradient with respect to the point.
struct SamplePathResult {
    arma::vec path_val_vec;                        // (n_post)
    arma::mat d_path_val_d_x_post_ndim_npost_mat;  // one column per point; empty unless asked for
};

namespace detail {

// D (n_row), Sigma's diagonal less the signal's. A derivative row's Sigma_ii is (1 + eta) (sigma_k^2 K_ii + V_ii), with
// V_ii its noise variance, so its D_ii = Sigma_ii - sigma_k^2 K_ii = V_ii + eta / (1 + eta) Sigma_ii.
inline arma::vec calc_row_nugget_noise_vec(
        const kernel::KernelBase& kern_fun,
        const PosteriorPrecompute& post_precompute,
        const cache::PosteriorModelInfo& post_model_info) {
    const KernMatRowLayout& layout = post_precompute.kern_mat_row_layout;
    const arma::vec sigma_diag_nrow_vec = calc_sigma_diag_vec(post_precompute);
    const arma::vec val_nugget_noise_vec = calc_train_nugget_noise_vec(kern_fun, post_precompute, sigma_diag_nrow_vec);
    if (!layout.has_f_grad()) return val_nugget_noise_vec;

    arma::vec sig2_f_grad_vec = post_model_info.sig2_f_grad_vec;
    if (sig2_f_grad_vec.is_empty())
        sig2_f_grad_vec = post_model_info.sig2_f_grad * arma::ones<arma::vec>(static_cast<arma::uword>(layout.n_der));
    const double nugget_share = post_model_info.kmat_eta / (1.0 + post_model_info.kmat_eta);
    arma::vec nugget_noise_nrow_vec(layout.n_row(), arma::fill::none);
    for (int i_row = 0; i_row < layout.n_row(); ++i_row) {
        const int idx_row_in_blk = layout.idx_row_in_blk(i_row);
        if (idx_row_in_blk == 0)
            nugget_noise_nrow_vec(i_row) = val_nugget_noise_vec(layout.idx_point(i_row));
        else
            nugget_noise_nrow_vec(i_row) =
                    sig2_f_grad_vec(idx_row_in_blk - 1) + nugget_share * sigma_diag_nrow_vec(i_row);
    }
    return nugget_noise_nrow_vec;
}

}  // namespace detail

class PosteriorSamplePaths {
   public:
    // n_path paths of the posterior post_precompute holds, drawn from seed. The paths keep what they evaluate, so they
    // outlive the posterior and do not change with it.
    PosteriorSamplePaths(
            std::shared_ptr<const kernel::KernelBase> kern_fun_ptr,
            const detail::PosteriorPrecompute& post_precompute,
            const cache::PosteriorModelInfo& post_model_info,
            const int n_path,
            const arma::u64 seed,
            const SamplePathOptions& sample_path_opts)
            : kern_fun_ptr_(std::move(kern_fun_ptr)), n_fourier_term_(sample_path_opts.n_fourier_term) {
        const char* caller = "GpPosterior::make_sample_paths";
        detail::check_positive_count(n_path, "n_path", caller);
        detail::check_positive_count(n_fourier_term_, "SamplePathOptions::n_fourier_term", caller);
        detail::check_has_variance_data(
                post_precompute, caller, "Sample paths solve against the factor: load a file with its variance data.");
        copy_mean_query_fields(post_precompute);
        std::mt19937_64 rng(seed);

        // 1. The frequencies, and the prior variance that each term's features share.
        const arma::vec term_share_vec = draw_frequencies_and_term_share_vec(rng);
        const arma::uword n_row = static_cast<arma::uword>(post_precompute.kern_mat_row_layout.n_row());
        const arma::uword n_feature_row = frequency_nfeature_nfourierterm_mat_.n_cols;
        const ScopedThreadLimit thread_limit(calc_n_thread_post_var(
                static_cast<std::ptrdiff_t>(n_row * (n_feature_row + static_cast<arma::uword>(n_path)))));
        // 2. The phases.
        phase_vec_.set_size(n_feature_row);
        for (double& phase_val : phase_vec_) phase_val = 2.0 * arma::datum::pi * detail::draw_uniform_val(rng);
        // 3. The weights, scaled once by sigma_k sqrt(2 / n_fourier_term), by the square root of the term's share, and
        // by 1 / sqrt(2) for a symmetry model's two terms.
        double weight_scale = std::sqrt(post_precompute_.hp_sig2_k * 2.0 / static_cast<double>(n_fourier_term_));
        if (post_precompute_.symmetry_spec.is_on()) weight_scale /= std::sqrt(2.0);
        const arma::vec weight_stddev_vec =
                weight_scale * arma::vectorise(arma::repmat(arma::sqrt(term_share_vec).t(), n_fourier_term_, 1));
        fourier_weight_nfourierterm_npath_mat_.set_size(n_feature_row, static_cast<arma::uword>(n_path));
        fill_scaled_normals(weight_stddev_vec, rng, fourier_weight_nfourierterm_npath_mat_);
        // 4. eps, sqrt(D_i) times a standard normal per row and path.
        const arma::vec nugget_noise_stddev_vec =
                arma::sqrt(detail::calc_row_nugget_noise_vec(kern_fun(), post_precompute, post_model_info));
        arma::mat rhs_nrow_npath_mat(n_row, static_cast<arma::uword>(n_path));
        fill_scaled_normals(nugget_noise_stddev_vec, rng, rhs_nrow_npath_mat);

        // rhs_nrow_npath_mat memory: IN eps, then f(X) + eps, then Sigma^-1 (f(X) + eps), OUT v.
        rhs_nrow_npath_mat += calc_prior_row_all_path_mat(post_precompute.Ydot_nfeature_ntrain_mat);
        detail::solve_chol_forward_mat_inplace(post_precompute.L_Sigma_factor, rhs_nrow_npath_mat);
        detail::solve_chol_transpose_mat_inplace(post_precompute.L_Sigma_factor, rhs_nrow_npath_mat);
        rhs_nrow_npath_mat *= -1.0;
        rhs_nrow_npath_mat.each_col() += post_precompute.lin_sol_sigma_residual_vec;
        update_weight_nrow_npath_mat_ = std::move(rhs_nrow_npath_mat);
    }

    int n_path() const { return static_cast<int>(update_weight_nrow_npath_mat_.n_cols); }
    int n_dim() const { return post_precompute_.kern_mat_row_layout.n_dim; }
    int n_fourier_term() const { return n_fourier_term_; }  // for each term of a sum of kernels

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
            arma::mat path_val_npost_npath_mat(n_post, update_weight_nrow_npath_mat_.n_cols);
            detail::for_each_post_block(
                    n_post, n_post_block, [&](const arma::uword idx_begin, const arma::uword idx_last) {
                        path_val_npost_npath_mat.rows(idx_begin, idx_last) =
                                eval(arma::mat(X_ndim_npost_mat.cols(idx_begin, idx_last)));
                    });
            return path_val_npost_npath_mat;
        }
        const ScopedThreadLimit thread_limit(calc_n_thread_post_var(calc_n_eval_entry(n_post)));
        const detail::PostCrossCovBatch post_cross_cov = detail::build_post_cross_cov_batch(
                kern_fun(), post_precompute_, X_ndim_npost_mat, /*keep_cross_factors=*/false);
        arma::mat path_val_npost_npath_mat =
                post_precompute_.hp_sig2_k * (post_cross_cov.K_nrow_npost_mat.t() * update_weight_nrow_npath_mat_);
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
        if (!idx_path_vec.is_empty() && idx_path_vec.max() >= update_weight_nrow_npath_mat_.n_cols)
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
        const detail::PostCrossCovBatch post_cross_cov =
                detail::build_post_cross_cov_batch(kern_fun(), post_precompute_, X_ndim_npost_mat, return_grad);
        const arma::mat& Ydot_nfeature_npost_mat = post_cross_cov.Ydot_nfeature_npost_mat;
        // The update term, sigma_k^2 k_*^T v per point, and the mean model. Each point reads its own path's columns of
        // v and w in place, rather than through a gathered copy per point.
        SamplePathResult sample_path_result;
        arma::vec& path_val_vec = sample_path_result.path_val_vec;
        path_val_vec = post_precompute_.hp_sig2_k
                * calc_paired_col_dot_vec(post_cross_cov.K_nrow_npost_mat, update_weight_nrow_npath_mat_, idx_path_vec);
        path_val_vec +=
                post_precompute_.mean_model.calc_prior_mean_val_vec(X_ndim_npost_mat, post_precompute_.hp_beta_vec);

        // The prior draw, f(x) = w^T cos(Omega^T ydot + phase), and its mirrored term.
        FourierSines sines;
        FourierSines* sines_ptr = nullptr;
        if (return_grad) sines_ptr = &sines;
        path_val_vec += calc_paired_col_dot_vec(
                calc_fourier_cos_mat(Ydot_nfeature_npost_mat, sines_ptr),
                fourier_weight_nfourierterm_npath_mat_,
                idx_path_vec);
        if (!return_grad) return sample_path_result;

        // The update term's gradient, as the posterior mean's with v in place of Sigma^-1 r (PosteriorGrad.hpp).
        arma::mat& d_path_val_d_x_post_ndim_npost_mat = sample_path_result.d_path_val_d_x_post_ndim_npost_mat;
        d_path_val_d_x_post_ndim_npost_mat = post_precompute_.hp_sig2_k
                * detail::calc_d_cross_kern_sum_d_x_post_mat(
                                                     kern_fun(),
                                                     post_precompute_,
                                                     Ydot_nfeature_npost_mat,
                                                     post_cross_cov.post_cross_factors,
                                                     update_weight_nrow_npath_mat_.cols(idx_path_vec));
        mul_paired_cols_inplace(
                sines.sin_nfourierterm_npoint_mat, fourier_weight_nfourierterm_npath_mat_, idx_path_vec);
        mul_paired_cols_inplace(
                sines.sin_mirror_nfourierterm_npoint_mat, fourier_weight_nfourierterm_npath_mat_, idx_path_vec);
        d_path_val_d_x_post_ndim_npost_mat += calc_d_prior_d_x_mat(Ydot_nfeature_npost_mat, sines);
        post_precompute_.mean_model.add_d_prior_mean_d_x_post_inplace(
                X_ndim_npost_mat, post_precompute_.hp_beta_vec, d_path_val_d_x_post_ndim_npost_mat);
        detail::check_all_finite_vals(path_val_vec, "SamplePathResult::path_val_vec", caller);
        return sample_path_result;
    }

   private:
    // Points per block, for a query's (n_train, n_post) and (n_fourier_term, n_post) matrices.
    arma::uword calc_n_post_block() const {
        return detail::calc_n_post_block(std::max(update_weight_nrow_npath_mat_.n_rows, phase_vec_.n_elem));
    }

    // The entries an evaluation at n_post points forms: the cross-covariance's and the Fourier features'.
    std::ptrdiff_t calc_n_eval_entry(const arma::uword n_post) const {
        return static_cast<std::ptrdiff_t>(n_post * (update_weight_nrow_npath_mat_.n_rows + phase_vec_.n_elem));
    }

    const kernel::KernelBase& kern_fun() const { return *kern_fun_ptr_; }

    std::shared_ptr<const kernel::KernelBase> kern_fun_ptr_;  // the posterior's, never changed
    int n_fourier_term_;                                      // for each term of a sum of kernels
    // The fields a mean query reads (build_post_cross_cov_batch, calc_d_cross_kern_sum_d_x_post_mat, the mean model),
    // without the factor, which only the draws above solve against.
    detail::PosteriorPrecompute post_precompute_;
    // The features of every term of a sum of kernels, term by term, so nfourierterm is n_fourier_term_ for one kernel.
    arma::mat frequency_nfeature_nfourierterm_mat_;    // Omega
    arma::vec phase_vec_;                              // (nfourierterm)
    arma::mat fourier_weight_nfourierterm_npath_mat_;  // w, scaled (step 3 of the constructor)
    arma::mat update_weight_nrow_npath_mat_;           // v

    void copy_mean_query_fields(const detail::PosteriorPrecompute& post_precompute) {
        post_precompute_.kern_mat_row_layout = post_precompute.kern_mat_row_layout;
        post_precompute_.n_feature = post_precompute.n_feature;
        post_precompute_.Ydot_nfeature_ntrain_mat = post_precompute.Ydot_nfeature_ntrain_mat;
        post_precompute_.Ydot_ntrain_nfeature_mat = post_precompute.Ydot_ntrain_nfeature_mat;
        post_precompute_.bound_sum_ptr = post_precompute.bound_sum_ptr;
        post_precompute_.ydot_train_sq_norm_vec = post_precompute.ydot_train_sq_norm_vec;
        post_precompute_.symmetry_spec = post_precompute.symmetry_spec;
        post_precompute_.x_center_vec = post_precompute.x_center_vec;
        post_precompute_.hp_gamma_vec = post_precompute.hp_gamma_vec;
        post_precompute_.hp_kern_extra_vec = post_precompute.hp_kern_extra_vec;
        post_precompute_.hp_sig2_k = post_precompute.hp_sig2_k;
        post_precompute_.mean_model = post_precompute.mean_model;
        post_precompute_.hp_beta_vec = post_precompute.hp_beta_vec;
    }

    // Calls col_operation(i_col) for each column of a matrix with one per query point, on as many threads as its size
    // is worth. col_operation must not raise.
    template <class ColOperation>
    static void for_each_col(const arma::mat& mat, ColOperation&& col_operation) {
        const int n_col = static_cast<int>(mat.n_cols);
        const int n_thread = calc_n_thread_post_batch(
                static_cast<std::ptrdiff_t>(mat.n_rows), n_col, PERF_OMP_POST_ENTRY_PER_THREAD);
#pragma omp parallel for schedule(static) if (n_thread > 1) num_threads(n_thread)
        for (int i_col = 0; i_col < n_col; ++i_col) col_operation(static_cast<arma::uword>(i_col));
    }

    // Column p of A dotted with column idx_path_vec(p) of B, (n_point).
    static arma::vec calc_paired_col_dot_vec(
            const arma::mat& A_mat, const arma::mat& B_mat, const arma::uvec& idx_path_vec) {
        arma::vec dot_vec(A_mat.n_cols, arma::fill::none);
        for_each_col(A_mat, [&](const arma::uword i_col) {
            dot_vec(i_col) = detail::calc_dot_prod_simd(
                    A_mat.colptr(i_col), B_mat.colptr(idx_path_vec(i_col)), static_cast<std::ptrdiff_t>(A_mat.n_rows));
        });
        return dot_vec;
    }

    // Column p of A times column idx_path_vec(p) of B, elementwise, into A.
    static void mul_paired_cols_inplace(arma::mat& A_mat, const arma::mat& B_mat, const arma::uvec& idx_path_vec) {
        for_each_col(A_mat, [&](const arma::uword i_col) {
            detail::multiply_inplace(
                    B_mat.colptr(idx_path_vec(i_col)), static_cast<std::ptrdiff_t>(A_mat.n_rows), A_mat.colptr(i_col));
        });
    }

    // Column by column, stddev_vec times one standard normal per entry.
    static void fill_scaled_normals(const arma::vec& stddev_vec, std::mt19937_64& rng, arma::mat& normal_mat_out) {
        for (arma::uword i_col = 0; i_col < normal_mat_out.n_cols; ++i_col)
            for (arma::uword i_row = 0; i_row < normal_mat_out.n_rows; ++i_row)
                normal_mat_out(i_row, i_col) = stddev_vec(i_row) * detail::draw_std_normal_val(rng);
    }

    // Draws Omega, and returns each term's share of the prior variance: 1 for one kernel, and w_t / sum(w) in a sum.
    arma::vec draw_frequencies_and_term_share_vec(std::mt19937_64& rng) {
        const arma::uword n_feature = static_cast<arma::uword>(post_precompute_.n_feature);
        const arma::uword n_fourier_term = static_cast<arma::uword>(n_fourier_term_);
        const kernel::BoundSumOfProducts* bound_ptr = post_precompute_.bound_sum_ptr.get();
        if (bound_ptr == nullptr) {
            frequency_nfeature_nfourierterm_mat_.set_size(n_feature, n_fourier_term);
            draw_factor_frequencies(
                    kern_fun(),
                    post_precompute_.hp_kern_extra_vec,
                    /*idx_feature_begin=*/0,
                    n_feature,
                    /*idx_fourier_term_begin=*/0,
                    rng);
            return arma::vec{1.0};
        }

        // A term's features are 0 in the other terms' parts of ydot.
        frequency_nfeature_nfourierterm_mat_.zeros(n_feature, n_fourier_term * bound_ptr->weight_share_vec.n_elem);
        for (const kernel::BoundFactor& factor : bound_ptr->factor_vec)
            draw_factor_frequencies(
                    factor.kern_fun(),
                    factor.hp_kern_extra_vec,
                    static_cast<arma::uword>(factor.placed.idx_feature),
                    static_cast<arma::uword>(factor.placed.n_feature),
                    n_fourier_term * static_cast<arma::uword>(factor.placed.idx_term),
                    rng);
        return bound_ptr->weight_share_vec;
    }

    // One kernel's frequencies, each its own lambda^(1/2) times a standard normal per feature.
    void draw_factor_frequencies(
            const kernel::KernelBase& factor_kern_fun,
            const arma::vec& hp_kern_extra_vec,
            const arma::uword idx_feature_begin,
            const arma::uword n_feature,
            const arma::uword idx_fourier_term_begin,
            std::mt19937_64& rng) {
        const double* hp_kern_extra_ptr = detail::calc_hp_kern_extra_ptr(hp_kern_extra_vec);
        for (arma::uword i_term = 0; i_term < static_cast<arma::uword>(n_fourier_term_); ++i_term) {
            const double frequency_scale = std::sqrt(factor_kern_fun.draw_spectral_var(rng, hp_kern_extra_ptr));
            for (arma::uword i_feature = 0; i_feature < n_feature; ++i_feature)
                frequency_nfeature_nfourierterm_mat_(idx_feature_begin + i_feature, idx_fourier_term_begin + i_term) =
                        frequency_scale * detail::draw_std_normal_val(rng);
        }
    }

    // sin(Omega^T Ydot + phase) at the points and, in a symmetry model, at their mirror images, (nfourierterm, n_point)
    // each. calc_d_prior_d_x_mat reads them times w.
    struct FourierSines {
        arma::mat sin_nfourierterm_npoint_mat;
        arma::mat sin_mirror_nfourierterm_npoint_mat;  // empty without symmetry
    };

    // cos(Omega^T Ydot + phase), (nfourierterm, n_point), plus parity_sign times the same at the mirror images in a
    // symmetry model. The sines go to sines_out where it is not null.
    arma::mat calc_fourier_cos_mat(const arma::mat& Ydot_nfeature_npoint_mat, FourierSines* sines_out) const {
        arma::mat* sin_out = nullptr;
        arma::mat* sin_mirror_out = nullptr;
        if (sines_out != nullptr) {
            sin_out = &sines_out->sin_nfourierterm_npoint_mat;
            sin_mirror_out = &sines_out->sin_mirror_nfourierterm_npoint_mat;
        }
        arma::mat cos_nfourierterm_npoint_mat = calc_fourier_cos_base_mat(Ydot_nfeature_npoint_mat, sin_out);
        if (post_precompute_.symmetry_spec.is_on())
            cos_nfourierterm_npoint_mat += post_precompute_.symmetry_spec.parity_sign()
                    * calc_fourier_cos_base_mat(detail::calc_mirrored_points_mat(
                                                        Ydot_nfeature_npoint_mat, calc_feature_mirror_sign_vec()),
                                                sin_mirror_out);
        return cos_nfourierterm_npoint_mat;
    }

    arma::mat calc_fourier_cos_base_mat(const arma::mat& Ydot_nfeature_npoint_mat, arma::mat* sin_out) const {
        arma::mat arg_nfourierterm_npoint_mat = frequency_nfeature_nfourierterm_mat_.t() * Ydot_nfeature_npoint_mat;
        if (sin_out != nullptr) sin_out->set_size(arma::size(arg_nfourierterm_npoint_mat));
        // arg_nfourierterm_npoint_mat memory: IN Omega^T Ydot, OUT the cosines.
        const std::ptrdiff_t n_fourier_term = static_cast<std::ptrdiff_t>(arg_nfourierterm_npoint_mat.n_rows);
        for_each_col(arg_nfourierterm_npoint_mat, [&](const arma::uword i_point) {
            double* arg_ptr = arg_nfourierterm_npoint_mat.colptr(i_point);
            detail::add_scaled_inplace(1.0, phase_vec_.memptr(), n_fourier_term, arg_ptr);
            if (sin_out != nullptr) detail::fill_sin(arg_ptr, n_fourier_term, sin_out->colptr(i_point));
            detail::fill_cos(arg_ptr, n_fourier_term, arg_ptr);
        });
        return arg_nfourierterm_npoint_mat;
    }

    arma::vec calc_feature_mirror_sign_vec() const {
        return kern_fun().calc_feature_mirror_sign_vec(post_precompute_.symmetry_spec.mirror_sign_vec);
    }

    // The prior draw's gradient, (n_dim, n_point), from the sines, each column times the w of its point's path:
    // d(f)/d(ydot) = -Omega (sin .* w), then the kernel's d(ydot)/d(x). The mirrored term's ydot is the feature signs
    // times the point's, so its derivative carries them.
    arma::mat calc_d_prior_d_x_mat(
            const arma::mat& Ydot_nfeature_npoint_mat, const FourierSines& weighted_sines) const {
        // The negative of d(f)/d(ydot).
        arma::mat neg_d_prior_d_ydot_nfeature_npoint_mat =
                frequency_nfeature_nfourierterm_mat_ * weighted_sines.sin_nfourierterm_npoint_mat;
        if (post_precompute_.symmetry_spec.is_on()) {
            arma::mat neg_d_mirror_d_ydot_nfeature_npoint_mat =
                    frequency_nfeature_nfourierterm_mat_ * weighted_sines.sin_mirror_nfourierterm_npoint_mat;
            neg_d_mirror_d_ydot_nfeature_npoint_mat.each_col() %= calc_feature_mirror_sign_vec();
            neg_d_prior_d_ydot_nfeature_npoint_mat +=
                    post_precompute_.symmetry_spec.parity_sign() * neg_d_mirror_d_ydot_nfeature_npoint_mat;
        }

        // fill_q_Hr_prod with q_sum = 0 is -(d(ydot)/d(x))^T q_ydot_sum, the chain rule.
        const kernel::BoundSumOfProducts* bound_ptr = post_precompute_.bound_sum_ptr.get();
        const arma::uword n_point = Ydot_nfeature_npoint_mat.n_cols;
        if (bound_ptr == nullptr)
            return kern_fun().calc_kern_q_Hr_prod_mat(
                    Ydot_nfeature_npoint_mat,
                    neg_d_prior_d_ydot_nfeature_npoint_mat,
                    arma::zeros<arma::rowvec>(n_point),
                    post_precompute_.hp_gamma_vec);
        arma::mat d_prior_d_x_ndim_npoint_mat(post_precompute_.kern_mat_row_layout.n_dim, n_point, arma::fill::zeros);
        for (const kernel::BoundFactor& factor : bound_ptr->factor_vec) {
            const arma::span feature_span(
                    factor.placed.idx_feature, factor.placed.idx_feature + factor.placed.n_feature - 1);
            d_prior_d_x_ndim_npoint_mat.rows(factor.placed.idx_dim_vec) += factor.kern_fun().calc_kern_q_Hr_prod_mat(
                    Ydot_nfeature_npoint_mat.rows(feature_span),
                    neg_d_prior_d_ydot_nfeature_npoint_mat.rows(feature_span),
                    arma::zeros<arma::rowvec>(n_point),
                    factor.hp_gamma_vec);
        }
        return d_prior_d_x_ndim_npoint_mat;
    }

    // The prior draw of every path at (n_feature, n_point) scaled points, (n_point, n_path).
    arma::mat calc_prior_val_all_path_mat(const arma::mat& Ydot_nfeature_npoint_mat) const {
        return calc_fourier_cos_mat(Ydot_nfeature_npoint_mat, nullptr).t() * fourier_weight_nfourierterm_npath_mat_;
    }

    // f(X) for every path, (n_row, n_path): the prior draw at the training points and, on the derivative rows of a
    // gradient-enhanced model, its derivatives.
    arma::mat calc_prior_row_all_path_mat(const arma::mat& Ydot_nfeature_ntrain_mat) const {
        const arma::mat prior_val_ntrain_npath_mat = calc_prior_val_all_path_mat(Ydot_nfeature_ntrain_mat);
        const KernMatRowLayout& layout = post_precompute_.kern_mat_row_layout;
        if (!layout.has_f_grad()) return prior_val_ntrain_npath_mat;

        const arma::mat Ydot_nfeature_ntrainwder_mat = Ydot_nfeature_ntrain_mat.head_cols(layout.n_train_w_der);
        FourierSines sines;
        calc_fourier_cos_mat(Ydot_nfeature_ntrainwder_mat, &sines);
        arma::mat prior_row_nrow_npath_mat(layout.n_row(), prior_val_ntrain_npath_mat.n_cols, arma::fill::none);
        for (arma::uword i_path = 0; i_path < prior_row_nrow_npath_mat.n_cols; ++i_path) {
            for (int i_train = 0; i_train < layout.n_train; ++i_train)
                prior_row_nrow_npath_mat(layout.idx_val_row(i_train), i_path) =
                        prior_val_ntrain_npath_mat(i_train, i_path);

            FourierSines weighted_sines = sines;
            weighted_sines.sin_nfourierterm_npoint_mat.each_col() %= fourier_weight_nfourierterm_npath_mat_.col(i_path);
            if (post_precompute_.symmetry_spec.is_on())
                weighted_sines.sin_mirror_nfourierterm_npoint_mat.each_col() %=
                        fourier_weight_nfourierterm_npath_mat_.col(i_path);
            const arma::mat d_prior_d_x_ndim_ntrainwder_mat =
                    calc_d_prior_d_x_mat(Ydot_nfeature_ntrainwder_mat, weighted_sines);
            for (int i_train = 0; i_train < layout.n_train_w_der; ++i_train)
                for (int i_der = 0; i_der < layout.n_der; ++i_der)
                    prior_row_nrow_npath_mat(layout.idx_val_row(i_train) + 1 + i_der, i_path) =
                            d_prior_d_x_ndim_ntrainwder_mat(layout.idx_dim_of_der(i_der), i_train);
        }
        return prior_row_nrow_npath_mat;
    }
};

}  // namespace gpflash
