/**
 * GpPosterior.hpp -- hold a fitted posterior, serve queries and samples against it, and load one from a cache file.
 *
 * It owns the precompute and reads its kernel from the fit info it carries, so the queried kernel and the
 * fitted one cannot disagree: there is no second place to name one.
 *
 * Building one from training data is posterior_build/; what is here needs a precompute that already exists. The
 * caller works in raw input space even for a feature-map kernel, since the map is applied inside.
 *
 * load_posterior checks the file -- format version, kernel, header values, array shapes -- but not which fit
 * wrote it. To check that too, a caller still holding the training data calls load_posterior_verified in
 * posterior_build/.
 */
#pragma once

#include <armadillo>
#include <memory>  // std::shared_ptr
#include <string>
#include <utility>  // std::move
#include <vector>

#include "gpflash/core/Platform.hpp"                        // GPFLASH_HAVE_POSTERIOR_CACHE
#include "gpflash/inputs/ModelOptions.hpp"                  // ModelOptions
#include "gpflash/kernels/ModelKernel.hpp"                  // make_model_kernel
#include "gpflash/posterior_cache/PosteriorContents.hpp"    // cache::PosteriorContents
#include "gpflash/posterior_cache/PosteriorModelInfo.hpp"   // cache::PosteriorModelInfo
#include "gpflash/posterior_cache/PosteriorPrecompute.hpp"  // PosteriorPrecompute
#include "gpflash/posterior_eval/JointPosterior.hpp"        // JointPosteriorEval
#include "gpflash/posterior_eval/PosteriorCondition.hpp"    // condition_precompute_inplace
#include "gpflash/posterior_eval/PosteriorLeaveOneOut.hpp"  // LeaveOneOutResult, PriorResult
#include "gpflash/posterior_eval/PosteriorOptions.hpp"      // PosteriorOptions
#include "gpflash/posterior_eval/PosteriorQuery.hpp"        // detail::eval_precompute
#include "gpflash/posterior_eval/PosteriorResult.hpp"       // PosteriorResult
#include "gpflash/posterior_eval/PosteriorSample.hpp"       // PosteriorSampleOptions, calc_sample_post_cube
#include "gpflash/posterior_eval/PosteriorSamplePaths.hpp"  // PosteriorSamplePaths, SamplePathOptions
#if GPFLASH_HAVE_POSTERIOR_CACHE
#include "gpflash/posterior_cache/PosteriorCache.hpp"  // cache::save_precompute, load_precompute_for_file_kernel
#endif

namespace gpflash {

class GpPosterior {
   public:
    // Adopt a precompute that already exists, whether it came off a file or out of a build. Its model info
    // travels with it so a later save_precompute records what produced it. Checked against its kernel's declared
    // widths first, as contents from cache::load_precompute, the format layer, have not been, and a query would read
    // past an array of the wrong length.
    explicit GpPosterior(gpflash::cache::PosteriorContents post_contents)
            : post_precompute_(std::move(post_contents.post_precompute)),
              post_model_info_(std::move(post_contents.post_model_info)) {
        // The model info first, which refuses a kernel id that names no kernel.
        cache::check_posterior_model_info(post_model_info_, "GpPosterior");
        kern_fun_ptr_ =
                kernel::make_model_kernel(post_model_info_.kernel_spec, post_precompute_.kern_mat_row_layout.n_dim);
        gpflash::detail::check_posterior_precompute(kern_fun(), post_precompute_, "GpPosterior");
    }

    // ── Queries ──────────────────────────────────────────────────────────────
    // PosteriorOptions::check_query_finite says what a point that is not finite gives.
    PosteriorResult eval(const arma::vec& x_post_vec, const PosteriorOptions& post_opts = {}) const {
        if (!post_opts.check_query_finite && !x_post_vec.is_finite())
            return add_noise(
                    gpflash::detail::eval_precompute_non_finite_as_nan(
                            kern_fun(), post_precompute_, arma::mat(x_post_vec), post_opts),
                    post_opts);
        return add_noise(
                gpflash::detail::eval_precompute(kern_fun(), post_precompute_, x_post_vec, post_opts), post_opts);
    }

    PosteriorResult eval(const arma::mat& X_ndim_npost_mat, const PosteriorOptions& post_opts = {}) const {
        if (!post_opts.check_query_finite)
            return add_noise(
                    gpflash::detail::eval_precompute_non_finite_as_nan(
                            kern_fun(), post_precompute_, X_ndim_npost_mat, post_opts),
                    post_opts);
        return add_noise(
                gpflash::detail::eval_precompute(kern_fun(), post_precompute_, X_ndim_npost_mat, post_opts), post_opts);
    }

    // The joint posterior of each group of points, (n_dim, n_joint, n_group) (JointPosterior.hpp). The result points
    // into this posterior, so it must not outlive it.
    JointPosteriorEval eval_joint_post(
            const arma::cube& X_ndim_njoint_ngroup_cube,
            const JointPosteriorOptions& joint_post_opts = JointPosteriorOptions()) const {
        return JointPosteriorEval(
                kern_fun(), post_precompute_, X_ndim_njoint_ngroup_cube, post_model_info_, joint_post_opts);
    }

    // The same with (n_dim, n_shared) shared points leading every group. Their blocks are computed once, so a set every
    // group shares is evaluated once rather than per group.
    JointPosteriorEval eval_joint_post(
            const arma::mat& X_shared_ndim_nshared_mat,
            const arma::cube& X_ndim_njoint_ngroup_cube,
            const JointPosteriorOptions& joint_post_opts = JointPosteriorOptions()) const {
        return JointPosteriorEval(
                kern_fun(),
                post_precompute_,
                X_shared_ndim_nshared_mat,
                X_ndim_njoint_ngroup_cube,
                post_model_info_,
                joint_post_opts);
    }

    // The same with n_set sets of shared points, (n_dim, n_shared, n_set), each leading n_group / n_set consecutive
    // groups, such as observations that several groups of query points share.
    JointPosteriorEval eval_joint_post(
            const arma::cube& X_shared_ndim_nshared_nset_cube,
            const arma::cube& X_ndim_njoint_ngroup_cube,
            const JointPosteriorOptions& joint_post_opts = JointPosteriorOptions()) const {
        return JointPosteriorEval(
                kern_fun(),
                post_precompute_,
                X_shared_ndim_nshared_nset_cube,
                X_ndim_njoint_ngroup_cube,
                post_model_info_,
                joint_post_opts);
    }

    // One group: the joint posterior of every column.
    JointPosteriorEval eval_joint_post(
            const arma::mat& X_ndim_npost_mat,
            const JointPosteriorOptions& joint_post_opts = JointPosteriorOptions()) const {
        return eval_joint_post(as_one_group_cube(X_ndim_npost_mat), joint_post_opts);
    }

    // ── Samples ──────────────────────────────────────────────────────────────
    // n_sample samples of the target function, or of new measurements of it with PosteriorSampleOptions::include_noise,
    // at each group of (n_dim, n_joint, n_group) points, joint within a group, (n_joint, n_sample, n_group)
    // (PosteriorSample.hpp). The same seed gives the same standard normals on every platform, so the samples agree up
    // to rounding.
    arma::cube calc_sample_post_cube(
            const arma::cube& X_ndim_njoint_ngroup_cube,
            const int n_sample,
            const arma::u64 seed = 0,
            const PosteriorSampleOptions& post_sample_opts = PosteriorSampleOptions()) const {
        gpflash::detail::check_positive_count(n_sample, "n_sample", "GpPosterior::calc_sample_post_cube");
        return calc_sample_post_cube(
                X_ndim_njoint_ngroup_cube,
                gpflash::detail::calc_std_normal_cube(
                        X_ndim_njoint_ngroup_cube.n_cols,
                        static_cast<arma::uword>(n_sample),
                        X_ndim_njoint_ngroup_cube.n_slices,
                        seed),
                post_sample_opts);
    }

    // The same from the caller's standard normals, (n_joint, n_sample, n_group), such as the same ones across calls.
    arma::cube calc_sample_post_cube(
            const arma::cube& X_ndim_njoint_ngroup_cube,
            const arma::cube& std_normal_njoint_nsample_ngroup_cube,
            const PosteriorSampleOptions& post_sample_opts = PosteriorSampleOptions()) const {
        const char* caller = "GpPosterior::calc_sample_post_cube";
        gpflash::detail::check_has_variance_data(
                post_precompute_, caller, "A mean-only cache file stores no covariance to sample from.");
        gpflash::detail::check_std_normal_cube(
                std_normal_njoint_nsample_ngroup_cube,
                X_ndim_njoint_ngroup_cube.n_cols,
                X_ndim_njoint_ngroup_cube.n_slices,
                "std_normal_njoint_nsample_ngroup_cube",
                caller);
        // The result is moved out, so the covariances are factorized in place without a copy.
        return gpflash::detail::calc_sample_post_cube(
                eval_joint_post(X_ndim_njoint_ngroup_cube, gpflash::detail::to_joint_post_opts(post_sample_opts))
                        .to_result(),
                std_normal_njoint_nsample_ngroup_cube);
    }

    // One group: n_sample joint samples at the (n_dim, n_post) points, (n_post, n_sample).
    arma::mat calc_sample_post_mat(
            const arma::mat& X_ndim_npost_mat,
            const int n_sample,
            const arma::u64 seed = 0,
            const PosteriorSampleOptions& post_sample_opts = PosteriorSampleOptions()) const {
        return calc_sample_post_cube(as_one_group_cube(X_ndim_npost_mat), n_sample, seed, post_sample_opts).slice(0);
    }

    // The same from the caller's standard normals, (n_post, n_sample).
    arma::mat calc_sample_post_mat(
            const arma::mat& X_ndim_npost_mat,
            const arma::mat& std_normal_npost_nsample_mat,
            const PosteriorSampleOptions& post_sample_opts = PosteriorSampleOptions()) const {
        return calc_sample_post_cube(
                       as_one_group_cube(X_ndim_npost_mat),
                       as_one_group_cube(std_normal_npost_nsample_mat),
                       post_sample_opts)
                .slice(0);
    }

    // ── Sample paths ─────────────────────────────────────────────────────────
    // n_path functions drawn from the posterior, each evaluable anywhere with its gradient (PosteriorSamplePaths.hpp).
    // The same seed gives the same paths on every platform, up to rounding. For a kernel with a spectral draw
    // (KernelBase::draw_spectral_var), every one but linear and quadratic, and for a sum of products of those.
    PosteriorSamplePaths make_sample_paths(
            const int n_path,
            const arma::u64 seed = 0,
            const SamplePathOptions& sample_path_opts = SamplePathOptions()) const {
        return PosteriorSamplePaths(kern_fun_ptr_, post_precompute_, post_model_info_, n_path, seed, sample_path_opts);
    }

    // ── Leave-one-out and the prior ──────────────────────────────────────────
    // At every point, conditioned observations included: the residual and variance the other points give there, and two
    // scores of that prediction, at the same hyperparameters and mean model weights, from one O(n_row^3) inverse
    // (PosteriorLeaveOneOut.hpp).
    LeaveOneOutResult calc_leave_one_out() const {
        return gpflash::detail::calc_leave_one_out_precompute(kern_fun(), post_precompute_);
    }

    // The prior at (n_dim, n_post) points: the mean model, and the covariance sigma_k^2 k, without the nugget or noise.
    PriorResult eval_prior(const arma::mat& X_ndim_npost_mat) const {
        return gpflash::detail::eval_prior_precompute(kern_fun(), post_precompute_, X_ndim_npost_mat);
    }

    // ── Conditioning on more observations ────────────────────────────────────
    // Conditions this posterior on obs_data, with its known noise, at the same hyperparameters, nugget and mean model
    // weights: the factor gains their rows, O(n_row^2) each (PosteriorCondition.hpp). post_model_info()'s mll and
    // input_hash stay the build's.
    void condition_on_observations_inplace(const TrainingData& obs_data) {
        gpflash::detail::condition_precompute_inplace(kern_fun(), post_precompute_, post_model_info_, obs_data);
    }

    // The same on a copy. The copy's factor goes straight into a buffer with room for the new rows, so the peak is this
    // posterior plus one copy.
    GpPosterior condition_on_observations(const TrainingData& obs_data) const {
        gpflash::detail::check_conditioning_inputs(
                kern_fun(), post_precompute_, post_model_info_, obs_data, "GpPosterior::condition_on_observations");
        const arma::uword n_capacity_min = static_cast<arma::uword>(post_precompute_.kern_mat_row_layout.n_row())
                + obs_data.X_ndim_ntrain_mat.n_cols;
        GpPosterior cond_posterior(gpflash::cache::PosteriorContents{
                gpflash::detail::copy_with_factor_capacity(post_precompute_, n_capacity_min), post_model_info_});
        cond_posterior.condition_on_observations_inplace(obs_data);
        return cond_posterior;
    }

    // What conditioning adds to the covariance's diagonal at (n_dim, n_obs) points with these noise variances: the
    // nugget and noise a training row has. For a caller that conditions the joint posterior itself.
    arma::vec calc_obs_nugget_noise_vec(const arma::mat& X_ndim_nobs_mat, const arma::vec& noise_var_vec) const {
        return gpflash::detail::calc_obs_nugget_noise_vec(
                kern_fun(), post_precompute_, post_model_info_, X_ndim_nobs_mat, noise_var_vec);
    }

    // Observations conditioned on since the build; kappa <= cond_max holds up to post_model_info().n_post_cond_obs_max
    // under the noise condition in PosteriorCondition.hpp.
    int n_cond_obs() const { return post_precompute_.n_cond_obs; }

    // ── Shapes ───────────────────────────────────────────────────────────────
    int n_train() const { return post_precompute_.kern_mat_row_layout.n_train; }
    int n_dim() const { return post_precompute_.kern_mat_row_layout.n_dim; }

    // Rows the kernel evaluates on: n_dim, or 2 n_dim for Periodic, whose feature map doubles it. A sum of products of
    // kernels adds up its factors' rows, each over the inputs that factor reads.
    int n_feature() const { return post_precompute_.n_feature; }

    // ── Hyperparameters for the model ────────────────────────────────────────
    const arma::vec& hp_gamma_vec() const { return post_precompute_.hp_gamma_vec; }

    // Empty for a kernel with no extra hyperparameters.
    const arma::vec& hp_kern_extra_vec() const { return post_precompute_.hp_kern_extra_vec; }
    const arma::vec& hp_kern_weight_vec() const { return post_precompute_.hp_kern_weight_vec; }

    // The mean model weights, one per basis function, solved in closed form at fit time unless given.
    const arma::vec& hp_beta_vec() const { return post_precompute_.hp_beta_vec; }

    // The mean model, whose basis hp_beta_vec multiplies in basis(x)'s column order.
    const mean::MeanModel& mean_model() const { return post_precompute_.mean_model; }

    double hp_sig2_k() const { return post_precompute_.hp_sig2_k; }

    // ── The posterior mean's weights ─────────────────────────────────────────
    // v = Sigma^-1 (f_data_train - Basis hp_beta_vec), (n_row), so mean(x) = basis(x)^T hp_beta_vec + hp_sig2_k k_*^T
    // v, with k_* the kernel's correlation between the training rows and f(x), and Sigma the training covariance with
    // its nugget and noise. Gradient-enhanced, the row of each point's value is followed by those of its derivatives,
    // if it has any, in the units of x (KernMatRowLayout.hpp). The points with derivatives come first, in the order of
    // TrainingData::idx_train_w_der_vec where it is given. Conditioning on observations appends their rows.
    const arma::vec& lin_sol_sigma_residual_vec() const { return post_precompute_.lin_sol_sigma_residual_vec; }

    // ── What this posterior can answer ───────────────────────────────────────
    // False for one loaded from a mean-only cache file, which stores no Cholesky factor.
    bool has_variance_data() const { return post_precompute_.has_variance_data(); }

    // Whether the variance can include the mean model variance (PosteriorOptions::include_mean_model_var). False for
    // one without the variance data, conditioned on observations since its build, or loaded from a cache file of
    // format 1.0 or saved again from one; true with no solved mean model weights, which leave that variance zero.
    bool has_mean_model_var_data() const { return post_precompute_.has_mean_model_var_data(); }

    // ── Provenance ───────────────────────────────────────────────────────────
    // Which fit produced this. Its kernel_spec selects the kernel every query evaluates, PosteriorModelInfo.hpp says
    // what else reads it, and a re-save stamps the new file with it.
    const cache::PosteriorModelInfo& post_model_info() const { return post_model_info_; }

    // The kernel the fit used, and the one every query above evaluates; kernel_name names it.
    const KernelSpec& kernel_spec() const { return post_model_info_.kernel_spec; }
    std::string kernel_name() const { return kern_fun().kernel_name(); }

    // The model options the fit used, as far as the posterior records them: the kernel, the mean model, the symmetry,
    // cond_max and both eigenvalue bounds. A field the record leaves unset, as a file of format 1.0 may, keeps its
    // default.
    ModelOptions model_options() const {
        ModelOptions model_opts;
        model_opts.kernel_spec = post_model_info_.kernel_spec;
        model_opts.has_mean_model_constant = post_precompute_.mean_model.has_constant;
        model_opts.mean_model_degree_vec = post_precompute_.mean_model.degree_vec;
        model_opts.mean_model_power_ndim_nterm_mat = post_precompute_.mean_model.power_ndim_nterm_mat;
        if (post_precompute_.mean_model.has_fixed_weights) model_opts.hp_beta_fixed_vec = post_precompute_.hp_beta_vec;
        model_opts.symmetry_spec = post_precompute_.symmetry_spec;
        if (post_model_info_.cond_max > 0.0) model_opts.cond_max = post_model_info_.cond_max;
        if (post_model_info_.kmat_eig_max_ub_method != EigMaxUbMethod::End)
            model_opts.kmat_eig_max_ub_method = post_model_info_.kmat_eig_max_ub_method;
        if (post_model_info_.mean_model_eig_max_ub_method != EigMaxUbMethod::End)
            model_opts.mean_model_eig_max_ub_method = post_model_info_.mean_model_eig_max_ub_method;
        return model_opts;
    }

    // The hash of the inputs this was built from, or the one recorded in the file it was loaded from.
    arma::u64 input_hash() const { return post_model_info_.input_hash; }

    // The marginal log likelihood at these hyperparameters. Ranks two fits of the same inputs.
    double mll() const { return post_model_info_.mll; }

#if GPFLASH_HAVE_POSTERIOR_CACHE
    // ── Persist ──────────────────────────────────────────────────────────────
    // note is free text stored verbatim. The kernel written is post_model_info_'s, so a re-saved posterior
    // records the fit that produced it.
    void save_precompute(
            const std::string& path, const std::string& note = "", const bool include_variance_data = true) const {
        cache::save_precompute(path, post_model_info_, post_precompute_, note, include_variance_data);
    }
#endif

   private:
    const kernel::KernelBase& kern_fun() const { return *kern_fun_ptr_; }

    // The noise variance added to a query's variances, for PosteriorOptions::include_noise.
    PosteriorResult add_noise(PosteriorResult posterior_result, const PosteriorOptions& post_opts) const {
        if (post_opts.include_noise)
            posterior_result.var_post_vec += gpflash::detail::calc_new_measurement_noise_var(
                    post_model_info_, "PosteriorOptions::include_noise", "GpPosterior::eval");
        return posterior_result;
    }

    // A matrix as a one-slice cube, a view of the same memory: one group of points, or of its standard normals.
    static arma::cube as_one_group_cube(const arma::mat& mat) {
        return arma::cube(
                const_cast<double*>(mat.memptr()),
                mat.n_rows,
                mat.n_cols,
                /*n_slices=*/1,
                /*copy_aux_mem=*/false,
                /*strict=*/true);
    }

    gpflash::detail::PosteriorPrecompute post_precompute_;
    cache::PosteriorModelInfo post_model_info_;
    std::shared_ptr<const kernel::KernelBase> kern_fun_ptr_;  // never changed, so copies of the posterior share it
};

#if GPFLASH_HAVE_POSTERIOR_CACHE
// Reload a posterior saved with save_precompute. The kernel comes from the file's own header, so the caller names
// none and a file written by one kernel cannot be queried as another.
inline GpPosterior load_posterior(const std::string& path) {
    return GpPosterior(cache::detail::load_precompute_for_file_kernel(path, "load_posterior"));
}
#endif

}  // namespace gpflash
