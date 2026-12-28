/**
 * HpOptimizer.hpp -- select GpFlash hyperparameters by maximizing the marginal log likelihood (MLL), or with priors
 * set, the MLL plus the log prior.
 *
 * A fit is three steps: the objective (and the layout of the vector it takes), the region to search, and the
 * search. A kernel that seeds itself differently overrides KernelBase::calc_optz_seeding; there is no per-kernel fit.
 *
 * The posterior entry points at the bottom read a fit result. They are not make_posterior overloads because the
 * posterior tier must not depend on the optimizer.
 */
#pragma once

#include <armadillo>  // arma::vec
#include <cstring>    // std::memcpy
#include <exception>  // std::exception_ptr, a setup error held until the processes agree
#include <memory>     // std::shared_ptr, and std::unique_ptr for the objectives built inside that hold
#include <string>     // the agreed error message
#include <utility>    // std::move
#include <vector>     // one objective per optimization run at once

#include "gpflash/core/Errors.hpp"                               // ErrorPeerFailure
#include "gpflash/core/ParallelContext.hpp"                      // ParallelContext, the processes a fit runs on
#include "gpflash/core/Platform.hpp"                             // GPFLASH_CHECK
#include "gpflash/inputs/ModelOptions.hpp"                       // ModelOptions
#include "gpflash/inputs/SymmetrySpec.hpp"                       // check_symmetry_applies
#include "gpflash/inputs/TrainingData.hpp"                       // TrainingData, check_training_data
#include "gpflash/kernels/KernelBase.hpp"                        // KernelBase
#include "gpflash/kernels/ModelKernel.hpp"                       // make_model_kernel
#include "gpflash/optimization/MllOptzObjective.hpp"             // MllOptzObjective
#include "gpflash/optimization/MllOptzResult.hpp"                // MllOptzResult, check_mll_optz_result
#include "gpflash/optimization/multistart/MultistartResult.hpp"  // MultistartResult
#include "gpflash/optimization/multistart/RunMultistart.hpp"   // run_multistart, agree_fit_error_inplace, FitErrorKind
#include "gpflash/optimization/search_space/ActiveBounds.hpp"  // calc_projected_grad_norm
#include "gpflash/optimization/search_space/OptzOptions.hpp"   // OptzOptions, check_optz_options, the priors
#include "gpflash/optimization/search_space/OptzRegion.hpp"    // OptzRegion, build_optz_region
#include "gpflash/posterior_build/PosteriorBuild.hpp"          // make_posterior
#include "gpflash/posterior_cache/CacheInputHash.hpp"          // cache::detail::fnv1a_bytes, calc_symmetry_spec_hash
#include "gpflash/posterior_eval/GpPosterior.hpp"              // GpPosterior

namespace gpflash {

namespace detail {

// One of TrainingData's noise fields, folded into hash_val.
inline arma::u64 add_noise_spec_hash(const NoiseSpec& noise_spec, arma::u64 hash_val) {
    const arma::u64 is_estimated = noise_spec.is_estimated() ? 1u : 0u;
    const double sig2 = noise_spec.sig2();
    const arma::vec& sig2_vec = noise_spec.sig2_vec();
    hash_val = cache::detail::fnv1a_bytes(&is_estimated, sizeof(is_estimated), hash_val);
    hash_val = cache::detail::fnv1a_bytes(&sig2, sizeof(sig2), hash_val);
    return cache::detail::fnv1a_bytes(sig2_vec.memptr(), sig2_vec.n_elem * sizeof(double), hash_val);
}

// Every field, shape included, folded into one value the processes sharing a fit can compare. Not a cache key; it
// only borrows the cache's hash. Unlike calc_posterior_input_hash, the gradient data fields are folded in whether or
// not there is gradient data: no stored file compares against this value, so it need not equal an earlier release's.
inline arma::u64 calc_training_data_hash(const TrainingData& train_data) {
    const arma::mat& X_mat = train_data.X_ndim_ntrain_mat;
    const arma::u64 n_dim = X_mat.n_rows;
    const arma::u64 n_train = X_mat.n_cols;
    arma::u64 hash_val = cache::detail::fnv1a_bytes(&n_dim, sizeof(n_dim));
    hash_val = cache::detail::fnv1a_bytes(&n_train, sizeof(n_train), hash_val);
    hash_val = cache::detail::fnv1a_bytes(X_mat.memptr(), X_mat.n_elem * sizeof(double), hash_val);
    hash_val = cache::detail::fnv1a_bytes(
            train_data.f_val_train_vec.memptr(), train_data.f_val_train_vec.n_elem * sizeof(double), hash_val);

    hash_val = add_noise_spec_hash(train_data.sig2_f_val, hash_val);

    const arma::mat& f_grad_mat = train_data.f_grad_train_nder_ntrainwder_mat;
    hash_val = cache::detail::fnv1a_bytes(f_grad_mat.memptr(), f_grad_mat.n_elem * sizeof(double), hash_val);
    // The counts in force and the lists, so that every way to ask for the same derivatives is the same data.
    const KernMatRowLayout kern_mat_row_layout = make_row_layout_without_lists(train_data);
    const arma::u64 n_train_w_der = static_cast<arma::u64>(kern_mat_row_layout.n_train_w_der);
    const arma::u64 n_der = static_cast<arma::u64>(kern_mat_row_layout.n_der);
    hash_val = cache::detail::fnv1a_bytes(&n_train_w_der, sizeof(n_train_w_der), hash_val);
    hash_val = cache::detail::fnv1a_bytes(&n_der, sizeof(n_der), hash_val);
    hash_val = cache::detail::add_idx_w_der_vec_hash(train_data.idx_train_w_der_vec, hash_val);
    hash_val = cache::detail::add_idx_w_der_vec_hash(train_data.idx_dim_w_der_vec, hash_val);
    return add_noise_spec_hash(train_data.sig2_f_grad, hash_val);
}

// The mean model degrees and their count in one value the processes sharing a fit can compare, as given rather than
// broadcast: {2} and {2, 2} are the same model but different inputs, and every process must be given the same inputs.
inline arma::u64 calc_mean_model_degree_hash(const arma::uvec& mean_model_degree_vec) {
    const arma::u64_vec mean_model_degree_u64_vec = arma::conv_to<arma::u64_vec>::from(mean_model_degree_vec);
    const arma::u64 n_degree = mean_model_degree_u64_vec.n_elem;
    const arma::u64 hash_val = cache::detail::fnv1a_bytes(&n_degree, sizeof(n_degree));

    return cache::detail::fnv1a_bytes(mean_model_degree_u64_vec.memptr(), n_degree * sizeof(arma::u64), hash_val);
}

// The mean model's products and given weights in one value the processes sharing a fit can compare.
inline arma::u64 calc_mean_model_extras_hash(const ModelOptions& model_opts) {
    return cache::detail::add_mean_model_extras_hash(
            model_opts.mean_model_power_ndim_nterm_mat,
            model_opts.hp_beta_fixed_vec,
            cache::detail::fnv1a_offset_basis);
}

// A double's bits as an integer, so it can pass through an agreement check that takes only integers.
inline arma::u64 to_bit_pattern(const double double_val) {
    static_assert(sizeof(double) == sizeof(arma::u64), "A double must fill the integer exactly.");

    arma::u64 bits_val = 0;
    std::memcpy(&bits_val, &double_val, sizeof(bits_val));

    return bits_val;
}

// A vector of options such as OptzOptions::hp_gamma.fixed_val_vec or its idx_fixed_vec, as given, length included, in
// one value the processes sharing a fit can compare.
template <class ElemType>
arma::u64 calc_option_vec_hash(const arma::Col<ElemType>& option_vec) {
    const arma::u64 n_option_entry = option_vec.n_elem;
    arma::u64 hash_val = cache::detail::fnv1a_bytes(&n_option_entry, sizeof(n_option_entry));
    for (const ElemType option_val : option_vec)
        hash_val = cache::detail::fnv1a_bytes(&option_val, sizeof(option_val), hash_val);

    return hash_val;
}

// The priors in one value the processes sharing a fit can compare. Each prior contributes its kind and the parameters
// that kind reads, and an unset prior its kind alone.
inline arma::u64 calc_hp_prior_hash(const OptzOptions& optz_opts) {
    arma::u64 hash_val = cache::detail::fnv1a_offset_basis;
    const auto hash_prior_parameter = [&hash_val](const double& parameter_val) {
        hash_val = cache::detail::fnv1a_bytes(&parameter_val, sizeof(parameter_val), hash_val);
    };
    for (const HpPrior& hp_prior : to_hp_prior_by_block(optz_opts)) {
        const arma::u64 kind_val = static_cast<arma::u64>(hp_prior.kind);
        hash_val = cache::detail::fnv1a_bytes(&kind_val, sizeof(kind_val), hash_val);
        switch (hp_prior.kind) {
            case HpPriorKind::LogNormal:
                hash_prior_parameter(hp_prior.ln_mean);
                hash_prior_parameter(hp_prior.ln_stddev);
                break;
            case HpPriorKind::Gamma:
                hash_prior_parameter(hp_prior.concentration);
                hash_prior_parameter(hp_prior.rate);
                break;
            case HpPriorKind::HalfCauchy:
                hash_prior_parameter(hp_prior.scale);
                break;
            case HpPriorKind::Normal:
                hash_prior_parameter(hp_prior.mean);
                hash_prior_parameter(hp_prior.stddev);
                break;
            case HpPriorKind::None:
            case HpPriorKind::End:
                break;
        }
    }

    return hash_val;
}

// The fit from a finished search. One evaluation at the winner gives the closed-form hyperparameters, eval_mll's
// outputs, the log prior and the gradient for the optimality norm.
inline MllOptzResult build_mll_optz_result(
        const MllOptzObjective& optz_objective, const OptzRegion& optz_region, MultistartResult multistart_result) {
    const arma::vec ln_hp_best_vec = multistart_result.best_ln_hp_vec();

    MllOptzObjective::ObjectiveEval objective_eval =
            optz_objective.calc_objective_eval(ln_hp_best_vec, /*eval_grad=*/true);

    MllOptzResult mll_optz_result;
    mll_optz_result.hp_val_struct = std::move(objective_eval.hp_val_struct);
    mll_optz_result.model_options = optz_objective.model_options();
    mll_optz_result.optimality = calc_projected_grad_norm(
            ln_hp_best_vec, objective_eval.grad_vec, optz_region.constraint_lb_vec, optz_region.constraint_ub_vec);
    mll_optz_result.hp_beta_vec = std::move(objective_eval.mll_result.hp_beta_vec);
    mll_optz_result.ln_det_sigma = objective_eval.mll_result.ln_det_sigma;
    mll_optz_result.kmat_eta = objective_eval.mll_result.kmat_eta;
    mll_optz_result.mean_model_eta = objective_eval.mll_result.mean_model_eta;
    mll_optz_result.hp_prior_by_block = optz_objective.hp_prior_by_block();
    mll_optz_result.ln_prior_val = objective_eval.ln_prior_val;
    mll_optz_result.optz_region = optz_region;
    mll_optz_result.multistart_result = std::move(multistart_result);

    return mll_optz_result;
}

}  // namespace detail

// ── Public interface ─────────────────────────────────────────────────────────
// The kernel is that of optz_opts.model_options.
//
// parallel_context is the processes the independent optimizations are spread over, and defaults to every process
// the program has. A fit is a collective over them: all must call it, none may skip it, and all must pass the same
// train_data and optz_opts, since each solves part of one problem and the parts are summed.
inline MllOptzResult select_hp_with_max_mll(
        const TrainingData& train_data,
        const OptzOptions& optz_opts = {},
        const ParallelContext& parallel_context = {}) {
    const char* caller = "select_hp_with_max_mll";

    // 0. The same problem everywhere: the data, and the model it is fit with. Before the local checks, so a
    // process that fails one does not leave its peers waiting in a collective.
    parallel_context.check_same_on_every_process(
            detail::calc_training_data_hash(train_data), "the training data", caller);
    // A process that differs on one of these model options, on a fixed value or on the priors, need not change any
    // collective's size, so the search's count comparisons cannot be relied on to see it.
    parallel_context.check_same_on_every_process(
            cache::detail::add_kernel_spec_hash(optz_opts.model_options.kernel_spec, cache::detail::fnv1a_offset_basis),
            "ModelOptions::kernel_spec",
            caller);
    parallel_context.check_same_on_every_process(
            detail::to_bit_pattern(optz_opts.model_options.cond_max), "ModelOptions::cond_max", caller);
    parallel_context.check_same_on_every_process(
            static_cast<arma::u64>(optz_opts.model_options.kmat_eig_max_ub_method),
            "ModelOptions::kmat_eig_max_ub_method",
            caller);
    parallel_context.check_same_on_every_process(
            cache::detail::calc_symmetry_spec_hash(optz_opts.model_options.symmetry_spec),
            "ModelOptions::symmetry_spec",
            caller);
    parallel_context.check_same_on_every_process(
            static_cast<arma::u64>(optz_opts.model_options.has_mean_model_constant),
            "ModelOptions::has_mean_model_constant",
            caller);
    parallel_context.check_same_on_every_process(
            detail::calc_mean_model_degree_hash(optz_opts.model_options.mean_model_degree_vec),
            "ModelOptions::mean_model_degree_vec",
            caller);
    parallel_context.check_same_on_every_process(
            detail::calc_mean_model_extras_hash(optz_opts.model_options),
            "ModelOptions::mean_model_power_ndim_nterm_mat or hp_beta_fixed_vec",
            caller);
    parallel_context.check_same_on_every_process(
            static_cast<arma::u64>(optz_opts.model_options.mean_model_eig_max_ub_method),
            "ModelOptions::mean_model_eig_max_ub_method",
            caller);
    for (const HpBlock hp_block : all_hp_blocks()) {
        const HpBlockOptions& hp_block_opts = detail::select_hp_block_options(optz_opts, hp_block);
        parallel_context.check_same_on_every_process(
                detail::calc_option_vec_hash(hp_block_opts.fixed_val_vec),
                detail::to_hp_block_field_name(hp_block, "fixed_val_vec").c_str(),
                caller);
        parallel_context.check_same_on_every_process(
                detail::calc_option_vec_hash(hp_block_opts.idx_fixed_vec),
                detail::to_hp_block_field_name(hp_block, "idx_fixed_vec").c_str(),
                caller);
    }
    parallel_context.check_same_on_every_process(detail::calc_hp_prior_hash(optz_opts), "the priors", caller);
    parallel_context.check_same_on_every_process(
            static_cast<arma::u64>(optz_opts.x_spread_method), "OptzOptions::x_spread_method", caller);
    parallel_context.check_same_on_every_process(
            detail::calc_option_vec_hash(optz_opts.x_scale_vec), "OptzOptions::x_scale_vec", caller);

    // Steps 1 and 2 are local, so a process can raise in them alone. Held until every process has finished them,
    // since its peers would otherwise wait for it in the search's first collective.
    std::unique_ptr<const detail::MllOptzObjective> optz_objective_ptr;
    // One more per further optimization run at once, since each evaluates in a buffer of its own.
    std::vector<std::unique_ptr<const detail::MllOptzObjective>> further_optz_objective_ptr_vec;
    OptzRegion optz_region;
    std::exception_ptr setup_error_ptr;
    try {
        // 1. The objective and the layout. The data is checked first, so malformed data reports itself, and the mirror
        // is matched against the kernel and the data before the objective reads it for the kernel's center. The
        // objective checks the mean model options as it builds the basis; the other options are checked after it,
        // since its layout says which ones this fit reads.
        detail::check_training_data(train_data, caller);
        const std::shared_ptr<const kernel::KernelBase> kern_fun_ptr = kernel::make_model_kernel(
                optz_opts.model_options.kernel_spec, static_cast<int>(train_data.X_ndim_ntrain_mat.n_rows));
        const kernel::KernelBase& kern_fun = *kern_fun_ptr;
        detail::check_symmetry_applies(
                optz_opts.model_options.symmetry_spec,
                train_data.X_ndim_ntrain_mat,
                detail::make_kern_mat_row_layout(train_data),
                kern_fun.is_symmetrizable(),
                kern_fun.kernel_name(),
                caller);
        optz_objective_ptr = std::make_unique<const detail::MllOptzObjective>(train_data, optz_opts, caller);
        detail::check_optz_options(optz_opts, optz_objective_ptr->hp_optz_layout(), caller);

        // 2. The region, with this kernel's seeding and its variances scaled by the residual variance the mean model
        // leaves in f_val_train. That variance is computed only when the bounds are scaled by it: its least-squares
        // solve can raise, and calc_variance_scale ignores it otherwise. build_optz_region reads hp_sig2_f_grad's
        // scale off the gradient data.
        double f_val_train_residual_var = 0.0;
        if (optz_opts.scale_variance_bounds_by_residual_var)
            f_val_train_residual_var = detail::calc_f_val_residual_var(optz_objective_ptr->mll_train_inputs());
        optz_region = detail::build_optz_region(
                train_data,
                optz_objective_ptr->mll_train_inputs().x_center_vec,
                f_val_train_residual_var,
                optz_opts,
                kern_fun.calc_optz_seeding(train_data.X_ndim_ntrain_mat),
                optz_objective_ptr->hp_optz_layout(),
                kern_fun.calc_idx_dim_of_hp_gamma_vec(static_cast<int>(train_data.X_ndim_ntrain_mat.n_rows)),
                caller,
                optz_objective_ptr->x_spread_vec());
        const int n_ind_optz_at_once = detail::calc_n_ind_optz_at_once(optz_opts, parallel_context);
        for (int i_objective = 1; i_objective < n_ind_optz_at_once; ++i_objective)
            further_optz_objective_ptr_vec.push_back(
                    std::make_unique<const detail::MllOptzObjective>(train_data, optz_opts, caller));
    } catch (...) {
        setup_error_ptr = std::current_exception();
    }

    // The process that raised rethrows its own error; every other one learns of it here.
    detail::FitErrorKind setup_error_kind = detail::FitErrorKind::None;
    std::string setup_error_message;
    if (setup_error_ptr) {
        setup_error_kind = detail::FitErrorKind::SetupFailed;
        setup_error_message = detail::to_error_message(setup_error_ptr);
    }
    const int i_failed_process =
            detail::agree_fit_error_inplace(setup_error_kind, setup_error_message, parallel_context);
    if (setup_error_ptr) std::rethrow_exception(setup_error_ptr);
    if (setup_error_kind != detail::FitErrorKind::None)
        throw ErrorPeerFailure(
                std::string(caller) + ": process " + std::to_string(i_failed_process) + " of "
                + std::to_string(parallel_context.n_process()) + " failed before the search: " + setup_error_message);
    const detail::MllOptzObjective& optz_objective = *optz_objective_ptr;

    // 3. The search, then the fit.
    std::vector<detail::ObjectiveFun> objective_fun_vec = {optz_objective.objective_fun()};
    for (const auto& further_optz_objective_ptr : further_optz_objective_ptr_vec)
        objective_fun_vec.push_back(further_optz_objective_ptr->objective_fun());
    MultistartResult multistart_result = detail::run_multistart(
            optz_region, optz_objective.hp_optz_layout(), objective_fun_vec, optz_opts, parallel_context, caller);
    objective_fun_vec.clear();
    further_optz_objective_ptr_vec.clear();  // their buffers, before the last evaluation
    MllOptzResult mll_optz_result =
            detail::build_mll_optz_result(optz_objective, optz_region, std::move(multistart_result));

    GPFLASH_CHECK(detail::check_mll_optz_result(mll_optz_result, caller));
    return mll_optz_result;
}

// ── Posterior from a fit ─────────────────────────────────────────────────────

// train_data must be the data the fit read. The fit's ModelOptions come from the result.
inline GpPosterior make_posterior_from_fit(
        const TrainingData& train_data,
        const MllOptzResult& mll_optz_result,
        const PosteriorBuildOptions& post_build_opts = PosteriorBuildOptions()) {
    return make_posterior(train_data, mll_optz_result.hp_val_struct, mll_optz_result.model_options, post_build_opts);
}

// Train then predict in one call. Not cached; call save_precompute on the result to keep it.
inline GpPosterior fit_and_make_posterior(
        const TrainingData& train_data,
        const OptzOptions& optz_opts = {},
        const ParallelContext& parallel_context = {}) {
    return make_posterior_from_fit(train_data, select_hp_with_max_mll(train_data, optz_opts, parallel_context));
}

}  // namespace gpflash
