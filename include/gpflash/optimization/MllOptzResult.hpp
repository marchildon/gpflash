/**
 * MllOptzResult.hpp -- what the hyperparameter fit returns: the fit, plus the search that produced it.
 *
 * Built in one place (build_mll_optz_result in HpOptimizer.hpp). Everything derivable from the search is an
 * accessor, not a field.
 */
#pragma once

#include <armadillo>
#include <string>  // std::string, std::to_string

#include "gpflash/core/Errors.hpp"                               // the field checks
#include "gpflash/core/StringFormat.hpp"                         // to_formatted_string
#include "gpflash/inputs/HpVal.hpp"                              // HpVal, check_hp_val
#include "gpflash/inputs/ModelOptions.hpp"                       // ModelOptions, check_model_options
#include "gpflash/optimization/local_optz/LocalOptzResult.hpp"   // LocalOptzResult, to_stop_reason_name
#include "gpflash/optimization/multistart/MultistartResult.hpp"  // MultistartResult, check_multistart_result
#include "gpflash/optimization/search_space/ActiveBounds.hpp"    // calc_at_bound_flags_vec
#include "gpflash/optimization/search_space/HpAtBound.hpp"       // HpAtBound, to_hp_at_bound
#include "gpflash/optimization/search_space/HpOptzLayout.hpp"    // HpOptzLayout
#include "gpflash/optimization/search_space/HpPrior.hpp"         // HpPriorByBlock, has_read_hp_prior
#include "gpflash/optimization/search_space/OptzRegion.hpp"      // OptzRegion, check_optz_region

namespace gpflash {

struct MllOptzResult {
    // The fit.
    HpVal hp_val_struct;         // every fitted hyperparameter, closed-form ones included
    ModelOptions model_options;  // the options the fit ran with
    double optimality = -1.0;    // projected gradient norm at the winner
    // At the winner, as eval_mll reports them (MllResult). Not for a noise-free fit with hp_sig2_k_fixed: eval_mll at
    // this result's hyperparameters re-solves hp_sig2_k in closed form, so its weights and ln|Sigma| differ from these.
    arma::vec hp_beta_vec;      // (n_basis) the mean model weights
    double ln_det_sigma = 0.0;  // ln|Sigma|, the kernel nugget included
    // The kernel nugget, on K's diagonal in Sigma = hp_sig2_k (K + kmat_eta W) + V; positive for n_train > 1.
    double kmat_eta = 0.0;
    // The mean model nugget, on the diagonal of the weights' Gram matrix; 0 with one weight or none.
    double mean_model_eta = 0.0;

    // The priors the fit ran with, by block, and the log prior at the winner, which is 0 without one.
    HpPriorByBlock hp_prior_by_block;
    double ln_prior_val = 0.0;

    MultistartResult multistart_result;  // the search
    OptzRegion optz_region;              // the log-space region the search was held to

    const HpOptzLayout& hp_optz_layout() const { return multistart_result.hp_optz_layout; }

    // Whether a searched hyperparameter had a prior, so the fit maximized the MLL plus the log prior.
    bool has_hp_prior() const { return detail::has_read_hp_prior(hp_optz_layout(), hp_prior_by_block); }

    // Forwarded from the search.
    int n_ind_optz_run() const { return multistart_result.n_ind_optz_run(); }
    int idx_best() const { return multistart_result.idx_best(); }
    LocalOptzResult build_best_local_optz_result() const { return multistart_result.build_best_local_optz_result(); }
    // The MLL plus the log prior: what a fit with priors maximizes, and the MLL without them. For a noise-free fit with
    // hp_sig2_k_fixed, eval_mll at hp_val_struct re-solves hp_sig2_k in closed form and so does not reproduce mll().
    double mll_plus_ln_prior() const { return -multistart_result.best_objective_val(); }
    double mll() const { return mll_plus_ln_prior() - ln_prior_val; }
    int calc_n_failed_start() const { return multistart_result.calc_n_failed_start(); }
    int n_total_mll_eval() const { return multistart_result.total_start_field_count(StartField::NMllEval); }
    int n_total_mll_grad_eval() const { return multistart_result.total_start_field_count(StartField::NMllGradEval); }

    // Which entries optimization i_ind_optz left on a constraint bound, 1 or 0 each.
    arma::uvec calc_at_bound_flags_vec(const int i_ind_optz) const {
        return detail::calc_at_bound_flags_vec(
                multistart_result.ln_hp_vec(i_ind_optz), optz_region.constraint_lb_vec, optz_region.constraint_ub_vec);
    }

    HpAtBound calc_hp_at_bound_struct(const int i_ind_optz) const {
        return detail::to_hp_at_bound(hp_optz_layout(), calc_at_bound_flags_vec(i_ind_optz));
    }

    HpAtBound calc_hp_at_bound_struct() const { return calc_hp_at_bound_struct(idx_best()); }

    int calc_n_at_bound(const int i_ind_optz) const {
        return static_cast<int>(arma::accu(calc_at_bound_flags_vec(i_ind_optz)));
    }
};

namespace detail {

// Postcondition.
inline void check_mll_optz_result(const MllOptzResult& mll_optz_result, const char* caller) {
    check_multistart_result(mll_optz_result.multistart_result, caller);

    check_optz_region(mll_optz_result.optz_region, mll_optz_result.hp_optz_layout(), caller);
    check_model_options(mll_optz_result.model_options, caller);
    check_finite_non_negative_val(mll_optz_result.optimality, "MllOptzResult::optimality", caller);
    check_all_finite_vals(mll_optz_result.hp_beta_vec, "MllOptzResult::hp_beta_vec", caller);
    check_finite_val(mll_optz_result.ln_det_sigma, "MllOptzResult::ln_det_sigma", caller);
    check_finite_non_negative_val(mll_optz_result.kmat_eta, "MllOptzResult::kmat_eta", caller);
    check_finite_non_negative_val(mll_optz_result.mean_model_eta, "MllOptzResult::mean_model_eta", caller);
    for (int i_block = 0; i_block < N_HP_BLOCK; ++i_block)
        check_hp_prior(mll_optz_result.hp_prior_by_block[i_block], "MllOptzResult::hp_prior_by_block", caller);
    check_finite_val(mll_optz_result.ln_prior_val, "MllOptzResult::ln_prior_val", caller);
    if (!mll_optz_result.has_hp_prior() && mll_optz_result.ln_prior_val != 0.0)
        throw ErrorInvalidInput(
                error_prefix(caller, "MllOptzResult::ln_prior_val") + " must be 0 for a fit without a prior (got "
                + std::to_string(mll_optz_result.ln_prior_val) + ").");
    check_hp_val(
            mll_optz_result.hp_val_struct,
            mll_optz_result.hp_optz_layout().n_dim,
            mll_optz_result.hp_optz_layout().n_hp_kern_extra,
            caller);
    // A finished fit always resolves the signal variance, searched or closed-form, so it is never left unset.
    check_supplied_hp_sig2_k(mll_optz_result.hp_val_struct, caller);
}

}  // namespace detail

// Short fit report; ends with HpAtBound's own summary.
inline std::string to_summary_string(const MllOptzResult& mll_optz_result, const std::string& label = "") {
    // First, so an empty record raises in idx_best before the tallies below index its rows.
    const LocalOptzResult best_local_optz_result = mll_optz_result.build_best_local_optz_result();
    const double mll = mll_optz_result.mll();

    std::string prior_str;
    if (mll_optz_result.has_hp_prior())
        prior_str = detail::to_formatted_string(
                "  ln prior           %.6g\n"
                "  MLL + ln prior     %.6g\n",
                mll_optz_result.ln_prior_val,
                mll_optz_result.mll_plus_ln_prior());
    const std::string body_str = detail::to_formatted_string(
            "  marginal log lik   %.6g\n"
            "%s"
            "  optimality         %.6g\n"
            "  ln|Sigma|          %.6g\n"
            "  kernel nugget      %.6g\n"
            "  mean model nugget  %.6g\n"
            "  stopped on         %s\n"
            "  ind optz run       %d\n"
            "  failed starts      %d\n"
            "  evals (best)       %d\n"
            "  MLL evals          %d\n"
            "  MLL+grad evals     %d\n",
            mll,
            prior_str.c_str(),
            mll_optz_result.optimality,
            mll_optz_result.ln_det_sigma,
            mll_optz_result.kmat_eta,
            mll_optz_result.mean_model_eta,
            to_stop_reason_name(best_local_optz_result.stop_reason),
            mll_optz_result.n_ind_optz_run(),
            mll_optz_result.calc_n_failed_start(),
            best_local_optz_result.n_eval,
            mll_optz_result.n_total_mll_eval(),
            mll_optz_result.n_total_mll_grad_eval());

    const std::string summary_str = "GpFlash fit" + (label.empty() ? std::string() : ": " + label) + "\n" + body_str
            + to_summary_string(mll_optz_result.calc_hp_at_bound_struct());

    return summary_str;
}

}  // namespace gpflash
