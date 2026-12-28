/**
 * GpFlash.hpp -- the whole interface in one header, for a program that links GpFlash::GpFlash. A program that only
 * evaluates saved posteriors, through GpFlash::Prediction, includes posterior_eval/GpPosterior.hpp instead.
 */
#pragma once

#include "gpflash/Version.hpp"
#include "gpflash/optimization/HpOptimizer.hpp"        // select_hp_with_max_mll, fit_and_make_posterior
#include "gpflash/optimization/MultistartReport.hpp"   // print_multistart_report, save_multistart_report
#include "gpflash/posterior_build/PosteriorBuild.hpp"  // make_posterior, load_posterior_verified
#include "gpflash/posterior_eval/GpPosterior.hpp"      // GpPosterior, load_posterior
#include "gpflash/preconditioning/EtaResult.hpp"       // make_eta_result
#include "gpflash/training/EvalMll.hpp"                // eval_mll
