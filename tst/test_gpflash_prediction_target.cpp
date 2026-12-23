// A program that evaluates a posterior compiles and links against GpFlash::Prediction, which carries no NLopt. What
// this file asserts:
//
//   1) prediction_target   the headers of posterior_eval/ are usable: loading a missing file raises ErrorFileAccess.
//                          Without the posterior cache, a kernel gives its name instead
#include <cstdio>
#include <string>

#include "gpflash/posterior_eval/GpPosterior.hpp"
#if defined(NLOPT_HPP)
#error "The posterior's headers include NLopt"
#endif

int main() {
#if GPFLASH_HAVE_POSTERIOR_CACHE
    bool ok = false;
    try {
        gpflash::load_posterior("test_prediction_target_missing.h5").eval(arma::mat(1, 1));
    } catch (const gpflash::ErrorFileAccess&) {
        ok = true;
    }
#else
    const bool ok = gpflash::kernel::to_kernel_name(gpflash::kernel::KernelId::SqExp) == std::string("sq_exp");
#endif
    std::printf("prediction_target %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
