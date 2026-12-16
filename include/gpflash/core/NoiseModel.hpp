/**
 * NoiseModel.hpp -- how a noise variance's sign selects its noise case, and the one function that reads it. The rule
 * is the same for both of TrainingData's noise variances: sig2_f_val on the values of the target function and
 * sig2_f_grad on its gradients.
 */
#pragma once

namespace gpflash {

// The three noise cases, selected by the sign of the noise variance (sig2_f_val, or sig2_f_grad).
enum class NoiseRequest {
    NoiseFree,  // == 0: no noise term; with no noise on either, hp_sig2_k then has a closed form
    Fixed,      //  > 0: this known variance, held through the fit
    Estimate,   //  < 0: fit it, and read the result from HpVal (hp_sig2_f_val, or hp_sig2_f_grad)
    End,        // one past the last, for check_enum_val
};

namespace detail {

inline NoiseRequest classify_noise_request(const double sig2_noise_request) {
    if (sig2_noise_request < 0.0) return NoiseRequest::Estimate;
    if (sig2_noise_request > 0.0) return NoiseRequest::Fixed;
    return NoiseRequest::NoiseFree;
}

}  // namespace detail
}  // namespace gpflash
