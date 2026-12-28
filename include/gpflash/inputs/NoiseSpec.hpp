/**
 * NoiseSpec.hpp -- the noise on what was measured: none, known variances, or one variance for the fit to estimate. Both
 * of TrainingData's noise fields are one: sig2_f_val on the values of the target function, sig2_f_grad on its
 * gradients.
 */
#pragma once

#include <armadillo>
#include <initializer_list>
#include <string>

#include "gpflash/core/Errors.hpp"  // ErrorInvalidInput, the field checks

namespace gpflash {

// The three noise cases, which decide what a fit searches.
enum class NoiseRequest {
    NoiseFree,  // no noise term; with no noise on either the values or the gradients, hp_sig2_k has a closed form
    Fixed,      // known variances, held through the fit
    Estimate,   // fit one variance, and read it from HpVal (hp_sig2_f_val, or hp_sig2_f_grad)
    End,        // one past the last, for check_enum_val
};

// Assigned from what is known about the noise:
//   sig2_f_val = 0.0;                     noise-free, the default
//   sig2_f_val = 1e-4;                    one known variance for every entry
//   sig2_f_val = sig2_vec;                known variances, one per entry, each >= 0
//   sig2_f_val = NoiseSpec::estimated();  one unknown variance, which the fit estimates
class NoiseSpec {
   public:
    // Implicit, for the assignments above.
    NoiseSpec(const double sig2 = 0.0) : sig2_(sig2) {}
    NoiseSpec(const std::initializer_list<double> sig2_list) : sig2_vec_(sig2_list), has_sig2_vec_(true) {}
    template <typename ArmaExpr>
    NoiseSpec(const arma::Base<double, ArmaExpr>& sig2_expr) : sig2_vec_(sig2_expr.get_ref()), has_sig2_vec_(true) {}

    static NoiseSpec estimated() {
        NoiseSpec noise_spec;
        noise_spec.is_estimated_ = true;
        return noise_spec;
    }

    bool is_estimated() const { return is_estimated_; }
    // Whether the variances were given one per entry.
    bool has_sig2_vec() const { return has_sig2_vec_; }

    // The one known variance: 0 where the variances are per entry or estimated.
    double sig2() const { return sig2_; }
    // The variances per entry, empty where they were not given that way.
    const arma::vec& sig2_vec() const { return sig2_vec_; }

    NoiseRequest noise_request() const {
        if (is_estimated_) return NoiseRequest::Estimate;
        const bool has_noise = sig2_ > 0.0 || arma::any(sig2_vec_ > 0.0);
        return has_noise ? NoiseRequest::Fixed : NoiseRequest::NoiseFree;
    }

    // Whether this is the default: one variance of 0, not zeros per entry.
    bool is_default() const { return !is_estimated_ && !has_sig2_vec_ && sig2_ == 0.0; }

   private:
    double sig2_ = 0.0;
    arma::vec sig2_vec_;
    bool has_sig2_vec_ = false;
    bool is_estimated_ = false;
};

namespace detail {

// Every known variance finite and >= 0, and n_entry of them where they are per entry. len_hint says what an entry is.
inline void check_noise_spec(
        const NoiseSpec& noise_spec,
        const arma::uword n_entry,
        const char* field_name,
        const char* caller,
        const char* len_hint) {
    if (noise_spec.has_sig2_vec()) {
        check_vec_len(noise_spec.sig2_vec(), n_entry, field_name, caller, len_hint);
        check_all_non_negative_vals(noise_spec.sig2_vec(), field_name, caller);
        return;
    }
    if (noise_spec.sig2() < 0.0)
        throw ErrorInvalidInput(
                error_prefix(caller, field_name) + " is " + to_val_string(noise_spec.sig2())
                + "; a noise variance must be >= 0. Set NoiseSpec::estimated() to have the fit estimate it.");
    check_finite_val(noise_spec.sig2(), field_name, caller);
}

// The one variance in force: hp_sig2_noise_estimated, the matching HpVal field, where noise_spec asks for an estimate,
// else noise_spec.sig2(). Refuses an estimate that is missing, or beside known noise. The two name arguments name the
// fields in an error.
inline double select_sig2_noise(
        const NoiseSpec& noise_spec,
        const double hp_sig2_noise_estimated,
        const char* noise_spec_name,
        const char* hp_sig2_noise_name,
        const char* caller) {
    check_finite_val(hp_sig2_noise_estimated, hp_sig2_noise_name, caller);
    const bool has_hp_sig2_noise = hp_sig2_noise_estimated > 0.0;
    if (noise_spec.is_estimated()) {
        if (has_hp_sig2_noise) return hp_sig2_noise_estimated;
        throw ErrorInvalidInput(
                error_prefix(caller, noise_spec_name) + " asks for an estimated noise, but " + hp_sig2_noise_name
                + " holds none. Pass the hyperparameters from select_hp_with_max_mll.");
    }
    if (has_hp_sig2_noise)
        throw ErrorInvalidInput(
                error_prefix(caller, noise_spec_name) + " supplies the noise, but " + hp_sig2_noise_name + " = "
                + to_val_string(hp_sig2_noise_estimated)
                + " also holds an estimate. It is one or the other, never both.");
    check_finite_non_negative_val(noise_spec.sig2(), noise_spec_name, caller);
    return noise_spec.sig2();
}

}  // namespace detail
}  // namespace gpflash
