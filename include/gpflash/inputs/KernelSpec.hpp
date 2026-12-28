/**
 * KernelSpec.hpp -- which kernel a model has: one of the registered kernels, or a sum of products of them, each on its
 * own inputs.
 *
 *     k = sum_t w_t prod_f k_tf / sum_t w_t,   w_t > 0 the weight of term t, and w_1 = 1
 *
 * The weights are hyperparameters. Dividing by their sum keeps k(x, x) = 1 where every factor has a unit diagonal, so
 * hp_sig2_k stays the variance of the whole model. There is no nesting: (A + B) C is written A C + B C.
 *
 * kernels/ModelKernel.hpp makes the kernel that a KernelSpec describes.
 */
#pragma once

#include <algorithm>  // std::equal
#include <armadillo>
#include <string>   // std::to_string
#include <utility>  // std::move
#include <vector>

#include "gpflash/core/Errors.hpp"      // check_enum_val, error_prefix
#include "gpflash/inputs/KernelId.hpp"  // KernelId

namespace gpflash {
namespace detail {

inline void check_idx_dim_ascending(const arma::uvec& idx_dim_vec, const char* field_name, const char* caller) {
    for (arma::uword i_entry = 1; i_entry < idx_dim_vec.n_elem; ++i_entry)
        if (idx_dim_vec(i_entry) <= idx_dim_vec(i_entry - 1))
            throw ErrorInvalidInput(
                    error_prefix(caller, field_name)
                    + " must be strictly ascending, so that each hyperparameter has one place.");
}

}  // namespace detail

namespace kernel {

// One registered kernel, evaluated on some of the inputs.
struct KernelFactor {
    KernelId kernel_id = KernelId::Matern52;
    arma::uvec idx_dim_vec;  // the inputs it reads, counted from 0 and strictly ascending; empty for every input
    int idx_term = 0;        // the term it belongs to: the factors of a term are multiplied, and the terms added
};

// A KernelId serves as a KernelSpec, and + and * combine them:
//     KernelSpec(KernelId::Matern52, {0, 1}) + KernelId::SqExp * KernelSpec(KernelId::Periodic, {0})
class KernelSpec {
   public:
    // One kernel on every input. Implicit, so a KernelId serves wherever a kernel is asked for.
    KernelSpec(const KernelId kernel_id = KernelId::Matern52) : kern_factor_vec_{make_factor(kernel_id, {})} {}

    // One kernel on the inputs idx_dim_vec, counted from 0 and strictly ascending.
    KernelSpec(const KernelId kernel_id, const arma::uvec& idx_dim_vec)
            : kern_factor_vec_{make_factor(kernel_id, idx_dim_vec)} {
        if (idx_dim_vec.is_empty())
            throw ErrorInvalidInput(
                    gpflash::detail::error_prefix("KernelSpec", "the list of inputs")
                    + " is empty: name at least one, or leave it out for every input.");
        gpflash::detail::check_idx_dim_ascending(idx_dim_vec, "the list of inputs", "KernelSpec");
    }

    // The factors in the order of their terms, whose idx_term counts up from 0.
    explicit KernelSpec(std::vector<KernelFactor> kern_factor_vec) : kern_factor_vec_(std::move(kern_factor_vec)) {
        int idx_term_next = 0;
        for (const KernelFactor& kern_factor : kern_factor_vec_) {
            const bool is_in_order = kern_factor.idx_term == idx_term_next
                    || (idx_term_next > 0 && kern_factor.idx_term == idx_term_next - 1);
            if (!is_in_order)
                throw ErrorInvalidInput(
                        gpflash::detail::error_prefix("KernelSpec", "KernelFactor::idx_term")
                        + " must start at 0 and stay or rise by 1 from each factor to the next.");
            idx_term_next = kern_factor.idx_term + 1;
        }
        if (kern_factor_vec_.empty())
            throw ErrorInvalidInput(
                    gpflash::detail::error_prefix("KernelSpec", "kern_factor_vec")
                    + " is empty: a kernel needs at least one factor.");
    }

    const std::vector<KernelFactor>& kern_factor_vec() const { return kern_factor_vec_; }
    int n_term() const { return kern_factor_vec_.back().idx_term + 1; }

    // False for one kernel on every input, true for any other, including one kernel on some of them.
    bool is_sum_of_products() const {
        return kern_factor_vec_.size() != 1 || !kern_factor_vec_[0].idx_dim_vec.is_empty();
    }

    // The one kernel. Raises for a sum of products.
    KernelId kernel_id() const {
        if (is_sum_of_products())
            throw ErrorInvalidInput(
                    "gpflash::KernelSpec::kernel_id: no one KernelId names a sum of products of kernels; read its "
                    "kern_factor_vec.");
        return kern_factor_vec_[0].kernel_id;
    }

   private:
    static KernelFactor make_factor(const KernelId kernel_id, const arma::uvec& idx_dim_vec) {
        KernelFactor kern_factor;
        kern_factor.kernel_id = kernel_id;
        kern_factor.idx_dim_vec = idx_dim_vec;
        return kern_factor;
    }

    std::vector<KernelFactor> kern_factor_vec_;
};

inline KernelSpec operator+(const KernelSpec& lhs, const KernelSpec& rhs) {
    std::vector<KernelFactor> kern_factor_vec = lhs.kern_factor_vec();
    for (KernelFactor kern_factor : rhs.kern_factor_vec()) {
        kern_factor.idx_term += lhs.n_term();
        kern_factor_vec.push_back(kern_factor);
    }
    return KernelSpec(std::move(kern_factor_vec));
}

inline KernelSpec operator*(const KernelSpec& lhs, const KernelSpec& rhs) {
    if (lhs.n_term() != 1 || rhs.n_term() != 1)
        throw ErrorInvalidInput(
                "gpflash::KernelSpec: a sum of kernels cannot be a factor of a product; write (A + B) * C as "
                "A * C + B * C, where each copy of C has its own hyperparameters.");
    std::vector<KernelFactor> kern_factor_vec = lhs.kern_factor_vec();
    kern_factor_vec.insert(kern_factor_vec.end(), rhs.kern_factor_vec().begin(), rhs.kern_factor_vec().end());
    return KernelSpec(std::move(kern_factor_vec));
}

// C++ converts neither operand where both are enums, so two KernelIds need their own.
inline KernelSpec operator+(const KernelId lhs, const KernelId rhs) { return KernelSpec(lhs) + KernelSpec(rhs); }
inline KernelSpec operator*(const KernelId lhs, const KernelId rhs) { return KernelSpec(lhs) * KernelSpec(rhs); }

// Whether both have the same terms in the same order.
inline bool operator==(const KernelSpec& lhs, const KernelSpec& rhs) {
    const auto is_same_factor = [](const KernelFactor& factor_a, const KernelFactor& factor_b) {
        return factor_a.kernel_id == factor_b.kernel_id && factor_a.idx_term == factor_b.idx_term
                && factor_a.idx_dim_vec.n_elem == factor_b.idx_dim_vec.n_elem
                && arma::all(factor_a.idx_dim_vec == factor_b.idx_dim_vec);
    };
    return lhs.kern_factor_vec().size() == rhs.kern_factor_vec().size()
            && std::equal(
                    lhs.kern_factor_vec().begin(),
                    lhs.kern_factor_vec().end(),
                    rhs.kern_factor_vec().begin(),
                    is_same_factor);
}
inline bool operator!=(const KernelSpec& lhs, const KernelSpec& rhs) { return !(lhs == rhs); }

}  // namespace kernel

// Named by users, so in gpflash too.
using kernel::KernelId;
using kernel::KernelSpec;

namespace detail {

// Refuses one kernel whose id names none, such as End. check_kern_factor_vec checks the factors of a sum, once the
// number of inputs is known.
inline void check_kernel_spec(const kernel::KernelSpec& kernel_spec, const char* field_name, const char* caller) {
    if (!kernel_spec.is_sum_of_products()) check_enum_val(kernel_spec.kernel_id(), "KernelId", field_name, caller);
}

inline void check_kern_factor_vec(
        const std::vector<kernel::KernelFactor>& kern_factor_vec, const int n_dim, const char* caller) {
    int idx_term_sq_exp = -1;  // the last term with a sq_exp
    for (std::size_t i_factor = 0; i_factor < kern_factor_vec.size(); ++i_factor) {
        const kernel::KernelFactor& kern_factor = kern_factor_vec[i_factor];
        const std::string factor_name = "kern_factor_vec[" + std::to_string(i_factor) + "]";
        check_enum_val(kern_factor.kernel_id, "KernelId", (factor_name + ".kernel_id").c_str(), caller);

        const arma::uvec& idx_dim_vec = kern_factor.idx_dim_vec;
        const std::string idx_dim_name = factor_name + ".idx_dim_vec";
        check_idx_dim_ascending(idx_dim_vec, idx_dim_name.c_str(), caller);
        for (const arma::uword idx_dim : idx_dim_vec)
            if (idx_dim >= static_cast<arma::uword>(n_dim))
                throw ErrorInvalidInput(
                        error_prefix(caller, idx_dim_name.c_str()) + " names input " + std::to_string(idx_dim)
                        + ", but the data has " + std::to_string(n_dim) + " inputs, counted from 0.");

        if (kern_factor.kernel_id != kernel::KernelId::SqExp) continue;
        // exp(-a) exp(-b) = exp(-(a + b)): the length scales of an input they share cannot be told apart.
        if (kern_factor.idx_term == idx_term_sq_exp)
            throw ErrorInvalidInput(
                    error_prefix(caller, factor_name.c_str())
                    + " is a second sq_exp in its term. Their product is a single sq_exp, so give one on all of their "
                      "inputs.");
        idx_term_sq_exp = kern_factor.idx_term;
    }
}

}  // namespace detail
}  // namespace gpflash
