/**
 * KernelTermEncoding.hpp -- the terms of a sum of products of kernels as one list of integers, which a cache file
 * stores and the hashes read.
 *
 * Each term is its number of factors, then per factor its KernelId, its number of inputs, and those inputs. Every list
 * follows its length, so no two structures encode alike: sq_exp[0,2] + matern_5_2 * periodic[1] is
 *
 *     1,  SqExp, 2, 0, 2,    2,  Matern52, 0,  Periodic, 1, 1
 *
 * where a factor with 0 inputs is one on every input, as in KernelFactor::idx_dim_vec.
 */
#pragma once

#include <armadillo>
#include <limits>   // std::numeric_limits
#include <utility>  // std::move
#include <vector>

#include "gpflash/core/Errors.hpp"        // ErrorInvalidInput, error_prefix
#include "gpflash/inputs/KernelSpec.hpp"  // kernel::KernelSpec, KernelFactor

namespace gpflash {
namespace cache {
namespace detail {

// The integer that stands for a kernel in a file and in the hashes: its KernelId, or 0 for a sum of products, whose
// terms tell it from the kernel of that id. End would not do for a sum, as it moves whenever a kernel is added.
inline arma::u64 to_stored_kernel_id(const kernel::KernelSpec& kernel_spec) {
    if (kernel_spec.is_sum_of_products()) return 0;
    return static_cast<arma::u64>(kernel_spec.kernel_id());
}

// The terms a file stores: those of a sum of products, and none for one kernel, which its id names.
inline int calc_n_stored_kern_term(const kernel::KernelSpec& kernel_spec) {
    if (!kernel_spec.is_sum_of_products()) return 0;
    return kernel_spec.n_term();
}

inline arma::u64_vec to_kern_term_code_vec(const kernel::KernelSpec& kernel_spec) {
    std::vector<arma::u64> code_vec;
    int idx_term = -1;
    std::size_t idx_n_factor = 0;  // where the term's number of factors is
    for (const kernel::KernelFactor& kern_factor : kernel_spec.kern_factor_vec()) {
        if (kern_factor.idx_term != idx_term) {
            idx_term = kern_factor.idx_term;
            idx_n_factor = code_vec.size();
            code_vec.push_back(0);
        }
        ++code_vec[idx_n_factor];
        code_vec.push_back(static_cast<arma::u64>(kern_factor.kernel_id));
        code_vec.push_back(kern_factor.idx_dim_vec.n_elem);
        for (const arma::uword idx_dim : kern_factor.idx_dim_vec) code_vec.push_back(idx_dim);
    }
    return arma::u64_vec(code_vec);
}

// The inverse, of a list that may be damaged: a count is read only as far as the list goes, and a value no int holds
// or a term without factors is refused. Whether the factors make a kernel is check_kern_factor_vec's to say.
inline kernel::KernelSpec to_kernel_spec(const arma::u64_vec& code_vec, const char* caller) {
    const auto throw_damaged = [caller]() {
        throw ErrorInvalidInput(
                gpflash::detail::error_prefix(caller, "kern_term_code_vec")
                + " does not describe the terms of a kernel; the file was probably truncated or hand-edited.");
    };
    arma::uword i_code = 0;
    const auto read_next = [&code_vec, &i_code, &throw_damaged]() -> int {
        if (i_code == code_vec.n_elem || code_vec(i_code) > static_cast<arma::u64>(std::numeric_limits<int>::max()))
            throw_damaged();
        return static_cast<int>(code_vec(i_code++));
    };

    std::vector<kernel::KernelFactor> kern_factor_vec;
    for (int idx_term = 0; i_code < code_vec.n_elem; ++idx_term) {
        const int n_factor = read_next();
        if (n_factor == 0) throw_damaged();
        for (int i_factor = 0; i_factor < n_factor; ++i_factor) {
            kernel::KernelFactor kern_factor;
            kern_factor.idx_term = idx_term;
            kern_factor.kernel_id = static_cast<kernel::KernelId>(read_next());
            const int n_idx_dim = read_next();
            std::vector<arma::uword> idx_dim_vec;
            for (int i_idx_dim = 0; i_idx_dim < n_idx_dim; ++i_idx_dim)
                idx_dim_vec.push_back(static_cast<arma::uword>(read_next()));
            kern_factor.idx_dim_vec = arma::uvec(idx_dim_vec);
            kern_factor_vec.push_back(kern_factor);
        }
    }
    return kernel::KernelSpec(std::move(kern_factor_vec));
}

}  // namespace detail
}  // namespace cache
}  // namespace gpflash
