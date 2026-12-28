/**
 * HpAtBound.hpp -- which hyperparameters the fit left on a box bound: one field per HpVal field, and whether the
 * gradient noise variance was searched at all.
 */
#pragma once

#include <algorithm>  // std::max
#include <armadillo>  // arma::uvec, the per-block flag vectors
#include <cstddef>    // std::size_t
#include <string>     // the summary below

#include "gpflash/core/Errors.hpp"                             // the field checks below compose
#include "gpflash/core/Platform.hpp"                           // GPFLASH_CHECK
#include "gpflash/optimization/search_space/HpOptzLayout.hpp"  // HpOptzLayout, whose offsets to_hp_at_bound slices against

namespace gpflash {

struct HpAtBound {
    arma::uvec hp_gamma_at_bound_vec;        // (n_hp_gamma), every kernel; 0 at a fixed component
    arma::uvec hp_kern_extra_at_bound_vec;   // (n_hp_kern_extra), empty for a kernel with no extras; 0 where fixed
    arma::uvec hp_kern_weight_at_bound_vec;  // (n_hp_kern_weight), empty unless the kernel is a sum; 0 where fixed

    bool hp_sig2_k_at_bound = false;       // false where the block was not searched
    bool hp_sig2_f_val_at_bound = false;   // likewise
    bool hp_sig2_f_grad_at_bound = false;  // likewise
    // Whether the noise on the gradients of the target function was searched, so a gradient-free report keeps its lines
    // unchanged.
    bool is_hp_sig2_f_grad_searched = false;

    // arma::any is false on an empty vector, which is what a kernel with no extras carries.
    bool has_any() const {
        return hp_sig2_k_at_bound || hp_sig2_f_val_at_bound || hp_sig2_f_grad_at_bound
                || arma::any(hp_gamma_at_bound_vec) || arma::any(hp_kern_extra_at_bound_vec)
                || arma::any(hp_kern_weight_at_bound_vec);
    }
};

namespace detail {

// Postcondition. The lengths come from the kernel, which this tier cannot reach.
inline void check_hp_at_bound(
        const HpAtBound& hp_at_bound_struct, const KernHpCount& kern_hp_count, const char* caller) {
    check_vec_len(
            hp_at_bound_struct.hp_gamma_at_bound_vec,
            kern_hp_count.n_hp_gamma,
            "HpAtBound::hp_gamma_at_bound_vec",
            caller);
    check_vec_len(
            hp_at_bound_struct.hp_kern_extra_at_bound_vec,
            kern_hp_count.n_hp_kern_extra,
            "HpAtBound::hp_kern_extra_at_bound_vec",
            caller);
    check_vec_len(
            hp_at_bound_struct.hp_kern_weight_at_bound_vec,
            kern_hp_count.n_hp_kern_weight,
            "HpAtBound::hp_kern_weight_at_bound_vec",
            caller);
}

// One vector block's flags at its full length: the searched components' from the flat vector, 0 at a fixed one,
// which no bound holds.
inline arma::uvec to_hp_full_block_flags_vec(
        const HpOptzLayout& hp_optz_layout, const arma::uvec& flags_vec, const HpBlock hp_block) {
    arma::uvec full_block_flags_vec(
            static_cast<arma::uword>(hp_optz_layout.n_hp_in_block(hp_block)), arma::fill::zeros);
    if (hp_optz_layout.is_searched(hp_block))
        full_block_flags_vec.elem(hp_optz_layout.idx_searched_vec(hp_block)) =
                to_hp_block_vec(hp_optz_layout, flags_vec, hp_block);

    return full_block_flags_vec;
}

// Slice a flat flag vector into the named blocks.
inline HpAtBound to_hp_at_bound(const HpOptzLayout& hp_optz_layout, const arma::uvec& flags_vec) {
    check_vec_len(flags_vec, hp_optz_layout.n_hp_optz(), "flags_vec", "to_hp_at_bound", "One flag per searched entry.");

    HpAtBound hp_at_bound_struct;
    hp_at_bound_struct.hp_gamma_at_bound_vec = to_hp_full_block_flags_vec(hp_optz_layout, flags_vec, HpBlock::Gamma);
    hp_at_bound_struct.hp_kern_extra_at_bound_vec =
            to_hp_full_block_flags_vec(hp_optz_layout, flags_vec, HpBlock::KernExtra);
    hp_at_bound_struct.hp_kern_weight_at_bound_vec =
            to_hp_full_block_flags_vec(hp_optz_layout, flags_vec, HpBlock::KernWeight);
    if (hp_optz_layout.is_searched(HpBlock::Sig2K))
        hp_at_bound_struct.hp_sig2_k_at_bound = flags_vec(hp_optz_layout.offset(HpBlock::Sig2K)) != 0;
    if (hp_optz_layout.is_searched(HpBlock::Sig2FVal))
        hp_at_bound_struct.hp_sig2_f_val_at_bound = flags_vec(hp_optz_layout.offset(HpBlock::Sig2FVal)) != 0;
    if (hp_optz_layout.is_searched(HpBlock::Sig2FGrad)) {
        hp_at_bound_struct.is_hp_sig2_f_grad_searched = true;
        hp_at_bound_struct.hp_sig2_f_grad_at_bound = flags_vec(hp_optz_layout.offset(HpBlock::Sig2FGrad)) != 0;
    }

    GPFLASH_CHECK(check_hp_at_bound(hp_at_bound_struct, hp_optz_layout.kern_hp_count, "to_hp_at_bound"));
    return hp_at_bound_struct;
}

// Which positions in a 0/1 flag vector are set: {0, 1, 0, 1} gives "1, 3", all-clear gives "none", empty gives "n/a" --
// the kernel has no such block, rather than none of it at a bound.
inline std::string to_at_bound_index_string(const arma::uvec& at_bound_flags_vec) {
    if (at_bound_flags_vec.is_empty()) return "n/a";

    std::string index_str;
    for (arma::uword i_flag = 0; i_flag < at_bound_flags_vec.n_elem; ++i_flag) {
        if (at_bound_flags_vec(i_flag) == 0) continue;
        if (!index_str.empty()) index_str += ", ";
        index_str += std::to_string(i_flag);
    }

    return index_str.empty() ? "none" : index_str;
}

// One block's answer in the report: the pinned indices of a vector block, yes or no for a variance.
inline std::string to_at_bound_answer_string(const HpAtBound& hp_at_bound_struct, const HpBlock hp_block) {
    const auto to_yes_no_string = [](const bool is_at_bound) { return std::string(is_at_bound ? "yes" : "no"); };
    switch (hp_block) {
        case HpBlock::Gamma:
            return to_at_bound_index_string(hp_at_bound_struct.hp_gamma_at_bound_vec);
        case HpBlock::KernExtra:
            return to_at_bound_index_string(hp_at_bound_struct.hp_kern_extra_at_bound_vec);
        case HpBlock::Sig2K:
            return to_yes_no_string(hp_at_bound_struct.hp_sig2_k_at_bound);
        case HpBlock::Sig2FVal:
            return to_yes_no_string(hp_at_bound_struct.hp_sig2_f_val_at_bound);
        case HpBlock::Sig2FGrad:
            return to_yes_no_string(hp_at_bound_struct.hp_sig2_f_grad_at_bound);
        case HpBlock::KernWeight:
            return to_at_bound_index_string(hp_at_bound_struct.hp_kern_weight_at_bound_vec);
        case HpBlock::End:
            break;
    }
    return "n/a";
}

}  // namespace detail

// Block names are padded to this width so the answers line up.
constexpr int SUMMARY_BLOCK_NAME_WIDTH = 14;

// One line per block, named as in HpOptzLayout, less the noise on the gradients where it was not searched and the term
// weights where there are none. A vector block lists the pinned indices; a scalar says yes/no.
// The lines are built as strings, so an index list of any length reaches the report whole.
inline std::string to_summary_string(const HpAtBound& hp_at_bound_struct) {
    std::string summary_str;
    for (const HpBlock hp_block : all_hp_blocks()) {
        if (hp_block == HpBlock::Sig2FGrad && !hp_at_bound_struct.is_hp_sig2_f_grad_searched) continue;
        if (hp_block == HpBlock::KernWeight && hp_at_bound_struct.hp_kern_weight_at_bound_vec.is_empty()) continue;
        const std::string answer_str = detail::to_at_bound_answer_string(hp_at_bound_struct, hp_block);
        const std::string name_str = to_hp_block_name(hp_block);
        const int n_pad = std::max(0, SUMMARY_BLOCK_NAME_WIDTH - static_cast<int>(name_str.size()));
        summary_str +=
                "  " + name_str + std::string(static_cast<std::size_t>(n_pad), ' ') + " at bound  " + answer_str + "\n";
    }

    return summary_str;
}

}  // namespace gpflash
