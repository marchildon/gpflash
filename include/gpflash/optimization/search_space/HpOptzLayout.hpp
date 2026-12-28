/**
 * HpOptzLayout.hpp -- which hyperparameters a fit searches, and where each sits in the optimizer's flat vector.
 *
 * One block per HpBlock, in enum order, contiguous from 0. An unsearched block has width 0 and no entry:
 *
 *   Gamma      hp_gamma, one per input that a kernel reads, less those OptzOptions::hp_gamma.fixed_val_vec fixes
 *   KernExtra  the kernel's extras, if it declares any, less those OptzOptions::hp_kern_extra.fixed_val_vec fixes
 *   Sig2K      sigma_k^2, unless it is fixed, or noise-free values and gradients give it in closed form
 *   Sig2FVal   sigma_f^2, only when the noise on the values is estimated
 *   Sig2FGrad  sigma_f_grad^2, only when the noise on the gradients of the target function is estimated
 *   KernWeight the weights of the terms of a sum of kernels after the first, less those
 *              OptzOptions::hp_kern_weight.fixed_val_vec fixes
 *
 * A vector block holds its searched components in increasing order. Widths and offsets are computed from the stored
 * fields. Append to HpBlock, never insert: a recorded fit is sliced back against these offsets. The packing is in
 * natural space.
 */
#pragma once

#include <armadillo>  // arma::vec
#include <array>      // std::array, the list of blocks
#include <cstddef>    // std::size_t
#include <string>     // std::string

#include "gpflash/core/Errors.hpp"       // the field checks
#include "gpflash/core/Platform.hpp"     // GPFLASH_CHECK
#include "gpflash/inputs/HpVal.hpp"      // HpVal, KernHpCount
#include "gpflash/inputs/NoiseSpec.hpp"  // NoiseRequest

namespace gpflash {

// The hyperparameter groups, in the order they occupy the flat vector.
enum class HpBlock {
    Gamma,
    KernExtra,
    Sig2K,
    Sig2FVal,
    Sig2FGrad,
    KernWeight,
    End,  // one past the last, for loops over the blocks
};

constexpr int N_HP_BLOCK = static_cast<int>(HpBlock::End);

// Every block, in that order, for loops over them.
inline const std::array<HpBlock, N_HP_BLOCK>& all_hp_blocks() {
    static const std::array<HpBlock, N_HP_BLOCK> hp_block_list = [] {
        std::array<HpBlock, N_HP_BLOCK> block_list{};
        for (int i_block = 0; i_block < N_HP_BLOCK; ++i_block)
            block_list[static_cast<std::size_t>(i_block)] = static_cast<HpBlock>(i_block);
        return block_list;
    }();
    return hp_block_list;
}

namespace detail {

// The components a fixed-value vector fixes: its positive entries. A loop, not arma::accu over a comparison, since
// the widths below are read on every objective evaluation.
inline int count_hp_fixed(const arma::vec& hp_fixed_vec) {
    int n_hp_fixed = 0;
    for (const double hp_fixed_val : hp_fixed_vec)
        if (hp_fixed_val > 0.0) ++n_hp_fixed;

    return n_hp_fixed;
}

}  // namespace detail

struct HpOptzLayout {
    KernHpCount kern_hp_count;  // every hyperparameter of the kernel, searched or fixed
    // The noise case of the values and of the gradients of the target function; the second is NoiseFree for a
    // gradient-free model.
    NoiseRequest f_val_noise_request = NoiseRequest::NoiseFree;
    NoiseRequest f_grad_noise_request = NoiseRequest::NoiseFree;
    bool is_hp_sig2_k_fixed = false;  // whether OptzOptions::hp_sig2_k.fixed_val_vec fixes sigma_k^2
    // What HpBlockOptions::fixed_val_vec and idx_fixed_vec fix in each vector block, with one entry per component: > 0
    // where it is fixed at that value, < 0 where it is searched. Empty when the block fixes none.
    arma::vec hp_gamma_fixed_vec;
    arma::vec hp_kern_extra_fixed_vec;
    arma::vec hp_kern_weight_fixed_vec;

    // Whether the data is noise-free in values and gradients, which gives sigma_k^2 a closed form unless it is fixed.
    bool is_noise_free() const {
        return f_val_noise_request == NoiseRequest::NoiseFree && f_grad_noise_request == NoiseRequest::NoiseFree;
    }

    // Entries the block occupies; 0 when not searched.
    int width(const HpBlock hp_block) const {
        switch (hp_block) {
            case HpBlock::Gamma:
                return kern_hp_count.n_hp_gamma - detail::count_hp_fixed(hp_gamma_fixed_vec);
            case HpBlock::KernExtra:
                return kern_hp_count.n_hp_kern_extra - detail::count_hp_fixed(hp_kern_extra_fixed_vec);
            case HpBlock::Sig2K:
                return (!is_noise_free() && !is_hp_sig2_k_fixed) ? 1 : 0;
            case HpBlock::Sig2FVal:
                return (f_val_noise_request == NoiseRequest::Estimate) ? 1 : 0;
            case HpBlock::Sig2FGrad:
                return (f_grad_noise_request == NoiseRequest::Estimate) ? 1 : 0;
            case HpBlock::KernWeight:
                return kern_hp_count.n_hp_kern_weight - detail::count_hp_fixed(hp_kern_weight_fixed_vec);
            case HpBlock::End:
                break;
        }
        return 0;
    }

    bool is_searched(const HpBlock hp_block) const { return width(hp_block) > 0; }

    // Components of the block, searched or fixed; 1 for a variance the model reads.
    int n_hp_in_block(const HpBlock hp_block) const {
        switch (hp_block) {
            case HpBlock::Gamma:
                return kern_hp_count.n_hp_gamma;
            case HpBlock::KernExtra:
                return kern_hp_count.n_hp_kern_extra;
            case HpBlock::KernWeight:
                return kern_hp_count.n_hp_kern_weight;
            case HpBlock::Sig2K:
            case HpBlock::Sig2FVal:
            case HpBlock::Sig2FGrad:
            case HpBlock::End:
                break;
        }
        return 1;
    }

    // The block's fixed values, as hp_gamma_fixed_vec describes; empty for a block that fixes none and for a variance.
    const arma::vec& hp_fixed_vec(const HpBlock hp_block) const {
        static const arma::vec empty_vec;
        if (hp_block == HpBlock::Gamma) return hp_gamma_fixed_vec;
        if (hp_block == HpBlock::KernExtra) return hp_kern_extra_fixed_vec;
        if (hp_block == HpBlock::KernWeight) return hp_kern_weight_fixed_vec;

        return empty_vec;
    }

    // The positions within the block of its searched components, in the order the flat vector holds them.
    arma::uvec idx_searched_vec(const HpBlock hp_block) const {
        const arma::uword n_searched = static_cast<arma::uword>(width(hp_block));
        const arma::vec& block_fixed_vec = hp_fixed_vec(hp_block);
        arma::uvec idx_vec(n_searched);
        arma::uword i_searched = 0;
        for (arma::uword i_hp = 0; i_searched < n_searched; ++i_hp)
            if (block_fixed_vec.is_empty() || !(block_fixed_vec(i_hp) > 0.0)) idx_vec(i_searched++) = i_hp;

        return idx_vec;
    }

    // First entry of the block, or -1 when not searched.
    int offset(const HpBlock hp_block) const {
        if (!is_searched(hp_block)) return -1;

        int i_hp_optz = 0;
        for (const HpBlock earlier_block : all_hp_blocks()) {
            if (earlier_block == hp_block) break;
            i_hp_optz += width(earlier_block);
        }

        return i_hp_optz;
    }

    // Length of the flat vector: the searched hyperparameters only.
    int n_hp_optz() const {
        int n_hp_optz_sum = 0;
        for (const HpBlock hp_block : all_hp_blocks()) n_hp_optz_sum += width(hp_block);

        return n_hp_optz_sum;
    }
};

// The block name: the HpVal field without its _vec suffix. For messages and report columns.
inline const char* to_hp_block_name(const HpBlock hp_block) {
    switch (hp_block) {
        case HpBlock::Gamma:
            return "hp_gamma";
        case HpBlock::KernExtra:
            return "hp_kern_extra";
        case HpBlock::Sig2K:
            return "hp_sig2_k";
        case HpBlock::Sig2FVal:
            return "hp_sig2_f_val";
        case HpBlock::Sig2FGrad:
            return "hp_sig2_f_grad";
        case HpBlock::KernWeight:
            return "hp_kern_weight";
        case HpBlock::End:
            break;
    }
    return "unknown";
}

// Name of one entry: "hp_gamma[2]", by its position in the block rather than in the flat vector, or "hp_sig2_k" for a
// block of one component.
inline std::string to_hp_entry_name(const HpOptzLayout& hp_optz_layout, const int i_hp_optz) {
    for (const HpBlock hp_block : all_hp_blocks()) {
        const int idx_block = hp_optz_layout.offset(hp_block);
        if (idx_block < 0 || i_hp_optz < idx_block || i_hp_optz >= idx_block + hp_optz_layout.width(hp_block)) continue;

        const std::string block_name_str = to_hp_block_name(hp_block);

        if (hp_optz_layout.n_hp_in_block(hp_block) == 1) return block_name_str;
        const arma::uword i_hp =
                hp_optz_layout.idx_searched_vec(hp_block)(static_cast<arma::uword>(i_hp_optz - idx_block));

        return block_name_str + "[" + std::to_string(i_hp) + "]";
    }

    return "entry " + std::to_string(i_hp_optz);
}

namespace detail {

// Precondition: both widths come from the caller's data and kernel, and the fixed values from OptzOptions, already
// broadcast and checked (calc_hp_fixed_block_vec).
inline void check_hp_optz_layout(const HpOptzLayout& hp_optz_layout, const char* caller) {
    check_positive_count(
            hp_optz_layout.kern_hp_count.n_hp_gamma,
            "HpOptzLayout::kern_hp_count.n_hp_gamma",
            caller,
            "Every kernel fits one per input it reads.");
    check_non_negative_count(
            hp_optz_layout.kern_hp_count.n_hp_kern_extra, "HpOptzLayout::kern_hp_count.n_hp_kern_extra", caller);
    check_non_negative_count(
            hp_optz_layout.kern_hp_count.n_hp_kern_weight, "HpOptzLayout::kern_hp_count.n_hp_kern_weight", caller);
    check_enum_val(hp_optz_layout.f_val_noise_request, "NoiseRequest", "HpOptzLayout::f_val_noise_request", caller);
    check_enum_val(hp_optz_layout.f_grad_noise_request, "NoiseRequest", "HpOptzLayout::f_grad_noise_request", caller);
    if (!hp_optz_layout.hp_gamma_fixed_vec.is_empty())
        check_vec_len(
                hp_optz_layout.hp_gamma_fixed_vec,
                hp_optz_layout.kern_hp_count.n_hp_gamma,
                "HpOptzLayout::hp_gamma_fixed_vec",
                caller);
    if (!hp_optz_layout.hp_kern_extra_fixed_vec.is_empty())
        check_vec_len(
                hp_optz_layout.hp_kern_extra_fixed_vec,
                hp_optz_layout.kern_hp_count.n_hp_kern_extra,
                "HpOptzLayout::hp_kern_extra_fixed_vec",
                caller);
    if (!hp_optz_layout.hp_kern_weight_fixed_vec.is_empty())
        check_vec_len(
                hp_optz_layout.hp_kern_weight_fixed_vec,
                hp_optz_layout.kern_hp_count.n_hp_kern_weight,
                "HpOptzLayout::hp_kern_weight_fixed_vec",
                caller);
}

// The searched components of a vector block given at its full length, in flat-vector order. Without a fixed component,
// the block itself.
inline arma::vec to_hp_searched_block_vec(
        const HpOptzLayout& hp_optz_layout, const arma::vec& full_block_vec, const HpBlock hp_block) {
    if (hp_optz_layout.hp_fixed_vec(hp_block).is_empty()) return full_block_vec;

    return full_block_vec.elem(hp_optz_layout.idx_searched_vec(hp_block));
}

// ── Between named hyperparameters and the flat vector ────────────────────────

// Writes one block of the flat vector, or of a vector with the same layout, such as the MLL gradient. The block comes
// at its full length, HpOptzLayout::n_hp_in_block, and its fixed components are left out; an unsearched block has no
// entry to write. The caller names each block, so that no value can land in another's place.
inline void fill_hp_block_inplace(
        const HpOptzLayout& hp_optz_layout,
        const HpBlock hp_block,
        const arma::vec& full_block_vec,
        arma::vec& hp_optz_vec_out) {
    GPFLASH_CHECK(check_vec_len(
            full_block_vec,
            hp_optz_layout.n_hp_in_block(hp_block),
            to_hp_block_name(hp_block),
            "fill_hp_block_inplace"));
    if (!hp_optz_layout.is_searched(hp_block)) return;

    const arma::uword i_first = static_cast<arma::uword>(hp_optz_layout.offset(hp_block));
    const arma::uword i_last = i_first + static_cast<arma::uword>(hp_optz_layout.width(hp_block)) - 1;
    hp_optz_vec_out.subvec(i_first, i_last) = to_hp_searched_block_vec(hp_optz_layout, full_block_vec, hp_block);
}

inline arma::vec to_hp_optz_vec(const HpOptzLayout& hp_optz_layout, const HpVal& hp_val_struct) {
    arma::vec hp_optz_vec(hp_optz_layout.n_hp_optz(), arma::fill::zeros);
    fill_hp_block_inplace(hp_optz_layout, HpBlock::Gamma, hp_val_struct.hp_gamma_vec, hp_optz_vec);
    fill_hp_block_inplace(hp_optz_layout, HpBlock::KernExtra, hp_val_struct.hp_kern_extra_vec, hp_optz_vec);
    fill_hp_block_inplace(hp_optz_layout, HpBlock::Sig2K, {hp_val_struct.hp_sig2_k}, hp_optz_vec);
    fill_hp_block_inplace(hp_optz_layout, HpBlock::Sig2FVal, {hp_val_struct.hp_sig2_f_val}, hp_optz_vec);
    fill_hp_block_inplace(hp_optz_layout, HpBlock::Sig2FGrad, {hp_val_struct.hp_sig2_f_grad}, hp_optz_vec);
    fill_hp_block_inplace(hp_optz_layout, HpBlock::KernWeight, hp_val_struct.hp_kern_weight_vec, hp_optz_vec);
    return hp_optz_vec;
}

// The searched entries of one block of a flat vector; empty when not searched. Works for vec and uvec.
template <class VecType>
inline VecType to_hp_block_vec(const HpOptzLayout& hp_optz_layout, const VecType& hp_optz_vec, const HpBlock hp_block) {
    if (!hp_optz_layout.is_searched(hp_block)) return VecType();

    const arma::uword i_first = static_cast<arma::uword>(hp_optz_layout.offset(hp_block));

    return hp_optz_vec.subvec(i_first, i_first + static_cast<arma::uword>(hp_optz_layout.width(hp_block)) - 1);
}

// A vector block at its full length: the searched components from the flat vector, the fixed ones at their fixed
// values. Without a fixed component, to_hp_block_vec.
inline arma::vec to_hp_full_block_vec(
        const HpOptzLayout& hp_optz_layout, const arma::vec& hp_optz_vec, const HpBlock hp_block) {
    const arma::vec& block_fixed_vec = hp_optz_layout.hp_fixed_vec(hp_block);
    if (block_fixed_vec.is_empty()) return to_hp_block_vec(hp_optz_layout, hp_optz_vec, hp_block);

    arma::vec full_block_vec = block_fixed_vec;
    if (hp_optz_layout.is_searched(hp_block))
        full_block_vec.elem(hp_optz_layout.idx_searched_vec(hp_block)) =
                to_hp_block_vec(hp_optz_layout, hp_optz_vec, hp_block);

    return full_block_vec;
}

// Inverse of to_hp_optz_vec. A fixed component of a vector block takes its fixed value; an unsearched scalar keeps
// HpVal's negative sentinel.
inline HpVal to_hp_val(const HpOptzLayout& hp_optz_layout, const arma::vec& hp_optz_vec) {
    HpVal hp_val_struct;
    hp_val_struct.hp_gamma_vec = to_hp_full_block_vec(hp_optz_layout, hp_optz_vec, HpBlock::Gamma);
    hp_val_struct.hp_kern_extra_vec = to_hp_full_block_vec(hp_optz_layout, hp_optz_vec, HpBlock::KernExtra);
    hp_val_struct.hp_kern_weight_vec = to_hp_full_block_vec(hp_optz_layout, hp_optz_vec, HpBlock::KernWeight);
    if (hp_optz_layout.is_searched(HpBlock::Sig2K))
        hp_val_struct.hp_sig2_k = hp_optz_vec(hp_optz_layout.offset(HpBlock::Sig2K));
    if (hp_optz_layout.is_searched(HpBlock::Sig2FVal))
        hp_val_struct.hp_sig2_f_val = hp_optz_vec(hp_optz_layout.offset(HpBlock::Sig2FVal));
    if (hp_optz_layout.is_searched(HpBlock::Sig2FGrad))
        hp_val_struct.hp_sig2_f_grad = hp_optz_vec(hp_optz_layout.offset(HpBlock::Sig2FGrad));

    return hp_val_struct;
}

}  // namespace detail
}  // namespace gpflash
