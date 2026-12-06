/**
 * ReservedCholFactor.hpp -- a lower Cholesky factor held in the leading (n_row, n_row) block of a square buffer with
 * room for more rows, so the factor of a matrix enlarged by rows and columns extends it in place.
 *
 * For Sigma enlarged by m rows, with Sigma_nm the new columns of the old rows and Sigma_mm the new block,
 *
 *     L_new = [ L    0 ]      B = L^-1 Sigma_nm,   C = chol(Sigma_mm - B^T B)
 *             [ B^T  C ]
 *
 * so an extension writes only the m new rows, O(n^2 m) for B against O((n + m)^3) for a new factorization. The solves
 * read only the leading block's lower triangle, through BLAS with the buffer's leading dimension.
 */
#pragma once

#include <armadillo>
#include <cstring>  // std::memmove
#include <string>
#include <utility>  // std::move

#include "gpflash/core/Errors.hpp"              // ErrorInvalidInput, check_mat_is_square
#include "gpflash/core/Platform.hpp"            // GPFLASH_CHECK
#include "gpflash/linear_algebra/Cholesky.hpp"  // solve_chol_blas_in_buffer_inplace

namespace gpflash {
namespace detail {

struct ReservedCholFactor {
    arma::mat buffer_mat;   // (n_capacity, n_capacity); the factor is its leading block's lower triangle
    arma::uword n_row = 0;  // the factor's order

    arma::uword n_capacity() const { return buffer_mat.n_rows; }
    bool is_empty() const { return n_row == 0; }
    double operator()(const arma::uword i_row, const arma::uword i_col) const { return buffer_mat(i_row, i_col); }

    // The factor in a new buffer, max(n_capacity, n_capacity_min) square. Only the leading block's lower triangle is
    // copied, since nothing else is read; the rest is left unset. Empty stays empty.
    ReservedCholFactor copy_with_capacity(const arma::uword n_capacity_min) const {
        ReservedCholFactor chol_factor;
        if (is_empty()) return chol_factor;
        const arma::uword n_capacity_new = n_capacity_min > n_capacity() ? n_capacity_min : n_capacity();
        chol_factor.buffer_mat.set_size(n_capacity_new, n_capacity_new);
        for (arma::uword i_col = 0; i_col < n_row; ++i_col)
            chol_factor.buffer_mat.col(i_col).subvec(i_col, n_row - 1) = buffer_mat.col(i_col).subvec(i_col, n_row - 1);
        chol_factor.n_row = n_row;
        return chol_factor;
    }

    // Grows the buffer to exactly n_capacity_min when smaller, copying the factor. Conditioning past the reserve thus
    // copies the factor on every call; PosteriorBuildOptions::n_post_cond_obs_max reserves the rows up front.
    void reserve(const arma::uword n_capacity_min) {
        if (n_capacity_min <= n_capacity()) return;
        if (is_empty()) {
            // Nothing to copy, and copy_with_capacity would return an empty buffer.
            buffer_mat.set_size(n_capacity_min, n_capacity_min);
            return;
        }
        ReservedCholFactor grown_factor = copy_with_capacity(n_capacity_min);
        buffer_mat = std::move(grown_factor.buffer_mat);
    }
};

// An (n_row, n_row) view of buffer_mat's first n_row * n_row entries, where a factor is built or read before
// make_reserved_chol_factor_in_buffer takes the buffer. Strict, so it cannot reallocate; unusable once the buffer
// moves.
inline arma::mat view_leading_entries(arma::mat& buffer_mat, const arma::uword n_row) {
    return arma::mat(buffer_mat.memptr(), n_row, n_row, /*copy_aux_mem=*/false, /*strict=*/true);
}

// A buffer that can hold a factor of order n_row: square, with at least n_row rows.
inline void check_reserved_buffer(const arma::mat& buffer_mat, const arma::uword n_row, const char* caller) {
    check_mat_is_square(buffer_mat, "buffer_mat", caller);
    if (buffer_mat.n_rows < n_row)
        throw ErrorInvalidInput(
                error_prefix(caller, "buffer_mat") + " has " + std::to_string(buffer_mat.n_rows)
                + " rows, fewer than the factor's " + std::to_string(n_row) + ".");
}

// Takes the buffer whose view_leading_entries holds a factor of order n_row and moves each column's lower part to the
// buffer's leading dimension, in place. Last column first: each lands at or after where it was and past the columns
// still to move. With no room, nothing moves.
inline ReservedCholFactor make_reserved_chol_factor_in_buffer(arma::mat&& buffer_mat, const arma::uword n_row) {
    GPFLASH_CHECK(check_reserved_buffer(buffer_mat, n_row, "make_reserved_chol_factor_in_buffer"));
    const arma::uword n_capacity = buffer_mat.n_rows;
    double* const buffer_ptr = buffer_mat.memptr();
    if (n_capacity > n_row)
        for (arma::uword i_col = n_row; i_col-- > 1;)
            std::memmove(
                    buffer_ptr + i_col * n_capacity + i_col,
                    buffer_ptr + i_col * n_row + i_col,
                    (n_row - i_col) * sizeof(double));
    ReservedCholFactor chol_factor;
    chol_factor.n_row = n_row;
    chol_factor.buffer_mat = std::move(buffer_mat);
    return chol_factor;
}

// The solves of Cholesky.hpp on a reserved factor.

// rhs_vec memory: IN: b, OUT: L^-1 b
inline void solve_chol_forward_vec_inplace(const ReservedCholFactor& chol_factor, arma::vec& rhs_vec) {
    solve_chol_blas_in_buffer_inplace(
            chol_factor.buffer_mat.memptr(), chol_factor.n_row, chol_factor.n_capacity(), rhs_vec.memptr(), 1, 'N');
}

// rhs_mat memory: IN: B, OUT: L^-1 B
inline void solve_chol_forward_mat_inplace(const ReservedCholFactor& chol_factor, arma::mat& rhs_mat) {
    solve_chol_blas_in_buffer_inplace(
            chol_factor.buffer_mat.memptr(),
            chol_factor.n_row,
            chol_factor.n_capacity(),
            rhs_mat.memptr(),
            static_cast<int>(rhs_mat.n_cols),
            'N');
}

// rhs_vec memory: IN: b, OUT: L^-T b
inline void solve_chol_transpose_vec_inplace(const ReservedCholFactor& chol_factor, arma::vec& rhs_vec) {
    solve_chol_blas_in_buffer_inplace(
            chol_factor.buffer_mat.memptr(), chol_factor.n_row, chol_factor.n_capacity(), rhs_vec.memptr(), 1, 'T');
}

// rhs_mat memory: IN: B, OUT: L^-T B
inline void solve_chol_transpose_mat_inplace(const ReservedCholFactor& chol_factor, arma::mat& rhs_mat) {
    solve_chol_blas_in_buffer_inplace(
            chol_factor.buffer_mat.memptr(),
            chol_factor.n_row,
            chol_factor.n_capacity(),
            rhs_mat.memptr(),
            static_cast<int>(rhs_mat.n_cols),
            'T');
}

// L^T b, (n_row). Reads the lower triangle of the leading block.
inline arma::vec calc_chol_transpose_prod_vec(const ReservedCholFactor& chol_factor, const arma::vec& b_vec) {
    arma::vec prod_vec(chol_factor.n_row);
    for (arma::uword i_col = 0; i_col < chol_factor.n_row; ++i_col)
        prod_vec(i_col) = arma::dot(
                chol_factor.buffer_mat.col(i_col).subvec(i_col, chol_factor.n_row - 1),
                b_vec.subvec(i_col, chol_factor.n_row - 1));
    return prod_vec;
}

}  // namespace detail
}  // namespace gpflash
