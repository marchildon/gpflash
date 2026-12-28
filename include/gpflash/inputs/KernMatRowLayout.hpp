/**
 * KernMatRowLayout.hpp -- which row of the kernel matrix holds what. The one owner of that arithmetic: other code asks
 * it for a point's rows or a row's point, and at most steps from one point to the next by n_row_per_point_w_der().
 */
#pragma once

#include <armadillo>
#include <memory>   // std::shared_ptr, std::make_shared
#include <utility>  // std::move

namespace gpflash {

// Which inputs have derivatives, where they are not the first ones.
struct DerInputs {
    arma::uvec idx_dim_vec;  // (n_der) the input that each derivative is in, in any order
    arma::ivec idx_der_vec;  // (n_dim) the way back: which derivative is in each input, -1 for none
};

// A view of a DerInputs or, without one, of the first n_der inputs. It must not outlive the DerInputs.
class DerInputMap {
   public:
    DerInputMap() = default;  // no derivatives
    DerInputMap(const int n_der, const DerInputs* der_inputs_ptr) : n_der_(n_der) {
        if (!der_inputs_ptr) return;
        idx_dim_ptr_ = der_inputs_ptr->idx_dim_vec.memptr();
        idx_der_ptr_ = der_inputs_ptr->idx_der_vec.memptr();
    }

    int n_der() const { return n_der_; }
    // Whether derivative i_der is in input i_der.
    bool is_identity() const { return !idx_dim_ptr_; }
    // The input that derivative i_der is in.
    int idx_dim(const int i_der) const { return idx_dim_ptr_ ? static_cast<int>(idx_dim_ptr_[i_der]) : i_der; }
    // The derivative in input i_dim, -1 for none.
    int idx_der(const int i_dim) const {
        if (idx_der_ptr_) return static_cast<int>(idx_der_ptr_[i_dim]);
        return i_dim < n_der_ ? i_dim : -1;
    }

   private:
    int n_der_ = 0;
    const arma::uword* idx_dim_ptr_ = nullptr;
    const arma::sword* idx_der_ptr_ = nullptr;
};

// The rows of K, Sigma, the data vector and the mean model basis, point after point. A point with derivatives owns
// n_row_per_point_w_der() consecutive rows, its value row and then one row per derivative; a point without owns its
// value row alone. The points with derivatives come first, so this order of the points may differ from the caller's.
struct KernMatRowLayout {
    int n_train = 0;
    int n_dim = 0;
    // The points and the inputs that have derivatives, both 0 for a gradient-free model.
    int n_train_w_der = 0;
    int n_der = 0;
    // Shared, since a layout is copied often. Null where the derivatives are in the first n_der inputs, and where the
    // points are in the caller's order.
    std::shared_ptr<const DerInputs> der_inputs_ptr;
    std::shared_ptr<const arma::uvec> idx_point_given_ptr;  // the caller's number of each point

    DerInputMap der_input_map() const { return DerInputMap(n_der, der_inputs_ptr.get()); }
    // The input that a point's row 1 + i_der is the derivative in.
    int idx_dim_of_der(const int i_der) const { return der_input_map().idx_dim(i_der); }

    // The caller's number of a point. The points conditioned on after the build come last in both orders.
    arma::uword idx_point_given(const arma::uword idx_point) const {
        if (!idx_point_given_ptr || idx_point >= idx_point_given_ptr->n_elem) return idx_point;
        return (*idx_point_given_ptr)(idx_point);
    }

    // Whether the model is gradient-enhanced.
    bool has_f_grad() const { return n_train_w_der > 0; }
    // Whether every derivative at every point is given.
    bool has_every_der() const { return n_train_w_der == n_train && n_der == n_dim; }

    bool is_point_w_der(const int idx_point) const { return idx_point < n_train_w_der; }

    int n_row_per_point_w_der() const { return n_der + 1; }
    int n_row_of_point(const int idx_point) const { return is_point_w_der(idx_point) ? n_row_per_point_w_der() : 1; }
    // The rows of the points with derivatives, which are the first ones.
    int n_row_w_der() const { return n_train_w_der * n_row_per_point_w_der(); }
    // The order of Sigma.
    int n_row() const { return n_row_w_der() + (n_train - n_train_w_der); }

    // A point's value row, and n_row() for idx_point = n_train. Its derivative i_der is the row 1 + i_der after it.
    int idx_val_row(const int idx_point) const {
        if (is_point_w_der(idx_point)) return idx_point * n_row_per_point_w_der();
        return n_row_w_der() + (idx_point - n_train_w_der);
    }

    // The way back: the point that owns a row, and the row's place among that point's own, 0 for the value row.
    int idx_point(const int idx_row) const {
        return idx_row < n_row_w_der() ? idx_row / n_row_per_point_w_der() : n_train_w_der + (idx_row - n_row_w_der());
    }
    int idx_row_in_blk(const int idx_row) const {
        return idx_row < n_row_w_der() ? idx_row % n_row_per_point_w_der() : 0;
    }
    bool is_val_row(const int idx_row) const { return idx_row_in_blk(idx_row) == 0; }

    // The first column of K's strict upper triangle that holds the kernel factors of idx_point_col with each point
    // after it (KernelBase::calc_kmat_point_column_with_f_grad_inplace): as many columns as there are rows below the
    // point's own, so no two points share one.
    int idx_col_factor(const int idx_point_col) const { return n_row() - idx_val_row(idx_point_col + 1); }
};

namespace detail {

// Whether an index vector is 0, 1, 2, ...
inline bool is_identity_order(const arma::uvec& idx_vec) {
    for (arma::uword i_entry = 0; i_entry < idx_vec.n_elem; ++i_entry)
        if (idx_vec(i_entry) != i_entry) return false;
    return true;
}

// Null for the first inputs. idx_dim_w_der_vec holds each input at most once, all below n_dim.
inline std::shared_ptr<const DerInputs> make_der_inputs_ptr(const int n_dim, const arma::uvec& idx_dim_w_der_vec) {
    if (is_identity_order(idx_dim_w_der_vec)) return nullptr;
    DerInputs der_inputs;
    der_inputs.idx_dim_vec = idx_dim_w_der_vec;
    der_inputs.idx_der_vec.set_size(static_cast<arma::uword>(n_dim));
    der_inputs.idx_der_vec.fill(-1);
    for (arma::uword i_der = 0; i_der < idx_dim_w_der_vec.n_elem; ++i_der)
        der_inputs.idx_der_vec(idx_dim_w_der_vec(i_der)) = static_cast<arma::sword>(i_der);
    return std::make_shared<const DerInputs>(std::move(der_inputs));
}

// The points of idx_train_w_der_vec in its order, then the others in theirs; null where that changes nothing.
// idx_train_w_der_vec holds each point at most once, all below n_train.
inline std::shared_ptr<const arma::uvec> make_idx_point_given_ptr(
        const int n_train, const arma::uvec& idx_train_w_der_vec) {
    if (is_identity_order(idx_train_w_der_vec)) return nullptr;
    const arma::uword n_point = static_cast<arma::uword>(n_train);
    arma::uvec idx_point_given_vec(n_point, arma::fill::none);
    arma::uvec has_der_vec(n_point, arma::fill::zeros);
    arma::uword i_point = 0;
    for (const arma::uword idx_train : idx_train_w_der_vec) {
        idx_point_given_vec(i_point++) = idx_train;
        has_der_vec(idx_train) = 1;
    }
    for (arma::uword i_train = 0; i_train < n_point; ++i_train)
        if (!has_der_vec(i_train)) idx_point_given_vec(i_point++) = i_train;
    return std::make_shared<const arma::uvec>(std::move(idx_point_given_vec));
}

inline KernMatRowLayout make_kern_mat_row_layout(
        const int n_train, const int n_dim, const int n_train_w_der, const int n_der) {
    KernMatRowLayout kern_mat_row_layout;
    kern_mat_row_layout.n_train = n_train;
    kern_mat_row_layout.n_dim = n_dim;
    kern_mat_row_layout.n_train_w_der = n_train_w_der;
    kern_mat_row_layout.n_der = n_der;
    return kern_mat_row_layout;
}

// Every derivative at every point where has_f_grad is set, and none otherwise.
inline KernMatRowLayout make_kern_mat_row_layout(const int n_train, const int n_dim, const bool has_f_grad) {
    return make_kern_mat_row_layout(n_train, n_dim, has_f_grad ? n_train : 0, has_f_grad ? n_dim : 0);
}
inline KernMatRowLayout make_kern_mat_row_layout(const arma::mat& X_ndim_ntrain_mat, const bool has_f_grad) {
    return make_kern_mat_row_layout(
            static_cast<int>(X_ndim_ntrain_mat.n_cols), static_cast<int>(X_ndim_ntrain_mat.n_rows), has_f_grad);
}

}  // namespace detail
}  // namespace gpflash
