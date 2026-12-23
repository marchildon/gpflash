/**
 * KernMatRowLayout.hpp -- which row of the kernel matrix holds what. The one owner of that arithmetic: other code asks
 * it for a point's rows or a row's point, and at most steps from one point to the next by n_row_per_point_w_der().
 */
#pragma once

#include <armadillo>

namespace gpflash {

// The rows of K, Sigma, the data vector and the mean model basis, point after point. A point with derivatives owns
// n_row_per_point_w_der() consecutive rows, its value row and then one derivative row per input; a point without owns
// its value row alone. The points with derivatives come first.
struct KernMatRowLayout {
    int n_train = 0;
    int n_dim = 0;
    // The points and the inputs that have derivatives, both 0 for a gradient-free model.
    int n_train_w_der = 0;
    int n_dim_w_der = 0;

    // Whether the model is gradient-enhanced.
    bool has_f_grad() const { return n_train_w_der > 0; }
    // Whether every derivative at every point is given.
    bool has_every_der() const { return n_train_w_der == n_train && n_dim_w_der == n_dim; }

    bool is_point_w_der(const int idx_point) const { return idx_point < n_train_w_der; }

    int n_row_per_point_w_der() const { return n_dim_w_der + 1; }
    int n_row_of_point(const int idx_point) const { return is_point_w_der(idx_point) ? n_row_per_point_w_der() : 1; }
    // The rows of the points with derivatives, which are the first ones.
    int n_row_w_der() const { return n_train_w_der * n_row_per_point_w_der(); }
    // The order of Sigma.
    int n_row() const { return n_row_w_der() + (n_train - n_train_w_der); }

    // A point's value row, and n_row() for idx_point = n_train. The derivative in input i_dim is the row 1 + i_dim
    // after it.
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

inline KernMatRowLayout make_kern_mat_row_layout(
        const int n_train, const int n_dim, const int n_train_w_der, const int n_dim_w_der) {
    KernMatRowLayout kern_mat_row_layout;
    kern_mat_row_layout.n_train = n_train;
    kern_mat_row_layout.n_dim = n_dim;
    kern_mat_row_layout.n_train_w_der = n_train_w_der;
    kern_mat_row_layout.n_dim_w_der = n_dim_w_der;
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
