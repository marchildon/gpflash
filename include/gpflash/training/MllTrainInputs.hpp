/**
 * MllTrainInputs.hpp -- what an MLL evaluation reads that stays fixed through a fit: the counts, whether the model
 * is gradient-enhanced, the kernel's center, the mean model, the data vector and the mean model basis at the training
 * points. The optimizer's objective builds it once per fit and the posterior build once; eval_mll builds it for its
 * one evaluation.
 */
#pragma once

#include <armadillo>  // arma::vec, arma::mat
#include <string>     // std::string, for the refusals

#include "gpflash/core/Errors.hpp"          // the field checks below compose
#include "gpflash/core/Platform.hpp"        // GPFLASH_CHECK
#include "gpflash/inputs/ModelOptions.hpp"  // ModelOptions
#include "gpflash/inputs/TrainingData.hpp"  // TrainingData, has_f_grad_train, calc_n_row
#include "gpflash/kernels/KernelBase.hpp"   // kernel::KernelBase, for the center
#include "gpflash/mean/MeanModel.hpp"       // mean::MeanModel, make_mean_model, calc_train_basis_mat

namespace gpflash {
namespace detail {

struct MllTrainInputs {
    int n_train = 0;
    int n_dim = 0;
    bool has_f_grad = false;  // gradient-enhanced, so each point owns n_dim + 1 rows rather than one
    arma::vec x_center_vec;   // (n_dim) the point the kernel measures the training points from
    mean::MeanModel mean_model;

    // The evaluations of the target function, one entry per row of Sigma: f_val_train_vec for a gradient-free model,
    // and for a gradient-enhanced one each point's value then its gradient (point-major). The MLL evaluation reads
    // this, never TrainingData::f_val_train_vec.
    arma::vec f_data_train_vec;       // (n_row)
    arma::mat Basis_nrow_nbasis_mat;  // (n_row, n_basis) the mean model basis, with gradient rows where there are any
};

// The evaluations of the target function in row order. For a gradient-enhanced model, the (1, n_train) values over the
// (n_dim, n_train) gradients is an (n_dim + 1, n_train) column-major matrix whose memory is already the point-major
// vector.
inline arma::vec build_f_data_train_vec(const TrainingData& train_data) {
    if (!has_f_grad_train(train_data)) return train_data.f_val_train_vec;
    return arma::vectorise(arma::join_cols(train_data.f_val_train_vec.t(), train_data.f_grad_train_ndim_ntrain_mat));
}

// The mean model basis's value rows alone, (n_train, n_basis): what a fit of the values alone would use.
inline arma::mat build_f_val_row_basis_mat(const MllTrainInputs& mll_train_inputs) {
    if (!mll_train_inputs.has_f_grad) return mll_train_inputs.Basis_nrow_nbasis_mat;
    const arma::uvec f_val_row_idx_vec = arma::regspace<arma::uvec>(
            0,
            static_cast<arma::uword>(calc_n_row_per_point(mll_train_inputs.n_dim, /*has_f_grad=*/true)),
            mll_train_inputs.Basis_nrow_nbasis_mat.n_rows - 1);
    return mll_train_inputs.Basis_nrow_nbasis_mat.rows(f_val_row_idx_vec);
}

// Postcondition.
inline void check_mll_train_inputs(const MllTrainInputs& mll_train_inputs, const char* caller) {
    check_positive_count(mll_train_inputs.n_train, "MllTrainInputs::n_train", caller);
    check_positive_count(mll_train_inputs.n_dim, "MllTrainInputs::n_dim", caller);
    const arma::uword n_row = static_cast<arma::uword>(
            calc_n_row(mll_train_inputs.n_train, mll_train_inputs.n_dim, mll_train_inputs.has_f_grad));
    check_vec_len(mll_train_inputs.f_data_train_vec, n_row, "MllTrainInputs::f_data_train_vec", caller);
    check_mat_n_rows(mll_train_inputs.Basis_nrow_nbasis_mat, n_row, "MllTrainInputs::Basis_nrow_nbasis_mat", caller);
}

// What a gradient-enhanced model needs of the kernel and the options. Every entry point reaches this before K
// is allocated: inside the parallel fill, the kernel's own refusal would terminate the process.
inline void check_f_grad_supported(
        const kernel::KernelBase& kern_fun,
        const TrainingData& train_data,
        const ModelOptions& model_opts,
        const char* caller) {
    if (!has_f_grad_train(train_data)) return;
    if (!kern_fun.is_f_grad_capable())
        throw ErrorNotImplemented(
                std::string("gpflash::") + caller + ": the kernel " + kern_fun.kernel_name()
                + " cannot fit the gradients of the target function (TrainingData::f_grad_train_ndim_ntrain_mat). Use "
                  "sq_exp or matern_5_2.");
    if (model_opts.symmetry_spec.is_on())
        throw ErrorNotImplemented(
                std::string("gpflash::") + caller
                + ": a symmetry model cannot fit the gradients of the target function "
                  "(TrainingData::f_grad_train_ndim_ntrain_mat).");
}

// train_data must already be checked. The mean model's own checks run here, in make_mean_model and
// calc_train_basis_mat, so a malformed one names caller.
inline MllTrainInputs build_mll_train_inputs(
        const kernel::KernelBase& kern_fun,
        const TrainingData& train_data,
        const ModelOptions& model_opts,
        const char* caller) {
    check_f_grad_supported(kern_fun, train_data, model_opts, caller);

    MllTrainInputs mll_train_inputs;
    mll_train_inputs.n_train = static_cast<int>(train_data.X_ndim_ntrain_mat.n_cols);
    mll_train_inputs.n_dim = static_cast<int>(train_data.X_ndim_ntrain_mat.n_rows);
    mll_train_inputs.has_f_grad = has_f_grad_train(train_data);
    mll_train_inputs.x_center_vec = kern_fun.calc_x_center_vec(train_data.X_ndim_ntrain_mat, model_opts.symmetry_spec);
    mll_train_inputs.mean_model = mean::make_mean_model(model_opts, mll_train_inputs.n_dim, caller);
    mll_train_inputs.f_data_train_vec = build_f_data_train_vec(train_data);
    mll_train_inputs.Basis_nrow_nbasis_mat = mean::calc_train_basis_mat(
            mll_train_inputs.mean_model, train_data.X_ndim_ntrain_mat, mll_train_inputs.has_f_grad, caller);

    GPFLASH_CHECK(check_mll_train_inputs(mll_train_inputs, "build_mll_train_inputs"));
    return mll_train_inputs;
}

}  // namespace detail
}  // namespace gpflash
