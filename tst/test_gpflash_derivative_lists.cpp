// The lists of the points and inputs that have derivatives (TrainingData::idx_train_w_der_vec and idx_dim_w_der_vec):
// every result against the same data put in the order that needs no list, a list that says what a count does against
// the count, and the lists that are refused.
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "GpFlashTestSupport.hpp"
#include "gpflash/optimization/HpOptimizer.hpp"
#include "gpflash/posterior_build/PosteriorBuild.hpp"
#include "gpflash/training/EvalMll.hpp"

using gpflash::GpPosterior;
using gpflash::HpVal;
using gpflash::KernelId;
using gpflash::MllResult;
using gpflash::ModelOptions;
using gpflash::NoiseSpec;
using gpflash::PosteriorOptions;
using gpflash::PosteriorResult;
using gpflash::TrainingData;
using gpflash_test::format_err;
using gpflash_test::rejects;
using gpflash_test::rel_err;
using gpflash_test::report;

namespace {

constexpr int kNdim = 4;
constexpr int kNtrain = 11;
// The same model with its rows and columns in another order, which rounds apart as Sigma's condition number allows.
constexpr double kTolReordered = 1e-9;

const arma::uvec kIdxTrain = {8, 1, 5, 10, 3, 2};
const arma::uvec kIdxDim = {3, 0};
// The orders that put those first.
const arma::uvec kTrainOrder = {8, 1, 5, 10, 3, 2, 0, 4, 6, 7, 9};
const arma::uvec kDimOrder = {3, 0, 1, 2};

arma::vec to_first_dims(const arma::vec& ndim_vec) { return ndim_vec.is_empty() ? ndim_vec : ndim_vec.elem(kDimOrder); }

struct ListCase {
    std::string label;
    KernelId kernel_id = KernelId::Matern52;
    int n_extra = 0;
    double mirror = 0.0;  // 1 for an even mirror, -1 for an odd one
    bool has_noise = true;
    bool has_mean_powers = false;
};

std::vector<ListCase> make_list_cases() {
    std::vector<ListCase> list_case_vec;
    for (const KernelId kernel_id : {KernelId::SqExp, KernelId::Matern52, KernelId::RatQuad, KernelId::Periodic})
        for (const double mirror : {0.0, 1.0, -1.0})
            for (const bool has_noise : {false, true}) {
                ListCase list_case;
                list_case.kernel_id = kernel_id;
                list_case.n_extra = gpflash::kernel::kernel_by_id(kernel_id).n_hp_kern_extra(kNdim);
                list_case.mirror = mirror;
                list_case.has_noise = has_noise;
                list_case.has_mean_powers = has_noise && mirror == 0.0;
                list_case.label = std::string(gpflash::kernel::to_kernel_name(kernel_id))
                        + (mirror == 0.0 ? "" : (mirror > 0.0 ? ", even" : ", odd"))
                        + (has_noise ? ", noise" : ", no noise") + (list_case.has_mean_powers ? ", mean powers" : "");
                list_case_vec.push_back(list_case);
            }
    return list_case_vec;
}

// One model, with its data listed and the same data reordered so that counts describe it.
struct ModelPair {
    TrainingData listed_data, ordered_data;
    ModelOptions listed_opts, ordered_opts;
    HpVal listed_hp, ordered_hp;
};

ModelPair make_model_pair(const ListCase& list_case) {
    std::mt19937_64 rng(17);
    ModelPair pair;
    TrainingData& listed = pair.listed_data;
    listed.X_ndim_ntrain_mat = gpflash_test::draw_uniform_mat(rng, kNdim, kNtrain, -1.0, 1.0);
    listed.X_ndim_ntrain_mat.row(3) += 1.5;  // off the plane of the mirror, which flips input 3
    listed.f_val_train_vec = gpflash_test::draw_normal_vec(rng, kNtrain);
    listed.f_grad_train_nder_ntrainwder_mat =
            arma::reshape(gpflash_test::draw_normal_vec(rng, 2 * 6), /*n_rows=*/2, /*n_cols=*/6);
    listed.idx_train_w_der_vec = kIdxTrain;
    listed.idx_dim_w_der_vec = kIdxDim;
    TrainingData& ordered = pair.ordered_data;
    ordered.X_ndim_ntrain_mat = arma::mat(listed.X_ndim_ntrain_mat.cols(kTrainOrder)).rows(kDimOrder);
    ordered.f_val_train_vec = listed.f_val_train_vec.elem(kTrainOrder);
    ordered.f_grad_train_nder_ntrainwder_mat = listed.f_grad_train_nder_ntrainwder_mat;
    ordered.n_train_w_der = 6;
    ordered.n_der = 2;
    if (list_case.has_noise) {
        const arma::vec sig2_f_val_vec = gpflash_test::draw_uniform_mat(rng, kNtrain, 1, 0.01, 0.1);
        listed.sig2_f_val = sig2_f_val_vec;
        ordered.sig2_f_val = arma::vec(sig2_f_val_vec.elem(kTrainOrder));
        // One per derivative, so in the order of the gradients' rows in both.
        listed.sig2_f_grad = arma::vec{0.02, 0.3};
        ordered.sig2_f_grad = arma::vec{0.02, 0.3};
    }

    ModelOptions& listed_opts = pair.listed_opts;
    listed_opts.kernel_spec = list_case.kernel_id;
    listed_opts.cond_max = 1e6;
    if (list_case.mirror != 0.0) {
        listed_opts.symmetry_spec.mirror_sign_vec = {1.0, 1.0, 1.0, -1.0};
        listed_opts.symmetry_spec.is_even_symmetry = list_case.mirror > 0.0;
        listed_opts.has_mean_model_constant = list_case.mirror > 0.0;
    }
    pair.ordered_opts = listed_opts;
    pair.ordered_opts.symmetry_spec.mirror_sign_vec = to_first_dims(listed_opts.symmetry_spec.mirror_sign_vec);
    if (list_case.has_mean_powers) {
        listed_opts.mean_model_degree_vec = {1, 0, 1, 2};
        listed_opts.mean_model_power_ndim_nterm_mat = arma::umat(arma::uvec{2, 0, 0, 1});
        pair.ordered_opts.mean_model_degree_vec = listed_opts.mean_model_degree_vec.elem(kDimOrder);
        pair.ordered_opts.mean_model_power_ndim_nterm_mat = listed_opts.mean_model_power_ndim_nterm_mat.rows(kDimOrder);
    }

    pair.listed_hp.hp_gamma_vec = {0.5, 0.3, 0.7, 0.4};
    if (list_case.kernel_id == KernelId::Periodic) pair.listed_hp.hp_gamma_vec *= 0.2;
    if (list_case.n_extra == kNdim) pair.listed_hp.hp_kern_extra_vec = {0.9, 1.3, 0.7, 1.1};
    if (list_case.n_extra == 1) pair.listed_hp.hp_kern_extra_vec = {1.4};
    pair.listed_hp.hp_sig2_k = 1.2;
    pair.ordered_hp = pair.listed_hp;
    pair.ordered_hp.hp_gamma_vec = to_first_dims(pair.listed_hp.hp_gamma_vec);
    if (list_case.n_extra == kNdim) pair.ordered_hp.hp_kern_extra_vec = to_first_dims(pair.listed_hp.hp_kern_extra_vec);
    return pair;
}

bool test_mll(const ListCase& list_case, const ModelPair& pair) {
    const MllResult listed =
            gpflash::eval_mll(pair.listed_data, pair.listed_hp, pair.listed_opts, /*return_mll_grad=*/true);
    const MllResult ordered =
            gpflash::eval_mll(pair.ordered_data, pair.ordered_hp, pair.ordered_opts, /*return_mll_grad=*/true);
    const gpflash::MllHpGrad& listed_grad = listed.mll_hp_grad_struct;
    const gpflash::MllHpGrad& ordered_grad = ordered.mll_hp_grad_struct;
    const double mll_err = std::fabs(listed.mll - ordered.mll) / std::fabs(ordered.mll);
    double grad_err = rel_err(to_first_dims(listed_grad.d_mll_d_hp_gamma_vec), ordered_grad.d_mll_d_hp_gamma_vec);
    if (list_case.n_extra > 0) {
        arma::vec listed_extra_vec = listed_grad.d_mll_d_hp_kern_extra_vec;
        if (list_case.n_extra == kNdim) listed_extra_vec = to_first_dims(listed_extra_vec);
        grad_err = std::max(grad_err, rel_err(listed_extra_vec, ordered_grad.d_mll_d_hp_kern_extra_vec));
    }
    const std::string detail = "MLL " + format_err(mll_err) + ", gradient " + format_err(grad_err);
    return report(
            (list_case.label + ": the MLL and its gradient").c_str(),
            std::max(mll_err, grad_err) <= kTolReordered,
            detail.c_str());
}

arma::mat make_query_points_mat() {
    std::mt19937_64 rng(29);
    return gpflash_test::draw_uniform_mat(rng, kNdim, 5, -1.0, 1.0);
}

double calc_posterior_err(const GpPosterior& listed, const GpPosterior& ordered) {
    const arma::mat X_post_mat = make_query_points_mat();
    const arma::mat X_post_ordered_mat = X_post_mat.rows(kDimOrder);
    PosteriorOptions post_opts;
    post_opts.return_mean_grad = true;
    post_opts.return_var_grad = true;
    double err = 0.0;
    const auto update_err = [&](const PosteriorResult& a, const PosteriorResult& b) {
        err = std::max(
                {err,
                 rel_err(a.mean_post_vec, b.mean_post_vec),
                 rel_err(a.var_post_vec, b.var_post_vec),
                 rel_err(arma::mat(a.d_mean_post_d_x_post_ndim_npost_mat.rows(kDimOrder)),
                         b.d_mean_post_d_x_post_ndim_npost_mat),
                 rel_err(arma::mat(a.d_var_post_d_x_post_ndim_npost_mat.rows(kDimOrder)),
                         b.d_var_post_d_x_post_ndim_npost_mat)});
    };
    update_err(listed.eval(X_post_mat, post_opts), ordered.eval(X_post_ordered_mat, post_opts));
    update_err(
            listed.eval(arma::vec(X_post_mat.col(1)), post_opts),
            ordered.eval(arma::vec(X_post_ordered_mat.col(1)), post_opts));
    // The mean without the variance takes another path.
    post_opts.return_var = false;
    post_opts.return_var_grad = false;
    const PosteriorResult listed_mean = listed.eval(X_post_mat, post_opts);
    const PosteriorResult ordered_mean = ordered.eval(X_post_ordered_mat, post_opts);
    err = std::max(
            {err,
             rel_err(listed_mean.mean_post_vec, ordered_mean.mean_post_vec),
             rel_err(arma::mat(listed_mean.d_mean_post_d_x_post_ndim_npost_mat.rows(kDimOrder)),
                     ordered_mean.d_mean_post_d_x_post_ndim_npost_mat)});
    return err;
}

double calc_leave_one_out_err(const GpPosterior& listed, const GpPosterior& ordered, const int n_cond_obs) {
    const gpflash::LeaveOneOutResult a = listed.calc_leave_one_out(), b = ordered.calc_leave_one_out();
    // The observations conditioned on come last in both.
    arma::uvec order_vec = kTrainOrder;
    for (int i_obs = 0; i_obs < n_cond_obs; ++i_obs)
        order_vec = arma::join_cols(order_vec, arma::uvec{static_cast<arma::uword>(kNtrain + i_obs)});
    double err = 0.0;
    const auto update_err = [&](const arma::vec& a_vec, const arma::vec& b_vec) {
        err = std::max(err, rel_err(arma::vec(a_vec.elem(order_vec)), b_vec));
    };
    update_err(a.residual_vec, b.residual_vec);
    update_err(a.var_post_vec, b.var_post_vec);
    update_err(a.nugget_noise_vec, b.nugget_noise_vec);
    update_err(a.standardized_residual_vec, b.standardized_residual_vec);
    update_err(a.log_predictive_density_vec, b.log_predictive_density_vec);
    return err;
}

bool test_posterior(const ListCase& list_case, const ModelPair& pair) {
    const GpPosterior listed = gpflash::make_posterior(pair.listed_data, pair.listed_hp, pair.listed_opts);
    const GpPosterior ordered = gpflash::make_posterior(pair.ordered_data, pair.ordered_hp, pair.ordered_opts);
    const double post_err = calc_posterior_err(listed, ordered);
    const double loo_err = calc_leave_one_out_err(listed, ordered, 0);

    std::mt19937_64 rng(41);
    arma::mat X_obs_mat = gpflash_test::draw_uniform_mat(rng, kNdim, 2, 0.2, 1.0);
    const GpPosterior listed_cond =
            listed.condition_on_observations(gpflash_test::make_train_data(X_obs_mat, {0.4, -0.2}, NoiseSpec(0.05)));
    const GpPosterior ordered_cond = ordered.condition_on_observations(
            gpflash_test::make_train_data(X_obs_mat.rows(kDimOrder), {0.4, -0.2}, NoiseSpec(0.05)));
    const double cond_err = std::max(
            calc_posterior_err(listed_cond, ordered_cond), calc_leave_one_out_err(listed_cond, ordered_cond, 2));
    // The noise record stays in the caller's order, the observations after it.
    bool pass_noise = true;
    if (list_case.has_noise) {
        const arma::vec& sig2_vec = listed_cond.post_model_info().sig2_f_val_vec;
        pass_noise = arma::approx_equal(
                sig2_vec,
                arma::join_cols(pair.listed_data.sig2_f_val.sig2_vec(), arma::vec{0.05, 0.05}),
                "absdiff",
                0.0);
    }

    const std::string detail = "queries " + format_err(post_err) + ", leave-one-out " + format_err(loo_err)
            + ", conditioned " + format_err(cond_err);
    return report(
            (list_case.label + ": the posterior").c_str(),
            std::max({post_err, loo_err, cond_err}) <= kTolReordered && pass_noise,
            detail.c_str());
}

// Paths that agree with the data: at noise-free training points every path is at the measured values, and has the
// measured derivatives.
bool test_sample_paths(const KernelId kernel_id) {
    ListCase list_case;
    list_case.kernel_id = kernel_id;
    list_case.n_extra = gpflash::kernel::kernel_by_id(kernel_id).n_hp_kern_extra(kNdim);
    list_case.has_noise = false;
    ModelPair pair = make_model_pair(list_case);
    pair.listed_opts.cond_max = 1e10;
    const GpPosterior posterior = gpflash::make_posterior(pair.listed_data, pair.listed_hp, pair.listed_opts);
    const int n_path = 3;
    const gpflash::PosteriorSamplePaths paths = posterior.make_sample_paths(n_path, /*seed=*/5);
    double val_err = 0.0, der_err = 0.0;
    for (int i_path = 0; i_path < n_path; ++i_path) {
        const arma::uvec idx_path_vec(kNtrain, arma::fill::value(static_cast<arma::uword>(i_path)));
        const gpflash::SamplePathResult result =
                paths.eval_paired(pair.listed_data.X_ndim_ntrain_mat, idx_path_vec, /*return_grad=*/true);
        val_err = std::max(val_err, arma::abs(result.path_val_vec - pair.listed_data.f_val_train_vec).max());
        const arma::mat d_path_mat = arma::mat(result.d_path_val_d_x_post_ndim_npost_mat.cols(kIdxTrain)).rows(kIdxDim);
        der_err = std::max(der_err, arma::abs(d_path_mat - pair.listed_data.f_grad_train_nder_ntrainwder_mat).max());
    }
    const std::string detail = "values " + format_err(val_err) + ", derivatives " + format_err(der_err);
    return report(
            (std::string(gpflash::kernel::to_kernel_name(kernel_id)) + ": paths go through the data").c_str(),
            std::max(val_err, der_err) <= 1e-3,
            detail.c_str());
}

// The optimizer's search is over the inputs in the order they are given, so the two fits take different steps to the
// same optimum.
bool test_fit() {
    ListCase list_case;
    list_case.has_noise = true;
    ModelPair pair = make_model_pair(list_case);
    pair.listed_data.sig2_f_val = NoiseSpec::estimated();
    pair.ordered_data.sig2_f_val = NoiseSpec::estimated();
    // A smooth function, so that the fit has a well defined optimum.
    const auto fill_data = [](const arma::uvec& idx_train_vec, const arma::uvec& idx_dim_vec, TrainingData& data) {
        const arma::mat& X_mat = data.X_ndim_ntrain_mat;
        const arma::vec w_vec = {1.1, 0.7, -0.6, 0.9};
        for (arma::uword i_train = 0; i_train < X_mat.n_cols; ++i_train)
            data.f_val_train_vec(i_train) = std::sin(arma::dot(w_vec, X_mat.col(i_train)));
        for (arma::uword i_col = 0; i_col < idx_train_vec.n_elem; ++i_col)
            for (arma::uword i_row = 0; i_row < idx_dim_vec.n_elem; ++i_row)
                data.f_grad_train_nder_ntrainwder_mat(i_row, i_col) =
                        w_vec(idx_dim_vec(i_row)) * std::cos(arma::dot(w_vec, X_mat.col(idx_train_vec(i_col))));
    };
    fill_data(kIdxTrain, kIdxDim, pair.listed_data);
    pair.listed_data.sig2_f_grad = 1e-4;
    pair.listed_data.sig2_f_val = 1e-4;
    pair.ordered_data.f_val_train_vec = pair.listed_data.f_val_train_vec.elem(kTrainOrder);
    pair.ordered_data.f_grad_train_nder_ntrainwder_mat = pair.listed_data.f_grad_train_nder_ntrainwder_mat;
    pair.ordered_data.sig2_f_grad = 1e-4;
    pair.ordered_data.sig2_f_val = 1e-4;

    gpflash::OptzOptions optz_opts;
    optz_opts.model_options = pair.listed_opts;
    const gpflash::MllOptzResult listed = gpflash::select_hp_with_max_mll(pair.listed_data, optz_opts);
    optz_opts.model_options = pair.ordered_opts;
    const gpflash::MllOptzResult ordered = gpflash::select_hp_with_max_mll(pair.ordered_data, optz_opts);
    const double mll_listed = gpflash::eval_mll(pair.listed_data, listed.hp_val_struct, pair.listed_opts).mll;
    const double mll_ordered = gpflash::eval_mll(pair.ordered_data, ordered.hp_val_struct, pair.ordered_opts).mll;
    char detail[gpflash_test::kDetailLen];
    std::snprintf(detail, sizeof(detail), "MLL %.8f and %.8f", mll_listed, mll_ordered);
    return report("a fit reaches the same optimum", std::fabs(mll_listed - mll_ordered) <= 1e-4, detail);
}

// A list of the first points and inputs is the counts' model, to the last bit, and its input hash.
bool test_leading_lists() {
    const ModelPair pair = make_model_pair(make_list_cases()[7]);
    TrainingData leading_data = pair.ordered_data;
    leading_data.n_train_w_der = 0;
    leading_data.n_der = 0;
    leading_data.idx_train_w_der_vec = arma::regspace<arma::uvec>(0, 5);
    leading_data.idx_dim_w_der_vec = {0, 1};
    const GpPosterior by_list = gpflash::make_posterior(leading_data, pair.ordered_hp, pair.ordered_opts);
    const GpPosterior by_count = gpflash::make_posterior(pair.ordered_data, pair.ordered_hp, pair.ordered_opts);
    const GpPosterior listed = gpflash::make_posterior(pair.listed_data, pair.listed_hp, pair.listed_opts);
    bool pass =
            report("a list of the first ones is the count",
                   by_list.mll() == by_count.mll() && by_list.input_hash() == by_count.input_hash()
                           && gpflash::detail::calc_training_data_hash(leading_data)
                                   == gpflash::detail::calc_training_data_hash(pair.ordered_data)
                           && arma::approx_equal(
                                   by_list.lin_sol_sigma_residual_vec(),
                                   by_count.lin_sol_sigma_residual_vec(),
                                   "absdiff",
                                   0.0));
    TrainingData other_data = pair.listed_data;
    other_data.idx_train_w_der_vec(0) = 0;
    const GpPosterior other = gpflash::make_posterior(other_data, pair.listed_hp, pair.listed_opts);
    other_data = pair.listed_data;
    other_data.idx_dim_w_der_vec(0) = 1;
    const GpPosterior other_dim = gpflash::make_posterior(other_data, pair.listed_hp, pair.listed_opts);
    pass &=
            report("another list is another input hash",
                   other.input_hash() != listed.input_hash() && other_dim.input_hash() != listed.input_hash()
                           && gpflash::detail::calc_training_data_hash(other_data)
                                   != gpflash::detail::calc_training_data_hash(pair.listed_data));

    // Every input, in another order.
    TrainingData every_data = pair.listed_data;
    every_data.idx_dim_w_der_vec = kDimOrder;
    every_data.f_grad_train_nder_ntrainwder_mat = arma::mat(4, 6, arma::fill::value(0.3));
    every_data.f_grad_train_nder_ntrainwder_mat.row(2) *= -2.0;
    every_data.sig2_f_grad = 0.1;
    TrainingData natural_data = every_data;
    natural_data.idx_dim_w_der_vec.reset();
    natural_data.f_grad_train_nder_ntrainwder_mat.rows(kDimOrder) = every_data.f_grad_train_nder_ntrainwder_mat;
    const double mll = gpflash::eval_mll(every_data, pair.listed_hp, pair.listed_opts).mll;
    const double mll_natural = gpflash::eval_mll(natural_data, pair.listed_hp, pair.listed_opts).mll;
    pass &=
            report("every input in another order is the same model",
                   std::fabs(mll - mll_natural) <= kTolReordered * std::fabs(mll_natural));
    return pass;
}

#if GPFLASH_HAVE_POSTERIOR_CACHE
bool test_cache() {
    const std::string path = "test_gpflash_derivative_lists.h5";
    const ModelPair pair = make_model_pair(make_list_cases()[7]);
    const GpPosterior posterior = gpflash::make_posterior(pair.listed_data, pair.listed_hp, pair.listed_opts);
    posterior.save_precompute(path);
    const GpPosterior loaded =
            gpflash::load_posterior_verified(path, pair.listed_data, pair.listed_hp, pair.listed_opts);
    PosteriorOptions post_opts;
    post_opts.return_mean_grad = true;
    post_opts.return_var_grad = true;
    const PosteriorResult a = posterior.eval(make_query_points_mat(), post_opts);
    const PosteriorResult b = loaded.eval(make_query_points_mat(), post_opts);
    const auto is_same = [](const arma::mat& a_mat, const arma::mat& b_mat) {
        return arma::approx_equal(a_mat, b_mat, "absdiff", 0.0);
    };
    bool pass = report(
            "a loaded posterior is the saved one",
            is_same(a.mean_post_vec, b.mean_post_vec) && is_same(a.var_post_vec, b.var_post_vec)
                    && is_same(a.d_mean_post_d_x_post_ndim_npost_mat, b.d_mean_post_d_x_post_ndim_npost_mat)
                    && is_same(a.d_var_post_d_x_post_ndim_npost_mat, b.d_var_post_d_x_post_ndim_npost_mat)
                    && is_same(posterior.calc_leave_one_out().residual_vec, loaded.calc_leave_one_out().residual_vec));
    const gpflash::cache::CacheInfo cache_info = gpflash::cache::peek_info(path);
    pass &=
            report("the file records that it has lists",
                   cache_info.has_idx_train_w_der_vec && cache_info.has_idx_dim_w_der_vec
                           && cache_info.n_train_w_der == 6 && cache_info.n_der == 2);
    TrainingData other_data = pair.listed_data;
    other_data.idx_dim_w_der_vec = {0, 3};
    bool is_refused = false;
    try {
        gpflash::load_posterior_verified(path, other_data, pair.listed_hp, pair.listed_opts);
    } catch (const std::exception&) {
        is_refused = true;
    }
    pass &= report("a verified load refuses another list", is_refused);
    // A damaged list is refused before it is used: the first ones in order, for which no file holds a list, an index
    // twice, one past the last, and one too few.
    for (const arma::u64_vec& bad_vec :
         {arma::u64_vec{0, 1}, arma::u64_vec{3, 3}, arma::u64_vec{4, 0}, arma::u64_vec{3}}) {
        posterior.save_precompute(path);
        bad_vec.save(arma::hdf5_name(path, "idx_dim_w_der_vec", arma::hdf5_opts::replace));
        std::string message;
        try {
            gpflash::load_posterior(path);
        } catch (const gpflash::ErrorInvalidInput& error) {
            message = error.what();
        }
        pass &= report(
                "a damaged list is refused", message.find("idx_dim_w_der_vec") != std::string::npos, message.c_str());
    }
    std::remove(path.c_str());
    return pass;
}
#endif

bool test_refusals() {
    const ModelPair pair = make_model_pair(make_list_cases()[7]);
    const auto rejects_change = [&](const std::function<void(TrainingData&)>& change) {
        TrainingData broken = pair.listed_data;
        change(broken);
        return rejects([&] { gpflash::eval_mll(broken, pair.listed_hp, pair.listed_opts); })
                && rejects([&] { gpflash::make_posterior(broken, pair.listed_hp, pair.listed_opts); }) && rejects([&] {
                       gpflash::OptzOptions optz_opts;
                       optz_opts.model_options = pair.listed_opts;
                       gpflash::select_hp_with_max_mll(broken, optz_opts);
                   });
    };
    bool pass =
            report("a point past the last",
                   rejects_change([](TrainingData& broken) { broken.idx_train_w_der_vec(2) = kNtrain; }));
    pass &=
            report("an input past the last",
                   rejects_change([](TrainingData& broken) { broken.idx_dim_w_der_vec(1) = kNdim; }));
    pass &= report("a point listed twice", rejects_change([](TrainingData& broken) {
                       broken.idx_train_w_der_vec(2) = broken.idx_train_w_der_vec(0);
                   }));
    pass &= report("an input listed twice", rejects_change([](TrainingData& broken) {
                       broken.idx_dim_w_der_vec = {3, 3};
                   }));
    pass &= report(
            "a list and a count of points", rejects_change([](TrainingData& broken) { broken.n_train_w_der = 6; }));
    pass &= report("a list and a count of inputs", rejects_change([](TrainingData& broken) { broken.n_der = 2; }));
    pass &= report("a list that is too short", rejects_change([](TrainingData& broken) {
                       broken.idx_train_w_der_vec = {8, 1};
                   }));
    pass &= report("lists without gradients", rejects_change([](TrainingData& broken) {
                       broken.f_grad_train_nder_ntrainwder_mat.reset();
                       broken.sig2_f_grad = 0.0;
                   }));

    // Two inputs' derivatives, of which one is across the mirror's plane, at a point on it: the message names the
    // point by its column in X.
    ListCase list_case;
    list_case.mirror = 1.0;
    ModelPair even_pair = make_model_pair(list_case);
    even_pair.listed_data.X_ndim_ntrain_mat(3, 5) = 0.0;
    std::string message;
    try {
        gpflash::eval_mll(even_pair.listed_data, even_pair.listed_hp, even_pair.listed_opts);
    } catch (const gpflash::ErrorInvalidInput& error) {
        message = error.what();
    }
    pass &=
            report("a derivative across the mirror's plane, its point named as given",
                   message.find("training point 5 ") != std::string::npos,
                   message.c_str());
    even_pair.listed_data.X_ndim_ntrain_mat(3, 5) = 1.1;
    even_pair.listed_data.X_ndim_ntrain_mat(3, 6) = 0.0;  // a point without derivatives may be there
    pass &= report("a point on the plane without derivatives is accepted", gpflash_test::accepts([&] {
                       gpflash::eval_mll(even_pair.listed_data, even_pair.listed_hp, even_pair.listed_opts);
                   }));
    return pass;
}

}  // namespace

int main() {
    bool pass = test_refusals();
    pass &= test_leading_lists();
#if GPFLASH_HAVE_POSTERIOR_CACHE
    pass &= test_cache();
#endif
    for (const ListCase& list_case : make_list_cases()) {
        const ModelPair pair = make_model_pair(list_case);
        pass &= test_mll(list_case, pair);
        pass &= test_posterior(list_case, pair);
    }
    for (const KernelId kernel_id : {KernelId::SqExp, KernelId::Matern52, KernelId::RatQuad, KernelId::Periodic})
        pass &= test_sample_paths(kernel_id);
    pass &= test_fit();
    return pass ? 0 : 1;
}
