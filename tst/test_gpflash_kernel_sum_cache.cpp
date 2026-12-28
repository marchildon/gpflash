// Saving and loading the posterior of a sum of products of kernels: what is loaded serves the same predictions, knows
// its kernel, and is refused for another model.
#include <cstdio>
#include <string>
#include <vector>

#include "GpFlashKernelSumTestSupport.hpp"
#include "gpflash/posterior_build/PosteriorBuild.hpp"
#include "gpflash/posterior_cache/KernelTermEncoding.hpp"

#if GPFLASH_HAVE_POSTERIOR_CACHE

using gpflash::GpPosterior;
using gpflash::HpVal;
using gpflash::ModelOptions;
using gpflash::PosteriorOptions;
using gpflash::PosteriorResult;
using gpflash::TrainingData;
using gpflash::kernel::KernelSpec;
using gpflash_test::DerCase;
using gpflash_test::KernelId;
using gpflash_test::kKernSumNdim;
using gpflash_test::make_hp_val;
using gpflash_test::make_kernel_sum_train_data;
using gpflash_test::make_model_opts;
using gpflash_test::ModelCase;
using gpflash_test::rejects;
using gpflash_test::report;
namespace cache = gpflash::cache;

namespace {

constexpr double kSig2FVal = 0.05;

// Removes its file when it goes out of scope.
struct CacheFile {
    std::string path;
    explicit CacheFile(const std::string& file_name) : path(file_name) { std::remove(path.c_str()); }
    ~CacheFile() { std::remove(path.c_str()); }
    CacheFile(const CacheFile&) = delete;
    CacheFile& operator=(const CacheFile&) = delete;
};

TrainingData make_train_data(const ModelCase& model_case) {
    return make_kernel_sum_train_data(model_case.der_case, kSig2FVal);
}

GpPosterior build(const ModelCase& model_case) {
    return gpflash::make_posterior(make_train_data(model_case), make_hp_val(model_case), make_model_opts(model_case));
}

// Bit for bit: a load reads back what the save wrote, and derives the rest as the build does.
bool is_same_prediction(const GpPosterior& posterior_a, const GpPosterior& posterior_b, const bool has_variance) {
    std::mt19937_64 rng(31);
    const arma::mat X_ndim_npost_mat = gpflash_test::draw_uniform_mat(rng, kKernSumNdim, 6, -1.0, 1.0);
    PosteriorOptions post_opts;
    post_opts.return_mean_grad = true;
    post_opts.return_var = has_variance;
    post_opts.return_var_grad = has_variance;
    const PosteriorResult result_a = posterior_a.eval(X_ndim_npost_mat, post_opts);
    const PosteriorResult result_b = posterior_b.eval(X_ndim_npost_mat, post_opts);
    return arma::all(result_a.mean_post_vec == result_b.mean_post_vec)
            && arma::all(arma::vectorise(
                    result_a.d_mean_post_d_x_post_ndim_npost_mat == result_b.d_mean_post_d_x_post_ndim_npost_mat))
            && arma::all(result_a.var_post_vec == result_b.var_post_vec)
            && arma::all(arma::vectorise(
                    result_a.d_var_post_d_x_post_ndim_npost_mat == result_b.d_var_post_d_x_post_ndim_npost_mat));
}

bool test_round_trip(const ModelCase& model_case) {
    const GpPosterior posterior = build(model_case);
    const CacheFile full_file("test_kernel_sum_full.h5"), mean_only_file("test_kernel_sum_mean_only.h5");
    posterior.save_precompute(full_file.path);
    posterior.save_precompute(mean_only_file.path, /*note=*/"", /*include_variance_data=*/false);

    const GpPosterior loaded_posterior = gpflash::load_posterior(full_file.path);
    bool pass = is_same_prediction(posterior, loaded_posterior, /*has_variance=*/true);
    pass &= is_same_prediction(posterior, gpflash::load_posterior(mean_only_file.path), /*has_variance=*/false);
    pass &= loaded_posterior.kernel_name() == posterior.kernel_name();
    const GpPosterior verified_posterior = gpflash::load_posterior_verified(
            full_file.path, make_train_data(model_case), make_hp_val(model_case), make_model_opts(model_case));
    pass &= is_same_prediction(posterior, verified_posterior, /*has_variance=*/true);

    // The header alone names the kernel.
    const cache::CacheInfo cache_info = cache::peek_info(full_file.path);
    pass &= cache::to_summary_string(cache_info).find(posterior.kernel_name()) != std::string::npos;
    return report(("round_trip: " + model_case.label).c_str(), pass);
}

// A verified load, and a load for a given kernel, refuse a file of another structure or weight.
bool test_refusals() {
    const ModelCase model_case = gpflash_test::make_model_cases().front();
    const TrainingData train_data = make_train_data(model_case);
    const HpVal hp_val_struct = make_hp_val(model_case);
    const ModelOptions model_opts = make_model_opts(model_case);
    const CacheFile file("test_kernel_sum_refusals.h5");
    build(model_case).save_precompute(file.path);

    const auto refuses = [&](const HpVal& other_hp_val, const ModelOptions& other_opts) {
        return rejects([&] { gpflash::load_posterior_verified(file.path, train_data, other_hp_val, other_opts); });
    };
    HpVal other_weight_hp_val = hp_val_struct;
    other_weight_hp_val.hp_kern_weight_vec(0) *= 2.0;
    bool pass = refuses(other_weight_hp_val, model_opts);

    // The same numbers of hyperparameters in every structure below.
    ModelOptions other_inputs_opts = model_opts;
    other_inputs_opts.kernel_spec = KernelSpec(KernelId::Matern52, {1, 2})
            + KernelSpec(KernelId::SqExp, {2}) * KernelSpec(KernelId::Periodic, {0});
    pass &= refuses(hp_val_struct, other_inputs_opts);
    ModelOptions other_kernel_opts = model_opts;
    other_kernel_opts.kernel_spec = KernelSpec(KernelId::Matern32, {0, 1})
            + KernelSpec(KernelId::SqExp, {2}) * KernelSpec(KernelId::Periodic, {0});
    pass &= refuses(hp_val_struct, other_kernel_opts);

    pass &= rejects([&] { cache::load_precompute(file.path, KernelId::SqExp); });
    pass &= cache::peek_kernel_spec(file.path) == model_opts.kernel_spec;

    // Scaled points of another length than the terms give, whose rows a load would otherwise read past the end.
    cache::PosteriorContents post_contents = gpflash::detail::build_posterior_precompute(
            *gpflash::kernel::make_model_kernel(model_opts.kernel_spec, kKernSumNdim),
            train_data,
            hp_val_struct,
            model_opts,
            {});
    gpflash::detail::PosteriorPrecompute& post_precompute = post_contents.post_precompute;
    const auto rejects_shapes = [&] {
        return rejects([&] {
            cache::detail::check_loaded_array_shapes(
                    *gpflash::kernel::make_model_kernel(model_opts.kernel_spec, kKernSumNdim),
                    post_precompute,
                    post_precompute.kern_mat_row_layout.n_train,
                    post_precompute.n_feature,
                    cache::SymmetryKind::None,
                    "test_refusals");
        });
    };
    pass &= !rejects_shapes();
    post_precompute.Ydot_nfeature_ntrain_mat.shed_row(0);
    --post_precompute.n_feature;
    pass &= rejects_shapes();
    return report("refusals", pass);
}

// One kernel that names every input is that kernel, so either way of writing it reads the other's file.
bool test_one_kernel_on_named_inputs() {
    const DerCase der_case = {"values", 0, 0};
    const TrainingData train_data = make_kernel_sum_train_data(der_case, kSig2FVal);
    HpVal hp_val_struct;
    hp_val_struct.hp_gamma_vec = {0.6, 0.9, 0.8};
    hp_val_struct.hp_sig2_k = 1.3;
    ModelOptions kernel_opts;
    kernel_opts.kernel_spec = KernelId::Matern52;
    ModelOptions term_opts;
    term_opts.kernel_spec = KernelSpec(KernelId::Matern52, {0, 1, 2});

    const CacheFile file("test_kernel_sum_one_kernel.h5");
    const GpPosterior posterior = gpflash::make_posterior(train_data, hp_val_struct, term_opts);
    posterior.save_precompute(file.path);
    const GpPosterior loaded_posterior =
            gpflash::load_posterior_verified(file.path, train_data, hp_val_struct, kernel_opts);
    const bool pass = is_same_prediction(posterior, loaded_posterior, /*has_variance=*/true)
            && cache::peek_kernel_spec(file.path) == KernelId::Matern52;
    return report("one_kernel_on_named_inputs", pass);
}

// The stored list gives back every structure, and a damaged one is refused rather than read past its end.
bool test_encoding() {
    using cache::detail::to_kern_term_code_vec;
    bool pass = true;
    for (const gpflash_test::KernelSumCase& sum_case : gpflash_test::make_kernel_sum_cases()) {
        const arma::u64_vec code_vec = to_kern_term_code_vec(sum_case.kernel_spec);
        const KernelSpec kernel_spec = cache::detail::to_kernel_spec(code_vec, "test_encoding");
        pass &= arma::all(to_kern_term_code_vec(kernel_spec) == code_vec);
        pass &= gpflash::kernel::to_kernel_name(kernel_spec) == sum_case.label;
        pass &= kernel_spec == sum_case.kernel_spec && kernel_spec != kernel_spec + KernelId::RatQuad;
        pass &= kernel_spec != KernelId::SqExp;  // the kernel whose id a file stores for a sum
    }

    const arma::u64_vec code_vec = to_kern_term_code_vec(KernelSpec(KernelId::SqExp, {0, 2}));
    const auto refuses = [](const arma::u64_vec& damaged_code_vec) {
        return rejects([&] { cache::detail::to_kernel_spec(damaged_code_vec, "test_encoding"); });
    };
    pass &= refuses(code_vec.head(code_vec.n_elem - 1));
    arma::u64_vec long_code_vec = code_vec;
    long_code_vec(0) = arma::u64(1) << 40;  // a count beyond int
    pass &= refuses(long_code_vec);
    long_code_vec(0) = 1000000;  // a count beyond the list
    pass &= refuses(long_code_vec);
    pass &= refuses(arma::join_cols(code_vec, arma::u64_vec{0}));  // a term with no factors
    pass &= refuses({});
    return report("encoding", pass);
}

bool test_default_path() {
    const ModelCase model_case = gpflash_test::make_model_cases().front();
    const std::string path =
            cache::calc_default_cache_path(make_model_opts(model_case).kernel_spec, make_train_data(model_case), "out");
    return report("default_path", path == "out/gpflash_kernel_sum_ntrain9_ndim3.h5", path.c_str());
}

}  // namespace

int main() {
    std::printf("== GpFlash cache of kernel sums ==\n\n");
    bool all_pass = true;
    for (const ModelCase& model_case : gpflash_test::make_model_cases()) all_pass &= test_round_trip(model_case);
    all_pass &= test_refusals();
    all_pass &= test_one_kernel_on_named_inputs();
    all_pass &= test_encoding();
    all_pass &= test_default_path();

    std::printf("\n%s\n", all_pass ? "ALL PASS" : "SOME FAILED");
    return all_pass ? 0 : 1;
}

#else

int main() {
    std::printf("kernel_sum_cache: built without HDF5 -- SKIPPED\n");
    return 0;
}

#endif  // GPFLASH_HAVE_POSTERIOR_CACHE
