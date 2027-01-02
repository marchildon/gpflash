// Times training and posterior evaluations. Usage, with options in any order:
//
//   gpflash_benchmark [--once] [--large] [text ...]
//
// --once runs each case one time, to check that the program works. --large adds the cases with 4000 points or more.
// With text, only the cases whose name contains one of them run.
//
// Lines starting with # describe the build. Every other line is one case: its name, the fastest and the median time in
// microseconds, and a number from the result, which compare_benchmarks.py checks is the same in both of its files. Only
// the public interface is used, so the program builds against any version from 0.7.0 on.
#include <algorithm>
#include <armadillo>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "gpflash/Version.hpp"
#include "gpflash/core/Platform.hpp"
#include "gpflash/optimization/HpOptimizer.hpp"
#include "gpflash/training/EvalMll.hpp"

using gpflash::kernel::KernelId;

namespace {

// A case repeats until it has run for kTimeBudgetS, up to kMaxRepeat times. A slow one goes on to kMinRepeat times, or
// until kSlowTimeBudgetS.
constexpr double kTimeBudgetS = 0.4;
constexpr double kSlowTimeBudgetS = 3.0;
constexpr std::size_t kMinRepeat = 5;
constexpr std::size_t kMaxRepeat = 20000;
constexpr int kLargeNTrain = 4000;

struct BenchmarkArgs {
    bool runs_once = false;
    bool runs_large = false;
    std::vector<std::string> name_filters;
};

struct KernelName {
    KernelId kernel_id;
    const char* name;
};

const KernelName kSqExp = {KernelId::SqExp, "sq_exp"};
const KernelName kMatern32 = {KernelId::Matern32, "matern_3_2"};
const KernelName kMatern52 = {KernelId::Matern52, "matern_5_2"};
const KernelName kRatQuad = {KernelId::RatQuad, "rat_quad"};
const KernelName kPeriodic = {KernelId::Periodic, "periodic"};

struct Problem {
    gpflash::TrainingData train_data;
    gpflash::HpVal hp_val;
    gpflash::ModelOptions model_opts;
    std::string name;  // kernel, sizes, and whether it is gradient-enhanced
};

arma::mat make_uniform_points(const int n_dim, const int n_point, const unsigned seed) {
    std::mt19937_64 rng(seed);
    arma::mat X_mat(static_cast<arma::uword>(n_dim), static_cast<arma::uword>(n_point));
    // Not std::uniform_real_distribution, whose draws differ between standard libraries.
    for (double& x_val : X_mat) x_val = std::ldexp(static_cast<double>(rng() >> 11), -53);
    return X_mat;
}

// Samples of sum_l sin(3 x_l + l) / (1 + l) over the unit cube, with its gradient where has_f_grad.
Problem make_problem(const KernelName& kernel_name, const int n_train, const int n_dim, const bool has_f_grad) {
    Problem problem;
    problem.name = std::string(kernel_name.name) + (has_f_grad ? "/grad_enh" : "") + "/n" + std::to_string(n_train)
            + "/d" + std::to_string(n_dim);
    problem.model_opts.kernel_spec = kernel_name.kernel_id;

    gpflash::TrainingData& train_data = problem.train_data;
    train_data.X_ndim_ntrain_mat = make_uniform_points(n_dim, n_train, 7);
    const arma::mat& X_mat = train_data.X_ndim_ntrain_mat;
    train_data.f_val_train_vec.zeros(X_mat.n_cols);
    arma::mat f_grad_mat(arma::size(X_mat));
    for (arma::uword i_train = 0; i_train < X_mat.n_cols; ++i_train)
        for (arma::uword i_dim = 0; i_dim < X_mat.n_rows; ++i_dim) {
            const double shift = static_cast<double>(i_dim);
            const double angle = 3.0 * X_mat(i_dim, i_train) + shift;
            train_data.f_val_train_vec(i_train) += std::sin(angle) / (1.0 + shift);
            f_grad_mat(i_dim, i_train) = 3.0 * std::cos(angle) / (1.0 + shift);
        }
    train_data.sig2_f_val = 1e-4;
    if (has_f_grad) {
        train_data.f_grad_train_nder_ntrainwder_mat = f_grad_mat;
        train_data.sig2_f_grad = 1e-3;
    }

    problem.hp_val.hp_sig2_k = 1.0;
    problem.hp_val.hp_gamma_vec.set_size(X_mat.n_rows);
    problem.hp_val.hp_gamma_vec.fill(2.0 / std::sqrt(static_cast<double>(n_dim)));
    const int n_hp_kern_extra = gpflash::kernel::kernel_by_id(kernel_name.kernel_id).n_hp_kern_extra(n_dim);
    if (n_hp_kern_extra > 0) {
        problem.hp_val.hp_kern_extra_vec.set_size(static_cast<arma::uword>(n_hp_kern_extra));
        problem.hp_val.hp_kern_extra_vec.fill(1.0);
    }
    return problem;
}

class Benchmark {
   public:
    explicit Benchmark(const BenchmarkArgs& args) : args_(args) {}

    bool is_wanted(const std::string& name) const {
        if (args_.name_filters.empty()) return true;
        return std::any_of(args_.name_filters.begin(), args_.name_filters.end(), [&name](const std::string& text) {
            return name.find(text) != std::string::npos;
        });
    }

    // Times run, which returns the number to print beside the times.
    template <typename Run>
    void time_case(const std::string& name, const Run& run) {
        if (!is_wanted(name)) return;
        std::vector<double> time_us_vec;
        double total_s = 0.0;
        double result_val = 0.0;
        const auto needs_repeat = [this, &time_us_vec, &total_s] {
            if (time_us_vec.empty()) return true;
            if (args_.runs_once || time_us_vec.size() >= kMaxRepeat) return false;
            return total_s < (time_us_vec.size() < kMinRepeat ? kSlowTimeBudgetS : kTimeBudgetS);
        };
        while (needs_repeat()) {
            const auto time_start = std::chrono::steady_clock::now();
            result_val = run();
            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - time_start;
            total_s += elapsed.count();
            time_us_vec.push_back(1e6 * elapsed.count());
        }
        std::sort(time_us_vec.begin(), time_us_vec.end());
        std::printf(
                "%-44s %12.2f %12.2f  %.10g\n",
                name.c_str(),
                time_us_vec.front(),
                time_us_vec[time_us_vec.size() / 2],
                result_val);
        std::fflush(stdout);
        ++n_case_;
    }

    int n_case() const { return n_case_; }

   private:
    BenchmarkArgs args_;
    int n_case_ = 0;
};

// The log marginal likelihood with its gradient, one step of a fit.
void time_mll(Benchmark& benchmark, const Problem& problem) {
    benchmark.time_case("mll/" + problem.name, [&problem] {
        return gpflash::eval_mll(problem.train_data, problem.hp_val, problem.model_opts, /*return_mll_grad=*/true).mll;
    });
}

void time_fit(Benchmark& benchmark, const Problem& problem) {
    gpflash::OptzOptions optz_opts;
    optz_opts.model_options = problem.model_opts;
    benchmark.time_case("fit/" + problem.name, [&problem, &optz_opts] {
        return gpflash::select_hp_with_max_mll(problem.train_data, optz_opts).mll();
    });
}

void time_posterior(Benchmark& benchmark, const Problem& problem) {
    const std::string prefix = "posterior/" + problem.name;
    const std::vector<std::string> case_names = {
            prefix + "/build",
            prefix + "/mean/1q",
            prefix + "/mean/1000q",
            prefix + "/mean+var/1q",
            prefix + "/mean+var/1000q",
            prefix + "/all_grads/1q",
            prefix + "/all_grads/1000q",
            prefix + "/joint/100q",
            prefix + "/mean/8q"};
    // The posterior itself takes a while to build, so not for cases that will not run.
    if (std::none_of(case_names.begin(), case_names.end(), [&benchmark](const std::string& name) {
            return benchmark.is_wanted(name);
        }))
        return;

    const auto build = [&problem] {
        return gpflash::make_posterior(problem.train_data, problem.hp_val, problem.model_opts);
    };
    const gpflash::GpPosterior posterior = build();
    const int n_dim = static_cast<int>(problem.train_data.X_ndim_ntrain_mat.n_rows);
    const arma::mat X_batch_mat = make_uniform_points(n_dim, 1000, 3);
    const arma::mat X_joint_mat = X_batch_mat.head_cols(100);
    const arma::mat X_small_batch_mat = X_batch_mat.head_cols(8);
    const arma::vec x_vec = X_batch_mat.col(0);

    benchmark.time_case(case_names[0], [&build, &x_vec] { return build().eval(x_vec).mean_post_vec(0); });
    for (std::size_t i_opts = 0; i_opts < 3; ++i_opts) {
        gpflash::PosteriorOptions post_opts;
        post_opts.return_var = i_opts >= 1;
        post_opts.return_mean_grad = post_opts.return_var_grad = i_opts == 2;
        benchmark.time_case(case_names[1 + 2 * i_opts], [&posterior, &x_vec, &post_opts] {
            return posterior.eval(x_vec, post_opts).mean_post_vec(0);
        });
        benchmark.time_case(case_names[2 + 2 * i_opts], [&posterior, &X_batch_mat, &post_opts] {
            return arma::accu(posterior.eval(X_batch_mat, post_opts).mean_post_vec);
        });
    }
    benchmark.time_case(case_names[7], [&posterior, &X_joint_mat] {
        return arma::accu(posterior.eval_joint_post(X_joint_mat).result().mean_ngrouppoint_ngroup_mat);
    });
    // Too little work for several threads, which a BLAS may start all the same.
    gpflash::PosteriorOptions mean_opts;
    mean_opts.return_var = false;
    benchmark.time_case(case_names[8], [&posterior, &X_small_batch_mat, &mean_opts] {
        return arma::accu(posterior.eval(X_small_batch_mat, mean_opts).mean_post_vec);
    });
}

void run_all(Benchmark& benchmark, const bool runs_large) {
    for (const int n_train : {50, 200, 500, 1000, 2000, 4000, 8000})
        if (n_train < kLargeNTrain || runs_large) time_mll(benchmark, make_problem(kMatern52, n_train, 5, false));
    for (const KernelName& kernel_name : {kSqExp, kMatern32, kRatQuad, kPeriodic})
        time_mll(benchmark, make_problem(kernel_name, 500, 5, false));
    // From 10 inputs on, hp_gamma's gradient is matrix products, which at 200 points are too small for several threads.
    time_mll(benchmark, make_problem(kMatern52, 200, 10, false));
    time_mll(benchmark, make_problem(kMatern52, 500, 50, false));
    for (const KernelName& kernel_name : {kSqExp, kMatern52, kRatQuad, kPeriodic})
        time_mll(benchmark, make_problem(kernel_name, 100, 5, true));

    time_fit(benchmark, make_problem(kMatern52, 100, 5, false));
    time_fit(benchmark, make_problem(kMatern52, 500, 5, false));
    time_fit(benchmark, make_problem(kMatern52, 50, 5, true));

    time_posterior(benchmark, make_problem(kMatern52, 100, 5, false));
    time_posterior(benchmark, make_problem(kMatern52, 200, 10, false));
    time_posterior(benchmark, make_problem(kMatern52, 500, 5, false));
    time_posterior(benchmark, make_problem(kMatern52, 2000, 5, false));
    if (runs_large) time_posterior(benchmark, make_problem(kMatern52, kLargeNTrain, 5, false));
    time_posterior(benchmark, make_problem(kMatern52, 100, 5, true));
}

void print_build() {
#if defined(__clang__)
    const char* compiler = "clang " __clang_version__;
#elif defined(__GNUC__)
    const char* compiler = "GCC " __VERSION__;
#elif defined(_MSC_VER)
    const char* compiler = "MSVC " GPFLASH_STR(_MSC_VER);
#else
    const char* compiler = "unknown compiler";
#endif
    std::printf(
            "# GpFlash %d.%d.%d, %s\n", GPFLASH_VERSION_MAJOR, GPFLASH_VERSION_MINOR, GPFLASH_VERSION_PATCH, compiler);
    std::printf(
            "# %d threads, %s\n",
            GPFLASH_OMP_MAX_THREADS(),
            GPFLASH_BLAS_SKINNY_GEMV_IS_SLOW ? "Accelerate's settings" : "settings for other BLAS");
    std::printf("# %-42s %12s %12s  %s\n", "case", "fastest_us", "median_us", "result");
}

}  // namespace

int main(int argc, char** argv) {
    BenchmarkArgs args;
    for (int i_arg = 1; i_arg < argc; ++i_arg) {
        if (std::strcmp(argv[i_arg], "--once") == 0)
            args.runs_once = true;
        else if (std::strcmp(argv[i_arg], "--large") == 0)
            args.runs_large = true;
        else if (argv[i_arg][0] == '-') {
            std::fprintf(stderr, "usage: %s [--once] [--large] [text ...]\n", argv[0]);
            return 2;
        } else
            args.name_filters.push_back(argv[i_arg]);
    }
    print_build();
    Benchmark benchmark(args);
    run_all(benchmark, args.runs_large);
    if (benchmark.n_case() == 0) {
        std::fprintf(stderr, "No case has a name containing the text given.\n");
        return 1;
    }
    return 0;
}
