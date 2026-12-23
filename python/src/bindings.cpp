/**
 * bindings.cpp -- the Python module gpflash._core: a thin binding of the C++ interface.
 *
 * Names and array shapes follow the C++ structs, so the C++ README describes this module too: X_ndim_ntrain_mat is
 * (n_dim, n_train), one point per column. The Python wrapper in gpflash/_gp.py takes the NumPy (n_points, n_dim)
 * layout instead.
 *
 * Array fields are converted on every get and set, so they are values, not views: assign a whole array to change
 * one. A query's points are read in place when they are already float64 and column-major, which the transpose of a
 * C-ordered (n_points, n_dim) array is. Every computation releases the GIL so other Python threads run meanwhile.
 * One reader-writer lock guards every posterior: queries, copies and saves share it, and conditioning in place holds it
 * alone, so no query sees a posterior mid-change. Cache saves and loads also run one at a time, on the C++ cache's
 * lock, since HDF5 is not built thread-safe.
 *
 * One process only: the module is built without GPFLASH_HAVE_MPI, so a fit runs on the calling process. MPI stays with
 * the C++ library.
 */
#include <pybind11/native_enum.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>     // std::copy
#include <atomic>        // std::atomic
#include <cmath>         // std::floor
#include <cstdint>       // std::int64_t
#include <mutex>         // std::unique_lock
#include <shared_mutex>  // std::shared_timed_mutex, std::shared_lock
#include <string>
#include <type_traits>  // std::decay_t

#if !defined(_WIN32)
#include <dlfcn.h>  // dlsym
#endif

#include "gpflash/Version.hpp"
#include "gpflash/core/Errors.hpp"
#include "gpflash/core/Platform.hpp"
#include "gpflash/kernels/KernelDispatch.hpp"
#include "gpflash/optimization/HpOptimizer.hpp"
#include "gpflash/optimization/MultistartReport.hpp"
#include "gpflash/posterior_build/PosteriorBuild.hpp"
#include "gpflash/posterior_cache/CacheInputHash.hpp"
#include "gpflash/posterior_cache/PosteriorCache.hpp"
#include "gpflash/posterior_eval/GpPosterior.hpp"
#include "gpflash/preconditioning/EtaResult.hpp"
#include "gpflash/training/EvalMllDispatch.hpp"

namespace py = pybind11;

namespace {

// ── Threads ──────────────────────────────────────────────────────────────────

// What set_num_threads set, for every computation; 0 for OpenMP's own count, which OMP_NUM_THREADS sets.
std::atomic<int> n_thread_set{0};

int get_n_thread() {
    const int n_thread = n_thread_set.load();
    return n_thread > 0 ? n_thread : GPFLASH_OMP_MAX_THREADS();
}

// Held while a computation runs: releases the GIL and applies set_num_threads. OpenMP keeps one count per calling
// thread, so it is set for each call, and restored after, as another library may share the runtime.
class ComputeScope {
   public:
    ComputeScope() {
#if defined(_OPENMP)
        const int n_thread = n_thread_set.load();
        if (n_thread == 0) return;
        n_thread_restore_ = omp_get_max_threads();
        omp_set_num_threads(n_thread);
#endif
    }
    ~ComputeScope() {
#if defined(_OPENMP)
        if (n_thread_restore_ > 0) omp_set_num_threads(n_thread_restore_);
#endif
    }
    ComputeScope(const ComputeScope&) = delete;
    ComputeScope& operator=(const ComputeScope&) = delete;

   private:
    py::gil_scoped_release release_gil_;
    int n_thread_restore_ = 0;  // 0: nothing to restore
};

// ── The build, for show_config ───────────────────────────────────────────────

std::string describe_compiler() {
#if defined(__clang__)
    return "clang " __clang_version__;
#elif defined(__GNUC__)
    return "GCC " __VERSION__;
#elif defined(_MSC_VER)
    return "MSVC " GPFLASH_STR(_MSC_VER);
#else
    return "unknown";
#endif
}

// What the BLAS loaded beside this module says of itself, for the two that say it through a function; else empty.
std::string describe_loaded_blas() {
#if !defined(_WIN32)
    using GetText = const char* (*)();
    for (const char* function_name : {"openblas_get_config", "bli_info_get_version_str"}) {
        // POSIX makes this cast from an object to a function pointer valid.
        const GetText get_text = reinterpret_cast<GetText>(dlsym(RTLD_DEFAULT, function_name));
        if (get_text == nullptr) continue;
        const std::string prefix = std::string(function_name) == "bli_info_get_version_str" ? "BLIS " : "";
        return prefix + get_text();
    }
#endif
    return "";
}

// The vector instructions the kernel loops use: chosen when the module loads where GPFLASH_SIMD_CLONES builds several
// versions, else fixed by the compiler's target.
std::string describe_simd() {
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12 && defined(__x86_64__) && defined(__GLIBC__) \
        && !defined(GPFLASH_NO_SIMD_CLONES)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("x86-64-v4")) return "AVX-512, chosen at load";
    if (__builtin_cpu_supports("x86-64-v3")) return "AVX2, chosen at load";
    return "SSE2, chosen at load";
#elif defined(__AVX512F__)
    return "AVX-512, fixed";
#elif defined(__AVX2__)
    return "AVX2, fixed";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "NEON, fixed";
#else
    return "SSE2, fixed";
#endif
}

py::dict make_build_info() {
    py::dict build_info;
    build_info["compiler"] = describe_compiler();
    build_info["simd"] = describe_simd();
    build_info["blas_vendor"] = GPFLASH_PYTHON_BLA_VENDOR;
    build_info["blas_loaded"] = describe_loaded_blas();
    build_info["limits_threads"] = GPFLASH_LIMIT_THREADS != 0;
    return build_info;
}

using F64ArrayC = py::array_t<double, py::array::c_style | py::array::forcecast>;
using F64ArrayF = py::array_t<double, py::array::f_style | py::array::forcecast>;

// ── NumPy to Armadillo ───────────────────────────────────────────────────────

// obj as an array of Array's dtype and layout (a copy when it is not one already), with n_dim dimensions.
template <class Array>
Array ensure_array(const py::handle& obj, const int n_dim, const char* field_name) {
    // A cast would drop a complex array's imaginary part without an error, so it is refused first. An array passes
    // through ensure uncopied, and a list is converted once, here.
    const py::array raw_arr = py::array::ensure(obj);
    if (raw_arr && raw_arr.dtype().kind() == 'c')
        throw py::type_error(
                std::string(field_name) + " must be real; got complex values, whose imaginary part a cast would drop.");
    const Array arr = raw_arr ? Array::ensure(raw_arr) : Array::ensure(obj);
    if (!arr) throw py::type_error(std::string(field_name) + " must be convertible to a numeric array.");
    if (arr.ndim() != n_dim)
        throw py::value_error(
                std::string(field_name) + " must be " + std::to_string(n_dim) + "-D; got " + std::to_string(arr.ndim())
                + " dimensions.");
    return arr;
}

// Non-owning views of an array ensure_array returned, read in place: no copy when obj was already float64 and
// column-major, which the transpose of a C-ordered array is. The array must outlive the view.
arma::vec vec_view(const F64ArrayF& arr) {
    return arma::vec(
            const_cast<double*>(arr.data()),
            static_cast<arma::uword>(arr.size()),
            /*copy_aux_mem=*/false,
            /*strict=*/true);
}

arma::mat mat_view(const F64ArrayF& arr) {
    return arma::mat(
            const_cast<double*>(arr.data()),
            static_cast<arma::uword>(arr.shape(0)),
            static_cast<arma::uword>(arr.shape(1)),
            /*copy_aux_mem=*/false,
            /*strict=*/true);
}

arma::cube cube_view(const F64ArrayF& arr) {
    return arma::cube(
            const_cast<double*>(arr.data()),
            static_cast<arma::uword>(arr.shape(0)),
            static_cast<arma::uword>(arr.shape(1)),
            static_cast<arma::uword>(arr.shape(2)),
            /*copy_aux_mem=*/false,
            /*strict=*/true);
}

// from_numpy<T>: obj copied into an Armadillo T, one specialization per field type the structs hold.
template <class T>
T from_numpy(const py::handle& obj, const char* field_name);

template <>
arma::vec from_numpy(const py::handle& obj, const char* field_name) {
    const F64ArrayC arr = ensure_array<F64ArrayC>(obj, 1, field_name);
    return arma::vec(arr.data(), static_cast<arma::uword>(arr.size()));
}

template <>
arma::mat from_numpy(const py::handle& obj, const char* field_name) {
    const F64ArrayF arr = ensure_array<F64ArrayF>(obj, 2, field_name);
    return arma::mat(arr.data(), static_cast<arma::uword>(arr.shape(0)), static_cast<arma::uword>(arr.shape(1)));
}

template <>
arma::cube from_numpy(const py::handle& obj, const char* field_name) {
    const F64ArrayF arr = ensure_array<F64ArrayF>(obj, 3, field_name);
    return arma::cube(
            arr.data(),
            static_cast<arma::uword>(arr.shape(0)),
            static_cast<arma::uword>(arr.shape(1)),
            static_cast<arma::uword>(arr.shape(2)));
}

template <>
arma::uvec from_numpy(const py::handle& obj, const char* field_name) {
    // Read as doubles, so a fractional entry is refused rather than truncated.
    const F64ArrayC arr = ensure_array<F64ArrayC>(obj, 1, field_name);
    arma::uvec uvec(static_cast<arma::uword>(arr.size()));
    for (py::ssize_t i_elem = 0; i_elem < arr.size(); ++i_elem) {
        const double val = arr.data()[i_elem];
        if (!(val >= 0.0) || val != std::floor(val) || val > 9.0e15)
            throw py::value_error(std::string(field_name) + " entries must be integers >= 0.");
        uvec(static_cast<arma::uword>(i_elem)) = static_cast<arma::uword>(val);
    }
    return uvec;
}

// ── Armadillo to NumPy, always a copy the caller owns ────────────────────────

py::array_t<double> to_numpy(const arma::vec& vec) {
    py::array_t<double> arr(static_cast<py::ssize_t>(vec.n_elem));
    std::copy(vec.begin(), vec.end(), arr.mutable_data());
    return arr;
}

// Column-major, matching Armadillo, so the copy is one contiguous pass.
py::array_t<double> to_numpy(const arma::mat& mat) {
    const auto n_row = static_cast<py::ssize_t>(mat.n_rows);
    const auto elem_size = static_cast<py::ssize_t>(sizeof(double));
    py::array_t<double> arr({n_row, static_cast<py::ssize_t>(mat.n_cols)}, {elem_size, elem_size * n_row});
    std::copy(mat.begin(), mat.end(), arr.mutable_data());
    return arr;
}

// Column-major too, (n_rows, n_cols, n_slices) with the slice index last.
py::array_t<double> to_numpy(const arma::cube& cube) {
    const auto n_row = static_cast<py::ssize_t>(cube.n_rows);
    const auto n_col = static_cast<py::ssize_t>(cube.n_cols);
    const auto elem_size = static_cast<py::ssize_t>(sizeof(double));
    py::array_t<double> arr(
            {n_row, n_col, static_cast<py::ssize_t>(cube.n_slices)},
            {elem_size, elem_size * n_row, elem_size * n_row * n_col});
    std::copy(cube.begin(), cube.end(), arr.mutable_data());
    return arr;
}

py::array_t<std::int64_t> to_numpy(const arma::uvec& uvec) {
    py::array_t<std::int64_t> arr(static_cast<py::ssize_t>(uvec.n_elem));
    std::copy(uvec.begin(), uvec.end(), arr.mutable_data());
    return arr;
}

// ── Array-valued struct fields as properties ─────────────────────────────────

template <class Struct, class Field>
void def_array_rw(py::class_<Struct>& cls, const char* name, Field Struct::*member, const char* doc) {
    cls.def_property(
            name,
            [member](const Struct& obj) { return to_numpy(obj.*member); },
            [member, name](Struct& obj, const py::handle& val) { obj.*member = from_numpy<Field>(val, name); },
            doc);
}

template <class Struct, class Field>
void def_array_ro(py::class_<Struct>& cls, const char* name, Field Struct::*member, const char* doc) {
    cls.def_property_readonly(
            name, [member](const Struct& obj) { return to_numpy(obj.*member); }, doc);
}

// copy.copy and copy.deepcopy through the C++ copy constructor, so an object holding one can be copied (GPyTorch's
// get_fantasy_model deep-copies the whole model). Every field is a value, so both copies are the same.
template <class Struct>
void def_copy_protocol(py::class_<Struct>& cls) {
    cls.def("__copy__", [](const Struct& obj) { return Struct(obj); });
    cls.def(
            "__deepcopy__", [](const Struct& obj, const py::dict&) { return Struct(obj); }, py::arg("memo"));
}

// ── The posterior lock ───────────────────────────────────────────────────────

// One lock for every GpPosterior and the JointPosteriorEval objects that read one: shared by readers, exclusive for
// conditioning in place. C++14, so the timed variant. Deadlock rule: release the GIL, then lock, so the lock drops
// before the GIL is retaken; no holder ever waits for the GIL. A writer holds posterior_writer_priority_mutex while it
// waits, and a reader takes and releases it first, so new readers queue behind a waiting writer rather than starve
// it, whichever side the platform's lock favours.
std::shared_timed_mutex posterior_mutex;
std::mutex posterior_writer_priority_mutex;
using PosteriorReadLock = std::shared_lock<std::shared_timed_mutex>;

// A read-only member of a bound struct type, returned as a copy. def_readonly returns a reference into the parent,
// through which setting a field of the member would edit the parent read-only or not.
template <class Parent, class Member>
auto copy_getter(Member Parent::*member) {
    return [member](const Parent& parent) { return Member(parent.*member); };
}

// f() without the GIL, under the shared lock.
template <class F>
auto with_posterior_read(F&& f) -> decltype(f()) {
    const ComputeScope compute_scope;
    { const std::lock_guard<std::mutex> wait_for_writer(posterior_writer_priority_mutex); }
    const PosteriorReadLock read_lock(posterior_mutex);  // destroyed first, before the GIL returns
    return f();
}

// A getter: the value is copied under the lock without the GIL, and converted to Python after both are back, so no
// Python code (a garbage collector's finalizer) runs while the lock is held.
template <class Ret>
auto locked_getter(Ret (gpflash::GpPosterior::*getter)() const) {
    return [getter](const gpflash::GpPosterior& post) {
        return with_posterior_read([&]() -> std::decay_t<Ret> { return (post.*getter)(); });
    };
}

// The same for an array getter.
auto locked_array_getter(const arma::vec& (gpflash::GpPosterior::*getter)() const) {
    return [getter](const gpflash::GpPosterior& post) {
        const arma::vec value_vec = with_posterior_read([&]() -> arma::vec { return (post.*getter)(); });
        return to_numpy(value_vec);
    };
}

// ── Posterior queries ────────────────────────────────────────────────────────

// A 2-D array is (n_dim, n_post), one point per column; a 1-D one is a single point. Read in place when already
// float64 and column-major, so a C-ordered (n_post, n_dim) array's transpose costs no copy.
gpflash::PosteriorResult eval_posterior(
        const gpflash::GpPosterior& posterior, const py::handle& x_obj, const gpflash::PosteriorOptions& post_opts) {
    const F64ArrayF arr = F64ArrayF::ensure(x_obj);
    if (!arr) throw py::type_error("The query points must be convertible to a float64 array.");
    if (arr.ndim() == 1) {
        const arma::vec x_post_vec(const_cast<double*>(arr.data()), static_cast<arma::uword>(arr.size()), false, true);
        return with_posterior_read([&] { return posterior.eval(x_post_vec, post_opts); });
    }
    if (arr.ndim() == 2) {
        const arma::mat X_ndim_npost_mat(
                const_cast<double*>(arr.data()),
                static_cast<arma::uword>(arr.shape(0)),
                static_cast<arma::uword>(arr.shape(1)),
                false,
                true);
        return with_posterior_read([&] { return posterior.eval(X_ndim_npost_mat, post_opts); });
    }
    throw py::value_error(
            "The query points must be 1-D (one point) or 2-D (n_dim, n_post); got " + std::to_string(arr.ndim())
            + " dimensions.");
}

// The points as views of the ensured arrays, read in place when already float64 and column-major: (n_dim, n_post)
// for one group or (n_dim, n_joint, n_group), and the shared points, one set every group reads, (n_dim, n_shared),
// sets each read by n_group / n_set consecutive groups, (n_dim, n_shared, n_set), or None. The evaluation copies what
// it keeps.
gpflash::JointPosteriorEval eval_joint_posterior(
        const gpflash::GpPosterior& posterior,
        const py::handle& x_obj,
        const gpflash::JointPosteriorOptions& joint_post_opts,
        const py::object& x_shared_obj) {
    const F64ArrayF arr = F64ArrayF::ensure(x_obj);
    if (!arr) throw py::type_error("X_ndim_njoint_ngroup_cube must be convertible to a numeric array.");
    if (arr.ndim() != 2 && arr.ndim() != 3)
        throw py::value_error(
                "X_ndim_njoint_ngroup_cube must be 2-D, (n_dim, n_post) for one group, or 3-D, (n_dim, n_joint, "
                "n_group); got "
                + std::to_string(arr.ndim()) + " dimensions.");

    const arma::cube X_ndim_njoint_ngroup_cube(
            const_cast<double*>(arr.data()),
            static_cast<arma::uword>(arr.shape(0)),
            static_cast<arma::uword>(arr.shape(1)),
            arr.ndim() == 3 ? static_cast<arma::uword>(arr.shape(2)) : 1,
            /*copy_aux_mem=*/false,
            /*strict=*/true);

    if (x_shared_obj.is_none()) {
        const arma::mat X_shared_ndim_nshared_mat(X_ndim_njoint_ngroup_cube.n_rows, 0);
        return with_posterior_read([&] {
            return posterior.eval_joint_post(X_shared_ndim_nshared_mat, X_ndim_njoint_ngroup_cube, joint_post_opts);
        });
    }
    // The shared points, converted once, nested lists included: a 3-D array is sets of them, a 2-D one a single set.
    const F64ArrayF shared_arr = F64ArrayF::ensure(x_shared_obj);
    if (!shared_arr)
        throw py::type_error(
                "X_shared_ndim_nshared_mat, or the sets X_shared_ndim_nshared_nset_cube, must be convertible to a "
                "numeric array.");
    if (shared_arr.ndim() != 2 && shared_arr.ndim() != 3)
        throw py::value_error(
                "X_shared_ndim_nshared_mat must be 2-D (n_dim, n_shared), or X_shared_ndim_nshared_nset_cube 3-D "
                "(n_dim, n_shared, n_set); got "
                + std::to_string(shared_arr.ndim()) + " dimensions.");
    if (shared_arr.ndim() == 3) {
        const arma::cube X_shared_ndim_nshared_nset_cube = cube_view(shared_arr);
        return with_posterior_read([&] {
            return posterior.eval_joint_post(
                    X_shared_ndim_nshared_nset_cube, X_ndim_njoint_ngroup_cube, joint_post_opts);
        });
    }
    const arma::mat X_shared_ndim_nshared_mat = mat_view(shared_arr);
    return with_posterior_read([&] {
        return posterior.eval_joint_post(X_shared_ndim_nshared_mat, X_ndim_njoint_ngroup_cube, joint_post_opts);
    });
}

// The gradient entry points read their derivative arrays in place too; the C++ copies nothing of them.

// calc_d_obj_d_x_post for NumPy arrays.
gpflash::JointPosteriorGrad calc_joint_post_d_obj_d_x_post(
        const gpflash::JointPosteriorEval& joint_post_eval,
        const py::handle& d_obj_d_mean_obj,
        const py::handle& d_obj_d_cov_obj) {
    const F64ArrayF d_obj_d_mean_arr =
            ensure_array<F64ArrayF>(d_obj_d_mean_obj, 2, "d_obj_d_mean_ngrouppoint_ngroup_mat");
    const F64ArrayF d_obj_d_cov_arr =
            ensure_array<F64ArrayF>(d_obj_d_cov_obj, 3, "d_obj_d_cov_ngrouppoint_ngrouppoint_ngroup_cube");
    const arma::mat d_obj_d_mean_ngrouppoint_ngroup_mat = mat_view(d_obj_d_mean_arr);
    const arma::cube d_obj_d_cov_ngrouppoint_ngrouppoint_ngroup_cube = cube_view(d_obj_d_cov_arr);

    return with_posterior_read([&] {
        return joint_post_eval.calc_d_obj_d_x_post(
                d_obj_d_mean_ngrouppoint_ngroup_mat, d_obj_d_cov_ngrouppoint_ngrouppoint_ngroup_cube);
    });
}

// calc_d_obj_d_x_post_blocks for NumPy arrays.
gpflash::JointPosteriorGrad calc_joint_post_d_obj_d_x_post_blocks(
        const gpflash::JointPosteriorEval& joint_post_eval,
        const py::handle& d_obj_d_mean_obj,
        const py::handle& d_obj_d_cov_shared_obj,
        const py::handle& d_obj_d_cov_shared_joint_obj,
        const py::handle& d_obj_d_cov_joint_obj,
        const py::handle& d_obj_d_cov_eta_obj) {
    const F64ArrayF d_obj_d_mean_arr =
            ensure_array<F64ArrayF>(d_obj_d_mean_obj, 2, "d_obj_d_mean_ngrouppoint_ngroup_mat");
    const F64ArrayF d_obj_d_cov_shared_arr =
            ensure_array<F64ArrayF>(d_obj_d_cov_shared_obj, 2, "d_obj_d_cov_shared_nshared_nshared_mat");
    const F64ArrayF d_obj_d_cov_shared_joint_arr = ensure_array<F64ArrayF>(
            d_obj_d_cov_shared_joint_obj, 3, "d_obj_d_cov_shared_joint_nshared_njoint_ngroup_cube");
    const F64ArrayF d_obj_d_cov_joint_arr =
            ensure_array<F64ArrayF>(d_obj_d_cov_joint_obj, 3, "d_obj_d_cov_joint_njoint_njoint_ngroup_cube");
    const F64ArrayF d_obj_d_cov_eta_arr = ensure_array<F64ArrayF>(d_obj_d_cov_eta_obj, 1, "d_obj_d_cov_eta_vec");
    const arma::mat d_obj_d_mean_ngrouppoint_ngroup_mat = mat_view(d_obj_d_mean_arr);
    const arma::mat d_obj_d_cov_shared_nshared_nshared_mat = mat_view(d_obj_d_cov_shared_arr);
    const arma::cube d_obj_d_cov_shared_joint_nshared_njoint_ngroup_cube = cube_view(d_obj_d_cov_shared_joint_arr);
    const arma::cube d_obj_d_cov_joint_njoint_njoint_ngroup_cube = cube_view(d_obj_d_cov_joint_arr);
    const arma::vec d_obj_d_cov_eta_vec = vec_view(d_obj_d_cov_eta_arr);

    return with_posterior_read([&] {
        return joint_post_eval.calc_d_obj_d_x_post_blocks(
                d_obj_d_mean_ngrouppoint_ngroup_mat,
                d_obj_d_cov_shared_nshared_nshared_mat,
                d_obj_d_cov_shared_joint_nshared_njoint_ngroup_cube,
                d_obj_d_cov_joint_njoint_njoint_ngroup_cube,
                d_obj_d_cov_eta_vec);
    });
}

// ── The noise fields in a repr: the one variance, or that a vector gives them ────────────────────────────────────────

std::string to_f_val_noise_repr(const double sig2_f_val, const arma::vec& sig2_f_val_vec) {
    if (!sig2_f_val_vec.is_empty()) return "sig2_f_val_vec=(n_train)";
    return py::cast<std::string>(py::str("sig2_f_val={}").format(sig2_f_val));
}

std::string to_f_grad_noise_repr(const double sig2_f_grad, const arma::vec& sig2_f_grad_vec) {
    if (!sig2_f_grad_vec.is_empty()) return "sig2_f_grad_vec=(n_dim_w_der)";
    return py::cast<std::string>(py::str("sig2_f_grad={}").format(sig2_f_grad));
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() =
            "GpFlash C++ bindings. Names and shapes follow the C++ interface;\n"
            "see the gpflash package for the NumPy-style GaussianProcess wrapper.";

    // ── Version and constants ────────────────────────────────────────────────
    m.attr("__version__") = gpflash::version_string();
    m.attr("COND_MAX_DEFAULT") = gpflash::COND_MAX_DEFAULT;
    m.attr("COND_MAX_LIMIT") = gpflash::COND_MAX_LIMIT;
    m.attr("COND_MAX_MIN") = gpflash::COND_MAX_MIN;
    m.attr("MEAN_MODEL_DEGREE_MAX") = static_cast<int>(gpflash::MEAN_MODEL_DEGREE_MAX);

    // ── Exceptions ───────────────────────────────────────────────────────────
    // Subclasses of the matching built-ins, so `except ValueError` also catches an invalid input.
    // The derived one second: pybind11 tries the latest registered first.
    const auto invalid_input_error =
            py::register_exception<gpflash::ErrorInvalidInput>(m, "InvalidInputError", PyExc_ValueError);
    py::register_exception<gpflash::ErrorFileAccess>(m, "FileAccessError", invalid_input_error);
    py::register_exception<gpflash::ErrorNumericalFailure>(m, "NumericalFailureError", PyExc_ArithmeticError);
    py::register_exception<gpflash::ErrorNotImplemented>(m, "NotImplementedFeatureError", PyExc_NotImplementedError);

    // ── Enums ────────────────────────────────────────────────────────────────
    // Native enums: each is an enum.Enum subclass, so KernelId["SqExp"] and match statements work.
    py::native_enum<gpflash::kernel::KernelId>(m, "KernelId", "enum.Enum", "Which kernel a model uses.")
            .value("SqExp", gpflash::kernel::KernelId::SqExp)
            .value("Matern52", gpflash::kernel::KernelId::Matern52)
            .value("Matern32", gpflash::kernel::KernelId::Matern32)
            .value("RatQuad", gpflash::kernel::KernelId::RatQuad)
            .value("Periodic", gpflash::kernel::KernelId::Periodic)
            .value("Linear", gpflash::kernel::KernelId::Linear)
            .value("Quadratic", gpflash::kernel::KernelId::Quadratic)
            .finalize();

    py::native_enum<gpflash::EigMaxUbMethod>(
            m, "EigMaxUbMethod", "enum.Enum", "The bound on lambda_max a nugget is sized from.")
            .value("Gershgorin", gpflash::EigMaxUbMethod::Gershgorin)
            .value("Trace", gpflash::EigMaxUbMethod::Trace)
            .finalize();

    py::native_enum<gpflash::NumericalOptzAlgorithm>(
            m, "NumericalOptzAlgorithm", "enum.Enum", "The algorithm each local solve uses.")
            .value("Sqp", gpflash::NumericalOptzAlgorithm::Sqp)
            .value("Ccsaq", gpflash::NumericalOptzAlgorithm::Ccsaq)
            .finalize();

    // None is a Python keyword, so that value is None_, as SymmetryKind's is.
    py::native_enum<gpflash::HpPriorKind>(m, "HpPriorKind", "enum.Enum", "The distribution of a prior.")
            .value("None_", gpflash::HpPriorKind::None)
            .value("LogNormal", gpflash::HpPriorKind::LogNormal)
            .value("Gamma", gpflash::HpPriorKind::Gamma)
            .value("HalfCauchy", gpflash::HpPriorKind::HalfCauchy)
            .value("Normal", gpflash::HpPriorKind::Normal)
            .finalize();

    py::native_enum<gpflash::XSpreadMethod>(
            m,
            "XSpreadMethod",
            "enum.Enum",
            "The spread of each input dimension the fit searches hp_gamma relative to.")
            .value("None_", gpflash::XSpreadMethod::None)
            .value("StdDev", gpflash::XSpreadMethod::StdDev)
            .value("PercentileRange", gpflash::XSpreadMethod::PercentileRange)
            .value("Mad", gpflash::XSpreadMethod::Mad)
            .finalize();

    // ── Threads and the build ────────────────────────────────────────────────
    m.def(
            "set_num_threads",
            [](const py::object& n_thread_obj) {
                if (n_thread_obj.is_none()) {
                    n_thread_set.store(0);
                    return;
                }
                const int n_thread = n_thread_obj.cast<int>();
                if (n_thread < 1)
                    throw gpflash::ErrorInvalidInput(
                            "gpflash.set_num_threads: n_thread must be at least 1, or None; got "
                            + std::to_string(n_thread) + ".");
                n_thread_set.store(n_thread);
            },
            py::arg("n_thread").none(true),
            "Set the most threads each computation uses, from any Python thread, in place of OMP_NUM_THREADS; None "
            "goes back to it. Small models and batches may use fewer. A BLAS that keeps its own thread count, as "
            "Accelerate does, is not affected.");
    m.def("get_num_threads", &get_n_thread, "The most threads a computation started from this Python thread uses.");
    m.def("_make_build_info", &make_build_info, "How the module was built and what it loaded, for show_config.");

    // ── Kernels ──────────────────────────────────────────────────────────────
    m.def("kernel_name",
          &gpflash::kernel::to_kernel_name,
          py::arg("kernel_id"),
          "The kernel's name, e.g. 'matern_5_2'; the inverse of parse_kernel_id.");
    m.def("parse_kernel_id",
          &gpflash::kernel::parse_kernel_id,
          py::arg("kernel_name"),
          "The KernelId for a name such as 'sq_exp'; raises InvalidInputError for an unknown one.");
    m.def(
            "n_hp_kern_extra",
            [](const gpflash::kernel::KernelId kernel_id, const int n_dim) {
                return gpflash::kernel::kernel_by_id(kernel_id).n_hp_kern_extra(n_dim);
            },
            py::arg("kernel_id"),
            py::arg("n_dim"),
            "How many entries HpVal.hp_kern_extra_vec holds for this kernel in n_dim dimensions.");

    // ── Inputs ───────────────────────────────────────────────────────────────
    py::class_<gpflash::TrainingData> training_data(m, "TrainingData", "What was measured. Fixed for a fit.");
    training_data.def(py::init<>());
    training_data.def(py::init<const gpflash::TrainingData&>(), "A copy.");
    def_array_rw(
            training_data,
            "X_ndim_ntrain_mat",
            &gpflash::TrainingData::X_ndim_ntrain_mat,
            "(n_dim, n_train) training points, one per column.");
    def_array_rw(
            training_data,
            "f_val_train_vec",
            &gpflash::TrainingData::f_val_train_vec,
            "(n_train) values of the target function at those points.");
    training_data.def_readwrite(
            "sig2_f_val",
            &gpflash::TrainingData::sig2_f_val,
            "Noise variance on the values: 0 noise-free, > 0 known and fixed, < 0 estimated by the fit.");
    def_array_rw(
            training_data,
            "sig2_f_val_vec",
            &gpflash::TrainingData::sig2_f_val_vec,
            "(n_train) known noise variances, one per evaluation, each >= 0, in place of sig2_f_val, which must then "
            "be 0. Empty by default.");
    def_array_rw(
            training_data,
            "f_grad_train_ndimwder_ntrainwder_mat",
            &gpflash::TrainingData::f_grad_train_ndimwder_ntrainwder_mat,
            "(n_dim_w_der, n_train_w_der) gradients of the target function, one point per column: (n_dim, n_train) "
            "unless a count is set. Empty for a gradient-free model.");
    training_data.def_readwrite(
            "n_train_w_der",
            &gpflash::TrainingData::n_train_w_der,
            "The derivatives are at the first n_train_w_der points; 0, the default, for all.");
    training_data.def_readwrite(
            "n_dim_w_der",
            &gpflash::TrainingData::n_dim_w_der,
            "The derivatives are in the first n_dim_w_der inputs; 0, the default, for all.");
    training_data.def_readwrite(
            "sig2_f_grad",
            &gpflash::TrainingData::sig2_f_grad,
            "Noise variance on the gradient data, by sig2_f_val's sign rule. Must be 0 without gradient data.");
    def_array_rw(
            training_data,
            "sig2_f_grad_vec",
            &gpflash::TrainingData::sig2_f_grad_vec,
            "(n_dim_w_der) known noise variances, one per input with derivatives, each >= 0, in place of sig2_f_grad, "
            "which must then be 0. Empty by default.");
    training_data.def("__repr__", [](const gpflash::TrainingData& data) {
        std::string f_grad_str;
        if (gpflash::has_f_grad_train(data)) {
            if (data.n_train_w_der > 0) f_grad_str += ", n_train_w_der=" + std::to_string(data.n_train_w_der);
            if (data.n_dim_w_der > 0) f_grad_str += ", n_dim_w_der=" + std::to_string(data.n_dim_w_der);
            f_grad_str += ", " + to_f_grad_noise_repr(data.sig2_f_grad, data.sig2_f_grad_vec);
        }
        return py::str("TrainingData(n_dim={}, n_train={}, {}{})")
                .format(data.X_ndim_ntrain_mat.n_rows,
                        data.X_ndim_ntrain_mat.n_cols,
                        to_f_val_noise_repr(data.sig2_f_val, data.sig2_f_val_vec),
                        f_grad_str);
    });

    py::class_<gpflash::HpVal> hp_val(m, "HpVal", "The hyperparameters.");
    hp_val.def(py::init<>());
    hp_val.def(py::init<const gpflash::HpVal&>(), "A copy.");
    hp_val.def_readwrite("hp_sig2_k", &gpflash::HpVal::hp_sig2_k, "Signal variance; negative means unset.");
    hp_val.def_readwrite(
            "hp_sig2_f_val",
            &gpflash::HpVal::hp_sig2_f_val,
            "Estimated noise variance on the values, set only when TrainingData.sig2_f_val < 0; negative means unset.");
    hp_val.def_readwrite(
            "hp_sig2_f_grad",
            &gpflash::HpVal::hp_sig2_f_grad,
            "Estimated noise variance on the gradient data, set only when TrainingData.sig2_f_grad < 0; negative means "
            "unset.");
    def_array_rw(
            hp_val,
            "hp_gamma_vec",
            &gpflash::HpVal::hp_gamma_vec,
            "(n_dim) inverse length scales, or inverse periods for Periodic.");
    def_array_rw(
            hp_val,
            "hp_kern_extra_vec",
            &gpflash::HpVal::hp_kern_extra_vec,
            "(n_hp_kern_extra) the kernel's extra hyperparameters, or empty.");
    hp_val.def("__repr__", [](const gpflash::HpVal& hp) {
        if (hp.hp_sig2_f_grad >= 0.0)
            return py::str("HpVal(hp_sig2_k={}, hp_sig2_f_val={}, hp_sig2_f_grad={}, hp_gamma_vec={}, "
                           "hp_kern_extra_vec={})")
                    .format(hp.hp_sig2_k,
                            hp.hp_sig2_f_val,
                            hp.hp_sig2_f_grad,
                            to_numpy(hp.hp_gamma_vec).attr("tolist")(),
                            to_numpy(hp.hp_kern_extra_vec).attr("tolist")());
        return py::str("HpVal(hp_sig2_k={}, hp_sig2_f_val={}, hp_gamma_vec={}, hp_kern_extra_vec={})")
                .format(hp.hp_sig2_k,
                        hp.hp_sig2_f_val,
                        to_numpy(hp.hp_gamma_vec).attr("tolist")(),
                        to_numpy(hp.hp_kern_extra_vec).attr("tolist")());
    });

    py::class_<gpflash::SymmetrySpec> symmetry_spec(m, "SymmetrySpec", "An axis-aligned mirror symmetry.");
    symmetry_spec.def(py::init<>());
    symmetry_spec.def(py::init<const gpflash::SymmetrySpec&>(), "A copy.");
    def_array_rw(
            symmetry_spec,
            "mirror_sign_vec",
            &gpflash::SymmetrySpec::mirror_sign_vec,
            "(n_dim) diagonal of the mirror, each +1 or -1; empty means no symmetry.");
    symmetry_spec.def_readwrite(
            "is_even_symmetry", &gpflash::SymmetrySpec::is_even_symmetry, "Even (True) or odd (False) model.");
    symmetry_spec.def("is_on", &gpflash::SymmetrySpec::is_on);

    py::class_<gpflash::ModelOptions> model_options(m, "ModelOptions", "Which model is evaluated.");
    model_options.def(py::init<>());
    model_options.def(py::init<const gpflash::ModelOptions&>(), "A copy.");
    model_options.def_readwrite("kernel_id", &gpflash::ModelOptions::kernel_id);
    model_options.def_readwrite(
            "cond_max",
            &gpflash::ModelOptions::cond_max,
            "Condition-number bound that sizes the kernel and mean model nuggets.");
    model_options.def_readwrite("kmat_eig_max_ub_method", &gpflash::ModelOptions::kmat_eig_max_ub_method);
    model_options.def_readwrite("has_mean_model_constant", &gpflash::ModelOptions::has_mean_model_constant);
    def_array_rw(
            model_options,
            "mean_model_degree_vec",
            &gpflash::ModelOptions::mean_model_degree_vec,
            "Power of each x_d in the mean model basis, 0 to MEAN_MODEL_DEGREE_MAX; one entry applies to all.");
    model_options.def_readwrite("mean_model_eig_max_ub_method", &gpflash::ModelOptions::mean_model_eig_max_ub_method);
    model_options.def_readwrite("symmetry_spec", &gpflash::ModelOptions::symmetry_spec);

    py::class_<gpflash::HpPrior> hp_prior(m, "HpPrior", "A prior on every component of one hyperparameter block.");
    hp_prior.def(py::init<>());
    hp_prior.def(py::init<const gpflash::HpPrior&>(), "A copy.");
    hp_prior.def_readwrite("kind", &gpflash::HpPrior::kind);
    hp_prior.def_readwrite(
            "ln_mean", &gpflash::HpPrior::ln_mean, "LogNormal: the mean of the logarithm of the quantity.");
    hp_prior.def_readwrite(
            "ln_stddev",
            &gpflash::HpPrior::ln_stddev,
            "LogNormal: the standard deviation of the logarithm of the quantity.");
    hp_prior.def_readwrite("concentration", &gpflash::HpPrior::concentration, "Gamma: the shape.");
    hp_prior.def_readwrite("rate", &gpflash::HpPrior::rate, "Gamma: the rate, the inverse of the scale.");
    hp_prior.def_readwrite("scale", &gpflash::HpPrior::scale, "HalfCauchy: the scale.");
    hp_prior.def_readwrite("mean", &gpflash::HpPrior::mean, "Normal: the mean of the quantity.");
    hp_prior.def_readwrite("stddev", &gpflash::HpPrior::stddev, "Normal: the standard deviation of the quantity.");

    py::class_<gpflash::OptzOptions> optz_options(m, "OptzOptions", "How the hyperparameters are fitted.");
    optz_options.def(py::init<>());
    optz_options.def(py::init<const gpflash::OptzOptions&>(), "A copy.");
    optz_options.def_readwrite("model_options", &gpflash::OptzOptions::model_options);
    optz_options.def_readwrite(
            "hp_sig2_k_fixed",
            &gpflash::OptzOptions::hp_sig2_k_fixed,
            "> 0 fixes hp_sig2_k at this absolute value instead of fitting it; < 0, the default, fits it.");
    def_array_rw(
            optz_options,
            "hp_gamma_fixed_vec",
            &gpflash::OptzOptions::hp_gamma_fixed_vec,
            "Empty, the default, fixes none; else 1 entry or n_dim, each > 0 fixing that component at that value, < 0 "
            "fitting it.");
    def_array_rw(
            optz_options,
            "hp_kern_extra_fixed_vec",
            &gpflash::OptzOptions::hp_kern_extra_fixed_vec,
            "Empty, the default, fixes none; else 1 entry or n_hp_kern_extra, each > 0 fixing that component at that "
            "value, < 0 fitting it.");
    optz_options.def_readwrite("use_multistart", &gpflash::OptzOptions::use_multistart);
    optz_options.def_readwrite("n_ind_optz", &gpflash::OptzOptions::n_ind_optz);
    optz_options.def_readwrite("hypercube_sampling_seed", &gpflash::OptzOptions::hypercube_sampling_seed);
    optz_options.def_readwrite(
            "n_sampled_start_candidate",
            &gpflash::OptzOptions::n_sampled_start_candidate,
            "> 0 scores hp_val_init_struct if set, the default start and this many sampled candidates by the fit's "
            "objective (the MLL, plus the log prior when one is set), and starts the one solve from the best. Refused "
            "with use_multistart or without use_bounds.");
    optz_options.def_readwrite("max_parallel_ind_optz", &gpflash::OptzOptions::max_parallel_ind_optz);
    optz_options.def_readwrite("numerical_optz_algorithm", &gpflash::OptzOptions::numerical_optz_algorithm);
    optz_options.def_readwrite("rel_step_tol", &gpflash::OptzOptions::rel_step_tol);
    optz_options.def_readwrite("rel_obj_tol", &gpflash::OptzOptions::rel_obj_tol);
    optz_options.def_readwrite("max_evals", &gpflash::OptzOptions::max_evals);
    optz_options.def_readwrite("use_bounds", &gpflash::OptzOptions::use_bounds);
    def_array_rw(optz_options, "hp_gamma_lb_vec", &gpflash::OptzOptions::hp_gamma_lb_vec, "1 entry or n_dim.");
    def_array_rw(optz_options, "hp_gamma_ub_vec", &gpflash::OptzOptions::hp_gamma_ub_vec, "1 entry or n_dim.");
    def_array_rw(
            optz_options,
            "hp_kern_extra_lb_vec",
            &gpflash::OptzOptions::hp_kern_extra_lb_vec,
            "1 entry or n_hp_kern_extra.");
    def_array_rw(
            optz_options,
            "hp_kern_extra_ub_vec",
            &gpflash::OptzOptions::hp_kern_extra_ub_vec,
            "1 entry or n_hp_kern_extra.");
    optz_options.def_readwrite(
            "x_spread_method",
            &gpflash::OptzOptions::x_spread_method,
            "Search hp_gamma relative to each input dimension's spread s_d: its bounds are then multiples of 1 / s_d, "
            "its start 1 / s_d, and hp_gamma_prior on the length scale in units of s_d. Results stay in the inputs' "
            "units.");
    def_array_rw(
            optz_options,
            "x_scale_vec",
            &gpflash::OptzOptions::x_scale_vec,
            "1 entry or n_dim, > 0: the spread s_d given, overriding x_spread_method. Empty: none.");
    optz_options.def_readwrite(
            "scale_variance_bounds_by_residual_var", &gpflash::OptzOptions::scale_variance_bounds_by_residual_var);
    optz_options.def_readwrite("hp_sig2_k_lb", &gpflash::OptzOptions::hp_sig2_k_lb);
    optz_options.def_readwrite("hp_sig2_k_ub", &gpflash::OptzOptions::hp_sig2_k_ub);
    optz_options.def_readwrite("hp_sig2_f_val_lb", &gpflash::OptzOptions::hp_sig2_f_val_lb);
    optz_options.def_readwrite("hp_sig2_f_val_ub", &gpflash::OptzOptions::hp_sig2_f_val_ub);
    optz_options.def_readwrite("hp_sig2_f_grad_lb", &gpflash::OptzOptions::hp_sig2_f_grad_lb);
    optz_options.def_readwrite("hp_sig2_f_grad_ub", &gpflash::OptzOptions::hp_sig2_f_grad_ub);
    optz_options.def_readwrite("hp_sig2_k_init", &gpflash::OptzOptions::hp_sig2_k_init);
    optz_options.def_readwrite("hp_sig2_f_val_init", &gpflash::OptzOptions::hp_sig2_f_val_init);
    optz_options.def_readwrite("hp_sig2_f_grad_init", &gpflash::OptzOptions::hp_sig2_f_grad_init);
    optz_options.def_readwrite("hp_kern_extra_init", &gpflash::OptzOptions::hp_kern_extra_init);
    optz_options.def_readwrite(
            "hp_val_init_struct",
            &gpflash::OptzOptions::hp_val_init_struct,
            "Where the first optimization starts, in absolute units; a default HpVal means the default start.");
    optz_options.def_readwrite(
            "hp_gamma_prior", &gpflash::OptzOptions::hp_gamma_prior, "Prior on the length scale 1 / hp_gamma.");
    optz_options.def_readwrite("hp_sig2_k_prior", &gpflash::OptzOptions::hp_sig2_k_prior);
    optz_options.def_readwrite("hp_sig2_f_val_prior", &gpflash::OptzOptions::hp_sig2_f_val_prior);

    py::class_<gpflash::PosteriorBuildOptions> posterior_build_options(
            m, "PosteriorBuildOptions", "How a posterior is built from a fit; the fit reads none of these.");
    posterior_build_options.def(py::init<>());
    posterior_build_options.def(py::init<const gpflash::PosteriorBuildOptions&>(), "A copy.");
    posterior_build_options.def_readwrite(
            "n_post_cond_obs_max",
            &gpflash::PosteriorBuildOptions::n_post_cond_obs_max,
            "How many observations the posterior can be conditioned on keeping kappa <= cond_max, when the noise is "
            "preconditioned with K or each observation has the training's one noise variance; the nugget and factor "
            "leave room for them.");

    py::class_<gpflash::PosteriorOptions> posterior_options(
            m, "PosteriorOptions", "Which parts of a posterior query to compute.");
    posterior_options.def(py::init<>());
    posterior_options.def(py::init<const gpflash::PosteriorOptions&>(), "A copy.");
    posterior_options.def_readwrite("return_mean", &gpflash::PosteriorOptions::return_mean);
    posterior_options.def_readwrite("return_var", &gpflash::PosteriorOptions::return_var);
    posterior_options.def_readwrite("return_mean_grad", &gpflash::PosteriorOptions::return_mean_grad);
    posterior_options.def_readwrite("return_var_grad", &gpflash::PosteriorOptions::return_var_grad);
    posterior_options.def_readwrite(
            "include_mean_model_var",
            &gpflash::PosteriorOptions::include_mean_model_var,
            "Add the uncertainty in the mean model weights to the variance and its gradient. Refused for a posterior "
            "conditioned on observations since its build, or loaded from a cache file of format 1.0.");
    posterior_options.def_readwrite(
            "check_query_finite",
            &gpflash::PosteriorOptions::check_query_finite,
            "Refuse a query with a coordinate that is not finite; cleared, such a point gives NaN in every field. "
            "The row count is always checked.");

    py::class_<gpflash::PosteriorSampleOptions> posterior_sample_options(
            m, "PosteriorSampleOptions", "How a posterior is sampled.");
    posterior_sample_options.def(py::init<>());
    posterior_sample_options.def(py::init<const gpflash::PosteriorSampleOptions&>(), "A copy.");
    posterior_sample_options.def_readwrite(
            "add_cov_nugget",
            &gpflash::PosteriorSampleOptions::add_cov_nugget,
            "Add eta_g to each group's covariance, which guarantees its factorization; clear it for the exact "
            "covariance.");
    posterior_sample_options.def_readwrite(
            "include_mean_model_var",
            &gpflash::PosteriorSampleOptions::include_mean_model_var,
            "Add the uncertainty in the mean model weights to the covariance sampled from.");
    def_copy_protocol(posterior_sample_options);

    py::class_<gpflash::SamplePathOptions> sample_path_options(
            m, "SamplePathOptions", "How GpPosterior.make_sample_paths draws its paths.");
    sample_path_options.def(py::init<>());
    sample_path_options.def(py::init<const gpflash::SamplePathOptions&>(), "A copy.");
    sample_path_options.def_readwrite(
            "n_fourier_term",
            &gpflash::SamplePathOptions::n_fourier_term,
            "Random Fourier features in each path's prior draw; the paths' covariance error is of order "
            "sigma_k^2 n_fourier_term^(-1/2), so where the posterior variance is far below sigma_k^2 their variance "
            "is unreliable, low or high.");
    def_copy_protocol(sample_path_options);

    py::class_<gpflash::JointPosteriorOptions> joint_posterior_options(
            m, "JointPosteriorOptions", "How to evaluate a joint posterior.");
    joint_posterior_options.def(py::init<>());
    joint_posterior_options.def(py::init<const gpflash::JointPosteriorOptions&>(), "A copy.");
    joint_posterior_options.def_readwrite(
            "keep_grad_data",
            &gpflash::JointPosteriorOptions::keep_grad_data,
            "Keep what the gradient reads; clear it if no gradient will follow.");
    joint_posterior_options.def_readwrite(
            "add_cov_nugget",
            &gpflash::JointPosteriorOptions::add_cov_nugget,
            "Add eta_g to each covariance's diagonal; clear it for the exact covariance.");
    joint_posterior_options.def_readwrite(
            "return_cov_blocks",
            &gpflash::JointPosteriorOptions::return_cov_blocks,
            "Return each covariance in blocks, the shared block once, with eta_g in cov_eta_vec rather than added; "
            "one set of shared points only.");
    joint_posterior_options.def_readwrite(
            "include_mean_model_var",
            &gpflash::JointPosteriorOptions::include_mean_model_var,
            "Add the uncertainty in the mean model weights to each covariance, as PosteriorOptions does.");

    // ── Results ──────────────────────────────────────────────────────────────
    py::class_<gpflash::MllHpGrad> mll_hp_grad(m, "MllHpGrad", "The MLL's derivative per hyperparameter.");
    def_array_ro(mll_hp_grad, "d_mll_d_hp_gamma_vec", &gpflash::MllHpGrad::d_mll_d_hp_gamma_vec, "(n_dim)");
    def_array_ro(
            mll_hp_grad,
            "d_mll_d_hp_kern_extra_vec",
            &gpflash::MllHpGrad::d_mll_d_hp_kern_extra_vec,
            "(n_hp_kern_extra), or empty.");
    mll_hp_grad.def_readonly("d_mll_d_hp_sig2_k", &gpflash::MllHpGrad::d_mll_d_hp_sig2_k);
    mll_hp_grad.def_readonly("d_mll_d_hp_sig2_f_val", &gpflash::MllHpGrad::d_mll_d_hp_sig2_f_val);
    mll_hp_grad.def_readonly("d_mll_d_hp_sig2_f_grad", &gpflash::MllHpGrad::d_mll_d_hp_sig2_f_grad);

    py::class_<gpflash::MllResult> mll_result(m, "MllResult", "What eval_mll returns.");
    mll_result.def_readonly("mll", &gpflash::MllResult::mll);
    def_array_ro(mll_result, "hp_beta_vec", &gpflash::MllResult::hp_beta_vec, "(n_basis) mean model weights.");
    mll_result.def_readonly("hp_sig2_k_from_closed_form", &gpflash::MllResult::hp_sig2_k_from_closed_form);
    mll_result.def_readonly("hp_sig2_k", &gpflash::MllResult::hp_sig2_k);
    mll_result.def_readonly(
            "ln_det_sigma",
            &gpflash::MllResult::ln_det_sigma,
            "ln|Sigma|, Sigma the training covariance with the kernel nugget.");
    mll_result.def_readonly(
            "kmat_eta",
            &gpflash::MllResult::kmat_eta,
            "The kernel nugget eta in Sigma = hp_sig2_k (K + eta W) + V, W = diag(K); where the noise is "
            "preconditioned with K, Sigma also carries eta V.");
    mll_result.def_readonly(
            "mean_model_eta",
            &gpflash::MllResult::mean_model_eta,
            "The mean model nugget, on the diagonal of the weights' Gram matrix; 0 with one weight or none.");
    mll_result.def_property_readonly("mll_hp_grad_struct", copy_getter(&gpflash::MllResult::mll_hp_grad_struct));
    mll_result.def("__repr__", [](const gpflash::MllResult& result) {
        return py::str("MllResult(mll={}, hp_sig2_k={}, kmat_eta={}, hp_beta_vec={})")
                .format(result.mll, result.hp_sig2_k, result.kmat_eta, to_numpy(result.hp_beta_vec).attr("tolist")());
    });

    // ── Fit diagnostics ──────────────────────────────────────────────────────
    py::native_enum<gpflash::OptzStopReason>(m, "OptzStopReason", "enum.Enum", "Why a local solve stopped.")
            .value("ToleranceMet", gpflash::OptzStopReason::ToleranceMet)
            .value("EvalBudgetSpent", gpflash::OptzStopReason::EvalBudgetSpent)
            .value("RoundoffLimited", gpflash::OptzStopReason::RoundoffLimited)
            .value("Failed", gpflash::OptzStopReason::Failed)
            .finalize();

    py::class_<gpflash::LocalOptzResult> local_optz_result(m, "LocalOptzResult", "The outcome of one local solve.");
    def_array_ro(
            local_optz_result,
            "ln_hp_vec",
            &gpflash::LocalOptzResult::ln_hp_vec,
            "The minimizer, in log-hyperparameter space.");
    local_optz_result.def_readonly(
            "objective_val", &gpflash::LocalOptzResult::objective_val, "At the minimizer; inf when Failed.");
    local_optz_result.def_readonly("n_eval", &gpflash::LocalOptzResult::n_eval, "Objective evaluations.");
    local_optz_result.def_readonly("stop_reason", &gpflash::LocalOptzResult::stop_reason);

    py::class_<gpflash::HpAtBound> hp_at_bound(m, "HpAtBound", "Which hyperparameters a bound is holding.");
    def_array_ro(
            hp_at_bound,
            "hp_gamma_at_bound_vec",
            &gpflash::HpAtBound::hp_gamma_at_bound_vec,
            "(n_dim), 1 or 0; 0 at a fixed component.");
    def_array_ro(
            hp_at_bound,
            "hp_kern_extra_at_bound_vec",
            &gpflash::HpAtBound::hp_kern_extra_at_bound_vec,
            "(n_hp_kern_extra), 1 or 0; 0 at a fixed component; empty when the kernel has no extras.");
    hp_at_bound.def_readonly("hp_sig2_k_at_bound", &gpflash::HpAtBound::hp_sig2_k_at_bound);
    hp_at_bound.def_readonly("hp_sig2_f_val_at_bound", &gpflash::HpAtBound::hp_sig2_f_val_at_bound);
    hp_at_bound.def_readonly("hp_sig2_f_grad_at_bound", &gpflash::HpAtBound::hp_sig2_f_grad_at_bound);
    hp_at_bound.def("has_any", &gpflash::HpAtBound::has_any);
    hp_at_bound.def("to_summary_string", [](const gpflash::HpAtBound& at_bound) {
        return gpflash::to_summary_string(at_bound);
    });

    py::class_<gpflash::MllOptzResult> mll_optz_result(m, "MllOptzResult", "What select_hp_with_max_mll returns.");
    mll_optz_result.def_property_readonly("hp_val_struct", copy_getter(&gpflash::MllOptzResult::hp_val_struct));
    mll_optz_result.def_property_readonly("model_options", copy_getter(&gpflash::MllOptzResult::model_options));
    mll_optz_result.def_readonly(
            "optimality", &gpflash::MllOptzResult::optimality, "Projected gradient norm at the winner.");
    def_array_ro(
            mll_optz_result,
            "hp_beta_vec",
            &gpflash::MllOptzResult::hp_beta_vec,
            "(n_basis) mean model weights at the winner.");
    mll_optz_result.def_readonly(
            "ln_det_sigma", &gpflash::MllOptzResult::ln_det_sigma, "ln|Sigma| at the winner, as MllResult's.");
    mll_optz_result.def_readonly(
            "kmat_eta", &gpflash::MllOptzResult::kmat_eta, "The kernel nugget at the winner, as MllResult's.");
    mll_optz_result.def_readonly(
            "mean_model_eta",
            &gpflash::MllOptzResult::mean_model_eta,
            "The mean model nugget at the winner, as MllResult's.");
    mll_optz_result.def(
            "has_hp_prior",
            &gpflash::MllOptzResult::has_hp_prior,
            "Whether a searched hyperparameter had a prior, so the fit maximized the MLL plus the log prior.");
    mll_optz_result.def_readonly(
            "ln_prior_val", &gpflash::MllOptzResult::ln_prior_val, "The log prior at the winner; 0 without a prior.");
    mll_optz_result.def_property_readonly(
            "x_spread_vec",
            [](const gpflash::MllOptzResult& result) { return to_numpy(result.optz_region.x_spread_vec); },
            "(n_dim) the spread hp_gamma was searched relative to; empty when it was searched in the inputs' units.");
    mll_optz_result.def("mll", &gpflash::MllOptzResult::mll);
    mll_optz_result.def(
            "mll_plus_ln_prior",
            &gpflash::MllOptzResult::mll_plus_ln_prior,
            "What a fit with priors maximizes; the MLL without them.");
    mll_optz_result.def("n_ind_optz_run", &gpflash::MllOptzResult::n_ind_optz_run);
    mll_optz_result.def("idx_best", &gpflash::MllOptzResult::idx_best);
    mll_optz_result.def("calc_n_failed_start", &gpflash::MllOptzResult::calc_n_failed_start);
    mll_optz_result.def(
            "is_hp_sig2_k_fixed",
            &gpflash::MllOptzResult::is_hp_sig2_k_fixed,
            "Whether hp_sig2_k_fixed held hp_sig2_k; pass it as eval_mll's hold_hp_sig2_k to reproduce the fit.");
    mll_optz_result.def("n_total_mll_eval", &gpflash::MllOptzResult::n_total_mll_eval);
    mll_optz_result.def("n_total_mll_grad_eval", &gpflash::MllOptzResult::n_total_mll_grad_eval);
    mll_optz_result.def(
            "calc_n_at_bound",
            &gpflash::MllOptzResult::calc_n_at_bound,
            py::arg("i_ind_optz"),
            "How many hyperparameters optimization i_ind_optz left on a bound; idx_best() is the winner.");
    mll_optz_result.def(
            "calc_at_bound_flags_vec",
            [](const gpflash::MllOptzResult& result, const int i_ind_optz) {
                return to_numpy(result.calc_at_bound_flags_vec(i_ind_optz));
            },
            py::arg("i_ind_optz"),
            "Which entries optimization i_ind_optz left on a bound, 1 or 0 each, in the search's order.");
    mll_optz_result.def(
            "calc_hp_at_bound_struct",
            py::overload_cast<>(&gpflash::MllOptzResult::calc_hp_at_bound_struct, py::const_),
            "Which hyperparameters the winning optimization left on a bound.");
    mll_optz_result.def(
            "calc_hp_at_bound_struct",
            py::overload_cast<int>(&gpflash::MllOptzResult::calc_hp_at_bound_struct, py::const_),
            py::arg("i_ind_optz"),
            "Which hyperparameters optimization i_ind_optz left on a bound.");
    mll_optz_result.def(
            "build_best_local_optz_result",
            &gpflash::MllOptzResult::build_best_local_optz_result,
            "The winning solve; its stop_reason says why it stopped.");
    mll_optz_result.def(
            "to_summary_string",
            [](const gpflash::MllOptzResult& result, const std::string& label) {
                return gpflash::to_summary_string(result, label);
            },
            py::arg("label") = "");

    m.def("to_multistart_report_string",
          &gpflash::to_multistart_report_string,
          py::arg("mll_optz_result"),
          py::arg("label") = "",
          "The long fit report: the fit, a row per optimization, where each landed and started, and the terms.");
    // Through Python's print rather than C's stdout, so the report also appears in a notebook.
    m.def(
            "print_multistart_report",
            [](const gpflash::MllOptzResult& result, const std::string& label) {
                py::print(gpflash::to_multistart_report_string(result, label), py::arg("end") = "");
            },
            py::arg("mll_optz_result"),
            py::arg("label") = "",
            "Print the long fit report.");
    m.def("save_multistart_report",
          &gpflash::save_multistart_report,
          py::arg("report_path"),
          py::arg("mll_optz_result"),
          py::arg("label") = "",
          py::call_guard<ComputeScope>(),
          "Write the long fit report to a file, replacing any file there.");

    py::class_<gpflash::PosteriorResult> posterior_result(m, "PosteriorResult", "What a posterior query returns.");
    def_array_ro(posterior_result, "mean_post_vec", &gpflash::PosteriorResult::mean_post_vec, "(n_post), or empty.");
    def_array_ro(posterior_result, "var_post_vec", &gpflash::PosteriorResult::var_post_vec, "(n_post), or empty.");
    def_array_ro(
            posterior_result,
            "d_mean_post_d_x_post_ndim_npost_mat",
            &gpflash::PosteriorResult::d_mean_post_d_x_post_ndim_npost_mat,
            "(n_dim, n_post), or empty.");
    def_array_ro(
            posterior_result,
            "d_var_post_d_x_post_ndim_npost_mat",
            &gpflash::PosteriorResult::d_var_post_d_x_post_ndim_npost_mat,
            "(n_dim, n_post), or empty.");

    py::class_<gpflash::LeaveOneOutResult> leave_one_out_result(
            m, "LeaveOneOutResult", "What GpPosterior.calc_leave_one_out computes: leave-one-out at every point.");
    def_array_ro(
            leave_one_out_result,
            "residual_vec",
            &gpflash::LeaveOneOutResult::residual_vec,
            "(n_train) the point's value minus the mean the other points give there.");
    def_array_ro(
            leave_one_out_result,
            "var_post_vec",
            &gpflash::LeaveOneOutResult::var_post_vec,
            "(n_train) the target function's variance there, given the other points.");
    def_array_ro(
            leave_one_out_result,
            "nugget_noise_vec",
            &gpflash::LeaveOneOutResult::nugget_noise_vec,
            "(n_train) the value's noise variance and the nugget; var_post_vec plus this is a new observation's "
            "variance there, s^2.");
    def_array_ro(
            leave_one_out_result,
            "standardized_residual_vec",
            &gpflash::LeaveOneOutResult::standardized_residual_vec,
            "(n_train) residual_vec / s, a standard normal draw where the model is right.");
    def_array_ro(
            leave_one_out_result,
            "log_predictive_density_vec",
            &gpflash::LeaveOneOutResult::log_predictive_density_vec,
            "(n_train) the log density of the point's value under that prediction, noise included; higher is better.");

    py::class_<gpflash::PriorResult> prior_result(m, "PriorResult", "What GpPosterior.eval_prior computes.");
    def_array_ro(prior_result, "mean_prior_vec", &gpflash::PriorResult::mean_prior_vec, "(n_post) the mean model.");
    def_array_ro(
            prior_result,
            "cov_prior_mat",
            &gpflash::PriorResult::cov_prior_mat,
            "(n_post, n_post) sigma_k^2 times the kernel, without the nugget or noise.");

    py::class_<gpflash::SamplePathResult> sample_path_result(
            m, "SamplePathResult", "What PosteriorSamplePaths.eval_paired computes.");
    def_array_ro(
            sample_path_result,
            "path_val_vec",
            &gpflash::SamplePathResult::path_val_vec,
            "(n_post) each point's value on its own path.");
    def_array_ro(
            sample_path_result,
            "d_path_val_d_x_post_ndim_npost_mat",
            &gpflash::SamplePathResult::d_path_val_d_x_post_ndim_npost_mat,
            "(n_dim, n_post), or empty unless return_grad.");

    py::class_<gpflash::JointPosteriorResult> joint_post_result(
            m, "JointPosteriorResult", "What GpPosterior.eval_joint_post computes.");
    def_array_ro(
            joint_post_result,
            "mean_ngrouppoint_ngroup_mat",
            &gpflash::JointPosteriorResult::mean_ngrouppoint_ngroup_mat,
            "(n_shared + n_joint, n_group), column g the means of group g.");
    def_array_ro(
            joint_post_result,
            "cov_ngrouppoint_ngrouppoint_ngroup_cube",
            &gpflash::JointPosteriorResult::cov_ngrouppoint_ngrouppoint_ngroup_cube,
            "(n_shared + n_joint, n_shared + n_joint, n_group), slice g group g's covariance; empty with "
            "return_cov_blocks.");
    def_array_ro(
            joint_post_result,
            "cov_eta_vec",
            &gpflash::JointPosteriorResult::cov_eta_vec,
            "(n_group) each group's nugget eta_g, added to its diagonal unless return_cov_blocks; 0 with "
            "add_cov_nugget off.");
    def_array_ro(
            joint_post_result,
            "cov_shared_nshared_nshared_mat",
            &gpflash::JointPosteriorResult::cov_shared_nshared_nshared_mat,
            "With return_cov_blocks: (n_shared, n_shared), the shared points' block, the same in every group.");
    def_array_ro(
            joint_post_result,
            "cov_shared_joint_nshared_njoint_ngroup_cube",
            &gpflash::JointPosteriorResult::cov_shared_joint_nshared_njoint_ngroup_cube,
            "With return_cov_blocks: (n_shared, n_joint, n_group), each group's shared-by-joint block.");
    def_array_ro(
            joint_post_result,
            "cov_joint_njoint_njoint_ngroup_cube",
            &gpflash::JointPosteriorResult::cov_joint_njoint_njoint_ngroup_cube,
            "With return_cov_blocks: (n_joint, n_joint, n_group), each group's joint block.");

    py::class_<gpflash::JointPosteriorGrad> joint_post_grad(
            m, "JointPosteriorGrad", "An objective's derivative with respect to the joint posterior's query points.");
    def_array_ro(
            joint_post_grad,
            "d_obj_d_x_shared_ndim_nshared_mat",
            &gpflash::JointPosteriorGrad::d_obj_d_x_shared_ndim_nshared_mat,
            "(n_dim, n_shared n_set), each set's summed over the groups that read it, set s in columns from s n_shared "
            "on.");
    def_array_ro(
            joint_post_grad,
            "d_obj_d_x_post_ndim_njoint_ngroup_cube",
            &gpflash::JointPosteriorGrad::d_obj_d_x_post_ndim_njoint_ngroup_cube,
            "(n_dim, n_joint, n_group), each group's joint points.");

    py::class_<gpflash::JointPosteriorEval> joint_post_eval(
            m,
            "JointPosteriorEval",
            "A joint posterior evaluation, and its gradient with respect to the query points.");
    joint_post_eval.def(
            "result",
            &gpflash::JointPosteriorEval::result,
            py::return_value_policy::reference_internal,
            "The means and covariances.");
    joint_post_eval.def(
            "calc_d_obj_d_x_post",
            &calc_joint_post_d_obj_d_x_post,
            py::arg("d_obj_d_mean_ngrouppoint_ngroup_mat"),
            py::arg("d_obj_d_cov_ngrouppoint_ngrouppoint_ngroup_cube"),
            "An objective's derivative with respect to the query points, shared and joint, from its derivatives with "
            "respect to the means, (n_group_point, n_group), and the covariances, (n_group_point, n_group_point, "
            "n_group).");
    joint_post_eval.def(
            "calc_d_obj_d_x_post_blocks",
            &calc_joint_post_d_obj_d_x_post_blocks,
            py::arg("d_obj_d_mean_ngrouppoint_ngroup_mat"),
            py::arg("d_obj_d_cov_shared_nshared_nshared_mat"),
            py::arg("d_obj_d_cov_shared_joint_nshared_njoint_ngroup_cube"),
            py::arg("d_obj_d_cov_joint_njoint_njoint_ngroup_cube"),
            py::arg("d_obj_d_cov_eta_vec"),
            "An objective's derivative with respect to the query points, for an evaluation with return_cov_blocks, "
            "from its derivatives with respect to the means, the shared block, each shared-by-joint block (which "
            "stands "
            "for its transpose too), each joint block and the nuggets, (n_group).");

    // ── Cache files ──────────────────────────────────────────────────────────
    // From C++'s gpflash::cache namespace, flattened into the module like the kernel functions.
    // None is a Python keyword, so that value is None_, after PEP 8's trailing underscore.
    py::native_enum<gpflash::cache::SymmetryKind>(m, "SymmetryKind", "enum.Enum", "The symmetry a cache file records.")
            .value("None_", gpflash::cache::SymmetryKind::None)
            .value("Even", gpflash::cache::SymmetryKind::Even)
            .value("Odd", gpflash::cache::SymmetryKind::Odd)
            .finalize();

    py::class_<gpflash::cache::PosteriorModelInfo> post_model_info(
            m, "PosteriorModelInfo", "The model a posterior was fitted to, and what that fit scored.");
    post_model_info.def_readonly("kernel_id", &gpflash::cache::PosteriorModelInfo::kernel_id);
    post_model_info.def_readonly("input_hash", &gpflash::cache::PosteriorModelInfo::input_hash);
    post_model_info.def_readonly("mll", &gpflash::cache::PosteriorModelInfo::mll);
    post_model_info.def_readonly(
            "sig2_f_val",
            &gpflash::cache::PosteriorModelInfo::sig2_f_val,
            "The noise variance on the values the fit used.");
    def_array_ro(
            post_model_info,
            "sig2_f_val_vec",
            &gpflash::cache::PosteriorModelInfo::sig2_f_val_vec,
            "(n_train) the per-point noise variances the fit used, where those were given; empty otherwise.");
    post_model_info.def_readonly(
            "sig2_f_grad",
            &gpflash::cache::PosteriorModelInfo::sig2_f_grad,
            "The noise variance on the gradient data the fit used; 0 without gradient data.");
    def_array_ro(
            post_model_info,
            "sig2_f_grad_vec",
            &gpflash::cache::PosteriorModelInfo::sig2_f_grad_vec,
            "(n_dim_w_der) the noise variances per input the fit used, where those were given; empty otherwise.");
    post_model_info.def_readonly(
            "is_sig2_f_val_estimated",
            &gpflash::cache::PosteriorModelInfo::is_sig2_f_val_estimated,
            "Whether the fit estimated sig2_f_val rather than being given it; false from a file before format 1.2.");
    post_model_info.def_readonly(
            "is_sig2_f_grad_estimated",
            &gpflash::cache::PosteriorModelInfo::is_sig2_f_grad_estimated,
            "Whether the fit estimated sig2_f_grad rather than being given it; false from a file before format 1.2.");
    post_model_info.def_readonly("cond_max", &gpflash::cache::PosteriorModelInfo::cond_max);
    post_model_info.def_readonly(
            "kmat_eta",
            &gpflash::cache::PosteriorModelInfo::kmat_eta,
            "The kernel nugget the posterior was built with, as MllResult's; 0 from a file of format 1.0, or saved "
            "again from one.");
    post_model_info.def_readonly(
            "mean_model_eta",
            &gpflash::cache::PosteriorModelInfo::mean_model_eta,
            "The mean model nugget the posterior was built with, as MllResult's; 0 from a file of format 1.0, or "
            "saved again from one.");
    post_model_info.def_readonly("kmat_eig_max_ub_method", &gpflash::cache::PosteriorModelInfo::kmat_eig_max_ub_method);
    post_model_info.def_readonly(
            "n_post_cond_obs_max",
            &gpflash::cache::PosteriorModelInfo::n_post_cond_obs_max,
            "The observations its kernel nugget leaves room for; 0 from a file of format 1.0.");
    post_model_info.def_readonly(
            "mean_model_eig_max_ub_method", &gpflash::cache::PosteriorModelInfo::mean_model_eig_max_ub_method);
    post_model_info.def("to_summary_string", [](const gpflash::cache::PosteriorModelInfo& info) {
        return gpflash::cache::to_summary_string(info);
    });
    post_model_info.def("__repr__", [](const gpflash::cache::PosteriorModelInfo& info) {
        std::string f_grad_noise_str;
        if (info.sig2_f_grad != 0.0 || !info.sig2_f_grad_vec.is_empty())
            f_grad_noise_str = ", " + to_f_grad_noise_repr(info.sig2_f_grad, info.sig2_f_grad_vec);
        return py::str("PosteriorModelInfo(kernel_id={}, mll={}, {}{}, cond_max={})")
                .format(py::cast(info.kernel_id),
                        info.mll,
                        to_f_val_noise_repr(info.sig2_f_val, info.sig2_f_val_vec),
                        f_grad_noise_str,
                        info.cond_max);
    });

    py::class_<gpflash::cache::CacheInfo> cache_info(
            m, "CacheInfo", "What a cache file says about itself, read without loading its arrays.");
    cache_info.def_property_readonly("post_model_info", copy_getter(&gpflash::cache::CacheInfo::post_model_info));
    cache_info.def_readonly("format_version", &gpflash::cache::CacheInfo::format_version);
    cache_info.def_readonly("format_minor_version", &gpflash::cache::CacheInfo::format_minor_version);
    cache_info.def_readonly(
            "has_sig2_f_val_vec",
            &gpflash::cache::CacheInfo::has_sig2_f_val_vec,
            "Whether the noise variances were given per point; they are then in post_model_info.sig2_f_val_vec.");
    cache_info.def_readonly(
            "has_variance_data", &gpflash::cache::CacheInfo::has_variance_data, "False for a mean-only file.");
    cache_info.def_readonly(
            "has_mean_model_var_data",
            &gpflash::cache::CacheInfo::has_mean_model_var_data,
            "Whether the file holds what the mean model variance reads; False without mean model weights, without the "
            "variance data, and for a file of format 1.0 or saved again from one.");
    cache_info.def_readonly("n_train", &gpflash::cache::CacheInfo::n_train);
    cache_info.def_readonly("n_dim", &gpflash::cache::CacheInfo::n_dim);
    cache_info.def_readonly("n_feature", &gpflash::cache::CacheInfo::n_feature);
    cache_info.def_readonly("version_major", &gpflash::cache::CacheInfo::version_major, "The writing release.");
    cache_info.def_readonly("version_minor", &gpflash::cache::CacheInfo::version_minor);
    cache_info.def_readonly("version_patch", &gpflash::cache::CacheInfo::version_patch);
    cache_info.def_readonly(
            "saved_unix_time_s", &gpflash::cache::CacheInfo::saved_unix_time_s, "Seconds since the Unix epoch.");
    cache_info.def_readonly("hp_sig2_k", &gpflash::cache::CacheInfo::hp_sig2_k);
    cache_info.def_readonly("has_mean_model_constant", &gpflash::cache::CacheInfo::has_mean_model_constant);
    cache_info.def_readonly(
            "has_f_grad", &gpflash::cache::CacheInfo::has_f_grad, "True for a gradient-enhanced model's file.");
    cache_info.def_readonly(
            "n_train_w_der",
            &gpflash::cache::CacheInfo::n_train_w_der,
            "The points with derivatives: n_train where all have them, 0 for a gradient-free model.");
    cache_info.def_readonly(
            "n_dim_w_der",
            &gpflash::cache::CacheInfo::n_dim_w_der,
            "The inputs with derivatives: n_dim where all have them, 0 for a gradient-free model.");
    cache_info.def_readonly(
            "has_sig2_f_grad_vec",
            &gpflash::cache::CacheInfo::has_sig2_f_grad_vec,
            "Whether the derivatives' noise was given per input; it is then in post_model_info.sig2_f_grad_vec.");
    cache_info.def_readonly("symmetry_kind", &gpflash::cache::CacheInfo::symmetry_kind);
    cache_info.def_readonly("note", &gpflash::cache::CacheInfo::note, "What the writer passed to save_precompute.");
    cache_info.def(
            "to_summary_string",
            [](const gpflash::cache::CacheInfo& info, const std::string& label) {
                return gpflash::cache::to_summary_string(info, label);
            },
            py::arg("label") = "");

    m.def("peek_info",
          &gpflash::cache::peek_info,
          py::arg("path"),
          py::call_guard<ComputeScope>(),
          "Read a cache file's header without loading its arrays.");
    m.def("peek_kernel_id",
          &gpflash::cache::peek_kernel_id,
          py::arg("path"),
          py::call_guard<ComputeScope>(),
          "The kernel a cache file was written with.");
    // Through Python's print rather than C's stdout, so the summary also appears in a notebook.
    m.def(
            "print_cache_info",
            [](const gpflash::cache::CacheInfo& info, const std::string& label) {
                py::print(gpflash::cache::to_summary_string(info, label), py::arg("end") = "");
            },
            py::arg("cache_info"),
            py::arg("label") = "",
            "Print what a cache file says about itself.");
    m.def("calc_default_cache_path",
          &gpflash::cache::calc_default_cache_path,
          py::arg("kernel_id"),
          py::arg("train_data"),
          py::arg("directory") = "",
          "A readable cache filename from the kernel and the training set's shape.");

    // ── Sample paths ─────────────────────────────────────────────────────────
    // They copy what they evaluate, so they read no posterior and need no lock: only the GIL is released.
    py::class_<gpflash::PosteriorSamplePaths> sample_paths(
            m,
            "PosteriorSamplePaths",
            "Functions drawn from a posterior (GpPosterior.make_sample_paths), each evaluable anywhere: Matheron's "
            "rule on a random Fourier feature draw of the prior. They outlive the posterior and do not change with "
            "it.");
    sample_paths
            .def(
                    "eval",
                    [](const gpflash::PosteriorSamplePaths& paths, const py::handle& x_obj) {
                        const F64ArrayF x_arr = ensure_array<F64ArrayF>(x_obj, 2, "X_ndim_npost_mat");
                        arma::mat path_val_npost_npath_mat;
                        {
                            const ComputeScope compute_scope;
                            path_val_npost_npath_mat = paths.eval(mat_view(x_arr));
                        }
                        return to_numpy(path_val_npost_npath_mat);
                    },
                    py::arg("X_ndim_npost_mat"),
                    "Every path at the (n_dim, n_post) points, (n_post, n_path).")
            .def(
                    "eval_paired",
                    [](const gpflash::PosteriorSamplePaths& paths,
                       const py::handle& x_obj,
                       const py::handle& idx_obj,
                       const bool return_grad) {
                        const F64ArrayF x_arr = ensure_array<F64ArrayF>(x_obj, 2, "X_ndim_npost_mat");
                        const arma::uvec idx_path_vec = from_numpy<arma::uvec>(idx_obj, "idx_path_vec");
                        const ComputeScope compute_scope;
                        return paths.eval_paired(mat_view(x_arr), idx_path_vec, return_grad);
                    },
                    py::arg("X_ndim_npost_mat"),
                    py::arg("idx_path_vec"),
                    py::arg("return_grad") = false,
                    "Point p of the (n_dim, n_post) points on path idx_path_vec[p], and with return_grad the "
                    "gradient with respect to the point.")
            .def("n_path", &gpflash::PosteriorSamplePaths::n_path)
            .def("n_dim", &gpflash::PosteriorSamplePaths::n_dim)
            .def("n_fourier_term", &gpflash::PosteriorSamplePaths::n_fourier_term);
    def_copy_protocol(sample_paths);

    // ── The posterior ────────────────────────────────────────────────────────
    py::class_<gpflash::GpPosterior> gp_posterior(
            m,
            "GpPosterior",
            "A fitted posterior: queries, the joint posterior, conditioning on more observations, and saving to a "
            "cache file.");
    gp_posterior
            .def("eval",
                 &eval_posterior,
                 py::arg("X_ndim_npost_mat"),
                 py::arg_v("post_opts", gpflash::PosteriorOptions(), "PosteriorOptions()"),
                 "Query at (n_dim, n_post) points, one per column, or at one 1-D point.")
            .def("eval_joint_post",
                 &eval_joint_posterior,
                 py::arg("X_ndim_njoint_ngroup_cube"),
                 py::arg_v("joint_post_opts", gpflash::JointPosteriorOptions(), "JointPosteriorOptions()"),
                 py::arg("X_shared_ndim_nshared_mat") = py::none(),
                 py::keep_alive<0, 1>(),
                 "The joint posterior of each group of points. X_ndim_njoint_ngroup_cube is (n_dim, n_joint, n_group), "
                 "or 2-D (n_dim, n_post) for one group. X_shared_ndim_nshared_mat, if given, leads every group: "
                 "(n_dim, n_shared), or (n_dim, n_shared, n_set) sets, group g led by set g // (n_group // n_set).")
            .def(
                    "calc_sample_post_mat",
                    [](const gpflash::GpPosterior& posterior,
                       const py::handle& x_obj,
                       const int n_sample,
                       const std::uint64_t seed,
                       const gpflash::PosteriorSampleOptions& post_sample_opts) {
                        const F64ArrayF x_arr = ensure_array<F64ArrayF>(x_obj, 2, "X_ndim_npost_mat");
                        const arma::mat sample_mat = with_posterior_read([&] {
                            return posterior.calc_sample_post_mat(mat_view(x_arr), n_sample, seed, post_sample_opts);
                        });
                        return to_numpy(sample_mat);
                    },
                    py::arg("X_ndim_npost_mat"),
                    py::arg("n_sample"),
                    py::arg("seed") = 0,
                    py::arg_v("post_sample_opts", gpflash::PosteriorSampleOptions(), "PosteriorSampleOptions()"),
                    "n_sample joint samples of the target function at the (n_dim, n_post) points, (n_post, n_sample). "
                    "The same seed gives the same standard normals on every platform, so the samples agree up to "
                    "rounding.")
            .def(
                    "calc_sample_post_mat",
                    [](const gpflash::GpPosterior& posterior,
                       const py::handle& x_obj,
                       const py::handle& std_normal_obj,
                       const gpflash::PosteriorSampleOptions& post_sample_opts) {
                        const F64ArrayF x_arr = ensure_array<F64ArrayF>(x_obj, 2, "X_ndim_npost_mat");
                        const F64ArrayF std_normal_arr =
                                ensure_array<F64ArrayF>(std_normal_obj, 2, "std_normal_npost_nsample_mat");
                        const arma::mat sample_mat = with_posterior_read([&] {
                            return posterior.calc_sample_post_mat(
                                    mat_view(x_arr), mat_view(std_normal_arr), post_sample_opts);
                        });
                        return to_numpy(sample_mat);
                    },
                    py::arg("X_ndim_npost_mat"),
                    py::arg("std_normal_npost_nsample_mat"),
                    py::arg_v("post_sample_opts", gpflash::PosteriorSampleOptions(), "PosteriorSampleOptions()"),
                    "The same from given standard normals, (n_post, n_sample).")
            .def(
                    "calc_sample_post_cube",
                    [](const gpflash::GpPosterior& posterior,
                       const py::handle& x_obj,
                       const int n_sample,
                       const std::uint64_t seed,
                       const gpflash::PosteriorSampleOptions& post_sample_opts) {
                        const F64ArrayF x_arr = ensure_array<F64ArrayF>(x_obj, 3, "X_ndim_njoint_ngroup_cube");
                        const arma::cube sample_cube = with_posterior_read([&] {
                            return posterior.calc_sample_post_cube(cube_view(x_arr), n_sample, seed, post_sample_opts);
                        });
                        return to_numpy(sample_cube);
                    },
                    py::arg("X_ndim_njoint_ngroup_cube"),
                    py::arg("n_sample"),
                    py::arg("seed") = 0,
                    py::arg_v("post_sample_opts", gpflash::PosteriorSampleOptions(), "PosteriorSampleOptions()"),
                    "n_sample samples of the target function at each group of (n_dim, n_joint, n_group) points, joint "
                    "within a group, (n_joint, n_sample, n_group).")
            .def(
                    "calc_sample_post_cube",
                    [](const gpflash::GpPosterior& posterior,
                       const py::handle& x_obj,
                       const py::handle& std_normal_obj,
                       const gpflash::PosteriorSampleOptions& post_sample_opts) {
                        const F64ArrayF x_arr = ensure_array<F64ArrayF>(x_obj, 3, "X_ndim_njoint_ngroup_cube");
                        const F64ArrayF std_normal_arr =
                                ensure_array<F64ArrayF>(std_normal_obj, 3, "std_normal_njoint_nsample_ngroup_cube");
                        const arma::cube sample_cube = with_posterior_read([&] {
                            return posterior.calc_sample_post_cube(
                                    cube_view(x_arr), cube_view(std_normal_arr), post_sample_opts);
                        });
                        return to_numpy(sample_cube);
                    },
                    py::arg("X_ndim_njoint_ngroup_cube"),
                    py::arg("std_normal_njoint_nsample_ngroup_cube"),
                    py::arg_v("post_sample_opts", gpflash::PosteriorSampleOptions(), "PosteriorSampleOptions()"),
                    "The same from given standard normals, (n_joint, n_sample, n_group).")
            .def(
                    "make_sample_paths",
                    [](const gpflash::GpPosterior& posterior,
                       const int n_path,
                       const std::uint64_t seed,
                       const gpflash::SamplePathOptions& sample_path_opts) {
                        return with_posterior_read(
                                [&] { return posterior.make_sample_paths(n_path, seed, sample_path_opts); });
                    },
                    py::arg("n_path"),
                    py::arg("seed") = 0,
                    py::arg_v("sample_path_opts", gpflash::SamplePathOptions(), "SamplePathOptions()"),
                    "n_path functions drawn from this posterior, a PosteriorSamplePaths. The same seed gives the same "
                    "paths on every platform, up to rounding. The paths hold the mean model weights fixed, so they "
                    "leave out the mean model variance.")
            .def(
                    "calc_leave_one_out",
                    [](const gpflash::GpPosterior& posterior) {
                        return with_posterior_read([&] { return posterior.calc_leave_one_out(); });
                    },
                    "Leave-one-out at every row, the conditioned observations' included, at the same hyperparameters "
                    "and mean model weights, from one O(n_train^3) inverse.")
            .def(
                    "eval_prior",
                    [](const gpflash::GpPosterior& posterior, const py::handle& x_obj) {
                        const F64ArrayF x_arr = ensure_array<F64ArrayF>(x_obj, 2, "X_ndim_npost_mat");
                        return with_posterior_read([&] { return posterior.eval_prior(mat_view(x_arr)); });
                    },
                    py::arg("X_ndim_npost_mat"),
                    "The prior at the (n_dim, n_post) points: the mean model, and sigma_k^2 times the kernel.")
            .def("n_train", locked_getter(&gpflash::GpPosterior::n_train))
            .def("n_dim", locked_getter(&gpflash::GpPosterior::n_dim))
            .def("n_feature", locked_getter(&gpflash::GpPosterior::n_feature))
            .def("hp_gamma_vec", locked_array_getter(&gpflash::GpPosterior::hp_gamma_vec))
            .def("hp_kern_extra_vec", locked_array_getter(&gpflash::GpPosterior::hp_kern_extra_vec))
            .def("hp_beta_vec", locked_array_getter(&gpflash::GpPosterior::hp_beta_vec))
            .def("hp_sig2_k", locked_getter(&gpflash::GpPosterior::hp_sig2_k))
            .def("lin_sol_sigma_residual_vec",
                 locked_array_getter(&gpflash::GpPosterior::lin_sol_sigma_residual_vec),
                 "(n_row) the posterior mean's weights v = Sigma^-1 (f_data_train - Basis hp_beta_vec), so "
                 "mean(x) = basis(x)^T hp_beta_vec + hp_sig2_k k_*^T v. Gradient-enhanced, each point owns n_dim + 1 "
                 "consecutive rows: its value, then its gradient.")
            .def("has_variance_data",
                 locked_getter(&gpflash::GpPosterior::has_variance_data),
                 "False for a posterior loaded from a mean-only cache file.")
            .def("has_mean_model_var_data",
                 locked_getter(&gpflash::GpPosterior::has_mean_model_var_data),
                 "Whether a query can include the mean model variance. False for a mean-only file, a format 1.0 file "
                 "or one saved again from it, or a posterior conditioned since its build; True with no mean model "
                 "weights.")
            .def(
                    "condition_on_observations",
                    [](const py::object& posterior_obj,
                       const gpflash::TrainingData& obs_data,
                       const bool keep_base_posterior) -> py::object {
                        gpflash::GpPosterior& posterior = posterior_obj.cast<gpflash::GpPosterior&>();
                        if (keep_base_posterior) {
                            gpflash::GpPosterior cond_posterior =
                                    with_posterior_read([&] { return posterior.condition_on_observations(obs_data); });
                            return py::cast(std::move(cond_posterior));
                        }
                        // Alone on the lock: no other thread's query reads this posterior mid-change.
                        {
                            const ComputeScope compute_scope;
                            const std::lock_guard<std::mutex> hold_writer_priority(posterior_writer_priority_mutex);
                            const std::unique_lock<std::shared_timed_mutex> write_lock(posterior_mutex);
                            posterior.condition_on_observations_inplace(obs_data);
                        }
                        return posterior_obj;  // the same object, no copy
                    },
                    py::arg("obs_data"),
                    py::arg("keep_base_posterior") = false,
                    "Condition on obs_data, whose noise must be known (sig2_f_val >= 0 or sig2_f_val_vec), at the "
                    "same hyperparameters and mean model weights. In place by default, returning this posterior, "
                    "which C++ names condition_on_observations_inplace; with keep_base_posterior, returns a "
                    "conditioned copy and leaves this one unchanged.")
            .def("n_cond_obs",
                 locked_getter(&gpflash::GpPosterior::n_cond_obs),
                 "Observations conditioned on since the build.")
            .def(
                    "calc_obs_nugget_noise_vec",
                    [](const gpflash::GpPosterior& posterior, const py::handle& x_obj, const py::handle& noise_obj) {
                        const arma::mat X_ndim_nobs_mat = from_numpy<arma::mat>(x_obj, "X_ndim_nobs_mat");
                        const arma::vec noise_var_vec = from_numpy<arma::vec>(noise_obj, "noise_var_vec");
                        const arma::vec obs_nugget_noise_vec = with_posterior_read(
                                [&] { return posterior.calc_obs_nugget_noise_vec(X_ndim_nobs_mat, noise_var_vec); });
                        return to_numpy(obs_nugget_noise_vec);
                    },
                    py::arg("X_ndim_nobs_mat"),
                    py::arg("noise_var_vec"),
                    "What conditioning adds to the covariance's diagonal at (n_dim, n_obs) points: the nugget and the "
                    "noise.")
            .def("kernel_id", locked_getter(&gpflash::GpPosterior::kernel_id))
            .def("input_hash", locked_getter(&gpflash::GpPosterior::input_hash))
            .def("mll", locked_getter(&gpflash::GpPosterior::mll))
            .def("post_model_info",
                 locked_getter(&gpflash::GpPosterior::post_model_info),
                 "The record of the fit this posterior came from.")
            .def("model_options",
                 locked_getter(&gpflash::GpPosterior::model_options),
                 "The model options the fit used, as far as the posterior records them; a field the record leaves "
                 "unset keeps its default.")
            .def(
                    "save_precompute",
                    [](const gpflash::GpPosterior& posterior,
                       const std::string& path,
                       const std::string& note,
                       const bool include_variance_data) {
                        with_posterior_read([&] { posterior.save_precompute(path, note, include_variance_data); });
                    },
                    py::arg("path"),
                    py::arg("note") = "",
                    py::arg("include_variance_data") = true,
                    "Save to an HDF5 cache file that load_posterior, in Python or C++, reads back.");

    // ── Computations ─────────────────────────────────────────────────────────
    m.def("eval_mll",
          py::overload_cast<
                  const gpflash::TrainingData&,
                  const gpflash::HpVal&,
                  const gpflash::ModelOptions&,
                  bool,
                  bool>(&gpflash::eval_mll),
          py::arg("train_data"),
          py::arg("hp_val_struct"),
          py::arg("model_opts"),
          py::arg("return_mll_grad") = false,
          py::kw_only(),
          py::arg("hold_hp_sig2_k") = false,
          py::call_guard<ComputeScope>(),
          "The marginal log likelihood, and the MLL gradient when asked. On noise-free data hp_sig2_k is solved in "
          "closed form unless hold_hp_sig2_k is set, as for a fit with hp_sig2_k_fixed "
          "(MllOptzResult.is_hp_sig2_k_fixed()).");

    py::class_<gpflash::EtaResult> eta_result(
            m, "EtaResult", "The nugget make_eta_result sizes for a matrix M, and the row that sets it.");
    eta_result.def_readonly("eta", &gpflash::EtaResult::eta, "The nugget: M + eta P P, P = diag(sqrt(diag(M))).");
    eta_result.def_readonly(
            "eig_max_ub_M_precon",
            &gpflash::EtaResult::eig_max_ub_M_precon,
            "The bound on lambda_max(P^-1 M P^-1) eta was sized from, before the margin.");
    eta_result.def_readonly(
            "idx_M_precon_max_abs_row_sum",
            &gpflash::EtaResult::idx_M_precon_max_abs_row_sum,
            "The row that sets Gershgorin's bound; -1 for the trace bound or a matrix of one row.");
    def_array_ro(
            eta_result,
            "active_row_M_precon_vec",
            &gpflash::EtaResult::active_row_M_precon_vec,
            "(n_row) P^-1 M P^-1 along that row, zero at its own entry; empty where no row sets the bound.");
    def_array_ro(eta_result, "precon_scale_vec", &gpflash::EtaResult::precon_scale_vec, "(n_row) sqrt(diag(M)).");

    m.def(
            "make_eta_result",
            [](const py::handle& M_mat,
               const double cond_max,
               const gpflash::EigMaxUbMethod eig_max_ub_method,
               const double eig_max_ub_margin) {
                const arma::mat M_arma_mat = from_numpy<arma::mat>(M_mat, "M_mat");
                const ComputeScope compute_scope;
                return gpflash::make_eta_result(M_arma_mat, cond_max, eig_max_ub_method, eig_max_ub_margin);
            },
            py::arg("M_mat"),
            py::arg("cond_max") = gpflash::COND_MAX_DEFAULT,
            py::arg_v("eig_max_ub_method", gpflash::EigMaxUbMethod::Gershgorin, "EigMaxUbMethod.Gershgorin"),
            py::arg("eig_max_ub_margin") = 0.0,
            "The nugget GpFlash adds to the symmetric matrix M_mat (only its lower triangle is read), by the rule "
            "its fits use, with the row that sets it.");

    m.def(
            "select_hp_with_max_mll",
            [](const gpflash::TrainingData& train_data, const gpflash::OptzOptions& optz_opts) {
                return gpflash::select_hp_with_max_mll(train_data, optz_opts);
            },
            py::arg("train_data"),
            py::arg_v("optz_opts", gpflash::OptzOptions(), "OptzOptions()"),
            py::call_guard<ComputeScope>(),
            "Fit the hyperparameters by maximizing the MLL.");

    m.def("make_posterior",
          &gpflash::make_posterior,
          py::arg("train_data"),
          py::arg("hp_val_struct"),
          py::arg("model_opts"),
          py::arg_v("post_build_opts", gpflash::PosteriorBuildOptions(), "PosteriorBuildOptions()"),
          py::call_guard<ComputeScope>(),
          "Build a posterior from hyperparameters held directly.");

    m.def("make_posterior_from_fit",
          &gpflash::make_posterior_from_fit,
          py::arg("train_data"),
          py::arg("mll_optz_result"),
          py::arg_v("post_build_opts", gpflash::PosteriorBuildOptions(), "PosteriorBuildOptions()"),
          py::call_guard<ComputeScope>(),
          "Build the posterior of a fit; train_data must be the data the fit read.");

    m.def(
            "fit_and_make_posterior",
            [](const gpflash::TrainingData& train_data, const gpflash::OptzOptions& optz_opts) {
                return gpflash::fit_and_make_posterior(train_data, optz_opts);
            },
            py::arg("train_data"),
            py::arg_v("optz_opts", gpflash::OptzOptions(), "OptzOptions()"),
            py::call_guard<ComputeScope>(),
            "Fit, then build the posterior, in one call.");

    m.def("load_posterior",
          &gpflash::load_posterior,
          py::arg("path"),
          py::call_guard<ComputeScope>(),
          "Load a posterior saved with GpPosterior.save_precompute. Checks the file, not which fit wrote it.");

    m.def("load_posterior_verified",
          &gpflash::load_posterior_verified,
          py::arg("path"),
          py::arg("train_data"),
          py::arg("hp_val_struct"),
          py::arg("model_opts"),
          py::arg_v("post_build_opts", gpflash::PosteriorBuildOptions(), "PosteriorBuildOptions()"),
          py::call_guard<ComputeScope>(),
          "Load a posterior, refusing a file these inputs did not produce.");

    // ── Copies ───────────────────────────────────────────────────────────────
    // Every value type, the posterior included; not JointPosteriorEval, which points into the posterior that built it.
    def_copy_protocol(training_data);
    def_copy_protocol(hp_val);
    def_copy_protocol(symmetry_spec);
    def_copy_protocol(model_options);
    def_copy_protocol(hp_prior);
    def_copy_protocol(optz_options);
    def_copy_protocol(posterior_build_options);
    def_copy_protocol(posterior_options);
    def_copy_protocol(joint_posterior_options);
    def_copy_protocol(mll_hp_grad);
    def_copy_protocol(mll_result);
    def_copy_protocol(local_optz_result);
    def_copy_protocol(hp_at_bound);
    def_copy_protocol(mll_optz_result);
    def_copy_protocol(posterior_result);
    def_copy_protocol(joint_post_result);
    def_copy_protocol(joint_post_grad);
    def_copy_protocol(post_model_info);
    def_copy_protocol(cache_info);
    // The posterior's copy under the lock, as another thread may be conditioning it in place.
    gp_posterior.def("__copy__", [](const gpflash::GpPosterior& post) {
        return with_posterior_read([&] { return gpflash::GpPosterior(post); });
    });
    gp_posterior.def(
            "__deepcopy__",
            [](const gpflash::GpPosterior& post, const py::dict&) {
                return with_posterior_read([&] { return gpflash::GpPosterior(post); });
            },
            py::arg("memo"));
}
