/**
 * bindings.cpp -- the Python module gpflash._core: a thin binding of the C++ interface.
 *
 * Names follow the C++ structs, so the C++ README describes this module too. A matrix or cube has its axes in reverse,
 * one point per row, and its name says so: C++'s X_ndim_ntrain_mat is X_ntrain_ndim_mat here ("NumPy to Armadillo").
 *
 * Array fields are converted on every get and set, so they are values, not views: assign a whole array to change
 * one. A query's points are read in place when they are already float64 and C-ordered. Every computation releases the
 * GIL so other Python threads run meanwhile.
 * One reader-writer lock guards every posterior: queries, copies and saves share it, and conditioning in place holds it
 * alone, so no query sees a posterior mid-change. Cache saves and loads also run one at a time, on the C++ cache's
 * lock, since HDF5 is not built thread-safe.
 *
 * One process only: the module is built without GPFLASH_HAVE_MPI, so a fit runs on the calling process. MPI stays with
 * the C++ library.
 */
#include <pybind11/native_enum.h>
#include <pybind11/numpy.h>
#include <pybind11/operators.h>  // py::self
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>     // std::vector<KernelFactor> as a list
#include <pybind11/typing.h>  // py::typing::Union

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
#include "gpflash/training/EvalMll.hpp"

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

// {OpenBLAS's threads, GpFlash's}, where the module's OpenBLAS runs threads of its own, which GpFlash's limit does not
// reach; {0, 0} for any other BLAS.
std::pair<int, int> count_openblas_own_threads() {
#if !defined(_WIN32)
    using GetInt = int (*)();
    const GetInt get_parallel = reinterpret_cast<GetInt>(dlsym(RTLD_DEFAULT, "openblas_get_parallel"));
    const GetInt get_num_threads = reinterpret_cast<GetInt>(dlsym(RTLD_DEFAULT, "openblas_get_num_threads"));
    constexpr int kOwnThreads = 1;  // OpenBLAS's OPENBLAS_THREAD: 0 is sequential and 2 is OpenMP
    if (get_parallel != nullptr && get_num_threads != nullptr && get_parallel() == kOwnThreads)
        return {get_num_threads(), omp_get_max_threads()};
#endif
    return {0, 0};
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

// A NumPy matrix or cube has the axes of its Armadillo counterpart in reverse, so points are rows: (n_train, n_dim) for
// X_ndim_ntrain_mat, (n_group, n_joint, n_dim) for X_ndim_njoint_ngroup_cube. The names say so, X_ntrain_ndim_mat. A
// C-ordered array and the column-major Armadillo object are then the same memory, and neither direction reorders it.
// The samples ("Samples" below) and make_eta_result's M_mat keep their axes.
using F64ArrayC = py::array_t<double, py::array::c_style | py::array::forcecast>;
using F64ArrayF = py::array_t<double, py::array::f_style | py::array::forcecast>;

// ── NumPy to Armadillo ───────────────────────────────────────────────────────

// obj as an array of Array's dtype and layout (a copy when it is not one already), with n_dim dimensions. hint ends
// the message about another number of them.
template <class Array>
Array ensure_array(const py::handle& obj, const int n_dim, const char* field_name, const char* hint = "") {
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
                + " dimensions." + hint);
    return arr;
}

// Non-owning views of an array ensure_array returned, read in place: no copy when obj was already float64 and
// C-ordered. The array must outlive the view.
arma::vec vec_view(const F64ArrayC& arr) {
    return arma::vec(
            const_cast<double*>(arr.data()),
            static_cast<arma::uword>(arr.size()),
            /*copy_aux_mem=*/false,
            /*strict=*/true);
}

arma::mat mat_view(const F64ArrayC& arr) {
    return arma::mat(
            const_cast<double*>(arr.data()),
            static_cast<arma::uword>(arr.shape(1)),
            static_cast<arma::uword>(arr.shape(0)),
            /*copy_aux_mem=*/false,
            /*strict=*/true);
}

arma::cube cube_view(const F64ArrayC& arr) {
    return arma::cube(
            const_cast<double*>(arr.data()),
            static_cast<arma::uword>(arr.shape(2)),
            static_cast<arma::uword>(arr.shape(1)),
            static_cast<arma::uword>(arr.shape(0)),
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
    const F64ArrayC arr = ensure_array<F64ArrayC>(obj, 2, field_name);
    return arma::mat(arr.data(), static_cast<arma::uword>(arr.shape(1)), static_cast<arma::uword>(arr.shape(0)));
}

// Integers are read as doubles, so a fractional entry is refused rather than truncated.
template <>
arma::umat from_numpy(const py::handle& obj, const char* field_name) {
    const arma::mat val_mat = from_numpy<arma::mat>(obj, field_name);
    for (const double val : val_mat)
        if (!(val >= 0.0) || val != std::floor(val) || val > 9.0e15)
            throw py::value_error(std::string(field_name) + " entries must be integers >= 0.");
    return arma::conv_to<arma::umat>::from(val_mat);
}

// Every such field holds indices, so a boolean mask, which would be read as the indices 0 and 1, is refused.
template <>
arma::uvec from_numpy(const py::handle& obj, const char* field_name) {
    const py::array raw_arr = py::array::ensure(obj);
    if (raw_arr && raw_arr.dtype().kind() == 'b')
        throw py::type_error(
                std::string(field_name)
                + " takes indices, not booleans; for the indices where a mask is True, pass np.flatnonzero(mask).");
    const arma::vec val_vec = from_numpy<arma::vec>(obj, field_name);
    for (const double val : val_vec)
        if (!(val >= 0.0) || val != std::floor(val) || val > 9.0e15)
            throw py::value_error(std::string(field_name) + " entries must be integers >= 0.");
    return arma::conv_to<arma::uvec>::from(val_vec);
}

// ── Armadillo to NumPy, always a copy the caller owns ────────────────────────

py::array_t<double> to_numpy(const arma::vec& vec) {
    py::array_t<double> arr(static_cast<py::ssize_t>(vec.n_elem));
    std::copy(vec.begin(), vec.end(), arr.mutable_data());
    return arr;
}

py::array_t<double> to_numpy(const arma::mat& mat) {
    py::array_t<double> arr({static_cast<py::ssize_t>(mat.n_cols), static_cast<py::ssize_t>(mat.n_rows)});
    std::copy(mat.begin(), mat.end(), arr.mutable_data());
    return arr;
}

py::array_t<double> to_numpy(const arma::cube& cube) {
    py::array_t<double> arr(
            {static_cast<py::ssize_t>(cube.n_slices),
             static_cast<py::ssize_t>(cube.n_cols),
             static_cast<py::ssize_t>(cube.n_rows)});
    std::copy(cube.begin(), cube.end(), arr.mutable_data());
    return arr;
}

py::array_t<std::int64_t> to_numpy(const arma::uvec& uvec) {
    py::array_t<std::int64_t> arr(static_cast<py::ssize_t>(uvec.n_elem));
    std::copy(uvec.begin(), uvec.end(), arr.mutable_data());
    return arr;
}

py::array_t<std::int64_t> to_numpy(const arma::umat& umat) {
    py::array_t<std::int64_t> arr({static_cast<py::ssize_t>(umat.n_cols), static_cast<py::ssize_t>(umat.n_rows)});
    std::copy(umat.begin(), umat.end(), arr.mutable_data());
    return arr;
}

// ── Samples ──────────────────────────────────────────────────────────────────
// C++'s (n_post, n_sample) and (n_joint, n_sample, n_group) already have a row per point, so they keep that order, the
// group first: (n_post, n_sample) and (n_group, n_joint, n_sample).

py::array_t<double> samples_to_numpy(const arma::mat& sample_npost_nsample_mat) {
    return to_numpy(sample_npost_nsample_mat).attr("T").cast<py::array_t<double>>();
}

py::array_t<double> samples_to_numpy(const arma::cube& sample_njoint_nsample_ngroup_cube) {
    return to_numpy(sample_njoint_nsample_ngroup_cube).attr("transpose")(0, 2, 1).cast<py::array_t<double>>();
}

// A matrix with its axes as they are in NumPy, copied.
arma::mat same_axes_from_numpy(const py::handle& obj, const char* field_name) {
    const F64ArrayF arr = ensure_array<F64ArrayF>(obj, 2, field_name);
    return arma::mat(arr.data(), static_cast<arma::uword>(arr.shape(0)), static_cast<arma::uword>(arr.shape(1)));
}

// The standard normals of grouped samples, (n_group, n_joint, n_sample), copied to C++'s (n_joint, n_sample, n_group).
arma::cube samples_from_numpy_cube(const py::handle& obj, const char* field_name) {
    const F64ArrayC arr = ensure_array<F64ArrayC>(obj, 3, field_name);
    const F64ArrayC swapped_arr = F64ArrayC::ensure(arr.attr("transpose")(0, 2, 1));  // (n_group, n_sample, n_joint)
    return arma::cube(
            swapped_arr.data(),
            static_cast<arma::uword>(swapped_arr.shape(2)),
            static_cast<arma::uword>(swapped_arr.shape(1)),
            static_cast<arma::uword>(swapped_arr.shape(0)));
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

// Indices, read back as a copy marked read-only, as def_broadcast_vec_rw's array.
template <class Struct>
void def_idx_vec_rw(py::class_<Struct>& cls, const char* name, arma::uvec Struct::*member, const char* doc) {
    cls.def_property(
            name,
            [member](const Struct& obj) {
                py::array_t<std::int64_t> idx_arr = to_numpy(obj.*member);
                idx_arr.attr("setflags")(py::arg("write") = false);
                return idx_arr;
            },
            [member, name](Struct& obj, const py::handle& val) { obj.*member = from_numpy<arma::uvec>(val, name); },
            doc);
}

// An option vector whose single entry broadcasts, which can also be set to a number. The array read back is a copy
// marked read-only, so writing to one of its entries raises rather than leave the option as it was.
template <class Struct>
void def_broadcast_vec_rw(py::class_<Struct>& cls, const char* name, arma::vec Struct::*member, const char* doc) {
    cls.def_property(
            name,
            [member](const Struct& obj) {
                py::array_t<double> val_arr = to_numpy(obj.*member);
                val_arr.attr("setflags")(py::arg("write") = false);
                return val_arr;
            },
            [member, name](Struct& obj, const py::handle& val) {
                const py::array val_arr = py::array::ensure(val);
                const bool is_number = val_arr && val_arr.ndim() == 0;
                if (is_number) {
                    obj.*member = arma::vec{val.cast<double>()};
                } else {
                    obj.*member = from_numpy<arma::vec>(val, name);
                }
            },
            doc);
}

template <class Struct, class Field>
void def_array_ro(py::class_<Struct>& cls, const char* name, Field Struct::*member, const char* doc) {
    cls.def_property_readonly(
            name, [member](const Struct& obj) { return to_numpy(obj.*member); }, doc);
}

// ── A noise field: "estimate", one variance, or an array of them ─────────────

constexpr const char* kEstimateNoise = "estimate";
using NoiseFieldVal = py::typing::Union<py::float_, py::str, py::array_t<double>>;

// The array read back is a read-only copy, as for def_broadcast_vec_rw.
template <class Struct>
void def_noise_rw(py::class_<Struct>& cls, const char* name, gpflash::NoiseSpec Struct::*member, const char* doc) {
    cls.def_property(
            name,
            [member](const Struct& obj) -> NoiseFieldVal {
                const gpflash::NoiseSpec& noise_spec = obj.*member;
                if (noise_spec.is_estimated()) return py::str(kEstimateNoise);
                if (!noise_spec.has_sig2_vec()) return py::float_(noise_spec.sig2());
                py::array_t<double> sig2_arr = to_numpy(noise_spec.sig2_vec());
                sig2_arr.attr("setflags")(py::arg("write") = false);
                return sig2_arr;
            },
            [member, name](Struct& obj, const py::handle& val) {
                if (py::isinstance<py::str>(val)) {
                    const std::string val_str = val.cast<std::string>();
                    if (val_str != kEstimateNoise)
                        throw gpflash::ErrorInvalidInput(
                                std::string(name) + " is '" + val_str + "'; the one string it takes is 'estimate'.");
                    obj.*member = gpflash::NoiseSpec::estimated();
                    return;
                }
                const py::array val_arr = py::array::ensure(val);
                if (val_arr && val_arr.ndim() == 1) {
                    obj.*member = from_numpy<arma::vec>(val, name);
                    return;
                }
                if (val_arr && val_arr.ndim() > 1)
                    throw gpflash::ErrorInvalidInput(
                            std::string(name) + " must be 'estimate', a number or a 1-D array; got "
                            + std::to_string(val_arr.ndim()) + " dimensions.");
                const double sig2 = *ensure_array<F64ArrayC>(val, 0, name).data();
                if (sig2 < 0.0)
                    throw gpflash::ErrorInvalidInput(
                            std::string(name) + " is " + gpflash::detail::to_val_string(sig2)
                            + "; a noise variance must be >= 0. Use 'estimate' to have the fit estimate it.");
                obj.*member = sig2;
            },
            doc);
}

std::string to_noise_repr(const char* name, const gpflash::NoiseSpec& noise_spec, const char* sig2_vec_shape) {
    if (noise_spec.is_estimated()) return std::string(name) + "='estimate'";
    if (noise_spec.has_sig2_vec()) return std::string(name) + "=" + sig2_vec_shape;
    return py::cast<std::string>(py::str("{}={}").format(name, noise_spec.sig2()));
}

// ── A kernel given as a KernelSpec, a KernelId or a name ─────────────────────

using KernelSpecLike = py::typing::Union<gpflash::KernelSpec, gpflash::KernelId, py::str>;

// Converted here rather than by an implicit conversion, which would hide why a name is refused behind pybind11's list
// of the accepted types.
gpflash::KernelSpec to_kernel_spec(const KernelSpecLike& kernel) {
    if (py::isinstance<gpflash::KernelSpec>(kernel)) return kernel.cast<gpflash::KernelSpec>();
    if (py::isinstance<py::str>(kernel)) return gpflash::kernel::parse_kernel_id(kernel.cast<std::string>());
    if (py::isinstance<gpflash::KernelId>(kernel)) return kernel.cast<gpflash::KernelId>();
    throw py::type_error(
            "A kernel is a KernelSpec, a KernelId or a name such as 'sq_exp'; got "
            + py::str(py::type::handle_of(kernel).attr("__name__")).cast<std::string>() + ".");
}

gpflash::KernelSpec to_kernel_spec(const KernelSpecLike& kernel, const std::vector<int>& idx_dim_vec) {
    for (const int idx_dim : idx_dim_vec)
        if (idx_dim < 0)
            throw gpflash::ErrorInvalidInput(
                    "gpflash::KernelSpec: the list of inputs has a negative entry; they are counted from 0.");
    return gpflash::KernelSpec(to_kernel_spec(kernel).kernel_id(), arma::conv_to<arma::uvec>::from(idx_dim_vec));
}

std::string to_kernel_spec_repr(const gpflash::KernelSpec& kernel_spec) {
    std::string repr_str;
    int idx_term_prev = 0;
    for (const gpflash::kernel::KernelFactor& kern_factor : kernel_spec.kern_factor_vec()) {
        if (kern_factor.idx_term != idx_term_prev)
            repr_str += " + ";
        else if (!repr_str.empty())
            repr_str += " * ";
        idx_term_prev = kern_factor.idx_term;
        repr_str += std::string("KernelSpec(\"") + gpflash::kernel::to_kernel_name(kern_factor.kernel_id) + "\"";
        if (!kern_factor.idx_dim_vec.is_empty())
            repr_str += ", dims=" + py::str(to_numpy(kern_factor.idx_dim_vec).attr("tolist")()).cast<std::string>();
        repr_str += ")";
    }
    return repr_str;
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

// Points, (n_post, n_dim) or (n_group, n_joint, n_dim), have the posterior's inputs as their last axis. C++ checks this
// too; here for a message about the array the caller has.
void check_points_n_dim(const F64ArrayC& points_arr, const int n_dim, const char* field_name) {
    const py::ssize_t n_dim_points = points_arr.shape(points_arr.ndim() - 1);
    if (n_dim_points != n_dim)
        throw gpflash::ErrorInvalidInput(
                std::string(field_name) + " has " + std::to_string(n_dim_points) + " columns; the model has "
                + std::to_string(n_dim) + " inputs, one per column.");
}

// (n_post, n_dim) points for a posterior or its sample paths.
template <class Model>
F64ArrayC ensure_points(const Model& model, const py::handle& x_obj) {
    const F64ArrayC x_arr = ensure_array<F64ArrayC>(
            x_obj,
            2,
            "X_npost_ndim_mat",
            " Reshape to (n_post, 1) for a 1-D problem, or (1, n_dim) for a single point.");
    check_points_n_dim(x_arr, model.n_dim(), "X_npost_ndim_mat");
    return x_arr;
}

// (n_group, n_joint, n_dim) groups of points, for samples.
F64ArrayC ensure_group_points(const gpflash::GpPosterior& posterior, const py::handle& x_obj) {
    const F64ArrayC x_arr = ensure_array<F64ArrayC>(x_obj, 3, "X_ngroup_njoint_ndim_cube");
    check_points_n_dim(x_arr, posterior.n_dim(), "X_ngroup_njoint_ndim_cube");
    return x_arr;
}

// A 2-D array is (n_post, n_dim), one point per row; a 1-D one is a single point.
gpflash::PosteriorResult eval_posterior(
        const gpflash::GpPosterior& posterior, const py::handle& x_obj, const gpflash::PosteriorOptions& post_opts) {
    const F64ArrayC arr = F64ArrayC::ensure(x_obj);
    if (!arr) throw py::type_error("The query points must be convertible to a float64 array.");
    if (arr.ndim() == 1) {
        const arma::vec x_post_vec = vec_view(arr);
        return with_posterior_read([&] { return posterior.eval(x_post_vec, post_opts); });
    }
    if (arr.ndim() == 2) {
        check_points_n_dim(arr, posterior.n_dim(), "X_npost_ndim_mat");
        const arma::mat X_ndim_npost_mat = mat_view(arr);
        return with_posterior_read([&] { return posterior.eval(X_ndim_npost_mat, post_opts); });
    }
    throw py::value_error(
            "The query points must be 1-D (one point) or 2-D (n_post, n_dim); got " + std::to_string(arr.ndim())
            + " dimensions.");
}

// The groups' points, (n_group, n_joint, n_dim), or (n_post, n_dim) for one group, and the shared points: one set every
// group reads, (n_shared, n_dim), sets each read by n_group / n_set consecutive groups, (n_set, n_shared, n_dim), or
// None. The evaluation copies what it keeps.
gpflash::JointPosteriorEval eval_joint_posterior(
        const gpflash::GpPosterior& posterior,
        const py::handle& x_obj,
        const gpflash::JointPosteriorOptions& joint_post_opts,
        const py::object& x_shared_obj) {
    const F64ArrayC arr = F64ArrayC::ensure(x_obj);
    if (!arr) throw py::type_error("X_ngroup_njoint_ndim_cube must be convertible to a numeric array.");
    if (arr.ndim() != 2 && arr.ndim() != 3)
        throw py::value_error(
                "X_ngroup_njoint_ndim_cube must be 2-D, (n_post, n_dim) for one group, or 3-D, (n_group, n_joint, "
                "n_dim); got "
                + std::to_string(arr.ndim()) + " dimensions.");
    check_points_n_dim(arr, posterior.n_dim(), "X_ngroup_njoint_ndim_cube");

    arma::uword n_group = 1;
    if (arr.ndim() == 3) n_group = static_cast<arma::uword>(arr.shape(0));
    const arma::cube X_ndim_njoint_ngroup_cube(
            const_cast<double*>(arr.data()),
            static_cast<arma::uword>(arr.shape(arr.ndim() - 1)),
            static_cast<arma::uword>(arr.shape(arr.ndim() - 2)),
            n_group,
            /*copy_aux_mem=*/false,
            /*strict=*/true);

    if (x_shared_obj.is_none()) {
        const arma::mat X_shared_ndim_nshared_mat(X_ndim_njoint_ngroup_cube.n_rows, 0);
        return with_posterior_read([&] {
            return posterior.eval_joint_post(X_shared_ndim_nshared_mat, X_ndim_njoint_ngroup_cube, joint_post_opts);
        });
    }
    // The shared points, converted once, nested lists included: a 3-D array is sets of them, a 2-D one a single set.
    const F64ArrayC shared_arr = F64ArrayC::ensure(x_shared_obj);
    if (!shared_arr)
        throw py::type_error(
                "X_shared_nshared_ndim_mat, or the sets X_shared_nset_nshared_ndim_cube, must be convertible to a "
                "numeric array.");
    if (shared_arr.ndim() != 2 && shared_arr.ndim() != 3)
        throw py::value_error(
                "X_shared_nshared_ndim_mat must be 2-D (n_shared, n_dim), or X_shared_nset_nshared_ndim_cube 3-D "
                "(n_set, n_shared, n_dim); got "
                + std::to_string(shared_arr.ndim()) + " dimensions.");
    check_points_n_dim(shared_arr, posterior.n_dim(), "X_shared_nshared_ndim_mat");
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

// The gradient entry points read their derivative arrays in place too; the C++ copies nothing of them. C++ sees each
// group's d(obj)/d(cov) transposed, which gives the same gradient: only its symmetric part and trace enter it.

// calc_d_obj_d_x_post for NumPy arrays.
gpflash::JointPosteriorGrad calc_joint_post_d_obj_d_x_post(
        const gpflash::JointPosteriorEval& joint_post_eval,
        const py::handle& d_obj_d_mean_obj,
        const py::handle& d_obj_d_cov_obj) {
    const F64ArrayC d_obj_d_mean_arr =
            ensure_array<F64ArrayC>(d_obj_d_mean_obj, 2, "d_obj_d_mean_ngroup_ngrouppoint_mat");
    const F64ArrayC d_obj_d_cov_arr =
            ensure_array<F64ArrayC>(d_obj_d_cov_obj, 3, "d_obj_d_cov_ngroup_ngrouppoint_ngrouppoint_cube");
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
    const F64ArrayC d_obj_d_mean_arr =
            ensure_array<F64ArrayC>(d_obj_d_mean_obj, 2, "d_obj_d_mean_ngroup_ngrouppoint_mat");
    const F64ArrayC d_obj_d_cov_shared_arr =
            ensure_array<F64ArrayC>(d_obj_d_cov_shared_obj, 2, "d_obj_d_cov_shared_nshared_nshared_mat");
    const F64ArrayC d_obj_d_cov_shared_joint_arr = ensure_array<F64ArrayC>(
            d_obj_d_cov_shared_joint_obj, 3, "d_obj_d_cov_joint_shared_ngroup_njoint_nshared_cube");
    const F64ArrayC d_obj_d_cov_joint_arr =
            ensure_array<F64ArrayC>(d_obj_d_cov_joint_obj, 3, "d_obj_d_cov_joint_ngroup_njoint_njoint_cube");
    const F64ArrayC d_obj_d_cov_eta_arr = ensure_array<F64ArrayC>(d_obj_d_cov_eta_obj, 1, "d_obj_d_cov_eta_vec");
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

// ── A posterior's noise in a repr: the one variance, or that a vector gives them ─

std::string to_f_val_noise_repr(const double sig2_f_val, const arma::vec& sig2_f_val_vec) {
    if (!sig2_f_val_vec.is_empty()) return "sig2_f_val_vec=(n_train)";
    return py::cast<std::string>(py::str("sig2_f_val={}").format(sig2_f_val));
}

std::string to_f_grad_noise_repr(const double sig2_f_grad, const arma::vec& sig2_f_grad_vec) {
    if (!sig2_f_grad_vec.is_empty()) return "sig2_f_grad_vec=(n_der)";
    return py::cast<std::string>(py::str("sig2_f_grad={}").format(sig2_f_grad));
}

// The factory call that makes this prior, with the parameters its kind reads.
std::string to_hp_prior_repr(const gpflash::HpPrior& hp_prior) {
    py::str repr_str;
    switch (hp_prior.kind) {
        case gpflash::HpPriorKind::LogNormal:
            repr_str = py::str("HpPrior.log_normal(ln_mean={}, ln_stddev={})")
                               .format(hp_prior.ln_mean, hp_prior.ln_stddev);
            break;
        case gpflash::HpPriorKind::Gamma:
            repr_str =
                    py::str("HpPrior.gamma(concentration={}, rate={})").format(hp_prior.concentration, hp_prior.rate);
            break;
        case gpflash::HpPriorKind::HalfCauchy:
            repr_str = py::str("HpPrior.half_cauchy(scale={})").format(hp_prior.scale);
            break;
        case gpflash::HpPriorKind::Normal:
            repr_str = py::str("HpPrior.normal(mean={}, stddev={})").format(hp_prior.mean, hp_prior.stddev);
            break;
        case gpflash::HpPriorKind::None:
        case gpflash::HpPriorKind::End:
            repr_str = py::str("HpPrior()");
            break;
    }
    return py::cast<std::string>(repr_str);
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() =
            "GpFlash C++ bindings. Names follow the C++ interface, and arrays have one point per row;\n"
            "see the gpflash package for the GaussianProcess wrapper.";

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
            .value("Auto", gpflash::XSpreadMethod::Auto)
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
    m.def("_count_openblas_own_threads",
          &count_openblas_own_threads,
          "(OpenBLAS's threads, GpFlash's), where OpenBLAS runs threads of its own; (0, 0) for any other BLAS.");
    m.def("_make_build_info", &make_build_info, "How the module was built and what it loaded, for show_config.");

    // ── Kernels ──────────────────────────────────────────────────────────────
    m.def("parse_kernel_id",
          &gpflash::kernel::parse_kernel_id,
          py::arg("kernel_name"),
          "The KernelId for a name such as 'sq_exp'; raises InvalidInputError for an unknown one.");

    py::class_<gpflash::kernel::KernelFactor> kernel_factor(
            m, "KernelFactor", "One registered kernel in a KernelSpec, evaluated on some of the inputs.");
    kernel_factor.def_readonly("kernel_id", &gpflash::kernel::KernelFactor::kernel_id);
    def_array_ro(
            kernel_factor,
            "idx_dim_vec",
            &gpflash::kernel::KernelFactor::idx_dim_vec,
            "The inputs it reads, counted from 0; empty for every input.");
    kernel_factor.def_readonly(
            "idx_term",
            &gpflash::kernel::KernelFactor::idx_term,
            "The term it belongs to: the factors of a term are multiplied, and the terms added.");

    py::class_<gpflash::KernelSpec> kernel_spec(
            m,
            "KernelSpec",
            "A model's kernel: one of the registered kernels, on every input or on those dims names, or with + and * a "
            "sum of products of them.\n\n"
            "    KernelSpec('matern_5_2', dims=[0, 1]) + KernelSpec('sq_exp', dims=[2]) * KernelSpec('periodic')\n\n"
            "Each kernel has length scales of its own, and each term after the first a weight relative to the first, "
            "all fitted. A product takes single terms only: write (A + B) * C as A * C + B * C.");
    kernel_spec.def(
            py::init([](const KernelSpecLike& kernel, const py::none&) { return to_kernel_spec(kernel); }),
            py::arg("kernel"),
            py::arg("dims") = py::none(),
            "The kernel, a name, a KernelId or a KernelSpec, on every input.");
    kernel_spec.def(
            py::init(py::overload_cast<const KernelSpecLike&, const std::vector<int>&>(&to_kernel_spec)),
            py::arg("kernel"),
            py::arg("dims"),
            "The kernel on the inputs dims alone, counted from 0, in ascending order.");
    kernel_spec.def(py::self + py::self);
    kernel_spec.def(py::self * py::self);
    kernel_spec.def(py::self == py::self);
    kernel_spec.def(py::self == gpflash::KernelId());
    kernel_spec.def("__hash__", [](const gpflash::KernelSpec& spec) {
        return py::hash(py::str(gpflash::kernel::to_kernel_name(spec)));
    });
    kernel_spec.def("__repr__", &to_kernel_spec_repr);
    kernel_spec.def(
            "is_sum_of_products",
            &gpflash::KernelSpec::is_sum_of_products,
            "False for one kernel on every input, True for any other, one kernel on some of them included.");
    kernel_spec.def(
            "kernel_id",
            &gpflash::KernelSpec::kernel_id,
            "The one kernel. Raises for a sum of products, which no one KernelId names.");
    kernel_spec.def(
            "kern_factor_vec",
            &gpflash::KernelSpec::kern_factor_vec,
            "Every kernel in it, in the order written. Those with the same idx_term are multiplied together.");
    kernel_spec.def("n_term", &gpflash::KernelSpec::n_term, "The number of terms added together.");
    def_copy_protocol(kernel_spec);
    // scikit-learn's parallel searches pickle a regressor with its kernel.
    kernel_spec.def(py::pickle(
            [](const gpflash::KernelSpec& spec) {
                return py::make_tuple(arma::conv_to<std::vector<arma::u64>>::from(
                        gpflash::cache::detail::to_kern_term_code_vec(spec)));
            },
            [](const py::tuple& state) {
                return gpflash::cache::detail::to_kernel_spec(
                        arma::u64_vec(state[0].cast<std::vector<arma::u64>>()), "KernelSpec");
            }));

    m.def(
            "kernel_name",
            [](const KernelSpecLike& kernel) { return gpflash::kernel::to_kernel_name(to_kernel_spec(kernel)); },
            py::arg("kernel_spec"),
            "The kernel's name, such as 'matern_5_2', or 'matern_5_2[0,1] + sq_exp[2] * periodic[0]' for a sum of "
            "products.");
    m.def(
            "n_hp_kern_extra",
            [](const KernelSpecLike& kernel, const int n_dim) {
                return gpflash::kernel::make_model_kernel(to_kernel_spec(kernel), n_dim)->n_hp_kern_extra(n_dim);
            },
            py::arg("kernel_spec"),
            py::arg("n_dim"),
            "How many entries HpVal.hp_kern_extra_vec holds for this kernel in n_dim dimensions, over all the factors "
            "of a sum of products.");
    m.def(
            "calc_idx_dim_of_hp_gamma_vec",
            [](const KernelSpecLike& kernel, const int n_dim) {
                return to_numpy(gpflash::kernel::make_model_kernel(to_kernel_spec(kernel), n_dim)
                                        ->calc_idx_dim_of_hp_gamma_vec(n_dim));
            },
            py::arg("kernel_spec"),
            py::arg("n_dim"),
            "(n_hp_gamma) the input each entry of HpVal.hp_gamma_vec scales: every input once for one kernel, and for "
            "a sum of products each factor's inputs in turn.");

    // ── Inputs ───────────────────────────────────────────────────────────────
    py::class_<gpflash::TrainingData> training_data(m, "TrainingData", "What was measured. Fixed for a fit.");
    training_data.def(py::init<>());
    training_data.def(py::init<const gpflash::TrainingData&>(), "A copy.");
    def_array_rw(
            training_data,
            "X_ntrain_ndim_mat",
            &gpflash::TrainingData::X_ndim_ntrain_mat,
            "(n_train, n_dim) training points, one per row.");
    def_array_rw(
            training_data,
            "f_val_train_vec",
            &gpflash::TrainingData::f_val_train_vec,
            "(n_train) values of the target function at those points.");
    def_noise_rw(
            training_data,
            "sig2_f_val",
            &gpflash::TrainingData::sig2_f_val,
            "The noise variance on the values: 0, the default, for noise-free data, a known variance, a 1-D array of "
            "known variances, one per point, or 'estimate' for the fit to estimate one.");
    def_array_rw(
            training_data,
            "f_grad_train_ntrainwder_nder_mat",
            &gpflash::TrainingData::f_grad_train_nder_ntrainwder_mat,
            "(n_train_w_der, n_der) gradients of the target function, one point per row: (n_train, n_dim) "
            "unless a list or a count says otherwise. Empty for a gradient-free model.");
    def_idx_vec_rw(
            training_data,
            "idx_train_w_der_vec",
            &gpflash::TrainingData::idx_train_w_der_vec,
            "(n_train_w_der) the points with derivatives, as rows of X_ntrain_ndim_mat, one per row of "
            "f_grad_train_ntrainwder_nder_mat. In any order; empty, the default, for all.");
    def_idx_vec_rw(
            training_data,
            "idx_dim_w_der_vec",
            &gpflash::TrainingData::idx_dim_w_der_vec,
            "(n_der) the inputs with derivatives, as columns of X_ntrain_ndim_mat, one per column of "
            "f_grad_train_ntrainwder_nder_mat. In any order; empty, the default, for all.");
    training_data.def_readwrite(
            "n_train_w_der",
            &gpflash::TrainingData::n_train_w_der,
            "Short for an idx_train_w_der_vec of the first n_train_w_der points; 0, the default, leaves it unset.");
    training_data.def_readwrite(
            "n_der",
            &gpflash::TrainingData::n_der,
            "Short for an idx_dim_w_der_vec of the first n_der inputs; 0, the default, leaves it unset.");
    def_noise_rw(
            training_data,
            "sig2_f_grad",
            &gpflash::TrainingData::sig2_f_grad,
            "The noise variance on the gradient data, as sig2_f_val; an array has one entry per column of "
            "f_grad_train_ntrainwder_nder_mat. Must be 0 without gradient data.");
    training_data.def("__repr__", [](const gpflash::TrainingData& data) {
        std::string f_grad_str;
        if (gpflash::has_f_grad_train(data)) {
            if (!data.idx_train_w_der_vec.is_empty()) f_grad_str += ", idx_train_w_der_vec=(n_train_w_der)";
            if (!data.idx_dim_w_der_vec.is_empty()) f_grad_str += ", idx_dim_w_der_vec=(n_der)";
            if (data.n_train_w_der > 0) f_grad_str += ", n_train_w_der=" + std::to_string(data.n_train_w_der);
            if (data.n_der > 0) f_grad_str += ", n_der=" + std::to_string(data.n_der);
            f_grad_str += ", " + to_noise_repr("sig2_f_grad", data.sig2_f_grad, "(n_der)");
        }
        return py::str("TrainingData(n_dim={}, n_train={}, {}{})")
                .format(data.X_ndim_ntrain_mat.n_rows,
                        data.X_ndim_ntrain_mat.n_cols,
                        to_noise_repr("sig2_f_val", data.sig2_f_val, "(n_train)"),
                        f_grad_str);
    });

    py::class_<gpflash::HpVal> hp_val(m, "HpVal", "The hyperparameters.");
    hp_val.def(py::init<>());
    hp_val.def(py::init<const gpflash::HpVal&>(), "A copy.");
    hp_val.def_readwrite("hp_sig2_k", &gpflash::HpVal::hp_sig2_k, "Signal variance; negative means unset.");
    hp_val.def_readwrite(
            "hp_sig2_f_val",
            &gpflash::HpVal::hp_sig2_f_val,
            "Estimated noise variance on the values, set only when TrainingData.sig2_f_val is 'estimate'; negative "
            "means unset.");
    hp_val.def_readwrite(
            "hp_sig2_f_grad",
            &gpflash::HpVal::hp_sig2_f_grad,
            "Estimated noise variance on the gradient data, set only when TrainingData.sig2_f_grad is 'estimate'; "
            "negative means "
            "unset.");
    def_array_rw(
            hp_val,
            "hp_gamma_vec",
            &gpflash::HpVal::hp_gamma_vec,
            "(n_dim) inverse length scales, or inverse periods for Periodic; for a sum of products of kernels one per "
            "input of each factor, in the order calc_idx_dim_of_hp_gamma_vec gives.");
    def_array_rw(
            hp_val,
            "hp_kern_extra_vec",
            &gpflash::HpVal::hp_kern_extra_vec,
            "(n_hp_kern_extra) the kernel's extra hyperparameters, or empty.");
    def_array_rw(
            hp_val,
            "hp_kern_weight_vec",
            &gpflash::HpVal::hp_kern_weight_vec,
            "(n_term - 1) for a sum of products of kernels, the weight of each term after the first, whose weight is "
            "1; empty otherwise.");
    // The noise variance on the gradients and the term weights appear only where the model has them.
    hp_val.def("__repr__", [](const gpflash::HpVal& hp) {
        py::str repr_str = py::str("HpVal(hp_sig2_k={}, hp_sig2_f_val={}").format(hp.hp_sig2_k, hp.hp_sig2_f_val);
        if (hp.hp_sig2_f_grad >= 0.0) repr_str = repr_str + py::str(", hp_sig2_f_grad={}").format(hp.hp_sig2_f_grad);
        repr_str = repr_str
                + py::str(", hp_gamma_vec={}, hp_kern_extra_vec={}")
                          .format(to_numpy(hp.hp_gamma_vec).attr("tolist")(),
                                  to_numpy(hp.hp_kern_extra_vec).attr("tolist")());
        if (!hp.hp_kern_weight_vec.is_empty())
            repr_str = repr_str
                    + py::str(", hp_kern_weight_vec={}").format(to_numpy(hp.hp_kern_weight_vec).attr("tolist")());
        return repr_str + py::str(")");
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
    model_options.def_property(
            "kernel_spec",
            [](const gpflash::ModelOptions& model_opts) { return model_opts.kernel_spec; },
            [](gpflash::ModelOptions& model_opts, const KernelSpecLike& kernel) {
                model_opts.kernel_spec = to_kernel_spec(kernel);
            },
            "The kernel: a KernelSpec, or a KernelId or a name such as 'sq_exp' for one kernel on every input.");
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
    def_array_rw(
            model_options,
            "mean_model_power_nterm_ndim_mat",
            &gpflash::ModelOptions::mean_model_power_ndim_nterm_mat,
            "(n_term, n_dim) further mean model basis functions, one per row: the product of every x_d to the power "
            "in column d, each 0 to MEAN_MODEL_DEGREE_MAX. Empty for none.");
    def_array_rw(
            model_options,
            "hp_beta_fixed_vec",
            &gpflash::ModelOptions::hp_beta_fixed_vec,
            "(n_basis) the mean model weights, held at these values: the constant's, those of the nonzero degrees in "
            "the order of the inputs, then those of the products. Empty, the default, to solve them.");
    model_options.def_readwrite("mean_model_eig_max_ub_method", &gpflash::ModelOptions::mean_model_eig_max_ub_method);
    model_options.def_readwrite("symmetry_spec", &gpflash::ModelOptions::symmetry_spec);

    py::class_<gpflash::HpPrior> hp_prior(m, "HpPrior", "A prior on every component of one hyperparameter block.");
    hp_prior.def(py::init<>());
    hp_prior.def(py::init<const gpflash::HpPrior&>(), "A copy.");
    hp_prior.def_static(
            "log_normal",
            &gpflash::HpPrior::log_normal,
            py::arg("ln_mean"),
            py::arg("ln_stddev"),
            "The logarithm of the quantity is normal, with this mean and standard deviation.");
    hp_prior.def_static(
            "gamma",
            &gpflash::HpPrior::gamma,
            py::arg("concentration"),
            py::arg("rate"),
            "The quantity is gamma, with this shape and rate.");
    hp_prior.def_static(
            "half_cauchy", &gpflash::HpPrior::half_cauchy, py::arg("scale"), "The quantity is half-Cauchy.");
    hp_prior.def_static(
            "normal",
            &gpflash::HpPrior::normal,
            py::arg("mean"),
            py::arg("stddev"),
            "The quantity is normal, with this mean and standard deviation.");
    hp_prior.def("__repr__", &to_hp_prior_repr);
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

    py::class_<gpflash::HpBlockOptions> hp_block_options(
            m, "HpBlockOptions", "How the fit treats one block of hyperparameters, such as OptzOptions.hp_gamma.");
    def_broadcast_vec_rw(
            hp_block_options,
            "fixed_val_vec",
            &gpflash::HpBlockOptions::fixed_val_vec,
            "The absolute values, > 0, that the fixed components are held at: a number, or one entry per "
            "component (or per entry of idx_fixed_vec). Empty, the default, fixes none.");
    def_idx_vec_rw(
            hp_block_options,
            "idx_fixed_vec",
            &gpflash::HpBlockOptions::idx_fixed_vec,
            "Which components are fixed, counted from 0, in the order of fixed_val_vec: idx_fixed_vec = [2] with "
            "fixed_val_vec = [0.5] fixes the third alone. Empty, the default: fixed_val_vec fixes all of them.");
    def_broadcast_vec_rw(
            hp_block_options,
            "lb_vec",
            &gpflash::HpBlockOptions::lb_vec,
            "The lower bound, > 0: a number or one entry per component.");
    def_broadcast_vec_rw(
            hp_block_options,
            "ub_vec",
            &gpflash::HpBlockOptions::ub_vec,
            "The upper bound, > lb_vec: a number or one entry per component.");
    def_broadcast_vec_rw(
            hp_block_options,
            "init_val_vec",
            &gpflash::HpBlockOptions::init_val_vec,
            "The default start, > 0: a number or one entry per component. Empty, for hp_gamma alone, starts from the "
            "spread of the inputs.");
    hp_block_options.def_readwrite(
            "prior",
            &gpflash::HpBlockOptions::prior,
            "The prior on each component, in absolute units; for hp_gamma, set OptzOptions.length_scale_prior "
            "instead.");

    py::class_<gpflash::LocalOptzOptions> local_optz_options(
            m, "LocalOptzOptions", "The algorithm and stopping criteria of each optimization.");
    local_optz_options.def_readwrite("algorithm", &gpflash::LocalOptzOptions::algorithm);
    local_optz_options.def_readwrite("rel_step_tol", &gpflash::LocalOptzOptions::rel_step_tol);
    local_optz_options.def_readwrite("rel_obj_tol", &gpflash::LocalOptzOptions::rel_obj_tol);
    local_optz_options.def_readwrite("max_evals", &gpflash::LocalOptzOptions::max_evals);

    py::class_<gpflash::OptzOptions> optz_options(m, "OptzOptions", "How the hyperparameters are fitted.");
    optz_options.def(py::init<>());
    optz_options.def(py::init<const gpflash::OptzOptions&>(), "A copy.");
    optz_options.def_readwrite("model_options", &gpflash::OptzOptions::model_options);
    optz_options.def_readwrite(
            "hp_gamma", &gpflash::OptzOptions::hp_gamma, "The inverse length scales, one per input a kernel reads.");
    optz_options.def_readwrite(
            "length_scale_prior",
            &gpflash::OptzOptions::length_scale_prior,
            "The prior on each length scale 1 / hp_gamma.");
    optz_options.def_readwrite(
            "hp_kern_extra", &gpflash::OptzOptions::hp_kern_extra, "The kernel's extras, n_hp_kern_extra components.");
    optz_options.def_readwrite(
            "hp_kern_weight",
            &gpflash::OptzOptions::hp_kern_weight,
            "The weights of a sum's terms after the first, relative to it.");
    optz_options.def_readwrite(
            "scale_variance_bounds_by_residual_var",
            &gpflash::OptzOptions::scale_variance_bounds_by_residual_var,
            "Whether lb_vec, ub_vec and init_val_vec of the variances are multiples of the data's own variance (the "
            "default) or "
            "absolute.");
    optz_options.def_readwrite("hp_sig2_k", &gpflash::OptzOptions::hp_sig2_k, "The signal variance.");
    optz_options.def_readwrite(
            "hp_sig2_f_val",
            &gpflash::OptzOptions::hp_sig2_f_val,
            "The noise variance on the values, read when it is estimated.");
    optz_options.def_readwrite(
            "hp_sig2_f_grad",
            &gpflash::OptzOptions::hp_sig2_f_grad,
            "The noise variance on the gradients, read when it is estimated.");
    optz_options.def_readwrite(
            "n_ind_optz",
            &gpflash::OptzOptions::n_ind_optz,
            "The number of optimizations, the best kept: 1, the default, from the default start, and the rest from "
            "Latin-hypercube samples.");
    optz_options.def_readwrite("hypercube_sampling_seed", &gpflash::OptzOptions::hypercube_sampling_seed);
    optz_options.def_readwrite(
            "n_sampled_start_candidate",
            &gpflash::OptzOptions::n_sampled_start_candidate,
            "> 0 scores hp_val_init_struct if set, the default start and this many sampled candidates by the fit's "
            "objective (the MLL, plus the log prior when one is set), and starts the one solve from the best. Refused "
            "with n_ind_optz > 1 or without use_bounds.");
    optz_options.def_readwrite("max_parallel_ind_optz", &gpflash::OptzOptions::max_parallel_ind_optz);
    optz_options.def_readwrite(
            "n_ind_optz_at_once",
            &gpflash::OptzOptions::n_ind_optz_at_once,
            "How many of the n_ind_optz optimizations run at once, on one thread each. 1, the default, runs them one "
            "after another, each on every thread. More is often faster, but each further one takes an n_row by n_row "
            "matrix of memory.");
    optz_options.def_readwrite(
            "local_optz", &gpflash::OptzOptions::local_optz, "The algorithm and stopping criteria of each one.");
    optz_options.def_readwrite("use_bounds", &gpflash::OptzOptions::use_bounds);
    optz_options.def_readwrite(
            "x_spread_method",
            &gpflash::OptzOptions::x_spread_method,
            "Search hp_gamma relative to each input dimension's spread s_d: its bounds are then multiples of 1 / s_d, "
            "its start 1 / s_d, and length_scale_prior on the length scale in units of s_d. Results stay in the "
            "inputs' units. Auto, the default, is StdDev, or None_ once hp_gamma's bounds or start or "
            "length_scale_prior are set.");
    def_broadcast_vec_rw(
            optz_options,
            "x_scale_vec",
            &gpflash::OptzOptions::x_scale_vec,
            "A number or n_dim entries, > 0: the spread s_d given, in place of an x_spread_method. Empty: none.");
    optz_options.def_readwrite(
            "hp_val_init_struct",
            &gpflash::OptzOptions::hp_val_init_struct,
            "Where the first optimization starts, in absolute units; a default HpVal means the default start.");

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
            "include_noise",
            &gpflash::PosteriorOptions::include_noise,
            "Give the variance of a new measurement, the target function's plus the model's noise variance, rather "
            "than the target function's. The mean and the gradients are the same. Refused where the noise was given "
            "per training point.");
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
    posterior_sample_options.def_readwrite(
            "include_noise",
            &gpflash::PosteriorSampleOptions::include_noise,
            "Sample new measurements, with their noise, rather than the target function, as PosteriorOptions does.");
    def_copy_protocol(posterior_sample_options);

    py::class_<gpflash::SamplePathOptions> sample_path_options(
            m, "SamplePathOptions", "How GpPosterior.make_sample_paths draws its paths.");
    sample_path_options.def(py::init<>());
    sample_path_options.def(py::init<const gpflash::SamplePathOptions&>(), "A copy.");
    sample_path_options.def_readwrite(
            "n_fourier_term",
            &gpflash::SamplePathOptions::n_fourier_term,
            "Random Fourier features in each path's prior draw, for each term of a sum of kernels; the paths' "
            "covariance error is of order "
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
    joint_posterior_options.def_readwrite(
            "include_noise",
            &gpflash::JointPosteriorOptions::include_noise,
            "Add the noise variance to each covariance's diagonal, for new measurements, as PosteriorOptions does.");

    // ── Results ──────────────────────────────────────────────────────────────
    py::class_<gpflash::MllHpGrad> mll_hp_grad(m, "MllHpGrad", "The MLL's derivative per hyperparameter.");
    def_array_ro(
            mll_hp_grad, "d_mll_d_hp_gamma_vec", &gpflash::MllHpGrad::d_mll_d_hp_gamma_vec, "As HpVal.hp_gamma_vec.");
    def_array_ro(
            mll_hp_grad,
            "d_mll_d_hp_kern_extra_vec",
            &gpflash::MllHpGrad::d_mll_d_hp_kern_extra_vec,
            "(n_hp_kern_extra), or empty.");
    def_array_ro(
            mll_hp_grad,
            "d_mll_d_hp_kern_weight_vec",
            &gpflash::MllHpGrad::d_mll_d_hp_kern_weight_vec,
            "(n_term - 1) for a sum of products of kernels, or empty.");
    mll_hp_grad.def_readonly("d_mll_d_hp_sig2_k", &gpflash::MllHpGrad::d_mll_d_hp_sig2_k);
    mll_hp_grad.def_readonly("d_mll_d_hp_sig2_f_val", &gpflash::MllHpGrad::d_mll_d_hp_sig2_f_val);
    mll_hp_grad.def_readonly("d_mll_d_hp_sig2_f_grad", &gpflash::MllHpGrad::d_mll_d_hp_sig2_f_grad);
    def_array_ro(
            mll_hp_grad,
            "d_mll_d_metric_ndim_ndim_mat",
            &gpflash::MllHpGrad::d_mll_d_metric_ndim_ndim_mat,
            "(n_dim, n_dim) from eval_mll_with_metric_grad, or empty.");

    py::class_<gpflash::MllResult> mll_result(m, "MllResult", "What eval_mll returns.");
    mll_result.def_readonly("mll", &gpflash::MllResult::mll);
    def_array_ro(mll_result, "hp_beta_vec", &gpflash::MllResult::hp_beta_vec, "(n_basis) mean model weights.");
    mll_result.def_readonly("hp_sig2_k_from_closed_form", &gpflash::MllResult::hp_sig2_k_from_closed_form);
    mll_result.def_readonly(
            "hp_sig2_k",
            &gpflash::MllResult::hp_sig2_k,
            "The signal variance the MLL is at: solved in closed form, or the one given.");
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
            "As HpVal.hp_gamma_vec, 1 or 0; 0 at a fixed component.");
    def_array_ro(
            hp_at_bound,
            "hp_kern_extra_at_bound_vec",
            &gpflash::HpAtBound::hp_kern_extra_at_bound_vec,
            "(n_hp_kern_extra), 1 or 0; 0 at a fixed component; empty when the kernel has no extras.");
    def_array_ro(
            hp_at_bound,
            "hp_kern_weight_at_bound_vec",
            &gpflash::HpAtBound::hp_kern_weight_at_bound_vec,
            "(n_term - 1), 1 or 0; 0 at a fixed weight; empty without a sum of products of kernels.");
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
            "Whether hp_sig2_k.fixed_val_vec held hp_sig2_k; pass it as eval_mll's is_hp_sig2_k_fixed to reproduce the "
            "fit.");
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
            "d_mean_post_d_x_post_npost_ndim_mat",
            &gpflash::PosteriorResult::d_mean_post_d_x_post_ndim_npost_mat,
            "(n_post, n_dim), or empty.");
    def_array_ro(
            posterior_result,
            "d_var_post_d_x_post_npost_ndim_mat",
            &gpflash::PosteriorResult::d_var_post_d_x_post_ndim_npost_mat,
            "(n_post, n_dim), or empty.");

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
            "d_path_val_d_x_post_npost_ndim_mat",
            &gpflash::SamplePathResult::d_path_val_d_x_post_ndim_npost_mat,
            "(n_post, n_dim), or empty unless return_grad.");

    py::class_<gpflash::JointPosteriorResult> joint_post_result(
            m, "JointPosteriorResult", "What GpPosterior.eval_joint_post computes.");
    def_array_ro(
            joint_post_result,
            "mean_ngroup_ngrouppoint_mat",
            &gpflash::JointPosteriorResult::mean_ngrouppoint_ngroup_mat,
            "(n_group, n_shared + n_joint), row g the means of group g.");
    def_array_ro(
            joint_post_result,
            "cov_ngroup_ngrouppoint_ngrouppoint_cube",
            &gpflash::JointPosteriorResult::cov_ngrouppoint_ngrouppoint_ngroup_cube,
            "(n_group, n_shared + n_joint, n_shared + n_joint), entry g group g's covariance; empty with "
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
            "cov_joint_shared_ngroup_njoint_nshared_cube",
            &gpflash::JointPosteriorResult::cov_shared_joint_nshared_njoint_ngroup_cube,
            "With return_cov_blocks: (n_group, n_joint, n_shared), each group's joint-by-shared block.");
    def_array_ro(
            joint_post_result,
            "cov_joint_ngroup_njoint_njoint_cube",
            &gpflash::JointPosteriorResult::cov_joint_njoint_njoint_ngroup_cube,
            "With return_cov_blocks: (n_group, n_joint, n_joint), each group's joint block.");

    py::class_<gpflash::JointPosteriorGrad> joint_post_grad(
            m, "JointPosteriorGrad", "An objective's derivative with respect to the joint posterior's query points.");
    def_array_ro(
            joint_post_grad,
            "d_obj_d_x_shared_nshared_ndim_mat",
            &gpflash::JointPosteriorGrad::d_obj_d_x_shared_ndim_nshared_mat,
            "(n_shared n_set, n_dim), each set's summed over the groups that read it, set s in rows from s n_shared "
            "on.");
    def_array_ro(
            joint_post_grad,
            "d_obj_d_x_post_ngroup_njoint_ndim_cube",
            &gpflash::JointPosteriorGrad::d_obj_d_x_post_ndim_njoint_ngroup_cube,
            "(n_group, n_joint, n_dim), each group's joint points.");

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
            py::arg("d_obj_d_mean_ngroup_ngrouppoint_mat"),
            py::arg("d_obj_d_cov_ngroup_ngrouppoint_ngrouppoint_cube"),
            "An objective's derivative with respect to the query points, shared and joint, from its derivatives with "
            "respect to the means, (n_group, n_group_point), and the covariances, (n_group, n_group_point, "
            "n_group_point).");
    joint_post_eval.def(
            "calc_d_obj_d_x_post_blocks",
            &calc_joint_post_d_obj_d_x_post_blocks,
            py::arg("d_obj_d_mean_ngroup_ngrouppoint_mat"),
            py::arg("d_obj_d_cov_shared_nshared_nshared_mat"),
            py::arg("d_obj_d_cov_joint_shared_ngroup_njoint_nshared_cube"),
            py::arg("d_obj_d_cov_joint_ngroup_njoint_njoint_cube"),
            py::arg("d_obj_d_cov_eta_vec"),
            "An objective's derivative with respect to the query points, for an evaluation with return_cov_blocks, "
            "from its derivatives with respect to the means, the shared block, each joint-by-shared block (which "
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
    post_model_info.def_property_readonly(
            "kernel_spec",
            [](const gpflash::cache::PosteriorModelInfo& info) { return info.kernel_spec; },
            "The kernel.");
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
            "(n_der) the noise variances per input the fit used, where those were given; empty otherwise.");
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
        return py::str("PosteriorModelInfo(kernel={}, mll={}, {}{}, cond_max={})")
                .format(gpflash::kernel::to_kernel_name(info.kernel_spec),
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
            "Whether the file holds what the mean model variance reads; False without solved mean model weights, "
            "without the variance data, and for a file of format 1.0 or saved again from one.");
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
            "n_mean_model_term",
            &gpflash::cache::CacheInfo::n_mean_model_term,
            "The rows of ModelOptions.mean_model_power_nterm_ndim_mat.");
    cache_info.def_readonly(
            "has_fixed_mean_model_weights",
            &gpflash::cache::CacheInfo::has_fixed_mean_model_weights,
            "Whether the mean model weights were given (ModelOptions.hp_beta_fixed_vec) rather than solved.");
    cache_info.def_readonly(
            "has_f_grad", &gpflash::cache::CacheInfo::has_f_grad, "True for a gradient-enhanced model's file.");
    cache_info.def_readonly(
            "n_train_w_der",
            &gpflash::cache::CacheInfo::n_train_w_der,
            "The points with derivatives: n_train where all have them, 0 for a gradient-free model.");
    cache_info.def_readonly(
            "n_der",
            &gpflash::cache::CacheInfo::n_der,
            "The inputs with derivatives: n_dim where all have them, 0 for a gradient-free model.");
    cache_info.def_readonly(
            "has_idx_train_w_der_vec",
            &gpflash::cache::CacheInfo::has_idx_train_w_der_vec,
            "Whether the points with derivatives were listed (TrainingData.idx_train_w_der_vec) and are not simply the "
            "first ones in order.");
    cache_info.def_readonly(
            "has_idx_dim_w_der_vec",
            &gpflash::cache::CacheInfo::has_idx_dim_w_der_vec,
            "Whether the inputs with derivatives were listed (TrainingData.idx_dim_w_der_vec) and are not simply the "
            "first ones in order.");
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
    m.def("peek_kernel_spec",
          &gpflash::cache::peek_kernel_spec,
          py::arg("path"),
          py::call_guard<ComputeScope>(),
          "The kernel a cache file was written with.");
    m.def(
            "calc_default_cache_path",
            [](const KernelSpecLike& kernel, const gpflash::TrainingData& train_data, const std::string& directory) {
                return gpflash::cache::calc_default_cache_path(to_kernel_spec(kernel), train_data, directory);
            },
            py::arg("kernel_spec"),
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
                        const F64ArrayC x_arr = ensure_points(paths, x_obj);
                        arma::mat path_val_npost_npath_mat;
                        {
                            const ComputeScope compute_scope;
                            path_val_npost_npath_mat = paths.eval(mat_view(x_arr));
                        }
                        return samples_to_numpy(path_val_npost_npath_mat);
                    },
                    py::arg("X_npost_ndim_mat"),
                    "Every path at the (n_post, n_dim) points, (n_post, n_path).")
            .def(
                    "eval_paired",
                    [](const gpflash::PosteriorSamplePaths& paths,
                       const py::handle& x_obj,
                       const py::handle& idx_obj,
                       const bool return_grad) {
                        const F64ArrayC x_arr = ensure_points(paths, x_obj);
                        const arma::uvec idx_path_vec = from_numpy<arma::uvec>(idx_obj, "idx_path_vec");
                        const ComputeScope compute_scope;
                        return paths.eval_paired(mat_view(x_arr), idx_path_vec, return_grad);
                    },
                    py::arg("X_npost_ndim_mat"),
                    py::arg("idx_path_vec"),
                    py::arg("return_grad") = false,
                    "Point p of the (n_post, n_dim) points on path idx_path_vec[p], and with return_grad the "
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
                 py::arg("X_npost_ndim_mat"),
                 py::arg_v("post_opts", gpflash::PosteriorOptions(), "PosteriorOptions()"),
                 "Query at (n_post, n_dim) points, one per row, or at one 1-D point.")
            .def("eval_joint_post",
                 &eval_joint_posterior,
                 py::arg("X_ngroup_njoint_ndim_cube"),
                 py::arg_v("joint_post_opts", gpflash::JointPosteriorOptions(), "JointPosteriorOptions()"),
                 py::arg("X_shared_nshared_ndim_mat") = py::none(),
                 py::keep_alive<0, 1>(),
                 "The joint posterior of each group of points. X_ngroup_njoint_ndim_cube is (n_group, n_joint, n_dim), "
                 "or 2-D (n_post, n_dim) for one group. X_shared_nshared_ndim_mat, if given, leads every group: "
                 "(n_shared, n_dim), or (n_set, n_shared, n_dim) sets, group g led by set g // (n_group // n_set).")
            .def(
                    "calc_sample_post_mat",
                    [](const gpflash::GpPosterior& posterior,
                       const py::handle& x_obj,
                       const int n_sample,
                       const std::uint64_t seed,
                       const gpflash::PosteriorSampleOptions& post_sample_opts) {
                        const F64ArrayC x_arr = ensure_points(posterior, x_obj);
                        const arma::mat sample_mat = with_posterior_read([&] {
                            return posterior.calc_sample_post_mat(mat_view(x_arr), n_sample, seed, post_sample_opts);
                        });
                        return samples_to_numpy(sample_mat);
                    },
                    py::arg("X_npost_ndim_mat"),
                    py::arg("n_sample"),
                    py::arg("seed") = 0,
                    py::arg_v("post_sample_opts", gpflash::PosteriorSampleOptions(), "PosteriorSampleOptions()"),
                    "n_sample joint samples of the target function at the (n_post, n_dim) points, (n_post, n_sample). "
                    "The same seed gives the same standard normals on every platform, so the samples agree up to "
                    "rounding.")
            .def(
                    "calc_sample_post_mat",
                    [](const gpflash::GpPosterior& posterior,
                       const py::handle& x_obj,
                       const py::handle& std_normal_obj,
                       const gpflash::PosteriorSampleOptions& post_sample_opts) {
                        const F64ArrayC x_arr = ensure_points(posterior, x_obj);
                        const arma::mat std_normal_npost_nsample_mat =
                                same_axes_from_numpy(std_normal_obj, "std_normal_npost_nsample_mat");
                        const arma::mat sample_mat = with_posterior_read([&] {
                            return posterior.calc_sample_post_mat(
                                    mat_view(x_arr), std_normal_npost_nsample_mat, post_sample_opts);
                        });
                        return samples_to_numpy(sample_mat);
                    },
                    py::arg("X_npost_ndim_mat"),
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
                        const F64ArrayC x_arr = ensure_group_points(posterior, x_obj);
                        const arma::cube sample_cube = with_posterior_read([&] {
                            return posterior.calc_sample_post_cube(cube_view(x_arr), n_sample, seed, post_sample_opts);
                        });
                        return samples_to_numpy(sample_cube);
                    },
                    py::arg("X_ngroup_njoint_ndim_cube"),
                    py::arg("n_sample"),
                    py::arg("seed") = 0,
                    py::arg_v("post_sample_opts", gpflash::PosteriorSampleOptions(), "PosteriorSampleOptions()"),
                    "n_sample samples of the target function at each group of (n_group, n_joint, n_dim) points, joint "
                    "within a group, (n_group, n_joint, n_sample).")
            .def(
                    "calc_sample_post_cube",
                    [](const gpflash::GpPosterior& posterior,
                       const py::handle& x_obj,
                       const py::handle& std_normal_obj,
                       const gpflash::PosteriorSampleOptions& post_sample_opts) {
                        const F64ArrayC x_arr = ensure_group_points(posterior, x_obj);
                        const arma::cube std_normal_njoint_nsample_ngroup_cube =
                                samples_from_numpy_cube(std_normal_obj, "std_normal_ngroup_njoint_nsample_cube");
                        const arma::cube sample_cube = with_posterior_read([&] {
                            return posterior.calc_sample_post_cube(
                                    cube_view(x_arr), std_normal_njoint_nsample_ngroup_cube, post_sample_opts);
                        });
                        return samples_to_numpy(sample_cube);
                    },
                    py::arg("X_ngroup_njoint_ndim_cube"),
                    py::arg("std_normal_ngroup_njoint_nsample_cube"),
                    py::arg_v("post_sample_opts", gpflash::PosteriorSampleOptions(), "PosteriorSampleOptions()"),
                    "The same from given standard normals, (n_group, n_joint, n_sample).")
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
                        const F64ArrayC x_arr = ensure_points(posterior, x_obj);
                        return with_posterior_read([&] { return posterior.eval_prior(mat_view(x_arr)); });
                    },
                    py::arg("X_npost_ndim_mat"),
                    "The prior at the (n_post, n_dim) points: the mean model, and sigma_k^2 times the kernel.")
            .def("n_train", locked_getter(&gpflash::GpPosterior::n_train))
            .def("n_dim", locked_getter(&gpflash::GpPosterior::n_dim))
            .def("n_feature", locked_getter(&gpflash::GpPosterior::n_feature))
            .def("hp_gamma_vec", locked_array_getter(&gpflash::GpPosterior::hp_gamma_vec))
            .def("hp_kern_extra_vec", locked_array_getter(&gpflash::GpPosterior::hp_kern_extra_vec))
            .def("hp_kern_weight_vec", locked_array_getter(&gpflash::GpPosterior::hp_kern_weight_vec))
            .def("hp_beta_vec", locked_array_getter(&gpflash::GpPosterior::hp_beta_vec))
            .def("hp_sig2_k", locked_getter(&gpflash::GpPosterior::hp_sig2_k))
            .def("lin_sol_sigma_residual_vec",
                 locked_array_getter(&gpflash::GpPosterior::lin_sol_sigma_residual_vec),
                 "(n_row) the posterior mean's weights v = Sigma^-1 (f_data_train - Basis hp_beta_vec), so "
                 "mean(x) = basis(x)^T hp_beta_vec + hp_sig2_k k_*^T v. Gradient-enhanced, each point owns "
                 "consecutive rows: its value, then its derivatives, if it has any. The points with derivatives come "
                 "first, in the order of TrainingData.idx_train_w_der_vec where it is given.")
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
                    [](const gpflash::GpPosterior& posterior, const gpflash::TrainingData& obs_data) {
                        return with_posterior_read([&] { return posterior.condition_on_observations(obs_data); });
                    },
                    py::arg("obs_data"),
                    "A new posterior, this one given obs_data too, at the same hyperparameters and mean model weights. "
                    "The "
                    "noise of obs_data must be known: sig2_f_val a number or an array.")
            .def(
                    "condition_on_observations_inplace",
                    [](gpflash::GpPosterior& posterior, const gpflash::TrainingData& obs_data) {
                        // Alone on the lock: no other thread's query reads this posterior mid-change.
                        const ComputeScope compute_scope;
                        const std::lock_guard<std::mutex> hold_writer_priority(posterior_writer_priority_mutex);
                        const std::unique_lock<std::shared_timed_mutex> write_lock(posterior_mutex);
                        posterior.condition_on_observations_inplace(obs_data);
                    },
                    py::arg("obs_data"),
                    "The same, changing this posterior rather than returning a new one.")
            .def("n_cond_obs",
                 locked_getter(&gpflash::GpPosterior::n_cond_obs),
                 "Observations conditioned on since the build.")
            .def(
                    "calc_obs_nugget_noise_vec",
                    [](const gpflash::GpPosterior& posterior, const py::handle& x_obj, const py::handle& noise_obj) {
                        const arma::mat X_ndim_nobs_mat = from_numpy<arma::mat>(x_obj, "X_nobs_ndim_mat");
                        const arma::vec noise_var_vec = from_numpy<arma::vec>(noise_obj, "noise_var_vec");
                        const arma::vec obs_nugget_noise_vec = with_posterior_read(
                                [&] { return posterior.calc_obs_nugget_noise_vec(X_ndim_nobs_mat, noise_var_vec); });
                        return to_numpy(obs_nugget_noise_vec);
                    },
                    py::arg("X_nobs_ndim_mat"),
                    py::arg("noise_var_vec"),
                    "What conditioning adds to the covariance's diagonal at (n_obs, n_dim) points: the nugget and the "
                    "noise.")
            .def("kernel_spec",
                 locked_getter(&gpflash::GpPosterior::kernel_spec),
                 "The kernel; kernel_name() names it.")
            .def("kernel_name", locked_getter(&gpflash::GpPosterior::kernel_name), "The name of its kernel.")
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
          py::arg("is_hp_sig2_k_fixed") = false,
          py::call_guard<ComputeScope>(),
          "The marginal log likelihood, and the MLL gradient when asked. On noise-free data hp_sig2_k is solved in "
          "closed form unless is_hp_sig2_k_fixed is set, as for a fit with hp_sig2_k.fixed_val_vec "
          "(MllOptzResult.is_hp_sig2_k_fixed()).");
    m.def("eval_mll_with_metric_grad",
          py::overload_cast<const gpflash::TrainingData&, const gpflash::HpVal&, const gpflash::ModelOptions&, bool>(
                  &gpflash::eval_mll_with_metric_grad),
          py::arg("train_data"),
          py::arg("hp_val_struct"),
          py::arg("model_opts"),
          py::kw_only(),
          py::arg("is_hp_sig2_k_fixed") = false,
          py::call_guard<ComputeScope>(),
          "eval_mll with the MLL gradient and MllHpGrad.d_mll_d_metric_ndim_ndim_mat, the symmetric derivative with "
          "respect to the metric M of the kernel's distance (x - y)^T M (x - y), at M = I. Takes one sq_exp, "
          "matern_5_2, matern_3_2 or rat_quad kernel with hp_gamma_vec all 1, a constant or zero mean model, "
          "kmat_eig_max_ub_method = Trace, and gradients in every input or none.");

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
                const arma::mat M_arma_mat = same_axes_from_numpy(M_mat, "M_mat");  // only the lower triangle is read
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
