/**
 * Hdf5Store.hpp -- HDF5 storage: named arrays, read and written through Armadillo's HDF5 support. Specific to
 * HDF5, and the only file in the cache that names a storage format.
 *
 * Armadillo does the I/O, and prints nothing on failure, so a bad file surfaces as an exception rather than an
 * HDF5 error dump. Added on top: exceptions naming the array and file, an existence probe, a read straight into
 * caller memory, a packed write straight from caller memory, an atomic replace, and strings as byte arrays.
 *
 * HDF5 is linked without --enable-threadsafe, so its global state makes two simultaneous calls unsafe even to
 * different files. The cache's entry points (PosteriorCache.hpp) therefore each hold cache_mutex for their whole call;
 * these primitives take no lock of their own.
 */
#pragma once

// Armadillo includes <hdf5.h> itself, after selecting the HDF5 API version it was written against; an earlier
// include of <hdf5.h> would fix the version before it could. has_array, load_doubles_into, save_lower_packed_from and
// the open-file helpers call HDF5 through it.
#include <armadillo>

#include <algorithm>  // std::find
#include <cstdio>     // std::rename, std::remove
#include <fstream>    // is_file_readable
#include <mutex>      // cache_mutex
#include <random>     // make_scratch_path
#include <string>
#include <vector>  // list_open_files

#include <sys/stat.h>  // has_file

#include "gpflash/core/Errors.hpp"    // ErrorInvalidInput, ErrorFileAccess
#include "gpflash/core/Platform.hpp"  // GPFLASH_HAVE_POSTERIOR_CACHE, GPFLASH_RENAME_REPLACES_EXISTING

#if !GPFLASH_HAVE_POSTERIOR_CACHE
#error "The posterior cache is left out of this build (GPFLASH_HAVE_POSTERIOR_CACHE is 0)"
#endif
#if !defined(ARMA_USE_HDF5)
#error "The posterior cache needs ARMA_USE_HDF5, set by GpFlash::GpFlash; GPFLASH_HAVE_POSTERIOR_CACHE=0 omits it"
#endif

// A write that fails part way, as on a full disk, also fails to close, and HDF5 keeps the file open. From HDF5 1.12 a
// second close releases it; on 1.10 that crashes, as does HDF5's own cleanup when the process exits.
#define GPFLASH_HDF5_CLOSES_AFTER_FAILED_WRITE H5_VERSION_GE(1, 12, 0)

namespace gpflash {
namespace cache {

// The default extension for a cache file. Here because it names this store's format.
constexpr const char* store_file_extension = ".h5";

// Whether anything at all is at path, readable or not. It does not ask whether the file is a cache: telling an absent
// cache from an unusable one is the reuse decision, and reporting mere existence is what leaves that decision to a
// caller.
inline bool has_file(const std::string& path) {
#if defined(_WIN32)
    struct _stat64 file_stat;
    return _stat64(path.c_str(), &file_stat) == 0;
#else
    struct stat file_stat;
    return stat(path.c_str(), &file_stat) == 0;
#endif
}

namespace detail {

// The one lock every cache entry point holds, so that two threads' cache calls run one after the other. One whole call,
// not each array: a failed save closes every file opened since its start, which must not include another thread's. A
// function-local static, so one lock per program, or per shared library on platforms that keep their symbols apart.
inline std::mutex& cache_mutex() {
    static std::mutex mutex;
    return mutex;
}

inline std::string make_cache_error_message(const char* caller, const std::string& what_failed) {
    return "gpflash::cache::" + std::string(caller) + ": " + what_failed;
}

// Every failure in the cache, named for the function that raised it: cache_error where the contents or the request are
// refused, file_access_error where the file could not be opened, written or replaced. Catching ErrorInvalidInput takes
// both.
inline ErrorInvalidInput cache_error(const char* caller, const std::string& what_failed) {
    return ErrorInvalidInput(make_cache_error_message(caller, what_failed));
}
inline ErrorFileAccess file_access_error(const char* caller, const std::string& what_failed) {
    return ErrorFileAccess(make_cache_error_message(caller, what_failed));
}

inline bool is_file_readable(const std::string& path) { return std::ifstream(path.c_str(), std::ios::binary).good(); }

// A missing or unreadable file, reported as that rather than as a failed read of whichever array came first.
inline void check_file_readable(const std::string& path, const char* caller) {
    if (!is_file_readable(path)) throw file_access_error(caller, "cannot open " + path);
}

// A sibling of path that nothing is at, for a scratch file: a random suffix, so the save never removes or appends to a
// file it did not create, and two processes saving to one path do not share one.
inline std::string make_scratch_path(const std::string& path) {
    static const char hex_digits[] = "0123456789abcdef";
    std::random_device random_source;
    for (;;) {
        std::string scratch_path = path + ".tmp-";
        for (int i_word = 0; i_word < 2; ++i_word)
            for (unsigned word = random_source(), i_digit = 0; i_digit < 8; ++i_digit, word >>= 4)
                scratch_path += hex_digits[word & 0xF];
        if (!has_file(scratch_path)) return scratch_path;
    }
}

// Replace dest_path with src_path; false on failure, which leaves dest_path as it was. Atomic on POSIX, so a reader
// never sees a partial file. Where rename cannot replace, the destination is first moved aside, and back if the rename
// fails; a reader may then briefly find no file. If it cannot be moved back either, stranded_path_out is where it is.
inline bool replace_file(const std::string& src_path, const std::string& dest_path, std::string& stranded_path_out) {
    stranded_path_out.clear();
#if !GPFLASH_RENAME_REPLACES_EXISTING
    if (has_file(dest_path)) {
        const std::string aside_path = make_scratch_path(dest_path);
        if (std::rename(dest_path.c_str(), aside_path.c_str()) != 0) return false;
        if (std::rename(src_path.c_str(), dest_path.c_str()) != 0) {
            if (std::rename(aside_path.c_str(), dest_path.c_str()) != 0) stranded_path_out = aside_path;
            return false;
        }
        std::remove(aside_path.c_str());
        return true;
    }
#endif
    return std::rename(src_path.c_str(), dest_path.c_str()) == 0;
}

// ── Named arrays ─────────────────────────────────────────────────────────────

// Appended, so a name added later disturbs none of the others. Armadillo creates the file if it does not exist.
template <class ArrayT>
inline void save_array(const std::string& path, const char* array_name, const ArrayT& array, const char* caller) {
    if (!array.save(arma::hdf5_name(path, array_name, arma::hdf5_opts::append), arma::hdf5_binary))
        throw file_access_error(caller, std::string("cannot write ") + array_name + " to " + path);
}

template <class ArrayT>
inline void load_array(const std::string& path, const char* array_name, ArrayT& array_out, const char* caller) {
    if (!array_out.load(arma::hdf5_name(path, array_name), arma::hdf5_binary))
        throw cache_error(caller, std::string("cannot read ") + array_name + " from " + path);
}

// The lower triangle, diagonal included, of the (n_row, n_row) leading block of a column-major buffer of n_buffer_row
// rows, appended as one dataset packed column by column. Each column's part is written from where it lies, so
// no packed copy is formed. The dataset is the (1, n_row (n_row + 1) / 2) one Armadillo writes for a vector, so a
// file reads the same whichever wrote it.
inline void save_lower_packed_from(
        const std::string& path,
        const char* array_name,
        const double* src_ptr,
        const arma::uword n_row,
        const arma::uword n_buffer_row,
        const char* caller) {
    const arma::hdf5_misc::hdf5_suspend_printing_errors quiet_hdf5;
    const hsize_t dims[2] = {1, static_cast<hsize_t>(n_row) * (n_row + 1) / 2};
    // Each handle opens only if the one before it did, and every opened handle is closed before anything throws.
    const hid_t file_id = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    const hid_t file_space_id = (file_id >= 0) ? H5Screate_simple(2, dims, nullptr) : -1;
    const hid_t dataset_id = (file_space_id >= 0)
            ? H5Dcreate2(file_id, array_name, H5T_NATIVE_DOUBLE, file_space_id, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)
            : -1;
    bool is_written = dataset_id >= 0;
    hsize_t i_packed = 0;  // where column i_col starts in the dataset
    for (arma::uword i_col = 0; is_written && i_col < n_row; ++i_col) {
        const hsize_t n_col_elem = n_row - i_col;
        const hsize_t start[2] = {0, i_packed};
        const hsize_t count[2] = {1, n_col_elem};
        const hid_t mem_space_id = H5Screate_simple(1, &n_col_elem, nullptr);
        is_written = mem_space_id >= 0
                && H5Sselect_hyperslab(file_space_id, H5S_SELECT_SET, start, nullptr, count, nullptr) >= 0
                && H5Dwrite(
                           dataset_id,
                           H5T_NATIVE_DOUBLE,
                           mem_space_id,
                           file_space_id,
                           H5P_DEFAULT,
                           src_ptr + i_col * n_buffer_row + i_col)
                        >= 0;
        if (mem_space_id >= 0) H5Sclose(mem_space_id);
        i_packed += n_col_elem;
    }
    if (dataset_id >= 0) H5Dclose(dataset_id);
    if (file_space_id >= 0) H5Sclose(file_space_id);
    if (file_id >= 0) H5Fclose(file_id);

    if (!is_written) throw file_access_error(caller, std::string("cannot write ") + array_name + " to " + path);
}

// Armadillo offers no existence query, so this asks HDF5 directly: one file open whatever the array's size,
// and false for a file that will not open at all, which is what a caller vetting a path wants. The guard is
// Armadillo's own -- without it HDF5 prints its error stack, and a foreign file is an answer here, not a fault.
inline bool has_array(const std::string& path, const char* array_name) {
    const arma::hdf5_misc::hdf5_suspend_printing_errors quiet_hdf5;
    const hid_t file_id = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file_id < 0) return false;
    const htri_t array_exists = H5Lexists(file_id, array_name, H5P_DEFAULT);
    H5Fclose(file_id);
    return array_exists > 0;
}

// The names of every object at the top of the file, or false for a file that will not open or list.
inline bool list_root_names(const std::string& path, std::vector<std::string>& names_out) {
    names_out.clear();
    const arma::hdf5_misc::hdf5_suspend_printing_errors quiet_hdf5;
    const hid_t file_id = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file_id < 0) return false;
    H5G_info_t group_info;
    bool is_listed = H5Gget_info(file_id, &group_info) >= 0;
    for (hsize_t i_link = 0; is_listed && i_link < group_info.nlinks; ++i_link) {
        const ssize_t n_char =
                H5Lget_name_by_idx(file_id, ".", H5_INDEX_NAME, H5_ITER_INC, i_link, nullptr, 0, H5P_DEFAULT);
        if (n_char < 0) {
            is_listed = false;
            break;
        }
        std::string name(static_cast<std::size_t>(n_char), '\0');
        // The size counts the terminating null, which std::string keeps past its end.
        if (H5Lget_name_by_idx(file_id, ".", H5_INDEX_NAME, H5_ITER_INC, i_link, &name[0], name.size() + 1, H5P_DEFAULT)
            < 0) {
            is_listed = false;
            break;
        }
        names_out.push_back(name);
    }
    H5Fclose(file_id);
    return is_listed;
}

// A dataset of doubles read straight into caller memory, which Armadillo cannot do without an array of its own.
// n_expected entries in all, whatever the dataset's shape; any other count is refused before anything is written.
inline void load_doubles_into(
        const std::string& path,
        const char* array_name,
        double* dest_ptr,
        const arma::uword n_expected,
        const char* caller) {
    const arma::hdf5_misc::hdf5_suspend_printing_errors quiet_hdf5;
    // Each handle opens only if the one before it did, and every opened handle is closed before anything throws.
    const hid_t file_id = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    const hid_t dataset_id = (file_id >= 0) ? H5Dopen2(file_id, array_name, H5P_DEFAULT) : -1;
    const hid_t dataspace_id = (dataset_id >= 0) ? H5Dget_space(dataset_id) : -1;
    const hssize_t n_stored = (dataspace_id >= 0) ? H5Sget_simple_extent_npoints(dataspace_id) : -1;
    const bool is_length_expected = n_stored == static_cast<hssize_t>(n_expected);
    herr_t read_status = -1;
    if (is_length_expected)
        read_status = H5Dread(dataset_id, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, dest_ptr);
    if (dataspace_id >= 0) H5Sclose(dataspace_id);
    if (dataset_id >= 0) H5Dclose(dataset_id);
    if (file_id >= 0) H5Fclose(file_id);

    if (n_stored < 0) {
        throw cache_error(caller, std::string("cannot read ") + array_name + " from " + path);
    } else if (!is_length_expected) {
        throw cache_error(
                caller,
                std::string(array_name) + " in " + path + " holds " + std::to_string(n_stored) + " values, not the "
                        + std::to_string(n_expected) + " the header implies");
    } else if (read_status < 0) {
        throw cache_error(caller, std::string("cannot read ") + array_name + " from " + path);
    }
}

// The HDF5 files open now, listed before a write so that after a failure only the files it opened are closed, never
// the caller's. Empty on HDF5 1.10 (GPFLASH_HDF5_CLOSES_AFTER_FAILED_WRITE).
inline std::vector<hid_t> list_open_files() {
    std::vector<hid_t> file_id_vec;
#if GPFLASH_HDF5_CLOSES_AFTER_FAILED_WRITE
    const ssize_t n_open = H5Fget_obj_count(H5F_OBJ_ALL, H5F_OBJ_FILE);
    if (n_open <= 0) return file_id_vec;
    file_id_vec.resize(static_cast<std::size_t>(n_open));
    const ssize_t n_listed = H5Fget_obj_ids(H5F_OBJ_ALL, H5F_OBJ_FILE, file_id_vec.size(), file_id_vec.data());
    file_id_vec.resize(static_cast<std::size_t>(n_listed > 0 ? n_listed : 0));
#endif
    return file_id_vec;
}

// The files open now that were not in open_before_vec. Armadillo closes its file after every array but ignores a failed
// close, which leaves the file open, so a file listed here after a write means the write did not reach the disk.
inline std::vector<hid_t> list_files_opened_since(const std::vector<hid_t>& open_before_vec) {
    std::vector<hid_t> opened_since_vec;
    for (const hid_t file_id : list_open_files())
        if (std::find(open_before_vec.begin(), open_before_vec.end(), file_id) == open_before_vec.end())
            opened_since_vec.push_back(file_id);
    return opened_since_vec;
}

// By handle alone: asking a file left open by a failed write even for its name can crash.
inline void close_files_opened_since(const std::vector<hid_t>& open_before_vec) {
    const arma::hdf5_misc::hdf5_suspend_printing_errors quiet_hdf5;
    for (const hid_t file_id : list_files_opened_since(open_before_vec)) H5Fclose(file_id);
}

// A string, stored as bytes. Absent and empty are the same state: an empty string writes nothing, and a
// missing array reads back empty rather than failing.
inline void save_string(const std::string& path, const char* array_name, const std::string& text, const char* caller) {
    if (text.empty()) return;
    const arma::uchar_vec text_vec(reinterpret_cast<const unsigned char*>(text.data()), text.size());
    save_array(path, array_name, text_vec, caller);
}

inline std::string load_string(const std::string& path, const char* array_name) {
    arma::uchar_vec text_vec;
    // is_empty covers a hand-written zero-length array, whose memptr() may be null.
    if (!text_vec.load(arma::hdf5_name(path, array_name), arma::hdf5_binary) || text_vec.is_empty())
        return std::string();
    return std::string(reinterpret_cast<const char*>(text_vec.memptr()), text_vec.n_elem);
}

}  // namespace detail
}  // namespace cache
}  // namespace gpflash
