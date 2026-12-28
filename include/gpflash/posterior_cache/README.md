# `posterior_cache/` -- persisting a fitted posterior

Building a posterior costs an `O(n_row^3)` Cholesky factorization; evaluating one is cheap. This directory saves
a built posterior to a file so a later run can load it and skip the factorization.

## What a file holds

`save_precompute` writes one file, and only to a path the caller names. It holds:

- what queries need: the fitted hyperparameters, the mean model and its weights, the scaled training points and the
  center subtracted from them, the solved residual behind the posterior mean, and a symmetry model's mirror and
  parity;
- optionally the lower triangle of the Cholesky factor, which the variance needs and which dominates the file's
  size. A posterior loaded from a mean-only file serves the mean and throws if asked for a variance. With the factor
  and solved mean model weights, also `L_Sigma^-1 Basis`, `n_train` by `n_basis`, which the mean model variance
  (`PosteriorOptions::include_mean_model_var`) reads; the load forms the factor of the weights' Gram matrix from it.
  A file of format 1.0, or one saved again from such a file, lacks it, and `CacheInfo::has_mean_model_var_data` says
  which;
- a record of the fit: its kernel (or the terms of a sum of products of kernels), input hash and MLL, the noise
  variance (or the per-point variances, when those were given), the noise variance on the gradient data (or one per
  input), how many points and inputs have derivatives, `cond_max`, both `EigMaxUbMethod` choices and the kernel and
  mean model nuggets they sized, `n_post_cond_obs_max`, and whether each noise variance was estimated; a file of a
  lower format reads the newer of these as 0. `PosteriorModelInfo.hpp` says which queries read the record.
  `print_cache_info` reports it, and a re-save keeps it;
- an optional free-text `note`, for recording where the training data came from. The data itself is not stored.

The format is HDF5: a small header and one named array per quantity. `CacheLayout.hpp` defines the names and the
header, `Hdf5Store.hpp` does the I/O. Read from Python, matrices appear transposed, since Armadillo is column-major
and HDF5 row-major, and the factor is one vector, its lower triangle column by column. `calc_default_cache_path`
names a file after the kernel and the training set's shape. `KernelTermEncoding.hpp` says how the terms of a sum of
products of kernels are written as integers.

## Matching a file to a fit

Each file carries a hash of everything the factorization depends on, `calc_posterior_input_hash` in
`CacheInputHash.hpp`. `n_post_cond_obs_max` joins it only when positive, and the gradients of the target function and
their noise only when there are any, so a gradient-free file's hash does not change.
The mean model's products and given weights, and the terms and weights of a sum of products of kernels, join it the
same way.
The counts of points and inputs with derivatives join it only when some derivative is missing, so asking for all of
them by 0 or by the largest count gives the same hash. The lists of them, `idx_train_w_der_vec` and
`idx_dim_w_der_vec`, join it only where they are not simply the first ones in order, which the counts already say. The
note is not among them. A loader holding the fit's inputs recomputes the hash and refuses the file if it differs.

From format 1.2 a file also carries a hash of its own contents, the header, the note and every array, which every
load recomputes, so a value changed after the save is refused even where it passes every other check. A file of an
earlier format loads without it.

Both hashes catch accidental staleness, damage and edits, not a crafted collision. Both are taken over in-memory
bytes, so a machine of the opposite endianness refuses every file of format 1.2, and every file in a verified load:
safe, but cache files do not travel between such machines.

## Using a cache

The package `README.md` shows the calls. `load_posterior(path)` checks the file is a valid GpFlash cache.
`load_posterior_verified(path, train_data, hp_val_struct, model_opts, post_build_opts)` also checks it came from these
inputs, including a positive `n_post_cond_obs_max`; prefer it whenever they are in hand. A prediction-only build has `load_posterior` alone. To replace a file, save over it.
The format layer itself is `save_precompute` and `load_precompute` in `PosteriorCache.hpp`.

HDF5 is linked without thread safety, so the cache calls hold one process-wide lock for their whole run: two threads
may call them at once, and the second waits for the first, even on another file. The lock covers GpFlash's calls only;
the caller's own HDF5 use must not overlap them.

## When errors are raised

Reading never creates, modifies or removes a file. A read raises `ErrorInvalidInput` when:

- the file is missing or unreadable, which raises its subclass `ErrorFileAccess`;
- its format version is one this build does not read (see [Format versions](#format-versions)), or another kernel
  wrote it;
- a stored value is impossible, such as a non-finite likelihood or a non-positive count;
- the stored parts disagree with one another, or with the hash of the contents saved with them;
- the inputs were supplied and their hash does not match the stored one, or the reserve asked for,
  `PosteriorBuildOptions::n_post_cond_obs_max`, differs from the one the file was saved with;
- it is of format 1.0 and its model has noise and a `k(x, x)` that is not 1 (a symmetry model, `Linear` or
  `Quadratic`). Format 1.1 preconditions that noise with `K`, which changes the factor at the same inputs, so such a
  file would serve another posterior than this build makes. Refit and save it again. Format 1.0 files of every other
  model hold the factor this build makes, and load.

`peek_info` reads the header alone, so it raises only for a missing or unreadable file, a format version it does not
read, or an impossible stored value.

A write raises `ErrorInvalidInput` when the destination holds a file that is not a GpFlash cache, including an HDF5
file that holds anything a cache does not, or cannot be read (checked before anything is written), when the header
would fail a load's checks, or, as `ErrorFileAccess`, when a write or the final rename fails. It writes to a temporary
with a random suffix beside the destination and renames it over, so a failed save leaves any previous file intact and
removes its temporary; nothing else is ever removed. After a save fails part way, as on a full disk, HDF5 may print
"infinite loop closing library" at exit; this is harmless, except on the HDF5 versions the main README's Requirements
exclude.

## Format versions

A file records its format version as major.minor.

- A build loads a file whose major version equals its own and whose minor version is no higher than its own. A header
  slot the file does not have is read as 0.
- It refuses any other file, naming both versions, before reading anything else. It also refuses an older file whose
  stored factor it would not make, such as a 1.0 file of a noisy model whose `k(x, x)` is not 1. A refusal costs one
  refit, far cheaper than misreading a file.

When changing what a file stores:

- **Minor version**: for an addition a file can do without. Add a slot at the end of either header, where 0 means what
  a file without the slot means, or an array that such a slot marks as present. Then add the new header lengths to
  `cache_header_lengths_by_minor_version` in `CacheLayout.hpp`.
- **Major version**, resetting the minor version to 0: for any other change. A slot or array removed, renamed or
  reordered, a stored value given a new meaning, or numerics that make the stored factor differ at the same inputs.
  That last case is easy to miss: the file still loads, but serves wrong variances. A minor version suffices only
  when the loader can identify and refuse the affected older files, as 1.1 does. When unsure, bump the major version.

A file of format 1.0 did not record the nuggets, so its `kmat_eta` and `mean_model_eta` read as 0, and a posterior
loaded from it and saved again writes those zeros into the new file. For `n_train > 1`, a `kmat_eta` of 0 therefore
means the nugget was not recorded, since a fit's own is positive there.
