"""GaussianProcess: fit and predict with NumPy arrays of shape (n_points, n_dim), one point per row.

A wrapper over the C++ interface in gpflash._core, which holds points as columns. A C-ordered
(n_points, n_dim) array's transpose is column-major, so the points reach the C++ side without a
reordering copy. Names follow the C++ library's.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from . import _core  # pyright: ignore[reportPrivateUsage]  (the package's own compiled module)

# What the methods accept for points or values: a NumPy array, or nested lists of numbers.
ArrayLike = NDArray[Any] | Sequence[float] | Sequence[Sequence[float]]


def _as_float64_array(values: ArrayLike, arg_name: str) -> NDArray[np.float64]:
    """values as a float64 array, refusing complex values, whose imaginary part the cast would drop."""
    values_array = np.asarray(values)
    if np.iscomplexobj(values_array):
        raise _core.InvalidInputError(
            f"{arg_name} must be real; got complex values, whose imaginary part a cast would drop."
        )
    return np.asarray(values_array, dtype=np.float64)


def _as_points_mat(X_mat: ArrayLike, arg_name: str) -> NDArray[np.float64]:
    """X_mat as a C-ordered float64 (n_points, n_dim) array; 2-D only, as 1-D could mean one point or a 1-D problem."""
    X_points_mat: NDArray[np.float64] = np.ascontiguousarray(_as_float64_array(X_mat, arg_name))
    if X_points_mat.ndim != 2:
        raise _core.InvalidInputError(
            f"{arg_name} must be 2-D (n_points, n_dim); got {X_points_mat.ndim} dimensions. "
            "Reshape to (n_points, 1) for a 1-D problem, or (1, n_dim) for a single point."
        )
    return X_points_mat


def _check_count_w_der(count: int, count_max: int, arg_name: str) -> int:
    """The count, refused outside 1 to count_max: C++ reads 0 as all, so a computed 0 must not reach it."""
    if not 1 <= count <= count_max:
        raise _core.InvalidInputError(f"{arg_name} must be 1 to {count_max}, or None for all; got {count}.")
    return count


def _warn_if_gamma_on_default_bound(optz_opts: _core.OptzOptions, mll_optz_result: _core.MllOptzResult) -> None:
    """Warns when a fit with the default hp_gamma bounds, which suit inputs of unit spread, ends on one of them in a
    way that points to the inputs' scale: any dimension at the upper bound, or every dimension at the lower bound,
    where the model would ignore the inputs. One dimension at the lower bound is an input the data does not depend
    on, so it is not warned about."""
    default_opts = _core.OptzOptions()
    if (
        not optz_opts.use_bounds
        or optz_opts.x_spread_method != _core.XSpreadMethod.None_
        or optz_opts.x_scale_vec.size > 0
        or not np.array_equal(optz_opts.hp_gamma_lb_vec, default_opts.hp_gamma_lb_vec)
        or not np.array_equal(optz_opts.hp_gamma_ub_vec, default_opts.hp_gamma_ub_vec)
    ):
        return
    is_at_bound_vec = mll_optz_result.calc_hp_at_bound_struct().hp_gamma_at_bound_vec.astype(bool)
    if not is_at_bound_vec.any():
        return
    hp_gamma_vec = mll_optz_result.hp_val_struct.hp_gamma_vec
    # Above the bounds' geometric middle is the upper one.
    gamma_mid = float(np.sqrt(default_opts.hp_gamma_lb_vec[0] * default_opts.hp_gamma_ub_vec[0]))
    is_at_upper_vec = is_at_bound_vec & (hp_gamma_vec > gamma_mid)
    # The searched components: hp_gamma_fixed_vec's entries < 0, or all when it is empty. HpAtBound never reports a
    # fixed one at a bound.
    hp_gamma_fixed_vec = optz_opts.hp_gamma_fixed_vec
    is_searched_vec = np.broadcast_to(hp_gamma_fixed_vec < 0.0, hp_gamma_vec.shape) if hp_gamma_fixed_vec.size else True
    if is_at_upper_vec.any():
        idx_dim_list = np.flatnonzero(is_at_upper_vec).tolist()
        which_bound = f"upper bound {default_opts.hp_gamma_ub_vec[0]:g} in dimension(s) {idx_dim_list}"
    elif np.all(is_at_bound_vec | ~np.asarray(is_searched_vec)):
        which_bound = f"lower bound {default_opts.hp_gamma_lb_vec[0]:g} in every dimension it searched"
    else:
        return
    warnings.warn(
        f"The fit left hp_gamma on its default {which_bound}. The default bounds suit inputs of unit spread; for "
        "inputs far from it, set optz_opts.x_spread_method (such as XSpreadMethod.StdDev) to search hp_gamma "
        "relative to each input's spread, or rescale the inputs.",
        UserWarning,
        stacklevel=3,
    )


def _make_post_build_opts(n_post_cond_obs_max: int) -> _core.PosteriorBuildOptions:
    """C++'s PosteriorBuildOptions, with room for n_post_cond_obs_max observations."""
    post_build_opts = _core.PosteriorBuildOptions()
    post_build_opts.n_post_cond_obs_max = n_post_cond_obs_max
    return post_build_opts


@dataclass(frozen=True)
class PosteriorPrediction:
    """What GaussianProcess.predict returns: C++'s PosteriorResult with one point per row.

    A field is None when its predict flag did not ask for it.
    """

    mean_post_vec: NDArray[np.float64] | None  # (n_post)
    var_post_vec: NDArray[np.float64] | None  # (n_post)
    d_mean_post_d_x_post_mat: NDArray[np.float64] | None  # (n_post, n_dim), one gradient per row
    d_var_post_d_x_post_mat: NDArray[np.float64] | None  # (n_post, n_dim), one gradient per row


@dataclass(frozen=True)
class SamplePathPrediction:
    """What SamplePaths.eval_paired returns: C++'s SamplePathResult with one point per row."""

    path_val_vec: NDArray[np.float64]  # (n_post), each point's value on its own path
    d_path_val_d_x_post_mat: NDArray[np.float64] | None  # (n_post, n_dim), one gradient per row; None unless asked


class SamplePaths:
    """Functions drawn from a GaussianProcess's posterior (GaussianProcess.make_sample_paths), each evaluable anywhere,
    taking points as (n_post, n_dim), one per row. A wrapper over C++'s PosteriorSamplePaths, which sample_paths()
    returns for gpflash.torch.eval_sample_paths_paired. The paths keep what they evaluate, so they do not change with
    the posterior."""

    def __init__(self, sample_paths: _core.PosteriorSamplePaths) -> None:
        self._sample_paths = sample_paths

    def eval(self, X_post_mat: ArrayLike) -> NDArray[np.float64]:
        """Every path at the (n_post, n_dim) points, (n_post, n_path), one column per path."""
        return self._sample_paths.eval(self._as_query_points_mat(X_post_mat).T)

    def eval_paired(
        self, X_post_mat: ArrayLike, idx_path_vec: ArrayLike, *, return_grad: bool = False
    ) -> SamplePathPrediction:
        """Point p of the (n_post, n_dim) points on path idx_path_vec[p], and with return_grad its gradient: for
        points that differ by path, as each path's own optimization has."""
        sample_path_result = self._sample_paths.eval_paired(
            self._as_query_points_mat(X_post_mat).T, np.asarray(idx_path_vec), return_grad
        )
        d_path_val_d_x_post_mat = None
        if return_grad:
            d_path_val_d_x_post_mat = sample_path_result.d_path_val_d_x_post_ndim_npost_mat.T
        return SamplePathPrediction(sample_path_result.path_val_vec, d_path_val_d_x_post_mat)

    def n_path(self) -> int:
        return self._sample_paths.n_path()

    def n_dim(self) -> int:
        return self._sample_paths.n_dim()

    def n_fourier_term(self) -> int:
        return self._sample_paths.n_fourier_term()

    def sample_paths(self) -> _core.PosteriorSamplePaths:
        """C++'s paths, which take points as columns, for gpflash.torch.eval_sample_paths_paired."""
        return self._sample_paths

    def _as_query_points_mat(self, X_post_mat: ArrayLike) -> NDArray[np.float64]:
        X_post_points_mat = _as_points_mat(X_post_mat, "X_post_mat")
        # C++ checks this too; here for a message in this (n_post, n_dim) layout.
        if X_post_points_mat.shape[1] != self.n_dim():
            raise _core.InvalidInputError(
                f"X_post_mat has {X_post_points_mat.shape[1]} columns; the paths are in {self.n_dim()} dimensions."
            )
        return X_post_points_mat


class GaussianProcess:
    """An exact Gaussian process, fitted by maximizing the marginal log likelihood (MLL).

    The options are C++'s OptzOptions, set once, in the constructor; the data, with its noise
    variances, go to fit(). Every points argument is (n_points, n_dim), one point per row.

    Parameters
    ----------
    optz_opts : OptzOptions, optional
        How the hyperparameters are fitted, copied; its model_options name the kernel and the mean
        model. The default, OptzOptions(), is the Matern 5/2 kernel, a constant mean and one
        optimization.

    The state is read through methods, as in C++: posterior() and mll_optz_result() return what
    fit(), make_posterior() or loading last set.
    """

    def __init__(self, optz_opts: _core.OptzOptions | None = None) -> None:
        if optz_opts is None:
            optz_opts = _core.OptzOptions()
        elif not isinstance(optz_opts, _core.OptzOptions):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(
                f"GaussianProcess takes an OptzOptions; got {type(optz_opts).__name__}. To choose a kernel by name, "
                "set optz_opts.model_options.kernel_id = gpflash.parse_kernel_id('sq_exp')."
            )
        self._optz_opts = _core.OptzOptions(optz_opts)
        self._mll_optz_result: _core.MllOptzResult | None = None
        self._posterior: _core.GpPosterior | None = None
        # Whether the posterior's data asked for each noise variance to be estimated; False after a plain load, which
        # cannot tell.
        self._is_noise_var_estimated = False
        self._is_f_grad_noise_var_estimated = False

    def _set_posterior(self, posterior: _core.GpPosterior, mll_optz_result: _core.MllOptzResult | None) -> None:
        """Every change to the fitted state goes through here, so the attributes always describe one posterior."""
        self._posterior = posterior
        self._mll_optz_result = mll_optz_result
        # The posterior records which noise was estimated, so a load without the data knows it too.
        post_model_info = posterior.post_model_info()
        self._is_noise_var_estimated = post_model_info.is_sig2_f_val_estimated
        self._is_f_grad_noise_var_estimated = post_model_info.is_sig2_f_grad_estimated

    def _make_train_data(
        self,
        X_train_mat: ArrayLike,
        f_val_train_vec: ArrayLike,
        sig2_f_val: float | ArrayLike,
        f_grad_train_mat: ArrayLike | None,
        sig2_f_grad: float | ArrayLike,
        n_train_w_der: int | None,
        n_dim_w_der: int | None,
    ) -> _core.TrainingData:
        X_train_points_mat = _as_points_mat(X_train_mat, "X_train_mat")
        f_val_train_array: NDArray[np.float64] = _as_float64_array(f_val_train_vec, "f_val_train_vec")
        n_train = X_train_points_mat.shape[0]
        if f_val_train_array.ndim != 1 or f_val_train_array.shape[0] != n_train:
            raise _core.InvalidInputError(
                f"f_val_train_vec must be 1-D with one value per row of X_train_mat ({n_train}); "
                f"got shape {f_val_train_array.shape}."
            )
        train_data = _core.TrainingData()
        train_data.X_ndim_ntrain_mat = X_train_points_mat.T
        train_data.f_val_train_vec = f_val_train_array
        sig2_f_val_array: NDArray[np.float64] = _as_float64_array(sig2_f_val, "sig2_f_val")
        if sig2_f_val_array.ndim == 0:
            if not np.isfinite(sig2_f_val_array):
                raise _core.InvalidInputError(
                    f"sig2_f_val must be finite: 0 for noise-free data, a known noise variance > 0, or < 0 to estimate "
                    f"it; got {sig2_f_val}."
                )
            train_data.sig2_f_val = float(sig2_f_val_array)
        elif sig2_f_val_array.ndim == 1 and sig2_f_val_array.shape[0] == n_train:
            train_data.sig2_f_val_vec = sig2_f_val_array  # each entry checked by the C++ side
        else:
            raise _core.InvalidInputError(
                f"sig2_f_val must be one value or 1-D with one noise variance per row of X_train_mat ({n_train}); "
                f"got shape {sig2_f_val_array.shape}."
            )
        n_dim = X_train_points_mat.shape[1]
        if n_train_w_der is not None:
            train_data.n_train_w_der = _check_count_w_der(n_train_w_der, n_train, "n_train_w_der")
        if n_dim_w_der is not None:
            train_data.n_dim_w_der = _check_count_w_der(n_dim_w_der, n_dim, "n_dim_w_der")
        if f_grad_train_mat is not None:
            f_grad_train_points_mat = _as_points_mat(f_grad_train_mat, "f_grad_train_mat")
            # The counts in force, where TrainingData's 0 means all.
            expected_shape = (train_data.n_train_w_der or n_train, train_data.n_dim_w_der or n_dim)
            if f_grad_train_points_mat.shape != expected_shape:
                row_name = "n_train" if n_train_w_der is None else "n_train_w_der"
                col_name = "n_dim" if n_dim_w_der is None else "n_dim_w_der"
                raise _core.InvalidInputError(
                    f"f_grad_train_mat must be ({row_name}, {col_name}), here {expected_shape}; got shape "
                    f"{f_grad_train_points_mat.shape}. With derivatives at some points or in some inputs only, set "
                    "n_train_w_der or n_dim_w_der."
                )
            train_data.f_grad_train_ndimwder_ntrainwder_mat = f_grad_train_points_mat.T
        sig2_f_grad_array: NDArray[np.float64] = _as_float64_array(sig2_f_grad, "sig2_f_grad")
        if sig2_f_grad_array.ndim == 0:
            train_data.sig2_f_grad = float(sig2_f_grad_array)  # its sign rule and value are read by the C++ side
        elif sig2_f_grad_array.ndim == 1 and sig2_f_grad_array.size > 0:
            train_data.sig2_f_grad_vec = sig2_f_grad_array  # its length and entries checked by the C++ side
        else:
            raise _core.InvalidInputError(
                "sig2_f_grad must be one value or 1-D with one noise variance per input with derivatives; got shape "
                f"{sig2_f_grad_array.shape}."
            )
        return train_data

    # ── Fit, or make a posterior from given hyperparameters ─────────────────

    def fit(
        self,
        X_train_mat: ArrayLike,
        f_val_train_vec: ArrayLike,
        *,
        sig2_f_val: float | ArrayLike = 0.0,
        f_grad_train_mat: ArrayLike | None = None,
        sig2_f_grad: float | ArrayLike = 0.0,
        n_train_w_der: int | None = None,
        n_dim_w_der: int | None = None,
        hp_val_init_struct: _core.HpVal | None = None,
        n_post_cond_obs_max: int = 0,
    ) -> Self:
        """Fit the hyperparameters to the (n_train, n_dim) points X_train_mat and their values f_val_train_vec.

        sig2_f_val is the noise variance on the values, by its sign as in C++'s TrainingData: 0 for
        noise-free data, a positive value for a known noise variance held fixed, a negative value to estimate it.
        A 1-D array of n_train noise variances, each >= 0, gives each value its own known noise variance instead.

        f_grad_train_mat, (n_train, n_dim), holds the gradient of the target function at each point, which makes the
        model gradient-enhanced. sig2_f_grad is the noise variance on those gradients, by the same sign rule, or a 1-D
        array of known noise variances, one per input with derivatives.

        n_train_w_der and n_dim_w_der say that only the first n_train_w_der points, or only the first n_dim_w_der
        inputs, have derivatives; f_grad_train_mat is then (n_train_w_der, n_dim_w_der). None means all. Order the
        points and the inputs to put those with derivatives first, in every query too: a wrong order cannot be detected.

        hp_val_init_struct, such as a previous fit's hp_val_struct(), is where the first optimization starts, in place
        of the default start; every hyperparameter the fit searches must be set.

        n_post_cond_obs_max leaves room in the posterior's nugget and factor for that many observations that
        GpPosterior.condition_on_observations may add (C++'s PosteriorBuildOptions); the fit does not read it. The
        room raises the posterior's kernel nugget, so above 0 its mll(), mean model weights, mean and variance
        differ slightly from the fitted model's, by more the larger the room; at 0 they are the fit's.
        """
        train_data = self._make_train_data(
            X_train_mat, f_val_train_vec, sig2_f_val, f_grad_train_mat, sig2_f_grad, n_train_w_der, n_dim_w_der
        )
        optz_opts = self._optz_opts
        if hp_val_init_struct is not None:
            optz_opts = _core.OptzOptions(optz_opts)
            optz_opts.hp_val_init_struct = hp_val_init_struct
        mll_optz_result = _core.select_hp_with_max_mll(train_data, optz_opts)
        posterior = _core.make_posterior_from_fit(
            train_data, mll_optz_result, _make_post_build_opts(n_post_cond_obs_max)
        )
        self._set_posterior(posterior, mll_optz_result)
        if np.ptp(train_data.f_val_train_vec) == 0.0 and not np.any(train_data.f_grad_train_ndimwder_ntrainwder_mat):
            warnings.warn(
                "f_val_train_vec is constant, so the fit has nothing to learn the kernel from: hp_sig2_k ends on its "
                "lower bound and the posterior is the mean model's, with almost no variance.",
                UserWarning,
                stacklevel=2,
            )
        else:
            _warn_if_gamma_on_default_bound(optz_opts, mll_optz_result)
        return self

    def make_posterior(
        self,
        X_train_mat: ArrayLike,
        f_val_train_vec: ArrayLike,
        hp_val_struct: _core.HpVal,
        *,
        sig2_f_val: float | ArrayLike = 0.0,
        f_grad_train_mat: ArrayLike | None = None,
        sig2_f_grad: float | ArrayLike = 0.0,
        n_train_w_der: int | None = None,
        n_dim_w_der: int | None = None,
        n_post_cond_obs_max: int = 0,
    ) -> Self:
        """The posterior at given hyperparameters, without fitting.

        hp_val_struct must hold hp_sig2_k, hp_sig2_f_val when sig2_f_val < 0 asks for the noise to be estimated, and
        hp_sig2_f_grad likewise for sig2_f_grad. n_post_cond_obs_max is as in fit.
        """
        train_data = self._make_train_data(
            X_train_mat, f_val_train_vec, sig2_f_val, f_grad_train_mat, sig2_f_grad, n_train_w_der, n_dim_w_der
        )
        posterior = _core.make_posterior(
            train_data, hp_val_struct, self._optz_opts.model_options, _make_post_build_opts(n_post_cond_obs_max)
        )
        self._set_posterior(posterior, None)
        return self

    def eval_mll(
        self,
        X_train_mat: ArrayLike,
        f_val_train_vec: ArrayLike,
        hp_val_struct: _core.HpVal,
        *,
        return_mll_grad: bool = False,
        sig2_f_val: float | ArrayLike = 0.0,
        f_grad_train_mat: ArrayLike | None = None,
        sig2_f_grad: float | ArrayLike = 0.0,
        n_train_w_der: int | None = None,
        n_dim_w_der: int | None = None,
    ) -> _core.MllResult:
        """The MLL at given hyperparameters, and its gradient when return_mll_grad is True.

        On noise-free data hp_sig2_k is solved in closed form, unless this model's options fix it
        (OptzOptions.hp_sig2_k_fixed), when hp_val_struct.hp_sig2_k is read, as the fit does; so at the fit's
        hyperparameters this gives mll().
        """
        train_data = self._make_train_data(
            X_train_mat, f_val_train_vec, sig2_f_val, f_grad_train_mat, sig2_f_grad, n_train_w_der, n_dim_w_der
        )
        return _core.eval_mll(
            train_data,
            hp_val_struct,
            self._optz_opts.model_options,
            return_mll_grad,
            hold_hp_sig2_k=self._optz_opts.hp_sig2_k_fixed > 0.0,
        )

    # ── Predict ──────────────────────────────────────────────────────────────

    def predict(
        self,
        X_post_mat: ArrayLike,
        *,
        return_mean: bool = True,
        return_var: bool = True,
        return_mean_grad: bool = False,
        return_var_grad: bool = False,
        include_mean_model_var: bool = False,
        check_query_finite: bool = True,
    ) -> PosteriorPrediction:
        """The posterior at the (n_post, n_dim) points X_post_mat, in one pass.

        The flags and their defaults are C++'s PosteriorOptions; a quantity not asked for is None in the
        result. The variance costs O(n_row^2) per point against O(n_row) for the mean, so pass
        return_var=False when only the mean is needed, and for a posterior saved without variance data.
        include_mean_model_var=True adds the uncertainty in the mean model weights to the variance and its
        gradient, as universal Kriging does, for O(n_train n_basis) more per point. check_query_finite=False
        evaluates a point with a NaN or infinite coordinate instead of raising, and gives it NaN in every field, so
        a batch holding one still returns the rest; their dimension is always checked.
        """
        posterior = self._fitted_posterior()
        X_post_points_mat = _as_points_mat(X_post_mat, "X_post_mat")
        n_dim = X_post_points_mat.shape[1]
        # C++ checks this too, whatever check_query_finite says; here for a message in this (n_post, n_dim) layout.
        if n_dim != posterior.n_dim():
            raise _core.InvalidInputError(
                f"X_post_mat has {n_dim} columns; the model was fitted in {posterior.n_dim()} dimensions."
            )
        post_opts = _core.PosteriorOptions()
        post_opts.return_mean = return_mean
        post_opts.return_var = return_var
        post_opts.return_mean_grad = return_mean_grad
        post_opts.return_var_grad = return_var_grad
        post_opts.include_mean_model_var = include_mean_model_var
        post_opts.check_query_finite = check_query_finite
        posterior_result = posterior.eval(X_post_points_mat.T, post_opts)

        # What was not asked for is None rather than C++'s empty array. The gradients are transposed to one per row.
        mean_post_vec = None
        var_post_vec = None
        d_mean_post_d_x_post_mat = None
        d_var_post_d_x_post_mat = None
        if return_mean:
            mean_post_vec = posterior_result.mean_post_vec
        if return_var:
            var_post_vec = posterior_result.var_post_vec
        if return_mean_grad:
            d_mean_post_d_x_post_mat = posterior_result.d_mean_post_d_x_post_ndim_npost_mat.T
        if return_var_grad:
            d_var_post_d_x_post_mat = posterior_result.d_var_post_d_x_post_ndim_npost_mat.T
        return PosteriorPrediction(mean_post_vec, var_post_vec, d_mean_post_d_x_post_mat, d_var_post_d_x_post_mat)

    def sample_post(
        self,
        X_post_mat: ArrayLike,
        n_sample: int,
        *,
        seed: int = 0,
        include_mean_model_var: bool = False,
    ) -> NDArray[np.float64]:
        """n_sample joint samples of the target function at the (n_post, n_dim) points X_post_mat, (n_post, n_sample),
        one column per sample. The same seed gives the same standard normals on every platform, so the samples agree up
        to rounding. include_mean_model_var adds the uncertainty in the mean model weights, as predict's does. The
        samples carry the nugget that guarantees the covariance's factorization, a variance of about
        n_post / (cond_max - 1) times the prior variance."""
        posterior = self._fitted_posterior()
        X_post_points_mat = _as_points_mat(X_post_mat, "X_post_mat")
        post_sample_opts = _core.PosteriorSampleOptions()
        post_sample_opts.include_mean_model_var = include_mean_model_var
        return posterior.calc_sample_post_mat(X_post_points_mat.T, n_sample, seed, post_sample_opts)

    def make_sample_paths(self, n_path: int, *, seed: int = 0, n_fourier_term: int = 1024) -> SamplePaths:
        """n_path functions drawn from the posterior, each evaluable anywhere with its gradient: Matheron's rule on a
        random Fourier feature draw of the prior with n_fourier_term features. The same seed gives the same paths on
        every platform, up to rounding. For the squared exponential, Matern and rational quadratic kernels. The paths
        hold the mean model weights fixed. Their variance is close to the posterior's where that is a fair part of the
        prior's, but where it is far below, as near dense data, it can be off by a large factor, either way."""
        sample_path_opts = _core.SamplePathOptions()
        sample_path_opts.n_fourier_term = n_fourier_term
        return SamplePaths(self._fitted_posterior().make_sample_paths(n_path, seed, sample_path_opts))

    def calc_leave_one_out(self) -> _core.LeaveOneOutResult:
        """Each training point predicted from all the others, without refits: per point, the residual (its value
        minus that prediction), the posterior variance there, the noise variance and nugget it carries, and two scores,
        the standardized residual and the log predictive density, at the fitted hyperparameters and mean model weights.
        A gradient-enhanced model's point is left out with its derivatives. Observations conditioned on since the fit
        count as points."""
        return self._fitted_posterior().calc_leave_one_out()

    # ── The fitted model ─────────────────────────────────────────────────────

    def hp_val_struct(self) -> _core.HpVal:
        """The hyperparameters, as a copy: the fit's, or for a posterior made or loaded without one, the posterior's.

        As in C++, hp_sig2_f_val and hp_sig2_f_grad are set only when the data asked for that noise to be estimated,
        which a posterior file records from format 1.2 on.
        """
        if self._mll_optz_result is not None:
            return _core.HpVal(self._mll_optz_result.hp_val_struct)
        posterior = self._fitted_posterior()
        hp_val_struct = _core.HpVal()
        hp_val_struct.hp_gamma_vec = posterior.hp_gamma_vec()
        hp_val_struct.hp_kern_extra_vec = posterior.hp_kern_extra_vec()
        hp_val_struct.hp_sig2_k = posterior.hp_sig2_k()
        if self._is_noise_var_estimated:
            hp_val_struct.hp_sig2_f_val = posterior.post_model_info().sig2_f_val
        if self._is_f_grad_noise_var_estimated:
            hp_val_struct.hp_sig2_f_grad = posterior.post_model_info().sig2_f_grad
        return hp_val_struct

    def posterior(self) -> _core.GpPosterior:
        """The posterior predict() evaluates, for the C++ interface's queries and diagnostics. Not a copy: conditioning
        it in place changes what predict() returns, while mll() and mll_optz_result() stay the fit's."""
        return self._fitted_posterior()

    def mll_optz_result(self) -> _core.MllOptzResult:
        """The fit: every optimization, where each started and stopped, and why."""
        if self._mll_optz_result is None:
            raise RuntimeError("mll_optz_result() needs a fit; a posterior made or loaded without one has none.")
        return self._mll_optz_result

    def optz_opts(self) -> _core.OptzOptions:
        """The options, as a copy: set once, in the constructor."""
        return _core.OptzOptions(self._optz_opts)

    def hp_beta_vec(self) -> NDArray[np.float64]:
        """The mean model weights, solved in closed form."""
        return self._fitted_posterior().hp_beta_vec()

    def mll(self) -> float:
        """The MLL of the posterior: the fit's, unless n_post_cond_obs_max > 0 raised its nugget."""
        return self._fitted_posterior().mll()

    def kernel_id(self) -> _core.KernelId:
        """The posterior's kernel, or before one exists, the kernel the options name."""
        if self._posterior is not None:
            return self._posterior.kernel_id()
        return self._optz_opts.model_options.kernel_id

    def to_summary_string(self, label: str = "") -> str:
        """A short report of the fit."""
        return self.mll_optz_result().to_summary_string(label)

    # ── Save and load ────────────────────────────────────────────────────────

    def save_precompute(self, path: str | os.PathLike[str], note: str = "", include_variance_data: bool = True) -> None:
        """Save the posterior to an HDF5 file that load_posterior, in Python or C++, reads back.

        include_variance_data=False stores only what the mean needs, a smaller file that cannot return variances.
        """
        self._fitted_posterior().save_precompute(os.fspath(path), note, include_variance_data)

    @classmethod
    def load_posterior(cls, path: str | os.PathLike[str]) -> Self:
        """Load a posterior saved with save_precompute. It predicts; it holds no fit.

        The file is checked, not which fit wrote it; load_posterior_verified checks that too. optz_opts()
        then holds the model options the file records: the kernel, the mean model, the symmetry, cond_max and
        both eigenvalue bounds. The fit options stay at their defaults.
        """
        posterior = _core.load_posterior(os.fspath(path))
        optz_opts = _core.OptzOptions()
        optz_opts.model_options = posterior.model_options()
        gp = cls(optz_opts)
        gp._set_posterior(posterior, None)
        return gp

    def load_posterior_verified(
        self,
        path: str | os.PathLike[str],
        X_train_mat: ArrayLike,
        f_val_train_vec: ArrayLike,
        hp_val_struct: _core.HpVal,
        *,
        sig2_f_val: float | ArrayLike = 0.0,
        f_grad_train_mat: ArrayLike | None = None,
        sig2_f_grad: float | ArrayLike = 0.0,
        n_train_w_der: int | None = None,
        n_dim_w_der: int | None = None,
        n_post_cond_obs_max: int = 0,
    ) -> Self:
        """Load a posterior, refusing a file that this model's options, these data and hp_val_struct did not produce.

        n_post_cond_obs_max is as in fit, and must be the value the file was built with.
        """
        train_data = self._make_train_data(
            X_train_mat, f_val_train_vec, sig2_f_val, f_grad_train_mat, sig2_f_grad, n_train_w_der, n_dim_w_der
        )
        posterior = _core.load_posterior_verified(
            os.fspath(path),
            train_data,
            hp_val_struct,
            self._optz_opts.model_options,
            _make_post_build_opts(n_post_cond_obs_max),
        )
        self._set_posterior(posterior, None)
        return self

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _fitted_posterior(self) -> _core.GpPosterior:
        if self._posterior is None:
            raise RuntimeError("This GaussianProcess has no posterior; call fit(X_train_mat, f_val_train_vec) first.")
        return self._posterior

    def __repr__(self) -> str:
        state = "with a posterior" if self._posterior is not None else "not fitted"
        return f"<GaussianProcess kernel_id={self.kernel_id()}, {state}>"
