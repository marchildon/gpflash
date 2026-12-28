"""GpFlash as a scikit-learn regressor: GpFlashRegressor fits and predicts as GaussianProcessRegressor does, so
scikit-learn's pipelines, cross-validation and hyperparameter searches, and tools that take a scikit-learn regressor
with predict(X, return_std=True), use GpFlash's fit and posterior. This module requires scikit-learn; import gpflash
does not import it."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from . import _core  # pyright: ignore[reportPrivateUsage]  (the package's own compiled module)
from ._gp import GaussianProcess

__all__ = ["GpFlashRegressor"]

# The largest seed sample_y draws from a random_state that is not an int.
_SEED_MAX = 2**31 - 1

# x_spread_method's names, as the kernels' are: lower case with underscores.
_X_SPREAD_METHOD_BY_NAME = {
    "none": _core.XSpreadMethod.None_,
    "std_dev": _core.XSpreadMethod.StdDev,
    "percentile_range": _core.XSpreadMethod.PercentileRange,
    "mad": _core.XSpreadMethod.Mad,
}


class GpFlashRegressor(RegressorMixin, BaseEstimator):
    """An exact Gaussian process regressor, fitted by maximizing the marginal log likelihood (MLL), as a scikit-learn
    estimator.

    Parameters
    ----------
    kernel : str, KernelId or KernelSpec, default "matern_5_2"
        The kernel, by name or KernelId, or a gpflash.KernelSpec for one on some of the inputs or a sum of products.
    mean_model_degree : int, default 0
        The mean model: a constant, plus x_d^degree for each input dimension d when the degree is 1 or more.
    sig2_f_val : float or "estimate", default "estimate"
        The noise variance on the values: "estimate" for the fit to estimate it, 0 for noise-free data, a positive
        value for a known noise variance.
    n_ind_optz : int, default 1
        The number of optimizations of the MLL, from different starts, the best kept: 1 for one optimization from the
        default start, more for a multistart fit.
    x_spread_method : str or XSpreadMethod, default "none"
        Search each length scale in units of its input dimension's spread: "std_dev", "percentile_range" (from the
        5th to 95th percentiles, robust to outliers), "mad" (from the median absolute deviation, more robust still) or
        "none". Each is scaled to equal the standard deviation for normally distributed inputs. The length-scale
        bounds are then read relative to the spread, so inputs in any units, such as a raw [0, 1e6] range, are fitted
        as if scaled; the model and every result stay in the inputs' units.
    x_scale_vec : array-like or None, default None
        The spread given, 1 entry or n_features, each > 0, in place of x_spread_method.
    n_ind_optz_at_once : int, default 1
        How many of the n_ind_optz optimizations run at once, on one thread each. More is often faster, but each
        further one takes an n_samples by n_samples matrix of memory.

    The other options, such as priors, bounds and symmetry, are GaussianProcess's, through its OptzOptions; they are not
    parameters here, as an OptzOptions cannot be pickled, which joblib's parallel cross-validation needs.

    Attributes
    ----------
    gp_ : GaussianProcess
        The fitted model, for everything GpFlash offers beyond scikit-learn's interface, such as make_sample_paths and
        calc_leave_one_out.
    n_features_in_ : int
    X_train_, y_train_ : ndarray
        The training points, (n_samples, n_features), and values, (n_samples).
    mll_ : float
        The MLL at the fitted hyperparameters.

    A pickled regressor keeps its training data and fitted hyperparameters and rebuilds the posterior when loaded, at
    the cost of one factorization; gp_.mll_optz_result(), the fit's record, is not kept.
    """

    def __init__(
        self,
        kernel: str | _core.KernelId | _core.KernelSpec = "matern_5_2",
        mean_model_degree: int = 0,
        sig2_f_val: float | str = "estimate",
        n_ind_optz: int = 1,
        x_spread_method: str | _core.XSpreadMethod = "none",
        x_scale_vec: ArrayLike | None = None,
        n_ind_optz_at_once: int = 1,
    ) -> None:
        # scikit-learn's convention: store the parameters as given; fit checks them.
        self.kernel = kernel
        self.mean_model_degree = mean_model_degree
        self.sig2_f_val = sig2_f_val
        self.n_ind_optz = n_ind_optz
        self.x_spread_method = x_spread_method
        self.x_scale_vec = x_scale_vec
        self.n_ind_optz_at_once = n_ind_optz_at_once

    def _make_optz_opts(self) -> _core.OptzOptions:
        optz_opts = _core.OptzOptions()
        optz_opts.model_options.kernel_spec = self.kernel
        optz_opts.model_options.mean_model_degree_vec = [int(self.mean_model_degree)]
        n_ind_optz = int(self.n_ind_optz)
        if n_ind_optz < 1:
            raise ValueError(f"n_ind_optz must be at least 1; got {self.n_ind_optz}.")
        optz_opts.n_ind_optz = n_ind_optz
        n_ind_optz_at_once = int(self.n_ind_optz_at_once)
        if n_ind_optz_at_once < 1:
            raise ValueError(f"n_ind_optz_at_once must be at least 1; got {self.n_ind_optz_at_once}.")
        optz_opts.n_ind_optz_at_once = n_ind_optz_at_once
        if isinstance(self.x_spread_method, _core.XSpreadMethod):
            optz_opts.x_spread_method = self.x_spread_method
        elif isinstance(self.x_spread_method, str) and self.x_spread_method in _X_SPREAD_METHOD_BY_NAME:
            optz_opts.x_spread_method = _X_SPREAD_METHOD_BY_NAME[self.x_spread_method]
        else:
            raise ValueError(
                f"x_spread_method must be one of {sorted(_X_SPREAD_METHOD_BY_NAME)} or an XSpreadMethod; "
                f"got {self.x_spread_method!r}."
            )
        if self.x_scale_vec is not None:
            optz_opts.x_scale_vec = np.atleast_1d(np.asarray(self.x_scale_vec, dtype=np.float64))
        return optz_opts

    def fit(self, X: ArrayLike, y: ArrayLike) -> GpFlashRegressor:
        """Fit the hyperparameters to the (n_samples, n_features) points X and their values y, (n_samples)."""
        X_train_mat, y_train_vec = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        self.X_train_ = X_train_mat
        self.y_train_ = np.asarray(y_train_vec, dtype=np.float64)
        self.gp_ = GaussianProcess(self._make_optz_opts()).fit(self.X_train_, self.y_train_, sig2_f_val=self.sig2_f_val)
        self.mll_ = self.gp_.mll()
        return self

    def predict(
        self,
        X: ArrayLike,
        return_std: bool = False,
        return_cov: bool = False,
        return_mean_grad: bool = False,
        return_std_grad: bool = False,
    ) -> NDArray[np.float64] | tuple[NDArray[np.float64], ...]:
        """The posterior mean at the (n_samples, n_features) points X, (n_samples), and with return_std its standard
        deviation, (n_samples), or with return_cov its covariance, (n_samples, n_samples): of the target function,
        without the noise, as GaussianProcessRegressor's with a noise variance given as alpha. gp_.predict(X,
        include_noise=True) gives the variance with it, as with a WhiteKernel.

        return_mean_grad and return_std_grad add the gradients of the mean and the standard deviation with respect to
        the points, each (n_samples, n_features), in that order after the mean and standard deviation: scikit-optimize's
        interface, through which its acquisition functions are optimized by gradient (acq_optimizer="lbfgs").
        return_std_grad needs return_std. Where the standard deviation is 0 its gradient is set to 0, as
        scikit-optimize's own regressor sets it."""
        if return_std and return_cov:
            raise RuntimeError("predict returns the standard deviation or the covariance, not both.")
        if return_cov and (return_mean_grad or return_std_grad):
            raise RuntimeError("predict returns no gradients with the covariance.")
        if return_std_grad and not return_std:
            raise ValueError("return_std_grad needs return_std.")
        check_is_fitted(self)
        X_post_mat = validate_data(self, X, dtype=np.float64, reset=False)
        if return_cov:
            return self._predict_cov(X_post_mat)
        post_prediction = self.gp_.predict(
            X_post_mat,
            return_var=return_std,
            return_mean_grad=return_mean_grad,
            return_var_grad=return_std_grad,
        )
        mean_post_vec = post_prediction.mean_post_vec
        assert mean_post_vec is not None
        prediction_list: list[NDArray[np.float64]] = [mean_post_vec]
        if return_std:
            assert post_prediction.var_post_vec is not None
            std_post_vec = np.sqrt(post_prediction.var_post_vec)
            prediction_list.append(std_post_vec)
        if return_mean_grad:
            assert post_prediction.d_mean_post_d_x_post_mat is not None
            prediction_list.append(post_prediction.d_mean_post_d_x_post_mat)
        if return_std_grad:
            assert post_prediction.d_var_post_d_x_post_mat is not None
            # d(std)/d(x) = d(var)/d(x) / (2 std), and 0 where std is 0.
            std_col_vec = std_post_vec[:, np.newaxis]
            d_std_post_d_x_post_mat = np.divide(
                post_prediction.d_var_post_d_x_post_mat,
                2.0 * std_col_vec,
                out=np.zeros_like(post_prediction.d_var_post_d_x_post_mat),
                where=std_col_vec > 0.0,
            )
            prediction_list.append(d_std_post_d_x_post_mat)
        return prediction_list[0] if len(prediction_list) == 1 else tuple(prediction_list)

    def _predict_cov(self, X_post_mat: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The mean and the exact joint covariance, without the nugget that guarantees its factorization."""
        joint_post_opts = _core.JointPosteriorOptions()
        joint_post_opts.add_cov_nugget = False
        joint_post_result = self.gp_.posterior().eval_joint_post(X_post_mat, joint_post_opts).result()
        mean_post_vec = joint_post_result.mean_ngroup_ngrouppoint_mat[0]
        cov_post_mat = joint_post_result.cov_ngroup_ngrouppoint_ngrouppoint_cube[0]
        return mean_post_vec, cov_post_mat

    def sample_y(
        self, X: ArrayLike, n_samples: int = 1, random_state: int | np.random.RandomState | None = 0
    ) -> NDArray[np.float64]:
        """n_samples joint samples of the target function at the (n_samples_X, n_features) points X,
        (n_samples_X, n_samples), as GaussianProcess.sample_post draws them. An int random_state is the seed, so the
        samples are the same on every platform."""
        check_is_fitted(self)
        X_post_mat = validate_data(self, X, dtype=np.float64, reset=False)
        if isinstance(random_state, (int, np.integer)):
            seed = int(random_state)
        else:
            seed = int(check_random_state(random_state).randint(_SEED_MAX))
        return self.gp_.sample_post(X_post_mat, int(n_samples), seed=seed)

    # ── Pickling ─────────────────────────────────────────────────────────────

    def __getstate__(self) -> dict[str, Any]:
        """The parameters and, once fitted, the data and hyperparameters, from which __setstate__ rebuilds gp_."""
        state = dict(super().__getstate__())  # a copy: on Python 3.11+ the base returns the instance's own __dict__
        gp = state.pop("gp_", None)
        if gp is not None:
            hp_val_struct = gp.hp_val_struct()
            state["_hp_val_state"] = {
                "hp_gamma_vec": np.asarray(hp_val_struct.hp_gamma_vec),
                "hp_kern_extra_vec": np.asarray(hp_val_struct.hp_kern_extra_vec),
                "hp_kern_weight_vec": np.asarray(hp_val_struct.hp_kern_weight_vec),
                "hp_sig2_k": hp_val_struct.hp_sig2_k,
                "hp_sig2_f_val": hp_val_struct.hp_sig2_f_val,
            }
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        hp_val_state = state.pop("_hp_val_state", None)
        super().__setstate__(state)
        if hp_val_state is None:
            return
        hp_val_struct = _core.HpVal()
        for name, value in hp_val_state.items():
            setattr(hp_val_struct, name, value)
        self.gp_ = GaussianProcess(self._make_optz_opts()).make_posterior(
            self.X_train_, self.y_train_, hp_val_struct, sig2_f_val=self.sig2_f_val
        )
