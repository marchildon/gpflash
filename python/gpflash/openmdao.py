"""GpFlash as an OpenMDAO surrogate model: GpFlashSurrogate fits each output of a MetaModelUnStructuredComp and gives
its exact derivatives in the inputs. This module requires OpenMDAO; import gpflash does not import it."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from openmdao.surrogate_models.surrogate_model import SurrogateModel

from . import _core  # pyright: ignore[reportPrivateUsage]  (the package's own compiled module)
from ._gp import GaussianProcess
from ._named_opts import make_optz_opts

__all__ = ["GpFlashSurrogate"]


class GpFlashSurrogate(SurrogateModel):
    """An exact Gaussian process for a MetaModelUnStructuredComp, fitted by maximizing the marginal log likelihood.

    Its prediction is the posterior mean and its linearization the mean's gradient. An output with several entries gets
    a fit of its own for each.

    Parameters
    ----------
    **kwargs
        The options, which OpenMDAO also sets as surrogate.options[name]:

        kernel, mean_model_degree, n_ind_optz, n_ind_optz_at_once, x_spread_method, x_scale_vec
            As GpFlashRegressor's (gpflash.sklearn), with the same defaults.
        sig2_f_val : float or "estimate", default 0
            The noise variance on the training outputs: 0 for noise-free data, as most simulations give, a positive
            value for a known noise variance, or "estimate" for the fit to estimate it.
        f_grad_train : array-like or None, default None
            The derivatives of the training outputs, (n_train, n_output, n_dim), or (n_train, n_dim) for an output with
            one entry, which makes the model gradient-enhanced. OpenMDAO does not pass them, so they are an option of
            the one output's surrogate. n_dim counts every entry of every input, in the order of the component's
            add_input calls, and the points are in the order of the training data.
        sig2_f_grad : float or "estimate", default 0
            The noise variance on those derivatives.
        eval_rmse : bool, default False
            Whether predict also returns the posterior standard deviation, which OpenMDAO keeps as the output's "rmse"
            metadata. It is that of the target function, without the noise.

    Attributes
    ----------
    gp_list : list of GaussianProcess
        The fitted model of each entry of the output, for everything GpFlash offers beyond OpenMDAO's interface.
    """

    # OpenMDAO 3.46 reshapes what vectorized_predict returns to the shape of one point, so this class does not define
    # it: with vec_size above 1, OpenMDAO then calls predict point by point.

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.gp_list: list[GaussianProcess] = []

    def _declare_options(self) -> None:
        options = self.options
        options.declare("kernel", default="matern_5_2", desc="The kernel: a name, a KernelId or a KernelSpec.")
        options.declare(
            "mean_model_degree",
            default=0,
            desc="0 for a constant mean, or the one power of each input added to it: 2 adds x^2, not x.",
        )
        options.declare("sig2_f_val", default=0.0, desc="The outputs' noise variance, or 'estimate'.")
        options.declare("n_ind_optz", default=1, desc="The number of optimizations; more than 1 is a multistart fit.")
        options.declare("n_ind_optz_at_once", default=1, desc="How many of them run at once.")
        options.declare("x_spread_method", default="auto", desc="The spread each length scale is searched relative to.")
        options.declare("x_scale_vec", default=None, desc="That spread given, in place of x_spread_method.")
        options.declare("f_grad_train", default=None, desc="The derivatives of the training outputs.")
        options.declare("sig2_f_grad", default=0.0, desc="Their noise variance, or 'estimate'.")
        options.declare("eval_rmse", default=False, types=bool, desc="Whether predict returns the standard deviation.")

    def _make_f_grad_train_cube(self, n_train: int, n_output: int, n_dim: int) -> NDArray[np.float64] | None:
        """f_grad_train as (n_train, n_output, n_dim), or None."""
        if self.options["f_grad_train"] is None:
            return None
        f_grad_train_array = np.asarray(self.options["f_grad_train"])
        if f_grad_train_array.ndim == 2 and n_output == 1:
            f_grad_train_array = f_grad_train_array[:, np.newaxis, :]
        if f_grad_train_array.shape != (n_train, n_output, n_dim):
            raise _core.InvalidInputError(
                f"f_grad_train must be (n_train, n_output, n_dim), here {(n_train, n_output, n_dim)}; "
                f"got shape {np.shape(self.options['f_grad_train'])}."
            )
        return f_grad_train_array

    def train(self, x: ArrayLike, y: ArrayLike) -> None:
        """Fit each column of y, (n_train, n_output) or (n_train), to the (n_train, n_dim) points x."""
        X_train_mat = np.asarray(x)
        Y_train_mat = np.asarray(y)
        if Y_train_mat.ndim == 1:
            Y_train_mat = Y_train_mat[:, np.newaxis]
        n_output = Y_train_mat.shape[1]
        f_grad_train_cube = self._make_f_grad_train_cube(X_train_mat.shape[0], n_output, X_train_mat.shape[1])
        names = ("kernel", "mean_model_degree", "n_ind_optz", "n_ind_optz_at_once", "x_spread_method", "x_scale_vec")
        optz_opts = make_optz_opts(**{name: self.options[name] for name in names})
        self.gp_list = [
            GaussianProcess(optz_opts).fit(
                X_train_mat,
                Y_train_mat[:, i_output],
                sig2_f_val=self.options["sig2_f_val"],
                f_grad_train_mat=None if f_grad_train_cube is None else f_grad_train_cube[:, i_output, :],
                sig2_f_grad=self.options["sig2_f_grad"],
            )
            for i_output in range(n_output)
        ]
        super().train(x, y)

    def predict(self, x: ArrayLike) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The posterior mean of each output entry at the one point x, (n_output), and with the option eval_rmse its
        standard deviation, (n_output)."""
        super().predict(x)  # refuses a model that is not trained
        return_var = self.options["eval_rmse"]
        X_post_mat = np.asarray(x).reshape(1, -1)
        post_predictions = [gp.predict(X_post_mat, return_var=return_var) for gp in self.gp_list]
        mean_vec = np.array([post_prediction.mean_post_vec[0] for post_prediction in post_predictions])
        if not return_var:
            return mean_vec
        return mean_vec, np.sqrt([post_prediction.var_post_vec[0] for post_prediction in post_predictions])

    def linearize(self, x: ArrayLike) -> NDArray[np.float64]:
        """The gradient of each output entry's posterior mean at the one point x, (n_output, n_dim)."""
        super().predict(x)  # refuses a model that is not trained
        X_post_mat = np.asarray(x).reshape(1, -1)
        return np.vstack(
            [
                gp.predict(
                    X_post_mat, return_mean=False, return_var=False, return_mean_grad=True
                ).d_mean_post_d_x_post_mat
                for gp in self.gp_list
            ]
        )
