"""
GpFlash C++ bindings. Names follow the C++ interface, and arrays have one point per row;
see the gpflash package for the GaussianProcess wrapper.
"""

from __future__ import annotations

import collections.abc
import enum
import typing

import numpy
import numpy.typing

__all__: list[str] = [
    "COND_MAX_DEFAULT",
    "COND_MAX_LIMIT",
    "COND_MAX_MIN",
    "MEAN_MODEL_DEGREE_MAX",
    "CacheInfo",
    "EigMaxUbMethod",
    "EtaResult",
    "FileAccessError",
    "GpPosterior",
    "HpAtBound",
    "HpBlockOptions",
    "HpPrior",
    "HpPriorKind",
    "HpVal",
    "InvalidInputError",
    "JointPosteriorEval",
    "JointPosteriorGrad",
    "JointPosteriorOptions",
    "JointPosteriorResult",
    "KernelFactor",
    "KernelId",
    "KernelSpec",
    "LeaveOneOutResult",
    "LocalOptzOptions",
    "LocalOptzResult",
    "MllHpGrad",
    "MllOptzResult",
    "MllResult",
    "ModelOptions",
    "NotImplementedFeatureError",
    "NumericalFailureError",
    "NumericalOptzAlgorithm",
    "OptzOptions",
    "OptzStopReason",
    "PosteriorBuildOptions",
    "PosteriorModelInfo",
    "PosteriorOptions",
    "PosteriorResult",
    "PosteriorSampleOptions",
    "PosteriorSamplePaths",
    "PriorResult",
    "SamplePathOptions",
    "SamplePathResult",
    "SymmetryKind",
    "SymmetrySpec",
    "TrainingData",
    "XSpreadMethod",
    "calc_default_cache_path",
    "calc_idx_dim_of_hp_gamma_vec",
    "eval_mll",
    "eval_mll_with_metric_grad",
    "fit_and_make_posterior",
    "get_num_threads",
    "kernel_name",
    "load_posterior",
    "load_posterior_verified",
    "make_eta_result",
    "make_posterior",
    "make_posterior_from_fit",
    "n_hp_kern_extra",
    "parse_kernel_id",
    "peek_info",
    "peek_kernel_spec",
    "save_multistart_report",
    "select_hp_with_max_mll",
    "set_num_threads",
    "to_multistart_report_string",
]

class InvalidInputError(ValueError):
    pass

class FileAccessError(InvalidInputError):
    pass

class NumericalFailureError(ArithmeticError):
    pass

class NotImplementedFeatureError(NotImplementedError):
    pass

class KernelId(enum.Enum):
    """
    Which kernel a model uses.
    """

    Linear = ...
    Matern32 = ...
    Matern52 = ...
    Periodic = ...
    Quadratic = ...
    RatQuad = ...
    SqExp = ...
    @classmethod
    def __new__(cls, value): ...

class EigMaxUbMethod(enum.Enum):
    """
    The bound on lambda_max a nugget is sized from.
    """

    Gershgorin = ...
    Trace = ...
    @classmethod
    def __new__(cls, value): ...

class NumericalOptzAlgorithm(enum.Enum):
    """
    The algorithm each local solve uses.
    """

    Ccsaq = ...
    Sqp = ...
    @classmethod
    def __new__(cls, value): ...

class HpPriorKind(enum.Enum):
    """
    The distribution of a prior.
    """

    Gamma = ...
    HalfCauchy = ...
    LogNormal = ...
    None_ = ...
    Normal = ...
    @classmethod
    def __new__(cls, value): ...

class XSpreadMethod(enum.Enum):
    """
    The spread of each input dimension the fit searches hp_gamma relative to.
    """

    Auto = ...
    Mad = ...
    None_ = ...
    PercentileRange = ...
    StdDev = ...
    @classmethod
    def __new__(cls, value): ...

class KernelFactor:
    """
    One registered kernel in a KernelSpec, evaluated on some of the inputs.
    """
    @property
    def idx_dim_vec(self) -> numpy.typing.NDArray[numpy.int64]:
        """
        The inputs it reads, counted from 0; empty for every input.
        """
    @property
    def idx_term(self) -> int:
        """
        The term it belongs to: the factors of a term are multiplied, and the terms added.
        """
    @property
    def kernel_id(self) -> KernelId: ...

class KernelSpec:
    """
    A model's kernel: one of the registered kernels, on every input or on those dims names, or with + and * a sum of
    products of them.

        KernelSpec('matern_5_2', dims=[0, 1]) + KernelSpec('sq_exp', dims=[2]) * KernelSpec('periodic')

    Each kernel has length scales of its own, and each term after the first a weight relative to the first, all fitted.
    A product takes single terms only: write (A + B) * C as A * C + B * C.
    """
    def __add__(self, arg0: KernelSpec) -> KernelSpec: ...
    def __copy__(self) -> KernelSpec: ...
    def __deepcopy__(self, memo: dict) -> KernelSpec: ...
    @typing.overload
    def __eq__(self, arg0: KernelSpec) -> bool: ...
    @typing.overload
    def __eq__(self, arg0: KernelId) -> bool: ...
    def __getstate__(self) -> tuple[list[int]]: ...
    def __hash__(self) -> int: ...
    @typing.overload
    def __init__(self, kernel: KernelSpec | KernelId | str, dims: None = None) -> None:
        """
        The kernel, a name, a KernelId or a KernelSpec, on every input.
        """
    @typing.overload
    def __init__(
        self,
        kernel: KernelSpec | KernelId | str,
        dims: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex],
    ) -> None:
        """
        The kernel on the inputs dims alone, counted from 0, in ascending order.
        """
    def __mul__(self, arg0: KernelSpec) -> KernelSpec: ...
    def __repr__(self) -> str: ...
    def __setstate__(self, arg0: tuple) -> None: ...
    def is_sum_of_products(self) -> bool:
        """
        False for one kernel on every input, True for any other, one kernel on some of them included.
        """
    def kern_factor_vec(self) -> list[KernelFactor]:
        """
        Every kernel in it, in the order written. Those with the same idx_term are multiplied together.
        """
    def kernel_id(self) -> KernelId:
        """
        The one kernel. Raises for a sum of products, which no one KernelId names.
        """
    def n_term(self) -> int:
        """
        The number of terms added together.
        """

class TrainingData:
    """
    What was measured. Fixed for a fit.
    """
    def __copy__(self) -> TrainingData: ...
    def __deepcopy__(self, memo: dict) -> TrainingData: ...
    @typing.overload
    def __init__(self) -> None: ...
    @typing.overload
    def __init__(self, arg0: TrainingData) -> None:
        """
        A copy.
        """
    def __repr__(self) -> str: ...
    @property
    def X_ntrain_ndim_mat(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_train, n_dim) training points, one per row.
        """
    @X_ntrain_ndim_mat.setter
    def X_ntrain_ndim_mat(self, arg1: typing.Any) -> None: ...
    @property
    def f_grad_train_ntrainwder_nder_mat(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_train_w_der, n_der) gradients of the target function, one point per row: (n_train, n_dim) unless a list
        or a count says otherwise. Empty for a gradient-free model.
        """
    @f_grad_train_ntrainwder_nder_mat.setter
    def f_grad_train_ntrainwder_nder_mat(self, arg1: typing.Any) -> None: ...
    @property
    def f_val_train_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_train) values of the target function at those points.
        """
    @f_val_train_vec.setter
    def f_val_train_vec(self, arg1: typing.Any) -> None: ...
    @property
    def idx_dim_w_der_vec(self) -> numpy.typing.NDArray[numpy.int64]:
        """
        (n_der) the inputs with derivatives, as columns of X_ntrain_ndim_mat, one per column of
        f_grad_train_ntrainwder_nder_mat. In any order; empty, the default, for all.
        """
    @idx_dim_w_der_vec.setter
    def idx_dim_w_der_vec(self, arg1: typing.Any) -> None: ...
    @property
    def idx_train_w_der_vec(self) -> numpy.typing.NDArray[numpy.int64]:
        """
        (n_train_w_der) the points with derivatives, as rows of X_ntrain_ndim_mat, one per row of
        f_grad_train_ntrainwder_nder_mat. In any order; empty, the default, for all.
        """
    @idx_train_w_der_vec.setter
    def idx_train_w_der_vec(self, arg1: typing.Any) -> None: ...
    @property
    def n_der(self) -> int:
        """
        Short for an idx_dim_w_der_vec of the first n_der inputs; 0, the default, leaves it unset.
        """
    @n_der.setter
    def n_der(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    @property
    def n_train_w_der(self) -> int:
        """
        Short for an idx_train_w_der_vec of the first n_train_w_der points; 0, the default, leaves it unset.
        """
    @n_train_w_der.setter
    def n_train_w_der(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    @property
    def sig2_f_grad(self) -> float | str | numpy.typing.NDArray[numpy.float64]:
        """
        The noise variance on the gradient data, as sig2_f_val; an array has one entry per column of
        f_grad_train_ntrainwder_nder_mat. Must be 0 without gradient data.
        """
    @sig2_f_grad.setter
    def sig2_f_grad(self, arg1: typing.Any) -> None: ...
    @property
    def sig2_f_val(self) -> float | str | numpy.typing.NDArray[numpy.float64]:
        """
        The noise variance on the values: 0, the default, for noise-free data, a known variance, a 1-D array of known
        variances, one per point, or 'estimate' for the fit to estimate one.
        """
    @sig2_f_val.setter
    def sig2_f_val(self, arg1: typing.Any) -> None: ...

class HpVal:
    """
    The hyperparameters.
    """
    def __copy__(self) -> HpVal: ...
    def __deepcopy__(self, memo: dict) -> HpVal: ...
    @typing.overload
    def __init__(self) -> None: ...
    @typing.overload
    def __init__(self, arg0: HpVal) -> None:
        """
        A copy.
        """
    def __repr__(self) -> typing.Any: ...
    @property
    def hp_gamma_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_dim) inverse length scales, or inverse periods for Periodic; for a sum of products of kernels one per input
        of each factor, in the order calc_idx_dim_of_hp_gamma_vec gives.
        """
    @hp_gamma_vec.setter
    def hp_gamma_vec(self, arg1: typing.Any) -> None: ...
    @property
    def hp_kern_extra_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_hp_kern_extra) the kernel's extra hyperparameters, or empty.
        """
    @hp_kern_extra_vec.setter
    def hp_kern_extra_vec(self, arg1: typing.Any) -> None: ...
    @property
    def hp_kern_weight_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_term - 1) for a sum of products of kernels, the weight of each term after the first, whose weight is 1; empty
        otherwise.
        """
    @hp_kern_weight_vec.setter
    def hp_kern_weight_vec(self, arg1: typing.Any) -> None: ...
    @property
    def hp_sig2_f_grad(self) -> float:
        """
        Estimated noise variance on the gradient data, set only when TrainingData.sig2_f_grad is 'estimate'; negative
        means unset.
        """
    @hp_sig2_f_grad.setter
    def hp_sig2_f_grad(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def hp_sig2_f_val(self) -> float:
        """
        Estimated noise variance on the values, set only when TrainingData.sig2_f_val is 'estimate'; negative means
        unset.
        """
    @hp_sig2_f_val.setter
    def hp_sig2_f_val(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def hp_sig2_k(self) -> float:
        """
        Signal variance; negative means unset.
        """
    @hp_sig2_k.setter
    def hp_sig2_k(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...

class SymmetrySpec:
    """
    An axis-aligned mirror symmetry.
    """
    def __copy__(self) -> SymmetrySpec: ...
    def __deepcopy__(self, memo: dict) -> SymmetrySpec: ...
    @typing.overload
    def __init__(self) -> None: ...
    @typing.overload
    def __init__(self, arg0: SymmetrySpec) -> None:
        """
        A copy.
        """
    def is_on(self) -> bool: ...
    @property
    def is_even_symmetry(self) -> bool:
        """
        Even (True) or odd (False) model.
        """
    @is_even_symmetry.setter
    def is_even_symmetry(self, arg0: bool) -> None: ...
    @property
    def mirror_sign_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_dim) diagonal of the mirror, each +1 or -1; empty means no symmetry.
        """
    @mirror_sign_vec.setter
    def mirror_sign_vec(self, arg1: typing.Any) -> None: ...

class ModelOptions:
    """
    Which model is evaluated.
    """

    has_mean_model_constant: bool
    kmat_eig_max_ub_method: EigMaxUbMethod
    mean_model_eig_max_ub_method: EigMaxUbMethod
    symmetry_spec: SymmetrySpec
    def __copy__(self) -> ModelOptions: ...
    def __deepcopy__(self, memo: dict) -> ModelOptions: ...
    @typing.overload
    def __init__(self) -> None: ...
    @typing.overload
    def __init__(self, arg0: ModelOptions) -> None:
        """
        A copy.
        """
    @property
    def cond_max(self) -> float:
        """
        Condition-number bound that sizes the kernel and mean model nuggets.
        """
    @cond_max.setter
    def cond_max(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def hp_beta_fixed_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_basis) the mean model weights, held at these values: the constant's, those of the nonzero degrees in the
        order of the inputs, then those of the products. Empty, the default, to solve them.
        """
    @hp_beta_fixed_vec.setter
    def hp_beta_fixed_vec(self, arg1: typing.Any) -> None: ...
    @property
    def kernel_spec(self) -> KernelSpec:
        """
        The kernel: a KernelSpec, or a KernelId or a name such as 'sq_exp' for one kernel on every input.
        """
    @kernel_spec.setter
    def kernel_spec(self, arg1: KernelSpec | KernelId | str) -> None: ...
    @property
    def mean_model_degree_vec(self) -> numpy.typing.NDArray[numpy.int64]:
        """
        Power of each x_d in the mean model basis, 0 to MEAN_MODEL_DEGREE_MAX; one entry applies to all.
        """
    @mean_model_degree_vec.setter
    def mean_model_degree_vec(self, arg1: typing.Any) -> None: ...
    @property
    def mean_model_power_nterm_ndim_mat(self) -> numpy.typing.NDArray[numpy.int64]:
        """
        (n_term, n_dim) further mean model basis functions, one per row: the product of every x_d to the power in column
        d, each 0 to MEAN_MODEL_DEGREE_MAX. Empty for none.
        """
    @mean_model_power_nterm_ndim_mat.setter
    def mean_model_power_nterm_ndim_mat(self, arg1: typing.Any) -> None: ...

class HpPrior:
    """
    A prior on every component of one hyperparameter block.
    """

    kind: HpPriorKind
    @staticmethod
    def gamma(
        concentration: typing.SupportsFloat | typing.SupportsIndex, rate: typing.SupportsFloat | typing.SupportsIndex
    ) -> HpPrior:
        """
        The quantity is gamma, with this shape and rate.
        """
    @staticmethod
    def half_cauchy(scale: typing.SupportsFloat | typing.SupportsIndex) -> HpPrior:
        """
        The quantity is half-Cauchy.
        """
    @staticmethod
    def log_normal(
        ln_mean: typing.SupportsFloat | typing.SupportsIndex, ln_stddev: typing.SupportsFloat | typing.SupportsIndex
    ) -> HpPrior:
        """
        The logarithm of the quantity is normal, with this mean and standard deviation.
        """
    @staticmethod
    def normal(
        mean: typing.SupportsFloat | typing.SupportsIndex, stddev: typing.SupportsFloat | typing.SupportsIndex
    ) -> HpPrior:
        """
        The quantity is normal, with this mean and standard deviation.
        """
    def __copy__(self) -> HpPrior: ...
    def __deepcopy__(self, memo: dict) -> HpPrior: ...
    @typing.overload
    def __init__(self) -> None: ...
    @typing.overload
    def __init__(self, arg0: HpPrior) -> None:
        """
        A copy.
        """
    def __repr__(self) -> str: ...
    @property
    def concentration(self) -> float:
        """
        Gamma: the shape.
        """
    @concentration.setter
    def concentration(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def ln_mean(self) -> float:
        """
        LogNormal: the mean of the logarithm of the quantity.
        """
    @ln_mean.setter
    def ln_mean(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def ln_stddev(self) -> float:
        """
        LogNormal: the standard deviation of the logarithm of the quantity.
        """
    @ln_stddev.setter
    def ln_stddev(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def mean(self) -> float:
        """
        Normal: the mean of the quantity.
        """
    @mean.setter
    def mean(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def rate(self) -> float:
        """
        Gamma: the rate, the inverse of the scale.
        """
    @rate.setter
    def rate(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def scale(self) -> float:
        """
        HalfCauchy: the scale.
        """
    @scale.setter
    def scale(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def stddev(self) -> float:
        """
        Normal: the standard deviation of the quantity.
        """
    @stddev.setter
    def stddev(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...

class HpBlockOptions:
    """
    How the fit treats one block of hyperparameters, such as OptzOptions.hp_gamma.
    """
    @property
    def fixed_val_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        The absolute values, > 0, that the fixed components are held at: a number, or one entry per component (or per
        entry of idx_fixed_vec). Empty, the default, fixes none.
        """
    @fixed_val_vec.setter
    def fixed_val_vec(self, arg1: typing.Any) -> None: ...
    @property
    def idx_fixed_vec(self) -> numpy.typing.NDArray[numpy.int64]:
        """
        Which components are fixed, counted from 0, in the order of fixed_val_vec: idx_fixed_vec = [2] with
        fixed_val_vec = [0.5] fixes the third alone. Empty, the default: fixed_val_vec fixes all of them.
        """
    @idx_fixed_vec.setter
    def idx_fixed_vec(self, arg1: typing.Any) -> None: ...
    @property
    def init_val_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        The default start, > 0: a number or one entry per component. Empty, for hp_gamma alone, starts from the spread
        of the inputs.
        """
    @init_val_vec.setter
    def init_val_vec(self, arg1: typing.Any) -> None: ...
    @property
    def lb_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        The lower bound, > 0: a number or one entry per component.
        """
    @lb_vec.setter
    def lb_vec(self, arg1: typing.Any) -> None: ...
    @property
    def prior(self) -> HpPrior:
        """
        The prior on each component, in absolute units; for hp_gamma, set OptzOptions.length_scale_prior instead.
        """
    @prior.setter
    def prior(self, arg0: HpPrior) -> None: ...
    @property
    def ub_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        The upper bound, > lb_vec: a number or one entry per component.
        """
    @ub_vec.setter
    def ub_vec(self, arg1: typing.Any) -> None: ...

class LocalOptzOptions:
    """
    The algorithm and stopping criteria of each optimization.
    """

    algorithm: NumericalOptzAlgorithm
    @property
    def max_evals(self) -> int: ...
    @max_evals.setter
    def max_evals(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    @property
    def rel_obj_tol(self) -> float: ...
    @rel_obj_tol.setter
    def rel_obj_tol(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def rel_step_tol(self) -> float: ...
    @rel_step_tol.setter
    def rel_step_tol(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...

class OptzOptions:
    """
    How the hyperparameters are fitted.
    """

    model_options: ModelOptions
    use_bounds: bool
    def __copy__(self) -> OptzOptions: ...
    def __deepcopy__(self, memo: dict) -> OptzOptions: ...
    @typing.overload
    def __init__(self) -> None: ...
    @typing.overload
    def __init__(self, arg0: OptzOptions) -> None:
        """
        A copy.
        """
    @property
    def hp_gamma(self) -> HpBlockOptions:
        """
        The inverse length scales, one per input a kernel reads.
        """
    @hp_gamma.setter
    def hp_gamma(self, arg0: HpBlockOptions) -> None: ...
    @property
    def hp_kern_extra(self) -> HpBlockOptions:
        """
        The kernel's extras, n_hp_kern_extra components.
        """
    @hp_kern_extra.setter
    def hp_kern_extra(self, arg0: HpBlockOptions) -> None: ...
    @property
    def hp_kern_weight(self) -> HpBlockOptions:
        """
        The weights of a sum's terms after the first, relative to it.
        """
    @hp_kern_weight.setter
    def hp_kern_weight(self, arg0: HpBlockOptions) -> None: ...
    @property
    def hp_sig2_f_grad(self) -> HpBlockOptions:
        """
        The noise variance on the gradients, read when it is estimated.
        """
    @hp_sig2_f_grad.setter
    def hp_sig2_f_grad(self, arg0: HpBlockOptions) -> None: ...
    @property
    def hp_sig2_f_val(self) -> HpBlockOptions:
        """
        The noise variance on the values, read when it is estimated.
        """
    @hp_sig2_f_val.setter
    def hp_sig2_f_val(self, arg0: HpBlockOptions) -> None: ...
    @property
    def hp_sig2_k(self) -> HpBlockOptions:
        """
        The signal variance.
        """
    @hp_sig2_k.setter
    def hp_sig2_k(self, arg0: HpBlockOptions) -> None: ...
    @property
    def hp_val_init_struct(self) -> HpVal:
        """
        Where the first optimization starts, in absolute units; a default HpVal means the default start.
        """
    @hp_val_init_struct.setter
    def hp_val_init_struct(self, arg0: HpVal) -> None: ...
    @property
    def hypercube_sampling_seed(self) -> int: ...
    @hypercube_sampling_seed.setter
    def hypercube_sampling_seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    @property
    def length_scale_prior(self) -> HpPrior:
        """
        The prior on each length scale 1 / hp_gamma.
        """
    @length_scale_prior.setter
    def length_scale_prior(self, arg0: HpPrior) -> None: ...
    @property
    def local_optz(self) -> LocalOptzOptions:
        """
        The algorithm and stopping criteria of each one.
        """
    @local_optz.setter
    def local_optz(self, arg0: LocalOptzOptions) -> None: ...
    @property
    def max_parallel_ind_optz(self) -> int: ...
    @max_parallel_ind_optz.setter
    def max_parallel_ind_optz(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    @property
    def n_ind_optz(self) -> int:
        """
        The number of optimizations, the best kept: 1, the default, from the default start, and the rest from
        Latin-hypercube samples.
        """
    @n_ind_optz.setter
    def n_ind_optz(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    @property
    def n_ind_optz_at_once(self) -> int:
        """
        How many of the n_ind_optz optimizations run at once, on one thread each. 1, the default, runs them one after
        another, each on every thread. More is often faster, but each further one takes an n_row by n_row matrix of
        memory.
        """
    @n_ind_optz_at_once.setter
    def n_ind_optz_at_once(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    @property
    def n_sampled_start_candidate(self) -> int:
        """
        > 0 scores hp_val_init_struct if set, the default start and this many sampled candidates by the fit's objective
        (the MLL, plus the log prior when one is set), and starts the one solve from the best. Refused with n_ind_optz >
        1 or without use_bounds.
        """
    @n_sampled_start_candidate.setter
    def n_sampled_start_candidate(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    @property
    def scale_variance_bounds_by_residual_var(self) -> bool:
        """
        Whether lb, ub and init of the variances are multiples of the data's own variance (the default) or absolute.
        """
    @scale_variance_bounds_by_residual_var.setter
    def scale_variance_bounds_by_residual_var(self, arg0: bool) -> None: ...
    @property
    def x_scale_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        A number or n_dim entries, > 0: the spread s_d given, in place of an x_spread_method. Empty: none.
        """
    @x_scale_vec.setter
    def x_scale_vec(self, arg1: typing.Any) -> None: ...
    @property
    def x_spread_method(self) -> XSpreadMethod:
        """
        Search hp_gamma relative to each input dimension's spread s_d: its bounds are then multiples of 1 / s_d, its
        start 1 / s_d, and length_scale_prior on the length scale in units of s_d. Results stay in the inputs' units.
        Auto, the default, is StdDev, or None_ once hp_gamma's bounds or start or length_scale_prior are set.
        """
    @x_spread_method.setter
    def x_spread_method(self, arg0: XSpreadMethod) -> None: ...

class PosteriorBuildOptions:
    """
    How a posterior is built from a fit; the fit reads none of these.
    """
    def __copy__(self) -> PosteriorBuildOptions: ...
    def __deepcopy__(self, memo: dict) -> PosteriorBuildOptions: ...
    @typing.overload
    def __init__(self) -> None: ...
    @typing.overload
    def __init__(self, arg0: PosteriorBuildOptions) -> None:
        """
        A copy.
        """
    @property
    def n_post_cond_obs_max(self) -> int:
        """
        How many observations the posterior can be conditioned on keeping kappa <= cond_max, when the noise is
        preconditioned with K or each observation has the training's one noise variance; the nugget and factor leave
        room for them.
        """
    @n_post_cond_obs_max.setter
    def n_post_cond_obs_max(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None: ...

class PosteriorOptions:
    """
    Which parts of a posterior query to compute.
    """

    return_mean: bool
    return_mean_grad: bool
    return_var: bool
    return_var_grad: bool
    def __copy__(self) -> PosteriorOptions: ...
    def __deepcopy__(self, memo: dict) -> PosteriorOptions: ...
    @typing.overload
    def __init__(self) -> None: ...
    @typing.overload
    def __init__(self, arg0: PosteriorOptions) -> None:
        """
        A copy.
        """
    @property
    def check_query_finite(self) -> bool:
        """
        Refuse a query with a coordinate that is not finite; cleared, such a point gives NaN in every field. The row
        count is always checked.
        """
    @check_query_finite.setter
    def check_query_finite(self, arg0: bool) -> None: ...
    @property
    def include_mean_model_var(self) -> bool:
        """
        Add the uncertainty in the mean model weights to the variance and its gradient. Refused for a posterior
        conditioned on observations since its build, or loaded from a cache file of format 1.0.
        """
    @include_mean_model_var.setter
    def include_mean_model_var(self, arg0: bool) -> None: ...
    @property
    def include_noise(self) -> bool:
        """
        Give the variance of a new measurement, the target function's plus the model's noise variance, rather than the
        target function's. The mean and the gradients are the same. Refused where the noise was given per training
        point.
        """
    @include_noise.setter
    def include_noise(self, arg0: bool) -> None: ...

class PosteriorSampleOptions:
    """
    How a posterior is sampled.
    """
    def __copy__(self) -> PosteriorSampleOptions: ...
    def __deepcopy__(self, memo: dict) -> PosteriorSampleOptions: ...
    @typing.overload
    def __init__(self) -> None: ...
    @typing.overload
    def __init__(self, arg0: PosteriorSampleOptions) -> None:
        """
        A copy.
        """
    @property
    def add_cov_nugget(self) -> bool:
        """
        Add eta_g to each group's covariance, which guarantees its factorization; clear it for the exact covariance.
        """
    @add_cov_nugget.setter
    def add_cov_nugget(self, arg0: bool) -> None: ...
    @property
    def include_mean_model_var(self) -> bool:
        """
        Add the uncertainty in the mean model weights to the covariance sampled from.
        """
    @include_mean_model_var.setter
    def include_mean_model_var(self, arg0: bool) -> None: ...
    @property
    def include_noise(self) -> bool:
        """
        Sample new measurements, with their noise, rather than the target function, as PosteriorOptions does.
        """
    @include_noise.setter
    def include_noise(self, arg0: bool) -> None: ...

class SamplePathOptions:
    """
    How GpPosterior.make_sample_paths draws its paths.
    """
    def __copy__(self) -> SamplePathOptions: ...
    def __deepcopy__(self, memo: dict) -> SamplePathOptions: ...
    @typing.overload
    def __init__(self) -> None: ...
    @typing.overload
    def __init__(self, arg0: SamplePathOptions) -> None:
        """
        A copy.
        """
    @property
    def n_fourier_term(self) -> int:
        """
        Random Fourier features in each path's prior draw, for each term of a sum of kernels; the paths' covariance
        error is of order sigma_k^2 n_fourier_term^(-1/2), so where the posterior variance is far below sigma_k^2 their
        variance is unreliable, low or high.
        """
    @n_fourier_term.setter
    def n_fourier_term(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None: ...

class JointPosteriorOptions:
    """
    How to evaluate a joint posterior.
    """
    def __copy__(self) -> JointPosteriorOptions: ...
    def __deepcopy__(self, memo: dict) -> JointPosteriorOptions: ...
    @typing.overload
    def __init__(self) -> None: ...
    @typing.overload
    def __init__(self, arg0: JointPosteriorOptions) -> None:
        """
        A copy.
        """
    @property
    def add_cov_nugget(self) -> bool:
        """
        Add eta_g to each covariance's diagonal; clear it for the exact covariance.
        """
    @add_cov_nugget.setter
    def add_cov_nugget(self, arg0: bool) -> None: ...
    @property
    def include_mean_model_var(self) -> bool:
        """
        Add the uncertainty in the mean model weights to each covariance, as PosteriorOptions does.
        """
    @include_mean_model_var.setter
    def include_mean_model_var(self, arg0: bool) -> None: ...
    @property
    def include_noise(self) -> bool:
        """
        Add the noise variance to each covariance's diagonal, for new measurements, as PosteriorOptions does.
        """
    @include_noise.setter
    def include_noise(self, arg0: bool) -> None: ...
    @property
    def keep_grad_data(self) -> bool:
        """
        Keep what the gradient reads; clear it if no gradient will follow.
        """
    @keep_grad_data.setter
    def keep_grad_data(self, arg0: bool) -> None: ...
    @property
    def return_cov_blocks(self) -> bool:
        """
        Return each covariance in blocks, the shared block once, with eta_g in cov_eta_vec rather than added; one set of
        shared points only.
        """
    @return_cov_blocks.setter
    def return_cov_blocks(self, arg0: bool) -> None: ...

class MllHpGrad:
    """
    The MLL's derivative per hyperparameter.
    """
    def __copy__(self) -> MllHpGrad: ...
    def __deepcopy__(self, memo: dict) -> MllHpGrad: ...
    @property
    def d_mll_d_hp_gamma_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        As HpVal.hp_gamma_vec.
        """
    @property
    def d_mll_d_hp_kern_extra_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_hp_kern_extra), or empty.
        """
    @property
    def d_mll_d_hp_kern_weight_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_term - 1) for a sum of products of kernels, or empty.
        """
    @property
    def d_mll_d_hp_sig2_f_grad(self) -> float: ...
    @property
    def d_mll_d_hp_sig2_f_val(self) -> float: ...
    @property
    def d_mll_d_hp_sig2_k(self) -> float: ...
    @property
    def d_mll_d_metric_ndim_ndim_mat(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_dim, n_dim) from eval_mll_with_metric_grad, or empty.
        """

class MllResult:
    """
    What eval_mll returns.
    """
    def __copy__(self) -> MllResult: ...
    def __deepcopy__(self, memo: dict) -> MllResult: ...
    def __repr__(self) -> str: ...
    @property
    def hp_beta_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_basis) mean model weights.
        """
    @property
    def hp_sig2_k(self) -> float:
        """
        The signal variance the MLL is at: solved in closed form, or the one given.
        """
    @property
    def hp_sig2_k_from_closed_form(self) -> bool: ...
    @property
    def kmat_eta(self) -> float:
        """
        The kernel nugget eta in Sigma = hp_sig2_k (K + eta W) + V, W = diag(K); where the noise is preconditioned with
        K, Sigma also carries eta V.
        """
    @property
    def ln_det_sigma(self) -> float:
        """
        ln|Sigma|, Sigma the training covariance with the kernel nugget.
        """
    @property
    def mean_model_eta(self) -> float:
        """
        The mean model nugget, on the diagonal of the weights' Gram matrix; 0 with one weight or none.
        """
    @property
    def mll(self) -> float: ...
    @property
    def mll_hp_grad_struct(self) -> MllHpGrad: ...

class OptzStopReason(enum.Enum):
    """
    Why a local solve stopped.
    """

    EvalBudgetSpent = ...
    Failed = ...
    RoundoffLimited = ...
    ToleranceMet = ...
    @classmethod
    def __new__(cls, value): ...

class LocalOptzResult:
    """
    The outcome of one local solve.
    """
    def __copy__(self) -> LocalOptzResult: ...
    def __deepcopy__(self, memo: dict) -> LocalOptzResult: ...
    @property
    def ln_hp_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        The minimizer, in log-hyperparameter space.
        """
    @property
    def n_eval(self) -> int:
        """
        Objective evaluations.
        """
    @property
    def objective_val(self) -> float:
        """
        At the minimizer; inf when Failed.
        """
    @property
    def stop_reason(self) -> OptzStopReason: ...

class HpAtBound:
    """
    Which hyperparameters a bound is holding.
    """
    def __copy__(self) -> HpAtBound: ...
    def __deepcopy__(self, memo: dict) -> HpAtBound: ...
    def has_any(self) -> bool: ...
    def to_summary_string(self) -> str: ...
    @property
    def hp_gamma_at_bound_vec(self) -> numpy.typing.NDArray[numpy.int64]:
        """
        As HpVal.hp_gamma_vec, 1 or 0; 0 at a fixed component.
        """
    @property
    def hp_kern_extra_at_bound_vec(self) -> numpy.typing.NDArray[numpy.int64]:
        """
        (n_hp_kern_extra), 1 or 0; 0 at a fixed component; empty when the kernel has no extras.
        """
    @property
    def hp_kern_weight_at_bound_vec(self) -> numpy.typing.NDArray[numpy.int64]:
        """
        (n_term - 1), 1 or 0; 0 at a fixed weight; empty without a sum of products of kernels.
        """
    @property
    def hp_sig2_f_grad_at_bound(self) -> bool: ...
    @property
    def hp_sig2_f_val_at_bound(self) -> bool: ...
    @property
    def hp_sig2_k_at_bound(self) -> bool: ...

class MllOptzResult:
    """
    What select_hp_with_max_mll returns.
    """
    def __copy__(self) -> MllOptzResult: ...
    def __deepcopy__(self, memo: dict) -> MllOptzResult: ...
    def build_best_local_optz_result(self) -> LocalOptzResult:
        """
        The winning solve; its stop_reason says why it stopped.
        """
    def calc_at_bound_flags_vec(
        self, i_ind_optz: typing.SupportsInt | typing.SupportsIndex
    ) -> numpy.typing.NDArray[numpy.int64]:
        """
        Which entries optimization i_ind_optz left on a bound, 1 or 0 each, in the search's order.
        """
    @typing.overload
    def calc_hp_at_bound_struct(self) -> HpAtBound:
        """
        Which hyperparameters the winning optimization left on a bound.
        """
    @typing.overload
    def calc_hp_at_bound_struct(self, i_ind_optz: typing.SupportsInt | typing.SupportsIndex) -> HpAtBound:
        """
        Which hyperparameters optimization i_ind_optz left on a bound.
        """
    def calc_n_at_bound(self, i_ind_optz: typing.SupportsInt | typing.SupportsIndex) -> int:
        """
        How many hyperparameters optimization i_ind_optz left on a bound; idx_best() is the winner.
        """
    def calc_n_failed_start(self) -> int: ...
    def has_hp_prior(self) -> bool:
        """
        Whether a searched hyperparameter had a prior, so the fit maximized the MLL plus the log prior.
        """
    def idx_best(self) -> int: ...
    def is_hp_sig2_k_fixed(self) -> bool:
        """
        Whether hp_sig2_k.fixed_val_vec held hp_sig2_k; pass it as eval_mll's is_hp_sig2_k_fixed to reproduce the fit.
        """
    def mll(self) -> float: ...
    def mll_plus_ln_prior(self) -> float:
        """
        What a fit with priors maximizes; the MLL without them.
        """
    def n_ind_optz_run(self) -> int: ...
    def n_total_mll_eval(self) -> int: ...
    def n_total_mll_grad_eval(self) -> int: ...
    def to_summary_string(self, label: str = "") -> str: ...
    @property
    def hp_beta_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_basis) mean model weights at the winner.
        """
    @property
    def hp_val_struct(self) -> HpVal: ...
    @property
    def kmat_eta(self) -> float:
        """
        The kernel nugget at the winner, as MllResult's.
        """
    @property
    def ln_det_sigma(self) -> float:
        """
        ln|Sigma| at the winner, as MllResult's.
        """
    @property
    def ln_prior_val(self) -> float:
        """
        The log prior at the winner; 0 without a prior.
        """
    @property
    def mean_model_eta(self) -> float:
        """
        The mean model nugget at the winner, as MllResult's.
        """
    @property
    def model_options(self) -> ModelOptions: ...
    @property
    def optimality(self) -> float:
        """
        Projected gradient norm at the winner.
        """
    @property
    def x_spread_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_dim) the spread hp_gamma was searched relative to; empty when it was searched in the inputs' units.
        """

class PosteriorResult:
    """
    What a posterior query returns.
    """
    def __copy__(self) -> PosteriorResult: ...
    def __deepcopy__(self, memo: dict) -> PosteriorResult: ...
    @property
    def d_mean_post_d_x_post_npost_ndim_mat(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_post, n_dim), or empty.
        """
    @property
    def d_var_post_d_x_post_npost_ndim_mat(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_post, n_dim), or empty.
        """
    @property
    def mean_post_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_post), or empty.
        """
    @property
    def var_post_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_post), or empty.
        """

class LeaveOneOutResult:
    """
    What GpPosterior.calc_leave_one_out computes: leave-one-out at every point.
    """
    @property
    def log_predictive_density_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_train) the log density of the point's value under that prediction, noise included; higher is better.
        """
    @property
    def nugget_noise_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_train) the value's noise variance and the nugget; var_post_vec plus this is a new observation's variance
        there, s^2.
        """
    @property
    def residual_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_train) the point's value minus the mean the other points give there.
        """
    @property
    def standardized_residual_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_train) residual_vec / s, a standard normal draw where the model is right.
        """
    @property
    def var_post_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_train) the target function's variance there, given the other points.
        """

class PriorResult:
    """
    What GpPosterior.eval_prior computes.
    """
    @property
    def cov_prior_mat(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_post, n_post) sigma_k^2 times the kernel, without the nugget or noise.
        """
    @property
    def mean_prior_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_post) the mean model.
        """

class SamplePathResult:
    """
    What PosteriorSamplePaths.eval_paired computes.
    """
    @property
    def d_path_val_d_x_post_npost_ndim_mat(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_post, n_dim), or empty unless return_grad.
        """
    @property
    def path_val_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_post) each point's value on its own path.
        """

class JointPosteriorResult:
    """
    What GpPosterior.eval_joint_post computes.
    """
    def __copy__(self) -> JointPosteriorResult: ...
    def __deepcopy__(self, memo: dict) -> JointPosteriorResult: ...
    @property
    def cov_eta_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_group) each group's nugget eta_g, added to its diagonal unless return_cov_blocks; 0 with add_cov_nugget off.
        """
    @property
    def cov_joint_ngroup_njoint_njoint_cube(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        With return_cov_blocks: (n_group, n_joint, n_joint), each group's joint block.
        """
    @property
    def cov_joint_shared_ngroup_njoint_nshared_cube(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        With return_cov_blocks: (n_group, n_joint, n_shared), each group's joint-by-shared block.
        """
    @property
    def cov_ngroup_ngrouppoint_ngrouppoint_cube(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_group, n_shared + n_joint, n_shared + n_joint), entry g group g's covariance; empty with return_cov_blocks.
        """
    @property
    def cov_shared_nshared_nshared_mat(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        With return_cov_blocks: (n_shared, n_shared), the shared points' block, the same in every group.
        """
    @property
    def mean_ngroup_ngrouppoint_mat(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_group, n_shared + n_joint), row g the means of group g.
        """

class JointPosteriorGrad:
    """
    An objective's derivative with respect to the joint posterior's query points.
    """
    def __copy__(self) -> JointPosteriorGrad: ...
    def __deepcopy__(self, memo: dict) -> JointPosteriorGrad: ...
    @property
    def d_obj_d_x_post_ngroup_njoint_ndim_cube(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_group, n_joint, n_dim), each group's joint points.
        """
    @property
    def d_obj_d_x_shared_nshared_ndim_mat(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_shared n_set, n_dim), each set's summed over the groups that read it, set s in rows from s n_shared on.
        """

class JointPosteriorEval:
    """
    A joint posterior evaluation, and its gradient with respect to the query points.
    """
    def calc_d_obj_d_x_post(
        self,
        d_obj_d_mean_ngroup_ngrouppoint_mat: typing.Any,
        d_obj_d_cov_ngroup_ngrouppoint_ngrouppoint_cube: typing.Any,
    ) -> JointPosteriorGrad:
        """
        An objective's derivative with respect to the query points, shared and joint, from its derivatives with respect
        to the means, (n_group, n_group_point), and the covariances, (n_group, n_group_point, n_group_point).
        """
    def calc_d_obj_d_x_post_blocks(
        self,
        d_obj_d_mean_ngroup_ngrouppoint_mat: typing.Any,
        d_obj_d_cov_shared_nshared_nshared_mat: typing.Any,
        d_obj_d_cov_joint_shared_ngroup_njoint_nshared_cube: typing.Any,
        d_obj_d_cov_joint_ngroup_njoint_njoint_cube: typing.Any,
        d_obj_d_cov_eta_vec: typing.Any,
    ) -> JointPosteriorGrad:
        """
        An objective's derivative with respect to the query points, for an evaluation with return_cov_blocks, from its
        derivatives with respect to the means, the shared block, each joint-by-shared block (which stands for its
        transpose too), each joint block and the nuggets, (n_group).
        """
    def result(self) -> JointPosteriorResult:
        """
        The means and covariances.
        """

class SymmetryKind(enum.Enum):
    """
    The symmetry a cache file records.
    """

    Even = ...
    None_ = ...
    Odd = ...
    @classmethod
    def __new__(cls, value): ...

class PosteriorModelInfo:
    """
    The model a posterior was fitted to, and what that fit scored.
    """
    def __copy__(self) -> PosteriorModelInfo: ...
    def __deepcopy__(self, memo: dict) -> PosteriorModelInfo: ...
    def __repr__(self) -> str: ...
    def to_summary_string(self) -> str: ...
    @property
    def cond_max(self) -> float: ...
    @property
    def input_hash(self) -> int: ...
    @property
    def is_sig2_f_grad_estimated(self) -> bool:
        """
        Whether the fit estimated sig2_f_grad rather than being given it; false from a file before format 1.2.
        """
    @property
    def is_sig2_f_val_estimated(self) -> bool:
        """
        Whether the fit estimated sig2_f_val rather than being given it; false from a file before format 1.2.
        """
    @property
    def kernel_spec(self) -> KernelSpec:
        """
        The kernel.
        """
    @property
    def kmat_eig_max_ub_method(self) -> EigMaxUbMethod: ...
    @property
    def kmat_eta(self) -> float:
        """
        The kernel nugget the posterior was built with, as MllResult's; 0 from a file of format 1.0, or saved again from
        one.
        """
    @property
    def mean_model_eig_max_ub_method(self) -> EigMaxUbMethod: ...
    @property
    def mean_model_eta(self) -> float:
        """
        The mean model nugget the posterior was built with, as MllResult's; 0 from a file of format 1.0, or saved again
        from one.
        """
    @property
    def mll(self) -> float: ...
    @property
    def n_post_cond_obs_max(self) -> int:
        """
        The observations its kernel nugget leaves room for; 0 from a file of format 1.0.
        """
    @property
    def sig2_f_grad(self) -> float:
        """
        The noise variance on the gradient data the fit used; 0 without gradient data.
        """
    @property
    def sig2_f_grad_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_der) the noise variances per input the fit used, where those were given; empty otherwise.
        """
    @property
    def sig2_f_val(self) -> float:
        """
        The noise variance on the values the fit used.
        """
    @property
    def sig2_f_val_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_train) the per-point noise variances the fit used, where those were given; empty otherwise.
        """

class CacheInfo:
    """
    What a cache file says about itself, read without loading its arrays.
    """
    def __copy__(self) -> CacheInfo: ...
    def __deepcopy__(self, memo: dict) -> CacheInfo: ...
    def to_summary_string(self, label: str = "") -> str: ...
    @property
    def format_minor_version(self) -> int: ...
    @property
    def format_version(self) -> int: ...
    @property
    def has_f_grad(self) -> bool:
        """
        True for a gradient-enhanced model's file.
        """
    @property
    def has_fixed_mean_model_weights(self) -> bool:
        """
        Whether the mean model weights were given (ModelOptions.hp_beta_fixed_vec) rather than solved.
        """
    @property
    def has_idx_dim_w_der_vec(self) -> bool:
        """
        Whether the inputs with derivatives were listed (TrainingData.idx_dim_w_der_vec) and are not simply the first
        ones in order.
        """
    @property
    def has_idx_train_w_der_vec(self) -> bool:
        """
        Whether the points with derivatives were listed (TrainingData.idx_train_w_der_vec) and are not simply the first
        ones in order.
        """
    @property
    def has_mean_model_constant(self) -> bool: ...
    @property
    def has_mean_model_var_data(self) -> bool:
        """
        Whether the file holds what the mean model variance reads; False without solved mean model weights, without the
        variance data, and for a file of format 1.0 or saved again from one.
        """
    @property
    def has_sig2_f_grad_vec(self) -> bool:
        """
        Whether the derivatives' noise was given per input; it is then in post_model_info.sig2_f_grad_vec.
        """
    @property
    def has_sig2_f_val_vec(self) -> bool:
        """
        Whether the noise variances were given per point; they are then in post_model_info.sig2_f_val_vec.
        """
    @property
    def has_variance_data(self) -> bool:
        """
        False for a mean-only file.
        """
    @property
    def hp_sig2_k(self) -> float: ...
    @property
    def n_der(self) -> int:
        """
        The inputs with derivatives: n_dim where all have them, 0 for a gradient-free model.
        """
    @property
    def n_dim(self) -> int: ...
    @property
    def n_feature(self) -> int: ...
    @property
    def n_mean_model_term(self) -> int:
        """
        The rows of ModelOptions.mean_model_power_nterm_ndim_mat.
        """
    @property
    def n_train(self) -> int: ...
    @property
    def n_train_w_der(self) -> int:
        """
        The points with derivatives: n_train where all have them, 0 for a gradient-free model.
        """
    @property
    def note(self) -> str:
        """
        What the writer passed to save_precompute.
        """
    @property
    def post_model_info(self) -> PosteriorModelInfo: ...
    @property
    def saved_unix_time_s(self) -> int:
        """
        Seconds since the Unix epoch.
        """
    @property
    def symmetry_kind(self) -> SymmetryKind: ...
    @property
    def version_major(self) -> int:
        """
        The writing release.
        """
    @property
    def version_minor(self) -> int: ...
    @property
    def version_patch(self) -> int: ...

class PosteriorSamplePaths:
    """
    Functions drawn from a posterior (GpPosterior.make_sample_paths), each evaluable anywhere: Matheron's rule on a
    random Fourier feature draw of the prior. They outlive the posterior and do not change with it.
    """
    def __copy__(self) -> PosteriorSamplePaths: ...
    def __deepcopy__(self, memo: dict) -> PosteriorSamplePaths: ...
    def eval(self, X_npost_ndim_mat: typing.Any) -> numpy.typing.NDArray[numpy.float64]:
        """
        Every path at the (n_post, n_dim) points, (n_post, n_path).
        """
    def eval_paired(
        self, X_npost_ndim_mat: typing.Any, idx_path_vec: typing.Any, return_grad: bool = False
    ) -> SamplePathResult:
        """
        Point p of the (n_post, n_dim) points on path idx_path_vec[p], and with return_grad the gradient with respect to
        the point.
        """
    def n_dim(self) -> int: ...
    def n_fourier_term(self) -> int: ...
    def n_path(self) -> int: ...

class GpPosterior:
    """
    A fitted posterior: queries, the joint posterior, conditioning on more observations, and saving to a cache file.
    """
    def __copy__(self) -> GpPosterior: ...
    def __deepcopy__(self, memo: dict) -> GpPosterior: ...
    def calc_leave_one_out(self) -> LeaveOneOutResult:
        """
        Leave-one-out at every row, the conditioned observations' included, at the same hyperparameters and mean model
        weights, from one O(n_train^3) inverse.
        """
    def calc_obs_nugget_noise_vec(
        self, X_nobs_ndim_mat: typing.Any, noise_var_vec: typing.Any
    ) -> numpy.typing.NDArray[numpy.float64]:
        """
        What conditioning adds to the covariance's diagonal at (n_obs, n_dim) points: the nugget and the noise.
        """
    @typing.overload
    def calc_sample_post_cube(
        self,
        X_ngroup_njoint_ndim_cube: typing.Any,
        n_sample: typing.SupportsInt | typing.SupportsIndex,
        seed: typing.SupportsInt | typing.SupportsIndex = 0,
        post_sample_opts: PosteriorSampleOptions = ...,
    ) -> numpy.typing.NDArray[numpy.float64]:
        """
        n_sample samples of the target function at each group of (n_group, n_joint, n_dim) points, joint within a group,
        (n_group, n_joint, n_sample).
        """
    @typing.overload
    def calc_sample_post_cube(
        self,
        X_ngroup_njoint_ndim_cube: typing.Any,
        std_normal_ngroup_njoint_nsample_cube: typing.Any,
        post_sample_opts: PosteriorSampleOptions = ...,
    ) -> numpy.typing.NDArray[numpy.float64]:
        """
        The same from given standard normals, (n_group, n_joint, n_sample).
        """
    @typing.overload
    def calc_sample_post_mat(
        self,
        X_npost_ndim_mat: typing.Any,
        n_sample: typing.SupportsInt | typing.SupportsIndex,
        seed: typing.SupportsInt | typing.SupportsIndex = 0,
        post_sample_opts: PosteriorSampleOptions = ...,
    ) -> numpy.typing.NDArray[numpy.float64]:
        """
        n_sample joint samples of the target function at the (n_post, n_dim) points, (n_post, n_sample). The same seed
        gives the same standard normals on every platform, so the samples agree up to rounding.
        """
    @typing.overload
    def calc_sample_post_mat(
        self,
        X_npost_ndim_mat: typing.Any,
        std_normal_npost_nsample_mat: typing.Any,
        post_sample_opts: PosteriorSampleOptions = ...,
    ) -> numpy.typing.NDArray[numpy.float64]:
        """
        The same from given standard normals, (n_post, n_sample).
        """
    def condition_on_observations(self, obs_data: TrainingData) -> GpPosterior:
        """
        A new posterior, this one given obs_data too, at the same hyperparameters and mean model weights. The noise of
        obs_data must be known: sig2_f_val a number or an array.
        """
    def condition_on_observations_inplace(self, obs_data: TrainingData) -> None:
        """
        The same, changing this posterior rather than returning a new one.
        """
    def eval(self, X_npost_ndim_mat: typing.Any, post_opts: PosteriorOptions = ...) -> PosteriorResult:
        """
        Query at (n_post, n_dim) points, one per row, or at one 1-D point.
        """
    def eval_joint_post(
        self,
        X_ngroup_njoint_ndim_cube: typing.Any,
        joint_post_opts: JointPosteriorOptions = ...,
        X_shared_nshared_ndim_mat: typing.Any = None,
    ) -> JointPosteriorEval:
        """
        The joint posterior of each group of points. X_ngroup_njoint_ndim_cube is (n_group, n_joint, n_dim), or 2-D
        (n_post, n_dim) for one group. X_shared_nshared_ndim_mat, if given, leads every group: (n_shared, n_dim), or
        (n_set, n_shared, n_dim) sets, group g led by set g // (n_group // n_set).
        """
    def eval_prior(self, X_npost_ndim_mat: typing.Any) -> PriorResult:
        """
        The prior at the (n_post, n_dim) points: the mean model, and sigma_k^2 times the kernel.
        """
    def has_mean_model_var_data(self) -> bool:
        """
        Whether a query can include the mean model variance. False for a mean-only file, a format 1.0 file or one saved
        again from it, or a posterior conditioned since its build; True with no mean model weights.
        """
    def has_variance_data(self) -> bool:
        """
        False for a posterior loaded from a mean-only cache file.
        """
    def hp_beta_vec(self) -> numpy.typing.NDArray[numpy.float64]: ...
    def hp_gamma_vec(self) -> numpy.typing.NDArray[numpy.float64]: ...
    def hp_kern_extra_vec(self) -> numpy.typing.NDArray[numpy.float64]: ...
    def hp_kern_weight_vec(self) -> numpy.typing.NDArray[numpy.float64]: ...
    def hp_sig2_k(self) -> float: ...
    def input_hash(self) -> int: ...
    def kernel_name(self) -> str:
        """
        The name of its kernel.
        """
    def kernel_spec(self) -> KernelSpec:
        """
        The kernel; kernel_name() names it.
        """
    def lin_sol_sigma_residual_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_row) the posterior mean's weights v = Sigma^-1 (f_data_train - Basis hp_beta_vec), so mean(x) = basis(x)^T
        hp_beta_vec + hp_sig2_k k_*^T v. Gradient-enhanced, each point owns consecutive rows: its value, then its
        derivatives, if it has any. The points with derivatives come first, in the order of
        TrainingData.idx_train_w_der_vec where it is given.
        """
    def make_sample_paths(
        self,
        n_path: typing.SupportsInt | typing.SupportsIndex,
        seed: typing.SupportsInt | typing.SupportsIndex = 0,
        sample_path_opts: SamplePathOptions = ...,
    ) -> PosteriorSamplePaths:
        """
        n_path functions drawn from this posterior, a PosteriorSamplePaths. The same seed gives the same paths on every
        platform, up to rounding. The paths hold the mean model weights fixed, so they leave out the mean model
        variance.
        """
    def mll(self) -> float: ...
    def model_options(self) -> ModelOptions:
        """
        The model options the fit used, as far as the posterior records them; a field the record leaves unset keeps its
        default.
        """
    def n_cond_obs(self) -> int:
        """
        Observations conditioned on since the build.
        """
    def n_dim(self) -> int: ...
    def n_feature(self) -> int: ...
    def n_train(self) -> int: ...
    def post_model_info(self) -> PosteriorModelInfo:
        """
        The record of the fit this posterior came from.
        """
    def save_precompute(self, path: str, note: str = "", include_variance_data: bool = True) -> None:
        """
        Save to an HDF5 cache file that load_posterior, in Python or C++, reads back.
        """

class EtaResult:
    """
    The nugget make_eta_result sizes for a matrix M, and the row that sets it.
    """
    @property
    def active_row_M_precon_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_row) P^-1 M P^-1 along that row, zero at its own entry; empty where no row sets the bound.
        """
    @property
    def eig_max_ub_M_precon(self) -> float:
        """
        The bound on lambda_max(P^-1 M P^-1) eta was sized from, before the margin.
        """
    @property
    def eta(self) -> float:
        """
        The nugget: M + eta P P, P = diag(sqrt(diag(M))).
        """
    @property
    def idx_M_precon_max_abs_row_sum(self) -> int:
        """
        The row that sets Gershgorin's bound; -1 for the trace bound or a matrix of one row.
        """
    @property
    def precon_scale_vec(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        (n_row) sqrt(diag(M)).
        """

def _count_openblas_own_threads() -> tuple[int, int]:
    """
    (OpenBLAS's threads, GpFlash's), where OpenBLAS runs threads of its own; (0, 0) for any other BLAS.
    """

def _make_build_info() -> dict:
    """
    How the module was built and what it loaded, for show_config.
    """

def calc_default_cache_path(
    kernel_spec: KernelSpec | KernelId | str, train_data: TrainingData, directory: str = ""
) -> str:
    """
    A readable cache filename from the kernel and the training set's shape.
    """

def calc_idx_dim_of_hp_gamma_vec(
    kernel_spec: KernelSpec | KernelId | str, n_dim: typing.SupportsInt | typing.SupportsIndex
) -> numpy.typing.NDArray[numpy.int64]:
    """
    (n_hp_gamma) the input each entry of HpVal.hp_gamma_vec scales: every input once for one kernel, and for a sum of
    products each factor's inputs in turn.
    """

def eval_mll(
    train_data: TrainingData,
    hp_val_struct: HpVal,
    model_opts: ModelOptions,
    return_mll_grad: bool = False,
    *,
    is_hp_sig2_k_fixed: bool = False,
) -> MllResult:
    """
    The marginal log likelihood, and the MLL gradient when asked. On noise-free data hp_sig2_k is solved in closed form
    unless is_hp_sig2_k_fixed is set, as for a fit with hp_sig2_k.fixed_val_vec (MllOptzResult.is_hp_sig2_k_fixed()).
    """

def eval_mll_with_metric_grad(
    train_data: TrainingData, hp_val_struct: HpVal, model_opts: ModelOptions, *, is_hp_sig2_k_fixed: bool = False
) -> MllResult:
    """
    eval_mll with the MLL gradient and MllHpGrad.d_mll_d_metric_ndim_ndim_mat, the symmetric derivative with respect to
    the metric M of the kernel's distance (x - y)^T M (x - y), at M = I. Takes one sq_exp, matern_5_2, matern_3_2 or
    rat_quad kernel with hp_gamma_vec all 1, a constant or zero mean model, kmat_eig_max_ub_method = Trace, and
    gradients in every input or none.
    """

def fit_and_make_posterior(train_data: TrainingData, optz_opts: OptzOptions = ...) -> GpPosterior:
    """
    Fit, then build the posterior, in one call.
    """

def get_num_threads() -> int:
    """
    The most threads a computation started from this Python thread uses.
    """

def kernel_name(kernel_spec: KernelSpec | KernelId | str) -> str:
    """
    The kernel's name, such as 'matern_5_2', or 'matern_5_2[0,1] + sq_exp[2] * periodic[0]' for a sum of products.
    """

def load_posterior(path: str) -> GpPosterior:
    """
    Load a posterior saved with GpPosterior.save_precompute. Checks the file, not which fit wrote it.
    """

def load_posterior_verified(
    path: str,
    train_data: TrainingData,
    hp_val_struct: HpVal,
    model_opts: ModelOptions,
    post_build_opts: PosteriorBuildOptions = ...,
) -> GpPosterior:
    """
    Load a posterior, refusing a file these inputs did not produce.
    """

def make_eta_result(
    M_mat: typing.Any,
    cond_max: typing.SupportsFloat | typing.SupportsIndex = 10000000000.0,
    eig_max_ub_method: EigMaxUbMethod = ...,
    eig_max_ub_margin: typing.SupportsFloat | typing.SupportsIndex = 0.0,
) -> EtaResult:
    """
    The nugget GpFlash adds to the symmetric matrix M_mat (only its lower triangle is read), by the rule its fits use,
    with the row that sets it.
    """

def make_posterior(
    train_data: TrainingData,
    hp_val_struct: HpVal,
    model_opts: ModelOptions,
    post_build_opts: PosteriorBuildOptions = ...,
) -> GpPosterior:
    """
    Build a posterior from hyperparameters held directly.
    """

def make_posterior_from_fit(
    train_data: TrainingData, mll_optz_result: MllOptzResult, post_build_opts: PosteriorBuildOptions = ...
) -> GpPosterior:
    """
    Build the posterior of a fit; train_data must be the data the fit read.
    """

def n_hp_kern_extra(kernel_spec: KernelSpec | KernelId | str, n_dim: typing.SupportsInt | typing.SupportsIndex) -> int:
    """
    How many entries HpVal.hp_kern_extra_vec holds for this kernel in n_dim dimensions, over all the factors of a sum of
    products.
    """

def parse_kernel_id(kernel_name: str) -> KernelId:
    """
    The KernelId for a name such as 'sq_exp'; raises InvalidInputError for an unknown one.
    """

def peek_info(path: str) -> CacheInfo:
    """
    Read a cache file's header without loading its arrays.
    """

def peek_kernel_spec(path: str) -> KernelSpec:
    """
    The kernel a cache file was written with.
    """

def save_multistart_report(report_path: str, mll_optz_result: MllOptzResult, label: str = "") -> None:
    """
    Write the long fit report to a file, replacing any file there.
    """

def select_hp_with_max_mll(train_data: TrainingData, optz_opts: OptzOptions = ...) -> MllOptzResult:
    """
    Fit the hyperparameters by maximizing the MLL.
    """

def set_num_threads(n_thread: typing.Any) -> None:
    """
    Set the most threads each computation uses, from any Python thread, in place of OMP_NUM_THREADS; None goes back to
    it. Small models and batches may use fewer. A BLAS that keeps its own thread count, as Accelerate does, is not
    affected.
    """

def to_multistart_report_string(mll_optz_result: MllOptzResult, label: str = "") -> str:
    """
    The long fit report: the fit, a row per optimization, where each landed and started, and the terms.
    """

COND_MAX_DEFAULT: float = 10000000000.0
COND_MAX_LIMIT: float = 10000000000000.0
COND_MAX_MIN: float = 10.0
MEAN_MODEL_DEGREE_MAX: int = 2
__version__: str
