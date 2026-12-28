# GpFlash naming conventions

The C++ library's names follow these rules, so a name says what a value is, its shape, and whether it holds the target
function's values, its gradients or both. The Python package uses the same words, but its arrays hold one point per
row, as NumPy and PyTorch do. An argument's name omits the shape, `X_train_mat`, and a field of a C++ struct carries it
in Python's order: `X_ndim_ntrain_mat` is `X_ntrain_ndim_mat` there.

## Case

- Types and enum values are PascalCase: `TrainingData`, `NoiseRequest::NoiseFree`.
- Functions and variables are snake_case.
- Macros are upper case with the `GPFLASH_` prefix: `GPFLASH_CHECK`.
- Constants are upper case: `MEAN_MODEL_DEGREE_MAX`. The cache file layout is the exception: its format version and
  slot indices (`cache_format_version`, `slot_n_dim`) are lower case, as positions in a file.
- A matrix named after its math symbol keeps the symbol's capital: `X`, `K`, `L`, `Sigma`, `Basis`. Inside a longer
  name, `Sigma` and `Psi` are lower case: `lin_sol_sigma_residual_vec`, `psi_diag_vec`. A matrix named with plain words
  is lower case: `cov_mat`, `adjoint_col_mat`.
- A class's private members end in `_`: `post_precompute_`. Internal functions and structs are in a `detail` namespace.
- In the tests, constants are `kName`.

## Words

A word means one thing wherever it appears, and a quantity the library already names keeps that name. Use a word from
this file or plain English; do not coin one. One letter names an index or a symbol in a comment's formula, never a value
in the code: `kern_val`, not `k`. The BLAS and LAPACK wrappers keep the standard argument names.

- `f` is the target function, the function a model is fitted to. Write "target function" in full: a bare "target" can
  be a CMake or hardware target.
- `f_val` is its value (`f_val_train_vec`), `f_grad` its gradient, or the part of it that is given
  (`f_grad_train_nder_ntrainwder_mat`), and `f_data` its evaluations, everything observed: the values alone, or the
  values and gradients together. A name that must hold with or without gradient data says `f_data` (`f_data_train_vec`);
  one that means the values alone says `f_val`. In prose: the values, gradients and evaluations of the target function,
  with "gradient data" short for the second.
- A model fitted to the gradients of the target function is gradient-enhanced in prose and `has_f_grad` in code.
  `with_f_grad` marks a function that exists only for such a model, before any trailing `_inplace`, `_vec`, `_mat` or
  `_batch`: `calc_kmat_point_column_with_f_grad_inplace`.
- The objective is what the optimizer minimizes: the negative MLL, or with priors, the negative of the MLL plus the log
  prior.
- A gradient is the whole vector, `grad`, and a derivative is one entry of it, `der`: `sig2_f_grad` is the noise on the
  gradient data, `f_der_row_sum` a sum over rows that hold one derivative each. A name uses these short forms, and prose
  spells the words out.
- `n_der` counts the derivatives at a point that has them, one for each input of `idx_dim_w_der_vec`, and
  `n_train_w_der` the points that have them, those of `idx_train_w_der_vec`: `nder` and `ntrainwder` in a shape. A point
  without them is `val_only`.
- Name every gradient that is not the target function's: the MLL gradient (with respect to the hyperparameters), the
  posterior gradient (the query points) or the objective's gradient (the optimizer's search variables).
- `train` marks training points and what is observed there, `post` posterior query points and outputs:
  `X_ndim_ntrain_mat`, `mean_post_vec`.
- `n_row` counts the rows of `Sigma`, of `f_data_train_vec` and of the mean model basis: `n_train` for a gradient-free
  model and `n_train + n_train_w_der n_der` for a gradient-enhanced one, where each point's value row is followed
  by its derivative rows, if any. A row is a value row or a derivative row in prose, and `f_val_row` or `f_der_row` in a
  name: `f_val_row_sum`.
- `var` is a variance computed from the model or the data: `var_post_vec`, `noise_var_vec`. A sigma squared in the model
  equation is `sig2_` instead (below).
- Bare `data` is the training data (`train_data`), or what a cache file holds (`has_variance_data`).

## Prefixes

| Prefix | For | Example |
|---|---|---|
| `n_` | a count | `n_train`, `n_hp` |
| `i_` | a loop index | `i_train` |
| `idx_` | a stored position, or a vector of them | `idx_best`, `f_val_row_idx_vec` |
| `hp_` | a hyperparameter, and what describes one | `hp_gamma_vec`, `hp_sig2_k` |
| `sig2_` | a sigma squared in the model equation `Sigma = hp_sig2_k (K + eta W) + V` | `sig2_f_val`, `hp_sig2_k` |
| `d_<numerator>_d_<denominator>` | a derivative | `d_mll_d_hp_gamma_vec` |
| `d2_<numerator>_d_<a>_d_<b>` | a second derivative | `d2_kern_d_r_d_r_mat` |
| `lin_sol_<A>_<b>` | the solve `A^-1 b` | `lin_sol_L_f_data_train_vec` is `L^-1 f_data_train` |

A function's name starts with a verb that says what it does or returns, except an accessor, which has the name of what
it returns (`n_row()`, `kernel_spec()`):

| Verb | Does or returns |
|---|---|
| `calc_` | a value |
| `build_`, `make_` | a struct |
| `eval_` | the MLL or the posterior at given inputs |
| `solve_` | a linear solve |
| `fill_`, or any verb with `_inplace` such as `add_` | writes an argument in place |
| `add_` | adds to an argument; the name says what is added: `add_term_hp_grad` |
| `check_` | raises unless a precondition holds; returns nothing |
| `is_`, `has_` | a boolean |
| `to_` | a conversion |
| `parse_`, `classify_` | a name's enum value, a value's enum case |
| `select_` | one of its inputs |
| `save_`, `load_`, `peek_` | a file written, read, or its header read without the rest |

## Suffixes

| Suffix | For | Example |
|---|---|---|
| `_vec`, `_mat`, `_cube` | a vector, a matrix, a 3-D array; also on a function that returns one | `calc_basis_mat` |
| `_lower` | a matrix of which only the lower triangle, diagonal included, is valid | `L_mat_lower` |
| `_val` | a number, where the name does not already read as one; mid-name, the value as opposed to its derivative | `objective_val`, `kern_diag_val_vec` |
| `_lb`, `_ub`, `_init` | a lower bound, an upper bound, a starting value | `sample_lb_vec`, `hp_gamma.lb_vec` |
| `_inner_prod`, `_sq_norm` | an inner product, a squared norm | `ydot_train_sq_norm_vec` |
| `_request` | what a noise variance asks for: the input whose sign selects the case, or that case | `sig2_noise_request`, `f_val_noise_request` |
| `_ptr` | a raw pointer into an array | `hp_kern_extra_ptr` |
| `_out` | an output argument | `grad_vec_out` |
| `_struct` | a struct whose bare name would read as a value | `hp_val_struct` |
| `_opts` | an options struct | `model_opts` |
| `_name`, `_str` | a name string, a formatted string | `field_name` |
| `_tensor` | a PyTorch tensor, in the Python package | `X_post_tensor` |
| `_ref` | a reference value to compare against, in the tests | `mean_ref_vec` |

## Shapes

A matrix's or cube's name carries its shape, one count per dimension, each written without the underscore of its
`n_` count: `X_ndim_ntrain_mat` is `(n_dim, n_train)`, one point per column. A shape token names one count everywhere it
appears, so two counts never share one: a joint posterior group's `n_joint` points are `njoint`, and with its shared
points, `n_group_point` of them, `ngrouppoint`.

## Arguments

No call passes several values whose meaning only their order gives. Name each by an enum value or a struct's field, and
where the signature stays, label a literal with its parameter's name, `/*idx_factor_skip=*/-1`, which clang-tidy's
`bugprone-argument-comment` checks. Arguments that describe one thing go in a struct: `PairBlock`, `KernHpCount`.

## Blocks

`blk` is the `(n_der + 1)` square block of one pair of points in a gradient-enhanced model: `K_blk`, `adjoint_blk_ptr`.
A block's parts are named row kind, then column kind: `adjoint_val_grad_vec` is the value row's derivative columns.

## Index letters in comments

- `i` and `j` index training points, `a` and `b` the points of a kernel's pair sums, `p` query points.
- `d` indexes a dimension, as a subscript or in a sum: `hp_gamma_d`, `x_id`, `sum_d`. On its own, `d` is the derivative
  operator: write `hp_gamma_d` or the derivative row of dimension `i_dim`, not "entry d".
- A chain rule built on `h^(r,l)` or `h^(gamma,l)` uses `l` and `m`, as the paper does, and `l` also indexes a
  hyperparameter block. `m` is not a count, except in LAPACK's signatures.

## Abbreviations

A name spells a word out unless it is listed here.

| Abbreviation | Meaning |
|---|---|
| `abs` | absolute |
| `blk` | block |
| `chol` | Cholesky |
| `coef` | coefficient |
| `cond` | condition number (`cond_max`); in `n_cond_obs` and `n_post_cond_obs_max`, conditioning on observations |
| `corr` | correlation (the scaled matrix `Sigma_corr`) |
| `cov` | covariance |
| `det` | determinant (`ln_det_sigma`) |
| `der` | derivative |
| `diag` | diagonal |
| `diff` | difference |
| `dim` | dimension |
| `dist` | distance |
| `eig` | eigenvalue |
| `elem` | element |
| `eval` | evaluation; in `eval_term`, a term of a sum of kernels or its mirrored form, evaluated by itself |
| `fun` | function object: `kern_fun` |
| `GE`, `GF` | gradient-enhanced, gradient-free, in the tests' comments |
| `grad_enh`, `grad_free` | gradient-enhanced, gradient-free, in the tests' names: `test_gpflash_grad_enh_kernel` |
| `grad` | gradient |
| `hp` | hyperparameter |
| `idx` | index |
| `ind` | independent (`n_ind_optz` independent optimizations) |
| `init` | starting value |
| `inv` | inverse |
| `kern`, `kmat` | kernel, kernel matrix |
| `lb`, `ub` | lower bound, upper bound |
| `len` | length |
| `lhs`, `rhs` | left-hand side, right-hand side |
| `lin_sol` | linear solve |
| `ln` | natural logarithm |
| `mll` | marginal log likelihood |
| `neg` | negative of |
| `obj` | objective |
| `obs` | observation, a point a posterior is conditioned on after its build |
| `optz` | optimization |
| `opts` | options |
| `post` | posterior |
| `precon` | preconditioning |
| `prod` | product |
| `ptr` | pointer |
| `rel` | relative |
| `sig2` | a variance written as sigma squared |
| `sq` | squared |
| `std`, `stddev` | standard deviation |
| `str` | string |
| `sym` | symmetric |
| `tol` | tolerance |
| `val` | value |
| `var` | variance |
| `w` | with, in `w_der` alone |

## Symbols

Symbols from the model and the GpFlash paper keep their names: `gamma`, `eta`, `beta`, `rho`, `Psi`, `rdot`, `hr`.
[`NOTATION.md`](NOTATION.md) says what each one is, with its equation in the paper.
