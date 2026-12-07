# GpFlash naming conventions

The C++ library's names follow these rules, so a name says what a value is and its shape. The Python package uses the
same words, but its arrays hold one point per row, as NumPy and PyTorch do, and their names omit the shape:
`X_train_mat` is `(n_train, n_dim)`.

## Case

- Types and enum values are PascalCase: `TrainingData`, `NoiseRequest::NoiseFree`.
- Functions and variables are snake_case.
- Macros are upper case with the `GPFLASH_` prefix: `GPFLASH_CHECK`.
- Constants are upper case: `MEAN_MODEL_DEGREE_MAX`. The cache file layout is the exception: its format version and
  slot indices (`cache_format_version`, `slot_n_dim`) are lower case, as positions in a file.
- A matrix named after its math symbol keeps the symbol's capital: `X`, `K`, `L`, `Sigma`, `Basis`. Inside a longer
  name, `Sigma` and `Psi` are lower case: `lin_sol_sigma_residual_vec`, `psi_diag_vec`.
- A class's private members end in `_`: `post_precompute_`. Internal functions and structs are in a `detail` namespace.
- In the tests, constants are `kName`.

## Words

A word means one thing wherever it appears, and a quantity the library already names keeps that name. Use a word from
this file or plain English; do not coin one.

- `f` is the target function, the function a model is fitted to, and `f_val` its value: `f_val_train_vec`. Write
  "target function" in full: a bare "target" can be a CMake or hardware target.
- The objective is what the optimizer minimizes: the negative MLL, or with priors, the negative of the MLL plus the log
  prior.
- Name every gradient: the MLL gradient (with respect to the hyperparameters), the posterior gradient (the query points)
  or the objective's gradient (the optimizer's search variables).
- `train` marks training points and what is observed there, `post` posterior query points and outputs:
  `X_ndim_ntrain_mat`, `mean_post_vec`.
- `var` is a variance computed from the model or the data: `var_post_vec`, `noise_var_vec`. A sigma squared in the model
  equation is `sig2_` instead (below).
- Bare `data` is the training data (`train_data`), or what a cache file holds (`has_variance_data`).

## Prefixes

| Prefix | For | Example |
|---|---|---|
| `n_` | a count | `n_train`, `n_hp` |
| `i_` | a loop index | `i_train` |
| `idx_` | a stored position, or a vector of them | `idx_best` |
| `hp_` | a hyperparameter, and what describes one | `hp_gamma_vec`, `hp_gamma_lb_vec` |
| `sig2_` | a sigma squared in the model equation `Sigma = hp_sig2_k (K + eta W) + V` | `sig2_f_val`, `hp_sig2_k` |
| `d_<numerator>_d_<denominator>` | a derivative | `d_mll_d_hp_gamma_vec` |
| `lin_sol_<A>_<b>` | the solve `A^-1 b` | `lin_sol_L_f_val_train_vec` is `L^-1 f_val_train` |

A function's name starts with a verb that says what it does or returns:

| Verb | Does or returns |
|---|---|
| `calc_` | a value |
| `build_`, `make_` | a struct |
| `eval_` | the MLL or the posterior at given inputs |
| `solve_` | a linear solve |
| `fill_`, or any verb with `_inplace` such as `add_` | writes an argument in place |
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
| `_lb`, `_ub`, `_init` | a lower bound, an upper bound, a starting value | `hp_sig2_k_lb` |
| `_inner_prod`, `_sq_norm` | an inner product, a squared norm | `ydot_train_sq_norm_vec` |
| `_request` | what a noise variance asks for | `noise_request` |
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

## Index letters in comments

- `i` and `j` index training points, `a` and `b` the points of a kernel's pair sums, `p` query points.
- `d` indexes a dimension, as a subscript or in a sum: `hp_gamma_d`, `x_id`, `sum_d`. On its own, `d` is the derivative
  operator: write `hp_gamma_d`, not "entry d".
- A chain rule built on `h^(r,l)` or `h^(gamma,l)` uses `l` and `m`, as the paper does, and `l` also indexes a
  hyperparameter block. `m` is not a count, except in LAPACK's signatures.

## Abbreviations

A name spells a word out unless it is listed here.

| Abbreviation | Meaning |
|---|---|
| `abs` | absolute |
| `chol` | Cholesky |
| `coef` | coefficient |
| `cond` | condition number (`cond_max`); in `n_cond_obs` and `n_post_cond_obs_max`, conditioning on observations |
| `corr` | correlation (the scaled matrix `Sigma_corr`) |
| `cov` | covariance |
| `det` | determinant (`ln_det_sigma`) |
| `diag` | diagonal |
| `diff` | difference |
| `dim` | dimension |
| `dist` | distance |
| `eig` | eigenvalue |
| `elem` | element |
| `fun` | function object: `kern_fun` |
| `grad` | gradient |
| `hp` | hyperparameter |
| `idx` | index |
| `ind` | independent (`n_ind_optz` independent optimizations) |
| `init` | starting value |
| `inv` | inverse |
| `kern`, `kmat` | kernel, kernel matrix |
| `lb`, `ub` | lower bound, upper bound |
| `len` | length |
| `lin_sol` | linear solve |
| `ln` | natural logarithm |
| `mll` | marginal log likelihood |
| `obj` | objective |
| `obs` | observation, a point a posterior is conditioned on after its build |
| `optz` | optimization |
| `opts` | options |
| `post` | posterior |
| `precon` | preconditioning |
| `prod` | product |
| `ptr` | pointer |
| `rel` | relative |
| `rhs` | right-hand side |
| `sig2` | a variance written as sigma squared |
| `sq` | squared |
| `stddev` | standard deviation |
| `str` | string |
| `sym` | symmetric |
| `tol` | tolerance |
| `val` | value |
| `var` | variance |

## Symbols from the paper

Symbols from the model and the GpFlash paper keep their names: `gamma` the inverse length scales, `eta` a nugget, `beta`
the mean model weights, `rho` the rational quadratic shape, and `Psi`, `rdot` and `Ydot` as in the paper. The README's
"Model conventions" gives the covariance `Sigma` they build.
