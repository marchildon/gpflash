# GpFlash notation

The code and its comments use the symbols of the GpFlash paper,
[arXiv:2610.16861](https://arxiv.org/abs/2610.16861), written in plain text. This file defines each one and gives its
equation number in the paper. "Ours" marks what the paper does not have. How names are formed from these symbols is in
[`NAMING_CONVENTIONS.md`](NAMING_CONVENTIONS.md).

In the comments:

- `^T` is a transpose, `.*` or `(.)` the elementwise product, `<A, B>` the sum of the entries of `A .* B`, and `tr` the
  trace.
- `d(a)/d(b)` is the derivative of `a` in `b`.
- `i` and `j` count points and `l` counts inputs: `x_i` is training point `i`, and `r_l` is entry `l` of `r_vec`.
- `x'` is a query point, where the posterior is evaluated. A subscript `*` marks a covariance with query points.
- A dot, as in `Xdot`, marks scaled points and distances.

The paper stores one point per row, and the C++ code one per column.

## The model

The target function `f` has a Gaussian process prior: a mean, and a covariance `hp_sig2_k k(x, y)` between its values at
two points `x` and `y`.

| Code | Paper | What it is |
|---|---|---|
| `x`, `X` | $x$, $X$ | a point, with `n_dim` inputs, and the matrix of the `n_train` training points |
| `f_data_train` | $\tilde{f}$, (1) | the evaluations of `f` at the training points: its values, and in a gradient-enhanced model also its gradients. It has `n_row` entries, `n_train` without gradients |
| `k`, `k(x, y)` | $k(x, y)$ | the kernel function of two points, one of those in the [README](README.md#kernels) or a sum of products of them |
| `K` | $K$, (3) | the kernel matrix: `K_ij = k(x_i, x_j)` for the training points |
| `hp_sig2_k`, `sigma_k^2` | $\hat{\sigma}_K^2$, (4) | the signal variance, which multiplies the kernel |
| `gamma`, `hp_gamma_vec` | $\hat{\gamma}$, (3) | the inverse length scales, one per input. For `periodic`, the inverse periods |
| `rho` | $\hat{\rho}$, (21) | the shape of `rat_quad` |
| `amp`, `hp_amplitude_vec` | $\hat{a}$, (22) | the amplitudes of `periodic`, one per input |
| `hp_kern_extra_vec` | | the hyperparameters a kernel has beyond `gamma`: `rho` or `amp` |

## Scaled points: X, Y and Ydot

A kernel is evaluated on scaled points. The paper scales the inputs, $\dot{x} = \hat{\gamma} \odot x$. The code has a
step before that, the kernel's feature map, which turns `X` into `Y`. It is `Y` that is scaled, so the result is `Ydot`:

```
X  -- feature map -->  Y  -- scaling -->  Ydot
```

| Kernels | `Y` | `Ydot` |
|---|---|---|
| all but `periodic` | `X`: there is no feature map | `gamma .* x` for each point, the paper's `Xdot` |
| `periodic` | two features for each input, `cos(2 pi gamma_l x_l)` and `sin(2 pi gamma_l x_l)` | each feature times the amplitude `amp_l` |

So `Ydot` and the paper's $\dot{X}$ are the same for every kernel but `periodic`. The map lets `periodic` use the code
of the other kernels: it is the squared exponential kernel of its `Ydot`. Code that serves only kernels without a
feature map says `Xdot`.

For a stationary kernel, one that depends on two points only through their difference, the points are first centered by
subtracting `x_center_vec`. The shift does not change the kernel, and it reduces rounding errors. All the kernels are
stationary but `linear` and `quadratic`.

| Code | Paper | What it is |
|---|---|---|
| `Ydot`, `ydot` | $\dot{X}$, $\dot{x}$, (16) | the scaled points, and one of them. Each has `n_feature` entries, which is `n_dim` without a feature map |
| `r_vec` | $r$, (17) | the difference of two points before scaling: `x_i - x_j`, or `x' - x_i` for a query unless a comment gives the reverse |
| `rdot_vec` | $\dot{r}$ | the difference of two scaled points, `ydot_i - ydot_j`. Without a feature map it is `gamma .* r_vec`, as in the paper |
| `rdot_norm`, `rdot_sq_norm` | $\lVert\dot{r}\rVert$, $\lVert\dot{r}\rVert^2$, (30) | the length of `rdot_vec`, and its square |

## The kernel and its derivatives

A kernel and its derivatives share a term that is expensive to compute, an exponential or a power. The code computes
that term, `c^(k)`, once per pair of points and multiplies it by cheaper ones. For the Matérn 5/2 kernel, with
`u = sqrt(5) rdot_norm`:

```
k = (1 + u + u^2 / 3) exp(-u)          s^(k) = 1 + u + u^2 / 3,   c^(k) = exp(-u)
```

For the stationary kernels:

| Code | Paper | What it is |
|---|---|---|
| `c^(k)`, `kern_common_k` | $c^{(k)}$, (23) | the common term of `k`: its exponential, or its power for `rat_quad` |
| `s^(k)` | $s^{(k)}$, (23) | the other factor of `k`, so that `k = s^(k) c^(k)` |
| `c^(rdot)`, `kern_common_rdot` | $c^{(\dot{r})}$, (26) | the factor that every first derivative of `k` shares, `(d(k)/d(rdot_norm)) / rdot_norm` |
| `s^(rdot)` | $s^{(\dot{r})}$, (26) | the other factor of `c^(rdot)`, so that `c^(rdot) = s^(rdot) c^(k)` |
| `c^(rdot2)`, `c^(rdot3)` | ours | the same for the second and third derivatives: `(d(c^(rdot))/d(rdot_norm)) / rdot_norm`, then that of `c^(rdot2)` |
| `hr_vec`, "h of r" | $h^{(r,\ell)}$, (24) | the rest of the derivative in `r_vec`: `d(k)/d(r_l) = c^(rdot) hr_l`. Without a feature map, `hr_l = gamma_l^2 r_l` |
| `d_hr_d_r_vec` | ours | `d(hr_l)/d(r_l)`, for the second derivatives |
| `H^(r)`, `Hr` | $H^{(r)}$, (55) | the matrix whose row `i` is `hr_vec` for training point `i` and one query. It is never formed |
| `h^(gamma,l)` | $h^{(\hat{\gamma},\ell)}$, (25) | the rest of the derivative in `gamma_l`: `d(k)/d(gamma_l) = c^(rdot) h^(gamma,l)` |
| `h^(alpha,l)` | $h^{(\hat{\alpha},\ell)}$ | the same for entry `l` of any hyperparameter `alpha` of the kernel |
| `K_blk` | ours | in a gradient-enhanced model, the covariance of the value and gradient at one point with those at another ([`KernelBase.hpp`](include/gpflash/kernels/KernelBase.hpp)) |

Table 1 of the paper has these for each kernel. For `periodic`, the code has the opposite sign in both `c^(rdot)` and
`h`, so their product is the same.

The kernels `linear` and `quadratic` are functions of the inner product of two scaled points instead of their distance.
Their `c^(rdot)` is the derivative of `k` in that inner product.

## The covariance and its conditioning

`Sigma` is the covariance of the training data:

```
Sigma = hp_sig2_k (K + eta W) + V
```

| Code | Paper | What it is |
|---|---|---|
| `Sigma` | $\Sigma$, (4) | the covariance of `f_data_train`, `(n_row, n_row)` |
| `V`, `noise_var_vec` | $\hat{\sigma}_f^2 I$, (4) | the diagonal matrix of the noise variances. The paper has one variance for every point |
| `eta`, `kmat_eta` | $\eta$, (32) | the nugget, a small number that keeps the matrix to factorize well conditioned |
| `W` | $W$, (4) | the diagonal matrix that `eta` multiplies, the diagonal of `M` |
| `M` | ours | the matrix that is preconditioned: `K`, or `K + V / hp_sig2_k` for a gradient-enhanced model or where the noise differs by point |
| `P`, `precon_scale_vec` | ours | the preconditioner, a diagonal matrix: `P = W^(1/2)` |
| `K_corr` | ours | `P^-1 M P^-1`, which has a unit diagonal, as a correlation matrix has. `eta` keeps the condition number of `K_corr + eta I` at most `cond_max` |
| `Sigma_corr` | ours | `P^-1 Sigma P^-1` |
| `L` | $L$, (34) | a lower Cholesky factor: `L_Sigma` of `Sigma`, or `L_K_nugget` of `Sigma / hp_sig2_k` where `hp_sig2_k` is solved in closed form |

## The marginal log likelihood

The MLL is the logarithm of the probability density of the training data given the hyperparameters, (12). A fit
maximizes it. Below, `L` is the factor of `Sigma`.

| Code | Paper | What it is |
|---|---|---|
| `Basis`, `hp_beta_vec` | $1$, $\hat{\beta}$, (13) | the functions that make up the prior mean, evaluated at the training points, and their weights. The paper's mean is a constant |
| `lin_sol_L_residual_vec` | $v_{\text{res}}^{(1/2)}$, (39) | `L^-1 (f_data_train - Basis hp_beta_vec)` |
| `v_res`, `lin_sol_sigma_residual_vec` | $v_{\text{res}}$, (41) | `Sigma^-1 (f_data_train - Basis hp_beta_vec)` |
| `Psi` | $\Psi$, (43) | `(v_res v_res^T - Sigma^-1) / 2`, so that `d(MLL)/d(hp) = <Psi, d(Sigma)/d(hp)>` for a hyperparameter `hp`. It is never formed |
| `A` | $A$, (48) | `Psi .* C^(rdot)`, with `C^(rdot)` the matrix of `c^(rdot)` for every pair of training points |
| `zeta`, `trace_psi_w` | $\zeta$, (47) | `tr(Psi W)`, which multiplies the derivatives of `eta` |
| `adjoint` | ours | any matrix whose `<., .>` with a derivative of `K` or `Sigma` gives a derivative of the MLL, such as `Psi` |

## The posterior

| Code | Paper | What it is |
|---|---|---|
| `k_*`, `K_*` | $k(X, x')$, (7) | the kernel between the training data and one query, `(n_row)`, or several, one column per query |
| `lin_sol_L_K_nrow_npost_mat` | $v_k^{(1/2)}$, (53) | `L^-1 K_*` |
| `lin_sol_sigma_K_nrow_npost_mat` | $v_k$, (58) | `Sigma^-1 K_*` |
| `q_mu` | $q_\mu$, (56) | `v_res .* c^(rdot)`, for the gradient of the mean |
| `q_sigma` | $q_\sigma$, (59) | `(Sigma^-1 k_*) .* c^(rdot)`, for the gradient of the variance |
| `q^T H^(r)`, `q_Hr` in names | $q^\top H^{(r)}$, (57), (60) | the sum over the training points in either gradient, with `q` one of the two above |

## Symmetry models

All of these are ours. A symmetry model is unchanged, or changes sign, when some of its inputs change sign.

| Code | What it is |
|---|---|
| `S`, `mirror_sign_vec` | the mirror, a diagonal matrix with `-1` for the inputs that change sign and `+1` for the others |
| `parity_sign` | `+1` for a model that is unchanged and `-1` for one that changes sign |
| `k_sym` | the kernel of the model: `k_sym(x, y) = k(x, y) + parity_sign k(x, S y)` |

## Sums and products of kernels

All of these are ours. The kernel is a weighted sum of terms, and term `t` is a product of factors `f`. Each factor is a
kernel on some of the inputs, with its own `c^(rdot)`, `c^(rdot2)` and `hr_vec`.

| Code | What it is |
|---|---|
| `k_t` | the value of term `t`, the product of its factors' values |
| `w_t`, `hp_kern_weight_vec` | the weight of term `t`: `k = sum_t w_t k_t / sum_t w_t` |
| `a_f`, `ratio_rdot` | `c^(rdot)` of factor `f` divided by its value |
| `b_f`, `ratio_rdot2` | `c^(rdot2)` of factor `f` divided by its value |
| `g` | the first derivatives of a term divided by its value: `d(k_t)/d(r_vec) = k_t g` |
| `H` | the second derivatives of a term divided by its value: `d2(k_t)/(d(r_vec) d(r_vec)) = k_t H`. It is not `H^(r)` |

[`PairRun.hpp`](include/gpflash/kernels/sum_of_products/PairRun.hpp) gives `g` and `H` in terms of `a_f`, `b_f` and
`hr_vec`.
