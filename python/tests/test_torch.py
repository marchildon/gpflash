"""gpflash.torch: GpPosterior.eval, eval_joint_post and eval_mll on torch tensors, their gradients through autograd."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import gpflash  # noqa: E402
from gpflash.torch import eval_joint_post, eval_joint_post_blocks, eval_mll, eval_post  # noqa: E402

N_TRAIN, N_DIM, N_JOINT, N_GROUP = 30, 3, 3, 4

# Two routes to one posterior covariance agree to roundoff at the prior variance's scale, not the posterior's: the
# covariance is the prior less a correction of about its size. Measured over 200 random cases, at most 1.2e-15.
COV_ATOL_REL = 1e-12


@pytest.fixture(scope="module")
def gp_posterior():
    rng = np.random.default_rng(0)
    X_train_mat = rng.random((N_TRAIN, N_DIM))
    f_val_train_vec = np.sin(3.0 * X_train_mat).sum(axis=1)
    return gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, sig2_f_val=1e-2).posterior()


@pytest.fixture(scope="module")
def X_post_tensor():
    return torch.rand(N_GROUP, N_JOINT, N_DIM, generator=torch.Generator().manual_seed(1), dtype=torch.float64)


def test_values_match_gp_posterior(gp_posterior, X_post_tensor):
    X_post_mat = X_post_tensor.reshape(-1, N_DIM)
    mean_vec, var_vec = eval_post(gp_posterior, X_post_mat)
    post_result = gp_posterior.eval(X_post_mat.numpy())
    np.testing.assert_array_equal(mean_vec.numpy(), post_result.mean_post_vec)
    np.testing.assert_array_equal(var_vec.numpy(), post_result.var_post_vec)

    mean_mat, cov_tensor = eval_joint_post(gp_posterior, X_post_tensor)
    joint_post_result = gp_posterior.eval_joint_post(X_post_tensor.numpy()).result()
    assert mean_mat.shape == (N_GROUP, N_JOINT) and cov_tensor.shape == (N_GROUP, N_JOINT, N_JOINT)
    np.testing.assert_array_equal(mean_mat.numpy(), joint_post_result.mean_ngroup_ngrouppoint_mat)
    np.testing.assert_array_equal(cov_tensor.numpy(), joint_post_result.cov_ngroup_ngrouppoint_ngrouppoint_cube)


def test_gradients(gp_posterior, X_post_tensor):
    X_post_mat = X_post_tensor.reshape(-1, N_DIM).clone().requires_grad_(True)
    assert torch.autograd.gradcheck(lambda X: eval_post(gp_posterior, X), (X_post_mat,), eps=1e-6, atol=1e-6, rtol=1e-5)
    X_post_tensor = X_post_tensor.clone().requires_grad_(True)
    for add_cov_nugget in (False, True):
        assert torch.autograd.gradcheck(
            lambda X: eval_joint_post(gp_posterior, X, add_cov_nugget=add_cov_nugget),  # noqa: B023
            (X_post_tensor,),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-5,
        )


def test_mean_model_var(gp_posterior, X_post_tensor):
    # include_mean_model_var gives GpFlash's values with the term, and autograd its gradients, in each form.
    X_post_mat = X_post_tensor.reshape(-1, N_DIM)
    post_opts = gpflash.PosteriorOptions()
    post_opts.include_mean_model_var = True
    _, var_vec = eval_post(gp_posterior, X_post_mat, include_mean_model_var=True)
    np.testing.assert_array_equal(var_vec.numpy(), gp_posterior.eval(X_post_mat.numpy(), post_opts).var_post_vec)
    assert torch.all(var_vec > eval_post(gp_posterior, X_post_mat)[1])

    X_post_mat = X_post_mat.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda X: eval_post(gp_posterior, X, include_mean_model_var=True), (X_post_mat,), eps=1e-6, atol=1e-6, rtol=1e-5
    )
    X_grad_tensor = X_post_tensor.clone().requires_grad_(True)
    X_shared_mat = X_post_tensor[0, :2].clone().requires_grad_(True)
    for add_cov_nugget in (False, True):
        assert torch.autograd.gradcheck(
            lambda X, S: eval_joint_post(
                gp_posterior,
                X,
                S,
                add_cov_nugget=add_cov_nugget,  # noqa: B023
                include_mean_model_var=True,
            ),
            (X_grad_tensor, X_shared_mat),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-5,
        )
    assert torch.autograd.gradcheck(
        lambda X, S: eval_joint_post_blocks(gp_posterior, X, S, include_mean_model_var=True),
        (X_grad_tensor, X_shared_mat),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )


def test_include_noise(gp_posterior, X_post_tensor):
    # In each form, the noise variance on the diagonal, and gradients as without it.
    sig2_f_val = gp_posterior.post_model_info().sig2_f_val
    X_post_mat = X_post_tensor.reshape(-1, N_DIM).clone().requires_grad_(True)
    var_vec, noise_var_vec = (eval_post(gp_posterior, X_post_mat, include_noise=flag)[1] for flag in (False, True))
    torch.testing.assert_close(noise_var_vec, var_vec + sig2_f_val, rtol=1e-12, atol=0.0)
    (grad_mat,) = torch.autograd.grad(var_vec.sum(), X_post_mat)
    (noise_grad_mat,) = torch.autograd.grad(noise_var_vec.sum(), X_post_mat)
    assert torch.equal(noise_grad_mat, grad_mat)

    X_grad_tensor = X_post_tensor.clone().requires_grad_(True)
    X_shared_mat = X_post_tensor[0, :2] + 0.1
    noise_mat = sig2_f_val * torch.eye(N_JOINT + 2, dtype=torch.float64)
    cov_tensor = eval_joint_post(gp_posterior, X_grad_tensor, X_shared_mat)[1]
    noise_cov_tensor = eval_joint_post(gp_posterior, X_grad_tensor, X_shared_mat, include_noise=True)[1]
    torch.testing.assert_close(noise_cov_tensor, cov_tensor + noise_mat, rtol=0.0, atol=COV_ATOL_REL)
    noise_cov_tensor.sum().backward()
    _, cov_shared_mat, _, cov_joint_tensor, cov_eta_vec = eval_joint_post_blocks(
        gp_posterior, X_grad_tensor, X_shared_mat, include_noise=True
    )
    for i_group in range(N_GROUP):
        diag_vec = torch.cat((cov_shared_mat.diagonal(), cov_joint_tensor[i_group].diagonal())) + cov_eta_vec[i_group]
        torch.testing.assert_close(diag_vec, noise_cov_tensor[i_group].diagonal(), rtol=0.0, atol=COV_ATOL_REL)


def test_shared_points_match_copies(gp_posterior, X_post_tensor):
    # Points shared by every group give their copies' posterior, and the gradient passes gradcheck; together they imply
    # the shared points' gradient is the copies' summed over the groups.
    X_shared_mat = torch.rand(2, N_DIM, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    X_copies_tensor = torch.cat([X_shared_mat.expand(N_GROUP, -1, -1), X_post_tensor], dim=1)
    mean_mat, cov_tensor = eval_joint_post(gp_posterior, X_post_tensor, X_shared_mat=X_shared_mat)
    copies_mean_mat, copies_cov_tensor = eval_joint_post(gp_posterior, X_copies_tensor)
    np.testing.assert_allclose(mean_mat.numpy(), copies_mean_mat.numpy(), rtol=1e-11)
    np.testing.assert_allclose(
        cov_tensor.numpy(), copies_cov_tensor.numpy(), atol=COV_ATOL_REL * gp_posterior.hp_sig2_k()
    )

    assert torch.autograd.gradcheck(
        lambda X_joint, X_shared: eval_joint_post(gp_posterior, X_joint, X_shared_mat=X_shared),
        (X_post_tensor.clone().requires_grad_(True), X_shared_mat.clone().requires_grad_(True)),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )


def test_shared_sets_match_copies(gp_posterior, X_post_tensor):
    # Sets of shared points, group g led by set g // (N_GROUP // n_set), give their copies' posterior, and the gradient
    # passes gradcheck; together they imply each set's gradient is its copies' summed over its groups. Sets that do not
    # divide the groups are refused.
    n_set, n_shared = 2, 2
    n_group_per_set = N_GROUP // n_set
    gen = torch.Generator().manual_seed(5)
    X_shared_tensor = torch.rand(n_set, n_shared, N_DIM, generator=gen, dtype=torch.float64)
    X_copies_tensor = torch.cat([X_shared_tensor.repeat_interleave(n_group_per_set, dim=0), X_post_tensor], dim=1)
    mean_mat, cov_tensor = eval_joint_post(gp_posterior, X_post_tensor, X_shared_mat=X_shared_tensor)
    copies_mean_mat, copies_cov_tensor = eval_joint_post(gp_posterior, X_copies_tensor)
    np.testing.assert_allclose(mean_mat.numpy(), copies_mean_mat.numpy(), rtol=1e-11)
    np.testing.assert_allclose(
        cov_tensor.numpy(), copies_cov_tensor.numpy(), atol=COV_ATOL_REL * gp_posterior.hp_sig2_k()
    )

    assert torch.autograd.gradcheck(
        lambda X_joint, X_shared: eval_joint_post(gp_posterior, X_joint, X_shared_mat=X_shared),
        (X_post_tensor.clone().requires_grad_(True), X_shared_tensor.clone().requires_grad_(True)),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )
    with pytest.raises(gpflash.InvalidInputError, match="divide"):
        eval_joint_post(gp_posterior, X_post_tensor, X_shared_mat=X_shared_tensor[[0, 1, 1]])


class _RecordingPosterior:
    """A GpPosterior that records the gradient options of each query it passes on."""

    def __init__(self, gp_posterior):
        self._gp_posterior = gp_posterior
        self.grad_request_list = []

    def eval(self, X_post_mat, post_opts):
        self.grad_request_list.append((post_opts.return_mean_grad, post_opts.return_var_grad))
        return self._gp_posterior.eval(X_post_mat, post_opts)

    def eval_joint_post(self, X_post_cube, joint_post_opts, X_shared_points=None):
        self.grad_request_list.append((joint_post_opts.keep_grad_data,))
        return self._gp_posterior.eval_joint_post(X_post_cube, joint_post_opts, X_shared_points)


def test_no_gradient_work_without_grad(gp_posterior, X_post_tensor):
    # Under torch.no_grad an input that requires grad asks GpFlash for no gradient, and the values are the same: the
    # marginal and joint posteriors, the latter with shared points too, in full and in blocks.
    recording_posterior = _RecordingPosterior(gp_posterior)
    X_post_mat = X_post_tensor.reshape(-1, N_DIM).clone().requires_grad_(True)
    X_joint_tensor = X_post_tensor.clone().requires_grad_(True)
    X_shared_mat = torch.rand(2, N_DIM, generator=torch.Generator().manual_seed(6), dtype=torch.float64)
    X_shared_mat.requires_grad_(True)

    def eval_all():
        return (
            *eval_post(recording_posterior, X_post_mat),
            *eval_joint_post(recording_posterior, X_joint_tensor),
            *eval_joint_post(recording_posterior, X_joint_tensor, X_shared_mat=X_shared_mat),
            *eval_joint_post_blocks(recording_posterior, X_joint_tensor, X_shared_mat),
        )

    with torch.no_grad():
        no_grad_tuple = eval_all()
    assert recording_posterior.grad_request_list == [(False, False), (False,), (False,), (False,)]
    assert all(no_grad_tensor.grad_fn is None for no_grad_tensor in no_grad_tuple)
    grad_tuple = eval_all()
    assert recording_posterior.grad_request_list[4:] == [(True, True), (True,), (True,), (True,)]
    for no_grad_tensor, grad_tensor in zip(no_grad_tuple, grad_tuple, strict=True):
        np.testing.assert_allclose(no_grad_tensor.numpy(), grad_tensor.detach().numpy(), rtol=1e-12, atol=1e-15)


def test_double_backward_is_refused(gp_posterior, X_post_tensor):
    # GpFlash forms each gradient outside autograd, so a second derivative would be silently wrong. A graph for one is
    # refused as soon as a backward through GpFlash is asked to build it, whether the first objective is linear in
    # GpFlash's output, so the incoming gradient is a constant, or squared, so it depends on the inputs.
    for outer_fn in (torch.sum, lambda val_tensor: val_tensor.square().sum()):
        X_post_mat = X_post_tensor.reshape(-1, N_DIM).clone().requires_grad_(True)
        with pytest.raises(RuntimeError, match="once_differentiable"):
            torch.autograd.grad(outer_fn(eval_post(gp_posterior, X_post_mat)[0]), X_post_mat, create_graph=True)
        X_joint_tensor = X_post_tensor.clone().requires_grad_(True)
        with pytest.raises(RuntimeError, match="once_differentiable"):
            torch.autograd.grad(
                outer_fn(eval_joint_post(gp_posterior, X_joint_tensor)[1]), X_joint_tensor, create_graph=True
            )
        hp_gamma_vec = torch.tensor([1.3, 0.7], dtype=torch.float64, requires_grad=True)
        hp_sig2_k = torch.tensor(0.9, dtype=torch.float64)
        mll = eval_mll(_mll_train_data(sig2_f_val=0.01), gpflash.ModelOptions(), hp_gamma_vec, hp_sig2_k)
        with pytest.raises(RuntimeError, match="once_differentiable"):
            torch.autograd.grad(outer_fn(mll), hp_gamma_vec, create_graph=True)


def test_blocks_reassemble_joint_posterior(gp_posterior, X_post_tensor):
    # Group g's covariance is [[S, B_g^T], [B_g, C_g]] + eta_g I, the one eval_joint_post gives, and every block's
    # gradient passes gradcheck; with no shared points, it is C_g + eta_g I.
    X_joint_tensor = X_post_tensor[:2, :2]
    for n_shared in (0, 2):
        X_shared_mat = torch.rand(n_shared, N_DIM, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
        mean_mat, cov_tensor = eval_joint_post(gp_posterior, X_joint_tensor, X_shared_mat=X_shared_mat)
        block_mean_mat, S_mat, B_tensor, C_tensor, eta_vec = eval_joint_post_blocks(
            gp_posterior, X_joint_tensor, X_shared_mat
        )
        n_group = X_joint_tensor.shape[0]
        top_tensor = torch.cat([S_mat.expand(n_group, -1, -1), B_tensor.transpose(1, 2)], dim=2)
        bottom_tensor = torch.cat([B_tensor, C_tensor], dim=2)
        eye_mat = torch.eye(n_shared + X_joint_tensor.shape[1], dtype=torch.float64)
        block_cov_tensor = torch.cat([top_tensor, bottom_tensor], dim=1) + eta_vec[:, None, None] * eye_mat
        np.testing.assert_allclose(block_mean_mat.numpy(), mean_mat.numpy(), rtol=1e-12)
        np.testing.assert_allclose(
            block_cov_tensor.numpy(), cov_tensor.numpy(), atol=COV_ATOL_REL * gp_posterior.hp_sig2_k()
        )
        assert torch.autograd.gradcheck(
            lambda X_joint, X_shared: eval_joint_post_blocks(gp_posterior, X_joint, X_shared),
            (X_joint_tensor.clone().requires_grad_(True), X_shared_mat.clone().requires_grad_(True)),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-5,
        )


@pytest.mark.parametrize(
    ("kernel_id", "mean_model_degree_vec"), [(gpflash.KernelId.Linear, [0]), (gpflash.KernelId.SqExp, [1])]
)
def test_nugget_and_prior_mean_gradient_terms(kernel_id, mean_model_degree_vec):
    # The fixture's Matern 5/2, constant-mean posterior leaves two gradient terms at zero: the nugget's, which needs a
    # kernel whose k(x, x) varies, as the linear kernel's does, and the prior mean's, which needs a polynomial mean
    # model. Each passes gradcheck, in full and in blocks, and the nugget's gradient is non-zero only for the linear
    # kernel.
    rng = np.random.default_rng(8)
    X_train_mat = rng.random((12, 2))
    f_val_train_vec = X_train_mat @ np.array([1.0, -2.0]) + np.sin(3.0 * X_train_mat[:, 0])
    optz_opts = gpflash.OptzOptions()
    optz_opts.model_options.kernel_spec = kernel_id
    optz_opts.model_options.mean_model_degree_vec = mean_model_degree_vec
    optz_opts.model_options.cond_max = 1e3  # a large nugget, so its term stands well above gradcheck's tolerance
    gp_posterior = gpflash.GaussianProcess(optz_opts).fit(X_train_mat, f_val_train_vec, sig2_f_val=0.01).posterior()
    gen = torch.Generator().manual_seed(9)
    X_joint_tensor = torch.rand(2, 2, 2, generator=gen, dtype=torch.float64, requires_grad=True)
    X_shared_mat = torch.rand(2, 2, generator=gen, dtype=torch.float64, requires_grad=True)
    inputs = (X_joint_tensor, X_shared_mat)
    assert torch.autograd.gradcheck(
        lambda X_joint, X_shared: eval_joint_post(gp_posterior, X_joint, X_shared_mat=X_shared),
        inputs,
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )
    assert torch.autograd.gradcheck(
        lambda X_joint, X_shared: eval_joint_post_blocks(gp_posterior, X_joint, X_shared),
        inputs,
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )
    eta_vec = eval_joint_post_blocks(gp_posterior, X_joint_tensor, X_shared_mat)[4]
    (d_eta_d_x_joint_tensor,) = torch.autograd.grad(eta_vec.sum(), X_joint_tensor)
    assert (d_eta_d_x_joint_tensor.abs().max().item() > 0.0) == (kernel_id == gpflash.KernelId.Linear)


def test_refusals(gp_posterior, X_post_tensor):
    with pytest.raises(TypeError, match="a torch\\.Tensor"):
        eval_post(gp_posterior, X_post_tensor.numpy())
    with pytest.raises(TypeError, match="float64"):
        eval_post(gp_posterior, X_post_tensor.reshape(-1, N_DIM).float())
    with pytest.raises(ValueError, match=r"\(n_post, n_dim\)"):
        eval_post(gp_posterior, X_post_tensor)
    with pytest.raises(ValueError, match=r"\(n_group, n_joint, n_dim\)"):
        eval_joint_post(gp_posterior, X_post_tensor.reshape(-1, N_DIM))


def test_gradient_after_conditioning_in_place_is_refused():
    # The joint posterior's gradient reads the posterior again, which conditioning in place has changed since.
    rng = np.random.default_rng(1)
    train_data = gpflash.TrainingData()
    train_data.X_ntrain_ndim_mat = rng.random((12, 2))
    train_data.f_val_train_vec = np.sin(3.0 * train_data.X_ntrain_ndim_mat[:, 0])
    train_data.sig2_f_val = 0.01
    hp_val_struct = gpflash.HpVal()
    hp_val_struct.hp_gamma_vec = np.array([1.5, 1.5])
    hp_val_struct.hp_sig2_k = 1.0
    model_opts = gpflash.ModelOptions()
    model_opts.kernel_spec = gpflash.KernelId.SqExp
    posterior = gpflash.make_posterior(train_data, hp_val_struct, model_opts)
    obs_data = gpflash.TrainingData()
    obs_data.X_ntrain_ndim_mat = rng.random((1, 2))
    obs_data.f_val_train_vec = np.array([0.2])
    obs_data.sig2_f_val = 0.01

    X_tensor = torch.rand(1, 2, 2, dtype=torch.float64, requires_grad=True)
    _, cov_tensor = eval_joint_post(posterior, X_tensor, add_cov_nugget=False)
    posterior.condition_on_observations_inplace(obs_data)
    with pytest.raises(gpflash.InvalidInputError, match="conditioned"):
        cov_tensor.sum().backward()


def _mll_train_data(sig2_f_val):
    rng = np.random.default_rng(2)
    train_data = gpflash.TrainingData()
    train_data.X_ntrain_ndim_mat = rng.random((15, 2))
    train_data.f_val_train_vec = np.sin(3.0 * train_data.X_ntrain_ndim_mat[:, 0]) + train_data.X_ntrain_ndim_mat[:, 1]
    train_data.sig2_f_val = sig2_f_val
    return train_data


def test_mll_matches_eval_mll_and_differences():
    # The MLL matches eval_mll and its gradient matches central differences in every free hyperparameter: the rational
    # quadratic kernel's, so the extra too, and an estimated noise variance.
    train_data = _mll_train_data(sig2_f_val="estimate")
    model_opts = gpflash.ModelOptions()
    model_opts.kernel_spec = gpflash.KernelId.RatQuad
    model_opts.cond_max = 1e6  # so the nugget's rounding stays below the differences' tolerance
    inputs = (
        torch.tensor([1.3, 0.7], dtype=torch.float64, requires_grad=True),
        torch.tensor(0.9, dtype=torch.float64, requires_grad=True),
        torch.tensor(0.02, dtype=torch.float64, requires_grad=True),
        torch.tensor([1.5], dtype=torch.float64, requires_grad=True),
    )

    def mll(hp_gamma_vec, hp_sig2_k, hp_sig2_f_val, hp_kern_extra_vec):
        return eval_mll(train_data, model_opts, hp_gamma_vec, hp_sig2_k, hp_sig2_f_val, hp_kern_extra_vec)

    hp_val_struct = gpflash.HpVal()
    hp_val_struct.hp_gamma_vec = [1.3, 0.7]
    hp_val_struct.hp_sig2_k = 0.9
    hp_val_struct.hp_sig2_f_val = 0.02
    hp_val_struct.hp_kern_extra_vec = [1.5]
    mll_ref = gpflash.eval_mll(train_data, hp_val_struct, model_opts).mll
    assert mll(*inputs).item() == pytest.approx(mll_ref, rel=1e-14)
    assert torch.autograd.gradcheck(mll, inputs, eps=1e-6, atol=1e-6, rtol=1e-5)


def test_mll_noise_rules():
    # A known noise variance is not a hyperparameter, and an estimated one must be given; noise-free data gives
    # hp_sig2_k in closed form, so its gradient is 0.
    model_opts = gpflash.ModelOptions()
    hp_gamma_vec = torch.tensor([1.0, 1.0], dtype=torch.float64)
    hp_sig2_k = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    with pytest.raises(ValueError, match="pass it"):
        eval_mll(_mll_train_data(sig2_f_val="estimate"), model_opts, hp_gamma_vec, hp_sig2_k)
    with pytest.raises(ValueError, match="pass None"):
        eval_mll(_mll_train_data(sig2_f_val=0.01), model_opts, hp_gamma_vec, hp_sig2_k, torch.tensor(0.01))
    eval_mll(_mll_train_data(sig2_f_val=0.0), model_opts, hp_gamma_vec, hp_sig2_k).backward()
    assert hp_sig2_k.grad.item() == 0.0


def test_mll_hp_tensor_refusals():
    train_data = _mll_train_data(sig2_f_val=0.01)
    model_opts = gpflash.ModelOptions()
    hp_gamma_vec = torch.tensor([1.0, 1.0], dtype=torch.float64)
    hp_sig2_k = torch.tensor(1.0, dtype=torch.float64)
    with pytest.raises(TypeError, match=r"torch\.Tensor"):
        eval_mll(train_data, model_opts, [1.0, 1.0], hp_sig2_k)
    with pytest.raises(TypeError, match=r"torch\.Tensor"):
        eval_mll(train_data, model_opts, hp_gamma_vec, 1.0)
    with pytest.raises(TypeError, match="float64"):
        eval_mll(train_data, model_opts, hp_gamma_vec.float(), hp_sig2_k)
    with pytest.raises(ValueError, match="1-D"):
        eval_mll(train_data, model_opts, hp_gamma_vec[None], hp_sig2_k)
    with pytest.raises(ValueError, match="0-D"):
        eval_mll(train_data, model_opts, hp_gamma_vec, hp_sig2_k[None])


def test_post_without_variance(gp_posterior, tmp_path):
    # return_var=False gives the mean and its gradient alone, which a mean-only posterior can serve.
    X_post_mat = torch.rand(5, N_DIM, dtype=torch.float64, requires_grad=True)
    mean_vec, var_vec = eval_post(gp_posterior, X_post_mat, return_var=False)
    assert var_vec is None
    # Without the variance, k_*^T v is summed in another order, so the two agree to rounding.
    torch.testing.assert_close(mean_vec, eval_post(gp_posterior, X_post_mat)[0], rtol=1e-11, atol=0)
    assert torch.autograd.gradcheck(
        lambda X: eval_post(gp_posterior, X, return_var=False)[0], (X_post_mat,), eps=1e-6, atol=1e-6, rtol=1e-5
    )
    path = str(tmp_path / "mean_only.h5")
    gp_posterior.save_precompute(path, include_variance_data=False)
    mean_only_posterior = gpflash.load_posterior(path)
    assert torch.allclose(eval_post(mean_only_posterior, X_post_mat, return_var=False)[0], mean_vec)
    with pytest.raises(gpflash.InvalidInputError, match="mean-only"):
        eval_post(mean_only_posterior, X_post_mat)


def _grad_enh_train_data(sig2_f_grad):
    # Values and gradients of sin(3 x_0) + x_1 at a few points, with an estimated value noise variance.
    train_data = _mll_train_data(sig2_f_val="estimate")
    X_mat = train_data.X_ntrain_ndim_mat[:6]
    train_data.X_ntrain_ndim_mat = X_mat
    train_data.f_val_train_vec = np.sin(3.0 * X_mat[:, 0]) + X_mat[:, 1]
    train_data.f_grad_train_ntrainwder_nder_mat = np.column_stack([3.0 * np.cos(3.0 * X_mat[:, 0]), np.ones(6)])
    train_data.sig2_f_grad = sig2_f_grad
    return train_data


def test_mll_grad_enh_matches_eval_mll_and_differences():
    # With gradient data and its noise variance estimated, the MLL matches eval_mll and its gradient matches central
    # differences in every hyperparameter, hp_sig2_f_grad included.
    train_data = _grad_enh_train_data(sig2_f_grad="estimate")
    model_opts = gpflash.ModelOptions()
    model_opts.kernel_spec = gpflash.KernelId.SqExp
    model_opts.cond_max = 1e6
    inputs = (
        torch.tensor([1.3, 0.7], dtype=torch.float64, requires_grad=True),
        torch.tensor(0.9, dtype=torch.float64, requires_grad=True),
        torch.tensor(0.02, dtype=torch.float64, requires_grad=True),
        torch.tensor(0.03, dtype=torch.float64, requires_grad=True),
    )

    def mll(hp_gamma_vec, hp_sig2_k, hp_sig2_f_val, hp_sig2_f_grad):
        return eval_mll(train_data, model_opts, hp_gamma_vec, hp_sig2_k, hp_sig2_f_val, hp_sig2_f_grad=hp_sig2_f_grad)

    hp_val_struct = gpflash.HpVal()
    hp_val_struct.hp_gamma_vec = [1.3, 0.7]
    hp_val_struct.hp_sig2_k = 0.9
    hp_val_struct.hp_sig2_f_val = 0.02
    hp_val_struct.hp_sig2_f_grad = 0.03
    mll_ref = gpflash.eval_mll(train_data, hp_val_struct, model_opts).mll
    assert mll(*inputs).item() == pytest.approx(mll_ref, rel=1e-14)
    assert torch.autograd.gradcheck(mll, inputs, eps=1e-6, atol=1e-5, rtol=1e-4)


def test_mll_grad_enh_noise_rules():
    # hp_sig2_f_grad is a hyperparameter exactly where the gradient data's noise variance is estimated.
    model_opts = gpflash.ModelOptions()
    hp_tensors = (
        torch.tensor([1.0, 1.0], dtype=torch.float64),
        torch.tensor(1.0, dtype=torch.float64),
        torch.tensor(0.01, dtype=torch.float64),
    )
    with pytest.raises(ValueError, match="hp_sig2_f_grad is a hyperparameter: pass it"):
        eval_mll(_grad_enh_train_data(sig2_f_grad="estimate"), model_opts, *hp_tensors)
    with pytest.raises(ValueError, match="hp_sig2_f_grad is not a hyperparameter: pass None"):
        eval_mll(
            _grad_enh_train_data(sig2_f_grad=0.01),
            model_opts,
            *hp_tensors,
            hp_sig2_f_grad=torch.tensor(0.01, dtype=torch.float64),
        )
