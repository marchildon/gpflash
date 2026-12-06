"""GpPosterior.eval_joint_post from Python: the binding. Shapes, the options, agreement with predict, lifetime and
refusals; the numerics are tested in C++."""

import gc

import numpy as np
import pytest

import gpflash

N_DIM, N_TRAIN, N_JOINT, N_GROUP = 2, 30, 3, 4


@pytest.fixture(scope="module")
def gp():
    rng = np.random.default_rng(3)
    X_train_mat = rng.random((N_TRAIN, N_DIM))
    f_val_train_vec = np.sin(3.0 * X_train_mat[:, 0]) + X_train_mat[:, 1] ** 2 + 0.01 * rng.standard_normal(N_TRAIN)
    return gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, sig2_f_val=1e-3)


@pytest.fixture(scope="module")
def X_post_mat():
    return np.random.default_rng(4).random((N_JOINT * N_GROUP, N_DIM))  # one point per row, groups in order


def to_group_cube(X_post_mat):
    """(n_post, n_dim) points, groups in order, as eval_joint_post's (n_dim, n_joint, n_group) column-major cube."""
    return np.asfortranarray(X_post_mat.T.reshape(N_DIM, N_JOINT, N_GROUP, order="F"))


def make_joint_post_opts(keep_gradient_data=True, add_cov_nugget=True):
    joint_post_opts = gpflash.JointPosteriorOptions()
    joint_post_opts.keep_gradient_data = keep_gradient_data
    joint_post_opts.add_cov_nugget = add_cov_nugget
    return joint_post_opts


# The comparisons with predict clear the nugget, which predict's variances do not carry.
EXACT_OPTS = make_joint_post_opts(add_cov_nugget=False)


def test_shapes_and_agreement_with_predict(gp, X_post_mat):
    joint_post_result = gp.posterior().eval_joint_post(to_group_cube(X_post_mat), EXACT_OPTS).result()
    assert joint_post_result.mean_ngrouppoint_ngroup_mat.shape == (N_JOINT, N_GROUP)
    assert joint_post_result.cov_ngrouppoint_ngrouppoint_ngroup_cube.shape == (N_JOINT, N_JOINT, N_GROUP)
    prediction = gp.predict(X_post_mat)
    # atol: a mean near zero is a difference of larger terms, so its rounding error is absolute, set by the largest.
    np.testing.assert_allclose(
        joint_post_result.mean_ngrouppoint_ngroup_mat.ravel(order="F"),
        prediction.mean_post_vec,
        rtol=1e-10,
        atol=1e-12 * np.abs(prediction.mean_post_vec).max(),
    )
    cov_cube = joint_post_result.cov_ngrouppoint_ngrouppoint_ngroup_cube
    diag_vec = np.concatenate([np.diag(cov_cube[:, :, i_group]) for i_group in range(N_GROUP)])
    # atol: a small variance is a difference of near-equal terms, so its rounding error is absolute.
    np.testing.assert_allclose(diag_vec, prediction.var_post_vec, rtol=1e-10, atol=1e-14)


def test_grad_reduces_to_predict_gradients(gp, X_post_mat):
    joint_post_eval = gp.posterior().eval_joint_post(to_group_cube(X_post_mat), EXACT_OPTS)
    prediction = gp.predict(X_post_mat, return_mean_gradient=True, return_var_gradient=True)
    zeros_cube = np.zeros((N_JOINT, N_JOINT, N_GROUP))
    identity_cube = np.repeat(np.eye(N_JOINT)[:, :, None], N_GROUP, axis=2)
    d_mean_cube = joint_post_eval.calc_d_obj_d_x_post(
        np.ones((N_JOINT, N_GROUP)), zeros_cube
    ).d_obj_d_x_post_ndim_njoint_ngroup_cube
    d_var_cube = joint_post_eval.calc_d_obj_d_x_post(
        np.zeros((N_JOINT, N_GROUP)), identity_cube
    ).d_obj_d_x_post_ndim_njoint_ngroup_cube
    assert d_mean_cube.shape == (N_DIM, N_JOINT, N_GROUP)
    # atol: as for a small variance, a small gradient's rounding error is absolute, relative to the largest entry.
    d_mean_post_d_x_post_mat = prediction.d_mean_post_d_x_post_mat
    np.testing.assert_allclose(
        d_mean_cube.reshape(N_DIM, -1, order="F").T,
        d_mean_post_d_x_post_mat,
        rtol=1e-10,
        atol=1e-12 * np.abs(d_mean_post_d_x_post_mat).max(),
    )
    d_var_post_d_x_post_mat = prediction.d_var_post_d_x_post_mat
    np.testing.assert_allclose(
        d_var_cube.reshape(N_DIM, -1, order="F").T,
        d_var_post_d_x_post_mat,
        rtol=1e-10,
        atol=1e-12 * np.abs(d_var_post_d_x_post_mat).max(),
    )


def test_one_group_from_a_matrix(gp, X_post_mat):
    # A 2-D array is one group: the joint posterior of every point.
    joint_post_result = gp.posterior().eval_joint_post(X_post_mat.T, EXACT_OPTS).result()
    assert joint_post_result.cov_ngrouppoint_ngrouppoint_ngroup_cube.shape == (N_JOINT * N_GROUP, N_JOINT * N_GROUP, 1)
    np.testing.assert_allclose(
        np.diag(joint_post_result.cov_ngrouppoint_ngrouppoint_ngroup_cube[:, :, 0]),
        gp.predict(X_post_mat).var_post_vec,
        rtol=1e-10,
        atol=1e-14,
    )


def test_cov_nugget(gp, X_post_mat):
    # The nugget is eta_g on each group's diagonal and nothing else, and it is on by default.
    posterior = gp.posterior()
    X_ndim_njoint_ngroup_cube = to_group_cube(X_post_mat)
    with_result = posterior.eval_joint_post(X_ndim_njoint_ngroup_cube).result()
    without_result = posterior.eval_joint_post(X_ndim_njoint_ngroup_cube, EXACT_OPTS).result()
    assert with_result.cov_eta_vec.shape == (N_GROUP,)
    assert np.all(with_result.cov_eta_vec > 0.0)
    assert np.all(without_result.cov_eta_vec == 0.0)
    eta_cube = np.stack([eta * np.eye(N_JOINT) for eta in with_result.cov_eta_vec], axis=2)
    np.testing.assert_allclose(
        with_result.cov_ngrouppoint_ngrouppoint_ngroup_cube - without_result.cov_ngrouppoint_ngrouppoint_ngroup_cube,
        eta_cube,
        atol=1e-15,
    )

    # A group holding one point twice has a singular covariance without the nugget; with it, it factors.
    X_ndim_njoint_ngroup_cube[:, 1, 0] = X_ndim_njoint_ngroup_cube[:, 0, 0]
    cov_mat = (
        posterior.eval_joint_post(X_ndim_njoint_ngroup_cube).result().cov_ngrouppoint_ngrouppoint_ngroup_cube[:, :, 0]
    )
    np.linalg.cholesky(cov_mat)


def test_evaluation_keeps_its_posterior_alive(X_post_mat):
    # The evaluation points into the posterior; keep_alive must hold the posterior once nothing else does.
    rng = np.random.default_rng(6)
    X_train_mat = rng.random((N_TRAIN, N_DIM))
    posterior = gpflash.GaussianProcess().fit(X_train_mat, X_train_mat.sum(axis=1)).posterior()
    joint_post_eval = posterior.eval_joint_post(to_group_cube(X_post_mat))
    del posterior
    gc.collect()
    d_obj_d_x_post_cube = joint_post_eval.calc_d_obj_d_x_post(
        np.ones((N_JOINT, N_GROUP)), np.zeros((N_JOINT, N_JOINT, N_GROUP))
    ).d_obj_d_x_post_ndim_njoint_ngroup_cube
    assert np.all(np.isfinite(d_obj_d_x_post_cube))


def test_refusals(gp, X_post_mat, tmp_path):
    posterior = gp.posterior()
    with pytest.raises(ValueError, match="2-D"):
        posterior.eval_joint_post(X_post_mat.T.ravel())
    with pytest.raises(gpflash.InvalidInputError, match="keep_gradient_data"):
        posterior.eval_joint_post(
            to_group_cube(X_post_mat), make_joint_post_opts(keep_gradient_data=False)
        ).calc_d_obj_d_x_post(np.ones((N_JOINT, N_GROUP)), np.zeros((N_JOINT, N_JOINT, N_GROUP)))
    with pytest.raises(ValueError, match="3-D"):
        posterior.eval_joint_post(to_group_cube(X_post_mat)).calc_d_obj_d_x_post(
            np.ones((N_JOINT, N_GROUP)), np.zeros((N_JOINT, N_JOINT))
        )
    # A mean-only file stores no Cholesky factor, so it has no covariance to give.
    path = tmp_path / "mean_only.h5"
    gp.save_precompute(path, include_variance_data=False)
    with pytest.raises(gpflash.InvalidInputError, match="mean-only"):
        gpflash.load_posterior(str(path)).eval_joint_post(to_group_cube(X_post_mat))


def test_shared_points_and_blocks(gp, X_post_mat):
    # Shared points lead every group; in blocks, the shared block is held once and the nugget is returned apart.
    posterior = gp.posterior()
    X_ndim_njoint_ngroup_cube = to_group_cube(X_post_mat)
    X_shared_ndim_nshared_mat = np.asfortranarray(np.random.default_rng(5).random((2, N_DIM)).T)
    n_shared = X_shared_ndim_nshared_mat.shape[1]
    full_result = posterior.eval_joint_post(
        X_ndim_njoint_ngroup_cube, X_shared_ndim_nshared_mat=X_shared_ndim_nshared_mat
    ).result()
    blocks_opts = make_joint_post_opts()
    blocks_opts.return_cov_blocks = True
    blocks_eval = posterior.eval_joint_post(X_ndim_njoint_ngroup_cube, blocks_opts, X_shared_ndim_nshared_mat)
    blocks_result = blocks_eval.result()
    assert full_result.cov_ngrouppoint_ngrouppoint_ngroup_cube.shape == (
        n_shared + N_JOINT,
        n_shared + N_JOINT,
        N_GROUP,
    )
    for i_group in range(N_GROUP):
        cov_mat = full_result.cov_ngrouppoint_ngrouppoint_ngroup_cube[:, :, i_group] - blocks_result.cov_eta_vec[
            i_group
        ] * np.eye(n_shared + N_JOINT)
        np.testing.assert_allclose(
            cov_mat[:n_shared, :n_shared], blocks_result.cov_shared_nshared_nshared_mat, rtol=1e-10, atol=1e-14
        )
        np.testing.assert_allclose(
            cov_mat[:n_shared, n_shared:],
            blocks_result.cov_shared_joint_nshared_njoint_ngroup_cube[:, :, i_group],
            rtol=1e-10,
            atol=1e-14,
        )
        np.testing.assert_allclose(
            cov_mat[n_shared:, n_shared:],
            blocks_result.cov_joint_njoint_njoint_ngroup_cube[:, :, i_group],
            rtol=1e-10,
            atol=1e-14,
        )
    joint_post_grad = blocks_eval.calc_d_obj_d_x_post_blocks(
        np.ones((n_shared + N_JOINT, N_GROUP)),
        np.zeros((n_shared, n_shared)),
        np.zeros((n_shared, N_JOINT, N_GROUP)),
        np.zeros((N_JOINT, N_JOINT, N_GROUP)),
        np.zeros(N_GROUP),
    )
    assert joint_post_grad.d_obj_d_x_shared_ndim_nshared_mat.shape == (N_DIM, n_shared)
    assert joint_post_grad.d_obj_d_x_post_ndim_njoint_ngroup_cube.shape == (N_DIM, N_JOINT, N_GROUP)

    # Sets of shared points, one per pair of groups, also as nested lists.
    X_shared_ndim_nshared_nset_cube = np.asfortranarray(np.random.default_rng(6).random((N_DIM, n_shared, 2)))
    sets_result = posterior.eval_joint_post(
        X_ndim_njoint_ngroup_cube, X_shared_ndim_nshared_mat=X_shared_ndim_nshared_nset_cube
    ).result()
    list_result = posterior.eval_joint_post(
        X_ndim_njoint_ngroup_cube, X_shared_ndim_nshared_mat=X_shared_ndim_nshared_nset_cube.tolist()
    ).result()
    np.testing.assert_array_equal(sets_result.mean_ngrouppoint_ngroup_mat, list_result.mean_ngrouppoint_ngroup_mat)
    with pytest.raises(ValueError, match=r"2-D .* X_shared_ndim_nshared_nset_cube 3-D"):
        posterior.eval_joint_post(X_ndim_njoint_ngroup_cube, X_shared_ndim_nshared_mat=np.zeros(N_DIM))


def test_obs_nugget_noise(gp, X_post_mat):
    # With one noise variance on a unit diagonal, each observation's diagonal gains the nugget and its noise.
    posterior = gp.posterior()
    noise_var_vec = np.full(len(X_post_mat), 2e-3)
    obs_nugget_noise_vec = posterior.calc_obs_nugget_noise_vec(X_post_mat.T, noise_var_vec)
    kmat_eta = posterior.post_model_info().kmat_eta
    np.testing.assert_allclose(obs_nugget_noise_vec, kmat_eta * posterior.hp_sig2_k() + noise_var_vec, rtol=1e-12)
