"""The thread setting and the configuration report."""

import threading
import warnings

import numpy as np
import pytest

import gpflash
from gpflash._config import _warn_if_blas_threads_differ


@pytest.fixture(autouse=True)
def _restore_num_threads():
    yield
    gpflash.set_num_threads(None)


def _fit_mll(n_train: int = 300) -> float:
    X_train_mat = np.random.default_rng(0).random((n_train, 3))
    f_val_train_vec = np.sin(3 * X_train_mat).sum(axis=1)
    return gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec, sig2_f_val="estimate").mll()


def test_set_num_threads_and_back():
    n_thread_default = gpflash.get_num_threads()
    assert n_thread_default >= 1
    gpflash.set_num_threads(3)
    assert gpflash.get_num_threads() == 3
    gpflash.set_num_threads(None)
    assert gpflash.get_num_threads() == n_thread_default


def test_setting_reaches_other_python_threads():
    gpflash.set_num_threads(3)
    n_threads = []
    thread = threading.Thread(target=lambda: n_threads.append(gpflash.get_num_threads()))
    thread.start()
    thread.join()
    assert n_threads == [3]


@pytest.mark.parametrize("n_thread", [0, -2])
def test_refuses_a_count_below_one(n_thread):
    with pytest.raises(gpflash.InvalidInputError, match="at least 1"):
        gpflash.set_num_threads(n_thread)


def test_fit_agrees_at_any_thread_count():
    n_thread_default = gpflash.get_num_threads()
    mlls = []
    for n_thread in (1, 4):
        gpflash.set_num_threads(n_thread)
        mlls.append(_fit_mll())
    assert mlls[0] == pytest.approx(mlls[1], rel=1e-6)
    # A computation puts OpenMP's own count back.
    gpflash.set_num_threads(None)
    assert gpflash.get_num_threads() == n_thread_default


def test_config_reports_the_installation(monkeypatch):
    monkeypatch.setenv("OMP_PROC_BIND", "false")
    gpflash.set_num_threads(2)
    config = gpflash.get_config()
    assert config["gpflash"] == gpflash.__version__
    assert config["num_threads"] == 2
    assert config["blas_vendor"] and config["compiler"] and config["simd"]
    assert config["environment"]["OMP_PROC_BIND"] == "false"


def test_show_config_prints_every_entry(capsys):
    gpflash.show_config()
    printed = capsys.readouterr().out
    assert all(f"{name}:" in printed for name in gpflash.get_config())


def test_warns_where_blas_threads_differ():
    with pytest.warns(RuntimeWarning, match="own threads, 1, not GpFlash's 8"):
        _warn_if_blas_threads_differ(1, 8)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_if_blas_threads_differ(8, 8)
        _warn_if_blas_threads_differ(0, 0)  # a BLAS without threads of its own
