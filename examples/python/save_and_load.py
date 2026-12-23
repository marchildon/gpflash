"""Save a fitted posterior, and load it to predict without the data or the fit."""

import tempfile
from pathlib import Path

import numpy as np

import gpflash

rng = np.random.default_rng(0)
X_train_mat = rng.random((100, 3))
f_val_train_vec = np.sin(3 * X_train_mat).sum(axis=1)
X_post_mat = rng.random((10, 3))

gp = gpflash.GaussianProcess().fit(X_train_mat, f_val_train_vec)

with tempfile.TemporaryDirectory() as directory:
    path = str(Path(directory) / "posterior.h5")
    gp.save_precompute(path)
    loaded_gp = gpflash.GaussianProcess.load_posterior(path)

difference = np.abs(loaded_gp.predict(X_post_mat).mean_post_vec - gp.predict(X_post_mat).mean_post_vec).max()
print(f"largest difference between the saved and the loaded model's predictions: {difference:.1e}")
