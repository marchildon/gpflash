"""GpFlash's BoTorch models in Ax: a loop selects and fits GpFlashBoTorchModel, a leave-one-out takes BoTorch's
efficient one, a cross-validation warm-starts its refits, and an experiment saved mid-loop resumes; one with an integer
parameter and an outcome constraint fits a model per metric; GpFlashFittedSingleTaskGP fits through GpFlash too."""

import math

import pytest

pytest.importorskip("torch")
pytest.importorskip("botorch")
pytest.importorskip("ax")

from ax.adapter import cross_validation as ax_cross_validation
from ax.adapter.cross_validation import cross_validate
from ax.api.client import Client
from ax.api.configs import RangeParameterConfig
from ax.api.utils.generation_strategy_dispatch import choose_generation_strategy
from ax.api.utils.structs import GenerationStrategyDispatchStruct
from ax.generators.torch.botorch_modular.surrogate import ModelConfig

import gpflash.botorch.ax  # noqa: F401  (registers GpFlashBoTorchModel with Ax)
from gpflash.botorch import GpFlashBoTorchModel, GpFlashFittedSingleTaskGP

N_INITIAL = 5


def branin(x1, x2):
    return (
        (x2 - 5.1 / (4.0 * math.pi**2) * x1**2 + 5.0 / math.pi * x1 - 6.0) ** 2
        + 10.0 * (1.0 - 1.0 / (8.0 * math.pi)) * math.cos(x1)
        + 10.0
    )


def set_strategy(client, model_class):
    """Random initial trials, then Bayesian optimization with model_class."""
    dispatch_struct = GenerationStrategyDispatchStruct(
        method="custom", initialization_budget=N_INITIAL, initialization_random_seed=0
    )
    client.set_generation_strategy(
        choose_generation_strategy(dispatch_struct, model_config=ModelConfig(botorch_model_class=model_class))
    )


def make_client(model_class=GpFlashBoTorchModel):
    client = Client()
    client.configure_experiment(
        parameters=[
            RangeParameterConfig(name="x1", parameter_type="float", bounds=(-5.0, 10.0)),
            RangeParameterConfig(name="x2", parameter_type="float", bounds=(0.0, 15.0)),
        ]
    )
    client.configure_optimization(objective="-branin")
    set_strategy(client, model_class)
    return client


def run_trials(client, n_trial):
    for _ in range(n_trial):
        for trial_index, parameters in client.get_next_trials(max_trials=1).items():
            client.complete_trial(
                trial_index=trial_index, raw_data={"branin": branin(parameters["x1"], parameters["x2"])}
            )


def bo_model(client):
    """The model behind the last Bayesian optimization trial."""
    return client._generation_strategy.adapter.generator.surrogate.model


def test_loop_fits_gpflash_botorch_model(tmp_path, monkeypatch):
    # Each model's load_state_dict and custom_fit calls, in order; keyed by the model, which keeps it alive.
    calls_by_model = {}
    for method_name in ("load_state_dict", "custom_fit"):
        method = getattr(GpFlashBoTorchModel, method_name)

        def recorded(self, *args, _method=method, _method_name=method_name, **kwargs):
            calls_by_model.setdefault(self, []).append(_method_name)
            return _method(self, *args, **kwargs)

        monkeypatch.setattr(GpFlashBoTorchModel, method_name, recorded)

    client = make_client()
    run_trials(client, 10)
    assert isinstance(bo_model(client), GpFlashBoTorchModel)
    assert len(client._experiment.trials) == 10
    assert ["custom_fit"] in calls_by_model.values()

    # Ax's leave-one-out without refits takes BoTorch's efficient leave-one-out, which reads the model's prior
    # (forward), rather than falling back to a refit per fold.
    adapter = client._generation_strategy.adapter
    calls_by_model.clear()
    with monkeypatch.context() as patch:
        patch.setattr(ax_cross_validation, "_fold_cross_validate", None)  # the fallback, which would fail if called
        assert len(cross_validate(adapter, folds=-1)) == len(bo_model(client).train_targets)
    assert calls_by_model == {}

    # Ax's warm start, a cross-validation that refits: each fold's model loads the full model's state and fits from
    # there, through GpFlash.
    adapter.generator.refit_on_cv = True
    calls_by_model.clear()
    cross_validate(adapter, folds=2)
    assert list(calls_by_model.values()) == [["load_state_dict", "custom_fit"]] * 2

    # Saved after ten trials and resumed for three more; the resumed loop still uses GpFlashBoTorchModel.
    path = tmp_path / "client.json"
    client.save_to_json_file(str(path))
    resumed = Client.load_from_json_file(str(path))
    run_trials(resumed, 3)
    assert isinstance(bo_model(resumed), GpFlashBoTorchModel)
    assert len(resumed._experiment.trials) == 13


def test_loop_fits_gpflash_fitted_single_task_gp(monkeypatch):
    # GpFlashFittedSingleTaskGP needs no registration, being a SingleTaskGP; Ax's fits still go through GpFlash.
    n_custom_fit = 0
    custom_fit = GpFlashFittedSingleTaskGP.custom_fit

    def counted_custom_fit(self, mll, **kwargs):
        nonlocal n_custom_fit
        n_custom_fit += 1
        return custom_fit(self, mll, **kwargs)

    monkeypatch.setattr(GpFlashFittedSingleTaskGP, "custom_fit", counted_custom_fit)
    client = make_client(GpFlashFittedSingleTaskGP)
    run_trials(client, N_INITIAL + 2)
    assert isinstance(bo_model(client), GpFlashFittedSingleTaskGP)
    assert n_custom_fit >= 1  # however often Ax chooses to refit


@pytest.mark.parametrize("model_class", [GpFlashBoTorchModel, GpFlashFittedSingleTaskGP])
def test_loop_with_an_integer_parameter_and_an_outcome_constraint(model_class):
    # Two metrics, the objective and the constrained one, and a parameter that takes whole numbers only.
    client = Client()
    client.configure_experiment(
        parameters=[
            RangeParameterConfig(name="x1", parameter_type="float", bounds=(-5.0, 10.0)),
            RangeParameterConfig(name="n2", parameter_type="int", bounds=(0, 15)),
        ]
    )
    client.configure_optimization(objective="-branin", outcome_constraints=["load <= 12.0"])
    set_strategy(client, model_class)
    for _ in range(N_INITIAL + 2):
        for trial_index, parameters in client.get_next_trials(max_trials=1).items():
            x1, n2 = parameters["x1"], parameters["n2"]
            assert isinstance(n2, int)
            assert 0 <= n2 <= 15
            client.complete_trial(trial_index=trial_index, raw_data={"branin": branin(x1, n2), "load": x1 + n2})
    model = bo_model(client)
    assert len(model.models) == 2
    assert all(isinstance(metric_model, model_class) for metric_model in model.models)
