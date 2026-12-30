from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import damped_oscillator
import fim_ode_system
import marwan2003


@pytest.mark.parametrize("name", ["damped_oscillator", "marwan2003"])
def test_context_matches_original_experiment(name):
    system = fim_ode_system.SYSTEMS[name]
    times, truth, context_grid, context_truth = fim_ode_system.solve_reference(system)
    context_times, observations = fim_ode_system.sample_context(context_grid, context_truth, 128, 0.03, 42)

    if name == "damped_oscillator":
        expected_times = np.linspace(0, 12, 601)
        expected_truth = damped_oscillator.exact(expected_times)
        expected_context, expected_observations = damped_oscillator.sample(0.03)
    else:
        expected_times, expected_truth, expected_context, expected_observations = marwan2003.experiment(
            marwan2003.DEFAULT_X0, 0.03, 42
        )

    np.testing.assert_array_equal(times, expected_times)
    np.testing.assert_array_equal(context_times, expected_context)
    np.testing.assert_allclose(truth, expected_truth, rtol=0, atol=1e-9)
    np.testing.assert_allclose(observations, expected_observations, rtol=0, atol=1e-9)
    assert np.any(times > context_times[-1])


def test_run_system_reports_finite_held_out_error(monkeypatch, capsys, tmp_path):
    system = fim_ode_system.SYSTEMS["damped_oscillator"]
    times, truth, _, _ = fim_ode_system.solve_reference(system)
    model = SimpleNamespace(model_config=SimpleNamespace(dim_max_trajectory=3), eval=lambda: None)
    monkeypatch.setattr(fim_ode_system, "load_fim_ode_hf", lambda **kwargs: model)

    def integrate(**kwargs):
        np.testing.assert_array_equal(kwargs["t_eval"], times)
        assert kwargs["ctx_times"][-1] == 8
        return truth.copy()

    monkeypatch.setattr(fim_ode_system, "integrate_from_context", integrate)
    monkeypatch.setattr(fim_ode_system, "plot_results", lambda *args: None)
    fim_ode_system.run_system(system, output=tmp_path / "plot.png")
    output = capsys.readouterr().out
    assert "Held out RMSE: x1=0  x2=0" in output
    assert "variance retained" not in output


@pytest.mark.parametrize("dimensions", [1, 3])
def test_run_system_reports_pca_variance(monkeypatch, capsys, tmp_path, dimensions):
    system = fim_ode_system.SYSTEMS["marwan2003"]
    _, truth, _, observations = marwan2003.experiment(marwan2003.DEFAULT_X0, 0.03, 42)
    scale = observations.std(axis=0)
    standardized = (observations - observations.mean(axis=0)) / np.where(scale == 0, 1, scale)
    eigenvalues = np.linalg.eigvalsh(standardized.T @ standardized)
    retained = eigenvalues[-dimensions:].sum() / eigenvalues.sum()

    model = SimpleNamespace(model_config=SimpleNamespace(dim_max_trajectory=dimensions), eval=lambda: None)
    monkeypatch.setattr(fim_ode_system, "load_fim_ode_hf", lambda **kwargs: model)
    monkeypatch.setattr(fim_ode_system, "integrate_from_context", lambda **kwargs: np.zeros((len(truth), dimensions)))
    monkeypatch.setattr(fim_ode_system, "plot_results", lambda *args: None)
    fim_ode_system.run_system(system, output=tmp_path / "plot.png")
    output = capsys.readouterr().out

    assert f"Context variance retained by {dimensions} PCA components: {retained:.2%}" in output
    assert "PCA reconstruction RMSE" not in output


def test_zero_variance_pca_is_reported_as_undefined(monkeypatch, capsys, tmp_path):
    system = fim_ode_system.SYSTEMS["marwan2003"]
    times = np.array([0.0, 1.0, 2.0])
    truth = np.zeros((3, 12))
    monkeypatch.setattr(fim_ode_system, "solve_reference", lambda _: (times, truth, times[:2], truth[:2]))
    model = SimpleNamespace(model_config=SimpleNamespace(dim_max_trajectory=3), eval=lambda: None)
    monkeypatch.setattr(fim_ode_system, "load_fim_ode_hf", lambda **kwargs: model)
    monkeypatch.setattr(fim_ode_system, "integrate_from_context", lambda **kwargs: np.zeros((3, 1)))
    monkeypatch.setattr(fim_ode_system, "plot_results", lambda *args: None)
    fim_ode_system.run_system(system, n_context=2, output=tmp_path / "plot.png")
    assert "Context variance retained by PCA: undefined (zero context variance)." in capsys.readouterr().out


@pytest.mark.parametrize("context_stop", [0.0, 12.0, float("nan")])
def test_invalid_context_interval(context_stop):
    system = replace(fim_ode_system.SYSTEMS["damped_oscillator"], context_stop=context_stop)
    with pytest.raises(ValueError, match="context_stop"):
        fim_ode_system.solve_reference(system)
