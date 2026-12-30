from dataclasses import replace
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import damped_oscillator
import fim_ode_system
import marwan2003


@pytest.fixture(scope="module")
def systems():
    return fim_ode_system.load_systems(fim_ode_system.DEFAULT_CONFIG)


@pytest.mark.parametrize("name", ["damped_oscillator", "marwan2003"])
def test_context_matches_original_experiment(name, systems):
    system = systems[name]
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


def test_run_system_reports_finite_held_out_error(monkeypatch, capsys, tmp_path, systems):
    system = systems["damped_oscillator"]
    times, truth, _, _ = fim_ode_system.solve_reference(system)
    model = SimpleNamespace(model_config=SimpleNamespace(dim_max_trajectory=3), eval=lambda: None)
    monkeypatch.setattr(fim_ode_system, "load_fim_ode_hf", lambda **kwargs: model)

    def integrate(**kwargs):
        np.testing.assert_array_equal(kwargs["t_eval"], times)
        assert kwargs["ctx_times"][-1] == 8
        return truth.copy()

    monkeypatch.setattr(fim_ode_system, "integrate_from_context", integrate)
    monkeypatch.setattr(fim_ode_system, "plot_results", lambda *args: None)
    fim_ode_system.run_system(system, noise=0.03, seed=42, n_context=128, output=tmp_path / "plot.png")
    output = capsys.readouterr().out
    assert "Held out RMSE: x1=0  x2=0" in output
    assert "variance retained" not in output


@pytest.mark.parametrize("dimensions", [1, 3])
def test_run_system_reports_pca_variance(monkeypatch, capsys, tmp_path, dimensions, systems):
    system = systems["marwan2003"]
    _, truth, _, observations = marwan2003.experiment(marwan2003.DEFAULT_X0, 0.03, 42)
    scale = observations.std(axis=0)
    standardized = (observations - observations.mean(axis=0)) / np.where(scale == 0, 1, scale)
    eigenvalues = np.linalg.eigvalsh(standardized.T @ standardized)
    retained = eigenvalues[-dimensions:].sum() / eigenvalues.sum()

    model = SimpleNamespace(model_config=SimpleNamespace(dim_max_trajectory=dimensions), eval=lambda: None)
    monkeypatch.setattr(fim_ode_system, "load_fim_ode_hf", lambda **kwargs: model)
    monkeypatch.setattr(fim_ode_system, "integrate_from_context", lambda **kwargs: np.zeros((len(truth), dimensions)))
    monkeypatch.setattr(fim_ode_system, "plot_results", lambda *args: None)
    fim_ode_system.run_system(system, noise=0.03, seed=42, n_context=128, output=tmp_path / "plot.png")
    output = capsys.readouterr().out

    assert f"Context variance retained by {dimensions} PCA components: {retained:.2%}" in output
    assert "PCA reconstruction RMSE" not in output


def test_zero_variance_pca_is_reported_as_undefined(monkeypatch, capsys, tmp_path, systems):
    system = systems["marwan2003"]
    times = np.array([0.0, 1.0, 2.0])
    truth = np.zeros((3, 12))
    monkeypatch.setattr(fim_ode_system, "solve_reference", lambda _: (times, truth, times[:2], truth[:2]))
    model = SimpleNamespace(model_config=SimpleNamespace(dim_max_trajectory=3), eval=lambda: None)
    monkeypatch.setattr(fim_ode_system, "load_fim_ode_hf", lambda **kwargs: model)
    monkeypatch.setattr(fim_ode_system, "integrate_from_context", lambda **kwargs: np.zeros((3, 1)))
    monkeypatch.setattr(fim_ode_system, "plot_results", lambda *args: None)
    fim_ode_system.run_system(system, noise=0.03, seed=42, n_context=2, output=tmp_path / "plot.png")
    assert "Context variance retained by PCA: undefined (zero context variance)." in capsys.readouterr().out


@pytest.mark.parametrize("context_stop", [0.0, 12.0, float("nan")])
def test_invalid_context_interval(context_stop, systems):
    system = replace(systems["damped_oscillator"], context_stop=context_stop)
    with pytest.raises(ValueError, match="context_stop"):
        fim_ode_system.solve_reference(system)


def test_load_config_uses_equation_parameters(tmp_path):
    config_text = fim_ode_system.DEFAULT_CONFIG.read_text()
    config_text = config_text.replace("damping = 0.24", "damping = 0.8")
    config_text = config_text.replace("k2 = 0.5", "k2 = 0.7")
    config_path = tmp_path / "config.toml"
    config_path.write_text(config_text)

    systems = fim_ode_system.load_systems(config_path)
    system = systems["damped_oscillator"]
    np.testing.assert_allclose(system.derivative(0, np.array([2.0, 1.0])), [1.0, -8.8])
    times, truth, _, _ = fim_ode_system.solve_reference(system)
    assert len(times) == 601
    np.testing.assert_array_equal(truth[0], [1.0, 0.0])
    marwan = systems["marwan2003"]
    assert marwan.derivative(0, np.asarray(marwan.initial_state))[0] == -0.7


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("damping = 0.24", "damping = nan", "finite number"),
        ("damping = 0.24", "unknown = 0.24", "Invalid parameters"),
        ("[systems.damped_oscillator]", "[systems.missing]", "systems must contain exactly"),
        ("stiffness = 4.0", "stiffness = true", "finite number"),
    ],
)
def test_invalid_config_fails_explicitly(tmp_path, old, new, message):
    config_path = tmp_path / "config.toml"
    config_path.write_text(fim_ode_system.DEFAULT_CONFIG.read_text().replace(old, new))
    with pytest.raises(ValueError, match=message):
        fim_ode_system.load_systems(config_path)


def test_cli_overrides_config(monkeypatch, tmp_path):
    config_path = tmp_path / "config.toml"
    config_path.write_text(fim_ode_system.DEFAULT_CONFIG.read_text().replace("k2 = 0.5", "k2 = 0.7"))
    calls = []
    monkeypatch.setattr(fim_ode_system, "run_system", lambda *args: calls.append(args))
    monkeypatch.setattr(
        sys, "argv", ["fim_ode_system.py", "--config", str(config_path), "--system", "marwan2003", "--seed", "7", "--noise", "0.2"]
    )
    fim_ode_system.main()
    system, noise, seed, context_points, output = calls[0]
    assert (system.name, noise, seed, context_points, output) == ("marwan2003", 0.2, 7, 128, None)
    assert system.derivative(0, np.asarray(system.initial_state))[0] == -0.7
