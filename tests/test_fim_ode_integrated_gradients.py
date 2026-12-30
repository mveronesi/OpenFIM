import csv
from types import SimpleNamespace
from typing import Callable, cast

import numpy as np
import pytest
import torch

from fim_ode_integrated_gradients import (
    integrated_gradients,
    intervention_errors,
    make_differentiable_field,
    projected_field,
    reference_field,
    report_completeness,
    write_pair_scores,
)
from fim_ode_jacobian import reference_jacobians
from fim_ode_system import DEFAULT_CONFIG, StateProjection, load_systems


def test_integrated_gradients_cross_term_and_time_dependent_field():
    def field(x, t):
        return torch.stack((t * x[:, 0] * x[:, 1], x[:, 0] ** 2), dim=1)

    def reference(t, x):
        return np.array([t * x[0] * x[1], x[0] ** 2])

    times = np.array([2.0, 3.0])
    states = np.array([[2.0, 4.0], [3.0, 1.0]])
    baseline = np.array([1.0, 2.0])
    ig = integrated_gradients(field, times, states, baseline, 4)
    np.testing.assert_allclose(ig[0], [[6.0, 6.0], [3.0, 0.0]], atol=1e-9)
    np.testing.assert_allclose(ig[1], [[9.0, -6.0], [8.0, 0.0]], atol=1e-9)
    residual = report_completeness("test", ig, lambda t, x: reference_field(reference, t, x), times, states, baseline)
    np.testing.assert_allclose(residual, 0, atol=1e-9)


def test_integrated_gradients_zero_delta_and_steps():
    def field(x, t):
        return x

    states = np.array([[1.0, 2.0], [3.0, 2.0]])
    result = integrated_gradients(field, np.array([0.0, 1.0]), states, states[0], 4)
    np.testing.assert_allclose(result[0], 0)
    np.testing.assert_allclose(result[1], [[2.0, 0.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="steps"):
        integrated_gradients(field, np.array([0.0, 1.0]), states, states[0], 1)


@pytest.mark.parametrize("name", ["damped_oscillator", "marwan2003"])
def test_reference_equations_support_torch_autograd(name):
    system = load_systems(DEFAULT_CONFIG)[name]
    state = np.array(system.initial_state, dtype=float) + 0.3
    expected = system.derivative(0.0, state)
    tensor = torch.tensor(state, dtype=torch.float64, requires_grad=True)
    derivative = cast(Callable[[float, torch.Tensor], torch.Tensor], system.derivative)
    actual = derivative(0.0, tensor)
    np.testing.assert_allclose(actual.detach().numpy(), expected)
    jacobian = torch.autograd.functional.jacobian(lambda x: derivative(0.0, x), tensor)
    numerical = reference_jacobians(system.derivative, np.array([0.0]), state[None])[0]
    np.testing.assert_allclose(jacobian.detach().numpy(), numerical, rtol=1e-7, atol=1e-7)
    batch = torch.stack((tensor, tensor * 2))
    np.testing.assert_allclose(derivative(0.0, batch).detach().numpy()[0], expected)


def test_differentiable_model_field_respects_projection_and_padding():
    class Predictions:
        def __init__(self, locations):
            x, y = locations[..., 0], locations[..., 1]
            self.drift = torch.stack((2 * x + y, -3 * x + 4 * y, x * 0), dim=-1)

        def renormalize(self):
            pass

    class Model:
        model_config = SimpleNamespace(dim_max_trajectory=3)
        spatial_norm = SimpleNamespace(normalization_map=lambda x, stats: x)

        def trajectory_encoding(self, traj, times, mask):
            return None, mask, SimpleNamespace(_states_norm_stats=None)

        def function_decoding(self, locations, feature_mask, wrapped, concept):
            return SimpleNamespace(predictions=Predictions(locations))

    projection = StateProjection(
        center=np.array([2.0, 5.0, 7.0]), scale=np.array([2.0, 4.0, 1.0]),
        constant=np.array([False, False, True]), basis=np.array([[0.6, 0.8, 0.0], [-0.8, 0.6, 0.0]]),
    )
    observations = np.array([[1.0, 2.0, 7.0], [3.0, 6.0, 7.0]])
    field = make_differentiable_field(Model(), projection, observations, np.array([0.0, 1.0]), "cpu")
    matrix = np.array([[2.0, 1.0], [-3.0, 4.0]])

    def vf(x):
        return x @ matrix.T

    tensor = torch.tensor(observations, dtype=torch.float64, requires_grad=True)
    actual = field(tensor, torch.zeros(2))
    np.testing.assert_allclose(actual.detach().numpy(), projected_field(vf, projection, observations), rtol=1e-6, atol=1e-6)
    actual.sum().backward()
    assert torch.isfinite(tensor.grad).all()
    assert torch.count_nonzero(tensor.grad[:, 2]) == 0
    attribution = integrated_gradients(field, np.array([0.0, 1.0]), observations, observations[0], 8)
    residual = attribution.sum(axis=2) - (
        projected_field(vf, projection, observations) - projected_field(vf, projection, np.broadcast_to(observations[0], observations.shape))
    )
    np.testing.assert_allclose(residual, 0, atol=1e-6)


def test_projected_field_excludes_state_center_and_constant_outputs():
    projection = StateProjection(
        center=np.array([5.0, 8.0, 9.0]),
        scale=np.array([2.0, 4.0, 1.0]),
        constant=np.array([False, False, True]),
        basis=np.array([[0.6, 0.8, 0.0]]),
    )
    result = projected_field(lambda x: np.ones_like(x) * 2, projection, np.array([[5.0, 8.0, 9.0]]))
    np.testing.assert_allclose(result, [[2.4, 6.4, 0.0]])


def test_intervention_score_distinguishes_nonlinear_linearization_and_ignores_constants(tmp_path):
    def field(t, x):
        return np.column_stack((x[:, 0] ** 2, x[:, 0] * x[:, 1]))

    states = np.array([[1.0, 2.0], [3.0, 1.0]])
    times = np.array([0.0, 1.0])
    jacobian = np.array([[[2.0, 0.0], [2.0, 1.0]], [[6.0, 0.0], [1.0, 3.0]]])
    result = intervention_errors(field, field, times, states, np.array([0.5, 0.0]), jacobian)
    active, scale, jac_rmse, ig_rmse, jac_pair, ig_pair, counts = result
    np.testing.assert_array_equal(active, [True, False])
    np.testing.assert_array_equal(counts, [4, 0])
    np.testing.assert_allclose(ig_rmse, 0, atol=1e-14)
    np.testing.assert_allclose(jac_rmse, [0.25, 0.0], atol=1e-14)
    assert np.isnan(jac_pair[:, 1]).all()
    path = tmp_path / "scores.csv"
    write_pair_scores(path, [("full", result)])
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 4
    assert rows[0]["output"] == "f1" and rows[0]["input"] == "x1"
    assert float(rows[0]["jacobian_rmse"]) == pytest.approx(0.25)
    assert rows[1]["active"] == "False" and rows[1]["ig_rmse"] == ""


def test_nonnegative_interventions_skip_invalid_points():
    def field(t, x):
        assert np.all(x >= 0)
        return x**2

    states = np.array([[0.1], [1.0]])
    result = intervention_errors(
        field, field, np.array([0.0, 1.0]), states, np.array([0.5]), (2 * states)[:, :, None], nonnegative=True,
    )
    np.testing.assert_array_equal(result[-1], [3])
    np.testing.assert_allclose(result[3], 0)


def test_intervention_score_rejects_all_constant_inputs():
    with pytest.raises(ValueError, match="zero variance"):
        intervention_errors(None, None, np.array([0.0]), np.zeros((1, 2)), np.zeros(2), np.zeros((1, 2, 2)))
