import csv

import numpy as np
import pytest

from fim_ode_integrated_gradients import (
    integrated_gradients,
    intervention_errors,
    projected_field,
    reference_field,
    report_completeness,
    write_pair_scores,
)
from fim_ode_sensitivity import reference_jacobians
from fim_ode_system import StateProjection


def test_integrated_gradients_cross_term_and_time_dependent_field():
    def field(t, x):
        return np.array([t * x[0] * x[1], x[0] ** 2])

    times = np.array([2.0, 3.0])
    states = np.array([[2.0, 4.0], [3.0, 1.0]])
    baseline = np.array([1.0, 2.0])
    ig = integrated_gradients(lambda t, x: reference_jacobians(field, t, x), times, states, baseline, 4)
    np.testing.assert_allclose(ig[0], [[6.0, 6.0], [3.0, 0.0]], atol=1e-9)
    np.testing.assert_allclose(ig[1], [[9.0, -6.0], [8.0, 0.0]], atol=1e-9)
    residual = report_completeness("test", ig, lambda t, x: reference_field(field, t, x), times, states, baseline)
    np.testing.assert_allclose(residual, 0, atol=1e-9)


def test_integrated_gradients_zero_delta_and_steps():
    def jacobian(t, x):
        return np.broadcast_to(np.eye(2), (len(x), 2, 2))

    states = np.array([[1.0, 2.0], [3.0, 2.0]])
    result = integrated_gradients(jacobian, np.array([0.0, 1.0]), states, states[0], 4)
    np.testing.assert_allclose(result[0], 0)
    np.testing.assert_allclose(result[1], [[2.0, 0.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="steps"):
        integrated_gradients(jacobian, np.array([0.0, 1.0]), states, states[0], 1)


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
