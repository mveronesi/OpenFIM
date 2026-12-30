import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from fim_ode_sensitivity import learned_jacobians, plot_jacobians, reference_jacobians, sensitivity_states
from fim_ode_system import DEFAULT_CONFIG, ODESystem, StateProjection, load_systems


def test_sensitivity_states_solve_at_requested_times():
    system = ODESystem("exponential", lambda t, x: x, (1.0,), time_span=(0.0, 1.0))
    times = np.linspace(0, 1, 7)
    np.testing.assert_allclose(sensitivity_states(system, times)[:, 0], np.exp(times), rtol=1e-9)


def test_reference_jacobians_match_oscillator_and_marwan():
    systems = load_systems(DEFAULT_CONFIG)
    oscillator = systems["damped_oscillator"]
    states = np.array([[1.0, 0.0], [0.2, -0.5]])
    actual = reference_jacobians(oscillator.derivative, np.array([0.0, 2.0]), states)
    np.testing.assert_allclose(actual, np.broadcast_to([[0.0, 1.0], [-4.0, -0.24]], actual.shape), atol=1e-9)

    marwan = systems["marwan2003"]
    state = np.array(marwan.initial_state, dtype=float)
    state[1], state[2], state[3] = 0.4, 0.6, 0.2
    jacobian = reference_jacobians(marwan.derivative, np.array([0.0]), state[None])[0]
    np.testing.assert_allclose(jacobian[2, [1, 2, 3]], [-0.3, -0.2, 0.8], atol=1e-9)
    np.testing.assert_allclose(jacobian[0, :3], [-0.5, 1.0, 0.0], atol=1e-9)


def test_reference_uses_each_time():
    def field(t, x):
        return np.array([t * x[0] ** 2])

    result = reference_jacobians(field, np.array([1.0, 3.0]), np.array([[2.0], [2.0]]))
    np.testing.assert_allclose(result[:, 0, 0], [4.0, 12.0], rtol=1e-9)


def test_learned_jacobians_transform_pca_and_constant_dimensions():
    projection = StateProjection(
        center=np.array([2.0, 5.0, 7.0]),
        scale=np.array([2.0, 4.0, 1.0]),
        constant=np.array([False, False, True]),
        basis=np.array([[0.6, 0.8, 0.0], [-0.8, 0.6, 0.0]]),
    )
    matrix = np.array([[1.0, 2.0], [-3.0, 4.0]])
    states = np.array([[1.0, 2.0, 7.0], [3.0, 6.0, 7.0]])
    actual = learned_jacobians(lambda x: x @ matrix.T, projection, states, 1e-3)
    encode = projection.basis / projection.scale
    decode = projection.scale[:, None] * projection.basis.T
    decode[projection.constant] = 0
    expected = decode @ matrix @ encode
    np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape), atol=1e-10)


def test_learned_jacobians_identity_and_invalid_output():
    projection = StateProjection.fit(np.ones((4, 2)), 2)
    states = np.array([[2.0, -3.0]])
    result = learned_jacobians(lambda x: np.column_stack((x[:, 0] ** 2, x[:, 0] * x[:, 1])), projection, states, 1e-4)
    np.testing.assert_allclose(result[0], [[4.0, 0.0], [-3.0, 2.0]], atol=1e-9)
    with pytest.raises(RuntimeError, match="invalid vector-field"):
        learned_jacobians(lambda x: np.full_like(x, np.nan), projection, states, 1e-3)


def test_plot_includes_every_pair(tmp_path):
    output = tmp_path / "sensitivity.png"
    values = np.zeros((3, 2, 2))
    plot_jacobians("test", np.array([0.0, 1.0, 2.0]), values, values, 1.0, output)
    assert output.stat().st_size > 0
