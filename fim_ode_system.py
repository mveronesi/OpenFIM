"""Run a registered ODE system through the pretrained FIM-ODE model.

Equation parameters live in config.toml next to this script. To add a system,
define its derivative, add it to DERIVATIVES and load_systems, then add its
parameters to the configuration. The derivative must return one rate for each
state variable. For integrated gradients it must also accept batched PyTorch
tensors and preserve gradients. Systems with more state variables than the
model supports are standardized and projected to PCA coordinates, then
reconstructed in the original units. The percentage of standardized context
variance retained by the selected components is reported.

Each system specifies separate evaluation and context sampling grids. The
context ends before the evaluation interval so that held-out RMSE is defined.

Run from the repository root, for example:
    python fim_ode_system.py --system damped_oscillator
    python fim_ode_system.py --system marwan2003 --noise 0.03 --seed 42
    python fim_ode_system.py --config path/to/config.toml
"""

import argparse
from dataclasses import dataclass
from functools import partial
from inspect import signature
from pathlib import Path
import re
import sys
from typing import Callable, TypeVar, cast

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
import torch
from fim.models.ode import load_fim_ode_hf
from ode_tutorial_helper import integrate_from_context, quiet_native_stderr

StateArray = TypeVar("StateArray", np.ndarray, torch.Tensor)
Derivative = Callable[[float, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class ODESystem:
    name: str
    derivative: Derivative
    initial_state: tuple[float, ...]
    time_span: tuple[float, float] = (0.0, 12.0)
    n_points: int = 601
    context_stop: float = 8.0
    context_grid_points: int = 513


def _stack_rates(state: StateArray, rates: list) -> StateArray:
    if isinstance(state, torch.Tensor):
        return cast(StateArray, torch.stack(rates, dim=-1))
    return cast(StateArray, np.stack(rates, axis=-1))


def rhs(t: float | torch.Tensor, state: StateArray, *, damping: float, stiffness: float) -> StateArray:
    """Derivative of a damped oscillator."""
    _ = t
    position, velocity = state[..., 0], state[..., 1]
    return _stack_rates(state, [velocity, -damping * velocity - stiffness * position])


def marwan2003_rhs(
    t: float | torch.Tensor,
    state: StateArray,
    *,
    k2: float,
    k3: float,
    k4: float,
    k5: float,
    k6: float,
    k7: float,
    k8: float,
    k9: float,
    k10: float,
    k11: float,
    k12: float,
    k13: float,
    k14: float,
) -> StateArray:
    """Closed-form derivative of the 12-state Marwan regulatory system."""
    _ = t
    x1, x2, x3, x4, x5, x6, x7, x8, x11 = (state[..., i] for i in (0, 1, 2, 3, 4, 5, 6, 7, 10))
    exchange = k2 * x1 - k3 * x2
    binding = k4 * x3 * x2 - k5 * x4
    transfer = k6 * x5 * x4
    activation = k7 * x6 * x7
    decay = k8 * x7 * k14
    loss = k13 * x2
    return _stack_rates(
        state,
        [
            -exchange,
            exchange - loss,
            -binding,
            binding,
            -transfer,
            transfer - activation,
            -decay,
            activation + k9 / (1 + x11**3) - k11 * x8,
            x1 * 0,
            decay,
            k10 / (1 + x8**3) - k12 * x11,
            loss,
        ]
    )


DERIVATIVES = {"damped_oscillator": rhs, "marwan2003": marwan2003_rhs}
DEFAULT_CONFIG = Path(__file__).resolve().with_name("config.toml")


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


def load_systems(path: Path) -> dict[str, ODESystem]:
    with path.open("rb") as file:
        config = tomllib.load(file)
    try:
        configured_systems = config["systems"]
        if not isinstance(configured_systems, dict):
            raise ValueError("systems must be a table.")
        if set(configured_systems) != set(DERIVATIVES):
            raise ValueError(f"systems must contain exactly: {', '.join(DERIVATIVES)}.")
        configured_derivatives = {}
        for name, derivative in DERIVATIVES.items():
            params = configured_systems[name]
            if not isinstance(params, dict):
                raise ValueError(f"systems.{name} must be a table.")
            parameters = {key: _number(value, f"systems.{name}.{key}") for key, value in params.items()}
            try:
                signature(derivative).bind(0.0, np.empty(0), **parameters)
            except TypeError as error:
                raise ValueError(f"Invalid parameters for systems.{name}: {error}") from error
            configured_derivatives[name] = partial(derivative, **parameters)
    except KeyError as error:
        raise ValueError(f"Missing required configuration key: {error.args[0]}") from error
    return {
        "damped_oscillator": ODESystem(
            name="damped_oscillator",
            derivative=configured_derivatives["damped_oscillator"],
            initial_state=(1.0, 0.0),
        ),
        "marwan2003": ODESystem(
            name="marwan2003",
            derivative=configured_derivatives["marwan2003"],
            initial_state=(1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0),
            n_points=1201,
            context_grid_points=801,
        ),
    }


@dataclass(frozen=True)
class StateProjection:
    center: np.ndarray
    scale: np.ndarray
    constant: np.ndarray
    basis: np.ndarray | None
    retained_variance: float | None = None

    @classmethod
    def fit(cls, observations: np.ndarray, max_dimensions: int) -> "StateProjection":
        dimension = observations.shape[1]
        if dimension <= max_dimensions:
            return cls(
                center=np.zeros(dimension),
                scale=np.ones(dimension),
                constant=np.zeros(dimension, dtype=bool),
                basis=None,
            )

        center = observations.mean(axis=0)
        raw_scale = observations.std(axis=0)
        constant = raw_scale == 0
        scale = np.where(constant, 1.0, raw_scale)
        standardized = (observations - center) / scale
        _, singular_values, components = np.linalg.svd(standardized, full_matrices=False)
        if singular_values.size and singular_values[0] > 0:
            tolerance = singular_values[0] * max(standardized.shape) * np.finfo(float).eps
            rank = int(np.count_nonzero(singular_values > tolerance))
        else:
            rank = 0
        n_components = min(max_dimensions, dimension, max(rank, 1))
        variance = singular_values**2
        retained_variance = float(variance[:n_components].sum() / variance.sum()) if variance.sum() > 0 else None
        return cls(center, scale, constant, components[:n_components], retained_variance)

    @property
    def output_dimension(self) -> int:
        return self.basis.shape[0] if self.basis is not None else len(self.center)

    def encode(self, states: np.ndarray) -> np.ndarray:
        if self.basis is None:
            return states
        return ((states - self.center) / self.scale) @ self.basis.T

    def decode(self, states: np.ndarray) -> np.ndarray:
        if self.basis is None:
            return states
        decoded = (states @ self.basis) * self.scale + self.center
        decoded[..., self.constant] = self.center[self.constant]
        return decoded


def solve_reference(system: ODESystem) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    initial_state = np.asarray(system.initial_state, dtype=float)
    start, stop = system.time_span
    if initial_state.ndim != 1 or initial_state.size == 0 or not np.isfinite(initial_state).all():
        raise ValueError("initial_state must be a nonempty, finite one-dimensional sequence.")
    if not np.isfinite([start, stop]).all() or stop <= start:
        raise ValueError("time_span must contain finite, increasing start and stop values.")
    if system.n_points < 2:
        raise ValueError("n_points must be at least 2.")
    if not np.isfinite(system.context_stop) or not start < system.context_stop < stop:
        raise ValueError("context_stop must be finite and strictly inside time_span.")
    if system.context_grid_points < 2:
        raise ValueError("context_grid_points must be at least 2.")

    def checked_derivative(t: float, state: np.ndarray) -> np.ndarray:
        derivative = np.asarray(system.derivative(t, state), dtype=float)
        if derivative.shape != initial_state.shape:
            raise ValueError(f"{system.name} derivative returned shape {derivative.shape}; expected {initial_state.shape}.")
        if not np.isfinite(derivative).all():
            raise ValueError(f"{system.name} derivative returned a nonfinite value at t={t}.")
        return derivative

    times = np.linspace(start, stop, system.n_points)
    context_grid = np.linspace(start, system.context_stop, system.context_grid_points)
    all_times = np.union1d(times, context_grid)
    solution = solve_ivp(
        checked_derivative,
        (start, stop),
        initial_state,
        t_eval=all_times,
        method="DOP853",
        rtol=1e-10,
        atol=1e-12,
    )
    if not solution.success:
        raise RuntimeError(f"Reference integration failed: {solution.message}")
    return (
        times,
        solution.y.T[np.searchsorted(all_times, times)],
        context_grid,
        solution.y.T[np.searchsorted(all_times, context_grid)],
    )


def sample_context(
    times: np.ndarray,
    truth: np.ndarray,
    n_context: int,
    noise: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not np.isfinite(noise) or noise < 0:
        raise ValueError("noise must be finite and nonnegative.")
    if not 2 <= n_context <= len(times):
        raise ValueError(f"n_context must be between 2 and {len(times)}.")

    rng = np.random.default_rng(seed)
    interior = np.sort(rng.choice(np.arange(1, len(times) - 1), n_context - 2, replace=False))
    indices = np.r_[0, interior, len(times) - 1]
    clean = truth[indices]
    observations = clean + noise * clean.std(axis=0) * rng.standard_normal(clean.shape)
    return times[indices], observations


def plot_results(
    system_name: str,
    times: np.ndarray,
    truth: np.ndarray,
    context_times: np.ndarray,
    observations: np.ndarray,
    prediction: np.ndarray,
    output: Path,
) -> None:
    dimension = truth.shape[1]
    n_columns = min(3, dimension)
    n_rows = (dimension + n_columns - 1) // n_columns
    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(4.5 * n_columns, 2.8 * n_rows),
        sharex=True,
        squeeze=False,
        constrained_layout=True,
    )
    for i, axis in enumerate(axes.flat):
        if i >= dimension:
            axis.set_visible(False)
            continue
        axis.axvspan(context_times[-1], times[-1], color="#e8f1f5", label="Held out")
        axis.scatter(context_times, observations[:, i], s=8, color="#88929d", label="Samples")
        axis.plot(times, truth[:, i], "--", lw=1.8, color="#1f3042", label="ODE reference")
        axis.plot(times, prediction[:, i], lw=1.5, color="#cf5428", label="FIM-ODE")
        axis.set_ylabel(f"x{i + 1}")
        axis.set_xlabel("Time")
    axes.flat[0].legend(loc="best")
    figure.suptitle(f"{system_name} · FIM-ODE rollout")
    figure.savefig(output, dpi=170)
    plt.close(figure)


def run_system(
    system: ODESystem,
    noise: float = 0.03,
    seed: int = 42,
    n_context: int = 128,
    output: Path | None = None,
) -> np.ndarray:
    times, truth, context_grid, context_truth = solve_reference(system)
    context_times, observations = sample_context(context_grid, context_truth, n_context, noise, seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_fim_ode_hf(device=device)
    model.eval()
    projection = StateProjection.fit(observations, model.model_config.dim_max_trajectory)
    if projection.basis is not None:
        print(
            f"Warning: applying PCA to project {observations.shape[1]} state dimensions "
            f"to {projection.output_dimension} for FIM-ODE; reconstruction is lossy."
        )
        if projection.retained_variance is None:
            print("Context variance retained by PCA: undefined (zero context variance).")
        else:
            print(
                f"Context variance retained by {projection.output_dimension} PCA components: "
                f"{projection.retained_variance:.2%}"
            )

    prediction = integrate_from_context(
        model=model,
        ctx_traj=projection.encode(observations),
        ctx_times=context_times,
        y0=projection.encode(truth[0]),
        t_eval=times,
        device=device,
    )
    prediction = projection.decode(prediction)
    if prediction.shape != truth.shape or not np.isfinite(prediction).all():
        raise RuntimeError(f"FIM-ODE returned an incomplete or nonfinite rollout, shape {prediction.shape}.")

    for label, mask in (
        ("Context interval", times <= context_times[-1]),
        ("Held out", times > context_times[-1]),
    ):
        errors = np.sqrt(np.mean((prediction[mask] - truth[mask]) ** 2, axis=0))
        print(f"{label} RMSE: " + "  ".join(f"x{i + 1}={error:.5g}" for i, error in enumerate(errors)))

    if output is None:
        filename = re.sub(r"[^A-Za-z0-9_-]+", "_", system.name).strip("_") or "system"
        output = Path(f"{filename}_prediction.png")
    plot_results(system.name, times, truth, context_times, observations, prediction, output)
    print(f"Saved {output}")
    return prediction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="TOML configuration file")
    parser.add_argument(
        "--system",
        choices=tuple(DERIVATIVES),
        default="damped_oscillator",
        help="registered ODE system to run",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=0.03,
        help="Gaussian noise SD as a fraction of each sampled channel SD",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--context-points", type=int, default=128)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        systems = load_systems(args.config)
    except (OSError, tomllib.TOMLDecodeError, ValueError) as error:
        parser.error(f"invalid configuration {args.config}: {error}")
    system = systems[args.system]
    if not np.isfinite(args.noise) or args.noise < 0:
        parser.error("--noise must be finite and nonnegative.")
    if args.seed < 0:
        parser.error("--seed must be nonnegative.")
    if not 2 <= args.context_points <= system.context_grid_points:
        parser.error(f"--context-points must be between 2 and {system.context_grid_points}.")
    run_system(system, args.noise, args.seed, args.context_points, args.output)


if __name__ == "__main__":
    with quiet_native_stderr():
        main()
