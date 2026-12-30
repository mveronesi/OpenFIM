"""Compare learned and reference vector-field Jacobians along a reference trajectory.

Examples:
    python fim_ode_sensitivity.py --system damped_oscillator
    python fim_ode_sensitivity.py --system marwan2003 --points 21
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
import torch

from fim.models.ode import load_fim_ode_hf
from fim_ode_system import DEFAULT_CONFIG, DERIVATIVES, ODESystem, StateProjection, load_systems, sample_context, solve_reference
from ode_tutorial_helper import make_fim_vf_fn, quiet_native_stderr


def sensitivity_states(system: ODESystem, times: np.ndarray) -> np.ndarray:
    """Solve at the requested times rather than interpolating a coarser output grid."""
    solution = solve_ivp(
        system.derivative, system.time_span, np.asarray(system.initial_state, dtype=float),
        t_eval=times, method="DOP853", rtol=1e-10, atol=1e-12,
    )
    if not solution.success or solution.y.shape != (len(system.initial_state), len(times)):
        raise RuntimeError(f"Sensitivity trajectory integration failed: {solution.message}")
    if not np.isfinite(solution.y).all():
        raise RuntimeError("Sensitivity trajectory contains nonfinite values.")
    return solution.y.T


def reference_jacobians(derivative, times: np.ndarray, states: np.ndarray) -> np.ndarray:
    """Central differences in original state units, allowing time-dependent references."""
    dimension = states.shape[1]
    jacobians = np.empty((len(times), dimension, dimension))
    for k, (time, state) in enumerate(zip(times, states)):
        for j in range(dimension):
            step = np.cbrt(np.finfo(float).eps) * max(1.0, abs(state[j]))
            offset = np.zeros(dimension)
            offset[j] = step
            jacobians[k, :, j] = (derivative(time, state + offset) - derivative(time, state - offset)) / (2 * step)
    if not np.isfinite(jacobians).all():
        raise ValueError("Reference Jacobian contains nonfinite values.")
    return jacobians


def learned_jacobians(vf, projection: StateProjection, states: np.ndarray, relative_step: float) -> np.ndarray:
    """Differentiate the encoded field and transform its Jacobian back to original units."""
    if not np.isfinite(relative_step) or relative_step <= 0:
        raise ValueError("relative_step must be finite and positive.")
    encoded = projection.encode(states)
    n_points, dimension = encoded.shape
    steps = relative_step * np.maximum(1.0, np.abs(encoded))
    offsets = np.eye(dimension)[None, :, :] * steps[:, :, None]
    plus = encoded[:, None, :] + offsets
    minus = encoded[:, None, :] - offsets
    locations = np.concatenate((plus.reshape(-1, dimension), minus.reshape(-1, dimension)))
    values = np.asarray(vf(locations))
    if values.shape != locations.shape or not np.isfinite(values).all():
        raise RuntimeError(f"FIM-ODE returned invalid vector-field values, shape {values.shape}.")
    positive, negative = np.split(values, 2)
    differences = (positive - negative).reshape(n_points, dimension, dimension)
    latent_jacobians = (differences / (2 * steps[:, :, None])).transpose(0, 2, 1)

    if projection.basis is None:
        return latent_jacobians
    encode_matrix = projection.basis / projection.scale[None, :]
    decode_matrix = projection.scale[:, None] * projection.basis.T
    decode_matrix[projection.constant, :] = 0.0
    return np.einsum("ia,nab,bj->nij", decode_matrix, latent_jacobians, encode_matrix)


def plot_jacobians(
    system_name: str,
    times: np.ndarray,
    reference: np.ndarray,
    learned: np.ndarray,
    context_stop: float,
    output: Path,
    *,
    entry_label: str = "df{i}/dx{j}",
    description: str = "vector-field sensitivities",
) -> None:
    dimension = reference.shape[1]
    figure, axes = plt.subplots(
        dimension, dimension, figsize=(3 * dimension, 2.2 * dimension), squeeze=False, sharex=True, constrained_layout=True
    )
    for i in range(dimension):
        for j in range(dimension):
            axis = axes[i, j]
            axis.axvspan(context_stop, times[-1], color="#e8f1f5")
            axis.axhline(0, color="0.75", linewidth=0.6)
            axis.plot(times, reference[:, i, j], "--", color="#1f3042", linewidth=1.5, label="Reference")
            axis.plot(times, learned[:, i, j], color="#cf5428", linewidth=1.2, label="FIM-ODE")
            axis.set_title(entry_label.format(i=i + 1, j=j + 1))
            if j == 0:
                axis.set_ylabel(f"f{i + 1}")
            if i == dimension - 1:
                axis.set_xlabel("Time")
    axes[0, 0].legend(loc="best", fontsize="small")
    figure.suptitle(f"{system_name}: {description} along the reference trajectory (shaded: held out)")
    figure.savefig(output, dpi=120)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=tuple(DERIVATIVES), default="damped_oscillator")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--noise", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--context-points", type=int, default=128)
    parser.add_argument("--points", type=int, default=21, help="number of equally spaced sensitivity times")
    parser.add_argument("--step", type=float, default=1e-3, help="relative central-difference step in model coordinates")
    parser.add_argument("--output", type=Path, help="plot path (default: <system>_sensitivity.png)")
    args = parser.parse_args()
    if args.points < 2:
        parser.error("--points must be at least 2.")
    if not np.isfinite(args.step) or args.step <= 0:
        parser.error("--step must be finite and positive.")
    if not np.isfinite(args.noise) or args.noise < 0:
        parser.error("--noise must be finite and nonnegative.")
    if args.seed < 0:
        parser.error("--seed must be nonnegative.")
    system = load_systems(args.config)[args.system]
    if not 2 <= args.context_points <= system.context_grid_points:
        parser.error(f"--context-points must be between 2 and {system.context_grid_points}.")
    output = args.output or Path(f"{system.name}_sensitivity.png")
    data_output = output.with_suffix(".npz")
    if output == data_output:
        parser.error("--output must not have a .npz extension.")

    times, _, context_grid, context_truth = solve_reference(system)
    context_times, observations = sample_context(context_grid, context_truth, args.context_points, args.noise, args.seed)
    sensitivity_times = np.linspace(times[0], times[-1], args.points)
    states = sensitivity_states(system, sensitivity_times)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_fim_ode_hf(device=device)
    model.eval()
    projection = StateProjection.fit(observations, model.model_config.dim_max_trajectory)
    if projection.basis is not None:
        retained = "undefined" if projection.retained_variance is None else f"{projection.retained_variance:.2%}"
        print(
            f"PCA projects {states.shape[1]} variables to {projection.output_dimension} dimensions "
            f"(context variance retained: {retained})."
        )
        print("Learned sensitivities describe the projected/reconstructed field, not independently learned original-variable effects.")
    vf = make_fim_vf_fn(
        model, projection.encode(observations)[None, :, :], context_times[None, :, None], device=device
    )
    reference = reference_jacobians(system.derivative, sensitivity_times, states)
    learned = learned_jacobians(vf, projection, states, args.step)

    plot_jacobians(system.name, sensitivity_times, reference, learned, context_times[-1], output)
    np.savez(data_output, times=sensitivity_times, states=states, reference=reference, learned=learned, context_stop=context_times[-1])
    print(f"Saved {output} and {data_output}; arrays are indexed [time, output variable, input variable].")
    print("Both fields are evaluated at reference states; the FIM-ODE field is autonomous.")


if __name__ == "__main__":
    with quiet_native_stderr():
        main()
