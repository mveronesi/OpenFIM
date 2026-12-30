"""Compare integrated-gradient attributions of FIM-ODE and a reference ODE.

Examples:
    python fim_ode_integrated_gradients.py --system damped_oscillator
    python fim_ode_integrated_gradients.py --system marwan2003 --points 601
"""

import argparse
import csv
from pathlib import Path
from typing import Callable, cast

import numpy as np
import torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients

from fim.models.ode import load_fim_ode_hf
from fim_ode_jacobian import learned_jacobians, plot_jacobians, sensitivity_states
from fim_ode_system import DEFAULT_CONFIG, DERIVATIVES, StateProjection, load_systems, sample_context, solve_reference
from ode_tutorial_helper import make_fim_vf_fn, quiet_native_stderr


def integrated_gradients(field, times, states, baseline, steps, *, device="cpu", dtype=torch.float64):
    """Use Captum to attribute each field component to every input variable."""
    if steps < 2:
        raise ValueError("steps must be at least 2.")
    inputs = torch.as_tensor(states, dtype=dtype, device=device)
    baseline_tensor = torch.as_tensor(baseline, dtype=dtype, device=device).unsqueeze(0)
    time_tensor = torch.as_tensor(times, dtype=dtype, device=device)
    explainer = IntegratedGradients(field)
    attribution = np.empty((len(states), states.shape[1], states.shape[1]))
    for i in range(states.shape[1]):
        for start in range(0, len(states), 32):
            stop = min(start + 32, len(states))
            values = explainer.attribute(
                inputs[start:stop],
                baselines=baseline_tensor,
                target=i,
                additional_forward_args=(time_tensor[start:stop],),
                n_steps=steps,
                method="gausslegendre",
                internal_batch_size=256,
            )
            attribution[start:stop, i, :] = values.detach().cpu().numpy()
    if not np.isfinite(attribution).all():
        raise RuntimeError("Integrated gradients contain nonfinite values.")
    return attribution


def make_differentiable_field(model, projection, observations, context_times, device):
    """Encode the context once and expose the original-coordinate field to autograd."""
    traj = torch.as_tensor(projection.encode(observations), dtype=torch.float32, device=device)[None, None]
    times = torch.as_tensor(context_times, dtype=torch.float32, device=device)[None, None, :, None]
    mask = torch.ones_like(times, dtype=torch.bool)
    with torch.no_grad():
        wrapped, feature_mask, concept = model.trajectory_encoding(traj, times, mask)
    center = torch.as_tensor(projection.center, dtype=torch.float64, device=device)
    scale = torch.as_tensor(projection.scale, dtype=torch.float64, device=device)
    basis = None if projection.basis is None else torch.as_tensor(projection.basis, dtype=torch.float64, device=device)
    nonconstant = torch.as_tensor(~projection.constant, dtype=torch.float64, device=device)

    def field(states, _times):
        encoded = states if basis is None else ((states - center) / scale) @ basis.T
        padded = F.pad(encoded.to(torch.float32), (0, model.model_config.dim_max_trajectory - encoded.shape[-1]))
        locations = model.spatial_norm.normalization_map(padded[None], concept._states_norm_stats)
        output = model.function_decoding(locations, feature_mask, wrapped, concept)
        output.predictions.renormalize()
        drift = output.predictions.drift[0, :, :encoded.shape[-1]]
        return drift if basis is None else ((drift.to(states.dtype) @ basis) * scale) * nonconstant

    return field


def projected_field(vf, projection, states):
    """Evaluate the projected/reconstructed field, without adding the state mean."""
    encoded = projection.encode(states)
    values = np.asarray(vf(encoded))
    if values.shape != encoded.shape or not np.isfinite(values).all():
        raise RuntimeError(f"FIM-ODE returned invalid vector-field values, shape {values.shape}.")
    if projection.basis is None:
        return values
    decoded = (values @ projection.basis) * projection.scale
    decoded[:, projection.constant] = 0.0
    return decoded


def reference_field(derivative, times, states):
    values = np.asarray([derivative(t, x) for t, x in zip(times, states)], dtype=float)
    if values.shape != states.shape or not np.isfinite(values).all():
        raise RuntimeError(f"Reference field returned invalid values, shape {values.shape}.")
    return values


def intervention_errors(reference, learned, times, states, steps, learned_jacobian, *, nonnegative=False):
    """Score one-variable changes; IG on such a path equals the field difference."""
    active = steps > 0
    if not np.any(active):
        raise ValueError("Cannot score interventions: all context variables have zero variance.")
    dimension = states.shape[1]
    signs = np.array([-1.0, 1.0])
    offsets = np.eye(dimension)[None, :, None, :] * steps[None, :, None, None] * signs[None, None, :, None]
    interventions = states[:, None, None, :] + offsets
    valid = np.broadcast_to(active[None, :, None], (len(times), dimension, len(signs))).copy()
    if nonnegative:
        valid &= states[:, :, None] + steps[None, :, None] * signs[None, None, :] >= 0
    valid_counts = valid.sum(axis=(0, 2))
    if np.any(valid_counts[active] == 0):
        raise ValueError("An active input has no valid interventions in the scoring interval.")
    valid_times = np.broadcast_to(times[:, None, None], valid.shape)[valid]

    def changes(field):
        perturbed = np.full((len(times), dimension, len(signs), dimension), np.nan)
        perturbed[valid] = field(valid_times, interventions[valid])
        original = field(times, states)
        return (perturbed - original[:, None, None, :]).transpose(0, 3, 1, 2)

    target = changes(reference)[:, :, active, :]
    ig_prediction = changes(learned)[:, :, active, :]
    jacobian_prediction = (
        learned_jacobian[:, :, active, None] * steps[None, None, active, None] * signs[None, None, None, :]
    )
    jacobian_error = jacobian_prediction - target
    ig_error = ig_prediction - target
    reference_scale = np.sqrt(np.nanmean(target**2, axis=(0, 2, 3)))
    jacobian_rmse = np.sqrt(np.nanmean(jacobian_error**2, axis=(0, 2, 3)))
    ig_rmse = np.sqrt(np.nanmean(ig_error**2, axis=(0, 2, 3)))
    jacobian_pair_rmse = np.full((dimension, dimension), np.nan)
    ig_pair_rmse = np.full((dimension, dimension), np.nan)
    jacobian_pair_rmse[:, active] = np.sqrt(np.nanmean(jacobian_error**2, axis=(0, 3)))
    ig_pair_rmse[:, active] = np.sqrt(np.nanmean(ig_error**2, axis=(0, 3)))
    return active, reference_scale, jacobian_rmse, ig_rmse, jacobian_pair_rmse, ig_pair_rmse, valid_counts


def write_pair_scores(path, periods):
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["period", "output", "input", "active", "valid_interventions", "reference_response_rms", "jacobian_rmse", "ig_rmse",
                         "jacobian_normalized_rmse", "ig_normalized_rmse"])
        for period, (active, scale, _, _, jacobian_rmse, ig_rmse, counts) in periods:
            for i in range(len(scale)):
                for j in range(len(active)):
                    jac = jacobian_rmse[i, j]
                    ig = ig_rmse[i, j]
                    writer.writerow([
                        period, f"f{i + 1}", f"x{j + 1}", bool(active[j]), counts[j], scale[i],
                        jac if active[j] else "", ig if active[j] else "",
                        jac / scale[i] if active[j] and scale[i] > 0 else "",
                        ig / scale[i] if active[j] and scale[i] > 0 else "",
                    ])


def print_scores(period, errors):
    active, scale, jac_rmse, ig_rmse, _, _, counts = errors
    print(f"{period}: {np.count_nonzero(~active)} constant inputs excluded; "
          f"valid intervention counts per input: {counts.tolist()}.")
    for i, (denominator, jac_error, ig_error) in enumerate(zip(scale, jac_rmse, ig_rmse)):
        if denominator > 0:
            print(f"  f{i + 1}: normalized Jacobian={jac_error / denominator:.5g}, IG={ig_error / denominator:.5g}")
        else:
            print(f"  f{i + 1}: reference response is zero; absolute Jacobian RMSE={jac_error:.5g}, IG RMSE={ig_error:.5g}")


def report_completeness(label, attributions, field, times, states, baseline):
    baseline_states = np.broadcast_to(baseline, states.shape)
    changes = field(times, states) - field(times, baseline_states)
    residual = attributions.sum(axis=2) - changes
    maximum = float(np.max(np.abs(residual)))
    scale = float(np.max(np.abs(changes)))
    print(f"{label} IG completeness: max absolute residual={maximum:.6g}, max field change={scale:.6g}")
    return residual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=tuple(DERIVATIVES), default="damped_oscillator")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--noise", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--context-points", type=int, default=128)
    parser.add_argument("--points", type=int, default=601, help="number of equally spaced trajectory times")
    parser.add_argument("--quadrature-points", type=int, default=64, help="Gauss-Legendre points along each IG path")
    parser.add_argument("--step", type=float, default=1e-3, help="relative finite-difference step in model coordinates")
    parser.add_argument("--intervention-fraction", type=float, default=0.1, help="intervention size in context standard deviations")
    parser.add_argument("--output", type=Path, help="plot path (default: <system>_integrated_gradients.png)")
    args = parser.parse_args()
    if args.points < 2 or args.quadrature_points < 2:
        parser.error("--points and --quadrature-points must be at least 2.")
    if not np.isfinite(args.step) or args.step <= 0:
        parser.error("--step must be finite and positive.")
    if not np.isfinite(args.intervention_fraction) or args.intervention_fraction <= 0:
        parser.error("--intervention-fraction must be finite and positive.")
    if not np.isfinite(args.noise) or args.noise < 0 or args.seed < 0:
        parser.error("--noise must be finite and nonnegative; --seed must be nonnegative.")
    system = load_systems(args.config)[args.system]
    if not 2 <= args.context_points <= system.context_grid_points:
        parser.error(f"--context-points must be between 2 and {system.context_grid_points}.")
    output = args.output or Path(f"{system.name}_integrated_gradients.png")
    data_output = output.with_suffix(".npz")
    scores_output = output.with_name(output.stem + "_scores.csv")
    if output == data_output:
        parser.error("--output must not have a .npz extension.")

    times, _, context_grid, context_truth = solve_reference(system)
    context_times, observations = sample_context(context_grid, context_truth, args.context_points, args.noise, args.seed)
    sensitivity_times = np.linspace(times[0], times[-1], args.points)
    states = sensitivity_states(system, sensitivity_times)
    baseline = observations.mean(axis=0)
    intervention_steps = args.intervention_fraction * observations.std(axis=0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_fim_ode_hf(device=device)
    model.eval()
    projection = StateProjection.fit(observations, model.model_config.dim_max_trajectory)
    if projection.basis is not None:
        retained = "undefined" if projection.retained_variance is None else f"{projection.retained_variance:.2%}"
        print(f"PCA projects {states.shape[1]} variables to {projection.output_dimension}; retained context variance: {retained}.")
        print("Attributions and interventions describe the projected/reconstructed field, not independent learned effects.")
    unbatched_vf = make_fim_vf_fn(model, projection.encode(observations)[None], context_times[None, :, None], device=device)

    def vf(locations):
        return np.concatenate([unbatched_vf(locations[i:i + 512]) for i in range(0, len(locations), 512)])

    def reference(t, x):
        return reference_field(system.derivative, t, x)

    def learned(_t, x):
        return projected_field(vf, projection, x)

    def learned_jacobian(_t, x):
        return learned_jacobians(vf, projection, x, args.step)

    torch_derivative = cast(Callable[[torch.Tensor, torch.Tensor], torch.Tensor], system.derivative)

    def reference_torch(x, t):
        return torch_derivative(t, x)

    learned_torch = make_differentiable_field(model, projection, observations, context_times, device)
    reference_ig = integrated_gradients(reference_torch, sensitivity_times, states, baseline, args.quadrature_points)
    learned_ig = integrated_gradients(
        learned_torch, sensitivity_times, states, baseline, args.quadrature_points, device=device,
    )
    reference_residual = report_completeness("Reference", reference_ig, reference, sensitivity_times, states, baseline)
    learned_residual = report_completeness("FIM-ODE", learned_ig, learned, sensitivity_times, states, baseline)
    jacobian_at_states = learned_jacobian(sensitivity_times, states)
    early = sensitivity_times <= times[0] + 0.1 * (times[-1] - times[0])
    nonnegative = system.name == "marwan2003"
    errors = intervention_errors(
        reference, learned, sensitivity_times, states, intervention_steps, jacobian_at_states, nonnegative=nonnegative,
    )
    early_errors = intervention_errors(
        reference, learned, sensitivity_times[early], states[early], intervention_steps, jacobian_at_states[early],
        nonnegative=nonnegative,
    )
    active, scale, jac_rmse, ig_rmse, jac_pair_rmse, ig_pair_rmse, counts = errors
    _, early_scale, early_jac_rmse, early_ig_rmse, early_jac_pair, early_ig_pair, early_counts = early_errors
    print(f"Intervention size: +/- {args.intervention_fraction:g} context standard deviations.")
    if nonnegative:
        print("Marwan interventions producing negative state values are excluded.")
    print("Per-output RMSE for reference intervention changes (Jacobian local linearization vs one-variable IG):")
    print_scores("Full interval", errors)
    print_scores("First 10% of interval", early_errors)
    print("Normalized RMSE divides by the RMS reference response for that output; lower is better for these interventions.")

    plot_jacobians(
        system.name, sensitivity_times, reference_ig, learned_ig, context_times[-1], output,
        entry_label="IG(f{i}, x{j})", description="integrated-gradient attributions",
    )
    np.savez(
        data_output, times=sensitivity_times, states=states, baseline=baseline, reference=reference_ig, learned=learned_ig,
        reference_completeness_residual=reference_residual, learned_completeness_residual=learned_residual,
        context_stop=context_times[-1], intervention_steps=intervention_steps, active_inputs=active,
        reference_response_rms=scale, jacobian_rmse=jac_rmse, ig_rmse=ig_rmse,
        jacobian_pair_rmse=jac_pair_rmse, ig_pair_rmse=ig_pair_rmse,
        valid_intervention_counts=counts, early_stop=times[0] + 0.1 * (times[-1] - times[0]),
        early_reference_response_rms=early_scale, early_jacobian_rmse=early_jac_rmse, early_ig_rmse=early_ig_rmse,
        early_jacobian_pair_rmse=early_jac_pair, early_ig_pair_rmse=early_ig_pair, early_valid_intervention_counts=early_counts,
        quadrature_points=args.quadrature_points, finite_difference_step=args.step, intervention_fraction=args.intervention_fraction,
        nonnegative_interventions=nonnegative, context_times=context_times, context_observations=observations,
        noise=args.noise, seed=args.seed,
    )
    write_pair_scores(scores_output, [("full", errors), ("early", early_errors)])
    print(f"Saved {output}, {data_output}, and {scores_output}; attribution arrays are indexed [time, output, input].")


if __name__ == "__main__":
    with quiet_native_stderr():
        main()
