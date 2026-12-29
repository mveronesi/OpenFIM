"""Diagnose signed FIM-ODE sensitivities along predicted ODEBench trajectories."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from field_math import Coordinates, DecodedField, ReferenceField, sensitivities, sign_scores


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SYSTEMS = [24, 26, 28, 42, 62]


@dataclass
class InitialState:
    label: str
    x: np.ndarray
    t0: float
    end: float
    context_ic: bool


def select_data(entry, args, extra):
    """Use successful ODEBench solutions; preserve the original zero-based IC IDs."""
    group = entry["solutions"][args.const_index]
    raw = {}
    for ic, sol in enumerate(group):
        if not sol.get("success", True):
            continue
        times = np.asarray(sol["t"], dtype=float)
        states = np.asarray(sol["y"], dtype=float).T
        if (states.shape != (len(times), entry["dim"]) or len(times) < 2 or np.any(np.diff(times) <= 0)
                or not np.isfinite(states).all() or not np.isfinite(times).all()):
            raise ValueError(f"Invalid trajectory in system {entry['id']}, IC {ic}.")
        raw[ic] = times, states
    eval_ids = sorted(raw) if args.eval_ics is None else args.eval_ics
    missing = (set(args.context_ics) | set(eval_ids)) - raw.keys()
    if missing:
        raise ValueError(f"System {entry['id']} lacks successful ICs {sorted(missing)}; available: {sorted(raw)}.")

    context, context_times = [], []
    for ic in args.context_ics:
        t, x = raw[ic]
        keep = max(2, round(len(t) * args.keep_fraction))
        idx = np.linspace(0, len(t) - 1, keep, dtype=int)
        rng = np.random.default_rng([args.seed, entry["id"], args.const_index, ic])
        context.append(x[idx] * (1 + args.noise_std * rng.standard_normal(x[idx].shape)))
        context_times.append(t[idx, None])

    if extra is None:
        starts = [InitialState(f"ic_{ic}", raw[ic][1][0], raw[ic][0][0], raw[ic][0][-1], ic in args.context_ics)
                  for ic in eval_ids]
    else:
        points = np.asarray(extra.get(str(entry["id"]), []), dtype=float)
        if points.ndim != 2 or points.shape[1] != entry["dim"] or not len(points) or not np.isfinite(points).all():
            raise ValueError(f"--initial-states needs a nonempty array of {entry['dim']}D states for ID {entry['id']}.")
        t0 = max(raw[ic][0][0] for ic in args.context_ics)
        end = min(raw[ic][0][-1] for ic in args.context_ics)
        starts = [InitialState(f"custom_{k}", x, t0, end,
                               any(np.allclose(x, raw[ic][1][0], rtol=0, atol=1e-12) for ic in args.context_ics))
                  for k, x in enumerate(points)]
    return np.stack(context), np.stack(context_times), starts


def common_times(starts, requested, count):
    lo = max(ic.t0 for ic in starts)
    hi = min(ic.end for ic in starts)
    times = np.linspace(lo, hi, count) if requested is None else np.asarray(requested, dtype=float)
    if lo > hi or not np.isfinite(times).all() or np.any(np.diff(times) <= 0) or times[0] < lo or times[-1] > hi:
        raise ValueError(f"Evaluation times must be increasing and in the common interval [{lo}, {hi}].")
    return times


def rollout(field, initial, t0, times):
    if times[-1] == t0:
        return np.asarray(initial, dtype=float)[None, :]
    # The RHS is the *learned* physical-time velocity at one query, with fixed context.
    def rhs(t, state):
        velocity = field.value(state[None, :])[0]
        if not np.isfinite(velocity).all():
            raise FloatingPointError(f"Nonfinite learned velocity during rollout at t={t:.7g}.")
        return velocity

    sol = solve_ivp(rhs, (t0, times[-1]), initial, t_eval=times, method="RK45", rtol=1e-4, atol=1e-6)
    if not sol.success or sol.y.shape[1] != len(times):
        raise RuntimeError(f"Learned-field integration failed: {sol.message}")
    return sol.y.T


def diagnose_trajectory(field, reference, coords, anchor, ic, times, args):
    x = rollout(field, coords.encode(ic.x), ic.t0, times)
    baseline = x + args.baseline_fraction * (anchor - x)
    labels = coords.labels
    if args.space == "decoded" and coords.variance_fractions:
        x, baseline = coords.decode(x), coords.decode(baseline)
        field = DecodedField(field, coords)
        labels = [f"x_{j}" for j in range(x.shape[1])]
    learned = sensitivities(field, x, baseline, args.ig_nodes, args.query_batch)
    truth = sensitivities(reference, x, baseline, args.ig_nodes, args.query_batch)
    learned_residual, true_residual = learned.completeness_residual, truth.completeness_residual
    common = {"trajectory": ic.label, "context_ic": ic.context_ic}
    states, edges = [], []
    for k, t in enumerate(times):
        for i, target in enumerate(labels):
            states.append(dict(common, time=t, coordinate=target, state=x[k, i], baseline=baseline[k, i],
                               fim_velocity=learned.velocity[k, i], true_velocity=truth.velocity[k, i],
                               fim_baseline_velocity=learned.baseline_velocity[k, i],
                               true_baseline_velocity=truth.baseline_velocity[k, i],
                               fim_ig_residual=learned_residual[k, i], true_ig_residual=true_residual[k, i]))
            for j, source in enumerate(labels):
                edges.append(dict(common, time=t, target=target, source=source,
                                  displacement=x[k, j] - baseline[k, j],
                                  fim_gradient=learned.gradient[k, i, j], true_gradient=truth.gradient[k, i, j],
                                  fim_path_mean=learned.path_mean[k, i, j], true_path_mean=truth.path_mean[k, i, j],
                                  fim_ig=learned.ig[k, i, j], true_ig=truth.ig[k, i, j]))
    return states, edges


def summarize(edges, sign_atol):
    pairs = {
        "gradient_vs_local_truth": ("fim_gradient", "true_gradient"),
        "path_mean_vs_path_truth": ("fim_path_mean", "true_path_mean"),
        "path_mean_vs_local_truth": ("fim_path_mean", "true_gradient"),
        "true_path_mean_vs_local_truth": ("true_path_mean", "true_gradient"),
    }
    rows = []
    for (time, target, source), group in edges.groupby(["time", "target", "source"], sort=False):
        for label, (estimate, truth) in pairs.items():
            scores = sign_scores(group[estimate], group[truth], sign_atol)
            rows.append(dict(time=time, source=source, target=target, comparison=label, **scores))
    return pd.DataFrame(rows)


def plot_edges(edges, coords, system_id, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = len(coords.labels)
    series = [
        ("true_gradient", "Equation, local", "#222222", "-", "o"),
        ("fim_gradient", "FIM-ODE, local", "#0072B2", "-", "o"),
        ("true_path_mean", "Equation, path mean", "#222222", "--", "+"),
        ("fim_path_mean", "FIM-ODE, path mean", "#0072B2", "--", "+"),
    ]
    for trajectory, sample in edges.groupby("trajectory", sort=False):
        fig, axes = plt.subplots(d, d, figsize=(3.25*d + 1.8, 2.3*d + 1.65), squeeze=False, sharex=True)
        for i, target in enumerate(coords.labels):
            for j, source in enumerate(coords.labels):
                ax = axes[i, j]
                edge = sample[(sample.target == target) & (sample.source == source)]
                ax.axhline(0, color="0.82", lw=0.8)
                for col, label, color, style, marker in series:
                    ax.plot(edge.time, edge[col], color=color, linestyle=style, marker=marker,
                            ms=4, lw=1.5, label=label, fillstyle="none")
                ax.set_title(f"{source} → d{target}/dt", fontsize=10)
                if i == d-1:
                    ax.set_xlabel("Time")
        fig.suptitle(f"ODEBench {system_id}   |   {trajectory}   |   signed sensitivity")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
        fig.tight_layout(rect=(0.0, 0.1, 1.0, 0.94))
        fig.savefig(directory / f"{trajectory}.png", dpi=150)
        plt.close(fig)


def run_system(entry, args, model, directory, extra):
    from openfim_field import OpenFIMField

    system_id = entry["id"]
    directory.mkdir()
    context, context_times, starts = select_data(entry, args, extra)
    coords = Coordinates.from_context(context, model.model_config.dim_max_trajectory)
    z_context = coords.encode(context)
    field = OpenFIMField(model, z_context, context_times)
    constants = entry["consts"][args.const_index] if entry["consts"] else []
    reported = Coordinates.original(context.shape[-1]) if args.space == "decoded" else coords
    reference = ReferenceField(entry["eq"], constants, reported)
    times = common_times(starts, args.times, args.num_times)
    anchor = z_context.mean(axis=(0, 1))
    model_space = "standardized_PCs" if coords.variance_fractions else "original"
    reported_space = "decoded_original" if args.space == "decoded" and coords.variance_fractions else model_space
    info = {
        "system_id": system_id, "name": entry.get("eq_description"), "equation": entry["eq"],
        "constants": constants, "model_space": model_space, "reported_space": reported_space,
        "labels": reported.labels, "model_labels": coords.labels,
        "mean": coords.mean.tolist(), "encoder": coords.E.tolist(),
        "decoder": coords.D.tolist(), "retained_variance_fractions": coords.variance_fractions,
        "context_anchor": anchor.tolist(), "context_shape": list(z_context.shape), "times": times.tolist(),
        "initial_states": [{"trajectory": ic.label, "context_ic": ic.context_ic,
                            "x0_original": ic.x.tolist(), "t0": float(ic.t0)} for ic in starts],
    }
    if args.check_adapter:
        samples = z_context[0, [0, len(z_context[0]) // 2]]
        info["adapter_check"] = field.check_against_public_api(z_context, context_times, samples)
    (directory / "system.json").write_text(json.dumps(info, indent=2) + "\n")

    state_rows, edge_rows = [], []
    for ic in starts:
        print(f"  {ic.label}: {len(times)} times, {len(reported.labels)} reported coordinates", flush=True)
        states, edges = diagnose_trajectory(field, reference, coords, anchor, ic, times, args)
        state_rows.extend(states)
        edge_rows.extend(edges)
    states, edges = pd.DataFrame(state_rows), pd.DataFrame(edge_rows)
    states.to_csv(directory / "states.csv", index=False)
    edges.to_csv(directory / "edges.csv", index=False)
    summarize(edges, args.sign_atol).to_csv(directory / "by_time.csv", index=False)
    if not args.no_plots:
        plot_edges(edges, reported, system_id, directory)
    print(f"  Max |IG completeness residual|: FIM {states.fim_ig_residual.abs().max():.3g}, "
          f"equation {states.true_ig_residual.abs().max():.3g}", flush=True)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--systems", type=int, nargs="+", default=DEFAULT_SYSTEMS, help="ODEBench equation IDs")
    p.add_argument("--data", type=Path, help="ODEBench JSON (default: repository copy, then official HF dataset)")
    p.add_argument("--checkpoint", type=Path, help="local directory containing config.json and model.safetensors")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, or a supported Torch device")
    p.add_argument("--context-ics", type=int, nargs="+", default=[0], help="zero-based ODEBench context IC indices")
    eval_group = p.add_mutually_exclusive_group()
    eval_group.add_argument("--eval-ics", type=int, nargs="+", help="roll out only these zero-based ICs (default: all)")
    eval_group.add_argument("--initial-states", type=Path, help='JSON mapping system IDs to lists of original-space ICs')
    p.add_argument("--const-index", type=int, default=0, help="ODEBench parameter-set index")
    p.add_argument("--noise-std", type=float, default=0.03, help="multiplicative context-noise standard deviation")
    p.add_argument("--keep-fraction", type=float, default=0.5, help="uniformly spaced fraction of observations kept")
    p.add_argument("--seed", type=int, default=0, help="context noise seed")
    time_group = p.add_mutually_exclusive_group()
    time_group.add_argument("--times", type=float, nargs="+", help="specific physical times, strictly increasing")
    time_group.add_argument("--num-times", type=int, default=9, help="evenly spaced times over the common interval")
    p.add_argument("--baseline-fraction", type=float, default=0.1, help="fraction of the way from state to context mean")
    p.add_argument("--space", choices=["model", "decoded"], default="model",
                   help="for PCA systems, compare PC fields or decoded original-coordinate fields")
    p.add_argument("--ig-nodes", type=int, default=32, help="Gauss–Legendre nodes per joint straight-line path")
    p.add_argument("--query-batch", type=int, default=32, help="maximum number of locations per derivative call")
    p.add_argument("--sign-atol", type=float, default=1e-3, help="absolute near-zero band in sensitivity units")
    p.add_argument("--out", type=Path, default=ROOT / "results/ode/sensitivity", help="parent for a fresh run directory")
    p.add_argument("--no-plots", action="store_true", help="write tables only")
    p.add_argument("--check-adapter", action="store_true", help="check autograd and velocity against the upstream API")
    args = p.parse_args(argv)
    if not 0 < args.keep_fraction <= 1 or not 0 <= args.baseline_fraction <= 1:
        p.error("Use 0 < --keep-fraction <= 1 and 0 <= --baseline-fraction <= 1.")
    if min(args.ig_nodes, args.num_times, args.query_batch) < 1:
        p.error("--ig-nodes, --num-times, and --query-batch must be positive.")
    if min(args.seed, args.const_index) < 0 or any(not np.isfinite(v) or v < 0 for v in (args.noise_std, args.sign_atol)):
        p.error("Seed, parameter index, noise and sign tolerance must be finite and nonnegative.")
    for ids in (args.systems, args.context_ics, args.eval_ics or []):
        if len(set(ids)) != len(ids):
            p.error("IDs within each selection must be unique.")
    return args


def locate_data(path):
    if path is not None:
        return path.resolve(strict=True)
    local = ROOT / "data/ode/odebench/strogatz_extended.json"
    if local.is_file():
        return local
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id="FIM4Science/odebench", filename="strogatz_extended.json", repo_type="dataset"))


def main():
    args = arguments()
    import torch
    from fim.models.ode import load_fim_ode_hf, load_fim_ode_local

    path = locate_data(args.data)
    content = path.read_bytes()
    dataset = {e["id"]: e for e in json.loads(content)}
    extra = json.loads(args.initial_states.read_text()) if args.initial_states else None
    if args.initial_states and not isinstance(extra, dict):
        raise ValueError("--initial-states must map each selected system ID to a list of initial states.")
    for sid in args.systems:
        if sid not in dataset or args.const_index >= len(dataset[sid]["solutions"]):
            raise ValueError(f"Missing equation ID {sid} or parameter set {args.const_index} in {path}.")

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    model = load_fim_ode_local(args.checkpoint, device=device) if args.checkpoint else load_fim_ode_hf(device=device)
    model.eval().requires_grad_(False)
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
    directory = Path(tempfile.mkdtemp(prefix=f"run-{stamp}-", dir=args.out))
    print(f"Results: {directory.resolve()}", flush=True)
    try:
        rev = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        rev = None
    run_info = {
        "arguments": vars(args), "openfim_commit": rev, "torch": torch.__version__, "device": device,
        "data": str(path), "data_sha256": hashlib.sha256(content).hexdigest(),
        "checkpoint": str(args.checkpoint or "FIM4Science/fim-ode/base_model/checkpoints/best-model"),
        "completed_systems": [], "status": "running",
    }
    manifest = directory / "run.json"
    manifest.write_text(json.dumps(run_info, default=str, indent=2) + "\n")
    try:
        for sid in args.systems:
            print(f"ODEBench {sid}: {dataset[sid].get('eq_description', '')}", flush=True)
            run_system(dataset[sid], args, model, directory / f"system_{sid}", extra)
            run_info["completed_systems"].append(sid)
        run_info["status"] = "complete"
    except BaseException as exc:
        run_info.update(status="incomplete", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest.write_text(json.dumps(run_info, default=str, indent=2) + "\n")
    print(f"Completed {len(args.systems)} systems: {directory.resolve()}")


if __name__ == "__main__":
    main()
