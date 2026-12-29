# Signed vector-field sensitivity on ODEBench

This experiment asks whether FIM-ODE learns the sign and magnitude of each local interaction. It conditions the released model once per system, integrates it from clean initial conditions, and evaluates the learned field and the closed-form equation at **the same predicted states**. Time selects a point on a trajectory. Differentiation is with respect to the current state, holding the context and weights fixed.

## Run from the OpenFIM root

The archive paths start at the repository root. Extract it there. Use your installed OpenFIM environment, or run the upstream setup once with `uv sync --python 3.12`.

```bash
uv run python scripts/ode/sensitivity/run.py --systems 24 --times 0 1 2 --check-adapter
uv run python scripts/ode/sensitivity/run.py --systems 24 26 28 42 62 --times 0 0.5 1 2 4 6 8 10
```

The first command is a small checkpoint smoke run. The second runs the full comparison. The script loads the repository's ODEBench JSON and uses the official checkpoint loader. For offline use, pass `--checkpoint /path/to/best-model` (the directory with `model.safetensors` and `config.json`) and, if needed, `--data /path/to/strogatz_extended.json`. In an activated environment, `python` can replace `uv run python`.

| Default ID | System | Interaction pattern to look for |
|---|---|---|
| 24 | Linear harmonic oscillator | Constant reference Jacobian. Every path-mean reference entry equals its endpoint value. |
| 26 | Lotka–Volterra competition | Quadratic. Both cross-effects are negative at positive populations and vary in strength. |
| 28 | Frictionless pendulum | Trigonometric. The sign of the angle-to-acceleration sensitivity changes with angle. |
| 42 | Reduced CDIMA oscillator | Rational. Denominators make response strengths depend on the sampled state. |
| 62 | Binocular rivalry with adaptation | Four original variables with sigmoid coupling. The base checkpoint uses up to three PCs. |

Other IDs in the official JSON work through the same equation parser. For example, `--systems 56` selects the 3D Lorenz system with chaotic parameters.

## What to read first

Each invocation prints a new run directory under `results/ode/sensitivity/`. Open an IC's PNG in its `system_<id>/` folder. Each panel shows one directed pair over physical time. The column variable is the input, the row is the affected velocity. Color distinguishes the equation and FIM-ODE. Solid lines show endpoint gradients, dashed lines show path-mean gradients.

| File | Contents |
|---|---|
| `edges.csv` | One row per IC, time, source and target. Contains all model and reference endpoint gradients, path means, raw IG attributions and signed source displacements. |
| `by_time.csv` | Per-edge sign agreement and mean absolute error across the selected ICs at each time. |
| `states.csv` | States, baselines, velocities and IG completeness residuals, split by output coordinate. |
| `system.json` | Equations, constants, ICs, reported coordinates, context anchor and any fitted PCA maps. |
| `run.json` | Arguments, seed, OpenFIM revision when available, dataset hash, checkpoint source and completion status. |

For a specific interaction, filter `edges.csv` by `source` and `target`. For example, in system 26, `source=x_1`, `target=x_0` means the effect of species 1 on the growth rate of species 0. Self-effects are also included.

To see sign recovery for that interaction over time, run this from its `system_26` output folder.

```python
import pandas as pd

scores = pd.read_csv("by_time.csv")
pair = scores.query("source == 'x_1' and target == 'x_0'")
print(pair.pivot(index="time", columns="comparison", values="active_sign_agreement"))
```

## What the two methods measure

At each predicted state $x$ the script sets $b=x+\rho(\mu_C-x)$, where $\mu_C$ is the fixed context mean and $\rho$ defaults to 0.1. All coordinates move together along the straight segment from $b$ to $x$. This segment is an attribution path in state space.

For output rate $f_i$ and input variable $x_j$, the three reported quantities are

$$
J_{ij}(x)=\frac{\partial f_i}{\partial x_j}(x),\quad
A_{ij}(b,x)=\int_0^1 J_{ij}(b+\alpha(x-b))\,d\alpha,\quad
\mathrm{IG}_{ij}=(x_j-b_j)A_{ij}.
$$

Use **gradient** for a sign at the sampled state and **path_mean** for the average signed sensitivity nearby. Raw IG measures contribution to a change in velocity. A decreasing input can give a negative contribution even for an activating relationship. The script computes the integral directly, so a coordinate with zero displacement has zero IG but can have a nonzero path-mean sensitivity.

The full Jacobian uses PyTorch autograd for FIM-ODE and symbolic differentiation for the equation. Both path means use the same Gauss–Legendre nodes and the same endpoints. The released evaluation helper detaches its output, so the adapter uses the upstream decoder and drift renormalization before detachment, with differentiable zero-padding for 1D and 2D queries.

`by_time.csv` reports four comparisons.

- `gradient_vs_local_truth` measures recovery of instantaneous interactions.
- `path_mean_vs_path_truth` measures recovery of the same path integral.
- `path_mean_vs_local_truth` measures how well the learned path average answers the instantaneous question.
- `true_path_mean_vs_local_truth` measures the discrepancy due to averaging even with a perfect field.

The default sign band is $|s|\leq 10^{-3}$. `active_sign_agreement` counts correct signs among active reference edges. `false_active_rate` counts spurious effects among reference near-zeros. A blank rate means its denominator is zero. Set `--sign-atol` in the units of the reported sensitivities. The individual values let you apply a different threshold per pair.

## Sampling and numerical checks

- The tutorial-style defaults use IC 0 as context with 3% multiplicative noise and half of its observation times. Both benchmark ICs are rolled out by default. Rows identify whether the starting condition was used for context. For held-out ICs only in these systems, pass `--context-ics 0 --eval-ics 1`.
- For $n$ user-chosen starts, pass `--initial-states starts.json`. An example for `--systems 26` is `{"26": [[0.5, 1.0], [1.5, 0.3], [2.0, 1.0]]}`. Provide original-space states even for PCA systems. This file replaces the evaluation IC list while preserving the original context.
- Without `--times`, the script evaluates nine common physical times per system. With explicit times, integration still begins at each actual initial time. `--baseline-fraction` changes the spatial path length. `--ig-nodes` changes quadrature resolution. `--query-batch` limits model memory use.
- `states.csv` reports $\sum_j \mathrm{IG}_{ij} - (f_i(x)-f_i(b))$ for each field. Large residuals relative to the velocity changes warrant checking more quadrature nodes and the path's domain. To check for cancellation, compare individual path means at 32 and 64 nodes as well.
- `--check-adapter` compares physical velocities with the official inference API and batched autograd with single-query autograd. It also writes an independent central-difference estimate and its discrepancy to `system.json`. At nonsmooth points, a finite-step estimate can cross a kink.
- Run the six checkpoint-free regression tests with `uv run python -m unittest discover -s scripts/ode/sensitivity -p test_sensitivity.py -v`.

## Systems with more than three variables

The script fits PCA only to the selected observed context frames and standardizes the retained scores. It retains up to the checkpoint dimension and the numerical rank of the context. Write $z=E(x-\mu)$ for encoding and $x^*=\mu+Dz$ for the decoded state. The saved matrices include the score scaling. You can run two distinct diagnostics on the same predicted trajectory.

| Option | Learned field | Closed-form reference | Interpretation |
|---|---|---|---|
| `--space model` (default) | $\hat g(z)$ | $E f(\mu+Dz)$ | PC-to-PC sensitivity. The reference Jacobian is $E J_f(x^*)D$. |
| `--space decoded` | $D\hat g(E(x-\mu))$ | $f(x)$ at the same decoded points | Effective original-variable sensitivity of the whole encoding and decoding pipeline. The learned Jacobian is $D J_{\hat g}(z)E$. |

To obtain both reports, run system 62 twice with the same seed and ICs, changing only `--space`. The decoded comparison includes the effects of dimensionality reduction. Directions removed by the encoder cannot influence the model, and even an exact model of the retained PCs can disagree with the full interaction network. The projected reference fixes the discarded coordinates at their reconstruction values. Identical PC scores can have different true velocities when discarded coordinates vary.

## Upstream references

The adapter targets OpenFIM commit `d4e7bd5a0f94c135908c032a748ff22630d1bf70`. [Model implementation](https://github.com/FIM4Science/OpenFIM/blob/d4e7bd5a0f94c135908c032a748ff22630d1bf70/src/fim/models/ode.py) · [ODEBench input data](https://github.com/FIM4Science/OpenFIM/blob/d4e7bd5a0f94c135908c032a748ff22630d1bf70/data/ode/odebench/strogatz_extended.json) · [Official tutorial](https://fim4science.github.io/OpenFIM/ode/ode-tutorial/) · [Integrated gradients](https://proceedings.mlr.press/v70/sundararajan17a.html)
