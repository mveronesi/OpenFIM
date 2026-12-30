# FIM
<div align="center">
  <a href="https://github.com/cvejoski/FIM/actions/workflows/ci.yml">
    <img src="https://github.com/cvejoski/FIM/actions/workflows/ci.yml/badge.svg" alt="CI">
  </a>
  <a href="https://github.com/cvejoski/FIM/blob/main/LICENSE.txt">
    <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License">
  </a>
</div>

The Foundation Inference Model (FIM) library offers a streamlined implementation of the FIM methodology, including models, training procedures, and example inference scripts. Built on PyTorch, the library simplifies the process of training and evaluating FIMs. Instead of writing models and training routines from scratch, users can define configurations in a simple .yaml file, enabling quick experimentation to tackle complex problems. A [tutorial](https://fim4science.github.io/OpenFIM/introduction/tutorials/) guides users through these features.

The library originates from the FIM series of papers ([Publications](#publications)). Pretrained models that replicate the results from these publications are available on [Hugging Face](https://huggingface.co/FIM4Science). The [FIM website](https://fim4science.github.io/OpenFIM/) demonstrates the application of these pretrained models.

## Installation

In order to set up the necessary environment using [uv](https://docs.astral.sh/uv/):

```bash
uv sync --python 3.12

source .venv/bin/activate

pre-commit install
pre-commit autoupdate
```

Check out the configuration under `.pre-commit-config.yaml`. The `-n, --no-verify` flag of `git commit` can be used to deactivate pre-commit hooks temporarily.

## Tutorial

Instructions on how to use the implemented models and configuration files are detailed on the [tutorial webpage](https://fim4science.github.io/OpenFIM/tutorials.html) and in [notebooks](notebooks)

### ODE vector-field sensitivities

Compare all entries of the FIM-ODE and reference Jacobians along equally spaced
points on the reference trajectory:

```bash
python fim_ode_sensitivity.py --system damped_oscillator
python fim_ode_sensitivity.py --system marwan2003 --points 601
```

The plot shows each `df_i/dx_j` in the original state units, including diagonal
entries; the shaded region is held out from the context. The accompanying `.npz`
contains `times`, reference `states`, `reference` and `learned` Jacobians
(indexed `[time, i, j]`), and `context_stop`. Both fields are evaluated at the
same reference states, not along separate predicted trajectories. The model
represents an autonomous field.

The Jacobians use central differences; `--step` controls the relative step in
model coordinates (default `0.001`). Repeat with different steps to check
numerical stability. For systems exceeding the model's dimension limit, the
learned Jacobian is transformed through the existing PCA projection and
reconstruction. It describes that projected field and cannot establish
independent effects in directions discarded by PCA; its model evaluation is
at the projected state, which may differ from the original reference state.
`--config`, `--noise`, `--seed`, and `--context-points` match the rollout
script's settings; `--output` changes the plot and data-file basename.
The default 21 times can miss Marwan's short early transient; use more points
when studying it.

### Integrated gradients for ODE vector fields

```bash
python fim_ode_integrated_gradients.py --system damped_oscillator
python fim_ode_integrated_gradients.py --system marwan2003
```

Each panel compares reference and model integrated gradients (IG) along the
straight path from the **mean noisy context state** to the reference state.
`IG(f_i, x_j)` is a contribution to the change in `f_i` from the baseline,
not a derivative. It depends on the baseline and becomes zero when the input
equals its baseline; its sign need not match the sign of a local derivative.
Attributions sum approximately to the field change from that baseline. The
script prints the maximum completeness residual; repeat with more
`--quadrature-points` to check numerical stability. Captum computes IG using
PyTorch gradients and Gauss-Legendre quadrature; `--step` controls only the
finite-difference Jacobian used in the intervention comparison. New reference
systems must accept batched PyTorch tensors and preserve gradients for IG.
The default 601 equally spaced times
resolve the short initial transient better than 21; use `--points` to change it.

To compare methods in common units, the script tests single-variable
interventions of ±10% of each input's context standard deviation
(`--intervention-fraction` changes this). For each output it compares the
actual reference-field change with the model's local Jacobian linearization
and with the model's one-variable IG. The latter equals the model's field
difference between intervention endpoints. Scores are RMSE divided by that
output's RMS reference response over the same interventions; lower is better
for this particular task, not necessarily for explanations in general. When
the reference response is zero, only absolute RMSE is meaningful. Zero-variance
inputs are excluded. For Marwan, interventions that would make the perturbed
state negative are excluded; counts are reported. This avoids unphysical
negative states and the repression formula's singularity at `x = -1`.
Interventions may still leave the observed data region, so results depend on
their size. Scores are reported for the full interval and separately for its
first 10%.

The `.npz` stores attribution arrays indexed `[time, output, input]`, baseline,
completeness residuals, and full/early scores. The accompanying `_scores.csv`
contains per-output/input RMSE and intervention counts for both intervals,
normalized by the corresponding output's overall RMS reference response. Blank
normalized values indicate zero reference response or an excluded input. The
single-variable intervention baseline is the trajectory state, not the
context-mean baseline used in the IG plot. PCA caveats from the Jacobian
comparison also apply.

## Publications

> **Citation:** Find the bibtex entries for all publications in [publications.bib](publications.bib).

- ["Foundation Inference Models for Markov Jump Processes"](https://openreview.net/forum?id=f4v7cmm5sC) (NeurIPS 2024), David Berghaus, Kostadin Cvejoski, Patrick Seifner, César Ojeda, Ramsés J. Sánchez
- ["Zero-shot Imputation with Foundation Inference Models for Dynamical Systems"](https://openreview.net/forum?id=NPSZ7V1CCY) (ICLR 2025), Patrick Seifner, Kostadin Cvejoski, Antonia Körner, Ramsés J. Sánchez
- ["In-Context Learning of Stochastic Differential Equations with Foundation Inference Models"](https://openreview.net/forum?id=ceCJPoZOKJ) (NeurIPS 2025), Patrick Seifner, Kostadin Cvejoski, David Berghaus, César Ojeda, Ramsés J. Sánchez
- ["In-Context Learning of Temporal Point Processes with Foundation Inference Models"](https://openreview.net/forum?id=h9HwUAODFP) (ICLR 2026), David Berghaus, Patrick Seifner, Kostadin Cvejoski, César Ojeda, Ramsés J. Sánchez
- ["Foundation Inference Models for Ordinary Differential Equations"](https://arxiv.org/abs/2602.08733) (ICML 2026), Maximilian Mauel, Johannes R. Hübers, David Berghaus, Patrick Seifner, Ramsés J. Sánchez
