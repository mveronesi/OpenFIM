"""Run from an OpenFIM checkout with its Python environment active.

    python /path/to/damped_oscillator.py
    python /path/to/damped_oscillator.py --noise 0

Writes damped_oscillator_prediction.png to the working directory.
"""
import argparse
import matplotlib.pyplot as plt
import numpy as np
import torch
from fim.models.ode import load_fim_ode_hf
from ode_tutorial_helper import integrate_from_context, quiet_native_stderr

def exact(t):
    """State [x, v] for x'' + 0.24 x' + 4 x = 0, x(0)=1, v(0)=0."""
    gamma, omega = 0.12, 2.0
    wd = np.sqrt(omega**2 - gamma**2)
    envelope = np.exp(-gamma * t)
    x = envelope * (np.cos(wd * t) + gamma / wd * np.sin(wd * t))
    v = -envelope * omega**2 / wd * np.sin(wd * t)
    return np.column_stack((x, v))


def sample(noise):
    rng = np.random.default_rng(42)
    grid = np.linspace(0, 8, 513)
    times = grid[np.r_[0, np.sort(rng.choice(np.arange(1, 512), 126, replace=False)), 512]]
    clean = exact(times)
    return times, clean + noise * clean.std(axis=0) * rng.standard_normal(clean.shape)


def plot(t, truth, times, observations, prediction=None):
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, constrained_layout=True)
    for i, (ax, label) in enumerate(zip(axes, ['Position', 'Velocity'])):
        ax.axvspan(times[-1], t[-1], color='#e8f1f5', label='Held out')
        ax.scatter(times, observations[:, i], s=10, color='#88929d', label='Samples')
        ax.plot(t, truth[:, i], '--', lw=2, color='#1f3042', label='Exact')
        if prediction is not None:
            ax.plot(t, prediction[:, i], lw=1.6, color='#cf5428', label='FIM-ODE')
        ax.set_ylabel(label)
    axes[0].legend(ncol=4, loc='upper right')
    axes[1].set_xlabel('Time (s)')
    fig.suptitle('Damped oscillator' + (' · FIM-ODE rollout' if prediction is not None else ' · sampled input and exact solution'))
    return fig


def main(args: argparse.Namespace):
    if not np.isfinite(args.noise) or args.noise < 0:
        parser.error('--noise must be finite and nonnegative')
    # extract 128 time points randomly from the full grid. Then compute 
    # the noisy observations at those times (exact solution plus noise)
    times, obs = sample(args.noise)
    print(times.shape) # (128,)
    print(obs.shape)   # (128, 2)
    # define the full time grid and compute the exact solution at those times
    t = np.linspace(0, 12, 601)
    truth = exact(t)
    print(t.shape)      # (601, )
    print(truth.shape)  # (601, 2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_fim_ode_hf(device=device)
    model.eval()
    # obs[None] adds a batch dimension, making it (1, 128, 2) instead of (128, 2)
    pred = integrate_from_context(
            model=model, 
            ctx_traj=obs,
            ctx_times=times,
            y0=truth[0], # initial points
            t_eval=t,
            device=device
            )
    print(pred.shape) # (601, 2)
    if pred.shape != truth.shape or not np.isfinite(pred).all():
        raise RuntimeError(f'Incomplete or nonfinite FIM-ODE rollout, shape {pred.shape}')
    for label, mask in [('Context interval', t <= times[-1]), ('Held out', t > times[-1])]:
        rmse = np.sqrt(np.mean((pred[mask] - truth[mask])**2, axis=0))
        print(f'{label} RMSE    position {rmse[0]:.5g}    velocity {rmse[1]:.5g}')
    plot(t, truth, times, obs, pred).savefig('damped_oscillator_prediction.png', dpi=180)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--noise', type=float, default=0.03, help='Gaussian noise SD as a fraction of each sampled channel SD')
    args = parser.parse_args()
    with quiet_native_stderr():
        main(args)
