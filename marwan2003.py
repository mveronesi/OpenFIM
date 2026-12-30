"""Run with 'uv run python marwan2003.py' from the OpenFIM repository root."""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
import torch
from fim.models.ode import load_fim_ode_hf
from ode_tutorial_helper import integrate_from_context, quiet_native_stderr

# k1 = 1.0 is part of the supplied parameter set but absent from the equations.
K2, K3, K4, K5, K6, K7 = 0.5, 1.0, 0.5, 0.8, 0.2, 1.0
K8, K9, K10, K11, K12, K13, K14 = 0.5, 30.0, 50.0, 1.0, 1.0, 0.5, 1.0
DEFAULT_X0 = (1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0)


def rhs(t, state):
    x1, x2, x3, x4, x5, x6, x7, x8, _, _, x11, _ = state
    exchange = K2*x1 - K3*x2
    binding = K4*x3*x2 - K5*x4
    transfer = K6*x5*x4
    activation = K7*x6*x7
    decay = K8*x7*K14
    loss = K13*x2
    return [-exchange, exchange-loss, -binding, binding, -transfer,
            transfer-activation, -decay, activation+K9/(1+x11**3)-K11*x8,
            0.0, decay, K10/(1+x8**3)-K12*x11, loss]


def experiment(x0, noise, seed):
    t = np.linspace(0, 12, 1201)
    sol = solve_ivp(rhs, (t[0], t[-1]), x0, t_eval=t, method='DOP853',
                    rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    truth = sol.y.T
    rng = np.random.default_rng(seed)
    ids = np.r_[0, np.sort(rng.choice(np.arange(1, 800), 126, replace=False)), 800]
    clean = truth[ids]
    obs = clean + noise * clean.std(axis=0) * rng.standard_normal(clean.shape)
    return t, truth, t[ids], obs


def project(obs):
    # Standardize so the high-amplitude x11 does not dominate the fit.
    center = obs.mean(axis=0)
    scale = obs.std(axis=0)
    constant = np.ptp(obs, axis=0) == 0
    center[constant] = obs[0, constant]
    scale[constant] = 1
    standardized = (obs-center)/scale
    _, singular, axes = np.linalg.svd(standardized, full_matrices=False)
    if np.linalg.matrix_rank(standardized) < 3:
        raise ValueError('This initial state gives fewer than three independent context directions.')
    basis = axes[:3]
    print(f'Context variance retained by PCA: {sum(singular[:3]**2)/sum(singular**2):.2%}')

    def encode(state):
        return ((state-center)/scale) @ basis.T

    def decode(scores):
        states = (scores @ basis)*scale + center
        states[..., constant] = center[constant]
        return states

    return encode, decode


def rollout(obs, context_t, initial, t):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_fim_ode_hf(device=device)
    model.eval()
    pred = integrate_from_context(model, obs[None], context_t, initial, t, device)
    if pred.shape != (len(t), 3) or not np.isfinite(pred).all():
        raise RuntimeError('FIM-ODE returned an incomplete or nonfinite rollout.')
    return pred


def plot(t, truth, context_t, obs, projected, prediction):
    fig, panels = plt.subplots(4, 3, figsize=(13, 10), sharex=True, constrained_layout=True)
    for i, ax in enumerate(panels.flat):
        ax.axvspan(context_t[-1], t[-1], color='#e8f1f5', label='Held out')
        ax.scatter(context_t, obs[:, i], s=6, color='0.65', label='Context')
        ax.plot(t, truth[:, i], color='black', lw=2, label='ODE reference')
        ax.plot(t, projected[:, i], ':', color='#287da1', label='PCA reconstruction of reference')
        ax.plot(t, prediction[:, i], '--', color='#d25a28', label='FIM-ODE rollout')
        ax.set_ylabel(f'$x_{{{i+1}}}$')
        if i >= 9:
            ax.set_xlabel('Time')
    handles, labels = panels.flat[0].get_legend_handles_labels()
    fig.suptitle('Regulatory hierarchy · 12-state simulation and 3-component FIM-ODE rollout')
    fig.legend(handles, labels, loc='outside lower center', ncol=5)
    fig.savefig('marwan2003_prediction.png', dpi=160)
    plt.close(fig)


def main(args: argparse.Namespace):
    if not np.all(np.isfinite([*args.x0, args.noise])) or min(*args.x0, args.noise, args.seed) < 0:
        parser.error('Use nonnegative finite initial states, noise and seed.')
    t, truth, times, obs = experiment(args.x0, args.noise, args.seed)
    # full time grid and corresponding truth values
    print(t.shape) # (1201, )
    # real trajectory corresponding to the full time grid
    print(truth.shape)  # (1201, 12)
    # context times and corresponding observations (time points drawn randomly from the full grid)
    print(times.shape) # (128, )
    print(obs.shape)   # (128, 12)
    encode, decode = project(obs)
    # PCA encoded representation of the context observations (in 3 dimensions)
    print(encode(obs).shape)  # (128, 3)
    # FIM-ODE prediction in the encoded space, then decoded back to the original space
    prediction = rollout(encode(obs), times, encode(truth[0]), t) # standard inference like in damped_oscillator
    prediction = decode(prediction)
    projected = decode(encode(truth))  # PCA-only reconstruction of the full trajectory
    print('RMSE in original units')
    for label, mask in [('Context', t <= times[-1]), ('Held out', t > times[-1])]:
        print(f'{label:10s}   FIM-ODE    PCA only')
        errors = [np.sqrt(np.mean((a[mask]-truth[mask])**2, axis=0)) for a in (prediction, projected)]
        for i, (model_err, pca_err) in enumerate(zip(*errors), 1):
            print(f'x{i:<9d} {model_err:10.4g} {pca_err:10.4g}')
    plot(t, truth, times, obs, projected, prediction)
    print('Saved marwan2003_prediction.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--x0', type=float, nargs=12, default=DEFAULT_X0, 
                        help='12 nonnegative initial concentrations in equation order')
    parser.add_argument('--noise', type=float, default=0.03,
                        help='Gaussian noise SD as a fraction of each sampled channel SD')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    with quiet_native_stderr():
        main(args)
