"""Trajectory prediction for the three 2D OpenFIM tutorial systems."""
import argparse
from functools import lru_cache, partial
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

SYSTEMS = {'competition': 26, 'cdima': 42, 'pendulum': 28}


@lru_cache(maxsize=1)
def benchmark():
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo_id='FIM4Science/odebench', repo_type='dataset',
                           filename='strogatz_extended.json')
    with open(path) as stream:
        return {entry['id']: entry for entry in json.load(stream)}


def field(name, c, state):
    x, y = state
    if name == 'competition':
        return np.array([x*(c[0]-x-c[1]*y), y*(c[2]-x-y)])
    if name == 'cdima':
        rate = x*y/(1+x*x)
        return np.array([c[0]-x-c[1]*rate, c[2]*(x-rate)])
    if name == 'pendulum':
        return np.array([y, -c[0]*np.sin(x)])
    raise ValueError(f'Unknown system: {name}')


def jacobian(name, c, state):
    x, y = state
    if name == 'competition':
        return np.array([[c[0]-2*x-c[1]*y, -c[1]*x], [-y, c[2]-x-2*y]])
    if name == 'cdima':
        dx = y*(1-x*x)/(1+x*x)**2
        dy = x/(1+x*x)
        return np.array([[-1-c[1]*dx, -c[1]*dy], [c[2]*(1-dx), -c[2]*dy]])
    if name == 'pendulum':
        return np.array([[0, 1], [-c[0]*np.cos(x), 0]])
    raise ValueError(f'Unknown system: {name}')


def simulate(drift, initial, times, rtol, atol):
    sol = solve_ivp(lambda t, y: drift(y), (times[0], times[-1]), initial,
                    t_eval=times, rtol=rtol, atol=atol)
    if not sol.success or not np.isfinite(sol.y).all():
        raise RuntimeError(f'Trajectory integration failed: {sol.message}')
    return sol.y.T


def experiment(name, noise, seed):
    entry = benchmark()[SYSTEMS[name]]
    constants = entry['consts'][0]
    traj = next(s for s in entry['solutions'][0] if s.get('success', True))
    initial = np.asarray(traj['y'], dtype=float)[:, 0]
    times = np.linspace(0, 12, 1201)
    actual = simulate(partial(field, name, constants), initial, times, 1e-10, 1e-12)
    rng = np.random.default_rng(seed)
    ids = np.r_[0, np.sort(rng.choice(np.arange(1, 800), 126, replace=False)), 800]
    clean = actual[ids]
    obs = clean + noise*clean.std(axis=0)*rng.standard_normal(clean.shape)
    return constants, times, actual, times[ids], obs


def predict(name, noise, seed, model, device, out):
    from fim_jacobians import model_field
    constants, t, truth, ts, obs = experiment(name, noise, seed)
    pred = simulate(model_field(model, ts, obs, device), truth[0], t, 1e-4, 1e-6)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9,6), layout='constrained')
    for j, ax in enumerate(axes):
        ax.axvspan(ts[-1], t[-1], color='#e8f1f5', label='Held out')
        ax.scatter(ts, obs[:,j], s=9, color='0.65', label='Context')
        ax.plot(t, truth[:,j], color='black', label='ODE solution')
        ax.plot(t, pred[:,j], '--', color='#d25a28', label='FIM-ODE')
        ax.set_ylabel(f'x{j}')
    axes[0].legend(ncol=4)
    axes[1].set_xlabel('Time')
    fig.suptitle(name.capitalize())
    fig.savefig(out / f'{name}_prediction.png', dpi=160)
    plt.close(fig)
    np.savetxt(out / f'{name}_prediction.csv', np.column_stack((t,truth,pred)), delimiter=',',
               header='time,true_x0,true_x1,fim_x0,fim_x1', comments='')
    print(f'{name}: constants={constants}, initial={truth[0]}')
    for label, mask in [('Context', t <= ts[-1]), ('Held out', t > ts[-1])]:
        print(f'{label} RMSE [x0, x1]:', np.sqrt(np.mean((truth[mask]-pred[mask])**2, axis=0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--system', choices=['tutorial', *SYSTEMS], default='tutorial')
    parser.add_argument('--noise', type=float, default=.03)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=Path, default=Path('.'))
    args = parser.parse_args()
    if args.seed < 0 or not np.isfinite(args.noise) or args.noise < 0:
        parser.error('Use nonnegative seed and finite nonnegative noise.')
    import torch
    from fim.models.ode import load_fim_ode_hf
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_fim_ode_hf(device=device)
    model.eval()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in (SYSTEMS if args.system == 'tutorial' else [args.system]):
        predict(name, args.noise, args.seed, model, device, args.out)


if __name__ == '__main__':
    main()
