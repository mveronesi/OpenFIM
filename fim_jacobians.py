"""Single-coordinate interventions on the fixed-context FIM-ODE drift.
Run beside damped_oscillator.py and marwan2003.py in your OpenFIM environment.
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from functools import lru_cache


def model_field(model, times, obs, device):
    import torch

    values = torch.tensor(obs, dtype=torch.float32, device=device)[None, None]
    stamps = torch.tensor(times, dtype=torch.float32, device=device)[None, None, :, None]
    mask = torch.ones_like(stamps, dtype=torch.bool)
    dim = obs.shape[1]

    @torch.no_grad()
    def field(point):
        query = torch.tensor(point, dtype=torch.float32, device=device).reshape(1, 1, dim)
        output = model.model_forward(values, stamps, query, mask)
        return model.get_prediction_for_eval(output)[0, 0, :dim].cpu().double().numpy()

    return field


def analytic_marwan(x, m):
    j = np.zeros((12, 12))
    j[0, :2] = [-m.K2, m.K3]
    j[1, :2] = [m.K2, -m.K3-m.K13]
    j[2, 1:4] = [-m.K4*x[2], -m.K4*x[1], m.K5]
    j[3] = -j[2]
    j[4, 3:5] = [-m.K6*x[4], -m.K6*x[3]]
    j[5] = -j[4]
    j[5, 5:7] = [-m.K7*x[6], -m.K7*x[5]]
    j[6, 6] = -m.K8*m.K14
    j[7, 5:8] = [m.K7*x[6], m.K7*x[5], -m.K11]
    j[7, 10] = -3*m.K9*x[10]**2/(1+x[10]**3)**2
    j[9, 6] = m.K8*m.K14
    j[10, 7] = -3*m.K10*x[7]**2/(1+x[7]**3)**2
    j[10, 10] = -m.K12
    j[11, 1] = m.K13
    return j


def affine_matrix(transform, dim):
    # For an affine map, unit increments give its linear part exactly in real arithmetic.
    return (transform(np.eye(dim)) - transform(np.zeros(dim))).T


def setup(name, args):
    if name == 'oscillator':
        import damped_oscillator as osc
        times, obs = osc.sample(args.noise)
        x = osc.exact(np.array([args.time]))[0]
        return times, obs, x, x, np.eye(2), np.eye(2), np.array([[0, 1], [-4, -.24]]), ['x', 'v']

    if name != 'marwan':
        import tutorial_predictions as tp
        c, grid, truth, ts, obs = tp.experiment(name, args.noise, args.seed)
        x = np.array([np.interp(args.time, grid, channel) for channel in truth.T])
        return ts, obs, x, x, np.eye(2), np.eye(2), tp.jacobian(name, c, x), ['x0','x1']

    import marwan2003 as m
    grid, truth, times, obs = m.experiment(args.x0 or m.DEFAULT_X0, args.noise, args.seed)
    x = np.array([np.interp(args.time, grid, channel) for channel in truth.T])
    encode, decode = m.project(obs)
    return (times, encode(obs), x, encode(x), affine_matrix(encode, 12), affine_matrix(decode, 3),
            analytic_marwan(x, m), [f'x{i}' for i in range(1, 13)])


def diagnosis(true, learned, tol):
    if abs(true) <= tol:
        return 'both negligible' if abs(learned) <= tol else 'spurious response'
    if abs(learned) <= tol:
        return 'missed response'
    if np.sign(true) != np.sign(learned):
        return 'wrong sign'
    if abs(true - learned) <= tol:
        return 'within tolerance'
    return 'underestimated' if abs(learned) < abs(true) else 'overestimated'


def selected_edges(labels, args):
    if not args.edge:
        return [(j, i) for j in range(len(labels)) for i in range(len(labels))]
    edges = []
    for source, output in args.edge:
        if source not in labels or output not in labels:
            raise ValueError(f'Unknown edge {source} -> {output}. Available names: {labels}')
        edges.append((labels.index(source), labels.index(output)))
    return list(dict.fromkeys(edges))


def measure(name, args, model, device, integrate):
    times, obs, base, z, encoder, decoder, local, labels = setup(name, args)
    if name == 'marwan':
        import marwan2003 as m
        def true_field(x):
            return np.asarray(m.rhs(0, x))
        def true_jac(x):
            return analytic_marwan(x, m)
    elif name != 'oscillator':
        import tutorial_predictions as tp
        c = tp.benchmark()[tp.SYSTEMS[name]]['consts'][0]
        def true_field(x):
            return tp.field(name, c, x)
        def true_jac(x):
            return tp.jacobian(name, c, x)
    else:
        def true_field(x):
            return local @ x
        def true_jac(x):
            return local
    # Compute all output rates for each query, sharing evaluations across edges.
    field = model_field(model, times, obs, device)
    origin = field(z)
    true_origin = true_field(base)
    std = obs.std(axis=0)
    if np.any(std <= 0):
        raise ValueError('A model coordinate has zero context variation.')
    edges = selected_edges(labels, args)
    rows = []
    for j in sorted({source for source, _ in edges}):
        direction = encoder[:, j]
        speed = np.max(np.abs(direction) / std)
        # One step moves the most affected model coordinate by --step context SDs.
        h = args.step / speed if speed > 1e-14 else None

        @lru_cache(maxsize=256)
        def response(d):
            if d == 0 or h is None:
                return np.zeros_like(base)
            return decoder @ (field(z + d*direction) - origin)

        def slope(d):
            if h is None:
                return np.zeros_like(base)
            return (response(d+h) - response(d-h))/(2*h)

        for d in sorted(set(args.delta)):
            x = base.copy()
            x[j] += d
            if name in ('marwan','competition','cdima') and x[j] < 0:
                raise ValueError(f'{labels[j]} at t={args.time:g} would become negative with delta={d:g}')
            actual = response(d)
            truth = true_field(x) - true_origin
            fim_j = slope(d)
            ref_j = true_jac(x)[:,j]
            ig = integrate(slope, d, args.nodes) if integrate else None
            if not all(np.isfinite(v).all() for v in [actual, truth, fim_j, ref_j] + ([] if ig is None else [ig])):
                raise ValueError(f'Nonfinite response for {labels[j]} at delta={d:g}')
            for source, i in edges:
                if source != j:
                    continue
                endpoint = d*fim_j[i]
                row = dict(time=args.time, input=labels[j], output=labels[i], baseline=base[j],
                           perturbed=x[j], delta=d, equation_change=truth[i], fim_change=actual[i],
                           fim_minus_equation=actual[i]-truth[i], tolerance=args.tol,
                           diagnosis=diagnosis(truth[i], actual[i], args.tol),
                           equation_endpoint_jacobian=ref_j[i], fim_endpoint_jacobian=fim_j[i],
                           endpoint_attribution=endpoint, endpoint_minus_fim=endpoint-actual[i],
                           endpoint_minus_equation=endpoint-truth[i])
                if ig is not None:
                    row.update(fim_ig=ig[i], ig_minus_fim=ig[i]-actual[i], ig_minus_equation=ig[i]-truth[i])
                rows.append(row)
    return rows


def print_interactions(name, rows):
    columns = [('True change', 'equation_change'), ('FIM change', 'fim_change'),
               ('Endpoint × Δ', 'endpoint_attribution')]
    if 'fim_ig' in rows[0]:
        columns.append(('IG', 'fim_ig'))
    for delta in sorted({r['delta'] for r in rows}):
        print(f"\n{name}  t={rows[0]['time']:g}  Δ={delta:g}")
        print(f"{'Input → output rate':<22}" + ''.join(f'{title:>14}' for title, _ in columns)
              + '  Diagnosis')
        for r in rows:
            if r['delta'] == delta:
                edge = f"{r['input']} → d{r['output']}/dt"
                print(f'{edge:<22}' + ''.join(f'{r[key]:14.5g}' for _, key in columns)
                      + f"  {r['diagnosis']}")


def save_fidelity_scores(rows, prefix):
    by_edge = {}
    for row in rows:
        errors = by_edge.setdefault((row['input'], row['output']), [])
        if row['delta'] != 0:
            errors.append((abs(row['endpoint_minus_fim']), abs(row['ig_minus_fim']),
                           abs(row['endpoint_minus_equation']), abs(row['ig_minus_equation'])))
    if not any(by_edge.values()):
        print('Fidelity scores require at least one nonzero displacement.')
        return
    path = f'{prefix}_scores.csv'
    with open(path, 'w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['time', 'input', 'output', 'nonzero_displacements',
                         'endpoint_mae', 'ig_mae', 'endpoint_mae_minus_ig_mae',
                         'endpoint_equation_mae', 'ig_equation_mae', 'ig_advantage_vs_equation'])
        for (source, output), errors in by_edge.items():
            endpoint, ig, endpoint_eq, ig_eq = np.mean(errors, axis=0)
            writer.writerow([rows[0]['time'], source, output, len(errors), endpoint, ig, endpoint-ig,
                             endpoint_eq, ig_eq, endpoint_eq-ig_eq])
    print(f'Saved per-interaction attribution errors to {path}')


def save(rows, prefix):
    with open(f'{prefix}.csv', 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for source in dict.fromkeys(r['input'] for r in rows):
        group = [r for r in rows if r['input'] == source]
        outputs = list(dict.fromkeys(r['output'] for r in group))
        cols = min(3, len(outputs))
        nrows = (len(outputs)+cols-1)//cols
        fig, panels = plt.subplots(nrows, cols, figsize=(5*cols, 3.5*nrows+.7),
                                   layout='constrained', squeeze=False)
        for ax, out in zip(panels.flat, outputs):
            edge = [r for r in group if r['output'] == out]
            curves = [('equation_change','Equation response','k.-'), ('fim_change','FIM response','C0o-'),
                      ('endpoint_attribution','Endpoint slope × Δ','C1x--')]
            if 'fim_ig' in edge[0]:
                curves.append(('fim_ig','Integrated gradients','C2+:'))
            for key, label, style in curves:
                ax.plot([r['delta'] for r in edge], [r[key] for r in edge], style, label=label)
            ax.set(title=f'{source} → d{out}/dt', xlabel=f'Change in {source}', ylabel='Change in rate')
            ax.axhline(0, color='0.8', lw=.6, zorder=0)
        for ax in list(panels.flat)[len(outputs):]:
            ax.set_visible(False)
        fig.legend(*panels.flat[0].get_legend_handles_labels(), loc='outside lower center', ncol=2)
        fig.savefig(f'{prefix}_{source}.png', dpi=160)
        plt.close(fig)
    if 'fim_ig' in rows[0]:
        save_fidelity_scores(rows, prefix)
    print(f'Saved {prefix}.csv and one figure per perturbed coordinate.')


def main(integrate=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--system', choices=['both','oscillator','marwan','tutorial','competition','cdima','pendulum'], default='both')
    p.add_argument('--time', type=float, default=4, help='Base state on clean trajectory, in [0,12]')
    p.add_argument('--delta', type=float, nargs='+', default=[0,.05,.25,.5,1],
                   help='Signed displacements in the original coordinate units')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--edge', nargs=2, action='append', metavar=('INPUT','OUTPUT'),
                       help='Repeatable. Select one system and use x v or x1 ... x12.')
    group.add_argument('--all-edges', action='store_true', help='Include all ordered pairs (default).')
    p.add_argument('--tol', type=float, default=.001, help='Absolute response tolerance in output-rate units')
    p.add_argument('--step', type=float, default=.005, help='Central difference step in model-coordinate SD units')
    if integrate:
        p.add_argument('--nodes', type=int, default=16, help='Gauss-Legendre integration order')
    p.add_argument('--noise', type=float, default=.03)
    p.add_argument('--seed', type=int, default=42, help='Marwan seed; oscillator uses 42')
    p.add_argument('--x0', type=float, nargs=12, help='Marwan initial state')
    p.add_argument('--out', type=Path, default=Path('.'))
    args = p.parse_args()
    if args.edge and args.system in ('both','tutorial'):
        p.error('--edge requires one named system')
    if (not np.isfinite([args.step,args.noise,args.tol,*args.delta]).all() or args.step <= 0
            or min(args.seed,args.noise,args.tol) < 0 or not 0 <= args.time <= 12
            or getattr(args, 'nodes', 1) < 1):
        p.error('Invalid time, displacement, tolerance, step, seed, noise or quadrature order.')
    if args.x0 and (min(args.x0)<0 or not np.isfinite(args.x0).all()):
        p.error('Marwan initial states must be finite and nonnegative.')
    import torch
    from fim.models.ode import load_fim_ode_hf
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_fim_ode_hf(device=device)
    model.eval()
    args.out.mkdir(parents=True, exist_ok=True)
    groups = {'both': ['oscillator','marwan'], 'tutorial': ['competition','cdima','pendulum']}
    for name in groups.get(args.system, [args.system]):
        rows = measure(name, args, model, device, integrate)
        print_interactions(name, rows)
        method = 'ig' if integrate else 'jacobian'
        save(rows, args.out / f'{name}_{method}_interventions_t{args.time:g}')


if __name__ == '__main__':
    main()
