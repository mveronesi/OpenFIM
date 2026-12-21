import csv
from argparse import Namespace
from itertools import product

import numpy as np
import pytest
from matplotlib.figure import Figure

import fim_jacobians
from fim_ig import integrated_gradient


@pytest.mark.parametrize("integrate", [None, integrated_gradient])
def test_marwan_default_saves_every_interaction(tmp_path, monkeypatch, integrate):
    args = Namespace(
        time=4, noise=0.03, seed=42, x0=None, edge=None, all_edges=False,
        delta=[0, 0.05], step=0.005, tol=0.001, nodes=2,
    )
    monkeypatch.setattr(fim_jacobians, "model_field", lambda *args: lambda point: np.asarray(point))
    figures = {}

    def capture_figure(fig, path, **kwargs):
        figures[path] = [ax.get_title() for ax in fig.axes if ax.get_visible()]

    monkeypatch.setattr(Figure, "savefig", capture_figure)
    rows = fim_jacobians.measure("marwan", args, model=None, device="cpu", integrate=integrate)
    prefix = tmp_path / "marwan"
    fim_jacobians.save(rows, prefix)

    labels = [f"x{i}" for i in range(1, 13)]
    with prefix.with_suffix(".csv").open(newline="") as stream:
        saved = list(csv.DictReader(stream))
    assert len(saved) == 12 * 12 * len(args.delta)
    assert {(row["input"], row["output"]) for row in saved} == set(product(labels, repeat=2))
    assert ("fim_ig" in saved[0]) == (integrate is not None)
    assert len(figures) == 12
    for source in labels:
        assert figures[f"{prefix}_{source}.png"] == [f"{source} → d{out}/dt" for out in labels]


def test_explicit_edges_still_restrict_selection():
    labels = ["x1", "x2", "x3"]
    args = Namespace(edge=[("x2", "x3"), ("x2", "x3"), ("x1", "x2")], all_edges=False)
    assert fim_jacobians.selected_edges("marwan", labels, args) == [(1, 2), (0, 1)]
    args.edge = [("x4", "x1")]
    with pytest.raises(ValueError, match="Unknown edge"):
        fim_jacobians.selected_edges("marwan", labels, args)
