"""Differentiate FIM-ODE's physical-unit drift with fixed context and weights."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class OpenFIMField:
    def __init__(self, model, context, times):
        self.model = model.eval()
        self.dim = context.shape[-1]
        self.max_dim = model.model_config.dim_max_trajectory
        if self.dim > self.max_dim:
            raise ValueError(f"{self.dim} query coordinates exceed the checkpoint limit {self.max_dim}.")
        param = next(model.parameters())
        self.device, self.dtype = param.device, param.dtype
        trajectories = self._tensor(context)[None]
        times = self._tensor(times)[None]
        mask = torch.ones_like(times, dtype=torch.bool)
        # Encode once; gradients are only with respect to the later query locations.
        with torch.no_grad():
            self.encoding, self.mask, self.concept = model.trajectory_encoding(trajectories, times, mask)

    def _tensor(self, a):
        return torch.as_tensor(np.asarray(a), dtype=self.dtype, device=self.device)

    def _decode(self, queries):
        # The repository's pad_if_necessary uses no_grad, which detaches padded 1D/2D inputs.
        loc = F.pad(queries.unsqueeze(0), (0, self.max_dim - self.dim))
        norm_loc = self.model.spatial_norm.normalization_map(loc, self.concept._states_norm_stats)
        return self.model.function_decoding(norm_loc, self.mask, self.encoding, self.concept)

    @torch.no_grad()
    def value(self, points):
        out = self._decode(self._tensor(points))
        drift = self.model.get_prediction_for_eval(out)[0, :, :self.dim]
        return drift.cpu().numpy().astype(float)

    @torch.enable_grad()
    def jacobian(self, points):
        query = self._tensor(points).detach().requires_grad_(True)
        pred = self._decode(query).predictions
        # get_prediction_for_eval also renormalizes but then detaches the drift.
        pred.renormalize()
        drift = pred.drift[0, :, :self.dim]
        rows = []
        # OpenFIM cross-attends each query to the fixed context independently.
        # Summing over query locations gives a separate gradient at every location.
        for i in range(self.dim):
            row, = torch.autograd.grad(drift[:, i].sum(), query, retain_graph=i + 1 < self.dim)
            rows.append(row)
        return torch.stack(rows, dim=1).detach().cpu().numpy().astype(float)

    def check_against_public_api(self, context, times, points):
        """Check padded/renormalized values and batch independence against single-query inference."""
        trajectories = self._tensor(context)[None]
        obs_times = self._tensor(times)[None]
        mask = torch.ones_like(obs_times, dtype=torch.bool)
        with torch.no_grad():
            out = self.model.model_forward(trajectories, obs_times, self._tensor(points)[None], mask)
            official = self.model.get_prediction_for_eval(out)[0, :, :self.dim].cpu().numpy()
        np.testing.assert_allclose(self.value(points), official, rtol=2e-4, atol=2e-5)
        automatic = self.jacobian(points)
        individual = np.concatenate([self.jacobian(p[None]) for p in points])
        np.testing.assert_allclose(automatic, individual, rtol=3e-3, atol=3e-4)

        # A separate numerical diagnostic catches detached inputs, transposes, and lost unit factors.
        # A finite step can cross a ReLU kink, so retain the discrepancy for inspection.
        scale = np.maximum(context.std(axis=(0, 1)), 1e-3)
        h = 2e-3 * scale
        columns = []
        for j in range(self.dim):
            step = np.eye(self.dim)[j] * h[j]
            columns.append((self.value(points + step) - self.value(points - step)) / (2 * h[j]))
        fd = np.stack(columns, axis=-1)
        error = automatic - fd
        return {
            "points": points.tolist(), "central_difference_steps": h.tolist(),
            "autograd": automatic.tolist(), "central_differences": fd.tolist(),
            "fd_max_abs_error": float(np.max(np.abs(error))),
            "fd_relative_l2_error": float(np.linalg.norm(error) / max(np.linalg.norm(fd), 1e-12)),
        }
