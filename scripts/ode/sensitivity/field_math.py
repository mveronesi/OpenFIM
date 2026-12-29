"""Coordinate maps, ODEBench reference derivatives and straight-line integrated gradients."""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass

import numpy as np
import sympy as sp


@dataclass
class Coordinates:
    """Column-vector convention: z = E (x - mean), x_lift = mean + D z."""

    mean: np.ndarray
    E: np.ndarray
    D: np.ndarray
    labels: list[str]
    variance_fractions: list[float]

    @classmethod
    def original(cls, d):
        return cls(np.zeros(d), np.eye(d), np.eye(d), [f"x_{j}" for j in range(d)], [])

    @classmethod
    def from_context(cls, context, max_dim=3):
        frames = np.asarray(context, dtype=float).reshape(-1, context.shape[-1])
        d = frames.shape[1]
        if d <= max_dim:
            return cls.original(d)

        mean = frames.mean(axis=0)
        centered = frames - mean
        _, singular, vt = np.linalg.svd(centered, full_matrices=False)
        tol = np.finfo(float).eps * max(centered.shape) * singular[0]
        k = min(max_dim, int(np.count_nonzero(singular > tol)))
        if k == 0:
            raise ValueError("Constant context has no identifiable PCA directions.")
        axes = vt[:k].copy()
        # Fix each PC's otherwise arbitrary sign for reproducible edge signs.
        axes *= np.sign(axes[np.arange(k), np.argmax(abs(axes), axis=1)])[:, None]
        scales = (centered @ axes.T).std(axis=0) + 1e-5
        fractions = (singular[:k] ** 2 / np.sum(singular**2)).tolist()
        return cls(mean, axes / scales[:, None], axes.T * scales, [f"PC{j + 1}" for j in range(k)], fractions)

    def encode(self, x):
        return (x - self.mean) @ self.E.T

    def decode(self, z):
        return self.mean + z @ self.D.T


class DecodedField:
    """Effective original-space field of a fixed encoder, latent field and linear decoder."""

    def __init__(self, reduced_field, coords):
        self.field = reduced_field
        self.coords = coords

    def value(self, x):
        # Decode a velocity using only the decoder's linear part.
        return self.field.value(self.coords.encode(x)) @ self.coords.D.T

    def jacobian(self, x):
        return self.coords.D @ self.field.jacobian(self.coords.encode(x)) @ self.coords.E


_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow}
_FUNCTIONS = {"sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "cot": sp.cot, "exp": sp.exp,
              "log": sp.log, "sqrt": sp.sqrt, "abs": sp.Abs, "Abs": sp.Abs, "tanh": sp.tanh}


def _expression(text, names):
    """Parse ODEBench's scalar arithmetic without evaluating arbitrary Python from JSON."""
    def read(node):
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return sp.sympify(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](read(node.left), read(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            term = read(node.operand)
            return -term if isinstance(node.op, ast.USub) else term
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS:
            if len(node.args) == 1 and not node.keywords:
                return _FUNCTIONS[node.func.id](read(node.args[0]))
        raise ValueError(f"Unsupported term in ODEBench expression {text!r}: {ast.dump(node)}")

    return read(ast.parse(text.strip().replace("^", "**"), mode="eval").body)


class ReferenceField:
    """Exact field and symbolic Jacobian, evaluated in the model's state coordinates."""

    def __init__(self, equation, constants, coordinates):
        self.coords = coordinates
        self.d = len(coordinates.mean)
        x = sp.symbols(f"x_0:{self.d}", real=True)
        names = {str(s): s for s in x}
        names.update({f"c_{i}": sp.Float(float(v)) for i, v in enumerate(constants)})
        rhs = sp.Matrix([_expression(part, names) for part in equation.split("|")])
        if len(rhs) != self.d:
            raise ValueError(f"Expected {self.d} vector-field components, found {len(rhs)}")
        self._velocity = sp.lambdify(x, list(rhs), modules="numpy", cse=True)
        self._jac = sp.lambdify(x, list(rhs.jacobian(x)), modules="numpy", cse=True)

    def _evaluate(self, fn, z):
        x = self.coords.decode(np.asarray(z, dtype=float))
        # Constants (including zero derivatives) and point-dependent terms may be mixed.
        values = fn(*x.T)
        return np.stack([np.broadcast_to(v, (len(x),)) for v in values], axis=-1)

    def value(self, z):
        return self._evaluate(self._velocity, z) @ self.coords.E.T

    def jacobian(self, z):
        full = self._evaluate(self._jac, z).reshape(-1, self.d, self.d)
        return self.coords.E @ full @ self.coords.D


@dataclass
class Sensitivities:
    gradient: np.ndarray       # (point, output, input)
    path_mean: np.ndarray      # integral of the Jacobian on the straight path
    ig: np.ndarray            # path_mean multiplied by each input displacement
    velocity: np.ndarray
    baseline_velocity: np.ndarray

    @property
    def completeness_residual(self):
        return self.ig.sum(axis=-1) - (self.velocity - self.baseline_velocity)


def sensitivities(field, states, baselines, steps=32, chunk_size=32):
    """Compare instantaneous and path-averaged sensitivities in the same units."""
    x = np.asarray(states, dtype=float)
    b = np.asarray(baselines, dtype=float)
    if x.ndim != 2 or x.shape != b.shape or not len(x) or steps < 1 or chunk_size < 1:
        raise ValueError("Expected paired (N, D) state/baseline arrays and positive quadrature/batch sizes.")
    delta = x - b
    nodes, weights = np.polynomial.legendre.leggauss(steps)
    path = b[:, None, :] + (0.5 * (nodes + 1))[None, :, None] * delta[:, None, :]

    def batched(fn, points):
        parts = [fn(points[k:k + chunk_size]) for k in range(0, len(points), chunk_size)]
        values = np.concatenate(parts, axis=0)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite field or derivative. Check the states and the IG path for domain violations.")
        return values

    n, d = x.shape
    path_jac = batched(field.jacobian, path.reshape(-1, d)).reshape(n, steps, d, d)
    mean = np.einsum("q,nqij->nij", 0.5 * weights, path_jac)
    return Sensitivities(batched(field.jacobian, x), mean, mean * delta[:, None, :],
                         batched(field.value, x), batched(field.value, b))


def sign_scores(estimate, truth, atol):
    """Three-way sign agreement; empty class denominators are reported as missing."""
    estimate, truth = np.asarray(estimate), np.asarray(truth)

    def classify(a):
        return np.where(abs(a) <= atol, 0, np.sign(a))

    model_sign, true_sign = classify(estimate), classify(truth)
    active = true_sign != 0
    correct = model_sign == true_sign
    return {
        "n": int(len(truth)), "n_true_active": int(active.sum()),
        "n_true_near_zero": int((~active).sum()),
        "n_correct_sign": int(correct.sum()),
        "sign_agreement": float(correct.mean()),
        "active_sign_agreement": float(correct[active].mean()) if active.any() else np.nan,
        "false_active_rate": float((~correct[~active]).mean()) if (~active).any() else np.nan,
        "mae": float(abs(estimate - truth).mean()),
    }
