"""Compare integrated gradients and endpoint Jacobian attribution for one input at a time."""
from functools import lru_cache

import numpy as np

from fim_jacobians import main


@lru_cache(maxsize=8)
def quadrature(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return (nodes+1)/2, weights/2


def integrated_gradient(slope, displacement, order):
    """Integrate original-coordinate slope along the single-input intervention."""
    if displacement == 0:
        return np.zeros_like(slope(0))
    nodes, weights = quadrature(order)
    return displacement * sum(w*slope(displacement*t) for t, w in zip(nodes, weights))


if __name__ == '__main__':
    main(integrated_gradient)
