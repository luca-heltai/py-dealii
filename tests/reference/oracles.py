"""Small independent numerical references for the documented forms."""

from itertools import product

import numpy as np


def asymmetric_integrand(test_slots, trial_slots):
    """Evaluate the scalar fixture in value, x derivative, y derivative order."""
    v, vx, vy = test_slots
    p, px, py = trial_slots
    return 2 * v * p + 3 * v * px - 5 * vy * p + 7 * vx * py


def neo_hookean_response(deformation, increment, mu, lam):
    """Return energy density, first Piola stress and its directional derivative."""
    determinant = np.linalg.det(deformation)
    if determinant <= 0 or not np.isfinite(determinant):
        raise ValueError("the deformation gradient must have a positive finite determinant")
    log_j = np.log(determinant)
    inverse_transpose = np.linalg.inv(deformation).T
    volumetric_stress = lam * log_j - mu
    energy = (
        mu / 2 * (np.sum(deformation**2) - deformation.shape[0])
        - mu * log_j
        + lam / 2 * log_j**2
    )
    stress = mu * deformation + volumetric_stress * inverse_transpose
    action = (
        mu * increment
        + lam * np.sum(inverse_transpose * increment) * inverse_transpose
        - volumetric_stress * inverse_transpose @ increment.T @ inverse_transpose
    )
    return energy, stress, action


def unit_square_matrices():
    """Return exact Q1 mass and Laplace matrices in tensor-product vertex order."""
    mass_1d = np.array([[2, 1], [1, 2]]) / 6
    laplace_1d = np.array([[1, -1], [-1, 1]])
    return (
        np.kron(mass_1d, mass_1d),
        np.kron(laplace_1d, mass_1d) + np.kron(mass_1d, laplace_1d),
    )


def quadrilateral_matrices(vertices, quadrature_order):
    """Integrate Q1 forms using a bilinear map and tensor-product Gauss points."""
    points, weights = np.polynomial.legendre.leggauss(quadrature_order)
    points = (points + 1) / 2
    weights = weights / 2

    area = 0.0
    mass = np.zeros((4, 4))
    laplace = np.zeros_like(mass)
    asymmetric = np.zeros_like(mass)

    for i, j in product(range(quadrature_order), repeat=2):
        x, y = points[i], points[j]
        values = np.array([(1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y])
        reference_gradients = np.array(
            [[y - 1, x - 1], [1 - y, -x], [-y, 1 - x], [y, x]]
        )
        jacobian = vertices.T @ reference_gradients
        determinant = np.linalg.det(jacobian)
        if determinant <= 0:
            raise ValueError("the quadrilateral map must preserve orientation")
        gradients = np.linalg.solve(jacobian.T, reference_gradients.T).T
        slots = np.column_stack((values, gradients))
        weight = determinant * weights[i] * weights[j]
        area += weight
        mass += weight * np.outer(values, values)
        laplace += weight * (gradients @ gradients.T)
        for test, trial in product(range(4), repeat=2):
            asymmetric[test, trial] += weight * asymmetric_integrand(
                slots[test], slots[trial]
            )
    return area, mass, laplace, asymmetric
