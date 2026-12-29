"""Check both UFL variations of a nonlinear energy on a native vector space."""

import math

import dealii as d
import numpy as np
import ufl


def test_hyperelastic_raw_forms(tmp_path):
    mesh = d.UnitSquareMesh(1, 1)
    space = d.VectorFunctionSpace(mesh, "Q", 1)
    field = d.Function(space)
    test = ufl.TestFunction(space)
    trial = ufl.TrialFunction(space)
    mu, lam = 1.7, 2.4
    deformation = ufl.Identity(2) + ufl.grad(field)
    log_det = ufl.ln(ufl.det(deformation))
    density = mu / 2 * (ufl.inner(deformation, deformation) - 2)
    energy = (density - mu * log_det + lam / 2 * log_det**2) * ufl.dx
    residual = ufl.derivative(energy, field, test)
    tangent = ufl.derivative(residual, field, trial)

    # Q1 on one deal.II cell numbers the two components at each vertex.
    # This displacement is (0.1*x, 0.2*y), so F is constant and diagonal.
    values = np.array([0, 0, 0.1, 0, 0, 0.2, 0.1, 0.2])
    field.assign(values)
    expected_density = mu / 2 * (1.1**2 + 1.2**2 - 2)
    log_det = math.log(1.1 * 1.2)
    expected_energy = expected_density - mu * log_det + lam / 2 * log_det**2
    params = {"quadrature": d.QGauss(4), "cache_dir": tmp_path}
    actual_energy = d.assemble(energy, **params)
    np.testing.assert_allclose(actual_energy, expected_energy, atol=1e-14)
    jacobian = d.assemble(tangent, **params)
    direction = np.array([0.06, -0.02, -0.08, 0.04, 0.01, 0.08, 0.07, -0.06])
    eps = 1e-6
    field.assign(values + eps * direction)
    residual_plus = d.assemble(residual, **params)
    energy_plus = d.assemble(energy, **params)
    field.assign(values - eps * direction)
    residual_minus = d.assemble(residual, **params)
    energy_minus = d.assemble(energy, **params)
    field.assign(values)
    exact_directional_energy = np.dot(d.assemble(residual, **params), direction)
    np.testing.assert_allclose(exact_directional_energy,
                               (energy_plus - energy_minus) / (2 * eps),
                               atol=2e-8, rtol=2e-7)
    np.testing.assert_allclose(jacobian.vmult(direction.tolist()),
                               (residual_plus - residual_minus) / (2 * eps),
                               atol=2e-8, rtol=2e-7)
