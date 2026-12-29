"""Exercise the installed scalar assembly path from actual UFL forms."""

import numpy as np
import pytest
import ufl

import dealii as d

_native = pytest.importorskip("dealii._native")
pytestmark = pytest.mark.skipif(
    not hasattr(_native, "KernelForm"), reason="native kernel bridge not installed"
)


def test_raw_forms_and_full_size_constrained_poisson(tmp_path):
    mesh = d.UnitSquareMesh(2, 2, colorize=True)
    V = d.FunctionSpace(mesh, "Q", 1)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    L = v * ufl.dx

    assert d.assemble(1 * ufl.dx(domain=mesh), cache_dir=tmp_path) == pytest.approx(1.0)
    raw_rhs = d.assemble(L, cache_dir=tmp_path)
    assert raw_rhs.sum() == pytest.approx(1.0)
    raw_a = d.assemble(a, quadrature=d.QGauss(2), cache_dir=tmp_path)
    assert raw_a.shape == (V.n_dofs, V.n_dofs)
    np.testing.assert_allclose(raw_a.vmult([1.0] * V.n_dofs), 0.0, atol=1e-14)

    system = d.assemble_system(a, L, [d.DirichletBC(V, 1.0, "on_boundary")], cache_dir=tmp_path)
    A, b = system
    free = [i for i in range(V.n_dofs) if not system.constraints.is_constrained(i)]
    assert len(free) == 1
    i = free[0]
    assert b.shape == (V.n_dofs,)
    assert A.el(i, i) == pytest.approx(8 / 3)
    assert b[i] == pytest.approx(8 / 3 + 1 / 4)
    state = [0.0] * V.n_dofs
    state[i] = b[i] / A.el(i, i)
    constrained = system.constraints.distribute(state)
    assert constrained[i] == pytest.approx(35 / 32)
    np.testing.assert_allclose(np.delete(constrained, i), 1.0)


def test_discrete_coefficients_and_explicit_quadrature(tmp_path):
    mesh = d.UnitSquareMesh(2, 2)
    space = d.FunctionSpace(mesh, "Q", 1)
    x = ufl.SpatialCoordinate(mesh)
    u, c = d.Function(space), d.Constant(mesh, 2.0)
    u.assign(np.full(space.n_dofs, 3.0))
    integral = (c * u + x[0]) * ufl.dx
    assert d.assemble(integral, cache_dir=tmp_path) == pytest.approx(6.5)
    c.assign(4.0)
    assert d.assemble(integral, quadrature=d.QGauss(3), cache_dir=tmp_path) == pytest.approx(12.5)
