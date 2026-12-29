"""Check the model with the native protocol and compiled handles when available."""

from types import SimpleNamespace
import weakref

import numpy as np
import pytest
import ufl

from dealii.model import Constant, Function, FunctionSpace, Mesh, UnitSquareMesh, VectorFunctionSpace
from dealii.model import objects


class _Triangulation:
    dim = spacedim = 2

    def __init__(self):
        self.generation = 0

    def generate_unit_square(self, nx, ny, *, colorize):
        self.generation += 1
        self._n_active = nx * ny

    def refine_global(self, repeat):
        self.generation += 1
        self._n_active *= 4**repeat


class _MappingQ1:
    dim = spacedim = 2


class _FE_Q:
    n_components = 1

    def __init__(self, degree):
        self.degree = degree


class _FESystem:
    def __init__(self, element, multiplicity):
        self.degree = element.degree
        self.n_components = multiplicity


class _DoFHandler:
    def __init__(self, triangulation):
        self.triangulation = triangulation
        self.layout_generation = 0

    def distribute_dofs(self, element):
        self.finite_element = element
        self.layout_generation += 1

    def n_dofs(self):
        # The fixture needs only a stable nonzero count.
        return 16 * self.finite_element.n_components


@pytest.fixture(params=["protocol", "native"])
def backend(request, monkeypatch):
    if request.param == "native":
        return pytest.importorskip("dealii._native")
    native = SimpleNamespace(
        Triangulation=_Triangulation, MappingQ1=_MappingQ1, FE_Q=_FE_Q,
        FESystem=_FESystem, DoFHandler=_DoFHandler
    )
    monkeypatch.setattr(objects, "_native", lambda: native)
    return native


def test_reuse_native_objects_and_call_ufl_directly(backend):
    mesh = UnitSquareMesh(2, 1)
    element = backend.FE_Q(2)
    handler = backend.DoFHandler(mesh.triangulation)
    handler.distribute_dofs(element)
    space = FunctionSpace(mesh, element, handler)
    convenient = FunctionSpace(mesh, "Q", 2)
    assert space.dof_handler is handler
    assert space.finite_element is element
    assert space.ufl_element() == convenient.ufl_element()
    assert hash(space.ufl_element()) == hash(convenient.ufl_element())
    assert space.n_dofs == convenient.n_dofs
    assert ufl.domain.extract_unique_domain(ufl.SpatialCoordinate(mesh)) == mesh
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    stiffness = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    assert len(stiffness.arguments()) == 2


def test_field_mutation_retains_symbolic_identity(backend):
    mesh = UnitSquareMesh()
    space = FunctionSpace(mesh, "Q", 1)
    u, update = Function(space), Function(space)
    test = ufl.TestFunction(space)
    residual = ufl.inner(ufl.grad(u), ufl.grad(test)) * ufl.dx
    signature = residual.signature()
    assert residual.coefficients()[0] is u

    update.assign(np.ones(space.n_dofs))
    u.assign(update)
    revision, values = u.snapshot()
    assert revision == 1
    np.testing.assert_array_equal(values, 1)
    values.fill(-1)
    np.testing.assert_array_equal(u.snapshot()[1], 1)

    with u.edit() as draft:
        draft.fill(2)
        with pytest.raises(RuntimeError, match="being edited"):
            u.snapshot()
    assert residual.signature() == signature
    assert residual.coefficients()[0] is u
    draft.fill(-7)
    np.testing.assert_array_equal(u.snapshot()[1], 2)
    with pytest.raises(ValueError, match="different|differ"):
        u.assign(Function(FunctionSpace(mesh, "Q", 1)))
    with pytest.raises(ValueError, match="shape"):
        u.assign([3.0])
    with pytest.raises(RuntimeError, match="rollback"):
        with u.edit() as draft:
            draft.fill(-2)
            raise RuntimeError("rollback")
    assert u.snapshot()[0] == 2
    np.testing.assert_array_equal(u.snapshot()[1], 2)


def test_native_mismatch_and_stale_layout(backend):
    mesh, other_mesh = UnitSquareMesh(), UnitSquareMesh()
    element = backend.FE_Q(1)
    handler = backend.DoFHandler(mesh.triangulation)
    handler.distribute_dofs(element)
    with pytest.raises(ValueError, match="different triangulation"):
        FunctionSpace(other_mesh, element, handler)
    with pytest.raises(ValueError, match="finite element"):
        FunctionSpace(mesh, backend.FE_Q(1), handler)
    space = FunctionSpace(mesh, element, handler)
    u = Function(space)
    handler.distribute_dofs(element)
    with pytest.raises(ValueError, match="redistribution"):
        u.snapshot()
    new_space = FunctionSpace(mesh, element, handler)
    u = Function(new_space)
    with pytest.raises(ValueError, match="triangulation change"):
        with u.edit() as draft:
            draft.fill(3)
            mesh.triangulation.refine_global(1)
    with pytest.raises(ValueError, match="triangulation change"):
        u.snapshot()


def test_lifetimes_and_hyperelastic_derivatives(backend):
    mesh = UnitSquareMesh()
    triangulation = mesh.triangulation
    mapping = mesh.mapping
    space = VectorFunctionSpace(mesh, "Q", 2)
    u = Function(space)
    assert u.ufl_shape == (2,)
    mesh_weak = weakref.ref(mesh)
    del mesh, space
    assert mesh_weak().triangulation is triangulation
    assert mesh_weak().mapping is mapping

    mu, lam = Constant(mesh_weak(), 1.7), Constant(mesh_weak(), 2.4)
    V = u.function_space
    v, p = ufl.TestFunction(V), ufl.TrialFunction(V)
    F = ufl.Identity(2) + ufl.grad(u)
    logJ = ufl.ln(ufl.det(F))
    energy = (mu / 2 * (ufl.inner(F, F) - 2) - mu * logJ + lam / 2 * logJ**2) * ufl.dx
    residual = ufl.derivative(energy, u, v)
    tangent = ufl.derivative(residual, u, p)
    action = ufl.action(tangent, Function(V))
    assert tuple(len(f.arguments()) for f in (energy, residual, tangent, action)) == (0, 1, 2, 1)
    signature = energy.signature()
    mu.assign(2.1)
    assert mu.snapshot()[0] == 1
    assert mu.value == 2.1
    assert energy.signature() == signature
    with pytest.raises(ValueError, match="shape"):
        mu.assign([3.0, 4.0])
