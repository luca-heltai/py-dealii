"""Initial Python object model for continuous Q fields on quadrilaterals."""

from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module
from threading import Lock

import numpy as np
import ufl


@dataclass(frozen=True)
class _QElement(ufl.AbstractFiniteElement):
    """Describe the symbolic element while deal.II owns the basis and DoF ordering."""

    degree: int
    shape: tuple[int, ...] = ()

    cell = ufl.quadrilateral
    sobolev_space = ufl.H1
    pullback = ufl.identity_pullback

    @property
    def embedded_subdegree(self):
        return self.degree

    @property
    def embedded_superdegree(self):
        return self.degree

    @property
    def reference_value_shape(self):
        return self.shape

    @property
    def sub_elements(self):
        return (_QElement(self.degree),) * self.shape[0] if self.shape else ()

    def __str__(self):
        return repr(self)


def _native():
    return import_module("dealii._native")


class Mesh(ufl.Mesh):
    """A UFL domain retaining its existing native triangulation and Q1 mapping."""

    def __init__(self, triangulation, mapping):
        if (triangulation.dim, triangulation.spacedim) != (2, 2):
            raise ValueError("Expected a two-dimensional triangulation")
        if (mapping.dim, mapping.spacedim) != (triangulation.dim, triangulation.spacedim):
            raise ValueError("The triangulation and mapping dimensions differ")
        self._triangulation = triangulation
        self._mapping = mapping
        super().__init__(_QElement(1, (triangulation.spacedim,)))

    @property
    def triangulation(self):
        return self._triangulation

    @property
    def mapping(self):
        return self._mapping

    @property
    def generation(self):
        """The native mesh revision. Geometry or connectivity changes invalidate spaces."""
        return self.triangulation.generation


def UnitSquareMesh(nx=1, ny=1, *, colorize=False):
    """Create a native unit-square mesh and its UFL domain."""
    native = _native()
    triangulation = native.Triangulation()
    triangulation.generate_unit_square(nx, ny, colorize=colorize)
    return Mesh(triangulation, native.MappingQ1())


class FunctionSpace(ufl.FunctionSpace):
    """Use a native element and distributed DoF handler directly in UFL.

    Supply a family string and degree for convenience, or supply an existing
    element and a DoF handler already distributed with that element.
    """

    def __init__(self, mesh, element, degree_or_handler):
        if isinstance(element, str):
            if element != "Q":
                raise ValueError(f"Unsupported finite element family {element!r}")
            native = _native()
            element = native.FE_Q(degree_or_handler)
            handler = native.DoFHandler(mesh.triangulation)
            handler.distribute_dofs(element)
        else:
            handler = degree_or_handler

        if handler.triangulation is not mesh.triangulation:
            raise ValueError("The DoF handler belongs to a different triangulation")
        if handler.finite_element is not element:
            raise ValueError("The DoF handler was not distributed with the supplied finite element")
        if element.degree not in (1, 2) or element.n_components not in (1, 2):
            raise ValueError("Expected a Q1 or Q2 element with one or two components")

        self._mesh = mesh
        self._finite_element = element
        self._dof_handler = handler
        self._mesh_generation = mesh.generation
        self._layout_generation = handler.layout_generation
        self._n_dofs = handler.n_dofs()
        shape = () if element.n_components == 1 else (element.n_components,)
        super().__init__(mesh, _QElement(element.degree, shape))

    @property
    def mesh(self):
        return self._mesh

    @property
    def finite_element(self):
        return self._finite_element

    @property
    def dof_handler(self):
        return self._dof_handler

    @property
    def n_dofs(self):
        self.validate_layout()
        return self._n_dofs

    def validate_layout(self):
        """Reject reads and writes after native refinement or DoF redistribution."""
        if self.mesh.generation != self._mesh_generation:
            raise ValueError("The function space is stale after a triangulation change")
        if self.dof_handler.layout_generation != self._layout_generation:
            raise ValueError("The function space is stale after DoF redistribution")


def VectorFunctionSpace(mesh, family, degree):
    """Construct a continuous Q space for two displacement components."""
    if family != "Q":
        raise ValueError(f"Unsupported finite element family {family!r}")
    native = _native()
    element = native.FESystem(native.FE_Q(degree), mesh.geometric_dimension)
    handler = native.DoFHandler(mesh.triangulation)
    handler.distribute_dofs(element)
    return FunctionSpace(mesh, element, handler)


class Function(ufl.Coefficient):
    """A discrete field with stable symbolic identity across value updates.

    Coefficient storage is a Python-owned contiguous double array. Native
    consumers can sample a copy with `snapshot()`, together with its revision.
    """

    def __init__(self, space):
        super().__init__(space)
        self._values = np.zeros(space.n_dofs)
        self._generation = 0
        self._lock = Lock()
        self._editing = False

    @property
    def function_space(self):
        return self.ufl_function_space()

    def snapshot(self):
        """Return the revision and an independent copy of the current values."""
        with self._lock:
            self.function_space.validate_layout()
            if self._editing:
                raise RuntimeError("The coefficient is being edited")
            return self._generation, self._values.copy()

    def assign(self, source):
        """Copy values from a field in the same space or from a real array."""
        if isinstance(source, Function):
            if source.function_space is not self.function_space:
                raise ValueError("The source and destination spaces differ")
            _, source = source.snapshot()
        with self.edit() as values:
            data = _real_array(source)
            if data.shape != values.shape:
                raise ValueError(f"Expected coefficient values of shape {values.shape}")
            values[:] = data
        return self

    @contextmanager
    def edit(self):
        """Edit a temporary array and commit it on successful exit."""
        with self._lock:
            self.function_space.validate_layout()
            if self._editing:
                raise RuntimeError("The coefficient is already being edited")
            values = self._values.copy()
            self._editing = True
        try:
            yield values
            with self._lock:
                self.function_space.validate_layout()
                if values.shape != self._values.shape:
                    raise ValueError(f"Expected coefficient values of shape {self._values.shape}")
                self._values = _real_array(values)
                self._generation += 1
        finally:
            with self._lock:
                self._editing = False


def _real_array(value):
    array = np.asarray(value)
    if array.dtype.kind not in "biuf":
        raise ValueError("Expected real numerical values")
    return np.array(array, dtype=np.float64, order="C", copy=True)


class Constant(ufl.Constant):
    """A symbolic constant with assignable real values of fixed shape."""

    def __init__(self, mesh, value):
        self._value = _real_array(value)
        self._generation = 0
        self._lock = Lock()
        super().__init__(mesh, shape=self._value.shape)

    @property
    def value(self):
        return self.snapshot()[1]

    def snapshot(self):
        """Return the revision and an independent copy of the current values."""
        with self._lock:
            return self._generation, self._value.copy()

    def assign(self, value):
        array = _real_array(value)
        if array.shape != self.ufl_shape:
            raise ValueError(f"Expected constant values of shape {self.ufl_shape}")
        with self._lock:
            self._value = array
            self._generation += 1
        return self
