"""Prepare native assembly inputs before any cell traversal."""

from dataclasses import dataclass

import numpy as np

from dealii_ufl.forms import LoweredForm, lower_form
from dealii_ufl.ir import PointwiseForm
from dealii_ufl.jit import compile_kernel
from dealii_ufl.jit.kernel import Kernel

from ..model import Constant, Function, FunctionSpace, Mesh


@dataclass(frozen=True)
class CoefficientSnapshot:
    """One numerical field, retaining its native space and its DoF layout."""

    space: FunctionSpace
    generation: int
    values: np.ndarray


@dataclass(frozen=True)
class PreparedForm:
    """A kernel and numeric data captured for one native execution.

    Read pointwise.inputs in manifest order. Coefficient input numbers index
    coefficients, whose space provides the native DoFHandler. Sample the
    requested component and derivative from FEValues. Coordinate inputs use
    the requested component of the physical quadrature point. Start each
    point's buffer from constant_inputs, then overwrite the coefficient and
    coordinate slots. Neither this data nor the point function applies JxW.
    """

    kernel: Kernel
    mesh: Mesh
    test_space: FunctionSpace | None
    trial_space: FunctionSpace | None
    pointwise: PointwiseForm
    coefficients: tuple[CoefficientSnapshot, ...]
    constant_inputs: np.ndarray
    mesh_generation: int

    def validate_layout(self):
        """Check mesh and DoF generations immediately before native dispatch."""
        if self.mesh.generation != self.mesh_generation:
            raise ValueError("The prepared form is stale after a triangulation change")
        for space in (self.test_space, self.trial_space, *(c.space for c in self.coefficients)):
            if space is not None:
                space.validate_layout()


@dataclass(frozen=True)
class BoundForm:
    """Own the kernel and symbolic operands for repeated preparation."""

    lowered: LoweredForm
    kernel: Kernel
    mesh: Mesh
    test_space: FunctionSpace | None
    trial_space: FunctionSpace | None

    def prepare(self):
        """Capture independent numeric buffers without rebuilding the kernel.

        The caller must prevent mesh and DoF layout mutation during native
        execution. Buffer copies protect the current execution from later
        edits to the source Function and Constant objects.
        """
        generation = self.mesh.generation
        coefficients = []
        for field in self.lowered.coefficients:
            revision, values = field.snapshot()
            values.setflags(write=False)
            coefficients.append(CoefficientSnapshot(field.function_space, revision, values))

        constant_values = tuple(c.snapshot()[1] for c in self.lowered.constants)
        pointwise = self.lowered.pointwise
        constant_inputs = np.zeros(len(pointwise.inputs))
        for index, slot in enumerate(pointwise.inputs):
            if slot.source == "constant":
                constant_inputs[index] = constant_values[slot.number][slot.slot.component]
        constant_inputs.setflags(write=False)

        prepared = PreparedForm(
            self.kernel,
            self.mesh,
            self.test_space,
            self.trial_space,
            pointwise,
            tuple(coefficients),
            constant_inputs,
            generation,
        )
        prepared.validate_layout()
        return prepared


def _check_space(space, mesh):
    if not isinstance(space, FunctionSpace):
        raise ValueError("Form arguments must belong to dealii.model.FunctionSpace")
    if space.mesh is not mesh:
        raise ValueError("A form operand belongs to a different mesh")
    space.validate_layout()


def bind_form(form, *, cache_dir, compiler="c++"):
    """Lower a UFL form, check its native objects and compile its point kernel."""
    lowered = lower_form(form)
    mesh = lowered.domain
    if not isinstance(mesh, Mesh):
        raise ValueError("The form must be defined on a dealii.model.Mesh")
    spaces = tuple(arg.ufl_function_space() for arg in form.arguments())
    for space in spaces:
        _check_space(space, mesh)
    for field in lowered.coefficients:
        if not isinstance(field, Function):
            raise ValueError("Form coefficients must be dealii.model.Function objects")
        _check_space(field.function_space, mesh)
    for constant in lowered.constants:
        if not isinstance(constant, Constant):
            raise ValueError("Form constants must be dealii.model.Constant objects")
        if constant.ufl_domains() != (mesh,):
            raise ValueError("A form constant belongs to a different mesh")
    kernel = compile_kernel(lowered.pointwise, cache_dir=cache_dir, compiler=compiler)
    test_space = spaces[0] if spaces else None
    trial_space = spaces[1] if len(spaces) == 2 else None
    return BoundForm(lowered, kernel, mesh, test_space, trial_space)
