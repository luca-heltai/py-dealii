"""Use the native handle protocol to check the binding ahead of cell assembly."""

import gc
from types import SimpleNamespace

import numpy as np
import pytest
import ufl

from dealii.binding import bind_form
from dealii.model import Constant, Function, FunctionSpace, Mesh


@pytest.fixture
def space():
    mesh = Mesh(
        SimpleNamespace(dim=2, spacedim=2, generation=0),
        SimpleNamespace(dim=2, spacedim=2),
    )
    element = SimpleNamespace(degree=1, n_components=1)
    handler = SimpleNamespace(
        triangulation=mesh.triangulation, finite_element=element,
        layout_generation=1, n_dofs=lambda: 4
    )
    return FunctionSpace(mesh, element, handler)


def test_prepare_retains_kernel_and_preserves_input_order(space, tmp_path):
    mesh = space.mesh
    first, second = Function(space), Function(space)
    first.assign(np.arange(4))
    second.assign(np.arange(4) + 10)
    factor = Constant(mesh, [3, 5])
    x = ufl.SpatialCoordinate(mesh)
    v = ufl.TestFunction(space)
    form = (factor[0] * second.dx(1) + first + factor[1] * x[0]) * v * ufl.dx
    bound = bind_form(form, cache_dir=tmp_path)
    prepared = bound.prepare()
    assert prepared.test_space is space and prepared.trial_space is None
    assert prepared.mesh is mesh
    assert prepared.coefficients[0].space.dof_handler is space.dof_handler
    assert prepared.coefficients[0].generation == 1
    np.testing.assert_array_equal(prepared.coefficients[0].values, [0, 1, 2, 3])
    np.testing.assert_array_equal(prepared.coefficients[1].values, [10, 11, 12, 13])

    # Emulate samples from FEValues in the declared input order. The scalar
    # value is 1, the y derivative 2, and the x coordinate 0.1.
    def point_inputs(data):
        inputs = data.constant_inputs.copy()
        for index, item in enumerate(data.pointwise.inputs):
            if item.source == "coefficient":
                assert (item.number, item.slot.quantity, item.slot.axis) in (
                    (0, "value", None), (1, "gradient", 1)
                )
                inputs[index] = 1 if item.number == 0 else 2
            elif item.source == "coordinate":
                assert item.slot.component == (0,)
                inputs[index] = 0.1
        return inputs

    assert prepared.kernel(point_inputs(prepared)) == (7.5,)
    factor.assign([7, 11])
    first.assign(np.arange(4) + 5)
    after = bound.prepare()
    assert after.kernel is prepared.kernel
    assert after.coefficients[0].generation == 2
    np.testing.assert_array_equal(after.coefficients[0].values, [5, 6, 7, 8])
    np.testing.assert_array_equal(prepared.coefficients[0].values, [0, 1, 2, 3])
    assert after.kernel(point_inputs(after)) == pytest.approx((16.1,))
    assert bind_form(form, cache_dir=tmp_path).kernel.path == after.kernel.path

    del bound, factor, first, second, form
    gc.collect()
    assert prepared.kernel(point_inputs(prepared)) == (7.5,)


def test_stale_layout_rejected_at_binding_and_preparation(space, tmp_path):
    mesh = space.mesh
    v = ufl.TestFunction(space)
    form = v * ufl.dx
    bound = bind_form(form, cache_dir=tmp_path)
    prepared = bound.prepare()
    mesh.triangulation.generation += 1
    with pytest.raises(ValueError, match="triangulation change"):
        prepared.validate_layout()
    with pytest.raises(ValueError, match="triangulation change"):
        bound.prepare()
    with pytest.raises(ValueError, match="triangulation change"):
        bind_form(form, cache_dir=tmp_path)


def test_unbound_ufl_handles_are_rejected(space, tmp_path):
    mesh = space.mesh
    plain_space = ufl.FunctionSpace(mesh, space.ufl_element())
    plain_test = ufl.TestFunction(plain_space)
    with pytest.raises(ValueError, match="Form arguments"):
        bind_form(plain_test * ufl.dx, cache_dir=tmp_path)
    test = ufl.TestFunction(space)
    plain_coefficient = ufl.Coefficient(plain_space)
    with pytest.raises(ValueError, match="Form coefficients"):
        bind_form(plain_coefficient * test * ufl.dx, cache_dir=tmp_path)
    plain_constant = ufl.Constant(mesh)
    with pytest.raises(ValueError, match="Form constants"):
        bind_form(plain_constant * test * ufl.dx, cache_dir=tmp_path)
