"""Exercise the native objects used to build Python function spaces."""

import gc
import unittest
import weakref

import _native as native


class TestDiscretization(unittest.TestCase):
    def test_numeric_markers_and_layout(self):
        mesh = native.Triangulation()
        mapping = native.MappingQ1()
        self.assertEqual((mesh.dim, mesh.spacedim), (2, 2))
        self.assertEqual((mapping.dim, mapping.spacedim), (2, 2))
        mesh.generate_unit_square(2, 3, colorize=True)
        self.assertEqual(mesh.n_active_cells(), 6)
        self.assertEqual(sorted(mesh.boundary_ids()), [0, 1, 2, 3])

        layout = native.DoFHandler(mesh)
        scalar = native.FE_Q(2)
        element = native.FESystem(scalar, 2)
        self.assertEqual((element.degree, element.n_components), (2, 2))
        self.assertEqual(element.n_dofs_per_cell(), 18)
        self.assertIsNone(layout.finite_element)
        with self.assertRaises(ValueError):
            layout.n_dofs()
        layout.distribute_dofs(element)
        self.assertIs(layout.triangulation, mesh)
        self.assertIs(layout.finite_element, element)
        self.assertEqual(layout.n_dofs(), 2 * 5 * 7)

        mesh_generation = mesh.generation
        layout_generation = layout.layout_generation
        mesh.refine_global(0)
        self.assertEqual(mesh.generation, mesh_generation)
        self.assertEqual(layout.n_dofs(), 70)
        mesh.refine_global(1)
        self.assertGreater(mesh.generation, mesh_generation)
        with self.assertRaisesRegex(ValueError, "mesh changed"):
            layout.n_dofs()
        layout.distribute_dofs(element)
        self.assertGreater(layout.layout_generation, layout_generation)
        self.assertEqual(layout.n_dofs(), 2 * 9 * 13)

    def test_object_identity_and_lifetime(self):
        mesh = native.Triangulation()
        mesh.generate_unit_square()
        element = native.FE_Q(1)
        mesh_ref = weakref.ref(mesh)
        element_ref = weakref.ref(element)
        layout = native.DoFHandler(mesh)
        layout.distribute_dofs(element)
        del mesh, element
        gc.collect()
        self.assertIs(layout.triangulation, mesh_ref())
        self.assertIs(layout.finite_element, element_ref())
        self.assertEqual(layout.n_dofs(), 4)
        del layout
        gc.collect()
        self.assertIsNone(mesh_ref())
        self.assertIsNone(element_ref())

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            native.FE_Q(0)
        with self.assertRaises(ValueError):
            native.FESystem(native.FE_Q(1), 0)
        mesh = native.Triangulation()
        with self.assertRaises(ValueError):
            mesh.generate_unit_square(0, 1)
        with self.assertRaises(ValueError):
            native.DoFHandler(mesh).distribute_dofs(native.FE_Q(1))
        mesh.generate_unit_square()
        with self.assertRaises(ValueError):
            mesh.generate_unit_square()
        with self.assertRaises(TypeError):
            native.DoFHandler(native.MappingQ1())


if __name__ == "__main__":
    unittest.main()
