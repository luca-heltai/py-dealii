"""Run the same lifetime and native-object checks for each candidate module."""

import gc
import unittest
import weakref

import _binding_probe as native


class TestBindingProbe(unittest.TestCase):
    def test_mapping_on_unit_square(self):
        mesh = native.Triangulation()
        mapping = native.MappingQ1()
        with self.assertRaises(ValueError):
            mapping.map_on_first_cell(mesh, 0.25, 0.75)
        mesh.generate_unit_square()
        self.assertEqual(list(mapping.map_on_first_cell(mesh, 0.25, 0.75)),
                         [0.25, 0.75])
        with self.assertRaises(ValueError):
            mesh.generate_unit_square()

    def test_handler_outlives_original_mesh_and_element_names(self):
        mesh = native.Triangulation()
        mesh.generate_unit_square()
        mesh.refine_global(1)
        mesh_ref = weakref.ref(mesh)
        handler = native.DoFHandler(mesh)

        with self.assertRaises(ValueError):
            handler.n_dofs_per_cell()
        with self.assertRaises(TypeError):
            handler.distribute_dofs(native.MappingQ1())

        element = native.FE_Q(2)
        handler.distribute_dofs(element)
        del element, mesh
        gc.collect()
        self.assertIsNotNone(mesh_ref())
        self.assertEqual(handler.n_active_cells(), 4)
        self.assertEqual(handler.n_dofs(), 25)
        self.assertEqual(handler.n_dofs_per_cell(), 9)

        handler.distribute_dofs(native.FE_Q(1))
        self.assertEqual(handler.n_dofs(), 9)
        self.assertEqual(handler.n_dofs_per_cell(), 4)

        del handler
        gc.collect()
        self.assertIsNone(mesh_ref())

    def test_invalid_handler_argument(self):
        with self.assertRaises(TypeError):
            native.DoFHandler(native.FE_Q(1))


if __name__ == "__main__":
    unittest.main()
