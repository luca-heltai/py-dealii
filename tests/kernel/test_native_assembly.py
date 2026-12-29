"""Check the native ABI bridge with independent pointwise fixtures."""

import sys
import unittest

import _native as native

RANK0, RANK1, RANK2 = sys.argv[1:]
del sys.argv[1:]


class TestNativeAssembly(unittest.TestCase):
    def setUp(self):
        mesh = native.Triangulation()
        mesh.generate_unit_square(2, 2, colorize=True)
        self.layout = native.DoFHandler(mesh)
        self.layout.distribute_dofs(native.FE_Q(1))
        self.mapping = native.MappingQ1()

    def assemble(self, form):
        return native.assemble_form(self.layout, self.mapping, 3, form)

    def test_functional_with_all_input_sources(self):
        mesh = native.Triangulation()
        mesh.generate_unit_square()
        layout = native.DoFHandler(mesh)
        layout.distribute_dofs(native.FE_Q(1))
        # One Q1 cell uses deal.II vertex order. These nodal values give 2 + 2*x.
        form = native.KernelForm(
            RANK0, 0, [], [],
            [("constant", 0), ("coordinate", 0), ("value", 0), ("dx", 0)],
            [4], [[2, 4, 2, 4]])
        result = native.assemble_form(layout, self.mapping, 3, form)
        self.assertAlmostEqual(result, 9.5)

    def test_vector_and_matrix(self):
        linear = native.KernelForm(RANK1, 1, [0], [], [("constant", 0)], [2])
        bilinear = native.KernelForm(RANK2, 2, [1, 2], [1, 2], [])
        self.assertAlmostEqual(sum(self.assemble(linear)), 2.0)
        matrix = self.assemble(bilinear)
        self.assertEqual(matrix.shape, (9, 9))
        self.assertTrue(all(abs(value) < 1e-14 for value in matrix.vmult([1] * 9)))
        self.assertAlmostEqual(matrix.el(0, 0), 2 / 3)

    def test_constrained_system_and_lifting(self):
        zero = native.KernelForm(RANK1, 1, [0], [], [("constant", 0)], [0])
        bilinear = native.KernelForm(RANK2, 2, [1, 2], [1, 2], [])
        matrix, rhs, constraints = native.assemble_system(
            self.layout, self.mapping, 3, bilinear, zero, [(None, 2.0)])
        self.assertEqual(matrix.shape, (9, 9))
        self.assertEqual(len(rhs), 9)
        self.assertEqual(sum(constraints.is_constrained(i) for i in range(9)), 8)
        computed = matrix.vmult([2] * 9)
        for i in range(9):
            if not constraints.is_constrained(i):
                self.assertAlmostEqual(computed[i], rhs[i])
            else:
                self.assertAlmostEqual(constraints.inhomogeneity(i), 2.0)

    def test_linear_solver(self):
        zero = native.KernelForm(RANK1, 1, [0], [], [("constant", 0)], [0])
        bilinear = native.KernelForm(RANK2, 2, [1, 2], [1, 2], [])
        matrix, rhs, constraints = native.assemble_system(
            self.layout, self.mapping, 3, bilinear, zero, [(None, 2.0)])
        with self.assertRaisesRegex(ValueError, "Unsupported serial linear solver"):
            native.solve_serial(matrix, rhs, constraints, "missing")
        status, values, residual, message = native.solve_serial(
            matrix, rhs, constraints, "umfpack")
        if status == "backend_unavailable":
            self.assertEqual(values, [])
            self.assertIsNone(residual)
            self.assertIn("UMFPACK", message)
        else:
            self.assertEqual(status, "solved", message)
            self.assertEqual(len(values), 9)
            self.assertTrue(all(abs(value - 2.0) < 1e-14 for value in values))
            self.assertLess(residual, 1e-14)

    def test_abi_validation(self):
        with self.assertRaisesRegex(ValueError, "buffer sizes"):
            native.KernelForm(RANK2, 1, [0], [], [])
        with self.assertRaisesRegex(ValueError, "input source"):
            native.KernelForm(RANK1, 1, [0], [], [("coordinate", 2)])


if __name__ == "__main__":
    unittest.main()
