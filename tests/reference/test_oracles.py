"""Self-checks for the numerical references, with no compiler or runtime imports."""

import unittest

import numpy as np

from oracles import asymmetric_integrand, neo_hookean_response, quadrilateral_matrices
from oracles import unit_square_matrices


class PointwiseReferenceTests(unittest.TestCase):
    def test_asymmetric_contraction_detects_transpose(self):
        matrix = np.array([[2, 3, 0], [0, 0, 7], [-5, 0, 0]])
        test, trial = np.array([1, 2, 3]), np.array([4, 5, 6])
        np.testing.assert_array_equal(matrix @ trial, [23, 42, -20])
        self.assertEqual(asymmetric_integrand(test, trial), 47)
        self.assertEqual(test @ matrix @ trial, 47)
        self.assertNotEqual(asymmetric_integrand(trial, test), 47)
        self.assertNotEqual(test @ matrix.T @ trial, 47)

    def test_neo_hookean_rigid_rotation_has_zero_energy_and_stress(self):
        for dimension in (2, 3):
            with self.subTest(dimension=dimension):
                rotation = np.eye(dimension)
                angle = 0.4
                cosine, sine = np.cos(angle), np.sin(angle)
                rotation[:2, :2] = [[cosine, -sine], [sine, cosine]]
                energy, stress, _ = neo_hookean_response(
                    rotation, np.eye(dimension), 1.7, 2.4
                )
                np.testing.assert_allclose(energy, 0, atol=2e-13)
                np.testing.assert_allclose(stress, 0, atol=2e-13)

    def test_neo_hookean_identity_tangent(self):
        for dimension in (2, 3):
            with self.subTest(dimension=dimension):
                mu, lam = 1.7, 2.4
                identity = np.eye(dimension)
                increment = np.arange(1.0, dimension**2 + 1).reshape(identity.shape)
                _, _, action = neo_hookean_response(identity, increment, mu, lam)
                expected = mu * (increment + increment.T) + lam * np.trace(increment) * identity
                np.testing.assert_allclose(action, expected, rtol=2e-13, atol=2e-13)

    def test_neo_hookean_variations(self):
        rng = np.random.default_rng(8149)
        for dimension in (2, 3):
            for state in ("stretch", "shear", "general"):
                with self.subTest(dimension=dimension, state=state):
                    shape = (dimension, dimension)
                    deformation = np.eye(dimension)
                    if state == "stretch":
                        deformation[0, 0] = 1.2
                    elif state == "shear":
                        deformation[0, 1] = -0.3
                    else:
                        deformation += rng.normal(scale=0.1, size=shape)
                    trial = rng.normal(size=shape)
                    test = rng.normal(size=shape)

                    def response(gradient, direction):
                        return neo_hookean_response(gradient, direction, 1.7, 2.4)

                    epsilon = 1e-5
                    energy, stress, action = response(deformation, trial)
                    plus_energy, plus_stress, _ = response(
                        deformation + epsilon * trial, trial
                    )
                    minus_energy, minus_stress, _ = response(
                        deformation - epsilon * trial, trial
                    )
                    derivative = np.sum(stress * trial)
                    np.testing.assert_allclose(
                        (plus_energy - minus_energy) / (2 * epsilon),
                        derivative,
                        rtol=2e-8,
                        atol=2e-9,
                    )
                    np.testing.assert_allclose(
                        action,
                        (plus_stress - minus_stress) / (2 * epsilon),
                        rtol=2e-8,
                        atol=2e-9,
                    )
                    small_energy, _, _ = response(
                        deformation + 0.5 * epsilon * trial, trial
                    )
                    remainder = plus_energy - energy - epsilon * derivative
                    small_remainder = small_energy - energy - 0.5 * epsilon * derivative
                    self.assertAlmostEqual(remainder / small_remainder, 4, delta=0.02)

                    _, _, reverse_action = response(deformation, test)
                    np.testing.assert_allclose(
                        np.sum(test * action),
                        np.sum(trial * reverse_action),
                        rtol=2e-13,
                        atol=2e-13,
                    )

    def test_neo_hookean_rejects_nonpositive_determinants(self):
        for deformation in (np.diag([-1.0, 1]), np.diag([0.0, 1])):
            with self.assertRaisesRegex(ValueError, "positive"):
                neo_hookean_response(deformation, np.eye(2), 1.7, 2.4)


class CellReferenceTests(unittest.TestCase):
    def test_unit_square_exact_matrices(self):
        mass, laplace = unit_square_matrices()
        np.testing.assert_allclose(mass[0], [1 / 9, 1 / 18, 1 / 18, 1 / 36])
        np.testing.assert_allclose(laplace[0], [2 / 3, -1 / 6, -1 / 6, -1 / 3])
        np.testing.assert_allclose(laplace @ np.ones(4), 0, atol=2e-13)

        vertices = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
        area, quadrature_mass, quadrature_laplace, _ = quadrilateral_matrices(vertices, 2)
        self.assertAlmostEqual(area, 1)
        np.testing.assert_allclose(quadrature_mass, mass, atol=2e-13)
        np.testing.assert_allclose(quadrature_laplace, laplace, atol=2e-13)


if __name__ == "__main__":
    unittest.main()
