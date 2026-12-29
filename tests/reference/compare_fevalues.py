"""Compare direct C++ FEValues assembly with independent NumPy quadrature."""

from pathlib import Path
import subprocess
import sys

import numpy as np

from oracles import quadrilateral_matrices, unit_square_matrices


def compare(executable):
    cases = {
        "unit square": np.array([[0, 0], [1, 0], [0, 1], [1, 1]]),
        "distorted quadrilateral": np.array([[0, 0], [2, 0.1], [0.2, 1.3], [1.6, 1.1]]),
    }
    for label, vertices in cases.items():
        order = 3
        tokens = [*vertices.ravel(), order]
        output = subprocess.run(
            [str(executable.resolve())],
            input=" ".join(map(str, tokens)),
            text=True,
            check=True,
            capture_output=True,
        ).stdout
        numbers = np.array([float(token) for token in output.split()])
        area, *matrices = quadrilateral_matrices(vertices, order)
        np.testing.assert_allclose(numbers[0], area, rtol=2e-13, atol=2e-13)

        native = numbers[1:].reshape(3, 4, 4)
        for form, actual, expected in zip(("mass", "Laplace", "asymmetric"), native, matrices):
            np.testing.assert_allclose(
                actual, expected, rtol=2e-13, atol=2e-13, err_msg=f"{label}, {form}"
            )
            print(f"{label}, {form}: max error = {np.max(np.abs(actual - expected)):.3g}")
        if label == "unit square":
            np.testing.assert_allclose(native[:2], unit_square_matrices(), atol=2e-13)
        np.testing.assert_allclose(np.sum(native[0]), area, atol=2e-13)
        np.testing.assert_allclose(native[1] @ np.ones(4), 0, atol=2e-13)
        if np.allclose(native[2], native[2].T):
            raise AssertionError(f"{label}: fixture must detect a transpose")


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
