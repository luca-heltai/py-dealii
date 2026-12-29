# Independent numerical references

The reference formulas have no dependency on the form compiler, runtime or UFL. The tests use NumPy and Python's standard library.

```sh
python3 -m unittest discover -s tests/reference -v
```

The pointwise tests check the asymmetric fixture and the neo-Hookean energy, stress and directional tangent. The finite-difference and symmetry checks use distinct test and trial directions in both two and three dimensions.

To compare the NumPy reference with direct C++ FEValues assembly, configure the standalone target with a deal.II 9.8 or newer build or installation and a Python interpreter that can import NumPy.

```sh
cmake -S tests/reference -B build/reference -Ddeal.II_DIR=/path/to/deal.II
cmake --build build/reference
ctest --test-dir build/reference --output-on-failure
```

The comparison covers local mass, Laplace and asymmetric matrices on a unit square and a distorted quadrilateral. Local order is (0,0), (1,0), (0,1), (1,1) on the reference cell. The two paths apply the same tensor-product Gauss rule. The unit-square matrices also have exact tensor-product references.
