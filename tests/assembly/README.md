# Scalar assembly tests

These native tests build independently of the Python packages. Configure with a deal.II build or installation and run the two CTest cases.

```sh
cmake -S tests/assembly -B build/assembly -Ddeal.II_DIR=/path/to/deal.II
cmake --build build/assembly
ctest --test-dir build/assembly --output-on-failure
```

The cell test assembles Q1 and Q2 forms on a distorted quadrilateral using explicit Gauss rules. It compares ranks zero through two with direct FEValues loops. The bilinear forms exercise symmetric diffusion, the nonsymmetric fixture and a rectangular pointwise matrix. It also checks callback failure propagation.

The system test assembles the full-size constrained matrix and right-hand side for Laplace on a locally refined unit square. It compares the free matrix entries and the inhomogeneous lifting with explicit contractions of a separately assembled unconstrained matrix.

The vector cell test assembles the energy, residual and tangent of an intrinsic
two-dimensional neo-Hookean material with a two-component Q1 or Q2 element. It
compares component-major contractions with direct FEValues extractor loops.
A separate linear form exercises a mixture of vector values and derivatives.
