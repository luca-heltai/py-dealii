# Serial solve tests

Build and run the native test with an existing deal.II build or installation.

```sh
cmake -S tests/linear -B build/linear -Ddeal.II_DIR=/path/to/deal.II
cmake --build build/linear
ctest --test-dir build/linear --output-on-failure
```

With UMFPACK enabled, the test solves the homogeneous Laplace equation with the prescribed trace of an affine field. It checks every reconstructed Q1 and Q2 nodal value on a mesh with hanging nodes and verifies that a failed factorization preserves the accepted solution. A configuration with UMFPACK disabled exercises the unavailable-backend diagnostic.
