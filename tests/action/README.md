# Serial scalar directional action

`runtime/cpp/action/scalar_action.h` uses P07's `ScalarFormLayout`, slot sampling
and update flags. It adds two header-only entry points:

- `apply_scalar_cell(values, layout, local_direction, evaluate, scratch)` samples
  the direction in the ordered trial slots. `evaluate(q, direction_slots, out)`
  writes one coefficient per ordered test slot and returns a status. Outputs are
  the directional form, not a row-major tangent. Each point is called once.
- `apply_scalar_action(dofs, mapping, quadrature, state_constraints, layout,
  coefficient_flags, prepare_cell, evaluate, source, destination)` traverses a
  serial scalar DoFHandler. The preparation callback has P07's signature and can
  sample the current state/coefficient fields separately from the direction.

Supply exactly the mapping and quadrature used for assembly. No automatic
quadrature policy is introduced here. The rank-two layout records the test and
trial slots, which may have different lengths. No local or global matrix is
constructed by either action entry point.

Closed state constraints may contain nonzero prescribed values. The action
copies the constraints, removes their inhomogeneities, injects the source's free
entries through the resulting homogeneous constraints, and scatters with their
transpose. Thus free destination entries represent `C^T A C source`; constrained
entries are zero. This deliberately does not reproduce assembly's artificial
constrained-row diagonal or its right-hand-side lifting. Constrained source
entries are ignored, source/destination aliasing is supported, and the original
constraints are preserved. Discard output if a callback throws or returns a
nonzero status. Callbacks must overwrite all declared output slots.

Build independently of Python bindings, using an available deal.II development
build-tree config or complete installation:

```sh
cmake -S tests/action -B build/action \
  -Ddeal.II_DIR="$PY_DEALII_DEAL_II_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER_LAUNCHER="$(command -v ccache)"
cmake --build build/action --parallel 6
ctest --test-dir build/action --output-on-failure -V
```

The native test covers Q1 and Q2 on a distorted, locally refined mesh with
hanging nodes and nonzero Dirichlet data on numeric tags 0 and 1. It compares
seeded directions against P07's assembled matrix on free DoFs and an independent
FEValues weak-action loop followed by independently constructed constraint
columns. The problems are coordinate-dependent diffusion and the shared
nonsymmetric fixture; a third case checks rectangular test/trial slot lists.
The fixture explicitly distinguishes a transposed matrix product. The action
runs before the reference sparse matrix is constructed. Additional checks cover
callback order/count, status failures, invalid layouts, aliasing, homogeneous
increment linearity, and resampling after a coefficient change. Comparisons use
`1e-11 * max(1, abs(reference))` per entry (or the same absolute tolerance for
zero norm checks).

This is the initial P10 native FEValues deliverable. MatrixFree/FEEvaluation,
SIMD/batched packing, timings, generated UFL directional-kernel binding, vector
fields, nonlinear tangent comparisons, Python exposure, and shared build
registration remain integration work. The callbacks in these tests are explicit
native directional expressions; this does not establish M4 completion or
production JIT integration.
