# Project plan

[Overview](../README.md) · [Contracts](contracts.md) · [Work packages](work-packages.md) · [Verification](verification.md)

## Goals and agreed direction

A scientist should be able to start with the [Poisson example](../README.md), replace the scalar field with a displacement, write a stored energy and solve for equilibrium without writing a cell loop. At every stage they should be able to inspect the space, the form, the assembled quantities and solver diagnostics.

- Keep this project independent of the deal.II source tree. Build the runtime against a separately installed deal.II through its public CMake interface. Keep the existing `PyDealII` bindings independent.
- Follow the variational style of [classic DOLFIN](https://olddocs.fenicsproject.org/dolfin/2019.1.0/python/demos/poisson/demo_poisson.py.html) and [Firedrake](https://www.firedrakeproject.org/solving-interface.html). Use real UFL forms. Allow deal.II-specific extensions. Compatibility with arbitrary existing scripts is outside the initial scope.
- Generate specialized C++ for pointwise expressions from the first working prototype. Keep quadrature, local basis loops and global operations in a precompiled C++ runtime. A single symbolic description should support assembly and matrix-free action.
- Start with serial deal.II linear algebra. Keep solver and storage choices outside the form compiler.
- Deliver scalar Poisson first. The next scientific target is hyperelasticity with both variations computed by UFL.

## Design decisions

These decisions define the target behavior. The [verification plan](verification.md) describes the evidence needed to claim support.

| ID | Accepted direction | Work packages |
| --- | --- | --- |
| D1 — Python objects | Pass mesh, space and field objects directly to UFL. Support construction from native deal.II objects as well as convenience factories. Preserve symbolic identity across `u.assign(...)` and control writable vector access. | P01, P04, P06 |
| D2 — Build and distribution | Ship a pure Python compiler and a separately installable runtime. Use nanobind for the runtime extension. | P00, P03, P04, P11 |
| D3 — Kernel generation | Emit a reusable header templated on the numeric type. Provide scalar and batched evaluation from the outset. Generate the full pointwise tangent or its directional action on request. | P02, P03, P06, P10 |
| D4 — Integration and constraints | Choose quadrature automatically for polynomial integrands on affine cells. Document the fallback and always allow an explicit rule. Use numeric boundary IDs and `"on_boundary"`. Retain the full system size with accessible constraints. | P04, P07, P08 |
| D5 — Solution | Start with UMFPACK and use Newton with residual backtracking for intrinsic 2D hyperelasticity. Update the supplied field and return a `SolveReport`. Raise an exception carrying the report on failure by default. | P08, P09, P11 |

### D2 binding library decision

Use **nanobind** for the native Python extension. The [binding comparison](../runtime/cpp/discretization/README.md) exercised the same constructors and ownership checks for `Triangulation`, `MappingQ1`, `FE_Q` and `DoFHandler` under pybind11 and nanobind. Both passed on Linux AMD64 with deal.II 9.8.0 and 9.9.0-pre.

In the serial repeat with deal.II 9.8.0, nanobind compiled in 16.59 s and produced a 287,128-byte unstripped extension. Pybind11 took 24.14 s and produced a 424,552-byte extension. The development-build results were close. These measurements cover the four 2D bindings. Production lifetime and installation checks remain part of the runtime test suite.

## First configuration

Use real double precision, a two-dimensional unit square, quadrilateral cells, a Q1 geometry mapping and continuous H¹ fields. Start with scalar `FE_Q(k)` for k = 1, 2 and its two-component `FESystem` counterpart. Represent the geometry and the field with separate element descriptors. Accept a single mesh, volume integrals over the whole domain, numeric constants, discrete coefficients, physical coordinates and strong Dirichlet conditions. Expose a quadrature override in points per coordinate direction.

Target Linux with GCC 12.3, Python ≥ 3.11 and an initial pin of `fenics-ufl==2026.3.0`. Exercise both deal.II 9.8.x and a recorded development revision. Treat these as test targets until the corresponding jobs pass.

The working distributions are `dealii-ufl` for the standalone compiler and `py-dealii` for the runtime imported as `dealii`. Each should support `pip install .` from its own package directory. The runtime build locates an existing deal.II installation. Neither source generation nor standalone JIT compilation should require that installation.

## Second example — finite strain from a potential

Consider a compressible neo-Hookean material in a reference domain. Use an intrinsic two-dimensional model with directly specified material constants and prescribed displacements. Test the three-dimensional law separately afterwards. The top and bottom have zero traction. This choice exercises nonzero essential data without requiring boundary integrals. The material parameters are illustrative.

```python
import dealii as d
import ufl

# Proposed generator option. Boundary IDs 0 and 1 mark x = 0 and x = 1.
mesh = d.UnitSquareMesh(16, 16, colorize=True)
V = d.VectorFunctionSpace(mesh, "Q", 2)
u = d.Function(V)
v, du = ufl.TestFunction(V), ufl.TrialFunction(V)
mu = d.Constant(mesh, 1.7)
lam = d.Constant(mesh, 2.4)

F = ufl.Identity(2) + ufl.grad(u)
logJ = ufl.ln(ufl.det(F))
psi = mu / 2 * (ufl.inner(F, F) - 2) - mu * logJ + lam / 2 * logJ**2
Pi = psi * ufl.dx
R = ufl.derivative(Pi, u, v)
K = ufl.derivative(R, u, du)

bcs = [d.DirichletBC(V, (0.0, 0.0), 0),
       d.DirichletBC(V, (0.05, 0.0), 1)]
report = d.solve(R == 0, u, bcs=bcs, J=K)
print(report.converged, report.iterations, report.residual_history)
```

At the same state, users should be able to assemble the energy, residual or tangent separately. Omitting `J` should request the UFL derivative of the residual with respect to the supplied unknown. A trial direction is distinct from the current state. The solver must report convergence, the residual norm and failures including inadmissible trial states.

## Milestones

| Gate | Reviewable result | Evidence required to proceed |
| --- | --- | --- |
| M0 — Design | Agreed API examples, field ordering, kernel boundary and reference fixtures | Review remaining interface choices below, freeze fixture inputs and assign owners |
| M1 — Pointwise compiler | Compile forms without a mesh traversal | Scalar and batched kernels pass mass, diffusion and asymmetric tests. A standalone C++ consumer can use the header |
| M2 — Poisson | Execute the README example on a serial deal.II installation | Independent local and global comparisons, boundary lifting, manufactured convergence and installation smoke test |
| M3 — Energy to equilibrium | Execute the finite-strain example | Both variations verified, admissible Newton steps, affine patch and nonuniform solution tests |
| M4 — Operator equivalence | Apply a linearized form without assembling a matrix | Agreement between assembled product, ordinary quadrature action and MatrixFree, with consistent constraints |
| M5 — First release review | Rebuild from a clean checkout and run both examples | Document supported versions, packaging, diagnostics, limitations, licensing and measured costs |

These gates describe integration order. The [work packages](work-packages.md) identify tasks that can proceed independently before each gate.

## Next design review

1. **Native API.** How should Python express dimensions and template parameters? Agree on constructors for existing native objects, identity checks and how to keep referenced objects alive. Use the measured nanobind configuration as the starting point.
2. **Form factorization.** Trace the asymmetric fixture and a vector-valued derivative through the UFL graph. Freeze the slot order, tensor layout and rules for unsupported expressions.
3. **Generated C++.** Review a minimal header used from a handwritten cell loop. Agree on the calling convention, active lanes, domain errors and manifest versioning. Keep the concrete batched layout provisional until measured.
4. **Changes to the mesh and data.** Define the writable vector interface, invalidation of sampled coefficients and policy for stale spaces. Separate the initial rejection of stale objects from future solution transfer after refinement.

Before implementation, record a proposed default quadrature rule for the nonpolynomial example and the Newton stopping and backtracking parameters. Both examples need reproducible defaults.

## Subsequent directions

Decide the priority of 3D hexahedra, adaptive refinement and solution transfer, exterior and interior facets, mixed spaces, and distributed algebra after M4. For each extension, first add a representative weak form and a numerical reference. For example, local refinement requires hanging-node constraints and a rule for invalidating stale spaces. Interior facets require two traces, orientation and a face ownership rule. MPI requires explicit communicators, vector synchronization and a cache policy across ranks.

Keep one repository for Python, compilation, runtime, tests and documentation. Propose additions to deal.II itself only when a missing public capability can be demonstrated by a standalone C++ caller.
