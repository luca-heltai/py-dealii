# Proposed component contracts

[Plan](plan.md) · [Work packages](work-packages.md) · [Verification](verification.md)

The [D1–D5 decisions](plan.md) set the required behavior. The runtime uses nanobind. Concrete signatures and the kernel buffer layout remain under review.

## 1. Python objects and ownership

| Object | Symbolic responsibility | Native responsibility |
| --- | --- | --- |
| Mesh | UFL domain with a coordinate element | Own triangulation, mapping, numeric boundary IDs and a mesh generation counter |
| Function space | UFL space with a field element and value shape | Retain mesh, finite element, DoFHandler and layout |
| Function | UFL coefficient with stable identity | Retain space and vector, expose current values and a mutation counter |
| Constant | Domain-bound UFL constant with a fixed shape | Mutable numerical storage independent of compiled code |
| Boundary condition | Describe a space, value and boundary selection | Resolve marker IDs and construct constraints for state and updates |
| Bound form | Match symbolic operands to runtime resources | Retain the loaded kernel and referenced objects until the last use |

Support both `FunctionSpace(mesh, "Q", k)` and construction from Python-created `Triangulation`, `Mapping`, `FE_Q` and `DoFHandler` objects. Validate that the handler refers to the same triangulation and a compatible element and DoF layout. Preserve the supplied objects. Both paths must work with `ufl.SpatialCoordinate(mesh)`, `ufl.TrialFunction(V)`, `ufl.grad(u)` and `ufl.derivative(Pi, u, v)` directly.

The space must keep its mesh and other native dependencies alive. Calling `u.assign(u_new)` copies compatible values into the existing field. Keep its UFL identity and compiled kernel. Invalidate samples of the old values. Allow direct writes only through controlled access that records mutations and excludes assembly during a write. Distinct functions with identical values must remain distinct coefficients. Reject stale layouts and incompatible domains before entering a native loop. Release Python's interpreter lock only after validating and retaining all handles. Prevent concurrent mutation while assembly reads them.

Implement a descriptor against UFL's [AbstractFiniteElement](https://docs.fenicsproject.org/ufl/main/_modules/ufl/finiteelement.html) interface. Record cell, degree, shape, Sobolev space and pullback. Test equality, hashing and form signatures. deal.II determines basis functions, support points, component numbering and local DoF order. A UFL descriptor alone establishes none of these.

## 2. UFL to a pointwise representation

1. Read the actual UFL domain, arguments, coefficients, constants and integral metadata. Check rank 0, 1 or 2, test argument 0 and trial argument 1 where present. Reject unsupported integrals, mixed domains, complex data and unsupported elements with a diagnostic identifying the offending form or terminal.
2. Expand derivatives and tensor algebra in real mode. Keep gradients in physical coordinates on the integration domain. For hyperelasticity these are reference-body coordinates. Leave geometric pullbacks and integration weights to deal.II. Isolate version-sensitive [UFL processing](https://docs.fenicsproject.org/ufl/main/_modules/ufl/algorithms/compute_form_data.html) in one adapter.
3. Produce an ordered list of required inputs. Each entry describes source, symbolic operand number, value or gradient, shape and scalar offset. Record coordinates only where used. Preserve a deterministic map back to the original operands after UFL renumbering.
4. Factor test and trial components out of the expression graph. Propagate sums and products by argument dependence. Verify linearity separately in each argument. Denominators and nonlinear functions may depend on coefficients. Reject nonlinear dependence on a form argument. Report unsupported nodes instead of silently evaluating them in Python.
5. Produce scalar expression graphs for the outputs. Share common subexpressions within each kernel. Preserve the full logical output layout even when expressions vanish. Keep a readable dump of terminal mappings, required flags and generated expressions.

### Ordering and contractions

For a field w with m components in d dimensions, define B(w) to contain the requested values first, then gradients in component-major order. If both are needed for a two-component 2D field the order is `[w0, w1, dx(w0), dy(w0), dx(w1), dy(w1)]`, where the last four entries denote partial derivatives. Use an explicit list of slots in the manifest. The test and trial lists may differ.

| Form | Pointwise result | Runtime contribution before weighting |
| --- | --- | --- |
| Functional | Scalar density ψ | ψ |
| Linear form | Coefficients r for test slots | B(test)ᵀ r |
| Bilinear form | Dense row-major D, test rows and trial columns | B(test)ᵀ D B(trial) |
| Action | Test coefficients from the direction as a discrete field | B(test)ᵀ [D B(direction)] |

For scalar Poisson with gradient-only slots, D is the identity. For the energy example, the first variation yields the first Piola stress and the second yields the derivative of that stress with respect to the deformation gradient. Generate the action directly from `ufl.action(K, direction)` to avoid forming a fourth-order tensor inside every matrix-free application.

**Shared asymmetric fixture.** Fix the scalar slot order to value, x derivative, y derivative for both arguments. Use the integrand `2*v*p + 3*v*p.dx(0) - 5*v.dx(1)*p + 7*v.dx(0)*p.dx(1)`. The agreed matrix and sample vectors are

```text
D = [[ 2, 3, 0],       B(v) = [1, 2, 3]
     [ 0, 0, 7],       B(p) = [4, 5, 6]
     [-5, 0, 0]]
D B(p) = [23, 42, -20]
B(v)^T D B(p) = 47
```

This fixture catches transposed arguments and lost cross terms that symmetric diffusion cannot reveal. Keep a separate test for different test and trial slot counts.

## 3. Compiler and runtime boundary

The compiler accepts UFL forms independently of the runtime bindings. Emit a manifest and a C++ header with the pointwise expression templated on `Number`. A standalone C++ consumer can instantiate the header with `double` or `dealii::VectorizedArray<double>`. Keep deal.II-specific includes and type selection in the consumer. Use the same expression for the JIT wrappers and direct inclusion. Check scalar and vector overloads of mathematical functions, especially the logarithm.

For the JIT, a kernel artifact pairs a manifest with a loadable function and owned library handle. The manifest declares its format version, scalar type, dimension, integral kind, ordered inputs and outputs, required evaluation flags and supported batch layout. For the first scalar interface, use read-only input buffers, writable output buffers and a status return. Every call overwrites all declared outputs. Accumulation belongs to the caller. No C++ exception may cross the binary boundary.

The point function reads field samples, constants and requested coordinates. It has no mesh, quadrature weight, basis index, global vector, Python object or deal.II header. Provide both scalar and batched entry points from M1. Each active lane must give the scalar result for its inputs. Prevent invalid operations in inactive lanes before evaluating nonlinear functions. A failure in an active lane must identify that lane. Measure packing and call overhead with FEValues and MatrixFree before choosing a permanent layout.

- Generate source from supported expression nodes and controlled symbols. Compile with an explicit argument list. Keep source and compiler diagnostics available on failure.
- Include the normalized expression, manifest, generator and UFL versions, compiler identity, flags, target and ABI in the cache key. Exclude coefficient values, DoF numbering and mesh size. Rebind per execution. Cache symbolic artifacts separately from mesh-dependent assembly data.
- Use a user-owned cache with per-key exclusion and atomic publication. Validate the manifest on load. A failed or interrupted build must leave no usable partial entry. Explicitly test simultaneous first use from two processes.
- Identify failures by stage. Reject incompatible manifests before dispatch. Report non-finite results and invalid constitutive states with cell and point context. A rejected Newton trial may be retried at a smaller step. Compiler or binding errors must propagate.

## 4. Numerical runtime

**Quadrature.** For polynomial integrands on affine cells select a rule from the polynomial degree in each reference direction. For nonpolynomial forms, nonaffine mappings or inconclusive degree estimates, expose the chosen fallback and document its limits. Accept `quadrature=d.QGauss(n)` in assembly and solve calls, with n points per direction. For comparisons and differentiation tests use a common rule for the energy, residual, tangent and action. Include the rule in any cache of quadrature samples.

**Assembly.** Set up `FEValues` using the union of required flags. Evaluate discrete coefficients once per point for each requested quantity. Compute the kernel result once per point outside basis loops. Use extractor views for vector fields, respect the element's local numbering and contract against test and trial slots. Multiply by `JxW` once. Reuse scratch storage. Combine local contributions with `AffineConstraints` as appropriate.

**Boundary selection.** Use integer `boundary_id` values assigned by the mesh generator or `"on_boundary"` for all boundary faces. The mesh generator is responsible for marking faces. Future `ds(id)` integrals should use the same numbering.

**Boundary conditions.** Define the mathematical reference through u = C y + g, where C injects free DoFs and g carries prescribed data. Raw `assemble` returns the unconstrained functional, vector or matrix. The free system for a linear problem is Cᵀ A C y = Cᵀ (b − A g). Use joint matrix and right-hand-side assembly for inhomogeneous data. The equations above describe the free part of the system. The public `A, b = d.assemble_system(a, L, bcs)` retains all DoFs and follows the deal.II `AffineConstraints` convention for constrained rows. Make the constraint object available to callers. After solving, distribute the constraints to reconstruct the physical field, including prescribed values and hanging nodes.

**Linear solver.** Use serial UMFPACK for Poisson and the Newton corrections. If unavailable, explain how to select an alternative supported solver explicitly. Never silently change the algorithm.

**Newton.** Enforce state constraints before evaluating the residual. Use homogeneous increment constraints and solve Cᵀ K C δy = −Cᵀ R. Build trial states separately from the last accepted field. Restore prescribed values and check the deformation determinant at every active point before evaluating the logarithm. Backtrack on the free residual norm, reducing the step for inadmissible states or insufficient decrease. Keep the last accepted state on failure.

**Result.** Both solve paths update the supplied `u` and return a `SolveReport`. Include convergence status, iteration count, residual history, accepted step lengths and termination reason. A failed solve raises an exception carrying the report by default. Distinguish invalid trial states, exhausted backtracking, linear solve failure and the iteration limit.

**Matrix-free.** Evaluate state and direction separately. Feed pointwise outputs to `submit_value` and `submit_gradient` before integration and scatter. Let `FEEvaluation` handle weights and mappings. Compare on the same free space. Invalidate cached state samples after mutation. No global sparse matrix may be needed for the action itself.

Useful native starting points include deal.II [step-4](https://github.com/dealii/dealii/blob/master/examples/step-4/step-4.cc), [step-15](https://github.com/dealii/dealii/blob/master/examples/step-15/step-15.cc), [step-22](https://github.com/dealii/dealii/blob/master/examples/step-22/step-22.cc) and [step-66](https://github.com/dealii/dealii/blob/master/examples/step-66/step-66.cc). Check names against the selected installed release.
