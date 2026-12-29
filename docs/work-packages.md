# Parallel work packages

[Plan](plan.md) · [Contracts](contracts.md) · [Verification](verification.md)

**Status — unassigned, planning only.** Each row below describes a future unit of work. The proposed source directories do not exist yet. The coordinator can assign several packages to one person or agent when capacity is limited. Each package has one accountable owner.

## Before parallel development

Use the accepted D1–D5 decisions in the [project plan](plan.md) as the baseline. Resolve the remaining design questions before assigning implementation. Walk through the Poisson and hyperelastic examples, then trace one quadrature point of the asymmetric fixture across all components. Confirm argument numbering, layout, weights, sign of the residual, identity of discrete fields and the meaning of raw assembly.

The coordinator records the decisions, a baseline revision and the package assignments. After implementation is authorized, **P00** creates separate compiler and runtime packaging, shared test discovery, extension registration points and a versioned fixture specification. It must include one reference manifest, one malformed manifest, expected results for the asymmetric fixture and a minimal test double for the point function. Require a checked fixture round trip and independent installation of each skeleton. The compiler tests must run without importing the runtime or locating deal.II.

The paths below are proposed. Use `compiler/` for the standalone Python distribution and `runtime/` for the native distribution. P00 owns both packaging entry points. P02 owns the UFL adapter and fixture element descriptors that can run without deal.II. P01 owns public objects backed by native handles and consumes P02's descriptor contract. Avoid dependencies from the compiler back into the runtime.

## Ownership and dependencies

Dependencies refer to accepted interfaces on the shared baseline. A package may prototype against a frozen fixture while another owner completes the producer. Integration requires the real producer.

| ID | Owner role and exclusive paths | Prerequisites | Deliverable and exit test |
| --- | --- | --- | --- |
| P00 | Coordinator · root build files, `cmake/`, `.github/`, `spec/`, `tests/fixtures/`, package exports, extension registration | M0 | Build skeleton, test discovery, fixture schema and forward declarations. Two minimal readers validate the same fixture in Python and C++. |
| P01 | Python frontend · `runtime/python/dealii/model/`, `tests/model/` | P00 | Build spaces both ways, use UFL directly and test identity across assignment and controlled edits. Start with fixture handles. Verify native lifetimes with P04. |
| P02 | Form analysis · `compiler/src/dealii_ufl/forms/`, `tests/forms/` | P00 | Normalize and factor UFL forms independently of deal.II. Supply scalar, vector and rectangular fixtures. Compare against direct substitution. |
| P03 | JIT · `compiler/src/dealii_ufl/jit/`, `tests/jit/` | P00 | Emit one templated header, a manifest and scalar and batched JIT wrappers. Test direct C++ inclusion, cache invalidation, recovery and simultaneous first use. |
| P04 | Native discretization · `runtime/cpp/discretization/`, `tests/discretization/` | P00 | Extend the selected nanobind bindings to native spaces, numeric boundary IDs and constraints. Use the completed comparison as the baseline for ownership tests. |
| P05 | Independent references · `tests/reference/` | P00 | Closed-form point values, independent C++ cell integrals and manufactured solutions. Confirm that a transposed fixture fails. Avoid production form lowering and contraction helpers. |
| P06 | Kernel integration · `runtime/cpp/kernel/`, `runtime/python/dealii/binding/`, `tests/kernel/` | P01–P03 and P04 handles | Bind actual operands and validate lifetime, layout and version checks. Compare scalar and batched calls with P05. Check the header with VectorizedArray in a separate native consumer. |
| P07 | Assembled runtime · `runtime/cpp/assembly/`, `tests/assembly/` | P04 and P00 fixture, then P06 | Implement automatic and explicit quadrature, raw assembly and full-size constrained assembly. Compare lifting and reconstructed solutions with P05. |
| P08 | Linear solve · `runtime/cpp/linear/`, `runtime/python/dealii/linear/`, `tests/linear/` | P04, P06, P07 | Integrate UMFPACK and SolveReport. Exercise missing-backend diagnostics and explicit solver selection. Verify Poisson convergence. |
| P09 | Nonlinear solve · `runtime/cpp/nonlinear/`, `runtime/python/dealii/nonlinear/`, `tests/nonlinear/` | P08 and vector support in P01–P07 | Solve the intrinsic 2D model with supplied and derived tangents. Test residual backtracking, invalid trial states, last accepted values and exceptions carrying a report. |
| P10 | Operator action · `runtime/cpp/action/`, `tests/action/` | P06, P07 for scalar action, P09 for final nonlinear comparison | Apply the directional form via FEValues and MatrixFree. Compare with the assembled tangent on free DoFs. Measure scalar and batched calls and packing costs, including partial batches. |
| P11 | Examples and distribution · `examples/`, `docs/tutorials/`, `tests/installation/` | P08 for Poisson, P09 for elasticity, P10 for action | Install each distribution from its own directory. Run examples outside the checkout. Record results for deal.II 9.8.x and development, including failed or skipped configurations. |

The coordinator owns the thin public dispatcher, package-level exports, build registration and shared fixtures. Component owners supply isolated registration functions, tests and a short integration note. The owner of P05 reviews numerical comparisons independently of the producer. A package that requires changes to another owner's files first proposes the change and its failing example to that owner.

## Suggested schedule

| Wave | Concurrent assignments | Integration checkpoint |
| --- | --- | --- |
| 0 | Coordinator leads M0 review, then P00 after authorization | Publish a common revision and freeze the first fixture version |
| 1 | P01 and P02 use the shared descriptor fixture. P03, the P04 native bindings and P05 run independently. | Review the standalone header, both kernel paths, the asymmetric contraction and the nanobind ownership checks. |
| 2 | P04 completes the selected bindings. P06 combines frontend, native handles and compiler. P07 starts with a point-function double. P05 prepares distorted cells. | Close M1 on the standalone compiler tests. Replace the test double before integrating Poisson. |
| 3 | P08 solves Poisson. P01–P04 and P06–P07 extend their own paths for vector fields and nonlinear forms. P10 starts scalar action. | Close M2 independently of vector work |
| 4 | P09 integrates Newton. P05 checks variations. P10 exercises vector action. P11 packages Poisson. | Close M3 with the installed nonlinear example |
| 5 | P10 compares all actions. P11 validates installation and performance. Coordinator checks dependencies and release questions. | Close M4, then review M5 separately |

With three implementation slots, begin with P01, P03 and P04. Move the P01 slot to P02 once the public objects work with the shared fixture. Schedule P05 before accepting the first integrated numerical result. Keep the coordinator responsible for integration and review throughout.

## Working agreement

- Start every package from a named baseline commit. Give each worker a separate Git worktree, virtual environment, build directory and test output path. Keep reference installations read-only. Check the allocated resources before parallel builds and share the CPU and memory budget.
- Use the repository's contribution policy and personal forks for topic branches. Rebase dependent work onto the accepted predecessor. No worker should update another worker's branch or publish a merge as part of a handoff.
- Freeze interfaces for each wave. A proposed change must identify affected consumers, provide a new fixture and describe compatibility. The coordinator updates the shared specification first. Producers and consumers then move to the same revision.
- Keep production paths independent of test doubles. At integration, run both component tests and the first end-to-end example that uses the changed contract. Record whether tests ran against a fixture or the actual dependency.
- Keep private machine names, user paths, credentials and ephemeral build locations out of tracked project documentation. Record local execution details in the working session.

## Assignment and handoff template

Copy this into a future work item and fill in the values before assigning it.

```text
Package ID and goal
Owner and independent reviewer
Baseline commit and fixture version
Permitted paths and shared files requiring coordination
Required producers and downstream consumers
Smallest runnable example and independent expected result
Tests, versions, tolerances and resource budget
Out-of-scope changes and open design questions
```

At handoff, add the commit, changed paths, commands, observed results, skipped configurations, remaining risks and the next consumer to notify. Report local tests and hosted CI separately. A completed component test is evidence for its own package. Closing a milestone also requires the integrated checks in the verification plan.
