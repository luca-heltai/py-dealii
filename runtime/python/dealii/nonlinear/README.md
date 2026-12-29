# P09 global Newton subroutine

This package supplies a NumPy iteration controller for global vectors. It does
not assemble residuals or tangents, traverse cells or quadrature points, or
implement a hyperelastic solve. Native nonlinear assembly and the public solve
dispatcher are not connected. Import from `dealii.nonlinear`; no package-root
export is required by this component.

## Interface for the dispatcher owner

```python
newton_solve(
    initial_solution, residual, tangent, *,
    linear_solve=None,
    constrain_state=None,
    constrain_increment=None,
    residual_norm=None,
    admissible=None,
    atol=1e-10,
    rtol=1e-8,
    max_iterations=50,
    max_backtracks=20,
    reduction=0.5,
    sufficient_decrease=1e-4,
    min_step=1e-12,
) -> tuple[numpy.ndarray, SolveReport]
```

The solution is a nonempty one-dimensional real vector, converted to double
precision. The routine owns its working state and never changes the supplied
array. Success returns a writable solution copy and an immutable numerical
report. Numerical failure raises `NewtonSolveError(solution, report)`, whose
`.solution` is a read-only snapshot of the last accepted state and whose
`.report` has the same schema as a successful report. There is no return-on-failure
flag: callers that want this behavior can catch `NewtonSolveError`.

Callback inputs are isolated read-only snapshots, including the right-hand
side and increment. Callbacks return their results rather than modifying these
inputs. Returned vectors are copied, so callbacks may reuse output buffers.
Callbacks must avoid changing the external field or other accepted-state data.
The matrix returned by `tangent` is passed directly to `linear_solve`; matrix
ownership and scratch reuse are the responsibility of those callbacks.

| Callback | Signature and responsibility |
| --- | --- |
| `residual` | `residual(x) -> vector` assembles the global residual, with the same full size as `x`. |
| `tangent` | `tangent(x) -> matrix` assembles the tangent at an accepted state. |
| `linear_solve` | `linear_solve(matrix, rhs) -> full_size_increment` solves the Newton equation with `rhs = -residual`. The default is dense `numpy.linalg.solve`, suitable for small equations. A native adapter must explicitly supply UMFPACK or another selected backend; this component does not select native solvers. |
| `constrain_state` | `constrain_state(x) -> full_size_state` restores prescribed values and affine relations, initially and on every trial before admissibility. Default: identity. |
| `constrain_increment` | `constrain_increment(x, delta) -> full_size_increment` enforces homogeneous increment constraints after the linear solve and before scaling. Default: identity. |
| `residual_norm` | `residual_norm(r) -> nonnegative_float` measures the free residual, excluding constrained reactions. Default: Euclidean norm of the entire vector. |
| `admissible` | `admissible(x) -> bool` checks the constrained state before any residual evaluation, including the initial state. Default: finite-vector check only. Native elasticity must provide a callback checking `det(F) > 0` at **all active quadrature points**, without evaluating the logarithmic material law. |

All vectors retain full system size. For `u = C y + g`, the linear solve adapter
must solve `C.T @ K @ C @ delta_y = -C.T @ R`, then expand to a homogeneous
full-size increment. A full-size constrained native system is also supported.
The increment callback distributes homogeneous constraints; it cannot replace
proper condensation of coupled equations. The state callback restores `g` and
affine relations. The norm callback must consistently measure `C.T @ R` (or
the corresponding native free residual). Constrained reactions need not vanish.
The same constraint set must be used throughout the solve.

The keyword constructor signature for the local report is:

```python
SolveReport(
    converged: bool,
    iterations: int,
    residual_history: tuple[float, ...],
    step_lengths: tuple[float, ...],
    termination_reason: str,
    residual_evaluations: int,
    tangent_evaluations: int,
    linear_solves: int,
    rejected_trials: int,
    inadmissible_trials: int,
)
```

The dataclass is frozen, has slots, and stores histories as tuples of floats.
It contains no field, callback, native handle, or timing data. `iterations`
counts accepted updates, and `step_lengths` contains only their lengths.
`residual_history` contains the initial norm and each accepted norm; if initial
validation or residual evaluation fails, it is empty. Evaluation counters count
attempts. `rejected_trials` includes both inadmissibility and insufficient
decrease, while `inadmissible_trials` counts only failures of the state check.
P08/the coordinator can adapt this local report to a shared public report at
the dispatcher boundary; this package has no dependency on the linear package.

## Stopping and backtracking

Convergence means `norm <= atol` **or** `norm / initial_norm <= rtol`.
An initially zero residual converges without a tangent evaluation. There is no
increment-size stopping criterion. The defaults target well-scaled equations;
users should set tolerances to match the units and scales of their problem.

Each iteration forms one tangent and one full Newton correction. The first
trial uses `alpha = 1`, then multiplies it by `reduction` after each rejection.
A finite admissible trial is accepted only if

```text
trial_norm <= (1 - sufficient_decrease * alpha) * accepted_norm
```

`max_backtracks=20` permits the full step plus at most 20 reduced trials.
`max_backtracks=0` permits only the full step. A trial below `min_step` is never
evaluated. `max_iterations` limits accepted updates; zero checks only the initial
state. Nonfinite trial states are inadmissible; nonfinite trial residuals or
norms are rejected and retried. Rejections never change the accepted solution,
residual or history. Successful acceptance is the only trial commit point.

Numerical termination reasons are:

| Reason | Meaning |
| --- | --- |
| `converged` | Absolute or relative residual test passed. |
| `initial_inadmissible` | Initial constrained state failed admissibility; exception retains the original finite input because no constrained state was accepted. |
| `nonfinite_residual` | Initial residual or its norm was nonfinite; exception retains the admissible constrained initial state. |
| `linear_solve_failure` | The linear solver raised `numpy.linalg.LinAlgError`, preserved as `__cause__`. Native adapters should translate a known numerical factorization failure to this exception type. |
| `nonfinite_increment` | Linear solver or increment constraint returned a nonfinite correction. |
| `inadmissible_trials` | Every attempted trial in the failed line search was inadmissible. |
| `backtracking_exhausted` | Trial budget or minimum step was exhausted and at least one trial failed the residual decrease test. |
| `iteration_limit` | The accepted-update limit was reached before convergence. |

Invalid controls, vector shapes, complex data, or malformed callback results
raise `ValueError`/`TypeError`. Unexpected callback exceptions propagate as
their original types; compiler, binding and programming errors are not treated
as retryable numerical failures. These errors also leave the input untouched,
but do not carry a numerical report. Domain failures that should be backtracked
must be expressed by `admissible=False` or a nonfinite trial residual/norm.

## Standalone example and verification

```python
import numpy as np
from dealii.nonlinear import newton_solve

x, report = newton_solve(
    [0.1],
    residual=lambda x: x**2 - 2,
    tangent=lambda x: np.diag(2*x),
)
assert np.allclose(x, np.sqrt(2))
assert report.step_lengths[0] == 0.125
```

With NumPy and pytest installed in a local virtual environment, run from the
repository root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=runtime/python \
  .venv/bin/python -m pytest -q tests/nonlinear
```

The tests use independent algebraic equations, including a positive-determinant
fixture and a logarithmic residual. They exercise residual backtracking,
admissibility before residual evaluation, nonzero state data, homogeneous
increments, free residual norms, immutable reports, last accepted solutions and
failure paths. They do not establish native residual/tangent correctness or
hyperelastic equilibrium. The dispatcher must still connect field assignment,
native global assembly, native constraint adapters, and native admissibility
before the M3 integration tests can be run.
