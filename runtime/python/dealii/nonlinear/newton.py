"""Residual backtracking for real global vectors, independent of assembly."""

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Callable

import numpy as np


@dataclass(frozen=True, slots=True)
class SolveReport:
    """Numerical diagnostics containing accepted iterates only.

    ``iterations`` counts accepted updates, not attempted linear solves.
    Rejected trials appear only in the two rejection counters.
    """

    converged: bool
    iterations: int
    residual_history: tuple[float, ...]
    step_lengths: tuple[float, ...]
    termination_reason: str
    residual_evaluations: int
    tangent_evaluations: int
    linear_solves: int
    rejected_trials: int
    inadmissible_trials: int

    def __post_init__(self):
        object.__setattr__(self, "residual_history", tuple(float(v) for v in self.residual_history))
        object.__setattr__(self, "step_lengths", tuple(float(v) for v in self.step_lengths))


class NewtonSolveError(RuntimeError):
    """Numerical failure with an immutable snapshot of the last accepted state."""

    def __init__(self, solution: np.ndarray, report: SolveReport):
        super().__init__(f"Newton solve failed: {report.termination_reason}")
        self.solution = _snapshot(solution)
        self.report = report


def _vector(value, shape, name, *, finite=True):
    raw = np.asarray(value)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real")
    result = np.array(raw, dtype=float, copy=True)
    if result.ndim != 1 or result.size == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional vector")
    if shape is not None and result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {result.shape}")
    if finite and not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain finite values")
    return result


def _snapshot(vector):
    # Bytes ownership prevents a callback from re-enabling writes on this view.
    return np.frombuffer(vector.tobytes(), dtype=vector.dtype).reshape(vector.shape)


def _norm(vector):
    # Scale before squaring to avoid overflow for finite, large residuals.
    scale = float(np.max(np.abs(vector)))
    return 0.0 if scale == 0.0 else scale * float(np.linalg.norm(vector / scale))


def newton_solve(
    initial_solution,
    residual: Callable,
    tangent: Callable,
    *,
    linear_solve: Callable | None = None,
    constrain_state: Callable | None = None,
    constrain_increment: Callable | None = None,
    residual_norm: Callable | None = None,
    admissible: Callable | None = None,
    atol: float = 1e-10,
    rtol: float = 1e-8,
    max_iterations: int = 50,
    max_backtracks: int = 20,
    reduction: float = 0.5,
    sufficient_decrease: float = 1e-4,
    min_step: float = 1e-12,
) -> tuple[np.ndarray, SolveReport]:
    """Solve ``residual(x) = 0`` with global residual/tangent callbacks.

    See README.md in this directory for callback signatures, constraint
    conventions, stopping rules, numerical failure reasons and integration gaps.
    The input is never modified. The returned solution is an owned writable copy.
    """
    for name, value in (("atol", atol), ("rtol", rtol)):
        if not isinstance(value, Real) or not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if atol == 0 and rtol == 0:
        raise ValueError("at least one tolerance must be positive")
    for name, value in (("max_iterations", max_iterations),
                        ("max_backtracks", max_backtracks)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    for name, value in (("reduction", reduction),
                        ("sufficient_decrease", sufficient_decrease)):
        if not isinstance(value, Real) or not np.isfinite(value) or not 0 < value < 1:
            raise ValueError(f"{name} must lie strictly between zero and one")
    if not isinstance(min_step, Real) or not np.isfinite(min_step) or not 0 < min_step <= 1:
        raise ValueError("min_step must lie in (0, 1]")
    for name, callback in (("residual", residual), ("tangent", tangent),
                           ("linear_solve", linear_solve),
                           ("constrain_state", constrain_state),
                           ("constrain_increment", constrain_increment),
                           ("residual_norm", residual_norm), ("admissible", admissible)):
        if callback is None and name not in ("residual", "tangent"):
            continue
        if not callable(callback):
            raise TypeError(f"{name} must be callable")

    x = _vector(initial_solution, None, "initial_solution")
    shape = x.shape
    history = []
    steps = []
    residual_evaluations = tangent_evaluations = linear_solves = 0
    rejected_trials = inadmissible_trials = 0

    def report(converged, reason):
        return SolveReport(
            converged=converged, iterations=len(steps),
            residual_history=tuple(history), step_lengths=tuple(steps),
            termination_reason=reason, residual_evaluations=residual_evaluations,
            tangent_evaluations=tangent_evaluations, linear_solves=linear_solves,
            rejected_trials=rejected_trials, inadmissible_trials=inadmissible_trials,
        )

    def fail(reason, cause=None):
        raise NewtonSolveError(x, report(False, reason)) from cause

    def state_constraint(value):
        if constrain_state is None:
            return value
        return _vector(constrain_state(_snapshot(value)), shape,
                       "constrain_state result", finite=False)

    def is_admissible(value):
        return bool(np.all(np.isfinite(value))) and (
            admissible is None or bool(admissible(_snapshot(value)))
        )

    def evaluate(value):
        nonlocal residual_evaluations
        residual_evaluations += 1
        r = _vector(residual(_snapshot(value)), shape, "residual result", finite=False)
        if not np.all(np.isfinite(r)):
            return r, float("inf")
        norm = (_norm(r) if residual_norm is None
                else residual_norm(_snapshot(r)))
        if not isinstance(norm, Real) or norm < 0:
            raise ValueError("residual_norm must return a nonnegative real scalar")
        return r, float(norm)

    constrained = state_constraint(x)
    if not is_admissible(constrained):
        # There is no accepted constrained iterate yet: preserve the supplied input.
        fail("initial_inadmissible")
    x = constrained
    r, norm = evaluate(x)
    if not np.isfinite(norm):
        fail("nonfinite_residual")
    history.append(norm)
    initial_norm = norm

    def converged(value):
        return value <= atol or value / initial_norm <= rtol

    # Handle a zero initial norm before forming a relative ratio.
    if converged(norm):
        return x.copy(), report(True, "converged")

    for _ in range(max_iterations):
        tangent_evaluations += 1
        matrix = tangent(_snapshot(x))
        linear_solves += 1
        try:
            delta = (np.linalg.solve(matrix, -r) if linear_solve is None
                     else linear_solve(matrix, _snapshot(-r)))
        except np.linalg.LinAlgError as error:
            fail("linear_solve_failure", error)
        delta = _vector(delta, shape, "linear_solve result", finite=False)
        if not np.all(np.isfinite(delta)):
            fail("nonfinite_increment")
        if constrain_increment is not None:
            delta = _vector(constrain_increment(_snapshot(x), _snapshot(delta)),
                            shape, "constrain_increment result", finite=False)
        if not np.all(np.isfinite(delta)):
            fail("nonfinite_increment")

        alpha = 1.0
        iteration_inadmissible = 0
        attempted = 0
        accepted = False
        for _ in range(max_backtracks + 1):
            if alpha < min_step:
                break
            attempted += 1
            with np.errstate(over="ignore", invalid="ignore"):
                trial = state_constraint(x + alpha * delta)
            if not is_admissible(trial):
                rejected_trials += 1
                inadmissible_trials += 1
                iteration_inadmissible += 1
            else:
                trial_r, trial_norm = evaluate(trial)
                if (np.isfinite(trial_norm)
                        and trial_norm <= (1 - sufficient_decrease * alpha) * norm):
                    # The only commit point for a trial and its residual.
                    x, r, norm = trial, trial_r, trial_norm
                    steps.append(float(alpha))
                    history.append(norm)
                    accepted = True
                    break
                rejected_trials += 1
            alpha *= reduction
        if not accepted:
            fail("inadmissible_trials" if attempted == iteration_inadmissible
                 else "backtracking_exhausted")
        if converged(norm):
            return x.copy(), report(True, "converged")

    fail("iteration_limit")
