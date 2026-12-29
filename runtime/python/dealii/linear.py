"""Solve serial linear variational problems with deal.II."""

import ufl
from ufl.equation import Equation

from .assembly import assemble_system
from .model import Function
from .model.objects import _native
from .nonlinear import SolveReport


class LinearSolveError(RuntimeError):
    """A failed serial solve and its numerical diagnostics."""

    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def solve(equation, u, bcs=(), *, quadrature=None, backend="umfpack",
          cache_dir=None, compiler="c++"):
    """Assemble and solve a scalar linear variational equation.

    Update the supplied function only after a successful solve. The residual
    in the report is the Euclidean norm for the constrained algebraic system.
    """
    if not isinstance(equation, Equation) or not isinstance(u, Function):
        raise TypeError("Expected a UFL equation and a deal.II Function")
    a, L = equation.lhs, equation.rhs
    if not isinstance(a, ufl.Form) or not isinstance(L, ufl.Form):
        raise ValueError("This solver expects a bilinear form equal to a linear form")
    if len(a.arguments()) != 2 or len(L.arguments()) != 1:
        raise ValueError("This solver expects a bilinear form equal to a linear form")
    if any(arg.ufl_function_space() is not u.function_space
           for arg in (*a.arguments(), *L.arguments())):
        raise ValueError("All form arguments must use the solution function's space")

    system = assemble_system(
        a, L, bcs, quadrature=quadrature, cache_dir=cache_dir, compiler=compiler,
    )
    status, values, residual, message = _native().solve_serial(
        system.matrix, system.rhs.tolist(), system.constraints, backend,
    )
    converged = status == "solved"
    report = SolveReport(
        converged=converged,
        iterations=int(converged),
        residual_history=() if residual is None else (residual,),
        step_lengths=(),
        termination_reason=status,
        residual_evaluations=int(residual is not None),
        tangent_evaluations=0,
        linear_solves=1,
        rejected_trials=0,
        inadmissible_trials=0,
    )
    if not converged:
        raise LinearSolveError(message, report)
    u.assign(values)
    return report
