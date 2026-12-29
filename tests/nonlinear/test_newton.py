"""Independent global equations: no native assembly or material kernels."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from dealii.nonlinear import NewtonSolveError, newton_solve


def quadratic(x):
    return x**2 - 2


def quadratic_tangent(x):
    return np.diag(2 * x)


def test_quadratic_backtracking_and_immutable_report():
    initial = np.array([0.1])
    result, report = newton_solve(initial, quadratic, quadratic_tangent)
    np.testing.assert_allclose(result, np.sqrt(2), atol=1e-10)
    np.testing.assert_array_equal(initial, [0.1])
    assert report.converged and report.termination_reason == "converged"
    assert report.step_lengths[0] == 0.125
    assert report.rejected_trials >= 3
    assert report.inadmissible_trials == 0
    assert report.iterations == len(report.step_lengths)
    assert len(report.residual_history) == report.iterations + 1
    assert report.tangent_evaluations == report.linear_solves == report.iterations
    assert report.residual_evaluations == report.iterations + report.rejected_trials + 1
    for before, after, alpha in zip(report.residual_history, report.residual_history[1:],
                                     report.step_lengths):
        assert after <= (1 - 1e-4 * alpha) * before
    with pytest.raises(FrozenInstanceError):
        report.iterations = 10
    with pytest.raises(TypeError):
        report.residual_history[0] = 0
    values = [1.0, 0.0]
    copy = replace(report, residual_history=values)
    values[0] = 99
    assert copy.residual_history == (1.0, 0.0)
    result[:] = -20
    assert report.residual_history[-1] < 1e-8


def test_coupled_nonsymmetric_system():
    # Sum = 3 and product = 2 give the known root (1, 2).
    def residual(x):
        a, b = x
        return [a + b - 3, a * b - 2]

    def tangent(x):
        a, b = x
        return [[1, 1], [b, a]]

    result, report = newton_solve([0.5, 2.5], residual, tangent)
    np.testing.assert_allclose(result, [1, 2], atol=1e-9)
    assert report.converged


def test_inadmissible_determinant_checked_before_log_residual():
    checked = []
    evaluated = []

    def admissible(x):
        # A simple independent F = diag(x, 1) fixture, not hyperelastic assembly.
        checked.append(x[0])
        return np.linalg.det(np.diag([x[0], 1.0])) > 0

    def residual(x):
        assert checked[-1] == x[0]
        assert x[0] > 0
        evaluated.append(x[0])
        return np.log(x)

    with np.errstate(divide="raise", invalid="raise"):
        result, report = newton_solve([4.0], residual, lambda x: [[1 / x[0]]],
                                      admissible=admissible)
    np.testing.assert_allclose(result, [1.0], atol=1e-9)
    assert checked[1] < 0  # full Newton step crosses det(F) = 0
    assert all(value > 0 for value in evaluated)
    assert report.step_lengths[0] == 0.5
    assert report.inadmissible_trials >= 1
    assert report.residual_evaluations == len(evaluated)


def test_constraints_free_norm_and_custom_global_linear_solve():
    states = []
    corrections = []

    def constrain_state(x):
        return [3.0, x[1], 0.5 * (3.0 + x[1])]

    def residual(x):
        np.testing.assert_allclose(x[[0, 2]], [3.0, 0.5 * (3.0 + x[1])])
        states.append(x.copy())
        return [123.0, x[1] ** 2 - 2, -321.0]  # constrained reactions stay nonzero

    def linear_solve(matrix, rhs):
        # Condense to the single free DoF, then return a full-size correction.
        return [77.0, rhs[1] / matrix[1, 1], 88.0]

    def constrain_increment(x, delta):
        corrections.append(delta.copy())
        return [0, delta[1], 0.5 * delta[1]]

    initial = np.array([-100.0, 0.1, -100.0])
    result, report = newton_solve(
        initial, residual, lambda x: np.diag([1, 2 * x[1], 1]),
        linear_solve=linear_solve, constrain_state=constrain_state,
        constrain_increment=constrain_increment, residual_norm=lambda r: abs(r[1]),
    )
    np.testing.assert_allclose(result, [3, np.sqrt(2), (3 + np.sqrt(2)) / 2], atol=1e-9)
    np.testing.assert_array_equal(initial, [-100, 0.1, -100])
    assert report.converged and report.step_lengths[0] < 1
    assert len(corrections) == report.iterations


@pytest.mark.parametrize("max_iterations", [0, 1])
def test_iteration_limit_preserves_last_accepted_solution(max_iterations):
    initial = np.array([2.0])
    with pytest.raises(NewtonSolveError) as caught:
        newton_solve(initial, quadratic, quadratic_tangent, max_iterations=max_iterations)
    error = caught.value
    assert error.report.termination_reason == "iteration_limit"
    assert not error.report.converged
    assert error.report.iterations == max_iterations
    expected = [2.0] if max_iterations == 0 else [1.5]
    np.testing.assert_array_equal(error.solution, expected)
    np.testing.assert_array_equal(initial, [2.0])
    assert error.report.residual_history[-1] == abs(quadratic(error.solution)[0])
    with pytest.raises(ValueError):
        error.solution[0] = -1
    with pytest.raises(ValueError):
        error.solution.setflags(write=True)


@pytest.mark.parametrize("options, trials", [({"max_backtracks": 2}, 3),
                                             ({"min_step": 0.3}, 2)])
def test_exhausted_decrease_rejects_all_trials(options, trials):
    evaluated = []

    def residual(x):
        evaluated.append(x[0])
        return [1.0]

    with pytest.raises(NewtonSolveError) as caught:
        newton_solve([0.0], residual, lambda x: [[1.0]], **options)
    error = caught.value
    assert error.report.termination_reason == "backtracking_exhausted"
    assert error.report.rejected_trials == trials
    assert error.report.iterations == 0
    assert error.report.residual_history == (1.0,)
    assert error.report.step_lengths == ()
    np.testing.assert_array_equal(error.solution, [0.0])
    assert evaluated[:3] == [0, -1, -0.5]


def test_all_trials_inadmissible_without_residual_evaluation():
    evaluated = []

    def residual(x):
        evaluated.append(x[0])
        return x - 2

    with pytest.raises(NewtonSolveError) as caught:
        newton_solve([1.0], residual, lambda x: [[1.0]],
                     admissible=lambda x: x[0] <= 1, max_backtracks=3)
    error = caught.value
    assert evaluated == [1.0]
    assert error.report.termination_reason == "inadmissible_trials"
    assert error.report.inadmissible_trials == error.report.rejected_trials == 4
    assert error.report.residual_evaluations == 1
    np.testing.assert_array_equal(error.solution, [1.0])


def test_linear_failure_after_successful_update_keeps_that_update():
    def tangent(x):
        return [[2 * x[0]]] if x[0] == 2 else [[0.0]]

    with pytest.raises(NewtonSolveError) as caught:
        newton_solve([2.0], quadratic, tangent)
    error = caught.value
    assert isinstance(error.__cause__, np.linalg.LinAlgError)
    assert error.report.termination_reason == "linear_solve_failure"
    assert error.report.iterations == 1
    assert error.report.linear_solves == 2
    assert error.report.residual_history == (2.0, 0.25)
    np.testing.assert_array_equal(error.solution, [1.5])


def test_exhausted_backtracking_after_an_accepted_update():
    tangent_states = []

    def tangent(x):
        tangent_states.append(x[0])
        # A deliberately wrong second tangent proposes only uphill trials.
        return [[4.0]] if x[0] == 2 else [[-3.0]]

    with pytest.raises(NewtonSolveError) as caught:
        newton_solve([2.0], quadratic, tangent, max_backtracks=2)
    error = caught.value
    assert tangent_states == [2.0, 1.5]
    assert error.report.termination_reason == "backtracking_exhausted"
    assert error.report.iterations == 1
    assert error.report.step_lengths == (1.0,)
    assert error.report.residual_history == (2.0, 0.25)
    assert error.report.rejected_trials == 3
    np.testing.assert_array_equal(error.solution, [1.5])


def test_increment_callback_controls_actual_update():
    with pytest.raises(NewtonSolveError) as caught:
        newton_solve([0.0], lambda x: x - 1, lambda x: [[1.0]],
                     constrain_increment=lambda x, delta: delta / 2,
                     max_iterations=1)
    np.testing.assert_array_equal(caught.value.solution, [0.5])
    assert caught.value.report.residual_history == (1.0, 0.5)


def test_custom_linear_solver_accepts_opaque_matrix_and_readonly_rhs():
    token = object()

    def solve(matrix, rhs):
        assert matrix is token
        assert not rhs.flags.writeable
        return rhs / 2

    result, report = newton_solve([0.0], lambda x: 2 * x - 1, lambda x: token,
                                  linear_solve=solve, max_backtracks=0)
    np.testing.assert_array_equal(result, [0.5])
    assert report.iterations == 1


def test_default_norm_handles_large_finite_residual_without_squaring_overflow():
    result, report = newton_solve([0.0], lambda x: 1e200 * (x - 1),
                                  lambda x: [[1e200]])
    np.testing.assert_array_equal(result, [1.0])
    assert report.residual_history == (1e200, 0.0)


def test_already_converged_does_not_evaluate_tangent():
    def unused(x):
        pytest.fail("tangent must not be evaluated")

    result, report = newton_solve([1.0], lambda x: x - 1, unused, max_iterations=0)
    assert report.converged and report.iterations == 0
    assert report.residual_history == (0.0,)
    assert report.step_lengths == ()
    assert report.tangent_evaluations == report.linear_solves == 0
    np.testing.assert_array_equal(result, [1.0])


@pytest.mark.parametrize("options", [{"atol": 0.3, "rtol": 0},
                                    {"atol": 0, "rtol": 0.2}])
def test_user_tolerances(options):
    result, report = newton_solve([2.0], quadratic, quadratic_tangent, **options)
    assert report.iterations == 1
    np.testing.assert_array_equal(result, [1.5])


def test_initial_admissibility_precedes_residual_and_tangent():
    def unused(x):
        pytest.fail("must check admissibility first")

    with pytest.raises(NewtonSolveError) as caught:
        newton_solve([0.0], unused, unused, admissible=lambda x: x[0] > 0)
    assert caught.value.report.termination_reason == "initial_inadmissible"
    assert caught.value.report.residual_evaluations == 0
    assert caught.value.report.residual_history == ()


def test_nonfinite_trial_residual_backtracks():
    def residual(x):
        return [np.inf] if x[0] > 2 else quadratic(x)

    result, report = newton_solve([0.1], residual, quadratic_tangent)
    np.testing.assert_allclose(result, [np.sqrt(2)], atol=1e-9)
    assert report.rejected_trials >= 3
    assert report.inadmissible_trials == 0
    assert np.all(np.isfinite(report.residual_history))


@pytest.mark.parametrize("where", ["residual", "increment"])
def test_nonfinite_numerical_failure(where):
    with pytest.raises(NewtonSolveError) as caught:
        newton_solve([1.0], (lambda x: [np.nan]) if where == "residual" else quadratic,
                     quadratic_tangent,
                     linear_solve=(lambda a, b: [np.inf]) if where == "increment" else None)
    assert caught.value.report.termination_reason == f"nonfinite_{where}"
    np.testing.assert_array_equal(caught.value.solution, [1.0])


def test_callbacks_cannot_mutate_state_and_reused_residual_buffer_is_copied():
    buffer = np.empty(1)

    def residual(x):
        assert not x.flags.writeable
        with pytest.raises(ValueError):
            x.setflags(write=True)
        buffer[:] = x**2 - 2
        return buffer

    result, report = newton_solve([0.1], residual, quadratic_tangent)
    np.testing.assert_allclose(result, [np.sqrt(2)], atol=1e-9)
    buffer[:] = np.nan
    assert np.all(np.isfinite(report.residual_history))


def test_programming_errors_propagate_without_mutation():
    initial = np.array([1.0])
    error = RuntimeError("binding error")

    def broken(x):
        raise error

    with pytest.raises(RuntimeError) as caught:
        newton_solve(initial, broken, quadratic_tangent)
    assert caught.value is error
    np.testing.assert_array_equal(initial, [1.0])


@pytest.mark.parametrize("options", [
    {"atol": -1}, {"rtol": np.nan}, {"atol": 0, "rtol": 0},
    {"max_iterations": -1}, {"max_iterations": 1.5}, {"max_iterations": True},
    {"max_backtracks": -1}, {"max_backtracks": 0.5},
    {"reduction": 0}, {"reduction": 1}, {"reduction": np.nan},
    {"sufficient_decrease": 1}, {"min_step": 0}, {"min_step": 2},
])
def test_invalid_controls(options):
    with pytest.raises(ValueError):
        newton_solve([1.0], quadratic, quadratic_tangent, **options)


@pytest.mark.parametrize("initial", [[], [[1.0]], [np.inf], [1 + 2j]])
def test_invalid_initial_vectors(initial):
    with pytest.raises(ValueError):
        newton_solve(initial, quadratic, quadratic_tangent)


@pytest.mark.parametrize("callback, match", [
    ({"residual": lambda x: [1, 2]}, "shape"),
    ({"constrain_state": lambda x: [1, 2]}, "shape"),
    ({"constrain_increment": lambda x, d: [1, 2]}, "shape"),
    ({"linear_solve": lambda a, b: [1, 2]}, "shape"),
    ({"residual_norm": lambda r: -1}, "nonnegative"),
    ({"residual": None}, "callable"),
])
def test_invalid_callback_contract(callback, match):
    callbacks = {"residual": quadratic, "tangent": quadratic_tangent, **callback}
    with pytest.raises((ValueError, TypeError), match=match):
        newton_solve([1.0], **callbacks)
