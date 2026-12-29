#ifndef PY_DEALII_SERIAL_SYSTEM_H
#define PY_DEALII_SERIAL_SYSTEM_H

#include <deal.II/base/config.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <cmath>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace py_dealii::linear
{
  enum class LinearTermination
  {
    solved,
    backend_unavailable,
    factorization_failed,
    solve_failed,
    non_finite_result
  };

  struct LinearSolveReport
  {
    LinearTermination     termination;
    std::optional<double> residual_norm;
  };

  class LinearSolveError : public std::runtime_error
  {
  public:
    LinearSolveError(const char *message, const LinearSolveReport report)
      : std::runtime_error(message)
      , report(report)
    {}

    const LinearSolveReport report;
  };

  /**
   * Solve an assembled full-size serial system. Report the algebraic L2
   * residual before applying constraints. Store the reconstructed field in
   * solution only after both solution and constraint distribution succeed.
   */
  inline LinearSolveReport
  solve_serial(const dealii::SparseMatrix<double>      &matrix,
               const dealii::Vector<double>            &rhs,
               const dealii::AffineConstraints<double> &constraints,
               const std::string_view                   backend,
               dealii::Vector<double>                  &solution)
  {
    if (backend != "umfpack")
      throw std::invalid_argument("Unsupported serial linear solver. Select 'umfpack'.");
    if (matrix.m() == 0 || matrix.m() != matrix.n() || matrix.m() != rhs.size())
      throw std::invalid_argument("Expected a nonempty square matrix and matching RHS");
    if (!constraints.is_closed())
      throw std::invalid_argument("The system constraints must be closed");

#ifdef DEAL_II_WITH_UMFPACK
    dealii::SparseDirectUMFPACK inverse;
    dealii::Vector<double>      candidate(rhs);
    auto                        failure = LinearTermination::factorization_failed;
    try
      {
        inverse.initialize(matrix);
        failure = LinearTermination::solve_failed;
        inverse.solve(candidate);
      }
    catch (const dealii::ExceptionBase &error)
      {
        throw LinearSolveError(error.what(), {failure, std::nullopt});
      }
    dealii::Vector<double> residual(rhs.size());
    const double residual_norm = matrix.residual(residual, candidate, rhs);
    if (!std::isfinite(residual_norm))
      throw LinearSolveError("The linear solve produced a non-finite residual",
                             {LinearTermination::non_finite_result, std::nullopt});

    constraints.distribute(candidate);
    for (const double value : candidate)
      if (!std::isfinite(value))
        throw LinearSolveError("The reconstructed solution contains a non-finite value",
                               {LinearTermination::non_finite_result, residual_norm});
    solution.swap(candidate);
    return {LinearTermination::solved, residual_norm};
#else
    (void)solution;
    throw LinearSolveError("This deal.II build has no UMFPACK support",
                           {LinearTermination::backend_unavailable, std::nullopt});
#endif
  }
} // namespace py_dealii::linear

#endif
