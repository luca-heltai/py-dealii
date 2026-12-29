#include "assembly/scalar_system.h"
#include "linear/serial_system.h"

#include <deal.II/base/function.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/numerics/vector_tools_boundary.h>

#include <cmath>
#include <iostream>

namespace
{
  using namespace dealii;
  using namespace py_dealii::assembly;
  using namespace py_dealii::linear;

  void
  require(const bool condition, const char *description)
  {
    if (!condition)
      throw std::runtime_error(description);
  }

  class AffineSolution : public Function<2>
  {
  public:
    double
    value(const Point<2> &point, const unsigned int = 0) const override
    {
      return 1 + point[0] + 2 * point[1];
    }
  };

  void
  check_poisson(const unsigned int degree)
  {
    Triangulation<2> mesh;
    GridGenerator::subdivided_hyper_cube(mesh, 2);
    mesh.begin_active()->set_refine_flag();
    mesh.execute_coarsening_and_refinement();

    const FE_Q<2>      element(degree);
    const MappingQ1<2> mapping;
    const QGauss<2>    quadrature(degree + 1);
    DoFHandler<2>      dofs(mesh);
    dofs.distribute_dofs(element);

    AffineConstraints<double> constraints;
    DoFTools::make_hanging_node_constraints(dofs, constraints);
    const auto hanging = constraints.n_constraints();
    const AffineSolution expected;
    VectorTools::interpolate_boundary_values(mapping, dofs, 0, expected,
                                             constraints);
    constraints.close();
    require(hanging > 0 && constraints.n_constraints() < dofs.n_dofs(),
            "The fixture must exercise hanging and free degrees of freedom");

    DynamicSparsityPattern dynamic_pattern(dofs.n_dofs());
    DoFTools::make_sparsity_pattern(dofs, dynamic_pattern, constraints, false);
    SparsityPattern pattern;
    pattern.copy_from(dynamic_pattern);
    SparseMatrix<double> matrix(pattern);
    Vector<double>       rhs;
    const std::vector<ScalarSlot> gradient{ScalarSlot::dx, ScalarSlot::dy};
    assemble_scalar_system(dofs, mapping, quadrature, constraints,
                           {2, gradient, gradient}, {1, {ScalarSlot::value}, {}},
                           update_default,
                           [](const auto &, const auto &) {},
                           [](const auto, double *out) {
                             out[0] = out[3] = 1;
                             out[1] = out[2] = 0;
                             return 0;
                           },
                           [](const auto, double *out) {
                             out[0] = 0;
                             return 0;
                           },
                           matrix, rhs);

    Vector<double> solution(1);
    solution[0] = 9;
    bool unknown_backend_rejected = false;
    try
      {
        solve_serial(matrix, rhs, constraints, "unknown", solution);
      }
    catch (const std::invalid_argument &)
      {
        unknown_backend_rejected = true;
      }
    require(unknown_backend_rejected && solution.size() == 1 && solution[0] == 9,
            "An unsupported backend must preserve the input solution");

#ifdef DEAL_II_WITH_UMFPACK
    const auto report = solve_serial(matrix, rhs, constraints, "umfpack", solution);
    require(report.termination == LinearTermination::solved &&
              report.residual_norm && *report.residual_norm < 1e-12,
            "The assembled Poisson system must solve to roundoff");
    require(solution.size() == dofs.n_dofs(), "Expected the reconstructed field");
    const auto points = DoFTools::map_dofs_to_support_points(mapping, dofs);
    for (const auto &[index, point] : points)
      require(std::abs(solution[index] - expected.value(point)) < 1e-12,
              "The reconstructed Poisson solution must equal the affine field");

    matrix = 0;
    bool singular_system_rejected = false;
    try
      {
        solve_serial(matrix, rhs, constraints, "umfpack", solution);
      }
    catch (const LinearSolveError &error)
      {
        singular_system_rejected =
          error.report.termination == LinearTermination::factorization_failed &&
          !error.report.residual_norm;
      }
    require(singular_system_rejected, "Expected a report for failed factorization");
    for (const auto &[index, point] : points)
      require(std::abs(solution[index] - expected.value(point)) < 1e-12,
              "A failed factorization must preserve the previously accepted solution");
#else
    bool unavailable_backend_rejected = false;
    try
      {
        solve_serial(matrix, rhs, constraints, "umfpack", solution);
      }
    catch (const LinearSolveError &error)
      {
        unavailable_backend_rejected =
          error.report.termination == LinearTermination::backend_unavailable &&
          !error.report.residual_norm;
      }
    require(unavailable_backend_rejected && solution.size() == 1 && solution[0] == 9,
            "Missing UMFPACK must be reported without changing the solution");
#endif
  }
} // namespace

int
main()
{
  try
    {
      check_poisson(1);
      check_poisson(2);
    }
  catch (const std::exception &error)
    {
      std::cerr << error.what() << '\n';
      return 1;
    }
}
