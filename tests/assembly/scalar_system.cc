#include "assembly/scalar_system.h"

#include <deal.II/base/function_lib.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/numerics/vector_tools.h>

#include <cmath>
#include <iostream>

namespace
{
  using namespace dealii;
  using namespace py_dealii::assembly;

  void
  compare(const double actual, const double expected, const char *entry)
  {
    if (!(std::abs(actual - expected) < 1e-12))
      throw std::runtime_error(std::string(entry) + " mismatch: expected " +
                               std::to_string(expected) + ", got " +
                               std::to_string(actual));
  }

  class BoundaryValues : public Function<2>
  {
  public:
    double
    value(const Point<2> &point, const unsigned int = 0) const override
    {
      return 1 + point[0] + 2 * point[1];
    }
  };

  void
  check_system(const unsigned int degree)
  {
    Triangulation<2> mesh;
    GridGenerator::subdivided_hyper_cube(mesh, 2);
    // One refined corner creates hanging nodes on its two interior edges.
    mesh.begin_active()->set_refine_flag();
    mesh.execute_coarsening_and_refinement();

    const FE_Q<2>      element(degree);
    const MappingQ1<2> mapping;
    const QGauss<2>    quadrature(degree + 1);
    DoFHandler<2>      dofs(mesh);
    dofs.distribute_dofs(element);
    const auto n = dofs.n_dofs();

    AffineConstraints<double> constraints;
    DoFTools::make_hanging_node_constraints(dofs, constraints);
    if (constraints.n_constraints() == 0)
      throw std::runtime_error("The fixture must exercise hanging nodes");
    VectorTools::interpolate_boundary_values(mapping, dofs, 0,
                                            BoundaryValues{}, constraints);
    constraints.close();

    DynamicSparsityPattern dynamic_pattern(n, n);
    DoFTools::make_sparsity_pattern(dofs, dynamic_pattern, constraints, false);
    SparsityPattern pattern;
    pattern.copy_from(dynamic_pattern);
    SparseMatrix<double> matrix(pattern);
    Vector<double>       rhs;
    const std::vector<ScalarSlot> gradients{ScalarSlot::dx, ScalarSlot::dy};
    unsigned int                  prepared_cells = 0;
    assemble_scalar_system(dofs,
                           mapping,
                           quadrature,
                           constraints,
                           {2, gradients, gradients},
                           {1, {ScalarSlot::value}, {}},
                           update_quadrature_points,
                           [&](const auto &, const auto &) { ++prepared_cells; },
                           [](const auto, double *out) {
                             out[0] = out[3] = 1;
                             out[1] = out[2] = 0;
                             return 0;
                           },
                           [&](const auto q, double *out) {
                             // Only the matrix contributes to the correction
                             // of this homogeneous Laplace right-hand side.
                             out[0] = 0;
                             return 0;
                           },
                           matrix,
                           rhs);
    compare(prepared_cells, mesh.n_active_cells(), "prepared-cell count");
    compare(matrix.m(), n, "full-size matrix rows");
    compare(rhs.size(), n, "full-size vector entries");

    // Assemble the unconstrained matrix by direct FEValues loops.
    FullMatrix<double> raw(n, n);
    FEValues<2>        values(mapping, element, quadrature,
                              update_gradients | update_JxW_values);
    std::vector<types::global_dof_index> indices(element.n_dofs_per_cell());
    for (const auto &cell : dofs.active_cell_iterators())
      {
        values.reinit(cell);
        cell->get_dof_indices(indices);
        for (const auto q : values.quadrature_point_indices())
          for (unsigned int i = 0; i < indices.size(); ++i)
            for (unsigned int j = 0; j < indices.size(); ++j)
              raw(indices[i], indices[j]) += values.JxW(q) *
                (values.shape_grad(i, q) * values.shape_grad(j, q));
      }

    // Build the injection C by distributing each free basis vector and
    // subtracting the vector g of prescribed data. Compare the free entries
    // against C^T A C and -C^T A g without using the runtime's scatter path.
    Vector<double> lifting(n), applied_lifting(n);
    constraints.distribute(lifting);
    raw.vmult(applied_lifting, lifting);
    std::vector<types::global_dof_index> free;
    std::vector<Vector<double>>          directions;
    for (types::global_dof_index i = 0; i < n; ++i)
      if (!constraints.is_constrained(i))
        {
          free.push_back(i);
          Vector<double> direction(n);
          direction(i) = 1;
          constraints.distribute(direction);
          direction -= lifting;
          directions.push_back(std::move(direction));
        }
    if (free.empty())
      throw std::runtime_error("The fixture needs free degrees of freedom");

    Vector<double> applied(n);
    for (std::size_t j = 0; j < free.size(); ++j)
      {
        raw.vmult(applied, directions[j]);
        for (std::size_t i = 0; i < free.size(); ++i)
          compare(matrix.el(free[i], free[j]), directions[i] * applied,
                  "constrained matrix");
        compare(rhs(free[j]), -(directions[j] * applied_lifting),
                "inhomogeneous lifting");
      }
  }
} // namespace

int
main()
{
  try
    {
      check_system(1);
      check_system(2);
    }
  catch (const std::exception &error)
    {
      std::cerr << error.what() << '\n';
      return 1;
    }
}
