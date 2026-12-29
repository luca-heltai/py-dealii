#ifndef PY_DEALII_SCALAR_SYSTEM_H
#define PY_DEALII_SCALAR_SYSTEM_H

#include "assembly/scalar_assembly.h"

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/sparse_matrix.h>

namespace py_dealii::assembly
{
  /**
   * Assemble a rank-two and rank-one form into a serial, full-size system.
   * The caller supplies closed constraints and a matching sparsity pattern,
   * for example from DoFTools::make_sparsity_pattern. The right-hand side
   * includes the lifting for inhomogeneous constraints.
   *
   * prepare_cell(values, cell) can sample discrete coefficients once per
   * cell. The two evaluators write pointwise outputs and return a status
   * using the callback contract of assemble_scalar_cell. Discard both
   * outputs if assembly throws.
   */
  template <int dim, typename Prepare, typename EvaluateMatrix, typename EvaluateRhs>
  void
  assemble_scalar_system(const dealii::DoFHandler<dim>       &dofs,
                         const dealii::Mapping<dim>          &mapping,
                         const dealii::Quadrature<dim>        &quadrature,
                         const dealii::AffineConstraints<double> &constraints,
                         const ScalarFormLayout             &bilinear,
                         const ScalarFormLayout             &linear,
                         const dealii::UpdateFlags            coefficient_flags,
                         Prepare                            &&prepare_cell,
                         EvaluateMatrix                     &&evaluate_matrix,
                         EvaluateRhs                        &&evaluate_rhs,
                         dealii::SparseMatrix<double>        &matrix,
                         dealii::Vector<double>              &rhs)
  {
    if (!constraints.is_closed() || matrix.m() != dofs.n_dofs() ||
        matrix.n() != dofs.n_dofs())
      throw std::invalid_argument("Expected closed constraints and a full-size matrix");
    if (bilinear.rank != 2 || linear.rank != 1)
      throw std::invalid_argument("A system requires one bilinear and one linear form");
    detail::validate<dim>(bilinear);
    detail::validate<dim>(linear);

    const auto &element = dofs.get_fe();
    dealii::FEValues<dim> values(mapping,
                                element,
                                quadrature,
                                scalar_update_flags(bilinear) |
                                  scalar_update_flags(linear) | coefficient_flags);
    std::vector<dealii::types::global_dof_index> indices(element.n_dofs_per_cell());
    ScalarCellTensor                            local_matrix, local_rhs;
    matrix = 0;
    rhs.reinit(dofs.n_dofs());
    for (const auto &cell : dofs.active_cell_iterators())
      {
        values.reinit(cell);
        prepare_cell(values, cell);
        assemble_scalar_cell(values, bilinear, evaluate_matrix, local_matrix);
        assemble_scalar_cell(values, linear, evaluate_rhs, local_rhs);
        cell->get_dof_indices(indices);
        constraints.distribute_local_to_global(local_matrix.matrix,
                                               local_rhs.vector,
                                               indices,
                                               matrix,
                                               rhs,
                                               true);
      }
  }
} // namespace py_dealii::assembly

#endif
