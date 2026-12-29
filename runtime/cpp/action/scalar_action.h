#ifndef PY_DEALII_SCALAR_ACTION_H
#define PY_DEALII_SCALAR_ACTION_H

#include "assembly/scalar_assembly.h"

#include <algorithm>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/lac/affine_constraints.h>

namespace py_dealii::action {
/** Reusable cell scratch; no local or global matrix is constructed. */
struct ScalarActionScratch {
  dealii::Vector<double> local_result;
  std::vector<double> direction_slots;
  std::vector<double> point_result;
};

/**
 * Apply a directional form on reinitialized scalar FEValues. The rank-two
 * layout supplies the ordered test and direction (trial) slots from P07.
 * evaluate(q, direction_slots, out) writes one coefficient per test slot,
 * i.e. D B(direction), and returns zero on success. It is called exactly once
 * per point in FEValues order. Coefficients/state are separate from direction.
 * Discard the result on failure, as for assemble_scalar_cell.
 */
template <int dim, typename Evaluate>
void apply_scalar_cell(const dealii::FEValuesBase<dim> &values,
                       const assembly::ScalarFormLayout &form,
                       const dealii::Vector<double> &local_direction,
                       Evaluate &&evaluate, ScalarActionScratch &scratch) {
  assembly::detail::validate<dim>(form);
  if (form.rank != 2 || values.get_fe().n_components() != 1)
    throw std::invalid_argument(
        "Scalar action requires a rank-two scalar layout");
  const auto n = values.get_fe().n_dofs_per_cell();
  if (local_direction.size() != n)
    throw std::invalid_argument("Direction size does not match the cell");
  scratch.local_result.reinit(n);
  scratch.direction_slots.resize(form.trial_slots.size());
  scratch.point_result.resize(form.test_slots.size());
  for (const auto q : values.quadrature_point_indices()) {
    std::fill(scratch.direction_slots.begin(), scratch.direction_slots.end(),
              0.0);
    for (unsigned int j = 0; j < n; ++j)
      for (std::size_t col = 0; col < form.trial_slots.size(); ++col)
        scratch.direction_slots[col] +=
            local_direction(j) *
            assembly::detail::sample(values, j, q, form.trial_slots[col]);
    const int status =
        evaluate(q, scratch.direction_slots, scratch.point_result.data());
    if (status != 0)
      throw std::runtime_error(
          "Directional kernel failed at quadrature point " + std::to_string(q) +
          " with status " + std::to_string(status));
    for (unsigned int i = 0; i < n; ++i)
      for (std::size_t row = 0; row < form.test_slots.size(); ++row)
        scratch.local_result(i) +=
            values.JxW(q) *
            assembly::detail::sample(values, i, q, form.test_slots[row]) *
            scratch.point_result[row];
  }
}

/**
 * Serial full-size action C^T A C on free entries, zero on constrained entries.
 * Copy the supplied closed state constraints and remove inhomogeneities:
 * prescribed values never enter an increment, while hanging-node relations
 * are retained. Ignore constrained source entries; the free entries define
 * the direction. Source and destination may alias. No lifting or artificial
 * constrained-row diagonal is applied. No sparse matrix is allocated.
 *
 * prepare_cell(values, cell) and coefficient_flags follow P07's interface.
 * The caller supplies the same mapping and quadrature as assembly. The
 * callback follows apply_scalar_cell. Discard destination on callback failure.
 */
template <int dim, typename Prepare, typename Evaluate>
void apply_scalar_action(
    const dealii::DoFHandler<dim> &dofs, const dealii::Mapping<dim> &mapping,
    const dealii::Quadrature<dim> &quadrature,
    const dealii::AffineConstraints<double> &state_constraints,
    const assembly::ScalarFormLayout &form,
    const dealii::UpdateFlags coefficient_flags, Prepare &&prepare_cell,
    Evaluate &&evaluate, const dealii::Vector<double> &source,
    dealii::Vector<double> &destination) {
  assembly::detail::validate<dim>(form);
  if (form.rank != 2 || dofs.get_fe().n_components() != 1 ||
      !state_constraints.is_closed() || source.size() != dofs.n_dofs())
    throw std::invalid_argument("Expected scalar rank-two form, closed "
                                "constraints and full-size direction");
  dealii::AffineConstraints<double> increments;
  increments.copy_from(state_constraints);
  for (const auto &line : state_constraints.get_lines())
    increments.set_inhomogeneity(line.index, 0.0);
  dealii::Vector<double> direction(source);
  increments.distribute(direction);
  destination.reinit(dofs.n_dofs());

  dealii::FEValues<dim> values(mapping, dofs.get_fe(), quadrature,
                               assembly::scalar_update_flags(form) |
                                   coefficient_flags);
  std::vector<dealii::types::global_dof_index> indices(
      dofs.get_fe().n_dofs_per_cell());
  dealii::Vector<double> local_direction(indices.size());
  ScalarActionScratch scratch;
  for (const auto &cell : dofs.active_cell_iterators()) {
    values.reinit(cell);
    prepare_cell(values, cell);
    cell->get_dof_indices(indices);
    for (unsigned int j = 0; j < indices.size(); ++j)
      local_direction(j) = direction(indices[j]);
    apply_scalar_cell(values, form, local_direction, evaluate, scratch);
    increments.distribute_local_to_global(scratch.local_result, indices,
                                          destination);
  }
}
} // namespace py_dealii::action

#endif
