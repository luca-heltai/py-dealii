#ifndef PY_DEALII_CELL_ASSEMBLY_H
#define PY_DEALII_CELL_ASSEMBLY_H

#include <deal.II/fe/fe_values.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/vector.h>

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace py_dealii::assembly
{
  enum class ScalarSlot
  {
    value,
    dx,
    dy,
    dz
  };

  struct BasisSlot
  {
    unsigned int                component;
    std::optional<unsigned int> axis;

    static BasisSlot
    value(const unsigned int component)
    {
      return {component, std::nullopt};
    }

    static BasisSlot
    gradient(const unsigned int component, const unsigned int axis)
    {
      return {component, axis};
    }
  };

  template <typename Slot>
  struct BasicCellFormLayout
  {
    unsigned int      rank;
    std::vector<Slot> test_slots;
    std::vector<Slot> trial_slots;
  };

  using ScalarFormLayout = BasicCellFormLayout<ScalarSlot>;
  using CellFormLayout   = BasicCellFormLayout<BasisSlot>;

  namespace detail
  {
    inline std::optional<unsigned int>
    derivative_axis(const ScalarSlot slot)
    {
      switch (slot)
        {
          case ScalarSlot::value:
            return std::nullopt;
          case ScalarSlot::dx:
            return 0;
          case ScalarSlot::dy:
            return 1;
          case ScalarSlot::dz:
            return 2;
          default:
            throw std::invalid_argument("Invalid scalar basis slot");
        }
    }

    inline std::optional<unsigned int>
    derivative_axis(const BasisSlot &slot)
    {
      return slot.axis;
    }

    template <int dim, typename Slot>
    void
    validate(const BasicCellFormLayout<Slot> &form)
    {
      if (form.rank > 2 || form.test_slots.empty() != (form.rank == 0) ||
          form.trial_slots.empty() != (form.rank < 2))
        throw std::invalid_argument("Basis slots do not match the form rank");

      for (const auto *slots : {&form.test_slots, &form.trial_slots})
        for (const auto &slot : *slots)
          if (const auto axis = derivative_axis(slot); axis && *axis >= dim)
            throw std::invalid_argument("Basis derivative axis exceeds cell dimension");
    }

    inline void
    validate_components(const ScalarFormLayout &, const unsigned int n_components)
    {
      if (n_components != 1)
        throw std::invalid_argument("Scalar assembly requires a scalar finite element");
    }

    inline void
    validate_components(const CellFormLayout &form, const unsigned int n_components)
    {
      for (const auto *slots : {&form.test_slots, &form.trial_slots})
        for (const auto &slot : *slots)
          if (slot.component >= n_components)
            throw std::invalid_argument("Basis component exceeds element value shape");
    }

    template <int dim>
    double
    sample(const dealii::FEValuesBase<dim> &values,
           const unsigned int              dof,
           const unsigned int              q,
           const ScalarSlot                slot)
    {
      if (const auto axis = derivative_axis(slot))
        return values.shape_grad(dof, q)[*axis];
      return values.shape_value(dof, q);
    }

    template <int dim>
    double
    sample(const dealii::FEValuesBase<dim> &values,
           const unsigned int              dof,
           const unsigned int              q,
           const BasisSlot                &slot)
    {
      if (slot.axis)
        return values.shape_grad_component(dof, q, slot.component)[*slot.axis];
      return values.shape_value_component(dof, q, slot.component);
    }
  } // namespace detail

  /**
   * Return the basis and integration data required by this form. Add any
   * coefficient and coordinate flags before constructing FEValues.
   */
  template <typename Slot>
  dealii::UpdateFlags
  basis_update_flags(const BasicCellFormLayout<Slot> &form)
  {
    auto flags = dealii::update_JxW_values;
    for (const auto *slots : {&form.test_slots, &form.trial_slots})
      for (const auto &slot : *slots)
        flags |= (detail::derivative_axis(slot) ? dealii::update_gradients :
                                                 dealii::update_values);
    return flags;
  }

  /**
   * A cell result and reusable quadrature scratch storage. Pass a separate
   * instance to each concurrent cell loop.
   */
  class CellTensor
  {
  public:
    double                     functional = 0.0;
    dealii::Vector<double>     vector;
    dealii::FullMatrix<double> matrix;

  private:
    std::vector<double> point_result;
    std::vector<double> test_values;
    std::vector<double> trial_values;

    template <int dim, typename Slot, typename Evaluate>
    friend void assemble_cell(const dealii::FEValuesBase<dim> &,
                              const BasicCellFormLayout<Slot> &,
                              Evaluate &&,
                              CellTensor &);
  };

  /**
   * Assemble one rank-zero, rank-one or rank-two tensor on a reinitialized
   * FEValues object. Rank two uses the same element for test and trial.
   *
   * Call evaluate(q, out) exactly once for each quadrature point, in FEValues
   * order. A successful callback writes every output slot and returns zero.
   * For rank two, out holds a row-major array with test slots as rows.
   * Nonzero status raises an exception with the failing point index before
   * reading any outputs at that point. On failure discard the cell result.
   */
  template <int dim, typename Slot, typename Evaluate>
  void
  assemble_cell(const dealii::FEValuesBase<dim> &values,
                const BasicCellFormLayout<Slot> &form,
                Evaluate                      &&evaluate,
                CellTensor                     &result)
  {
    detail::validate<dim>(form);
    detail::validate_components(form, values.get_fe().n_components());

    const unsigned int n_dofs = values.get_fe().n_dofs_per_cell();
    const auto n_test = form.test_slots.size(), n_trial = form.trial_slots.size();

    result.functional = 0.0;
    result.vector.reinit(form.rank == 1 ? n_dofs : 0);
    result.matrix.reinit(form.rank == 2 ? n_dofs : 0,
                         form.rank == 2 ? n_dofs : 0);
    result.point_result.resize(form.rank == 0 ? 1 :
                                               n_test * (form.rank == 2 ? n_trial : 1));
    result.test_values.resize(n_dofs * n_test);
    result.trial_values.resize(n_trial);

    for (const auto q : values.quadrature_point_indices())
      {
        const int status = evaluate(q, result.point_result.data());
        if (status != 0)
          throw std::runtime_error("Pointwise kernel failed at quadrature point " +
                                   std::to_string(q) + " with status " +
                                   std::to_string(status));

        const double weight = values.JxW(q);
        if (form.rank == 0)
          {
            result.functional += weight * result.point_result[0];
            continue;
          }

        for (unsigned int i = 0; i < n_dofs; ++i)
          for (std::size_t row = 0; row < n_test; ++row)
            result.test_values[i * n_test + row] =
              detail::sample(values, i, q, form.test_slots[row]);

        if (form.rank == 1)
          {
            for (unsigned int i = 0; i < n_dofs; ++i)
              for (std::size_t row = 0; row < n_test; ++row)
                result.vector(i) += weight * result.test_values[i * n_test + row] *
                                    result.point_result[row];
            continue;
          }

        for (unsigned int j = 0; j < n_dofs; ++j)
          {
            for (std::size_t col = 0; col < n_trial; ++col)
              result.trial_values[col] =
                detail::sample(values, j, q, form.trial_slots[col]);
            for (std::size_t row = 0; row < n_test; ++row)
              {
                double action = 0.0;
                for (std::size_t col = 0; col < n_trial; ++col)
                  action += result.point_result[row * n_trial + col] *
                            result.trial_values[col];
                for (unsigned int i = 0; i < n_dofs; ++i)
                  result.matrix(i, j) += weight * result.test_values[i * n_test + row] *
                                         action;
              }
          }
      }
  }
} // namespace py_dealii::assembly

#endif
