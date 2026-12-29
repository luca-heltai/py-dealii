#ifndef PY_DEALII_SCALAR_ASSEMBLY_H
#define PY_DEALII_SCALAR_ASSEMBLY_H

#include "assembly/cell_assembly.h"

#include <utility>

namespace py_dealii::assembly
{
  using ScalarCellTensor = CellTensor;

  inline dealii::UpdateFlags
  scalar_update_flags(const ScalarFormLayout &form)
  {
    return basis_update_flags(form);
  }

  template <int dim, typename Evaluate>
  void
  assemble_scalar_cell(const dealii::FEValuesBase<dim> &values,
                       const ScalarFormLayout         &form,
                       Evaluate                      &&evaluate,
                       ScalarCellTensor              &result)
  {
    assemble_cell(values, form, std::forward<Evaluate>(evaluate), result);
  }
} // namespace py_dealii::assembly

#endif
