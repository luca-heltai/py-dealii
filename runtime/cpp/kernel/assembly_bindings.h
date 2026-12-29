#ifndef PY_DEALII_ASSEMBLY_BINDINGS_H
#define PY_DEALII_ASSEMBLY_BINDINGS_H

#include <nanobind/nanobind.h>

namespace py_dealii
{
  void
  register_assembly(nanobind::module_ &module);
}

#endif
