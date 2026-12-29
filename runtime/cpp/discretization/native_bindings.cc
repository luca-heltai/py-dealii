#include "native_types.h"
#include "kernel/assembly_bindings.h"

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q1.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <memory>
#include <stdexcept>

namespace nb = nanobind;

NB_MODULE(_native, module)
{
  using py_dealii::DofLayout;
  using py_dealii::Element;
  using py_dealii::Mesh;
  using Mapping = dealii::MappingQ1<2>;
  using ScalarElement = dealii::FE_Q<2>;
  using SystemElement = dealii::FESystem<2>;

  nb::class_<Mesh>(module, "Triangulation", nb::is_weak_referenceable())
    .def(nb::init<>())
    .def_prop_ro("dim", [](const Mesh &) { return 2; })
    .def_prop_ro("spacedim", [](const Mesh &) { return 2; })
    .def_prop_ro("generation", &Mesh::generation)
    .def("generate_unit_square", &Mesh::generate_unit_square,
         nb::arg("nx") = 1, nb::arg("ny") = 1, nb::kw_only(),
         nb::arg("colorize") = false)
    .def("refine_global", &Mesh::refine_global)
    .def("n_active_cells", [](const Mesh &mesh) {
      return mesh.native().n_active_cells();
    })
    .def("boundary_ids", &Mesh::boundary_ids);

  nb::class_<Mapping>(module, "MappingQ1")
    .def(nb::init<>())
    .def_prop_ro("dim", [](const Mapping &) { return 2; })
    .def_prop_ro("spacedim", [](const Mapping &) { return 2; });

  nb::class_<Element>(module, "FiniteElement", nb::is_weak_referenceable())
    .def_prop_ro("degree", [](const Element &fe) { return fe.degree; })
    .def_prop_ro("n_components", [](const Element &fe) {
      return fe.n_components();
    })
    .def("n_dofs_per_cell", [](const Element &fe) {
      return fe.n_dofs_per_cell();
    });

  nb::class_<ScalarElement, Element>(module, "FE_Q")
    .def(nb::new_([](const unsigned int degree) {
      if (degree == 0)
        throw std::invalid_argument("FE_Q needs a positive degree");
      return std::make_unique<ScalarElement>(degree);
    }), nb::arg("degree"));

  nb::class_<SystemElement, Element>(module, "FESystem")
    .def(nb::new_([](const ScalarElement &base, const unsigned int multiplicity) {
      if (multiplicity == 0)
        throw std::invalid_argument("FESystem needs a positive multiplicity");
      return std::make_unique<SystemElement>(base, multiplicity);
    }), nb::arg("base_element"), nb::arg("multiplicity"));

  nb::class_<DofLayout>(module, "DoFHandler")
    .def(nb::init<std::shared_ptr<Mesh>>(), nb::arg("triangulation"))
    .def_prop_ro("triangulation", &DofLayout::triangulation)
    .def_prop_ro("finite_element", &DofLayout::finite_element)
    .def_prop_ro("layout_generation", &DofLayout::layout_generation)
    .def("distribute_dofs", &DofLayout::distribute_dofs, nb::arg("element"))
    .def("n_dofs", [](const DofLayout &layout) { return layout.native().n_dofs(); });
  py_dealii::register_assembly(module);
}
