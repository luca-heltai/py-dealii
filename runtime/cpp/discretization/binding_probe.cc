#include <deal.II/base/point.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#ifdef PY_DEALII_USE_NANOBIND
#  include <nanobind/nanobind.h>
#  include <nanobind/stl/array.h>
namespace binding = nanobind;
#else
#  include <pybind11/pybind11.h>
#  include <pybind11/stl.h>
namespace binding = pybind11;
#endif

#include <array>
#include <stdexcept>

#ifdef PY_DEALII_USE_NANOBIND
NB_MODULE(_binding_probe, module)
#else
PYBIND11_MODULE(_binding_probe, module)
#endif
{
  using Mesh = dealii::Triangulation<2>;
  using Mapping = dealii::MappingQ1<2>;
  using Element = dealii::FE_Q<2>;
  using Handler = dealii::DoFHandler<2>;

#ifdef PY_DEALII_USE_NANOBIND
  auto mesh =
    binding::class_<Mesh>(module, "Triangulation", binding::is_weak_referenceable());
#else
  auto mesh = binding::class_<Mesh>(module, "Triangulation");
#endif
  mesh.def(binding::init<>())
    .def("generate_unit_square", [](Mesh &tria) {
      if (tria.n_cells() != 0)
        throw std::invalid_argument("the triangulation must be empty");
      dealii::GridGenerator::hyper_cube(tria);
    })
    .def("refine_global", [](Mesh &tria, const unsigned int steps) {
      if (tria.n_cells() == 0)
        throw std::invalid_argument("the triangulation must contain cells");
      tria.refine_global(steps);
    })
    .def("n_active_cells", [](const Mesh &tria) { return tria.n_active_cells(); });

  binding::class_<Mapping>(module, "MappingQ1")
    .def(binding::init<>())
    .def("map_on_first_cell",
         [](const Mapping &mapping,
            const Mesh &tria,
            const double x,
            const double y) {
           if (tria.n_active_cells() == 0)
             throw std::invalid_argument("the triangulation must contain cells");
           const auto point = mapping.transform_unit_to_real_cell(
             tria.begin_active(), dealii::Point<2>(x, y));
           return std::array<double, 2>{point[0], point[1]};
         });

  binding::class_<Element>(module, "FE_Q")
    .def(binding::init<unsigned int>())
    .def("n_dofs_per_cell", [](const Element &fe) {
      return fe.n_dofs_per_cell();
    });

  binding::class_<Handler>(module, "DoFHandler")
    .def(binding::init<const Mesh &>(), binding::keep_alive<1, 2>())
    .def("distribute_dofs", [](Handler &handler, const Element &fe) {
      handler.distribute_dofs(fe);
    })
    .def("n_dofs", [](const Handler &handler) { return handler.n_dofs(); })
    .def("n_active_cells", [](const Handler &handler) {
      return handler.get_triangulation().n_active_cells();
    })
    .def("n_dofs_per_cell", [](const Handler &handler) {
      if (!handler.has_active_dofs())
        throw std::invalid_argument("distribute the degrees of freedom first");
      return handler.get_fe().n_dofs_per_cell();
    });
}
