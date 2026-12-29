#include "native_types.h"

#include <deal.II/base/point.h>
#include <deal.II/grid/grid_generator.h>

#include <stdexcept>
#include <utility>

namespace py_dealii
{
  void
  Mesh::generate_unit_square(const unsigned int nx,
                             const unsigned int ny,
                             const bool colorize)
  {
    if (nx == 0 || ny == 0)
      throw std::invalid_argument("the mesh needs positive subdivision counts");
    if (triangulation.n_cells() != 0)
      throw std::invalid_argument("the triangulation must be empty");
    ++mesh_generation;
    dealii::GridGenerator::subdivided_hyper_rectangle(
      triangulation, {nx, ny}, dealii::Point<2>(), dealii::Point<2>(1, 1),
      colorize);
  }

  void
  Mesh::refine_global(const unsigned int steps)
  {
    if (triangulation.n_cells() == 0)
      throw std::invalid_argument("the triangulation must contain cells");
    if (steps != 0)
      {
        ++mesh_generation;
        triangulation.refine_global(steps);
      }
  }

  const dealii::Triangulation<2> &
  Mesh::native() const
  {
    return triangulation;
  }

  std::uint64_t
  Mesh::generation() const
  {
    return mesh_generation;
  }

  std::vector<dealii::types::boundary_id>
  Mesh::boundary_ids() const
  {
    const auto ids = triangulation.get_boundary_ids();
    return {ids.begin(), ids.end()};
  }

  namespace
  {
    const dealii::Triangulation<2> &
    checked_triangulation(const std::shared_ptr<Mesh> &mesh)
    {
      if (!mesh)
        throw std::invalid_argument("the DoF handler needs a triangulation");
      return mesh->native();
    }
  } // namespace

  DofLayout::DofLayout(std::shared_ptr<Mesh> triangulation)
    : mesh(std::move(triangulation))
    , handler(checked_triangulation(mesh))
  {}

  void
  DofLayout::distribute_dofs(std::shared_ptr<Element> new_element)
  {
    if (!new_element)
      throw std::invalid_argument("a finite element is required");
    if (mesh->native().n_active_cells() == 0)
      throw std::invalid_argument("the triangulation must contain cells");
    ++distribution_count;
    distributed_mesh_generation.reset();
    element.reset();
    handler.distribute_dofs(*new_element);
    element = std::move(new_element);
    distributed_mesh_generation = mesh->generation();
  }

  const dealii::DoFHandler<2> &
  DofLayout::native() const
  {
    if (!distributed_mesh_generation)
      throw std::invalid_argument("distribute the degrees of freedom first");
    if (*distributed_mesh_generation != mesh->generation())
      throw std::invalid_argument(
        "the mesh changed after distribution. Distribute the degrees of freedom again");
    return handler;
  }

  const std::shared_ptr<Mesh> &
  DofLayout::triangulation() const
  {
    return mesh;
  }

  const std::shared_ptr<Element> &
  DofLayout::finite_element() const
  {
    return element;
  }

  std::uint64_t
  DofLayout::layout_generation() const
  {
    return distribution_count;
  }
} // namespace py_dealii
