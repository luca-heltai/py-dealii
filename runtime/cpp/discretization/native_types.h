#ifndef PY_DEALII_NATIVE_TYPES_H
#define PY_DEALII_NATIVE_TYPES_H

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe.h>
#include <deal.II/grid/tria.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace py_dealii
{
  using Element = dealii::FiniteElement<2>;

  class Mesh
  {
  public:
    void
    generate_unit_square(unsigned int nx, unsigned int ny, bool colorize);

    void
    refine_global(unsigned int steps);

    // All topology changes go through this wrapper and advance generation().
    const dealii::Triangulation<2> &
    native() const;

    std::uint64_t
    generation() const;

    std::vector<dealii::types::boundary_id>
    boundary_ids() const;

  private:
    dealii::Triangulation<2> triangulation;
    std::uint64_t mesh_generation = 0;
  };

  class DofLayout
  {
  public:
    explicit DofLayout(std::shared_ptr<Mesh> triangulation);

    void
    distribute_dofs(std::shared_ptr<Element> element);

    const dealii::DoFHandler<2> &
    native() const;

    const std::shared_ptr<Mesh> &
    triangulation() const;

    const std::shared_ptr<Element> &
    finite_element() const;

    std::uint64_t
    layout_generation() const;

  private:
    // The handler must be destroyed before its triangulation.
    std::shared_ptr<Mesh> mesh;
    std::shared_ptr<Element> element;
    dealii::DoFHandler<2> handler;
    std::uint64_t distribution_count = 0;
    std::optional<std::uint64_t> distributed_mesh_generation;
  };
} // namespace py_dealii

#endif
