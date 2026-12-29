#include "assembly/cell_assembly.h"

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/tensor.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/cell_data.h>
#include <deal.II/grid/tria.h>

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

  struct MaterialPoint
  {
    double       energy;
    Tensor<2, 2> stress;
    Tensor<2, 2> inverse_transpose;
    double       volume_term;
  };

  constexpr double mu = 1.7, lambda = 2.4;

  MaterialPoint
  evaluate_material(const Point<2> &point)
  {
    // Deformation gradient of a polynomial displacement in physical space.
    Tensor<2, 2> deformation;
    deformation[0][0] = 1 + 0.15 * point[1];
    deformation[0][1] = 0.15 * point[0] + 0.16 * point[1];
    deformation[1][0] = -0.14 * point[0];
    deformation[1][1] = 1.1;

    const double       log_j = std::log(determinant(deformation));
    const auto         inverse_transpose = transpose(invert(deformation));
    const double       volume_term = lambda * log_j - mu;
    const auto         stress = mu * deformation + volume_term * inverse_transpose;
    const double       energy = mu / 2 * (deformation.norm_square() - 2) -
                          mu * log_j + lambda / 2 * log_j * log_j;
    return {energy, stress, inverse_transpose, volume_term};
  }

  Tensor<2, 2>
  stress_derivative(const MaterialPoint &material, const Tensor<2, 2> &direction)
  {
    const auto &inverse_transpose = material.inverse_transpose;
    return mu * direction +
           lambda * scalar_product(inverse_transpose, direction) * inverse_transpose -
           material.volume_term *
             (inverse_transpose * transpose(direction) * inverse_transpose);
  }

  void
  check_vector_cell(const Triangulation<2> &mesh, const unsigned int degree)
  {
    const FESystem<2> element(FE_Q<2>(degree), 2);
    const MappingQ1<2> mapping;
    const QGauss<2> quadrature(degree + 2);
    const unsigned int n = element.n_dofs_per_cell();

    const FEValuesExtractors::Vector displacement(0);
    FEValues<2> reference(mapping,
                          element,
                          quadrature,
                          update_quadrature_points | update_JxW_values |
                            update_values | update_gradients);
    reference.reinit(mesh.begin_active());

    double              energy = 0.0;
    Vector<double>      residual(n), mixed(n);
    FullMatrix<double>  tangent(n, n);
    for (const auto q : reference.quadrature_point_indices())
      {
        const auto material = evaluate_material(reference.quadrature_point(q));
        const double weight = reference.JxW(q);

        energy += weight * material.energy;
        for (unsigned int i = 0; i < n; ++i)
          {
            const auto v = reference[displacement].value(i, q);
            const auto grad_v = reference[displacement].gradient(i, q);
            residual(i) += weight * scalar_product(grad_v, material.stress);
            mixed(i) += weight * (2 * v[0] - 3 * v[1] + 4 * grad_v[1][1]);
            for (unsigned int j = 0; j < n; ++j)
              tangent(i, j) += weight * scalar_product(
                grad_v, stress_derivative(material, reference[displacement].gradient(j, q)));
          }
      }

    CellTensor assembled;
    const auto run = [&](const CellFormLayout &form, auto &&kernel) {
      FEValues<2> values(mapping, element, quadrature,
                         basis_update_flags(form) | update_quadrature_points);
      values.reinit(mesh.begin_active());
      assemble_cell(
        values,
        form,
        [&](const unsigned int q, double *out) {
          kernel(evaluate_material(values.quadrature_point(q)), out);
          return 0;
        },
        assembled);
    };
    const std::vector<BasisSlot> gradients{
      BasisSlot::gradient(0, 0), BasisSlot::gradient(0, 1),
      BasisSlot::gradient(1, 0), BasisSlot::gradient(1, 1)};

    run({0, {}, {}},
        [](const MaterialPoint &material, double *out) { out[0] = material.energy; });
    compare(assembled.functional, energy, "vector-field energy");

    run({1, gradients, {}}, [](const MaterialPoint &material, double *out) {
      for (unsigned int row = 0; row < 4; ++row)
        out[row] = material.stress[row / 2][row % 2];
    });
    for (unsigned int i = 0; i < n; ++i)
      compare(assembled.vector(i), residual(i), "component-major first variation");

    run({2, gradients, gradients}, [](const MaterialPoint &material, double *out) {
      for (unsigned int column = 0; column < 4; ++column)
        {
          Tensor<2, 2> direction;
          direction[column / 2][column % 2] = 1;
          const auto action = stress_derivative(material, direction);
          for (unsigned int row = 0; row < 4; ++row)
            out[4 * row + column] = action[row / 2][row % 2];
        }
    });
    for (unsigned int i = 0; i < n; ++i)
      for (unsigned int j = 0; j < n; ++j)
        {
          compare(assembled.matrix(i, j), tangent(i, j), "component-major second variation");
          compare(assembled.matrix(i, j), assembled.matrix(j, i), "tangent symmetry");
        }

    run({1, {BasisSlot::value(0), BasisSlot::value(1), BasisSlot::gradient(1, 1)}, {}},
        [](const MaterialPoint &, double *out) {
          out[0] = 2;
          out[1] = -3;
          out[2] = 4;
        });
    for (unsigned int i = 0; i < n; ++i)
      compare(assembled.vector(i), mixed(i), "mixed vector value/gradient slots");

    for (const auto &invalid : {BasisSlot::value(2), BasisSlot::gradient(1, 2)})
      {
        bool rejected = false;
        try
          {
            assemble_cell(reference,
                          CellFormLayout{1, {invalid}, {}},
                          [](const auto, double *) -> int {
                            throw std::runtime_error("Invalid layout reached point callback");
                          },
                          assembled);
          }
        catch (const std::invalid_argument &)
          {
            rejected = true;
          }
        if (!rejected)
          throw std::runtime_error("Expected rejection of invalid vector basis slot");
      }
  }
} // namespace

int
main()
{
  try
    {
      dealii::CellData<2> cell;
      cell.vertices = {{0, 1, 2, 3}};
      dealii::Triangulation<2> mesh;
      mesh.create_triangulation({{0, 0}, {2, 0.1}, {0.2, 1.3}, {1.6, 1.1}},
                                {cell},
                                dealii::SubCellData{});
      check_vector_cell(mesh, 1);
      check_vector_cell(mesh, 2);
    }
  catch (const std::exception &error)
    {
      std::cerr << error.what() << '\n';
      return 1;
    }
}
