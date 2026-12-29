#include <deal.II/base/point.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/cell_data.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/full_matrix.h>

#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

using namespace dealii;

int
main()
{
  // Read vertices in the tensor-product order (00, 10, 01, 11).
  std::vector<Point<2>> vertices(4);
  for (auto &vertex : vertices)
    if (!(std::cin >> vertex[0] >> vertex[1]))
      return 1;

  unsigned int quadrature_order = 0;
  if (!(std::cin >> quadrature_order) || quadrature_order == 0)
    return 1;

  CellData<2> cell;
  cell.vertices = {{0, 1, 2, 3}};
  Triangulation<2> mesh;
  mesh.create_triangulation(vertices, {cell}, SubCellData{});

  const FE_Q<2>      element(1);
  const MappingQ1<2> mapping;
  const QGauss<2>    quadrature(quadrature_order);
  FEValues<2> values(mapping,
                     element,
                     quadrature,
                     update_values | update_gradients | update_JxW_values);
  values.reinit(mesh.begin_active());

  const unsigned int n = element.n_dofs_per_cell();
  FullMatrix<double> mass(n, n), laplace(n, n), asymmetric(n, n);
  double             area = 0.0;
  for (const auto q : values.quadrature_point_indices())
    {
      const double weight = values.JxW(q);
      area += weight;
      for (unsigned int i = 0; i < n; ++i)
        for (unsigned int j = 0; j < n; ++j)
          {
            const double v      = values.shape_value(i, q);
            const double p      = values.shape_value(j, q);
            const auto  &grad_v = values.shape_grad(i, q);
            const auto  &grad_p = values.shape_grad(j, q);
            mass(i, j) += weight * v * p;
            laplace(i, j) += weight * (grad_v * grad_p);
            asymmetric(i, j) +=
              weight * (2 * v * p + 3 * v * grad_p[0] - 5 * grad_v[1] * p +
                        7 * grad_v[0] * grad_p[1]);
          }
    }

  // Print with enough precision for the independent Python comparison.
  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
            << area << '\n';
  for (const auto *matrix : {&mass, &laplace, &asymmetric})
    for (unsigned int i = 0; i < n; ++i)
      {
        for (unsigned int j = 0; j < n; ++j)
          std::cout << (*matrix)(i, j) << ' ';
        std::cout << '\n';
      }
}
