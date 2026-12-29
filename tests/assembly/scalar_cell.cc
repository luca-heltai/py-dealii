#include "assembly/scalar_assembly.h"

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/cell_data.h>
#include <deal.II/grid/tria.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <iterator>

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

  void
  check_cell(const Triangulation<2> &mesh, const unsigned int degree)
  {
    const FE_Q<2>      element(degree);
    const MappingQ1<2> mapping;
    const QGauss<2>    quadrature(degree + 2);

    const unsigned int n = element.n_dofs_per_cell();
    double             integral = 0.0;
    Vector<double>     source(n);
    FullMatrix<double> asymmetric(n, n), diffusion(n, n), rectangular(n, n);
    FEValues<2>        reference(mapping,
                          element,
                          quadrature,
                          update_quadrature_points | update_JxW_values |
                            update_values | update_gradients);
    reference.reinit(mesh.begin_active());
    for (const auto q : reference.quadrature_point_indices())
      {
        const double x = reference.quadrature_point(q)[0];
        const double y = reference.quadrature_point(q)[1];
        const double w = reference.JxW(q);
        integral += w * (1 + x);
        for (unsigned int i = 0; i < n; ++i)
          {
            const double v       = reference.shape_value(i, q);
            const auto  &grad_v  = reference.shape_grad(i, q);
            source(i) += w * ((1 + y) * v - 2 * grad_v[0]);
            for (unsigned int j = 0; j < n; ++j)
              {
                const double p      = reference.shape_value(j, q);
                const auto  &grad_p = reference.shape_grad(j, q);
                asymmetric(i, j) +=
                  w * (2 * v * p + 3 * v * grad_p[0] - 5 * grad_v[1] * p +
                       7 * grad_v[0] * grad_p[1]);
                diffusion(i, j) += w * (grad_v * grad_p);
                rectangular(i, j) += w * v * (grad_p[0] + 2 * grad_p[1]);
              }
          }
      }

    ScalarCellTensor assembled;
    const auto run = [&](const ScalarFormLayout &form,
                         const UpdateFlags       extra_flags,
                         auto                   &&point_kernel) {
      FEValues<2> values(mapping,
                         element,
                         quadrature,
                         scalar_update_flags(form) | extra_flags);
      values.reinit(mesh.begin_active());
      unsigned int calls = 0;
      assemble_scalar_cell(
        values,
        form,
        [&](const unsigned int q, double *out) {
          compare(q, calls++, "callback point order");
          point_kernel(values, q, out);
          return 0;
        },
        assembled);
      compare(calls, quadrature.size(), "callback count");
    };

    run({0, {}, {}},
        update_quadrature_points,
        [](const auto &values, const auto q, double *out) {
          out[0] = 1 + values.quadrature_point(q)[0];
        });
    compare(assembled.functional, integral, "weighted volume functional");

    run({1, {ScalarSlot::value, ScalarSlot::dx}, {}},
        update_quadrature_points,
        [](const auto &values, const auto q, double *out) {
          out[0] = 1 + values.quadrature_point(q)[1];
          out[1] = -2;
        });
    for (unsigned int i = 0; i < n; ++i)
      compare(assembled.vector(i), source(i), "linear form");

    const std::vector<ScalarSlot> all{ScalarSlot::value, ScalarSlot::dx, ScalarSlot::dy};
    run({2, all, all}, update_default,
        [](const auto &, const auto, double *out) {
          const double matrix[] = {2, 3, 0, 0, 0, 7, -5, 0, 0};
          std::copy(std::begin(matrix), std::end(matrix), out);
        });
    bool distinguishes_transpose = false;
    for (unsigned int i = 0; i < n; ++i)
      for (unsigned int j = 0; j < n; ++j)
        {
          compare(assembled.matrix(i, j), asymmetric(i, j), "asymmetric form");
          distinguishes_transpose |=
            std::abs(assembled.matrix(i, j) - assembled.matrix(j, i)) > 1e-7;
        }
    if (!distinguishes_transpose)
      throw std::runtime_error("Asymmetric fixture cannot detect transposition");

    const std::vector<ScalarSlot> gradients{ScalarSlot::dx, ScalarSlot::dy};
    run({2, gradients, gradients}, update_default,
        [](const auto &, const auto, double *out) {
          out[0] = out[3] = 1;
          out[1] = out[2] = 0;
        });
    for (unsigned int i = 0; i < n; ++i)
      for (unsigned int j = 0; j < n; ++j)
        {
          compare(assembled.matrix(i, j), diffusion(i, j), "diffusion");
          compare(assembled.matrix(i, j), assembled.matrix(j, i), "symmetry");
        }

    run({2, {ScalarSlot::value}, gradients}, update_default,
        [](const auto &, const auto, double *out) { out[0] = 1; out[1] = 2; });
    for (unsigned int i = 0; i < n; ++i)
      for (unsigned int j = 0; j < n; ++j)
        compare(assembled.matrix(i, j), rectangular(i, j), "rectangular slots");

    unsigned int failed_calls = 0;
    try
      {
        assemble_scalar_cell(
          reference,
          {0, {}, {}},
          [&](const unsigned int q, double *out) {
            ++failed_calls;
            if (q == 1)
              return 7;
            out[0] = 1;
            return 0;
          },
          assembled);
      }
    catch (const std::runtime_error &error)
      {
        if (std::string(error.what()).find("quadrature point 1 with status 7") ==
            std::string::npos)
          throw;
      }
    compare(failed_calls, 2, "aborted callback count");
    compare(assembled.functional, reference.JxW(0), "integral before failure");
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
      check_cell(mesh, 1);
      check_cell(mesh, 2);
    }
  catch (const std::exception &error)
    {
      std::cerr << error.what() << '\n';
      return 1;
    }
}
