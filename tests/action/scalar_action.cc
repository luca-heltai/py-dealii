#include "action/scalar_action.h"
#include "assembly/scalar_system.h"

#include <deal.II/base/function_lib.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/numerics/vector_tools.h>

#include <cmath>
#include <iostream>
#include <random>

namespace {
using namespace dealii;
using namespace py_dealii::assembly;
using namespace py_dealii::action;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

void close(double actual, double expected) {
  require(std::abs(actual - expected) <
              1e-11 * std::max(1.0, std::abs(expected)),
          "Action comparison failed");
}

// Cases: variable diffusion, shared nonsymmetric fixture, rectangular slots.
void check(unsigned int degree, unsigned int problem) {
  Triangulation<2> mesh;
  GridGenerator::subdivided_hyper_cube(mesh, 3, 0, 1, true);
  mesh.begin_active()->set_refine_flag();
  mesh.execute_coarsening_and_refinement();
  GridTools::transform(
      [](const Point<2> &p) {
        return Point<2>(p[0] + 0.13 * p[0] * p[1], p[1] + 0.07 * p[0]);
      },
      mesh);
  FE_Q<2> element(degree);
  MappingQ1<2> mapping;
  QGauss<2> quadrature(degree + 2);
  DoFHandler<2> dofs(mesh);
  dofs.distribute_dofs(element);
  const auto n = dofs.n_dofs();
  AffineConstraints<double> constraints;
  DoFTools::make_hanging_node_constraints(dofs, constraints);
  require(constraints.n_constraints() > 0, "Missing hanging nodes");
  VectorTools::interpolate_boundary_values(
      mapping, dofs, 0, Functions::ConstantFunction<2>(1.25), constraints);
  VectorTools::interpolate_boundary_values(
      mapping, dofs, 1, Functions::ConstantFunction<2>(-0.75), constraints);
  constraints.close();
  const std::vector<ScalarSlot> grad{ScalarSlot::dx, ScalarSlot::dy};
  const std::vector<ScalarSlot> all{ScalarSlot::value, ScalarSlot::dx,
                                    ScalarSlot::dy};
  const ScalarFormLayout form =
      problem == 0   ? ScalarFormLayout{2, grad, grad}
      : problem == 1 ? ScalarFormLayout{2, all, all}
                     : ScalarFormLayout{2, {ScalarSlot::value}, grad};
  std::vector<double> coefficient;
  unsigned int prepared = 0, calls = 0;
  double coefficient_scale = 1;
  auto prepare = [&](const auto &values, const auto &) {
    ++prepared;
    coefficient.resize(quadrature.size());
    for (const auto q : values.quadrature_point_indices())
      coefficient[q] = coefficient_scale * (1 + values.quadrature_point(q)[0]);
  };
  auto matrix_kernel = [&](unsigned int q, double *out) {
    if (problem == 0) {
      out[0] = out[3] = coefficient[q];
      out[1] = out[2] = 0;
    } else if (problem == 1) {
      const double entries[] = {2, 3, 0, 0, 0, 7, -5, 0, 0};
      std::copy(std::begin(entries), std::end(entries), out);
    } else {
      out[0] = 1;
      out[1] = 2;
    }
    return 0;
  };
  auto directional_kernel = [&](unsigned int q, const auto &h, double *out) {
    require(q == calls++ % quadrature.size(),
            "Wrong quadrature callback order");
    if (problem == 0) {
      out[0] = coefficient[q] * h[0];
      out[1] = coefficient[q] * h[1];
    } else if (problem == 1) {
      out[0] = 2 * h[0] + 3 * h[1];
      out[1] = 7 * h[2];
      out[2] = -5 * h[0];
    } else
      out[0] = h[0] + 2 * h[1];
    return 0;
  };

  // Exercise the production action before constructing any global matrix.
  std::mt19937 generator(23017);
  std::uniform_real_distribution<double> random(-1, 1);
  Vector<double> source(n), actual;
  for (auto &entry : source)
    entry = random(generator);
  apply_scalar_action(dofs, mapping, quadrature, constraints, form,
                      update_quadrature_points, prepare, directional_kernel,
                      source, actual);
  close(prepared, mesh.n_active_cells());
  close(calls, mesh.n_active_cells() * quadrature.size());

  DynamicSparsityPattern dynamic(n, n);
  DoFTools::make_sparsity_pattern(dofs, dynamic, constraints, false);
  SparsityPattern pattern;
  pattern.copy_from(dynamic);
  SparseMatrix<double> matrix(pattern);
  Vector<double> rhs;
  assemble_scalar_system(
      dofs, mapping, quadrature, constraints, form,
      {1, {ScalarSlot::value}, {}}, update_quadrature_points, prepare,
      matrix_kernel,
      [](auto, double *out) {
        out[0] = 0;
        return 0;
      },
      matrix, rhs);
  Vector<double> free_source(source), assembled(n);
  constraints.set_zero(free_source);
  matrix.vmult(assembled, free_source);

  // Independently form C h = distribute(h) - g, then integrate the weak
  // action by explicit FEValues loops, with no production slot helpers.
  Vector<double> lifting(n), direction(free_source), raw(n);
  constraints.distribute(lifting);
  constraints.distribute(direction);
  direction -= lifting;
  require(lifting.linfty_norm() > 1, "Missing nonzero state boundary data");
  FEValues<2> values(mapping, element, quadrature,
                     update_values | update_gradients | update_JxW_values |
                         update_quadrature_points);
  std::vector<types::global_dof_index> indices(element.n_dofs_per_cell());
  for (const auto &cell : dofs.active_cell_iterators()) {
    values.reinit(cell);
    cell->get_dof_indices(indices);
    for (const auto q : values.quadrature_point_indices()) {
      double h = 0;
      Tensor<1, 2> dh;
      for (unsigned int j = 0; j < indices.size(); ++j) {
        h += direction(indices[j]) * values.shape_value(j, q);
        dh += direction(indices[j]) * values.shape_grad(j, q);
      }
      for (unsigned int i = 0; i < indices.size(); ++i) {
        const auto v = values.shape_value(i, q);
        const auto dv = values.shape_grad(i, q);
        const double integrand =
            problem == 0 ? (1 + values.quadrature_point(q)[0]) * (dv * dh)
            : problem == 1
                ? 2 * v * h + 3 * v * dh[0] - 5 * dv[1] * h + 7 * dv[0] * dh[1]
                : v * (dh[0] + 2 * dh[1]);
        raw(indices[i]) += values.JxW(q) * integrand;
      }
    }
  }
  unsigned int free_count = 0;
  for (types::global_dof_index i = 0; i < n; ++i)
    if (constraints.is_constrained(i))
      close(actual(i), 0);
    else {
      ++free_count;
      close(actual(i), assembled(i));
      Vector<double> column(n);
      column(i) = 1;
      constraints.distribute(column);
      column -= lifting;
      close(actual(i), column * raw);
    }
  require(free_count > 0, "No free DoFs");
  if (problem == 1) {
    Vector<double> transposed(n);
    matrix.Tvmult(transposed, free_source);
    transposed -= assembled;
    require(transposed.l2_norm() > 1e-4, "Fixture cannot detect transpose");
  }

  // Alias support and linearity with homogeneous increments.
  Vector<double> alias(source);
  apply_scalar_action(dofs, mapping, quadrature, constraints, form,
                      update_quadrature_points, prepare, directional_kernel,
                      alias, alias);
  alias -= actual;
  close(alias.l2_norm(), 0);
  source *= -0.5;
  apply_scalar_action(dofs, mapping, quadrature, constraints, form,
                      update_quadrature_points, prepare, directional_kernel,
                      source, alias);
  alias.add(0.5, actual);
  close(alias.l2_norm(), 0);
  if (problem == 0) {
    coefficient_scale = 2;
    source *= -2;
    apply_scalar_action(dofs, mapping, quadrature, constraints, form,
                        update_quadrature_points, prepare, directional_kernel,
                        source, alias);
    alias.add(-2, actual);
    close(alias.l2_norm(), 0);
  }
  std::cout << "Q" << degree << " problem=" << problem << " free=" << free_count
            << " assembled/direct/alias/linearity PASS\n";
}

void failures() {
  Triangulation<2> mesh;
  GridGenerator::hyper_cube(mesh);
  FE_Q<2> fe(1);
  MappingQ1<2> mapping;
  QGauss<2> quadrature(2);
  FEValues<2> values(mapping, fe, quadrature,
                     update_values | update_gradients | update_JxW_values);
  values.reinit(mesh.begin_active());
  ScalarActionScratch scratch;
  Vector<double> direction(fe.n_dofs_per_cell());
  const ScalarFormLayout form{
      2, {ScalarSlot::value}, {ScalarSlot::dx, ScalarSlot::dy}};
  unsigned int calls = 0;
  bool caught = false;
  try {
    apply_scalar_cell(
        values, form, direction,
        [&](auto q, const auto &, double *out) {
          ++calls;
          if (q == 1)
            return 7;
          out[0] = 0;
          return 0;
        },
        scratch);
  } catch (const std::runtime_error &error) {
    caught =
        std::string(error.what()).find("quadrature point 1 with status 7") !=
        std::string::npos;
  }
  require(caught && calls == 2, "Kernel failure was not propagated");
  for (const auto &bad : std::vector<ScalarFormLayout>{
           {1, {ScalarSlot::value}, {}},
           {2, {ScalarSlot::dz}, {ScalarSlot::value}}}) {
    caught = false;
    try {
      apply_scalar_cell(
          values, bad, direction,
          [](auto, const auto &, double *) { return 0; }, scratch);
    } catch (const std::invalid_argument &) {
      caught = true;
    }
    require(caught, "Invalid layout accepted");
  }
  std::cout << "failure propagation/layout validation PASS\n";
}
} // namespace

int main() {
  try {
    for (unsigned int degree : {1u, 2u})
      for (unsigned int problem : {0u, 1u, 2u})
        check(degree, problem);
    failures();
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
