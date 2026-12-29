cmake_minimum_required(VERSION 3.20)
project(py_dealii_assembly_tests LANGUAGES CXX)

find_package(deal.II 9.8 REQUIRED)

enable_testing()
add_executable(scalar_cell_test scalar_cell.cc)
target_include_directories(scalar_cell_test PRIVATE ../../runtime/cpp)
deal_ii_setup_target(scalar_cell_test)
add_test(NAME assembly_scalar_cell COMMAND scalar_cell_test)

add_executable(scalar_system_test scalar_system.cc)
target_include_directories(scalar_system_test PRIVATE ../../runtime/cpp)
deal_ii_setup_target(scalar_system_test)
add_test(NAME assembly_scalar_system COMMAND scalar_system_test)

add_executable(vector_cell_test vector_cell.cc)
target_include_directories(vector_cell_test PRIVATE ../../runtime/cpp)
deal_ii_setup_target(vector_cell_test)
add_test(NAME assembly_vector_cell COMMAND vector_cell_test)
