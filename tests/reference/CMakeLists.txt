cmake_minimum_required(VERSION 3.18)

find_package(deal.II 9.8 REQUIRED)
deal_ii_initialize_cached_variables()
project(py_dealii_cell_reference LANGUAGES CXX)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
enable_testing()

add_executable(cell_reference cell_reference.cc)
deal_ii_setup_target(cell_reference)

add_test(NAME reference_oracles
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_oracles.py")
add_test(NAME reference_fevalues
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/compare_fevalues.py"
          $<TARGET_FILE:cell_reference>)
