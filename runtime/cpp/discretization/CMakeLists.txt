cmake_minimum_required(VERSION 3.24)

project(py_dealii_binding_comparison LANGUAGES CXX)

find_package(deal.II 9.8 REQUIRED CONFIG)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)

set(PY_DEALII_BINDING "pybind11" CACHE STRING "Binding library to test")
set_property(CACHE PY_DEALII_BINDING PROPERTY STRINGS pybind11 nanobind)

if(PY_DEALII_BINDING STREQUAL "pybind11")
  find_package(pybind11 3 CONFIG REQUIRED)
  pybind11_add_module(_binding_probe MODULE NO_EXTRAS binding_probe.cc)
elseif(PY_DEALII_BINDING STREQUAL "nanobind")
  find_package(nanobind 2 CONFIG REQUIRED)
  nanobind_add_module(_binding_probe NOMINSIZE NOSTRIP binding_probe.cc)
  target_compile_definitions(_binding_probe PRIVATE PY_DEALII_USE_NANOBIND)
else()
  message(FATAL_ERROR "Choose either pybind11 or nanobind")
endif()

target_link_libraries(_binding_probe PRIVATE dealii::dealii)

include(CTest)
if(BUILD_TESTING)
  add_test(
    NAME native_discretization_binding
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_binding_probe>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/discretization/test_binding_probe.py"
  )
endif()
