cmake_minimum_required(VERSION 3.20)
project(py_dealii LANGUAGES CXX)
find_package(deal.II 9.8 REQUIRED)

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind 2 CONFIG REQUIRED)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

nanobind_add_module(_native
  cpp/discretization/native_bindings.cc
  cpp/discretization/native_types.cc
  cpp/kernel/assembly_bindings.cc)
target_include_directories(_native PRIVATE cpp)
target_link_libraries(_native PRIVATE dealii::dealii ${CMAKE_DL_LIBS})
set_target_properties(_native PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)
install(TARGETS _native LIBRARY DESTINATION dealii)

include(CTest)
if(BUILD_TESTING)
  add_test(
    NAME native_discretization
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/test_native.py"
  )
  foreach(rank RANGE 0 2)
    add_library(test_point_rank${rank} MODULE ../tests/kernel/native_fixture.cc)
    target_compile_definitions(test_point_rank${rank} PRIVATE FIXTURE_RANK=${rank})
  endforeach()
  add_test(
    NAME native_assembly
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/kernel/test_native_assembly.py"
            "$<TARGET_FILE:test_point_rank0>"
            "$<TARGET_FILE:test_point_rank1>"
            "$<TARGET_FILE:test_point_rank2>"
  )
endif()
