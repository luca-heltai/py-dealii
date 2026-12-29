cmake_minimum_required(VERSION 3.20)
project(py_dealii_linear_tests LANGUAGES CXX)

find_package(deal.II 9.8 REQUIRED)

enable_testing()
add_executable(serial_system_test serial_system.cc)
target_include_directories(serial_system_test PRIVATE ../../runtime/cpp)
deal_ii_setup_target(serial_system_test)
add_test(NAME linear_serial_system COMMAND serial_system_test)
