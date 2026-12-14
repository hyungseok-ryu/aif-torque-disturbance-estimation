cmake_minimum_required(VERSION 3.16)
project(aif_exp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(yaml-cpp REQUIRED)
find_package(Threads REQUIRED)

# --- Code hash (stands in for a git commit hash; see cmake/code_hash.cmake) ---
set(CODE_HASH_HEADER "${CMAKE_BINARY_DIR}/generated/code_version.h")
add_custom_target(code_hash ALL
  COMMAND ${CMAKE_COMMAND}
          -DSRC_ROOT=${CMAKE_SOURCE_DIR}
          -DOUT_HEADER=${CODE_HASH_HEADER}
          -P ${CMAKE_SOURCE_DIR}/cmake/code_hash.cmake
  BYPRODUCTS ${CODE_HASH_HEADER}
  COMMENT "Computing code hash"
  VERBATIM)

# --- Common library: hw (S1), core (S2), ctrl (S3-S5) are added here ---
add_library(aif_common INTERFACE)
target_include_directories(aif_common INTERFACE
  ${CMAKE_SOURCE_DIR}/src ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(aif_common INTERFACE
  Eigen3::Eigen yaml-cpp Threads::Threads)
add_dependencies(aif_common code_hash)

# --- S1: hardware layer ---
add_library(aif_hw STATIC
  src/hw/can_socket.cpp
  src/hw/ak_v2.cpp
  src/hw/rt.cpp
  src/hw/rig.cpp
  src/hw/sim_rig.cpp)
target_link_libraries(aif_hw PUBLIC aif_common)

# --- S2: parameters, nominal model, reference, logger ---
add_library(aif_core STATIC
  src/core/params.cpp
  src/core/model.cpp
  src/core/reference.cpp
  src/core/logger.cpp)
target_link_libraries(aif_core PUBLIC aif_hw)

# --- S3-S5: controllers and the control loop ---
add_library(aif_ctrl STATIC
  src/ctrl/baseline.cpp
  src/ctrl/homing.cpp
  src/ctrl/ident.cpp
  src/ctrl/aif.cpp
  src/ctrl/loop.cpp
  src/ctrl/ndob.cpp)
target_link_libraries(aif_ctrl PUBLIC aif_core)

# --- Programs ---
add_executable(aif_exp src/app/aif_exp.cpp)
target_link_libraries(aif_exp PRIVATE aif_common)
add_dependencies(aif_exp code_hash)

add_executable(run_trial src/app/run_trial.cpp)
target_link_libraries(run_trial PRIVATE aif_ctrl)
target_compile_definitions(run_trial PRIVATE AIF_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_dependencies(run_trial code_hash)

add_executable(hw_check src/app/hw_check.cpp)
target_link_libraries(hw_check PRIVATE aif_hw)
add_dependencies(hw_check code_hash)

# --- Offline tests (no hardware): ctest --test-dir build ---
enable_testing()
add_executable(test_ak_v2 src/test/test_ak_v2.cpp)
target_link_libraries(test_ak_v2 PRIVATE aif_hw)
add_test(NAME ak_v2_codec COMMAND test_ak_v2)

add_executable(test_core src/test/test_core.cpp)
target_link_libraries(test_core PRIVATE aif_core)
target_compile_definitions(test_core PRIVATE
  AIF_SOURCE_DIR="${CMAKE_SOURCE_DIR}" AIF_BINARY_DIR="${CMAKE_BINARY_DIR}")
add_test(NAME core COMMAND test_core)

add_executable(test_ctrl src/test/test_ctrl.cpp)
target_link_libraries(test_ctrl PRIVATE aif_ctrl)
target_compile_definitions(test_ctrl PRIVATE
  AIF_SOURCE_DIR="${CMAKE_SOURCE_DIR}" AIF_BINARY_DIR="${CMAKE_BINARY_DIR}")
add_test(NAME ctrl COMMAND test_ctrl)
