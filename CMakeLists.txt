cmake_minimum_required(VERSION 3.18)
project(matrix_multiplication_hpc VERSION 0.1.0 LANGUAGES CXX)

option(MATMUL_ENABLE_CUDA "Build the basic and tiled NVIDIA CUDA implementations" OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
find_package(OpenMP REQUIRED COMPONENTS CXX)

add_library(matmul_core src/matmul.cpp)
target_include_directories(matmul_core PUBLIC include)
target_link_libraries(matmul_core PUBLIC OpenMP::OpenMP_CXX)
if(MSVC)
  target_compile_options(matmul_core PRIVATE /W4 /fp:precise)
  set(_core_flags "/W4 /fp:precise")
else()
  target_compile_options(matmul_core PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
  set(_core_flags "-Wall -Wextra -Wpedantic -ffp-contract=off")
endif()

add_executable(matmul_bench src/main.cpp)
target_link_libraries(matmul_bench PRIVATE matmul_core)
target_compile_definitions(matmul_bench PRIVATE
  MATMUL_VERSION="${PROJECT_VERSION}"
  MATMUL_COMPILER_ID="${CMAKE_CXX_COMPILER_ID}"
  MATMUL_COMPILER_VERSION="${CMAKE_CXX_COMPILER_VERSION}"
  MATMUL_BUILD_TYPE="$<CONFIG>"
)
# Resolve configuration-specific flags when generating the actual build config.
# CMAKE_BUILD_TYPE is empty for Visual Studio and other multi-config generators.
function(matmul_reported_flags language extra_flags destination)
  set(_reported "${CMAKE_${language}_FLAGS} ")
  set(_configs Debug Release RelWithDebInfo MinSizeRel ${CMAKE_CONFIGURATION_TYPES} ${CMAKE_BUILD_TYPE})
  list(REMOVE_DUPLICATES _configs)
  foreach(_config IN LISTS _configs)
    string(TOUPPER "${_config}" _upper)
    string(APPEND _reported "$<$<CONFIG:${_config}>:${CMAKE_${language}_FLAGS_${_upper}}>")
  endforeach()
  string(APPEND _reported " ${extra_flags}")
  string(REPLACE "\\" "\\\\" _reported "${_reported}")
  string(REPLACE "\"" "\\\"" _reported "${_reported}")
  set(${destination} "${_reported}" PARENT_SCOPE)
endfunction()
matmul_reported_flags(CXX "${_core_flags} ${OpenMP_CXX_FLAGS}" _reported_cxx_flags)
target_compile_definitions(matmul_bench PRIVATE MATMUL_BUILD_FLAGS="${_reported_cxx_flags}")

if(MATMUL_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR "CUDA requested but nvcc was not found. Use -DMATMUL_ENABLE_CUDA=OFF for the CPU build.")
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(matmul_gpu src/gpu.cu)
  target_include_directories(matmul_gpu PUBLIC include)
  set_target_properties(matmul_gpu PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_compile_options(matmul_gpu PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
  target_link_libraries(matmul_gpu PUBLIC CUDA::cudart)
  target_link_libraries(matmul_bench PRIVATE matmul_gpu)
  matmul_reported_flags(CUDA "-lineinfo --fmad=false" _reported_cuda_flags)
  string(REPLACE ";" "," _reported_cuda_architectures "${CMAKE_CUDA_ARCHITECTURES}")
  target_compile_definitions(matmul_bench PRIVATE
    MATMUL_HAS_CUDA=1
    MATMUL_CUDA_COMPILER_ID="${CMAKE_CUDA_COMPILER_ID}"
    MATMUL_CUDA_COMPILER_VERSION="${CMAKE_CUDA_COMPILER_VERSION}"
    MATMUL_CUDA_ARCHITECTURES="${_reported_cuda_architectures}"
    MATMUL_CUDA_BUILD_FLAGS="${_reported_cuda_flags}")
endif()

include(CTest)
if(BUILD_TESTING)
  add_executable(test_matmul tests/test_matmul.cpp)
  target_link_libraries(test_matmul PRIVATE matmul_core)
  add_test(NAME cpu_correctness COMMAND test_matmul)
  add_test(NAME cli_manual_serial COMMAND matmul_bench --variant serial --n 2 --input manual
    --warmup 1 --repeats 2 --output-dir "${CMAKE_CURRENT_BINARY_DIR}/test-results/serial")
  add_test(NAME cli_manual_openmp COMMAND matmul_bench --variant omp --n 2 --input manual --threads 2
    --warmup 1 --repeats 2 --output-dir "${CMAKE_CURRENT_BINARY_DIR}/test-results/omp")
  add_test(NAME cli_reject_invalid_size COMMAND matmul_bench --variant serial --n 0)
  set_tests_properties(cli_reject_invalid_size PROPERTIES WILL_FAIL TRUE)
  add_test(NAME cli_reject_profile_cpu COMMAND matmul_bench --variant serial --n 2 --profile-only)
  add_test(NAME cli_reject_profile_prepare COMMAND matmul_bench --prepare-only --profile-only)
  add_test(NAME cli_reject_profile_scope_without_mode COMMAND matmul_bench --profile-scope kernel)
  add_test(NAME cli_reject_invalid_profile_scope COMMAND matmul_bench --variant cuda-basic --profile-only --profile-scope invalid)
  set_tests_properties(cli_reject_profile_cpu cli_reject_profile_prepare
    cli_reject_profile_scope_without_mode cli_reject_invalid_profile_scope PROPERTIES WILL_FAIL TRUE)
  # --input file: the manual fixture written by --prepare-only is read back as external A/B files.
  set(_file_inputs "${CMAKE_CURRENT_BINARY_DIR}/test-results/file-inputs")
  add_test(NAME cli_prepare_file_inputs COMMAND matmul_bench --prepare-only --n 2 --input manual --output-dir "${_file_inputs}")
  set_tests_properties(cli_prepare_file_inputs PROPERTIES FIXTURES_SETUP matmul_file_inputs)
  add_test(NAME cli_file_input_serial COMMAND matmul_bench --variant serial --n 2 --input file
    --a "${_file_inputs}/A.f32" --b "${_file_inputs}/B.f32" --warmup 0 --repeats 1
    --output-dir "${CMAKE_CURRENT_BINARY_DIR}/test-results/file-serial")
  add_test(NAME cli_reject_file_wrong_size COMMAND matmul_bench --variant serial --n 3 --input file
    --a "${_file_inputs}/A.f32" --b "${_file_inputs}/B.f32" --output-dir "${CMAKE_CURRENT_BINARY_DIR}/test-results/file-bad")
  set_tests_properties(cli_file_input_serial cli_reject_file_wrong_size PROPERTIES FIXTURES_REQUIRED matmul_file_inputs)
  add_test(NAME cli_reject_file_without_paths COMMAND matmul_bench --variant serial --n 2 --input file)
  add_test(NAME cli_reject_paths_without_file COMMAND matmul_bench --variant serial --n 2 --a A.f32 --b B.f32)
  set_tests_properties(cli_reject_file_wrong_size cli_reject_file_without_paths cli_reject_paths_without_file
    PROPERTIES WILL_FAIL TRUE)
  if(MATMUL_ENABLE_CUDA)
    add_executable(test_cuda tests/test_cuda.cpp)
    target_link_libraries(test_cuda PRIVATE matmul_core matmul_gpu)
    add_test(NAME cuda_correctness COMMAND test_cuda)
    set_tests_properties(cuda_correctness PROPERTIES LABELS "cuda")
    add_executable(test_profile_output tests/test_profile_output.cpp)
    add_test(NAME cli_profile_kernel COMMAND matmul_bench --variant cuda-basic --n 17
      --profile-only --profile-scope kernel --warmup 1 --repeats 2
      --output-dir "${CMAKE_CURRENT_BINARY_DIR}/test-results/profile-kernel")
    add_test(NAME cli_profile_operation COMMAND matmul_bench --variant cuda-tiled --n 17
      --profile-only --profile-scope operation --warmup 1 --repeats 2
      --output-dir "${CMAKE_CURRENT_BINARY_DIR}/test-results/profile-operation")
    add_test(NAME cli_profile_kernel_artifacts COMMAND test_profile_output
      "${CMAKE_CURRENT_BINARY_DIR}/test-results/profile-kernel" kernel)
    add_test(NAME cli_profile_operation_artifacts COMMAND test_profile_output
      "${CMAKE_CURRENT_BINARY_DIR}/test-results/profile-operation" operation)
    set_tests_properties(cli_profile_kernel_artifacts PROPERTIES DEPENDS cli_profile_kernel)
    set_tests_properties(cli_profile_operation_artifacts PROPERTIES DEPENDS cli_profile_operation)
    set_tests_properties(cli_profile_kernel cli_profile_operation cli_profile_kernel_artifacts
      cli_profile_operation_artifacts PROPERTIES LABELS "cuda;profile")
  else()
    add_test(NAME cli_reject_profile_without_cuda COMMAND matmul_bench --variant cuda-basic --n 2 --profile-only)
    set_tests_properties(cli_reject_profile_without_cuda PROPERTIES WILL_FAIL TRUE)
  endif()
endif()
