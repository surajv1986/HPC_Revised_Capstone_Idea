cmake_minimum_required(VERSION 3.18)
project(matrix_multiplication_hpc VERSION 0.1.0 LANGUAGES CXX)

option(MATMUL_ENABLE_CUDA "Build the basic and tiled NVIDIA CUDA implementations" OFF)
option(MATMUL_ENABLE_CPU_LOCALITY "Build the separate opt-in CPU locality experiment" OFF)
option(MATMUL_CUDA_FMAD "Let nvcc fuse multiply-add in the CUDA kernels. Changes rounding; only for the FMA cost experiment" OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(Threads REQUIRED)
include(CTest)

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

if(MATMUL_ENABLE_CPU_LOCALITY)
  add_library(cpu_locality_core src/cpu_locality.cpp)
  target_include_directories(cpu_locality_core PUBLIC include)
  target_link_libraries(cpu_locality_core PUBLIC matmul_core)
  if(MSVC)
    target_compile_options(cpu_locality_core PRIVATE /W4 /fp:precise)
  else()
    target_compile_options(cpu_locality_core PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
  endif()
  add_executable(cpu_locality_bench src/cpu_locality_main.cpp)
  target_link_libraries(cpu_locality_bench PRIVATE cpu_locality_core)
  target_compile_definitions(cpu_locality_bench PRIVATE
    MATMUL_COMPILER_ID="${CMAKE_CXX_COMPILER_ID}"
    MATMUL_COMPILER_VERSION="${CMAKE_CXX_COMPILER_VERSION}"
    MATMUL_BUILD_TYPE="$<CONFIG>"
    MATMUL_BUILD_FLAGS="${_reported_cxx_flags}")
  add_executable(cache_latency_probe src/cache_latency_probe.cpp)
  if(BUILD_TESTING)
    add_executable(test_cpu_locality tests/test_cpu_locality.cpp)
    target_link_libraries(test_cpu_locality PRIVATE cpu_locality_core)
    add_test(NAME cpu_locality_correctness COMMAND test_cpu_locality)
    add_test(NAME cpu_locality_observed_team COMMAND test_cpu_locality --expect-thread-limit)
    set_tests_properties(cpu_locality_observed_team PROPERTIES ENVIRONMENT "OMP_THREAD_LIMIT=2")
    add_executable(test_cpu_locality_cli tests/test_cpu_locality_cli.cpp)
    add_test(NAME cpu_locality_cli_artifacts COMMAND test_cpu_locality_cli $<TARGET_FILE:cpu_locality_bench>)
    set_tests_properties(cpu_locality_correctness cpu_locality_observed_team cpu_locality_cli_artifacts
      PROPERTIES LABELS "cpu-locality" TIMEOUT 120)
  endif()
endif()

if(MATMUL_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR "CUDA requested but nvcc was not found. Use -DMATMUL_ENABLE_CUDA=OFF for the CPU build.")
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  if(MATMUL_CUDA_FMAD)
    set(_matmul_fmad true)
  else()
    set(_matmul_fmad false)
  endif()
  add_library(matmul_gpu src/gpu.cu src/gpu_multi.cu)
  target_include_directories(matmul_gpu PUBLIC include)
  set_target_properties(matmul_gpu PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_compile_options(matmul_gpu PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    $<$<COMPILE_LANGUAGE:CUDA>:--fmad=${_matmul_fmad}>)
  target_link_libraries(matmul_gpu PUBLIC CUDA::cudart)
  target_link_libraries(matmul_gpu PUBLIC Threads::Threads)
  if(BUILD_TESTING)
    target_compile_definitions(matmul_gpu PUBLIC MATMUL_ENABLE_TEST_HOOKS=1)
  endif()
  target_link_libraries(matmul_bench PRIVATE matmul_gpu)
  matmul_reported_flags(CUDA "-lineinfo --fmad=${_matmul_fmad}" _reported_cuda_flags)
  string(REPLACE ";" "," _reported_cuda_architectures "${CMAKE_CUDA_ARCHITECTURES}")
  target_compile_definitions(matmul_bench PRIVATE
    MATMUL_HAS_CUDA=1
    MATMUL_CUDA_FMAD_VALUE="${_matmul_fmad}"
    MATMUL_CUDA_COMPILER_ID="${CMAKE_CUDA_COMPILER_ID}"
    MATMUL_CUDA_COMPILER_VERSION="${CMAKE_CUDA_COMPILER_VERSION}"
    MATMUL_CUDA_ARCHITECTURES="${_reported_cuda_architectures}"
    MATMUL_CUDA_BUILD_FLAGS="${_reported_cuda_flags}")
endif()

if(BUILD_TESTING)
  add_executable(test_gpu_execution tests/test_gpu_execution.cpp)
  target_include_directories(test_gpu_execution PRIVATE include)
  target_link_libraries(test_gpu_execution PRIVATE Threads::Threads)
  add_test(NAME gpu_worker_failure_handling COMMAND test_gpu_execution)
  # These regression targets use host doubles, never production CUDA kernels.
  add_executable(test_scope_bench src/main.cpp tests/fake_gpu.cpp)
  target_link_libraries(test_scope_bench PRIVATE matmul_core)
  target_compile_definitions(test_scope_bench PRIVATE MATMUL_HAS_CUDA=1)
  add_executable(test_scope_artifacts tests/test_scope_artifacts.cpp)
  foreach(_case resident operation runtime)
    set(_scope_output "${CMAKE_CURRENT_BINARY_DIR}/test-host-doubles/${_case}")
    add_test(NAME scope_${_case}_reject COMMAND test_scope_bench --variant cuda-multi --n 2 --input manual
      --warmup 1 --repeats 1 --output-dir "${_scope_output}")
    add_test(NAME scope_${_case}_artifacts COMMAND test_scope_artifacts "${_scope_output}" ${_case})
    set_tests_properties(scope_${_case}_reject PROPERTIES WILL_FAIL TRUE FIXTURES_SETUP "scope_${_case}" LABELS "host-test-double")
    set_tests_properties(scope_${_case}_artifacts PROPERTIES FIXTURES_REQUIRED "scope_${_case}" LABELS "host-test-double")
  endforeach()
  set_tests_properties(scope_resident_reject PROPERTIES ENVIRONMENT "MATMUL_FAKE_CORRUPT_RESIDENT=1")
  set_tests_properties(scope_operation_reject PROPERTIES ENVIRONMENT "MATMUL_FAKE_CORRUPT_OPERATION=1")
  set_tests_properties(scope_runtime_reject PROPERTIES ENVIRONMENT "MATMUL_FAKE_WORKER_FAILURE=1")
  foreach(_case multi inactive)
    if(_case STREQUAL inactive)
      set(_scope_n 1)
      set(_scope_kind kernel)
    else()
      set(_scope_n 17)
      set(_scope_kind operation)
    endif()
    set(_scope_output "${CMAKE_CURRENT_BINARY_DIR}/test-host-doubles/${_case}")
    add_test(NAME scope_${_case}_profile COMMAND test_scope_bench --variant cuda-multi --n ${_scope_n}
      --warmup 1 --repeats 2 --profile-only --profile-scope ${_scope_kind} --output-dir "${_scope_output}")
    add_test(NAME scope_${_case}_artifacts COMMAND test_scope_artifacts "${_scope_output}" ${_case})
    set_tests_properties(scope_${_case}_profile PROPERTIES FIXTURES_SETUP "scope_${_case}" LABELS "host-test-double")
    set_tests_properties(scope_${_case}_artifacts PROPERTIES FIXTURES_REQUIRED "scope_${_case}" LABELS "host-test-double")
  endforeach()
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
  if(MATMUL_ENABLE_CUDA)
    add_executable(test_cuda tests/test_cuda.cpp)
    target_link_libraries(test_cuda PRIVATE matmul_core matmul_gpu)
    add_test(NAME cuda_correctness COMMAND test_cuda)
    set_tests_properties(cuda_correctness PROPERTIES LABELS "cuda")
    add_executable(test_cuda_multi tests/test_cuda_multi.cpp)
    target_link_libraries(test_cuda_multi PRIVATE matmul_core matmul_gpu)
    add_test(NAME cuda_multi_correctness COMMAND test_cuda_multi)
    set_tests_properties(cuda_multi_correctness PROPERTIES LABELS "cuda;multi" SKIP_RETURN_CODE 77 TIMEOUT 180)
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
