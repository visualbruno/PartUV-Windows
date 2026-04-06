cmake_minimum_required(VERSION 3.15)

include(FetchContent)


# set(ENV{NVCC_PREPEND_FLAGS} "--allow-unsupported-compiler")
# # (Optional) also initialize CMake's CUDA flags with it
# set(CMAKE_CUDA_FLAGS_INIT "--allow-unsupported-compiler")
set(CMAKE_CUDA_ARCHITECTURES 80 89 90 120)
if(NOT DEFINED CMAKE_CUDA_COMPILER)
  find_program(CMAKE_CUDA_COMPILER NAMES nvcc)
  if(NOT CMAKE_CUDA_COMPILER)
    if(UNIX)
      set(CMAKE_CUDA_COMPILER /usr/local/cuda-12.1/bin/nvcc)
      message(WARNING "Could not find 'nvcc' in PATH. Defaulting to /usr/local/cuda-12.1/bin/nvcc.")
    endif()
  endif()
endif()

project(partuv LANGUAGES CXX CUDA)

# Set up shared dependencies at the root level
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)


set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
# add_compile_definitions(CUDA_API_PER_THREAD_DEFAULT_STREAM=1)
add_compile_definitions(CUDA_API_PER_THREAD_DEFAULT_STREAM)

set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the build type")
# set(CMAKE_BUILD_TYPE "Debug" CACHE STRING "Choose the build type" FORCE)

# message(STATUS "CMake build type: ${CMAKE_BUILD_TYPE}")

if(MSVC)
  set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} /O2 /fp:fast")
  add_compile_definitions(_HAS_STD_BYTE=0)
  add_compile_definitions(NOMINMAX)
else()
  set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -ffast-math -mfpmath=sse -Ofast -fno-omit-frame-pointer -march=native")
endif()
# if(CMAKE_BUILD_TYPE STREQUAL "Release")
# elseif(CMAKE_BUILD_TYPE STREQUAL "Debug")
#     set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -O0")
#     add_compile_definitions(DEBUG_MODE)
# endif()

option(ENABLE_PROFILING "Enable or disable profiling timers" ON)
option(PARTUV_ENABLE_CGAL_SELF_INTERSECTION "Enable CGAL-based self-intersection checks when CGAL is available" ON)

# Define paths to shared dependencies
set(EXTERNAL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/extern")
# set(INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")
set(SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")

set(LIBIGL_INCLUDE_CANDIDATES
    "${EXTERNAL_DIR}/libigl/include"
    "${EXTERNAL_DIR}/libigl"
    "${CMAKE_CURRENT_SOURCE_DIR}/libigl/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/libigl"
)

set(LIBIGL_INCLUDE_DIR "")
foreach(_libigl_dir IN LISTS LIBIGL_INCLUDE_CANDIDATES)
  if(EXISTS "${_libigl_dir}/igl/read_triangle_mesh.h")
    set(LIBIGL_INCLUDE_DIR "${_libigl_dir}")
    break()
  endif()
endforeach()

if(NOT LIBIGL_INCLUDE_DIR)
  message(STATUS "libigl headers not found locally, fetching them with FetchContent")
  FetchContent_Declare(
    libigl
    URL https://github.com/libigl/libigl/archive/refs/tags/v2.5.0.zip
  )
  FetchContent_MakeAvailable(libigl)
  if(EXISTS "${libigl_SOURCE_DIR}/include/igl/read_triangle_mesh.h")
    set(LIBIGL_INCLUDE_DIR "${libigl_SOURCE_DIR}/include")
  elseif(EXISTS "${libigl_SOURCE_DIR}/igl/read_triangle_mesh.h")
    set(LIBIGL_INCLUDE_DIR "${libigl_SOURCE_DIR}")
  endif()
endif()

if(NOT LIBIGL_INCLUDE_DIR)
  message(FATAL_ERROR "libigl headers not found. Expected a local checkout under extern/libigl or libigl, or a successful FetchContent download.")
endif()

message(STATUS "Using libigl headers from: ${LIBIGL_INCLUDE_DIR}")
set(EIGEN_INCLUDE_CANDIDATES
    "${EXTERNAL_DIR}/eigen-3.4.0"
    "${EXTERNAL_DIR}/eigen"
    "${CMAKE_CURRENT_SOURCE_DIR}/eigen-3.4.0"
    "${CMAKE_CURRENT_SOURCE_DIR}/eigen"
)

set(EIGEN_INCLUDE_DIR "")
foreach(_eigen_dir IN LISTS EIGEN_INCLUDE_CANDIDATES)
  if(EXISTS "${_eigen_dir}/Eigen/Core")
    set(EIGEN_INCLUDE_DIR "${_eigen_dir}")
    break()
  endif()
endforeach()

if(NOT EIGEN_INCLUDE_DIR)
  message(FATAL_ERROR "Eigen headers not found. Expected one of: extern/eigen-3.4.0, extern/eigen, eigen-3.4.0, or eigen")
endif()

message(STATUS "Using Eigen headers from: ${EIGEN_INCLUDE_DIR}")
set(OPENABF_INCLUDE_DIR ${EXTERNAL_DIR}/OpenABF/include)
set(STB_INCLUDE_DIR ${EXTERNAL_DIR}/stb)

set(NLOHMANN_JSON_INCLUDE_CANDIDATES
    "${EXTERNAL_DIR}/json/include"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/extern"
)

set(NLOHMANN_JSON_INCLUDE_DIR "")
foreach(_nlohmann_dir IN LISTS NLOHMANN_JSON_INCLUDE_CANDIDATES)
  if(EXISTS "${_nlohmann_dir}/nlohmann/json.hpp")
    set(NLOHMANN_JSON_INCLUDE_DIR "${_nlohmann_dir}")
    break()
  endif()
endforeach()

if(NOT NLOHMANN_JSON_INCLUDE_DIR)
  message(FATAL_ERROR "nlohmann/json headers not found. Expected one of: extern/json/include/nlohmann/json.hpp or nlohmann/json.hpp at the project root.")
endif()

message(STATUS "Using nlohmann/json headers from: ${NLOHMANN_JSON_INCLUDE_DIR}")

# set(UVPSDK_ROOT "${EXTERNAL_DIR}/uvpackmaster"          # extern/uvpackmaster
#     CACHE PATH "Path to UVPackmaster SDK (include/ + lib/)")
# find_path(UVPCORE_INCLUDE_DIR
# NAMES uvpCore.hpp
# PATHS "${UVPSDK_ROOT}/include"
# NO_DEFAULT_PATH REQUIRED)

# find_library(UVPCORE_LIBRARY
#        NAMES uvpcore libuvpcore
#        PATHS "${UVPSDK_ROOT}/lib"
#        NO_DEFAULT_PATH REQUIRED)

# add_library(uvpcore_sdk SHARED IMPORTED GLOBAL)
# set_target_properties(uvpcore_sdk PROPERTIES
#         IMPORTED_LOCATION             "${UVPCORE_LIBRARY}"
#         INTERFACE_INCLUDE_DIRECTORIES "${UVPCORE_INCLUDE_DIR}")

#   file(GLOB UVP_LIBS "${UVPSDK_ROOT}/lib/libuvpcore.so")


#   if(UVP_LIBS)
#     install(FILES ${UVP_LIBS}  DESTINATION partuv/.libs)
#   endif()
# Make these paths available to all subprojects
include_directories(
    ${LIBIGL_INCLUDE_DIR}
    ${EIGEN_INCLUDE_DIR}
    ${STB_INCLUDE_DIR}
    ${OPENABF_INCLUDE_DIR}
    ${NLOHMANN_JSON_INCLUDE_DIR}
)

# include_directories(${EXTERNAL_DIR}/pybind11/include)
# include_directories("/usr/include/suitesparse")
# Find common dependencies

if(PARTUV_ENABLE_CGAL_SELF_INTERSECTION)
  find_package(CGAL QUIET)
endif()

if(CGAL_FOUND)
  message(STATUS "CGAL found: self-intersection checks enabled")
else()
  message(STATUS "CGAL not found: self-intersection checks disabled")
endif()

if(NOT TARGET partuv_easy_profiler)
  add_library(partuv_easy_profiler INTERFACE)
  target_include_directories(partuv_easy_profiler INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/extern/easy_profiler/include"
  )
  target_compile_definitions(partuv_easy_profiler INTERFACE
    EASY_PROFILER_VERSION_MAJOR=2
    EASY_PROFILER_VERSION_MINOR=1
    EASY_PROFILER_VERSION_PATCH=0
    EASY_DEFAULT_PORT=28077
    DISABLE_EASY_PROFILER=1
  )
endif()

find_package(yaml-cpp CONFIG QUIET)
if(NOT yaml-cpp_FOUND)
  message(STATUS "yaml-cpp not found, fetching it with FetchContent")
  FetchContent_Declare(
    yaml-cpp
    URL https://github.com/jbeder/yaml-cpp/archive/refs/tags/0.8.0.zip
  )
  FetchContent_MakeAvailable(yaml-cpp)
endif()

if(TARGET yaml-cpp::yaml-cpp)
  set(PARTUV_YAML_CPP_TARGET yaml-cpp::yaml-cpp)
elseif(TARGET yaml-cpp)
  set(PARTUV_YAML_CPP_TARGET yaml-cpp)
else()
  message(FATAL_ERROR "yaml-cpp target was not found after dependency resolution")
endif()

find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(CUDAToolkit REQUIRED) 

# Find pybind11 for Python bindings
find_package(pybind11 CONFIG REQUIRED)



# Add the LSCM library subdirectory
add_subdirectory(${EXTERNAL_DIR}/stb)
add_subdirectory(${SRC_DIR}/lscm)
add_subdirectory(${SRC_DIR}/triangle_intersection)



# add_subdirectory(${EXTERNAL_DIR}/pybind11)

# Collect source files:
# 1. Add main.cpp from the project root
option(USE_ALL_SRC_FILES "Use all .cpp files in src directory" ON)

if(USE_ALL_SRC_FILES)
    file(GLOB SOURCES "${SRC_DIR}/*.cpp")
    file(GLOB CUDA_SOURCES "${SRC_DIR}/*.cu")
    list(APPEND SOURCES ${CUDA_SOURCES})
    message(STATUS "Using all source files in ${SRC_DIR}")
else()
    set(SOURCES
        "${SRC_DIR}/Distortion.cpp"
        "${SRC_DIR}/IO.cpp"
    )
    message(STATUS "Using selected source files only")
endif()



set(ENV{OMP_NUM_THREADS} "8")

# Create Python module
# pybind11_add_module(partuv src/bindings.cpp)
pybind11_add_module(_core bindings.cpp ${SOURCES})

# --- allow device‐side lambdas & cross‐TU __device__ calls ---
set_target_properties(_core PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
)

target_compile_definitions(_core PRIVATE CUDA_API_PER_THREAD_DEFAULT_STREAM)



# --- pass NVCC flags only when compiling CUDA code ---
target_compile_options(_core PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:
    --expt-extended-lambda      # enable __device__ lambdas
    --expt-relaxed-constexpr    # (optional) allows constexpr on device
    --default-stream=per-thread 
  >
)
# Link the Python module with the same dependencies as the main executable
target_link_libraries(_core
    PUBLIC
        partuv_easy_profiler
        # uvpcore_sdk          
    PRIVATE
        igl_stb_image
        lscm_lib
        triangle_intersection
        OpenMP::OpenMP_CXX
        ${PARTUV_YAML_CPP_TARGET}
        CUDA::cudart
)

if(CGAL_FOUND)
  target_link_libraries(_core PRIVATE CGAL::CGAL)
  target_compile_definitions(_core PRIVATE PARTUV_WITH_CGAL=1)
else()
  target_compile_definitions(_core PRIVATE PARTUV_WITH_CGAL=0)
endif()

# Set include directories for the Python module
target_include_directories(_core PRIVATE 
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${LIBIGL_INCLUDE_DIR}
    ${EIGEN_INCLUDE_DIR}
    ${STB_INCLUDE_DIR}
    ${OPENABF_INCLUDE_DIR}
    ${NLOHMANN_JSON_INCLUDE_DIR}
)

# --- Add at the end of CMakeLists.txt ---
# install(TARGETS _core LIBRARY DESTINATION partuv)
install(TARGETS _core DESTINATION partuv)
# install(FILES DESTINATION partuv/.libs)

install(FILES
  ${CMAKE_CURRENT_SOURCE_DIR}/partuv/__init__.py
  ${CMAKE_CURRENT_SOURCE_DIR}/partuv/preprocess.py
  DESTINATION partuv)

install(DIRECTORY
  ${CMAKE_CURRENT_SOURCE_DIR}/preprocess_utils/
  DESTINATION partuv/preprocess_utils
  FILES_MATCHING
    PATTERN "*.py"
    PATTERN "*.yaml"
    PATTERN "*.yml"
    PATTERN "*.json"
    PATTERN "*.txt"
    PATTERN "*.pt"
    PATTERN "*.bin"
)
if(UNIX)
  set_target_properties(_core PROPERTIES
    BUILD_RPATH  "\$ORIGIN;\$ORIGIN/.libs"
    INSTALL_RPATH "\$ORIGIN;\$ORIGIN/.libs"
  )
endif()
