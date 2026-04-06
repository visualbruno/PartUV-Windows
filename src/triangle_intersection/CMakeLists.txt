# lscm-src/CMakeLists.txt

# Note: We don't need to redefine the basic project settings since they're inherited
# from the parent CMakeLists.txt

# Define LSCM source files

# We don't need cmake_minimum_required or project() calls here since they're handled by the root CMakeLists.txt

set(TRIANGLE_SOURCES
    triangleHelper.cpp
)

# Create a static library instead of a Python module
add_library(triangle_intersection STATIC ${TRIANGLE_SOURCES})


# Add include directories
target_include_directories(triangle_intersection
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}  # For header files in this directory
)

# Link against required libraries
target_link_libraries(triangle_intersection
    PRIVATE
        OpenMP::OpenMP_CXX
        partuv_easy_profiler
)