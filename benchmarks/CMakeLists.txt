# The benchmark program, a project of its own so that it can time any checkout of GpFlash, one without this directory
# included: -DGPFLASH_SOURCE_DIR=<checkout>. See README.md beside this file.
cmake_minimum_required(VERSION 3.22)
project(GpFlashBenchmark LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(GPFLASH_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." CACHE PATH "The GpFlash checkout to time")
get_filename_component(GPFLASH_SOURCE_DIR "${GPFLASH_SOURCE_DIR}" ABSOLUTE)
# No timing uses the posterior cache, so the benchmark does not need HDF5.
set(GPFLASH_USE_HDF5 OFF CACHE BOOL "Build the posterior cache, which needs HDF5")
add_subdirectory("${GPFLASH_SOURCE_DIR}" gpflash)

add_executable(gpflash_benchmark gpflash_benchmark.cpp)
target_link_libraries(gpflash_benchmark PRIVATE GpFlash::GpFlash)
# The speed flags the README recommends and the Python module uses.
if(NOT MSVC)
    target_compile_options(gpflash_benchmark PRIVATE -funroll-loops -fno-math-errno)
endif()
