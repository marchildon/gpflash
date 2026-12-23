# The C++ examples. GpFlash's own build compiles them and runs each as a test. Built from this directory, they show how
# a project of yours uses an installed GpFlash:
#
#   cmake -S examples -B build_examples -DCMAKE_PREFIX_PATH=<where GpFlash is installed>
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.22)
    project(GpFlashExamples LANGUAGES CXX)
    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    endif()
    include(CTest)
    find_package(GpFlash CONFIG REQUIRED)
endif()

foreach(_example IN ITEMS fit_and_predict gradient_enhanced update_and_check)
    add_executable(example_${_example} cpp/${_example}.cpp)
    target_link_libraries(example_${_example} PRIVATE GpFlash::GpFlash)
    if(NOT MSVC)
        # Speed only; the README's "Compiling the headers" says what each does.
        target_compile_options(example_${_example} PRIVATE -funroll-loops -fno-math-errno)
    endif()
    if(BUILD_TESTING)
        add_test(NAME example_${_example} COMMAND example_${_example})
    endif()
endforeach()
