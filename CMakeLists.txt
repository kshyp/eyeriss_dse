cmake_minimum_required(VERSION 3.16)
project(accel_sim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find SystemC
find_package(SystemC QUIET)
if(NOT SystemC_FOUND)
    find_path(SYSTEMC_INCLUDE_DIR systemc
        PATHS /usr/include /usr/local/include
        PATH_SUFFIXES systemc)
    find_library(SYSTEMC_LIBRARY systemc
        PATHS /usr/lib /usr/local/lib /usr/lib/x86_64-linux-gnu)
    if(SYSTEMC_INCLUDE_DIR AND SYSTEMC_LIBRARY)
        set(SystemC_FOUND TRUE)
        set(SystemC_INCLUDE_DIRS ${SYSTEMC_INCLUDE_DIR})
        set(SystemC_LIBRARIES ${SYSTEMC_LIBRARY})
    endif()
endif()

if(NOT SystemC_FOUND)
    message(FATAL_ERROR "SystemC not found")
endif()

message(STATUS "SystemC include: ${SystemC_INCLUDE_DIRS}")
message(STATUS "SystemC library: ${SystemC_LIBRARIES}")

# Find pybind11
find_package(pybind11 REQUIRED)
if(NOT pybind11_FOUND)
    execute_process(COMMAND python3 -m pybind11 --cmakedir OUTPUT_VARIABLE PYBIND11_CMAKE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(PYBIND11_CMAKE_DIR)
        list(APPEND CMAKE_PREFIX_PATH ${PYBIND11_CMAKE_DIR})
        find_package(pybind11 REQUIRED)
    endif()
endif()

# nlohmann/json is header-only
find_package(nlohmann_json 3.0 QUIET)
if(NOT nlohmann_json_FOUND)
    find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp
        PATHS /usr/include /usr/local/include)
    if(NLOHMANN_JSON_INCLUDE_DIR)
        include_directories(${NLOHMANN_JSON_INCLUDE_DIR})
    endif()
endif()

include_directories(${SystemC_INCLUDE_DIRS})
link_directories(${SystemC_LIBRARY_DIRS})

# Helper library providing sc_main for SystemC shared library
add_library(scmain SHARED src/sc_main_helper.cpp)
set_target_properties(scmain PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/accel_sim
)

pybind11_add_module(_core
    src/pybind_wrapper.cpp
    src/top.cpp
    src/pe_array.cpp
    src/memory_hierarchy.cpp
    src/noc_mesh.cpp
    src/workload_runner.cpp
)

target_link_options(_core PRIVATE -Wl,-E)
target_link_libraries(_core PRIVATE ${SystemC_LIBRARIES})
if(nlohmann_json_FOUND)
    target_link_libraries(_core PRIVATE nlohmann_json::nlohmann_json)
endif()

set_target_properties(_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/accel_sim
)
