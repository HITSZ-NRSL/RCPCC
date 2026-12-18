# Replication build wrapper: builds the upstream project in ../src unchanged
# (library pcc_lib + example) and adds the headless benchmark rcpcc_bench.
cmake_minimum_required(VERSION 3.20)
project(rcpcc_replication CXX)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../src ${CMAKE_CURRENT_BINARY_DIR}/rcpcc)

find_package(OpenCV REQUIRED)
find_package(PCL REQUIRED COMPONENTS common kdtree)

add_executable(rcpcc_bench rcpcc_bench.cpp)
target_include_directories(rcpcc_bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/utils
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/modules
    ${OpenCV_INCLUDE_DIRS}
    ${PCL_INCLUDE_DIRS})
target_link_libraries(rcpcc_bench pcc_lib ${PCL_LIBRARIES})
