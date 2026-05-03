cmake_minimum_required(VERSION 3.16)
project(learned_index_benchmark CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")

add_executable(benchmark src/benchmark.cpp)
target_include_directories(benchmark PRIVATE include)

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

add_executable(benchmark_dynamic src/benchmark_dynamic.cpp)
target_include_directories(benchmark_dynamic PRIVATE include)

add_executable(benchmark_keys src/benchmark_keys.cpp)
target_include_directories(benchmark_keys PRIVATE include)

add_executable(benchmark_dedup src/benchmark_dedup.cpp)
target_include_directories(benchmark_dedup PRIVATE include)
