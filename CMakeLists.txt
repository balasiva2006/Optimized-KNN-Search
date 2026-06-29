cmake_minimum_required(VERSION 3.10)
project(KNNSearchEngine VERSION 1.0)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# Add optimizations for performance benchmarking
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native")

add_executable(knn_engine
    main.cpp
    DataVector.cpp
    KDTreeIndex.cpp
    RPTreeIndex.cpp
)
