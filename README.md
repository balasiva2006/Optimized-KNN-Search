# High-Dimensional K-Nearest Neighbour (KNN) Search Engine 🚀

![C++ Standard](https://img.shields.io/badge/C%2B%2B-17-blue.svg)
![Build System](https://img.shields.io/badge/Build-CMake-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

A highly scalable, object-oriented K-Nearest Neighbour (KNN) Search Engine implemented in modern C++ (C++17). This project is designed to benchmark and combat the **"Curse of Dimensionality"** by comparing axis-aligned space partitioning against randomized space partitioning.

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Project Architecture](#-project-architecture)
- [Directory Structure](#-directory-structure)
- [Prerequisites](#-prerequisites)
- [Build Instructions](#-build-instructions)
  - [Using CMake](#using-cmake-recommended)
  - [Using G++ Directly](#using-g-directly)
- [Benchmarking & Performance](#-benchmarking--performance)
- [Usage](#-usage)

---

## 📖 Overview

Nearest Neighbour search is a fundamental operation in machine learning applications such as recommendation systems, pattern recognition, and image retrieval. While brute-force linear scanning works well for small datasets, it degrades significantly in high-dimensional spaces. 

This engine abstracts data representation from the underlying tree architecture, allowing seamless optimization and performance comparison between:
1. **KD-Trees**: Traditional axis-aligned spatial partitioning.
2. **Random Projection Trees (RP-Trees)**: Randomized spatial partitioning tailored for highly skewed, high-dimensional spaces.

---

## 🏗 Project Architecture

The core of the project relies on a plugin-like architecture emphasizing pure virtual methods and robust memory management:

- `DataVector`: An Abstract Data Type (ADT) encapsulating high-dimensional coordinate arrays and memory allocations to protect memory layouts. Includes distance metrics like Euclidean distance and dot products.
- `TreeIndex`: A strict abstract base class mandating pure virtual methods (`makeIndex`, `searchKNN`) for seamless integration of any indexing algorithm.
- `KDTreeIndex`: A structural index that splits data points by choosing coordinate-aligned hyperplanes alternating across dimensions at each tree depth.
- `RPTreeIndex`: A structural index utilizing randomized unit projection vectors to partition data, aiming to better balance splits in skewed high-dimensional datasets.

---

## 📁 Directory Structure

```text
kmeans/
│
├── CMakeLists.txt        # Build configuration for CMake
├── main.cpp              # Benchmarking suite and entry point
│
├── DataVector.h          # Data encapsulation ADT
├── DataVector.cpp
│
├── TreeIndex.h           # Abstract base class for spatial indexing
│
├── KDTreeIndex.h         # KD-Tree implementation
├── KDTreeIndex.cpp
│
├── RPTreeIndex.h         # Random Projection Tree implementation
└── RPTreeIndex.cpp
```

---

## ⚙️ Prerequisites

To compile and run this project, you need:
- **C++ Compiler**: A C++17 compatible compiler (e.g., `g++` 8.0+, `clang++` 7.0+, or MSVC).
- **CMake**: Version 3.10 or higher (for standard build configuration).

---

## 🚀 Build Instructions

### Using CMake (Recommended)

1. **Create a build directory:**
   ```bash
   mkdir build
   cd build
   ```
2. **Configure the project:**
   ```bash
   cmake ..
   ```
3. **Build the executable (Release mode for performance):**
   ```bash
   cmake --build . --config Release
   ```
4. **Run the benchmark:**
   ```bash
   # On Windows (PowerShell/CMD):
   .\Release\knn_engine.exe
   
   # On Linux/macOS:
   ./knn_engine
   ```

### Using G++ Directly

If you prefer to bypass CMake, you can compile the project manually from the root directory:

```bash
g++ -std=c++17 -O3 main.cpp DataVector.cpp KDTreeIndex.cpp RPTreeIndex.cpp -o knn_engine
```

Run the executable:
```bash
# On Windows
.\knn_engine.exe

# On Linux/macOS
./knn_engine
```

---

## 📊 Benchmarking & Performance

The engine includes a rigorous benchmarking suite inside `main.cpp` that automatically generates mock high-dimensional training datasets (e.g., $N=10,000$ points, $D=50$ dimensions). 

It evaluates both tree structures against a brute-force search baseline to measure:
- **Build Time (ms)**: Time taken to recursively construct the spatial tree.
- **Query Time (ms)**: Time taken to retrieve the nearest neighbours for a batch of query vectors.
- **Query-Per-Second (QPS)**: Throughput measurement representing the speed of the index.
- **Recall Accuracy (%)**: Verifies the exactness of the results retrieved by the structural indexes against the brute-force baseline.

*Expected behaviour: KD-Trees will excel in uniformly distributed datasets, while RP-Trees provide a resilient alternative when dealing with skewed data manifolds that degrade KD-Tree performance.*

---

## 💡 Usage

To adapt the engine for your own datasets, include the headers and construct your data using `DataVector`. Then instantiate the desired tree index:

```cpp
#include "DataVector.h"
#include "KDTreeIndex.h"

int main() {
    // 1. Prepare your dataset
    std::vector<DataVector> myDataset = /* ... */;
    
    // 2. Instantiate and build the tree
    KDTreeIndex kdTree;
    kdTree.makeIndex(myDataset);
    
    // 3. Query the tree
    DataVector query = /* ... */;
    int k = 10;
    std::vector<int> nearestNeighbours = kdTree.searchKNN(query, k);
    
    return 0;
}
```
