#ifndef TREEINDEX_H
#define TREEINDEX_H

#include "DataVector.h"
#include <vector>

class TreeIndex {
public:
    virtual ~TreeIndex() = default;

    // Build the tree index from a dataset
    virtual void makeIndex(const std::vector<DataVector>& dataset) = 0;

    // Execute KNN query to find the 'k' nearest neighbors of 'query'
    // Returns indices of the nearest neighbors in the original dataset
    virtual std::vector<int> searchKNN(const DataVector& query, int k) = 0;
};

#endif // TREEINDEX_H
