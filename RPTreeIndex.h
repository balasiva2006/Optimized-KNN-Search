#ifndef RPTREEINDEX_H
#define RPTREEINDEX_H

#include "TreeIndex.h"
#include "DataVector.h"
#include <vector>
#include <memory>
#include <queue>
#include <random>

struct RPNode {
    int dataIndex; // -1 if internal node, index in dataset if leaf
    DataVector projectionVector;
    double medianProjection;
    
    std::unique_ptr<RPNode> left;
    std::unique_ptr<RPNode> right;

    // Leaf constructor
    RPNode(int idx) : dataIndex(idx), projectionVector(0), medianProjection(0), left(nullptr), right(nullptr) {}
    
    // Internal node constructor
    RPNode(const DataVector& projVec, double median) 
        : dataIndex(-1), projectionVector(projVec), medianProjection(median), left(nullptr), right(nullptr) {}
};

class RPTreeIndex : public TreeIndex {
private:
    std::unique_ptr<RPNode> root;
    const std::vector<DataVector>* datasetRef;
    
    std::mt19937 rng; // Random number generator

    DataVector generateRandomUnitVector(int dimension);
    std::unique_ptr<RPNode> buildTree(std::vector<int>& indices, int depth);
    void searchKNNRecursive(RPNode* node, const DataVector& query, int k, std::priority_queue<std::pair<double, int>>& maxHeap);

public:
    RPTreeIndex();
    
    void makeIndex(const std::vector<DataVector>& dataset) override;
    std::vector<int> searchKNN(const DataVector& query, int k) override;
};

#endif // RPTREEINDEX_H
