#ifndef KDTREEINDEX_H
#define KDTREEINDEX_H

#include "TreeIndex.h"
#include "DataVector.h"
#include <vector>
#include <memory>
#include <queue>

struct KDNode {
    int dataIndex; // Index in the original dataset
    std::unique_ptr<KDNode> left;
    std::unique_ptr<KDNode> right;

    KDNode(int idx) : dataIndex(idx), left(nullptr), right(nullptr) {}
};

class KDTreeIndex : public TreeIndex {
private:
    std::unique_ptr<KDNode> root;
    const std::vector<DataVector>* datasetRef; // Pointer to avoid copying data

    std::unique_ptr<KDNode> buildTree(std::vector<int>& indices, int depth);
    void searchKNNRecursive(KDNode* node, const DataVector& query, int k, int depth, std::priority_queue<std::pair<double, int>>& maxHeap);

public:
    KDTreeIndex();
    
    void makeIndex(const std::vector<DataVector>& dataset) override;
    std::vector<int> searchKNN(const DataVector& query, int k) override;
};

#endif // KDTREEINDEX_H
