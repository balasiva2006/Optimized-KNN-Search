#include "KDTreeIndex.h"
#include <algorithm>
#include <numeric>

KDTreeIndex::KDTreeIndex() : root(nullptr), datasetRef(nullptr) {}

void KDTreeIndex::makeIndex(const std::vector<DataVector>& dataset) {
    if (dataset.empty()) return;
    
    datasetRef = &dataset;
    std::vector<int> indices(dataset.size());
    std::iota(indices.begin(), indices.end(), 0);
    
    root = buildTree(indices, 0);
}

std::unique_ptr<KDNode> KDTreeIndex::buildTree(std::vector<int>& indices, int depth) {
    if (indices.empty()) {
        return nullptr;
    }

    int dim = (*datasetRef)[0].getDimension();
    int axis = depth % dim;

    // Sort indices based on the coordinate of the chosen axis
    std::sort(indices.begin(), indices.end(), [this, axis](int a, int b) {
        return (*datasetRef)[a].get(axis) < (*datasetRef)[b].get(axis);
    });

    size_t medianIdx = indices.size() / 2;
    auto node = std::make_unique<KDNode>(indices[medianIdx]);

    std::vector<int> leftIndices(indices.begin(), indices.begin() + medianIdx);
    std::vector<int> rightIndices(indices.begin() + medianIdx + 1, indices.end());

    node->left = buildTree(leftIndices, depth + 1);
    node->right = buildTree(rightIndices, depth + 1);

    return node;
}

void KDTreeIndex::searchKNNRecursive(KDNode* node, const DataVector& query, int k, int depth, std::priority_queue<std::pair<double, int>>& maxHeap) {
    if (!node) return;

    int dim = query.getDimension();
    int axis = depth % dim;

    const DataVector& nodeData = (*datasetRef)[node->dataIndex];
    double dist = query.euclideanDistance(nodeData);

    if (maxHeap.size() < static_cast<size_t>(k)) {
        maxHeap.push({dist, node->dataIndex});
    } else if (dist < maxHeap.top().first) {
        maxHeap.pop();
        maxHeap.push({dist, node->dataIndex});
    }

    double axisDiff = query.get(axis) - nodeData.get(axis);
    
    KDNode* firstNode = axisDiff < 0 ? node->left.get() : node->right.get();
    KDNode* secondNode = axisDiff < 0 ? node->right.get() : node->left.get();

    // Traverse the first branch
    searchKNNRecursive(firstNode, query, k, depth + 1, maxHeap);

    // Check if we need to explore the other branch
    if (maxHeap.size() < static_cast<size_t>(k) || std::abs(axisDiff) < maxHeap.top().first) {
        searchKNNRecursive(secondNode, query, k, depth + 1, maxHeap);
    }
}

std::vector<int> KDTreeIndex::searchKNN(const DataVector& query, int k) {
    if (!root || !datasetRef || k <= 0) return {};

    std::priority_queue<std::pair<double, int>> maxHeap;
    searchKNNRecursive(root.get(), query, k, 0, maxHeap);

    std::vector<int> result;
    while (!maxHeap.empty()) {
        result.push_back(maxHeap.top().second);
        maxHeap.pop();
    }
    
    // The heap pops largest distance first, so we reverse to get closest first
    std::reverse(result.begin(), result.end());
    
    return result;
}
