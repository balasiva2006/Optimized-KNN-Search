#include "RPTreeIndex.h"
#include <algorithm>
#include <numeric>

RPTreeIndex::RPTreeIndex() : root(nullptr), datasetRef(nullptr) {
    std::random_device rd;
    rng.seed(rd());
}

DataVector RPTreeIndex::generateRandomUnitVector(int dimension) {
    std::normal_distribution<double> dist(0.0, 1.0);
    std::vector<double> coords(dimension);
    double normSq = 0.0;
    
    for (int i = 0; i < dimension; ++i) {
        coords[i] = dist(rng);
        normSq += coords[i] * coords[i];
    }
    
    double norm = std::sqrt(normSq);
    for (int i = 0; i < dimension; ++i) {
        coords[i] /= norm;
    }
    
    return DataVector(coords);
}

void RPTreeIndex::makeIndex(const std::vector<DataVector>& dataset) {
    if (dataset.empty()) return;
    
    datasetRef = &dataset;
    std::vector<int> indices(dataset.size());
    std::iota(indices.begin(), indices.end(), 0);
    
    root = buildTree(indices, 0);
}

std::unique_ptr<RPNode> RPTreeIndex::buildTree(std::vector<int>& indices, int depth) {
    if (indices.empty()) {
        return nullptr;
    }

    if (indices.size() == 1) {
        return std::make_unique<RPNode>(indices[0]);
    }

    int dim = (*datasetRef)[0].getDimension();
    DataVector projVec = generateRandomUnitVector(dim);

    // Project all points onto the random vector
    std::vector<std::pair<double, int>> projections;
    projections.reserve(indices.size());
    for (int idx : indices) {
        double proj = projVec.dotProduct((*datasetRef)[idx]);
        projections.push_back({proj, idx});
    }

    // Sort to find median
    std::sort(projections.begin(), projections.end());

    size_t medianIdx = projections.size() / 2;
    double medianVal = projections[medianIdx].first;

    auto node = std::make_unique<RPNode>(projVec, medianVal);

    std::vector<int> leftIndices;
    std::vector<int> rightIndices;
    
    for (size_t i = 0; i < projections.size(); ++i) {
        if (i < medianIdx) {
            leftIndices.push_back(projections[i].second);
        } else {
            rightIndices.push_back(projections[i].second);
        }
    }

    node->left = buildTree(leftIndices, depth + 1);
    node->right = buildTree(rightIndices, depth + 1);

    return node;
}

void RPTreeIndex::searchKNNRecursive(RPNode* node, const DataVector& query, int k, std::priority_queue<std::pair<double, int>>& maxHeap) {
    if (!node) return;

    if (node->dataIndex != -1) {
        // Leaf node
        const DataVector& nodeData = (*datasetRef)[node->dataIndex];
        double dist = query.euclideanDistance(nodeData);

        if (maxHeap.size() < static_cast<size_t>(k)) {
            maxHeap.push({dist, node->dataIndex});
        } else if (dist < maxHeap.top().first) {
            maxHeap.pop();
            maxHeap.push({dist, node->dataIndex});
        }
        return;
    }

    // Internal node
    double queryProj = node->projectionVector.dotProduct(query);
    double diff = queryProj - node->medianProjection;
    
    RPNode* firstNode = diff <= 0 ? node->left.get() : node->right.get();
    RPNode* secondNode = diff <= 0 ? node->right.get() : node->left.get();

    // Traverse the first branch
    searchKNNRecursive(firstNode, query, k, maxHeap);

    // RP-Trees typically don't have rigorous bounds to prune like KD-Trees,
    // but we check if the projected distance to the hyperplane is smaller than the worst nearest neighbor so far.
    // However, RP-Trees are often used for approximate search. To make it exact or more robust:
    if (maxHeap.size() < static_cast<size_t>(k) || std::abs(diff) < maxHeap.top().first) {
        searchKNNRecursive(secondNode, query, k, maxHeap);
    }
}

std::vector<int> RPTreeIndex::searchKNN(const DataVector& query, int k) {
    if (!root || !datasetRef || k <= 0) return {};

    std::priority_queue<std::pair<double, int>> maxHeap;
    searchKNNRecursive(root.get(), query, k, maxHeap);

    std::vector<int> result;
    while (!maxHeap.empty()) {
        result.push_back(maxHeap.top().second);
        maxHeap.pop();
    }
    
    std::reverse(result.begin(), result.end());
    return result;
}
