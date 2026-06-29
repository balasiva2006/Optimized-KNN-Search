#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>
#include "DataVector.h"
#include "KDTreeIndex.h"
#include "RPTreeIndex.h"

using namespace std;
using namespace std::chrono;

// Function to generate random high-dimensional dataset
vector<DataVector> generateDataset(int numPoints, int dimension, int seed = 42) {
    vector<DataVector> dataset;
    dataset.reserve(numPoints);
    mt19937 rng(seed);
    normal_distribution<double> dist(0.0, 100.0);

    for (int i = 0; i < numPoints; ++i) {
        vector<double> coords(dimension);
        for (int d = 0; d < dimension; ++d) {
            coords[d] = dist(rng);
        }
        dataset.emplace_back(coords);
    }
    return dataset;
}

// Brute-force KNN for baseline comparison
vector<int> bruteForceKNN(const vector<DataVector>& dataset, const DataVector& query, int k) {
    vector<pair<double, int>> distances;
    distances.reserve(dataset.size());
    
    for (size_t i = 0; i < dataset.size(); ++i) {
        distances.push_back({query.euclideanDistance(dataset[i]), i});
    }
    
    sort(distances.begin(), distances.end());
    
    vector<int> result;
    for (int i = 0; i < k && i < static_cast<int>(distances.size()); ++i) {
        result.push_back(distances[i].second);
    }
    return result;
}

// Evaluate index
void evaluateIndex(TreeIndex* index, const string& name, const vector<DataVector>& dataset, const vector<DataVector>& queries, int k, const vector<vector<int>>& trueLabels) {
    cout << "=== Evaluating " << name << " ===" << endl;
    
    // Measure build time
    auto startBuild = high_resolution_clock::now();
    index->makeIndex(dataset);
    auto endBuild = high_resolution_clock::now();
    cout << "Build Time: " << duration_cast<milliseconds>(endBuild - startBuild).count() << " ms" << endl;

    // Measure query time
    int correctCount = 0;
    int totalCount = queries.size() * k;
    
    auto startQuery = high_resolution_clock::now();
    for (size_t i = 0; i < queries.size(); ++i) {
        vector<int> result = index->searchKNN(queries[i], k);
        
        // Calculate overlap with true labels (approximate recall)
        for (int idx : result) {
            if (find(trueLabels[i].begin(), trueLabels[i].end(), idx) != trueLabels[i].end()) {
                correctCount++;
            }
        }
    }
    auto endQuery = high_resolution_clock::now();
    
    auto durationQuery = duration_cast<milliseconds>(endQuery - startQuery).count();
    double qps = queries.size() / (durationQuery / 1000.0 + 1e-9);
    double recall = static_cast<double>(correctCount) / totalCount;
    
    cout << "Query Time: " << durationQuery << " ms" << endl;
    cout << "QPS: " << qps << " queries/sec" << endl;
    cout << "Recall (Accuracy): " << (recall * 100.0) << "%" << endl;
    cout << endl;
}

int main() {
    int numPoints = 10000;
    int dimension = 50;  // High-dimensional data
    int numQueries = 100;
    int k = 10;
    
    cout << "Generating dataset..." << endl;
    vector<DataVector> dataset = generateDataset(numPoints, dimension, 42);
    vector<DataVector> queries = generateDataset(numQueries, dimension, 123);
    
    // Get true nearest neighbors via brute-force
    cout << "Computing true nearest neighbors via brute-force..." << endl;
    vector<vector<int>> trueLabels(numQueries);
    auto startBf = high_resolution_clock::now();
    for (size_t i = 0; i < queries.size(); ++i) {
        trueLabels[i] = bruteForceKNN(dataset, queries[i], k);
    }
    auto endBf = high_resolution_clock::now();
    cout << "Brute-force Query Time: " << duration_cast<milliseconds>(endBf - startBf).count() << " ms" << endl << endl;

    KDTreeIndex kdTree;
    evaluateIndex(&kdTree, "KD-Tree", dataset, queries, k, trueLabels);

    RPTreeIndex rpTree;
    evaluateIndex(&rpTree, "RP-Tree", dataset, queries, k, trueLabels);

    return 0;
}
