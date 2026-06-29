#ifndef DATAVECTOR_H
#define DATAVECTOR_H

#include <vector>
#include <cmath>
#include <stdexcept>

class DataVector {
private:
    std::vector<double> coordinates;

public:
    // Constructors
    DataVector();
    explicit DataVector(int dimension);
    DataVector(const std::vector<double>& coords);

    // Copy and Move semantics
    DataVector(const DataVector& other) = default;
    DataVector& operator=(const DataVector& other) = default;
    DataVector(DataVector&& other) noexcept = default;
    DataVector& operator=(DataVector&& other) noexcept = default;

    // Accessors
    size_t getDimension() const;
    double get(size_t index) const;
    void set(size_t index, double value);

    // Distance metrics
    double euclideanDistance(const DataVector& other) const;

    // For random projection
    double dotProduct(const DataVector& other) const;
};

#endif // DATAVECTOR_H
