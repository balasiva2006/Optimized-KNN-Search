#include "DataVector.h"

DataVector::DataVector() {}

DataVector::DataVector(int dimension) : coordinates(dimension, 0.0) {}

DataVector::DataVector(const std::vector<double>& coords) : coordinates(coords) {}

size_t DataVector::getDimension() const {
    return coordinates.size();
}

double DataVector::get(size_t index) const {
    if (index >= coordinates.size()) {
        throw std::out_of_range("Index out of bounds");
    }
    return coordinates[index];
}

void DataVector::set(size_t index, double value) {
    if (index >= coordinates.size()) {
        throw std::out_of_range("Index out of bounds");
    }
    coordinates[index] = value;
}

double DataVector::euclideanDistance(const DataVector& other) const {
    if (getDimension() != other.getDimension()) {
        throw std::invalid_argument("Dimensions must match for distance calculation");
    }
    
    double sumSq = 0.0;
    for (size_t i = 0; i < coordinates.size(); ++i) {
        double diff = coordinates[i] - other.coordinates[i];
        sumSq += diff * diff;
    }
    return std::sqrt(sumSq);
}

double DataVector::dotProduct(const DataVector& other) const {
    if (getDimension() != other.getDimension()) {
        throw std::invalid_argument("Dimensions must match for dot product");
    }

    double product = 0.0;
    for (size_t i = 0; i < coordinates.size(); ++i) {
        product += coordinates[i] * other.coordinates[i];
    }
    return product;
}
