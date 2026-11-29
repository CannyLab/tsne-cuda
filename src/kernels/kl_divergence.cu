/*
    KL divergence between the input similarities P and the embedding
    similarities Q (#75).
*/

#include "include/kernels/kl_divergence.h"
#include <cmath>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>

namespace
{

// One entry's term, w P_ij log(P_ij / Q_ij), where Q_ij = 1 / ((1 + d_ij^2) Z)
// and w is the entry's weight.
struct KlTerm
{
    const float *pij;
    const int *pij_indices;
    const uint8_t *pij_kl_weights;
    const float *points;
    int num_points;
    int num_neighbors;
    double log_normalization;

    __host__ __device__ double operator()(const int entry) const
    {
        const float p = pij[entry];
        const int i = entry / num_neighbors;
        const int j = pij_indices[entry];
        if (p <= 0.0f || i == j)
            return 0.0;
        const float dx = points[i] - points[j];
        const float dy = points[num_points + i] - points[num_points + j];
        return pij_kl_weights[entry] * static_cast<double>(p) *
               (static_cast<double>(logf(p)) + static_cast<double>(log1pf(dx * dx + dy * dy)) + log_normalization);
    }
};

} // namespace

float tsnecuda::ComputeKlDivergence(
    thrust::device_vector<float> &pij_device,
    thrust::device_vector<int> &pij_indices_device,
    thrust::device_vector<uint8_t> &pij_kl_weights_device,
    thrust::device_vector<float> &points_device,
    const float normalization,
    const int num_points,
    const int num_neighbors)
{
    const KlTerm term = {
        thrust::raw_pointer_cast(pij_device.data()),
        thrust::raw_pointer_cast(pij_indices_device.data()),
        thrust::raw_pointer_cast(pij_kl_weights_device.data()),
        thrust::raw_pointer_cast(points_device.data()),
        num_points,
        num_neighbors,
        std::log(static_cast<double>(normalization))};
    // A reduction without atomics, so the result is the same on every run.
    const double kl = thrust::transform_reduce(
        thrust::counting_iterator<int>(0),
        thrust::counting_iterator<int>(num_points * num_neighbors),
        term, 0.0, thrust::plus<double>());
    return static_cast<float>(kl);
}
