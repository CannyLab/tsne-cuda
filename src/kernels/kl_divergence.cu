/*
    KL divergence between the input similarities P and the embedding
    similarities Q (#75).
*/

#include "include/kernels/kl_divergence.h"
#include "include/util/cuda_utils.h"
#include <cmath>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>

namespace
{

// One entry's term, w P_ij log(P_ij / Q_ij), where Q_ij = 1 / ((1 + d_ij^2) Z)
// and w is the entry's weight.
template <int D>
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
        float diff[D];
#pragma unroll
        for (int d = 0; d < D; d++)
            diff[d] = points[d * num_points + i] - points[d * num_points + j];
        float squared_distance = diff[0] * diff[0];
#pragma unroll
        for (int d = 1; d < D; d++)
            squared_distance += diff[d] * diff[d];
        return pij_kl_weights[entry] * static_cast<double>(p) *
               (static_cast<double>(logf(p)) + static_cast<double>(log1pf(squared_distance)) + log_normalization);
    }
};

} // namespace

namespace
{
template <int D>
double SumKlTerms(
    thrust::device_vector<float> &pij_device,
    thrust::device_vector<int> &pij_indices_device,
    thrust::device_vector<uint8_t> &pij_kl_weights_device,
    thrust::device_vector<float> &points_device,
    const float normalization,
    const int num_points,
    const int num_neighbors)
{
    const KlTerm<D> term = {
        thrust::raw_pointer_cast(pij_device.data()),
        thrust::raw_pointer_cast(pij_indices_device.data()),
        thrust::raw_pointer_cast(pij_kl_weights_device.data()),
        thrust::raw_pointer_cast(points_device.data()),
        num_points,
        num_neighbors,
        std::log(static_cast<double>(normalization))};
    // A reduction without atomics, so the result is the same on every run.
    return thrust::transform_reduce(
        thrust::counting_iterator<int>(0),
        thrust::counting_iterator<int>(num_points * num_neighbors),
        term, 0.0, thrust::plus<double>());
}
} // namespace

float tsnecuda::ComputeKlDivergence(
    thrust::device_vector<float> &pij_device,
    thrust::device_vector<int> &pij_indices_device,
    thrust::device_vector<uint8_t> &pij_kl_weights_device,
    thrust::device_vector<float> &points_device,
    const float normalization,
    const int num_points,
    const int num_neighbors,
    const int num_components)
{
    double kl;
    switch (num_components)
    {
    case 1:
        kl = SumKlTerms<1>(pij_device, pij_indices_device, pij_kl_weights_device, points_device,
                           normalization, num_points, num_neighbors);
        break;
    case 2:
        kl = SumKlTerms<2>(pij_device, pij_indices_device, pij_kl_weights_device, points_device,
                           normalization, num_points, num_neighbors);
        break;
    case 3:
        kl = SumKlTerms<3>(pij_device, pij_indices_device, pij_kl_weights_device, points_device,
                           normalization, num_points, num_neighbors);
        break;
    default:
        throw tsnecuda::Error("The KL divergence supports 1, 2 or 3 dimensions.");
    }
    return static_cast<float>(kl);
}
