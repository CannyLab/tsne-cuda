#ifndef SRC_INCLUDE_KERNELS_EXACT_REPULSION_H_
#define SRC_INCLUDE_KERNELS_EXACT_REPULSION_H_

#include "common.h"
#include "options.h"
#include "util/cuda_utils.h"

namespace tsnecuda
{

// The repulsive forces sum_j q_ij^2 (y_i - y_j) summed over every pair of
// points, where q_ij = 1 / (1 + |y_i - y_j|^2), for points with 1, 2 or 3
// coordinates (num_components x num_points, one dimension after another).
// Returns Z = sum over i != j of q_ij. The sums are in double, so this is a
// reference for the FFT approximation. It takes N^2 steps.
double ExactRepulsion(thrust::device_vector<float> &points,
                      thrust::device_vector<float> &repulsive_forces,
                      const int num_points,
                      const int num_components);

// The same sums in float, for t-SNE on inputs small enough that summing over
// every pair is faster than the FFT approximation. row_sums is a workspace of
// num_points values. Returns Z. The result is the same on every run.
float DirectRepulsion(thrust::device_vector<float> &points,
                      thrust::device_vector<float> &repulsive_forces,
                      thrust::device_vector<float> &row_sums,
                      const int num_points,
                      const int num_components);

} // namespace tsnecuda

#endif
