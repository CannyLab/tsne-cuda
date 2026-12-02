#ifndef SRC_INCLUDE_KERNELS_KL_DIVERGENCE_H_
#define SRC_INCLUDE_KERNELS_KL_DIVERGENCE_H_

#include "common.h"

namespace tsnecuda
{

// The KL divergence KL(P || Q) of the embedding in points_device. pij_device
// and pij_indices_device hold P, num_neighbors entries per point, and
// pij_kl_weights_device how many times each entry counts (from
// SymmetrizeMatrixV2). normalization is Z = sum over i != j of
// 1 / (1 + |y_i - y_j|^2), as FftRepulsion::Compute returns it for these
// points, which have num_components dimensions.
float ComputeKlDivergence(
    thrust::device_vector<float> &pij_device,
    thrust::device_vector<int> &pij_indices_device,
    thrust::device_vector<uint8_t> &pij_kl_weights_device,
    thrust::device_vector<float> &points_device,
    const float normalization,
    const int num_points,
    const int num_neighbors,
    const int num_components);

} // namespace tsnecuda

#endif
