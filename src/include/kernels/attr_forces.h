/**
 * @brief Kernels for computing t-SNE attractive forces with nearest neighbor approximation.
 *
 * @file apply_forces.cu
 * @author Roshan Rao
 * @date 2018-05-08
 * Copyright (c) 2018, Regents of the University of California
 */
#ifndef SRC_INCLUDE_KERNELS_ATTR_FORCES_H_
#define SRC_INCLUDE_KERNELS_ATTR_FORCES_H_

#include "common.h"
#include "options.h"
#include "util/cuda_utils.h"

namespace tsnecuda
{

// Row i of the symmetrized P holds P_ij for each neighbor j of i. When i is not
// also a neighbor of j (a one-way entry, weight 2 in pij_kl_weights), row j has
// no entry for P_ji = P_ij, and point j's attraction to i has to come from
// entry (i, j). Up to 3.0 the symmetrized P had both entries; 3.0 to 4.2
// dropped this attraction, which broke clusters into islands (#138).
//
// BuildOneWayEntries lists the one-way entries grouped by j, once, so that
// ComputeAttractiveForces can add them to point j without atomics. With
// symmetric off, they are left out.
struct OneWayEntries
{
    thrust::device_vector<int> source;       // i of each entry, grouped by j
    thrust::device_vector<float> pij;        // P_ij of each entry
    thrust::device_vector<int> target_start; // num_points + 1: where each j's entries start
};

void BuildOneWayEntries(
    OneWayEntries &one_way,
    thrust::device_vector<float> &pij_device,
    thrust::device_vector<int> &pij_indices_device,
    thrust::device_vector<uint8_t> &pij_kl_weights_device,
    const int num_points,
    const int num_neighbors);

// Writes the attractive forces of the points (num_components x num_points, one
// dimension after another) to attr_forces: each point's own entries, and with
// one_way (not null) the one-way entries that list it. packed_points is a
// workspace of 4 * num_points floats.
void ComputeAttractiveForces(
    thrust::device_vector<float> &attr_forces,
    thrust::device_vector<float> &pij_device,
    thrust::device_vector<int> &pij_indices_device,
    thrust::device_vector<float> &points_device,
    thrust::device_vector<float> &packed_points,
    const int num_points,
    const int num_neighbors,
    const int num_components,
    const OneWayEntries *one_way);

} // namespace tsnecuda

#endif
