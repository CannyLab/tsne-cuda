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

void ComputeAttractiveForces(
    tsnecuda::GpuOptions &gpu_opt,
    cusparseHandle_t &handle,
    cusparseMatDescr_t &descr,
    thrust::device_vector<float> &attr_forces,
    thrust::device_vector<float> &sparse_pij,
    thrust::device_vector<int> &pij_row_ptr,
    thrust::device_vector<int> &pij_col_ind,
    thrust::device_vector<int> &coo_indices,
    thrust::device_vector<float> &points,
    thrust::device_vector<float> &ones,
    const int num_points,
    const int num_nonzero);

void ComputeAttractiveForcesV2(
    tsnecuda::GpuOptions &gpu_opt,
    cusparseHandle_t &handle,
    cusparseMatDescr_t &descr,
    thrust::device_vector<float> &attr_forces,
    thrust::device_vector<float> &sparse_pij,
    thrust::device_vector<int> &pij_row_ptr,
    thrust::device_vector<int> &pij_col_ind,
    thrust::device_vector<int> &coo_indices,
    thrust::device_vector<float> &points,
    thrust::device_vector<float> &ones,
    const int num_points,
    const int num_nonzero);

// Row i of the symmetrized P holds P_ij for each neighbor j of i. When i is not
// also a neighbor of j (a one-way entry, weight 2 in pij_kl_weights), row j has
// no entry for P_ji = P_ij, and point j's attraction to i has to come from
// entry (i, j). Up to 3.0 the symmetrized P had both entries; 3.0 to 4.2
// dropped this attraction, which broke clusters into islands (#138).
//
// By default ComputeAttractiveForcesV3 adds it to point j with atomicAdd. In
// strict mode it uses this structure, built once by BuildOneWayEntries, to
// add it in a fixed order: the one-way entries grouped by j, in chunks of at
// most kOneWayChunkSize entries.
struct OneWayEntries
{
    thrust::device_vector<int> source;             // i of each entry, grouped by j
    thrust::device_vector<float> pij;              // P_ij of each entry
    thrust::device_vector<int> chunk_target;       // j of each chunk
    thrust::device_vector<int> chunk_begin;        // first entry of each chunk
    thrust::device_vector<int> chunk_end;          // one past its last entry
    thrust::device_vector<int> target_chunk_start; // num_points + 1: chunks of each j
    thrust::device_vector<float> chunk_forces;     // per chunk: x forces, then y forces
};

void BuildOneWayEntries(
    OneWayEntries &one_way,
    thrust::device_vector<float> &pij_device,
    thrust::device_vector<int> &pij_indices_device,
    thrust::device_vector<uint8_t> &pij_kl_weights_device,
    const int num_points,
    const int num_neighbors);

void ComputeAttractiveForcesV3(
    cublasHandle_t &handle,
    tsnecuda::GpuOptions &gpu_opt,
    thrust::device_vector<float> &attr_forces,
    thrust::device_vector<float> &pij_device,
    thrust::device_vector<int> &pij_indices_device,
    thrust::device_vector<uint8_t> &pij_kl_weights_device,
    thrust::device_vector<float> &pij_workspace_device,
    thrust::device_vector<float> &points_device,
    thrust::device_vector<float> &ones_vec,
    const int num_points,
    const int num_neighbors,
    const bool strict,
    OneWayEntries &one_way);

} // namespace tsnecuda

#endif
