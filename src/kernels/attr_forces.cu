// TODO: add copyright

/*
    Compute unnormalized attractive force for barnes-hut approximation of t-SNE.

    Attractive force is given by pij*qij.
*/

#include "kernels/attr_forces.h"
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/gather.h>
#include <thrust/scan.h>

template <int D>
__global__ void ComputePijxQijKernelV3(
    float *__restrict__ attr_forces,
    float *__restrict__ workspace,
    const float *__restrict__ pij,
    const int *__restrict__ pij_ind,
    const uint8_t *__restrict__ pij_kl_weights,
    const float *__restrict__ points,
    const int num_points,
    const int num_neighbors,
    const bool add_one_way)
{
    const int TID = threadIdx.x + blockIdx.x * blockDim.x; // This is the location in the pij matrix
    if (TID >= num_points * num_neighbors)
        return;

    const int i = TID / num_neighbors;
    const int j = pij_ind[TID];

    float diff[D];
#pragma unroll
    for (int d = 0; d < D; d++)
        diff[d] = points[d * num_points + i] - points[d * num_points + j];
    float r2 = 1;
#pragma unroll
    for (int d = 0; d < D; d++)
        r2 += diff[d] * diff[d];
    const float pijqij = pij[TID] / r2;

    // The workspace holds each entry's force, one dimension after another.
    const int num_entries = num_points * num_neighbors;
#pragma unroll
    for (int d = 0; d < D; d++)
        workspace[d * num_entries + TID] = pijqij * diff[d];

    // A one-way entry also pulls point j toward i (see OneWayEntries).
    if (add_one_way && pij_kl_weights[TID] == 2)
    {
#pragma unroll
        for (int d = 0; d < D; d++)
            atomicAdd(attr_forces + d * num_points + j, -pijqij * diff[d]);
    }
}

// Strict mode: one thread per chunk of one-way entries, all with the same j,
// adds up point j's attraction to their points i in order.
template <int D>
__global__ void ComputeOneWayChunkForces(
    float *__restrict__ chunk_forces,
    const int *__restrict__ chunk_target,
    const int *__restrict__ chunk_begin,
    const int *__restrict__ chunk_end,
    const int *__restrict__ source,
    const float *__restrict__ pij,
    const float *__restrict__ points,
    const int num_points,
    const int num_chunks)
{
    const int chunk = threadIdx.x + blockIdx.x * blockDim.x;
    if (chunk >= num_chunks)
        return;

    const int j = chunk_target[chunk];
    float yj[D], acc[D];
#pragma unroll
    for (int d = 0; d < D; d++)
    {
        yj[d] = points[d * num_points + j];
        acc[d] = 0.0f;
    }
    const int end = chunk_end[chunk];
    for (int entry = chunk_begin[chunk]; entry < end; entry++)
    {
        const int i = source[entry];
        float diff[D];
#pragma unroll
        for (int d = 0; d < D; d++)
            diff[d] = yj[d] - points[d * num_points + i];
        float r2 = 1;
#pragma unroll
        for (int d = 0; d < D; d++)
            r2 += diff[d] * diff[d];
        const float pijqij = pij[entry] / r2;
#pragma unroll
        for (int d = 0; d < D; d++)
            acc[d] += pijqij * diff[d];
    }
#pragma unroll
    for (int d = 0; d < D; d++)
        chunk_forces[d * num_chunks + chunk] = acc[d];
}

// Adds each point's terms to attr_forces, which holds the one-way terms added
// by ComputePijxQijKernelV3 (default) or is zero (strict mode, where the
// point's one-way chunks are added here in order).
template <int D>
__global__ void reduce_sum_kernel(
    float *__restrict__ attr_forces,
    const float *__restrict__ workspace,
    const float *__restrict__ chunk_forces,
    const int *__restrict__ target_chunk_start,
    const int num_chunks,
    const int num_points,
    const int num_neighbors)
{
    const int TID = threadIdx.x + blockIdx.x * blockDim.x;
    if (TID >= num_points)
        return;

    const int num_entries = num_points * num_neighbors;
    float acc[D];
#pragma unroll
    for (int d = 0; d < D; d++)
        acc[d] = 0.0f;
    int jend = (TID + 1) * num_neighbors;
    for (int j = TID * num_neighbors; j < jend; j++)
    {
#pragma unroll
        for (int d = 0; d < D; d++)
            acc[d] += workspace[d * num_entries + j];
    }
    if (target_chunk_start != nullptr)
    {
        jend = target_chunk_start[TID + 1];
        for (int j = target_chunk_start[TID]; j < jend; j++)
        {
#pragma unroll
            for (int d = 0; d < D; d++)
                acc[d] += chunk_forces[d * num_chunks + j];
        }
    }

#pragma unroll
    for (int d = 0; d < D; d++)
        attr_forces[d * num_points + TID] += acc[d];
}

namespace
{
struct IsOneWay
{
    __host__ __device__ bool operator()(const uint8_t kl_weight) const { return kl_weight == 2; }
};

struct EntryRow
{
    int num_neighbors;
    __host__ __device__ int operator()(const int entry) const { return entry / num_neighbors; }
};

constexpr int kOneWayChunkSize = 32;

struct ChunkCount
{
    __host__ __device__ int operator()(const int length) const
    {
        return (length + kOneWayChunkSize - 1) / kOneWayChunkSize;
    }
};

__global__ void WriteOneWayChunks(
    int *__restrict__ chunk_target,
    int *__restrict__ chunk_begin,
    int *__restrict__ chunk_end,
    const int *__restrict__ target_start,
    const int *__restrict__ target_chunk_start,
    const int num_points)
{
    const int j = threadIdx.x + blockIdx.x * blockDim.x;
    if (j >= num_points)
        return;
    const int end = target_start[j + 1];
    int chunk = target_chunk_start[j];
    for (int begin = target_start[j]; begin < end; begin += kOneWayChunkSize, chunk++)
    {
        chunk_target[chunk] = j;
        chunk_begin[chunk] = begin;
        chunk_end[chunk] = min(begin + kOneWayChunkSize, end);
    }
}
} // namespace

void tsnecuda::BuildOneWayEntries(
    OneWayEntries &one_way,
    thrust::device_vector<float> &pij_device,
    thrust::device_vector<int> &pij_indices_device,
    thrust::device_vector<uint8_t> &pij_kl_weights_device,
    const int num_points,
    const int num_neighbors,
    const int num_components)
{
    // The one-way entries in index order, then grouped by j. The sort is
    // stable, so each group keeps index order.
    const int num_one_way = static_cast<int>(thrust::count_if(
        pij_kl_weights_device.begin(), pij_kl_weights_device.end(), IsOneWay()));
    thrust::device_vector<int> entries(num_one_way);
    thrust::copy_if(thrust::counting_iterator<int>(0),
                    thrust::counting_iterator<int>(num_points * num_neighbors),
                    pij_kl_weights_device.begin(), entries.begin(), IsOneWay());
    thrust::device_vector<int> targets(num_one_way);
    thrust::gather(entries.begin(), entries.end(), pij_indices_device.begin(), targets.begin());
    thrust::stable_sort_by_key(targets.begin(), targets.end(), entries.begin());

    one_way.source.resize(num_one_way);
    thrust::transform(entries.begin(), entries.end(), one_way.source.begin(), EntryRow{num_neighbors});
    one_way.pij.resize(num_one_way);
    thrust::gather(entries.begin(), entries.end(), pij_device.begin(), one_way.pij.begin());

    // Where each j's entries start, and its chunks
    thrust::device_vector<int> target_start(num_points + 1);
    thrust::lower_bound(targets.begin(), targets.end(),
                        thrust::counting_iterator<int>(0),
                        thrust::counting_iterator<int>(num_points + 1),
                        target_start.begin());
    thrust::device_vector<int> chunk_counts(num_points + 1, 0);
    thrust::transform(target_start.begin() + 1, target_start.end(), target_start.begin(),
                      chunk_counts.begin(), thrust::minus<int>());
    thrust::transform(chunk_counts.begin(), chunk_counts.end() - 1, chunk_counts.begin(), ChunkCount());
    one_way.target_chunk_start.resize(num_points + 1);
    thrust::exclusive_scan(chunk_counts.begin(), chunk_counts.end(), one_way.target_chunk_start.begin());
    const int num_chunks = one_way.target_chunk_start.back();

    one_way.chunk_target.resize(num_chunks);
    one_way.chunk_begin.resize(num_chunks);
    one_way.chunk_end.resize(num_chunks);
    one_way.chunk_forces.resize(num_components * num_chunks);
    const int num_threads = 256;
    WriteOneWayChunks<<<iDivUp(num_points, num_threads), num_threads>>>(
        thrust::raw_pointer_cast(one_way.chunk_target.data()),
        thrust::raw_pointer_cast(one_way.chunk_begin.data()),
        thrust::raw_pointer_cast(one_way.chunk_end.data()),
        thrust::raw_pointer_cast(target_start.data()),
        thrust::raw_pointer_cast(one_way.target_chunk_start.data()),
        num_points);
    GpuErrorCheck(cudaGetLastError());
}

namespace
{
template <int D>
void LaunchAttractiveForces(
    tsnecuda::GpuOptions &gpu_opt,
    thrust::device_vector<float> &attr_forces,
    thrust::device_vector<float> &pij_device,
    thrust::device_vector<int> &pij_indices_device,
    thrust::device_vector<uint8_t> &pij_kl_weights_device,
    thrust::device_vector<float> &pij_workspace_device,
    thrust::device_vector<float> &points_device,
    const int num_points,
    const int num_neighbors,
    const bool add_one_way,
    tsnecuda::OneWayEntries &one_way)
{
    // Step 1: each entry's force, in the workspace. Async memset (not
    // thrust::fill) to avoid a per-iteration host sync.
    cudaMemsetAsync(thrust::raw_pointer_cast(pij_workspace_device.data()), 0,
                    pij_workspace_device.size() * sizeof(float));
    const int BLOCKSIZE = gpu_opt.attr_kernel_threads;
    const int NBLOCKS = iDivUp(num_points * num_neighbors, BLOCKSIZE);
    ComputePijxQijKernelV3<D><<<NBLOCKS, BLOCKSIZE>>>(
        thrust::raw_pointer_cast(attr_forces.data()),
        thrust::raw_pointer_cast(pij_workspace_device.data()),
        thrust::raw_pointer_cast(pij_device.data()),
        thrust::raw_pointer_cast(pij_indices_device.data()),
        thrust::raw_pointer_cast(pij_kl_weights_device.data()),
        thrust::raw_pointer_cast(points_device.data()),
        num_points,
        num_neighbors,
        add_one_way);
    TSNE_MAYBE_SYNC();

    // Built only in strict mode with symmetric on
    const int num_chunks = static_cast<int>(one_way.chunk_target.size());
    if (num_chunks > 0)
    {
        ComputeOneWayChunkForces<D><<<iDivUp(num_chunks, 256), 256>>>(
            thrust::raw_pointer_cast(one_way.chunk_forces.data()),
            thrust::raw_pointer_cast(one_way.chunk_target.data()),
            thrust::raw_pointer_cast(one_way.chunk_begin.data()),
            thrust::raw_pointer_cast(one_way.chunk_end.data()),
            thrust::raw_pointer_cast(one_way.source.data()),
            thrust::raw_pointer_cast(one_way.pij.data()),
            thrust::raw_pointer_cast(points_device.data()),
            num_points,
            num_chunks);
        TSNE_MAYBE_SYNC();
    }

    // Step 2: add up each point's entries (and its one-way chunks)
    reduce_sum_kernel<D><<<iDivUp(num_points, 512), 512>>>(
        thrust::raw_pointer_cast(attr_forces.data()),
        thrust::raw_pointer_cast(pij_workspace_device.data()),
        num_chunks > 0 ? thrust::raw_pointer_cast(one_way.chunk_forces.data()) : nullptr,
        num_chunks > 0 ? thrust::raw_pointer_cast(one_way.target_chunk_start.data()) : nullptr,
        num_chunks,
        num_points,
        num_neighbors);
    TSNE_MAYBE_SYNC();
}
} // namespace

void tsnecuda::ComputeAttractiveForcesV3(
    tsnecuda::GpuOptions &gpu_opt,
    thrust::device_vector<float> &attr_forces,
    thrust::device_vector<float> &pij_device,
    thrust::device_vector<int> &pij_indices_device,
    thrust::device_vector<uint8_t> &pij_kl_weights_device,
    thrust::device_vector<float> &pij_workspace_device,
    thrust::device_vector<float> &points_device,
    const int num_points,
    const int num_neighbors,
    const int num_components,
    const bool strict,
    const bool symmetric,
    OneWayEntries &one_way)
{
    const bool add_one_way = symmetric && !strict;
    switch (num_components)
    {
    case 1:
        LaunchAttractiveForces<1>(gpu_opt, attr_forces, pij_device, pij_indices_device, pij_kl_weights_device,
                                  pij_workspace_device, points_device, num_points, num_neighbors, add_one_way, one_way);
        break;
    case 2:
        LaunchAttractiveForces<2>(gpu_opt, attr_forces, pij_device, pij_indices_device, pij_kl_weights_device,
                                  pij_workspace_device, points_device, num_points, num_neighbors, add_one_way, one_way);
        break;
    case 3:
        LaunchAttractiveForces<3>(gpu_opt, attr_forces, pij_device, pij_indices_device, pij_kl_weights_device,
                                  pij_workspace_device, points_device, num_points, num_neighbors, add_one_way, one_way);
        break;
    default:
        throw tsnecuda::Error("The attractive forces support 1, 2 or 3 dimensions.");
    }
}
