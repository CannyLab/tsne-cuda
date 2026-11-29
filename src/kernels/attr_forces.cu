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

__global__ void ComputePijxQijKernel(
    float *__restrict__ attr_forces,
    const float *__restrict__ pij,
    const float *__restrict__ points,
    const int *__restrict__ coo_indices, // Row vector of 2x NNz which has COO format
    const int num_points,
    const int num_nonzero)
{
    register int TID, i, j;
    register float ix, iy, jx, jy, dx, dy, pijqij;
    TID = threadIdx.x + blockIdx.x * blockDim.x;
    if (TID >= num_nonzero)
        return;

    i = coo_indices[2 * TID];     // Point A
    j = coo_indices[2 * TID + 1]; // Point B

    ix = points[i];                                       // Ax
    iy = points[num_points + i];                          //Ay
    jx = points[j];                                       //Bx
    jy = points[num_points + j];                          // By
    dx = ix - jx;                                         // X distance
    dy = iy - jy;                                         // Y distance
    pijqij = pij[TID] / (1 + dx * dx + dy * dy);          // Normalizing factor
    atomicAdd(attr_forces + i, pijqij * dx);              // Update with X distances
    atomicAdd(attr_forces + num_points + i, pijqij * dy); // Update with Y distances
}

void tsnecuda::ComputeAttractiveForces(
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
    const int num_nonzero)
{
    // Computes pij*qij for each i,j
    // TODO: this is bad style
    const int BLOCKSIZE = 1024;
    const int NBLOCKS = iDivUp(num_nonzero, BLOCKSIZE);
    ComputePijxQijKernel<<<NBLOCKS, BLOCKSIZE>>>(
        thrust::raw_pointer_cast(attr_forces.data()),
        thrust::raw_pointer_cast(sparse_pij.data()),
        thrust::raw_pointer_cast(points.data()),
        thrust::raw_pointer_cast(coo_indices.data()),
        num_points,
        num_nonzero);
    TSNE_MAYBE_SYNC();
}

__global__ void ComputePijxQijKernelV2(
    float *__restrict__ attr_forces,
    const float *__restrict__ points,
    const float *__restrict__ pij,
    const int *__restrict__ pij_row_ptr,
    const int *__restrict__ pij_col_ind,
    const int num_points)
{
    register int TID, i, j, jidx, jidx_end;
    register float ix, iy, jx, jy, dx, dy, pijqij;
    register float acc_x = 0, acc_y = 0;
    TID = threadIdx.x + blockIdx.x * blockDim.x;

    if (TID >= num_points)
        return;

    // Thread ID is point set
    i = TID;
    ix = points[i];
    iy = points[num_points + i];
    jidx_end = pij_row_ptr[TID + 1];
    for (jidx = pij_row_ptr[TID]; jidx < jidx_end; jidx++)
    {
        j = pij_col_ind[jidx];
        jx = points[j];
        jy = points[num_points + j];
        dx = ix - jx; // X distance
        dy = iy - jy; // Y distance
        pijqij = pij[jidx] / (1 + dx * dx + dy * dy);
        acc_x += pijqij * dx;
        acc_y += pijqij * dy;
    }
    attr_forces[i] = acc_x;
    attr_forces[num_points + i] = acc_y;
}

void tsnecuda::ComputeAttractiveForcesV2(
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
    const int num_nonzero)
{
    const int BLOCKSIZE = 1024;
    const int NBLOCKS = iDivUp(num_points, BLOCKSIZE);
    ComputePijxQijKernelV2<<<NBLOCKS, BLOCKSIZE>>>(
        thrust::raw_pointer_cast(attr_forces.data()),
        thrust::raw_pointer_cast(points.data()),
        thrust::raw_pointer_cast(sparse_pij.data()),
        thrust::raw_pointer_cast(pij_row_ptr.data()),
        thrust::raw_pointer_cast(pij_col_ind.data()),
        num_points);
    TSNE_MAYBE_SYNC();
}

__global__ void ComputePijxQijKernelV3(
    float *__restrict__ attr_forces,
    float *__restrict__ workspace_x,
    float *__restrict__ workspace_y,
    const float *__restrict__ pij,
    const int *__restrict__ pij_ind,
    const uint8_t *__restrict__ pij_kl_weights,
    const float *__restrict__ points,
    const int num_points,
    const int num_neighbors,
    const bool add_one_way)
{
    register int TID, i, j;
    register float ix, iy, jx, jy, dx, dy, pijqij;
    TID = threadIdx.x + blockIdx.x * blockDim.x; // This is the location in the pij matrix
    if (TID >= num_points * num_neighbors)
        return;

    i = TID / num_neighbors;
    j = pij_ind[TID];

    ix = points[i];
    iy = points[num_points + i];
    jx = points[j];
    jy = points[num_points + j];
    dx = ix - jx; // X distance
    dy = iy - jy; // Y distance
    pijqij = pij[TID] / (1 + dx * dx + dy * dy);

    workspace_x[TID] = pijqij * dx;
    workspace_y[TID] = pijqij * dy;

    // A one-way entry also pulls point j toward i (see OneWayEntries).
    if (add_one_way && pij_kl_weights[TID] == 2)
    {
        atomicAdd(attr_forces + j, -pijqij * dx);
        atomicAdd(attr_forces + num_points + j, -pijqij * dy);
    }
}

// Strict mode: one thread per chunk of one-way entries, all with the same j,
// adds up point j's attraction to their points i in order.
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
    const float jx = points[j];
    const float jy = points[num_points + j];
    float acc_x = 0.0f, acc_y = 0.0f;
    const int end = chunk_end[chunk];
    for (int entry = chunk_begin[chunk]; entry < end; entry++)
    {
        const int i = source[entry];
        const float dx = jx - points[i];
        const float dy = jy - points[num_points + i];
        const float pijqij = pij[entry] / (1 + dx * dx + dy * dy);
        acc_x += pijqij * dx;
        acc_y += pijqij * dy;
    }
    chunk_forces[chunk] = acc_x;
    chunk_forces[num_chunks + chunk] = acc_y;
}

// Adds each point's terms to attr_forces, which holds the one-way terms added
// by ComputePijxQijKernelV3 (default) or is zero (strict mode, where the
// point's one-way chunks are added here in order).
__global__ void reduce_sum_kernel(
    float *__restrict__ attr_forces,
    const float *__restrict__ workspace_x,
    const float *__restrict__ workspace_y,
    const float *__restrict__ chunk_forces,
    const int *__restrict__ target_chunk_start,
    const int num_chunks,
    const int num_points,
    const int num_neighbors)
{
    register int TID, jend, j;
    register float acc_x, acc_y;
    TID = threadIdx.x + blockIdx.x * blockDim.x; // This is the location in the pij matrix
    if (TID >= num_points)
        return;

    acc_x = 0.0f;
    acc_y = 0.0f;
    jend = (TID + 1) * num_neighbors;
    for (j = TID * num_neighbors; j < jend; j++)
    {
        acc_x += workspace_x[j];
        acc_y += workspace_y[j];
    }
    if (target_chunk_start != nullptr)
    {
        jend = target_chunk_start[TID + 1];
        for (j = target_chunk_start[TID]; j < jend; j++)
        {
            acc_x += chunk_forces[j];
            acc_y += chunk_forces[num_chunks + j];
        }
    }

    attr_forces[TID] += acc_x;
    attr_forces[num_points + TID] += acc_y;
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
    const int num_neighbors)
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
    one_way.chunk_forces.resize(2 * num_chunks);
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

void tsnecuda::ComputeAttractiveForcesV3(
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
    OneWayEntries &one_way)
{
    // Step 1: Store the independent pij values  for x and y in the workspace.
    // Async memset (not thrust::fill) to avoid a per-iteration host sync.
    cudaMemsetAsync(thrust::raw_pointer_cast(pij_workspace_device.data()), 0,
                    pij_workspace_device.size() * sizeof(float));
    const int BLOCKSIZE = gpu_opt.attr_kernel_threads;
    const int NBLOCKS = iDivUp(num_points * num_neighbors, BLOCKSIZE);
    ComputePijxQijKernelV3<<<NBLOCKS, BLOCKSIZE>>>(
        thrust::raw_pointer_cast(attr_forces.data()),
        thrust::raw_pointer_cast(pij_workspace_device.data()),                              // Workspace X
        thrust::raw_pointer_cast(pij_workspace_device.data()) + num_points * num_neighbors, // Workspace Y
        thrust::raw_pointer_cast(pij_device.data()),                                        // pij
        thrust::raw_pointer_cast(pij_indices_device.data()),                                // pij_indices
        thrust::raw_pointer_cast(pij_kl_weights_device.data()),
        thrust::raw_pointer_cast(points_device.data()),                                     // points
        num_points,
        num_neighbors,
        !strict);
    TSNE_MAYBE_SYNC();

    const int num_chunks = static_cast<int>(one_way.chunk_target.size());
    if (strict && num_chunks > 0)
    {
        ComputeOneWayChunkForces<<<iDivUp(num_chunks, 256), 256>>>(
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


    const int NBLOCKS2 = iDivUp(num_points, 512);
    reduce_sum_kernel<<<NBLOCKS2, 512>>>(
        thrust::raw_pointer_cast(attr_forces.data()),
        thrust::raw_pointer_cast(pij_workspace_device.data()),                              // Workspace X
        thrust::raw_pointer_cast(pij_workspace_device.data()) + num_points * num_neighbors, // Workspace Y
        strict && num_chunks > 0 ? thrust::raw_pointer_cast(one_way.chunk_forces.data()) : nullptr,
        strict && num_chunks > 0 ? thrust::raw_pointer_cast(one_way.target_chunk_start.data()) : nullptr,
        num_chunks,
        num_points,
        num_neighbors);
    TSNE_MAYBE_SYNC();


    // // Setp 2: Reduce the X pij values into the attractive forces
    // float kAlpha = 1.0f;
    // float kBeta = 0.0f;
    // CublasSafeCall(cublasSgemv(handle, CUBLAS_OP_N, num_points, num_neighbors, &kAlpha,
    //                            thrust::raw_pointer_cast(pij_workspace_device.data()), num_points,
    //                            thrust::raw_pointer_cast(ones_vec.data()), 1, &kBeta,
    //                            thrust::raw_pointer_cast(attr_forces.data()), 1));

    // // Setp 2: Reduce the Y pij values into the attractive forces
    // CublasSafeCall(cublasSgemv(handle, CUBLAS_OP_N, num_points, num_neighbors, &kAlpha,
    //                            thrust::raw_pointer_cast(pij_workspace_device.data()) + num_points * num_neighbors, num_points,
    //                            thrust::raw_pointer_cast(ones_vec.data()), 1, &kBeta,
    //                            thrust::raw_pointer_cast(attr_forces.data()) + num_points, 1));
    // GpuErrorCheck(cudaDeviceSynchronize());
}
