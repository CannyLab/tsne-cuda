/*
    The attractive forces of t-SNE: point i is pulled toward each of its
    neighbors j with force P_ij q_ij (y_i - y_j), q_ij = 1 / (1 + |y_i - y_j|^2).
*/

#include "kernels/attr_forces.h"
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sort.h>

namespace
{

// Threads per point: each adds up a share of the point's entries, and the
// group combines its sums with shuffles in a fixed order. A fixed 8 rather than
// the hardware's warp size, so that the result doesn't depend on it.
constexpr int kGroup = 8;
constexpr int kBlockSize = 256;

// The points packed one after another, D floats each (4 in 3D), so that the
// coordinates of a neighbor are one load: the kernel's neighbors are scattered
// over memory, and with one array per dimension each would take a memory
// transaction per coordinate.
template <int D>
__host__ __device__ constexpr int PackedStride() { return D == 3 ? 4 : D; }

template <int D>
__global__ void PackPoints(float *__restrict__ packed, const float *__restrict__ points, const int N)
{
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= N)
        return;
#pragma unroll
    for (int d = 0; d < D; d++)
        packed[i * PackedStride<D>() + d] = points[d * N + i];
}

template <int D>
__device__ __forceinline__ void LoadPoint(float *y, const float *__restrict__ packed, const int j)
{
    if constexpr (D == 1)
    {
        y[0] = packed[j];
    }
    else if constexpr (D == 2)
    {
        const float2 v = reinterpret_cast<const float2 *>(packed)[j];
        y[0] = v.x;
        y[1] = v.y;
    }
    else
    {
        const float4 v = reinterpret_cast<const float4 *>(packed)[j];
        y[0] = v.x;
        y[1] = v.y;
        y[2] = v.z;
    }
}

template <int D>
__device__ __forceinline__ void AddAttraction(float *acc, const float *yi, const float *__restrict__ packed,
                                              const int j, const float p)
{
    float yj[D];
    LoadPoint<D>(yj, packed, j);
    float diff[D];
#pragma unroll
    for (int d = 0; d < D; d++)
        diff[d] = yi[d] - yj[d];
    float r2 = 1;
#pragma unroll
    for (int d = 0; d < D; d++)
        r2 += diff[d] * diff[d];
    const float pq = __fdividef(p, r2);
#pragma unroll
    for (int d = 0; d < D; d++)
        acc[d] += pq * diff[d];
}

// One group of kGroup threads per point i: its own num_neighbors entries
// (row i of P), then the one-way entries of other points that list it (see
// OneWayEntries). Writes the point's forces, so attr_forces needs no zeroing.
// No atomics: the result is the same on every run.
template <int D>
__global__ void AttractiveForcesKernel(
    float *__restrict__ attr_forces,
    const float *__restrict__ pij,
    const int *__restrict__ pij_indices,
    const float *__restrict__ packed,
    const int *__restrict__ in_start,
    const int *__restrict__ in_source,
    const float *__restrict__ in_pij,
    const int num_points,
    const int num_neighbors)
{
    const int i = (blockIdx.x * kBlockSize + threadIdx.x) / kGroup;
    const int lane = threadIdx.x % kGroup;
    const bool active = i < num_points;

    float acc[D];
#pragma unroll
    for (int d = 0; d < D; d++)
        acc[d] = 0.0f;
    if (active)
    {
        float yi[D];
        LoadPoint<D>(yi, packed, i);
        const long long row = static_cast<long long>(i) * num_neighbors;
        for (int k = lane; k < num_neighbors; k += kGroup)
            AddAttraction<D>(acc, yi, packed, pij_indices[row + k], pij[row + k]);
        if (in_start != nullptr)
        {
            const int end = in_start[i + 1];
            for (int e = in_start[i] + lane; e < end; e += kGroup)
                AddAttraction<D>(acc, yi, packed, in_source[e], in_pij[e]);
        }
    }

    // Every lane takes part in the shuffles, active or not.
#pragma unroll
    for (int offset = kGroup / 2; offset > 0; offset /= 2)
    {
#pragma unroll
        for (int d = 0; d < D; d++)
            acc[d] += TSNE_SHFL_DOWN(acc[d], offset, kGroup);
    }
    if (active && lane == 0)
    {
#pragma unroll
        for (int d = 0; d < D; d++)
            attr_forces[d * num_points + i] = acc[d];
    }
}

struct IsOneWay
{
    __host__ __device__ bool operator()(const uint8_t kl_weight) const { return kl_weight == 2; }
};

struct EntryRow
{
    int num_neighbors;
    __host__ __device__ int operator()(const int entry) const { return entry / num_neighbors; }
};

template <int D>
void Launch(thrust::device_vector<float> &attr_forces,
            thrust::device_vector<float> &pij_device,
            thrust::device_vector<int> &pij_indices_device,
            thrust::device_vector<float> &points_device,
            thrust::device_vector<float> &packed_points,
            const int num_points,
            const int num_neighbors,
            const tsnecuda::OneWayEntries *one_way)
{
    PackPoints<D><<<(num_points + 255) / 256, 256>>>(
        thrust::raw_pointer_cast(packed_points.data()), thrust::raw_pointer_cast(points_device.data()), num_points);
    TSNE_MAYBE_SYNC();
    const bool incoming = one_way != nullptr && !one_way->target_start.empty();
    const long long threads = static_cast<long long>(num_points) * kGroup;
    AttractiveForcesKernel<D><<<static_cast<int>((threads + kBlockSize - 1) / kBlockSize), kBlockSize>>>(
        thrust::raw_pointer_cast(attr_forces.data()),
        thrust::raw_pointer_cast(pij_device.data()),
        thrust::raw_pointer_cast(pij_indices_device.data()),
        thrust::raw_pointer_cast(packed_points.data()),
        incoming ? thrust::raw_pointer_cast(one_way->target_start.data()) : nullptr,
        incoming ? thrust::raw_pointer_cast(one_way->source.data()) : nullptr,
        incoming ? thrust::raw_pointer_cast(one_way->pij.data()) : nullptr,
        num_points,
        num_neighbors);
    TSNE_MAYBE_SYNC();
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

    // Where each j's entries start
    one_way.target_start.resize(num_points + 1);
    thrust::lower_bound(targets.begin(), targets.end(),
                        thrust::counting_iterator<int>(0),
                        thrust::counting_iterator<int>(num_points + 1),
                        one_way.target_start.begin());
}

void tsnecuda::ComputeAttractiveForces(
    thrust::device_vector<float> &attr_forces,
    thrust::device_vector<float> &pij_device,
    thrust::device_vector<int> &pij_indices_device,
    thrust::device_vector<float> &points_device,
    thrust::device_vector<float> &packed_points,
    const int num_points,
    const int num_neighbors,
    const int num_components,
    const OneWayEntries *one_way)
{
    switch (num_components)
    {
    case 1:
        Launch<1>(attr_forces, pij_device, pij_indices_device, points_device, packed_points, num_points,
                   num_neighbors, one_way);
        break;
    case 2:
        Launch<2>(attr_forces, pij_device, pij_indices_device, points_device, packed_points, num_points,
                   num_neighbors, one_way);
        break;
    case 3:
        Launch<3>(attr_forces, pij_device, pij_indices_device, points_device, packed_points, num_points,
                   num_neighbors, one_way);
        break;
    default:
        throw tsnecuda::Error("The attractive forces support 1, 2 or 3 dimensions.");
    }
}
