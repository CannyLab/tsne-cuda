// t-SNE's repulsive forces summed over every pair of points, as a reference
// for the FFT approximation.

#include "include/kernels/exact_repulsion.h"
#include "include/util/reduce_utils.h"
#include <thrust/reduce.h>

namespace
{

constexpr int kTile = 256;

// One thread per point i; each block goes through the points j a tile at a
// time, from shared memory.
template <int D>
__global__ void ExactRepulsionKernel(float *__restrict__ forces,
                                     double *__restrict__ row_sums,
                                     const float *__restrict__ points,
                                     const int N)
{
    __shared__ float tile[D][kTile];
    const int i = blockIdx.x * kTile + threadIdx.x;
    float yi[D];
    double f[D];
#pragma unroll
    for (int d = 0; d < D; d++)
    {
        yi[d] = i < N ? points[d * N + i] : 0.0f;
        f[d] = 0.0;
    }
    double z = 0.0;

    for (int base = 0; base < N; base += kTile)
    {
        const int j = base + threadIdx.x;
#pragma unroll
        for (int d = 0; d < D; d++)
            tile[d][threadIdx.x] = j < N ? points[d * N + j] : 0.0f;
        __syncthreads();
        const int count = min(kTile, N - base);
        for (int k = 0; k < count; k++)
        {
            if (base + k == i)
                continue;
            float diff[D];
            float r2 = 1.0f;
#pragma unroll
            for (int d = 0; d < D; d++)
            {
                diff[d] = yi[d] - tile[d][k];
                r2 += diff[d] * diff[d];
            }
            const float q = 1.0f / r2;
            z += q;
#pragma unroll
            for (int d = 0; d < D; d++)
                f[d] += static_cast<double>(q * q * diff[d]);
        }
        __syncthreads();
    }

    if (i < N)
    {
#pragma unroll
        for (int d = 0; d < D; d++)
            forces[d * N + i] = static_cast<float>(f[d]);
        row_sums[i] = z;
    }
}

// The same in float. Each thread adds up a tile's terms first, then adds the
// tile's sums to its totals, which keeps the rounding error of long rows
// small. The point itself contributes q_ii = 1 to its row's sum and nothing
// to its force; the 1 is taken off at the end.
template <int D>
__global__ void DirectRepulsionKernel(float *__restrict__ forces,
                                      float *__restrict__ row_sums,
                                      const float *__restrict__ points,
                                      const int N)
{
    __shared__ float tile[D][kTile];
    const int i = blockIdx.x * kTile + threadIdx.x;
    float yi[D], f[D];
#pragma unroll
    for (int d = 0; d < D; d++)
    {
        yi[d] = i < N ? points[d * N + i] : 0.0f;
        f[d] = 0.0f;
    }
    float z = 0.0f;

    for (int base = 0; base < N; base += kTile)
    {
        const int j = base + threadIdx.x;
#pragma unroll
        for (int d = 0; d < D; d++)
            tile[d][threadIdx.x] = j < N ? points[d * N + j] : 0.0f;
        __syncthreads();
        const int count = min(kTile, N - base);
        float tile_f[D];
#pragma unroll
        for (int d = 0; d < D; d++)
            tile_f[d] = 0.0f;
        float tile_z = 0.0f;
#pragma unroll 8
        for (int k = 0; k < count; k++)
        {
            float diff[D];
            float r2 = 1.0f;
#pragma unroll
            for (int d = 0; d < D; d++)
            {
                diff[d] = yi[d] - tile[d][k];
                r2 = fmaf(diff[d], diff[d], r2);
            }
            const float q = __fdividef(1.0f, r2);
            tile_z += q;
            const float q2 = q * q;
#pragma unroll
            for (int d = 0; d < D; d++)
                tile_f[d] = fmaf(q2, diff[d], tile_f[d]);
        }
        z += tile_z;
#pragma unroll
        for (int d = 0; d < D; d++)
            f[d] += tile_f[d];
        __syncthreads();
    }

    if (i < N)
    {
#pragma unroll
        for (int d = 0; d < D; d++)
            forces[d * N + i] = f[d];
        row_sums[i] = z - 1.0f;
    }
}

template <int D>
void LaunchDirect(thrust::device_vector<float> &points, thrust::device_vector<float> &forces,
                  thrust::device_vector<float> &row_sums, thrust::device_vector<float> &partials,
                  float *z, const int N)
{
    DirectRepulsionKernel<D><<<(N + kTile - 1) / kTile, kTile>>>(
        thrust::raw_pointer_cast(forces.data()),
        thrust::raw_pointer_cast(row_sums.data()),
        thrust::raw_pointer_cast(points.data()),
        N);
    TSNE_MAYBE_SYNC();
    tsnecuda::util::SumOnDevice(thrust::raw_pointer_cast(row_sums.data()), N, z, partials);
}

template <int D>
double Launch(thrust::device_vector<float> &points, thrust::device_vector<float> &forces, const int N)
{
    thrust::device_vector<double> row_sums(N);
    ExactRepulsionKernel<D><<<(N + kTile - 1) / kTile, kTile>>>(
        thrust::raw_pointer_cast(forces.data()),
        thrust::raw_pointer_cast(row_sums.data()),
        thrust::raw_pointer_cast(points.data()),
        N);
    GpuErrorCheck(cudaGetLastError());
    return thrust::reduce(row_sums.begin(), row_sums.end(), 0.0, thrust::plus<double>());
}

} // namespace

double tsnecuda::ExactRepulsion(thrust::device_vector<float> &points,
                                thrust::device_vector<float> &repulsive_forces,
                                const int num_points,
                                const int num_components)
{
    switch (num_components)
    {
    case 1:
        return Launch<1>(points, repulsive_forces, num_points);
    case 2:
        return Launch<2>(points, repulsive_forces, num_points);
    case 3:
        return Launch<3>(points, repulsive_forces, num_points);
    default:
        throw tsnecuda::Error("The exact repulsion supports 1, 2 or 3 dimensions.");
    }
}

void tsnecuda::DirectRepulsion(thrust::device_vector<float> &points,
                               thrust::device_vector<float> &repulsive_forces,
                               thrust::device_vector<float> &row_sums,
                               thrust::device_vector<float> &partials,
                               float *z,
                               const int num_points,
                               const int num_components)
{
    switch (num_components)
    {
    case 1:
        return LaunchDirect<1>(points, repulsive_forces, row_sums, partials, z, num_points);
    case 2:
        return LaunchDirect<2>(points, repulsive_forces, row_sums, partials, z, num_points);
    case 3:
        return LaunchDirect<3>(points, repulsive_forces, row_sums, partials, z, num_points);
    default:
        throw tsnecuda::Error("The direct repulsion supports 1, 2 or 3 dimensions.");
    }
}
