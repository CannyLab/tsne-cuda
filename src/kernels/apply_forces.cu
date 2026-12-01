/*
    Apply forces to the points with momentum, exaggeration, etc.
*/

#include "include/kernels/apply_forces.h"

/******************************************************************************/
/*** advance bodies ***********************************************************/
/******************************************************************************/
// Edited to add momentum, repulsive, attr forces, etc.
// One thread per coordinate: each coordinate has its own gain and momentum.
__global__ void IntegrationKernel(
    float *__restrict__ points,
    float *__restrict__ attr_forces,
    float *__restrict__ rep_forces,
    float *__restrict__ gains,
    float *__restrict__ old_forces,
    const float eta,
    const float *__restrict__ normalization_device,
    const float momentum,
    const float exaggeration,
    const int num_values)
{
    const float normalization = *normalization_device;
    const int inc = blockDim.x * gridDim.x;
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < num_values; i += inc)
    {
        float u = old_forces[i];
        float g = gains[i];
        const float dy = exaggeration * attr_forces[i] - (rep_forces[i] / normalization);

        g = (signbit(dy) != signbit(u)) ? g + 0.2 : g * 0.8;
        g = (g < 0.01) ? 0.01 : g;

        u = momentum * u - eta * g * dy;

        points[i] += u;

        attr_forces[i] = 0.0f;
        rep_forces[i] = 0.0f;
        old_forces[i] = u;
        gains[i] = g;
    }
}

void tsnecuda::ApplyForces(tsnecuda::GpuOptions &gpu_opt,
                           thrust::device_vector<float> &points,
                           thrust::device_vector<float> &attr_forces,
                           thrust::device_vector<float> &rep_forces,
                           thrust::device_vector<float> &gains,
                           thrust::device_vector<float> &old_forces,
                           const float eta,
                           const float *normalization,
                           const float momentum,
                           const float exaggeration,
                           const int num_values,
                           const int num_blocks)
{
    IntegrationKernel<<<num_blocks * gpu_opt.integration_kernel_factor,
                        gpu_opt.integration_kernel_threads>>>(
        thrust::raw_pointer_cast(points.data()),
        thrust::raw_pointer_cast(attr_forces.data()),
        thrust::raw_pointer_cast(rep_forces.data()),
        thrust::raw_pointer_cast(gains.data()),
        thrust::raw_pointer_cast(old_forces.data()),
        eta, normalization, momentum, exaggeration,
        num_values);
    TSNE_MAYBE_SYNC();
}
