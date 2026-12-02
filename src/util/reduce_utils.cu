/**
 * @brief Utilities for different reductions
 * 
 * @file reduce_utils.cu
 * @author David Chan
 * @date 2018-04-04
 * Copyright (c) 2018, Regents of the University of California
 */

#include "include/util/reduce_utils.h"

// expects matrix of size N x M
thrust::device_vector<float> tsnecuda::util::ReduceAlpha(cublasHandle_t &handle,
        const thrust::device_vector<float> &d_matrix,
        const int N,
        const int M,
        float alpha,
        const int axis) {
    if (axis == 0) {
        thrust::device_vector<float> ones(N, 1.f);
        thrust::device_vector<float> means(M);

        float kBeta = 0.f;
        CublasSafeCall(cublasSgemv(handle, CUBLAS_OP_T, N, M, &alpha,
                thrust::raw_pointer_cast(d_matrix.data()), N,
                thrust::raw_pointer_cast(ones.data()), 1, &kBeta,
                thrust::raw_pointer_cast(means.data()), 1));
        return means;
    } else if (axis == 1) {
        thrust::device_vector<float> ones(M, 1.f);
        thrust::device_vector<float> means(N);

        float kBeta = 0.f;
        CublasSafeCall(cublasSgemv(handle, CUBLAS_OP_N, N, M, &alpha,
                thrust::raw_pointer_cast(d_matrix.data()), N,
                thrust::raw_pointer_cast(ones.data()), 1, &kBeta,
                thrust::raw_pointer_cast(means.data()), 1));
        return means;
    } else {
        throw std::runtime_error("Axis must be 0 or 1.");
    }
}

thrust::device_vector<float> tsnecuda::util::ReduceMean(cublasHandle_t &handle,
        const thrust::device_vector<float> &d_matrix,
        const int N,
        const int M,
        const int axis) {
    // axis 0 averages each column over its N rows, axis 1 each row over its M
    // columns.
    float alpha = 1.f / (axis == 0 ? N : M);
    return tsnecuda::util::ReduceAlpha(handle, d_matrix, N, M, alpha, axis);
}


thrust::device_vector<float> tsnecuda::util::ReduceSum(cublasHandle_t &handle,
        const thrust::device_vector<float> &d_matrix,
        const int N,
        const int M,
        const int axis) {
    float alpha = 1.f;
    return tsnecuda::util::ReduceAlpha(handle, d_matrix, N, M, alpha, axis);
}

namespace
{
constexpr int kSumBlock = 1024;

// Each block's sum, in a fixed tree
__global__ void BlockSums(float *__restrict__ partials, const float *__restrict__ values, const int n)
{
    __shared__ float sums[kSumBlock];
    const int i = blockIdx.x * kSumBlock + threadIdx.x;
    sums[threadIdx.x] = i < n ? values[i] : 0.0f;
    __syncthreads();
    for (int stride = kSumBlock / 2; stride > 0; stride /= 2)
    {
        if (threadIdx.x < stride)
            sums[threadIdx.x] += sums[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        partials[blockIdx.x] = sums[0];
}

// The blocks' sums, in one block
__global__ void FinalSum(float *__restrict__ result, const float *__restrict__ partials, const int n)
{
    __shared__ float sums[kSumBlock];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += kSumBlock)
        sum += partials[i];
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = kSumBlock / 2; stride > 0; stride /= 2)
    {
        if (threadIdx.x < stride)
            sums[threadIdx.x] += sums[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        *result = sums[0];
}
} // namespace

void tsnecuda::util::SumOnDevice(const float *values, const int n, float *result,
                                 thrust::device_vector<float> &partials)
{
    const int blocks = (n + kSumBlock - 1) / kSumBlock;
    if (static_cast<int>(partials.size()) < blocks)
        partials.resize(blocks);
    BlockSums<<<blocks, kSumBlock>>>(thrust::raw_pointer_cast(partials.data()), values, n);
    FinalSum<<<1, kSumBlock>>>(result, thrust::raw_pointer_cast(partials.data()), blocks);
    TSNE_MAYBE_SYNC();
}
