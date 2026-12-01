/**
 * @brief Implementation of different distances
 *
 * @file distance_utils.cu
 * @author David Chan
 * @date 2018-04-04
 * Copyright (c) 2018, Regents of the University of California
 */

#include "include/util/distance_utils.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <future>
#include <string>

// This really does a simultaneous row/col matrix vector broadcast
// to compute ||x^2|| + ||y^2|| - 2 x^Ty.
// Added fabs to deal with numerical instabilities. I think this is a
// reasonable solution
__global__ void tsnecuda::util::AssembleDistances(
    const float *__restrict__ d_squared_norms,
    float *__restrict__ d_dot_products,
    const int num_points)
{
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;

    if ((i < num_points) && (j < num_points))
        d_dot_products[i * num_points + j] = fabs(d_squared_norms[j] +
                                                  d_squared_norms[i] - 2 * d_dot_products[i * num_points + j]);
}

// Code from https://github.com/OrangeOwlSolutions/cuBLAS/blob/master/All_pairs_distances.cu
// Expects num_points x num_dims matrix in points
// Squared norms taken from diagnoal of dot product which should be faster
// and result in actually zeroing out the diagonal in assemble_final_result
void tsnecuda::util::SquaredPairwiseDistance(cublasHandle_t &handle,
                                             thrust::device_vector<float> &d_distances,
                                             const thrust::device_vector<float> &d_points,
                                             const int num_points,
                                             const int num_dims)
{
    const int kBlockSize = 16;
    float kAlpha = 1.f;
    float kBeta = 0.f;

    // TODO(Roshan): Could replace this with cublasSsyrk, might be faster?
    CublasSafeCall(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, num_points,
                               num_points, num_dims, &kAlpha,
                               thrust::raw_pointer_cast(d_points.data()),
                               num_points, thrust::raw_pointer_cast(d_points.data()),
                               num_points, &kBeta,
                               thrust::raw_pointer_cast(d_distances.data()), num_points));

    typedef thrust::device_vector<float>::iterator Iterator;
    tsnecuda::util::StridedRange<Iterator> diagonalized(d_distances.begin(),
                                                        d_distances.end(), num_points + 1);
    thrust::device_vector<float> squared_norms(num_points);
    thrust::copy(diagonalized.begin(), diagonalized.end(),
                 squared_norms.begin());

    dim3 kBlockDimensions(kBlockSize, kBlockSize);
    dim3 kGridDimensions(iDivUp(num_points, kBlockSize),
                         iDivUp(num_points, kBlockSize));
    tsnecuda::util::AssembleDistances<<<kGridDimensions, kBlockDimensions>>>(
        thrust::raw_pointer_cast(squared_norms.data()),
        thrust::raw_pointer_cast(d_distances.data()), num_points);
}

void tsnecuda::util::PairwiseDistance(cublasHandle_t &handle,
                                      thrust::device_vector<float> &d_distances,
                                      const thrust::device_vector<float> &d_points,
                                      const int num_points,
                                      const int num_dims)
{
    tsnecuda::util::SquaredPairwiseDistance(handle, d_distances, d_points,
                                            num_points, num_dims);
    tsnecuda::util::SqrtDeviceVector(d_distances, d_distances);
}

void tsnecuda::util::KNearestNeighbors(tsnecuda::GpuOptions &gpu_opt,
                                       tsnecuda::Options &base_options,
                                       int64_t *indices, float *distances,
                                       const float *const points, const int num_dims,
                                       const int num_points, const int num_near_neighbors)
{
    const int32_t kNumCells = static_cast<int32_t>(
        std::sqrt(static_cast<float>(num_points)));
    const int32_t kNumCellsToProbe = 20;

    // An exact search, comparing every pair of points, is faster than the IVF
    // index (whose k-means training alone takes 0.2 to 1 s) up to about this
    // many pair-dimension products, and finds the true neighbors: MNIST's
    // 70,000 points in 784 dimensions take 0.4 s on an RTX 4090 instead of
    // 1.8 s. TSNE_KNN=exact or ivf overrides the choice, for tuning.
    const double kExactMaxWork = 5e12;
    bool exact = static_cast<double>(num_points) * num_points * num_dims <= kExactMaxWork;
    if (const char *v = std::getenv("TSNE_KNN"))
        exact = std::string(v) == "exact";

    // Construct the CPU version of the index
    faiss::IndexFlatL2 quantizer(num_dims);
    faiss::IndexIVFFlat cpu_index(&quantizer, num_dims, kNumCells, faiss::METRIC_L2);
    cpu_index.nprobe = kNumCellsToProbe;

    if (num_near_neighbors < 1024)
    {
        // Build and search the index on the single selected GPU. The previous
        // implementation sharded the index across every visible GPU via
        // index_cpu_to_gpu_multiple, which for t-SNE's modest point counts is
        // pure coordination overhead and, on a shared multi-GPU machine, grabs
        // resources on every GPU rather than the one the caller asked for.
        faiss::gpu::StandardGpuResources res;
        // FAISS's pinned staging memory takes 0.1 s or more to allocate and
        // doesn't speed up a search this size.
        res.setPinnedMemory(0);
        faiss::Index *search_index;
        if (exact)
        {
            faiss::gpu::GpuIndexFlatConfig config;
            config.device = gpu_opt.device;
            search_index = new faiss::gpu::GpuIndexFlatL2(&res, num_dims, config);
        }
        else
        {
            search_index = faiss::gpu::index_cpu_to_gpu(&res, gpu_opt.device, &cpu_index);
        }

        search_index->train(num_points, points);
        search_index->add(num_points, points);
        // Search in batches. FAISS's IVF search takes temporary GPU memory
        // for all of its queries at once, num_near_neighbors * nprobe * 8
        // bytes each: 14.7 GB for a million points with 92 neighbors. (The
        // exact search tiles its work itself.)
        const int64_t bytes_per_query = static_cast<int64_t>(num_near_neighbors) * kNumCellsToProbe * 8;
        const int64_t batch_size = std::max<int64_t>(1, (static_cast<int64_t>(256) << 20) / bytes_per_query);
        for (int64_t start = 0; start < num_points; start += batch_size)
        {
            const int64_t count = std::min<int64_t>(batch_size, num_points - start);
            search_index->search(count, points + start * num_dims, num_near_neighbors,
                                 distances + start * num_near_neighbors, indices + start * num_near_neighbors);
        }

        delete search_index;
    }
    else
    {
        // Construct the index table on the CPU (since the GPU
        // can only handle 1023 neighbors)
        cpu_index.train(num_points, points);
        cpu_index.add(num_points, points);
        // Perform the KNN query
        cpu_index.search(num_points, points, num_near_neighbors,
                         distances, indices);
    }

    // The probed cells can hold fewer than num_near_neighbors points (for
    // example when a cluster is smaller than k). FAISS then pads the end of
    // the row with index -1 and distance FLT_MAX, which would later index
    // before the start of the neighbor arrays. Redo those rows with an exact
    // search. RunTsne clamps num_near_neighbors to num_points, so the exact
    // search fills every row.
    std::vector<int64_t> short_rows;
    for (int64_t i = 0; i < num_points; i++)
        if (indices[(i + 1) * num_near_neighbors - 1] < 0)
            short_rows.push_back(i);
    if (!short_rows.empty())
    {
        const int64_t num_short = static_cast<int64_t>(short_rows.size());
        std::vector<float> queries(num_short * num_dims);
        for (int64_t r = 0; r < num_short; r++)
            std::copy(points + short_rows[r] * num_dims,
                      points + (short_rows[r] + 1) * num_dims,
                      queries.begin() + r * num_dims);
        std::vector<float> exact_distances(num_short * num_near_neighbors);
        std::vector<int64_t> exact_indices(num_short * num_near_neighbors);
        faiss::IndexFlatL2 exact_index(num_dims);
        exact_index.add(num_points, points);
        exact_index.search(num_short, queries.data(), num_near_neighbors,
                           exact_distances.data(), exact_indices.data());
        for (int64_t r = 0; r < num_short; r++)
        {
            std::copy(exact_distances.begin() + r * num_near_neighbors,
                      exact_distances.begin() + (r + 1) * num_near_neighbors,
                      distances + short_rows[r] * num_near_neighbors);
            std::copy(exact_indices.begin() + r * num_near_neighbors,
                      exact_indices.begin() + (r + 1) * num_near_neighbors,
                      indices + short_rows[r] * num_near_neighbors);
        }
    }

    // Each point should be its own first neighbor at distance exactly 0, which
    // the perplexity search leaves out of P. The exact search computes
    // distances as |x|^2 + |y|^2 - 2 x.y, which leaves a point a small
    // distance from itself (and can rank an identical point first).
    for (int64_t i = 0; i < num_points; i++)
    {
        int64_t *row = indices + i * num_near_neighbors;
        float *row_distances = distances + i * num_near_neighbors;
        for (int k = 0; k < num_near_neighbors; k++)
        {
            if (row[k] == i)
            {
                std::swap(row[0], row[k]);
                std::swap(row_distances[0], row_distances[k]);
                row_distances[0] = 0.0f;
                break;
            }
        }
        for (int k = 1; k < num_near_neighbors; k++)
            row_distances[k] = std::max(row_distances[k], 0.0f);
    }
}

// KNearestNeighbors never returns -1 indices (short rows are redone exactly).
// TODO: Maybe think about getting FAISS to return integers (long-term todo)
__global__ void tsnecuda::util::PostprocessNeighborIndicesKernel(
    volatile int *__restrict__ indices,
    const int64_t *__restrict__ long_indices,
    const int num_points,
    const int num_neighbors)
{
    register int TID = threadIdx.x + blockIdx.x * blockDim.x;
    if (TID >= num_points * num_neighbors)
        return;
    // Set pij to 0 for each of the broken values - Note: this should be handled in the ComputePijKernel now
    // if (matrix[TID] == 1.0f) matrix[TID] = 0.0f;
    indices[TID] = (int)long_indices[TID];
}

void tsnecuda::util::PostprocessNeighborIndices(
    tsnecuda::GpuOptions &gpu_opt,
    thrust::device_vector<int> &indices,
    thrust::device_vector<int64_t> &long_indices,
    const int num_points,
    const int num_neighbors)
{
    const int num_threads = 128;
    const int num_blocks = iDivUp(num_points * num_neighbors, num_threads);
    tsnecuda::util::PostprocessNeighborIndicesKernel<<<num_blocks, num_threads>>>(
        thrust::raw_pointer_cast(indices.data()),
        thrust::raw_pointer_cast(long_indices.data()),
        num_points,
        num_neighbors);
    GpuErrorCheck(cudaDeviceSynchronize());
}
