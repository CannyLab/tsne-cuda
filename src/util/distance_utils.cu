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
#include <thrust/count.h>
#include <thrust/iterator/counting_iterator.h>
#include <cstring>
#include <iostream>
#include <cfloat>
#include <vector>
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

namespace
{

// Row t of dst is row rows[t] of src (both row-major, dims floats a row).
__global__ void GatherRows(float *__restrict__ dst, const float *__restrict__ src,
                           const int *__restrict__ rows, const long long num_rows, const int dims)
{
    const long long t = threadIdx.x + static_cast<long long>(blockIdx.x) * blockDim.x;
    if (t >= num_rows * dims)
        return;
    const long long r = t / dims;
    dst[t] = src[static_cast<long long>(rows[r]) * dims + t % dims];
}

// A cell's candidates: the sorted positions of the points of its probe cells,
// probe p holding positions probe_start[p] onward at candidates
// probe_offset[p] to probe_offset[p + 1].
__global__ void CandidateRows(int *__restrict__ rows, const int *__restrict__ probe_start,
                              const int *__restrict__ probe_offset, const int num_probes, const int total)
{
    const int t = threadIdx.x + blockIdx.x * blockDim.x;
    if (t >= total)
        return;
    int p = 0;
    while (p + 1 < num_probes && probe_offset[p + 1] <= t)
        p++;
    rows[t] = probe_start[p] + (t - probe_offset[p]);
}

// The search's results, positions among the candidates, as point ids in the
// query points' rows. Columns past found_k get no neighbor (-1).
__global__ void ScatterResults(int64_t *__restrict__ out_indices, float *__restrict__ out_distances,
                               const int64_t *__restrict__ found, const float *__restrict__ found_distances,
                               const int *__restrict__ candidate_rows, const int *__restrict__ order,
                               const int query_begin, const int num_queries, const int found_k, const int k)
{
    const long long t = threadIdx.x + static_cast<long long>(blockIdx.x) * blockDim.x;
    if (t >= static_cast<long long>(num_queries) * k)
        return;
    const int q = static_cast<int>(t / k);
    const int j = static_cast<int>(t % k);
    const long long out = static_cast<long long>(order[query_begin + q]) * k + j;
    const int64_t c = j < found_k ? found[static_cast<long long>(q) * found_k + j] : -1;
    out_indices[out] = c < 0 ? -1 : order[candidate_rows[c]];
    out_distances[out] = c < 0 ? FLT_MAX : found_distances[static_cast<long long>(q) * found_k + j];
}

// Each point should be its own first neighbor at distance exactly 0, which the
// perplexity search leaves out of P. The exact and cell searches compute
// distances as |x|^2 + |y|^2 - 2 x.y, which leaves a point a small distance
// from itself (and can rank an identical point first), or slightly negative.
__global__ void PutSelfFirst(int64_t *__restrict__ indices, float *__restrict__ distances,
                             const int num_points, const int k)
{
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= num_points)
        return;
    int64_t *row = indices + static_cast<long long>(i) * k;
    float *row_distances = distances + static_cast<long long>(i) * k;
    for (int j = 0; j < k; j++)
    {
        if (row[j] == i)
        {
            const int64_t index = row[0];
            row[0] = row[j];
            row[j] = index;
            const float distance = row_distances[0];
            row_distances[0] = 0.0f;
            row_distances[j] = j == 0 ? 0.0f : distance;
            break;
        }
    }
    for (int j = 1; j < k; j++)
        row_distances[j] = fmaxf(row_distances[j], 0.0f);
}

struct RowIsShort
{
    const int64_t *indices;
    int k;
    __host__ __device__ bool operator()(const int row) const
    {
        return indices[static_cast<long long>(row + 1) * k - 1] < 0;
    }
};

// Approximate k nearest neighbors for large inputs. Like an IVF index, it
// partitions the points into about sqrt(N) cells around k-means centroids and
// searches a few cells near each point. But it searches by cell rather than by
// point: all of a cell's points are compared with the points of the cells
// nearest its centroid in one brute-force search (a GEMM and a top-k
// selection), which reads those cells once for the whole cell instead of once
// per point. On a million points in 50 dimensions its search takes 0.35 s on
// an RTX 4090, against 2.9 s for FAISS's IVF index with the same cells and
// probes.
// indices and distances are on the GPU. order gets the points sorted by cell,
// an order in which neighbors in the input are mostly near each other.
void CellNearestNeighbors(const int device, int64_t *indices, float *distances,
                          const float *const points, const int num_dims,
                          const int num_points, const int k, std::vector<int> &order)
{
    const int num_cells = std::max(1, static_cast<int>(std::sqrt(static_cast<double>(num_points))));
    int num_probes = 32;
    if (const char *v = std::getenv("TSNE_KNN_NPROBE"))
        num_probes = std::atoi(v);
    num_probes = std::max(1, std::min(num_probes, num_cells));

    faiss::gpu::StandardGpuResources res;
    res.setPinnedMemory(0);
    // FAISS's work then runs on the default stream, in order with ours.
    res.setDefaultNullStreamAllDevices();
    faiss::gpu::GpuIndexFlatConfig config;
    config.device = device;
    faiss::gpu::GpuIndexFlatL2 quantizer(&res, num_dims, config);

    // The cells: k-means on a sample of 64 points a centroid, which is plenty
    // for a partition.
    faiss::ClusteringParameters parameters;
    parameters.niter = 10;
    parameters.max_points_per_centroid = 64;
    faiss::Clustering clustering(num_dims, num_cells, parameters);
    clustering.train(num_points, points, quantizer);

    // Each point's cell, and the points sorted by cell
    std::vector<float> cell_distances(num_points);
    std::vector<faiss::idx_t> cell(num_points);
    quantizer.search(num_points, points, 1, cell_distances.data(), cell.data());
    std::vector<int> cell_start(num_cells + 1, 0);
    for (int i = 0; i < num_points; i++)
        cell_start[cell[i] + 1]++;
    for (int c = 0; c < num_cells; c++)
        cell_start[c + 1] += cell_start[c];
    order.assign(num_points, 0);
    {
        std::vector<int> next(cell_start.begin(), cell_start.end() - 1);
        for (int i = 0; i < num_points; i++)
            order[next[cell[i]]++] = i;
    }

    // Each cell's probe cells: the cells nearest its centroid
    std::vector<float> probe_distances(static_cast<size_t>(num_cells) * num_probes);
    std::vector<faiss::idx_t> probes(static_cast<size_t>(num_cells) * num_probes);
    quantizer.search(num_cells, clustering.centroids.data(), num_probes, probe_distances.data(), probes.data());

    // The points on the GPU, sorted by cell
    const long long num_values = static_cast<long long>(num_points) * num_dims;
    thrust::device_vector<int> order_device(order.begin(), order.end());
    thrust::device_vector<float> sorted(num_values);
    {
        thrust::device_vector<float> points_device(points, points + num_values);
        GatherRows<<<static_cast<int>((num_values + 255) / 256), 256>>>(
            thrust::raw_pointer_cast(sorted.data()), thrust::raw_pointer_cast(points_device.data()),
            thrust::raw_pointer_cast(order_device.data()), num_points, num_dims);
    }

    // Workspaces for the largest cell
    int max_candidates = 0, max_queries = 0;
    for (int c = 0; c < num_cells; c++)
    {
        int total = 0;
        for (int p = 0; p < num_probes; p++)
        {
            const faiss::idx_t probe = probes[static_cast<size_t>(c) * num_probes + p];
            if (probe >= 0)
                total += cell_start[probe + 1] - cell_start[probe];
        }
        max_candidates = std::max(max_candidates, total);
        max_queries = std::max(max_queries, cell_start[c + 1] - cell_start[c]);
    }
    thrust::device_vector<int> candidate_rows(std::max(1, max_candidates));
    thrust::device_vector<float> candidates(std::max<long long>(1, static_cast<long long>(max_candidates) * num_dims));
    thrust::device_vector<int64_t> found(std::max<long long>(1, static_cast<long long>(max_queries) * k));
    thrust::device_vector<float> found_distances(found.size());
    thrust::device_vector<int> probe_info(2 * num_probes + 1);

    std::vector<int> host_probe_info(2 * num_probes + 1);
    for (int c = 0; c < num_cells; c++)
    {
        const int num_queries = cell_start[c + 1] - cell_start[c];
        if (num_queries == 0)
            continue;
        // Where each probe cell's points start in the sorted points, and in
        // the candidates
        int used = 0, total = 0;
        for (int p = 0; p < num_probes; p++)
        {
            const faiss::idx_t probe = probes[static_cast<size_t>(c) * num_probes + p];
            if (probe < 0 || cell_start[probe + 1] == cell_start[probe])
                continue;
            host_probe_info[used] = cell_start[probe];
            host_probe_info[num_probes + used] = total;
            total += cell_start[probe + 1] - cell_start[probe];
            used++;
        }
        host_probe_info[num_probes + used] = total;
        thrust::copy(host_probe_info.begin(), host_probe_info.end(), probe_info.begin());
        CandidateRows<<<(total + 255) / 256, 256>>>(
            thrust::raw_pointer_cast(candidate_rows.data()),
            thrust::raw_pointer_cast(probe_info.data()),
            thrust::raw_pointer_cast(probe_info.data()) + num_probes, used, total);
        GatherRows<<<static_cast<int>((static_cast<long long>(total) * num_dims + 255) / 256), 256>>>(
            thrust::raw_pointer_cast(candidates.data()), thrust::raw_pointer_cast(sorted.data()),
            thrust::raw_pointer_cast(candidate_rows.data()), total, num_dims);

        const int found_k = std::min(k, total);
        faiss::gpu::GpuDistanceParams args;
        args.metric = faiss::METRIC_L2;
        args.k = found_k;
        args.dims = num_dims;
        args.vectors = thrust::raw_pointer_cast(candidates.data());
        args.numVectors = total;
        args.queries = thrust::raw_pointer_cast(sorted.data()) + static_cast<long long>(cell_start[c]) * num_dims;
        args.numQueries = num_queries;
        args.outDistances = thrust::raw_pointer_cast(found_distances.data());
        args.outIndices = thrust::raw_pointer_cast(found.data());
        args.outIndicesType = faiss::gpu::IndicesDataType::I64;
        args.device = device;
        faiss::gpu::bfKnn(&res, args);

        ScatterResults<<<static_cast<int>((static_cast<long long>(num_queries) * k + 255) / 256), 256>>>(
            indices, distances,
            thrust::raw_pointer_cast(found.data()), thrust::raw_pointer_cast(found_distances.data()),
            thrust::raw_pointer_cast(candidate_rows.data()), thrust::raw_pointer_cast(order_device.data()),
            cell_start[c], num_queries, found_k, k);
    }
    GpuErrorCheck(cudaGetLastError());
}

} // namespace

void tsnecuda::util::KNearestNeighbors(tsnecuda::GpuOptions &gpu_opt,
                                       tsnecuda::Options &base_options,
                                       thrust::device_vector<int64_t> &indices_device,
                                       thrust::device_vector<float> &distances_device,
                                       const float *const points, const int num_dims,
                                       const int num_points, const int num_near_neighbors,
                                       std::vector<int> *locality_order)
{
    // The results stay on the GPU, where t-SNE uses them: copying them to the
    // host and back cost seconds for a million points, mostly in page faults
    // on the fresh host memory.
    const long long num_values = static_cast<long long>(num_points) * num_near_neighbors;
    indices_device.resize(num_values);
    distances_device.resize(num_values);
    int64_t *indices = thrust::raw_pointer_cast(indices_device.data());
    float *distances = thrust::raw_pointer_cast(distances_device.data());
    const int32_t kNumCells = static_cast<int32_t>(
        std::sqrt(static_cast<float>(num_points)));
    const int32_t kNumCellsToProbe = 20;

    // An exact search, comparing every pair of points, is faster than the IVF
    // index (whose k-means training alone takes 0.2 to 1 s) up to about this
    // many pair-dimension products, and finds the true neighbors: MNIST's
    // 70,000 points in 784 dimensions take 0.4 s on an RTX 4090 instead of
    // 1.8 s. TSNE_KNN=exact or ivf overrides the choice, for tuning.
    const double kExactMaxWork = 5e12;
    std::string method = static_cast<double>(num_points) * num_points * num_dims <= kExactMaxWork ? "exact" : "cell";
    if (const char *v = std::getenv("TSNE_KNN"))
        method = v;
    const bool exact = method == "exact";

    // Construct the CPU version of the index
    faiss::IndexFlatL2 quantizer(num_dims);
    faiss::IndexIVFFlat cpu_index(&quantizer, num_dims, kNumCells, faiss::METRIC_L2);
    cpu_index.nprobe = kNumCellsToProbe;

    if (num_near_neighbors < 1024 && method == "cell")
    {
        std::vector<int> order;
        CellNearestNeighbors(gpu_opt.device, indices, distances, points, num_dims, num_points, num_near_neighbors,
                             order);
        if (locality_order != nullptr)
            locality_order->swap(order);
    }
    else if (num_near_neighbors < 1024)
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
        res.setDefaultNullStreamAllDevices();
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
        std::vector<float> host_distances(num_values);
        std::vector<int64_t> host_indices(num_values);
        cpu_index.search(num_points, points, num_near_neighbors,
                         host_distances.data(), host_indices.data());
        thrust::copy(host_distances.begin(), host_distances.end(), distances_device.begin());
        thrust::copy(host_indices.begin(), host_indices.end(), indices_device.begin());
    }
    GpuErrorCheck(cudaDeviceSynchronize());

    // The probed cells can hold fewer than num_near_neighbors points (for
    // example when a cluster is smaller than k). FAISS then pads the end of
    // the row with index -1 and distance FLT_MAX, which would later index
    // before the start of the neighbor arrays. Redo those rows with an exact
    // search. RunTsne clamps num_near_neighbors to num_points, so the exact
    // search fills every row.
    const int num_short = static_cast<int>(thrust::count_if(
        thrust::counting_iterator<int>(0), thrust::counting_iterator<int>(num_points),
        RowIsShort{indices, num_near_neighbors}));
    if (num_short > 0)
    {
        std::vector<int64_t> host_indices(num_values);
        std::vector<float> host_distances(num_values);
        thrust::copy(indices_device.begin(), indices_device.end(), host_indices.begin());
        thrust::copy(distances_device.begin(), distances_device.end(), host_distances.begin());
        std::vector<int64_t> short_rows;
        for (int64_t i = 0; i < num_points; i++)
            if (host_indices[(i + 1) * num_near_neighbors - 1] < 0)
                short_rows.push_back(i);
        std::vector<float> queries(static_cast<size_t>(num_short) * num_dims);
        for (int64_t r = 0; r < num_short; r++)
            std::copy(points + short_rows[r] * num_dims,
                      points + (short_rows[r] + 1) * num_dims,
                      queries.begin() + r * num_dims);
        std::vector<float> exact_distances(static_cast<size_t>(num_short) * num_near_neighbors);
        std::vector<int64_t> exact_indices(static_cast<size_t>(num_short) * num_near_neighbors);
        faiss::IndexFlatL2 exact_index(num_dims);
        exact_index.add(num_points, points);
        exact_index.search(num_short, queries.data(), num_near_neighbors,
                           exact_distances.data(), exact_indices.data());
        for (int64_t r = 0; r < num_short; r++)
        {
            std::copy(exact_distances.begin() + r * num_near_neighbors,
                      exact_distances.begin() + (r + 1) * num_near_neighbors,
                      host_distances.begin() + short_rows[r] * num_near_neighbors);
            std::copy(exact_indices.begin() + r * num_near_neighbors,
                      exact_indices.begin() + (r + 1) * num_near_neighbors,
                      host_indices.begin() + short_rows[r] * num_near_neighbors);
        }
        thrust::copy(host_indices.begin(), host_indices.end(), indices_device.begin());
        thrust::copy(host_distances.begin(), host_distances.end(), distances_device.begin());
    }

    PutSelfFirst<<<(num_points + 255) / 256, 256>>>(indices, distances, num_points, num_near_neighbors);
    GpuErrorCheck(cudaGetLastError());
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
