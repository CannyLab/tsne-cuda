// The repulsive forces of t-SNE by FFT-accelerated interpolation on a grid
// (Linderman et al., Nature Methods 2019), for embeddings in 1, 2 or 3
// dimensions.
//
// Each point's force is F_i = sum_j G(y_i - y_j), with the odd kernel
// G(r) = r / (1 + |r|^2)^2, and Z = sum over i != j of K(y_i - y_j), with
// K(r) = 1 / (1 + |r|^2). Both are convolutions of the points' density with
// a smooth kernel, as in particle-mesh methods: the points are spread to the
// nodes of a grid (3 per box per dimension, Lagrange interpolation), the grid
// is convolved with K and the D components of G by FFT, and the D + 1 results
// are interpolated back to the points. FIt-SNE instead computes the force as
// y_i phi_1 - phi_y, the difference of two convolutions with (1 + r^2)^-2,
// which needs D + 2 of them and loses accuracy to cancellation far from the
// origin.
//
// There are no atomics, so the result is the same on every run. The kernels
// are templates on D; loops over D, over the 3^D nodes of a box and over the
// 2^D mirrored copies of the kernels unroll at compile time.
//
// Layouts: points and forces are D x N (all first coordinates, then all
// second coordinates, ...). Boxes are numbered with the first dimension
// fastest; the grid of nodes and the FFT arrays have the first dimension
// slowest.

#include "include/kernels/nbodyfft.h"
#include "include/util/reduce_utils.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <thrust/binary_search.h>
#include <thrust/extrema.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <vector>

namespace
{

constexpr int kP = 3; // Interpolation nodes per box per dimension

__host__ __device__ constexpr int IntPow(int base, int exp)
{
    return exp == 0 ? 1 : base * IntPow(base, exp - 1);
}

long long LongPow(long long base, int exp)
{
    long long result = 1;
    for (int k = 0; k < exp; k++)
        result *= base;
    return result;
}

long long NumBlocks(long long threads, int block_size)
{
    return (threads + block_size - 1) / block_size;
}

// Index in the grid of nodes of a box's node. The node's index within its
// box has the first dimension slowest.
template <int D>
__device__ __forceinline__ int GridIndex(int box, const int node, const int n_boxes)
{
    const int n1d = n_boxes * kP;
    int idx = 0;
#pragma unroll
    for (int d = 0; d < D; d++)
    {
        const int c = box % n_boxes; // the box's coordinate in dimension d
        box /= n_boxes;
        const int a = node / IntPow(kP, D - 1 - d) % kP;
        idx = idx * n1d + c * kP + a;
    }
    return idx;
}

// The interpolation weight of point i for a node of its box: the product of
// its Lagrange weights in each dimension.
template <int D>
__device__ __forceinline__ float NodeWeight(const float *__restrict__ interpolated, const int i,
                                            const int node, const int N)
{
    float weight = 1.0f;
#pragma unroll
    for (int d = 0; d < D; d++)
        weight *= interpolated[(d * kP + node / IntPow(kP, D - 1 - d) % kP) * N + i];
    return weight;
}

template <int D>
__global__ void compute_point_box_idx(int *__restrict__ point_box_idx, float *__restrict__ in_box,
                                      const float *__restrict__ points, const float coord_min,
                                      const float box_width, const int n_boxes, const int N)
{
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= N)
        return;

    int box_idx = 0;
    int stride = 1;
#pragma unroll
    for (int d = 0; d < D; d++)
    {
        const float y = points[d * N + i];
        int idx = (int)((y - coord_min) / box_width);
        idx = max(0, idx);
        idx = min(n_boxes - 1, idx);
        box_idx += idx * stride;
        stride *= n_boxes;
        const float box_lower_bound = idx * box_width + coord_min;
        in_box[d * N + i] = (y - box_lower_bound) / box_width;
    }
    point_box_idx[i] = box_idx;
}

// The Lagrange weights of each point for the nodes of its box, in one
// dimension.
__global__ void interpolate_device(
    float *__restrict__ interpolated_values,
    const float *__restrict__ y_in_box,
    const float *__restrict__ y_tilde_spacings,
    const float *__restrict__ denominator,
    const int n_interpolation_points,
    const int N)
{
    const int TID = threadIdx.x + blockIdx.x * blockDim.x;
    if (TID >= N * n_interpolation_points)
        return;

    const int i = TID % N;
    const int j = TID / N;

    float value = 1;
    const float ybox_i = y_in_box[i];
    for (int k = 0; k < n_interpolation_points; k++)
    {
        if (j != k)
        {
            value *= ybox_i - y_tilde_spacings[k];
        }
    }
    interpolated_values[j * N + i] = value / denominator[j];
}

// Spreading the points to the nodes (the density, or w coefficients).
// Compute sorts the points by box with a stable sort, so each box's points are
// contiguous and in index order, and splits them into chunks of at most
// kChunkPoints points of one box. One block adds up each chunk's weights in a
// fixed order, and then one thread per box and node adds up the box's chunks
// in order. There are no atomics, so the result is the same on every run
// (#129), and a box crowded with points is split over many blocks.
constexpr int kBoxBlockSize = 64;
constexpr int kChunkPoints = 16 * kBoxBlockSize;

// Also writes a 0 after the last box, so that an exclusive scan of
// n_total_boxes + 1 counts ends with the number of chunks.
__global__ void count_box_chunks(int *__restrict__ box_chunks, const int *__restrict__ box_start,
                                 const int n_total_boxes)
{
    const int b = threadIdx.x + blockIdx.x * blockDim.x;
    if (b < n_total_boxes)
        box_chunks[b] = (box_start[b + 1] - box_start[b] + kChunkPoints - 1) / kChunkPoints;
    else if (b == n_total_boxes)
        box_chunks[b] = 0;
}

__global__ void write_chunks(int *__restrict__ chunk_box, int *__restrict__ chunk_begin,
                             const int *__restrict__ box_start, const int *__restrict__ chunk_start,
                             const int n_total_boxes)
{
    const int b = threadIdx.x + blockIdx.x * blockDim.x;
    if (b >= n_total_boxes)
        return;
    int chunk = chunk_start[b];
    for (int begin = box_start[b]; begin < box_start[b + 1]; begin += kChunkPoints, chunk++)
    {
        chunk_box[chunk] = b;
        chunk_begin[chunk] = begin;
    }
}

template <int D>
__global__ void compute_chunk_sums(
    float *__restrict__ chunk_sums,
    const int *__restrict__ chunk_box,
    const int *__restrict__ chunk_begin,
    const int *__restrict__ num_chunks,
    const int *__restrict__ points_by_box,
    const int *__restrict__ box_start,
    const float *__restrict__ interpolated,
    const int N)
{
    constexpr int kNodes = IntPow(kP, D);
    static_assert(kNodes <= kBoxBlockSize, "one thread writes each node of a chunk");
    __shared__ float partial[kNodes][kBoxBlockSize];

    // The launch is for the most chunks there can be.
    const int chunk = blockIdx.x;
    if (chunk >= *num_chunks)
        return;
    const int box = chunk_box[chunk];
    const int begin = chunk_begin[chunk];
    const int end = min(begin + kChunkPoints, box_start[box + 1]);

    float acc[kNodes];
#pragma unroll
    for (int n = 0; n < kNodes; n++)
        acc[n] = 0.0f;
    for (int s = begin + threadIdx.x; s < end; s += kBoxBlockSize)
    {
        const int i = points_by_box[s];
#pragma unroll
        for (int n = 0; n < kNodes; n++)
            acc[n] += NodeWeight<D>(interpolated, i, n, N);
    }

#pragma unroll
    for (int n = 0; n < kNodes; n++)
        partial[n][threadIdx.x] = acc[n];
    __syncthreads();
    for (int stride = kBoxBlockSize / 2; stride > 0; stride /= 2)
    {
        if (threadIdx.x < stride)
        {
#pragma unroll
            for (int n = 0; n < kNodes; n++)
                partial[n][threadIdx.x] += partial[n][threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x < kNodes)
        chunk_sums[static_cast<long long>(chunk) * kNodes + threadIdx.x] = partial[threadIdx.x][0];
}

template <int D>
__global__ void compute_w_coefficients(
    float *__restrict__ w_coefficients,
    const float *__restrict__ chunk_sums,
    const int *__restrict__ chunk_start,
    const int n_boxes,
    const long long num_values)
{
    constexpr int kNodes = IntPow(kP, D);
    const long long TID = threadIdx.x + static_cast<long long>(blockIdx.x) * blockDim.x;
    if (TID >= num_values)
        return;
    const int box = static_cast<int>(TID / kNodes);
    const int node = static_cast<int>(TID % kNodes);
    float sum = 0.0f;
    for (int c = chunk_start[box]; c < chunk_start[box + 1]; c++)
        sum += chunk_sums[static_cast<long long>(c) * kNodes + node];
    w_coefficients[GridIndex<D>(box, node, n_boxes)] = sum;
}

// The kernels K and G_1, ..., G_D between the first node and every node of the
// grid, each written into an array of twice the grid's size in each dimension
// whose circular convolution is the grid's ordinary convolution: entry
// n1d + c holds the kernel at offset c * h, for c from -(n1d - 1) to n1d - 1
// in each dimension. G_d is odd in dimension d, so its mirrored copies differ
// in sign.
template <int D>
__global__ void compute_kernels_tilde(
    float *__restrict__ kernels,
    const float h,
    const int n1d,
    const int n_fft,
    const long long nodes,
    const long long fft_size)
{
    const long long TID = threadIdx.x + static_cast<long long>(blockIdx.x) * blockDim.x;
    if (TID >= nodes)
        return;

    int c[D];
    long long rem = TID;
#pragma unroll
    for (int d = D - 1; d >= 0; d--)
    {
        c[d] = static_cast<int>(rem % n1d);
        rem /= n1d;
    }
    double r2 = 0.0;
#pragma unroll
    for (int d = 0; d < D; d++)
    {
        const double offset = static_cast<double>(c[d]) * h;
        r2 += offset * offset;
    }
    const double k = 1.0 / (1.0 + r2);
    const double k2 = k * k;

#pragma unroll
    for (int m = 0; m < (1 << D); m++)
    {
        long long idx = 0;
#pragma unroll
        for (int d = 0; d < D; d++)
            idx = idx * n_fft + (((m >> d) & 1) ? n1d - c[d] : n1d + c[d]);
        kernels[idx] = static_cast<float>(k);
#pragma unroll
        for (int d = 0; d < D; d++)
        {
            const double offset = (((m >> d) & 1) ? -1.0 : 1.0) * static_cast<double>(c[d]) * h;
            kernels[(1 + d) * fft_size + idx] = static_cast<float>(offset * k2);
        }
    }
}

// The w coefficients into the first corner of the FFT array, whose other
// entries stay zero.
template <int D>
__global__ void copy_to_fft_input(
    float *__restrict__ fft_input,
    const float *__restrict__ w_coefficients,
    const int n1d,
    const int n_fft,
    const long long nodes)
{
    const long long TID = threadIdx.x + static_cast<long long>(blockIdx.x) * blockDim.x;
    if (TID >= nodes)
        return;
    long long rem = TID, out = 0, stride = 1;
#pragma unroll
    for (int d = D - 1; d >= 0; d--)
    {
        out += (rem % n1d) * stride;
        rem /= n1d;
        stride *= n_fft;
    }
    fft_input[out] = w_coefficients[TID];
}

// The density's transform times each kernel's
__global__ void multiply_transforms(
    thrust::complex<float> *__restrict__ products,
    const thrust::complex<float> *__restrict__ density,
    const thrust::complex<float> *__restrict__ kernels,
    const long long complex_values,
    const long long total)
{
    const long long TID = threadIdx.x + static_cast<long long>(blockIdx.x) * blockDim.x;
    if (TID < total)
        products[TID] = density[TID % complex_values] * kernels[TID];
}

// The convolutions' values at the nodes, which start n1d entries into each
// dimension of the FFT outputs, divided by cuFFT's scale: for each node, Z's
// sum and then the D components of the force.
template <int D>
__global__ void copy_from_fft_output(
    float *__restrict__ y_tilde,
    const float *__restrict__ fft_output,
    const int n1d,
    const int n_fft,
    const long long nodes,
    const long long fft_size,
    const float scale)
{
    constexpr int E = D + 1;
    const long long TID = threadIdx.x + static_cast<long long>(blockIdx.x) * blockDim.x;
    if (TID >= E * nodes)
        return;

    const int e = static_cast<int>(TID / nodes);
    const long long loc = TID % nodes;
    long long rem = loc, out = 0, stride = 1;
#pragma unroll
    for (int d = D - 1; d >= 0; d--)
    {
        out += (rem % n1d + n1d) * stride;
        rem /= n1d;
        stride *= n_fft;
    }
    y_tilde[e + E * loc] = fft_output[e * fft_size + out] / scale;
}

// Each point's sum of q_ij over j != i (taking off q_ii = 1) and its force,
// interpolated from the nodes of its box. One thread per point and value, in
// a fixed order.
template <int D>
__global__ void interpolate_outputs(
    float *__restrict__ normalization,
    float *__restrict__ forces,
    const int *__restrict__ point_box_idx,
    const float *__restrict__ y_tilde,
    const float *__restrict__ interpolated,
    const int N,
    const int n_boxes)
{
    constexpr int E = D + 1;
    constexpr int kNodes = IntPow(kP, D);
    const int TID = threadIdx.x + blockIdx.x * blockDim.x;
    if (TID >= N * E)
        return;

    const int i = TID / E;
    const int e = TID % E;
    const int box = point_box_idx[i];
    float sum = 0.0f;
#pragma unroll
    for (int node = 0; node < kNodes; node++)
        sum += NodeWeight<D>(interpolated, i, node, N) * y_tilde[GridIndex<D>(box, node, n_boxes) * E + e];
    if (e == 0)
        normalization[i] = sum - 1.0f;
    else
        forces[(e - 1) * N + i] = sum;
}

// Grid sizes: numbers of boxes per dimension with no prime factor above 7
// (so the FFT sizes, 6 times as many, have none either), about 15% apart so
// that the grid changes size rarely as the embedding grows.
const std::vector<int> &Ladder()
{
    static const std::vector<int> ladder = []
    {
        std::vector<int> sizes;
        for (int n = 1; n <= (1 << 21); n++)
        {
            int m = n;
            for (int p : {2, 3, 5, 7})
                while (m % p == 0)
                    m /= p;
            if (m == 1 && (n <= 8 || n >= 1.15 * sizes.back()))
                sizes.push_back(n);
        }
        return sizes;
    }();
    return ladder;
}

// The smallest ladder size >= n, and the largest <= n
int LadderCeil(int n)
{
    const std::vector<int> &ladder = Ladder();
    auto it = std::lower_bound(ladder.begin(), ladder.end(), n);
    return it == ladder.end() ? ladder.back() : *it;
}

int LadderFloor(int n)
{
    const std::vector<int> &ladder = Ladder();
    auto it = std::upper_bound(ladder.begin(), ladder.end(), n);
    return it == ladder.begin() ? 1 : *(it - 1);
}

// t-SNE's defaults per dimension (index D), chosen for speed on an RTX 4090
// with t-SNE runs on 100,000 and 1,000,000 points: the widest boxes whose
// final KL divergence stays within about 0.3% of much finer grids in 1D and
// 2D (0.5 and 0.75), and in 3D, where the grid's size is cubed, 2 with at
// most 64 boxes per dimension (KL within about 1%). Force errors against
// exact sums on a 100,000-point embedding: 1D 0.1%, 2D 0.2%, 3D 3 to 5%.
constexpr float kDefaultBoxWidth[4] = {0.0f, 0.5f, 0.75f, 2.0f};
constexpr int kDefaultMaxBoxes[4] = {0, 0, 0, 64};
constexpr int kMaxCachedPlans[4] = {0, 8, 8, 3};

template <typename T>
void Grow(thrust::device_vector<T> &v, long long size)
{
    if (static_cast<long long>(v.size()) < size)
    {
        v.clear();
        v.shrink_to_fit();
        v.resize(size);
    }
}

// The most chunks there can be: every point's box starts one, and a chunk
// holds at most kChunkPoints points.
long long MaxChunks(long long n_total_boxes, int num_points)
{
    return num_points / kChunkPoints + std::min(n_total_boxes, static_cast<long long>(num_points)) + 1;
}

} // namespace

template <int D>
tsnecuda::FftRepulsion<D>::FftRepulsion(int num_points, const FftGridOptions &grid)
    : num_points_(num_points), grid_(grid), normalization_(num_points),
      point_box_idx_(num_points), in_box_(D * num_points), interpolated_(D * kP * num_points),
      box_keys_(num_points), points_by_box_(num_points)
{
    // The interpolation nodes in [0, 1] and the denominators of their
    // Lagrange polynomials.
    const float h = 1 / (float)kP;
    float spacings[kP];
    spacings[0] = h / 2;
    for (int i = 1; i < kP; i++)
        spacings[i] = spacings[i - 1] + h;
    float denominator[kP];
    for (int i = 0; i < kP; i++)
    {
        denominator[i] = 1;
        for (int j = 0; j < kP; j++)
            if (i != j)
                denominator[i] *= spacings[i] - spacings[j];
    }
    y_tilde_spacings_.assign(spacings, spacings + kP);
    denominator_.assign(denominator, denominator + kP);
}

template <int D>
tsnecuda::FftRepulsion<D>::~FftRepulsion()
{
    for (auto &entry : plans_)
    {
        cufftDestroy(entry.second.kernel);
        cufftDestroy(entry.second.dft);
        cufftDestroy(entry.second.idft);
    }
}

template <int D>
size_t tsnecuda::FftRepulsion<D>::GridBytes(int n_boxes, int num_points)
{
    constexpr long long E = kOutputs;
    const long long n1d = kP * static_cast<long long>(n_boxes), n_fft = 2 * n1d;
    const long long nodes = LongPow(n1d, D);
    const long long real = LongPow(n_fft, D);
    const long long complex_values = LongPow(n_fft, D - 1) * (n_fft / 2 + 1);
    const long long n_total_boxes = LongPow(n_boxes, D);
    const long long max_chunks = MaxChunks(n_total_boxes, num_points);
    // The density at the nodes and the convolutions there; the density's FFT
    // input and the convolutions' outputs; the transforms of the density, the
    // kernels and their products (2 floats each); cuFFT's work area, taken as
    // one more set of products; and the chunks' sums.
    long long floats = nodes * (1 + E) + real * (1 + E) + 2 * complex_values * (1 + 3 * E) +
                       max_chunks * IntPow(kP, D);
    long long bytes = floats * static_cast<long long>(sizeof(float));
    // The boxes' starts, chunk counts and first chunks, and the chunks' boxes
    // and starts
    bytes += (3 * (n_total_boxes + 1) + 2 * max_chunks) * static_cast<long long>(sizeof(int));
    return static_cast<size_t>(bytes);
}

template <int D>
int tsnecuda::FftRepulsion<D>::MaxBoxesFor(size_t bytes, int num_points)
{
    // The grid grows with the number of boxes, so search for the largest
    // that fits.
    auto fits = [&](int n)
    {
        const long long n1d = kP * static_cast<long long>(n), n_fft = 2 * n1d;
        // cuFFT plans and the grid's indices are ints.
        return LongPow(n_fft, D) <= INT_MAX &&
               LongPow(n1d, D) * kOutputs <= INT_MAX &&
               GridBytes(n, num_points) <= bytes;
    };
    int low = 0, high = 1 << 24; // fits(low), and !fits(high)
    if (fits(high))
        return high;
    while (high - low > 1)
    {
        const int mid = low + (high - low) / 2;
        if (fits(mid))
            low = mid;
        else
            high = mid;
    }
    return low;
}

template <int D>
tsnecuda::FftGridOptions tsnecuda::FftRepulsion<D>::DefaultGrid(int num_points)
{
    FftGridOptions grid;
    grid.box_width = kDefaultBoxWidth[D];
    grid.min_boxes = 1;
    int max_boxes = kDefaultMaxBoxes[D];
    if (const char *v = std::getenv("TSNE_FFT_BOX_WIDTH"))
        grid.box_width = static_cast<float>(std::atof(v));
    if (const char *v = std::getenv("TSNE_FFT_MAX_BOXES"))
        max_boxes = std::atoi(v);
    size_t free_bytes, total_bytes;
    GpuErrorCheck(cudaMemGetInfo(&free_bytes, &total_bytes));
    grid.max_boxes = MaxBoxesFor(free_bytes / 2, num_points);
    if (max_boxes > 0)
        grid.max_boxes = std::min(grid.max_boxes, max_boxes);
    if (grid.max_boxes < 1)
        throw tsnecuda::Error("Not enough GPU memory for the FFT grid.");
    if (grid.box_width <= 0.0f)
        grid.max_boxes = 0;
    return grid;
}

template <int D>
typename tsnecuda::FftRepulsion<D>::GridChoice tsnecuda::FftRepulsion<D>::ChooseGrid(float extent) const
{
    if (grid_.box_width <= 0.0f)
        return {grid_.fixed_boxes, extent / (float)grid_.fixed_boxes};
    const double wanted = std::isfinite(extent) ? std::ceil(extent / static_cast<double>(grid_.box_width)) : 1.0;
    const int needed = static_cast<int>(std::min(std::max(wanted, static_cast<double>(std::max(grid_.min_boxes, 1))),
                                                 static_cast<double>(1 << 24)));
    int n = LadderCeil(needed);
    // Keep the current grid while it covers the embedding and isn't much
    // larger than it needs to be: the kernels' transforms and the cuFFT plans
    // are then reused.
    if (n_boxes_ >= needed && 4LL * needed > 3LL * n_boxes_)
        n = n_boxes_;
    if (grid_.max_boxes > 0 && n > grid_.max_boxes)
    {
        // Too large: wider boxes instead
        n = LadderFloor(grid_.max_boxes);
        return {n, extent / (float)n};
    }
    return {n, grid_.box_width};
}

template <int D>
void tsnecuda::FftRepulsion<D>::Resize(int n_boxes)
{
    if (n_boxes == n_boxes_)
        return;
    n_boxes_ = n_boxes;
    const long long n1d = kP * static_cast<long long>(n_boxes), n_fft = 2 * n1d;
    const long long nodes = LongPow(n1d, D);
    const long long real = LongPow(n_fft, D);
    const long long complex_values = LongPow(n_fft, D - 1) * (n_fft / 2 + 1);
    const long long n_total_boxes = LongPow(n_boxes, D);
    const long long max_chunks = MaxChunks(n_total_boxes, num_points_);
    Grow(w_coefficients_, nodes);
    Grow(y_tilde_, nodes * kOutputs);
    Grow(fft_input_, real);
    Grow(fft_output_, kOutputs * real);
    Grow(fft_density_, complex_values);
    Grow(fft_kernels_, kOutputs * complex_values);
    Grow(fft_products_, kOutputs * complex_values);
    Grow(box_start_, n_total_boxes + 1);
    Grow(box_chunks_, n_total_boxes + 1);
    Grow(chunk_start_, n_total_boxes + 1);
    Grow(chunk_box_, max_chunks);
    Grow(chunk_begin_, max_chunks);
    Grow(chunk_sums_, max_chunks * IntPow(kP, D));
    // Only a corner of the density's FFT input is written each step; the rest
    // has to be zero.
    GpuErrorCheck(cudaMemsetAsync(thrust::raw_pointer_cast(fft_input_.data()), 0, real * sizeof(float)));
}

template <int D>
typename tsnecuda::FftRepulsion<D>::Plans &tsnecuda::FftRepulsion<D>::PlansFor(int n_boxes)
{
    auto found = plans_.find(n_boxes);
    if (found == plans_.end())
    {
        if (static_cast<int>(plans_.size()) >= kMaxCachedPlans[D])
        {
            auto oldest = plans_.begin();
            for (auto it = plans_.begin(); it != plans_.end(); ++it)
                if (it->second.last_used < oldest->second.last_used)
                    oldest = it;
            cufftDestroy(oldest->second.kernel);
            cufftDestroy(oldest->second.dft);
            cufftDestroy(oldest->second.idft);
            plans_.erase(oldest);
        }
        const int n_fft = 2 * kP * n_boxes;
        const int real = static_cast<int>(LongPow(n_fft, D));
        const int complex_values = static_cast<int>(LongPow(n_fft, D - 1) * (n_fft / 2 + 1));
        int dims[D];
        for (int d = 0; d < D; d++)
            dims[d] = n_fft;
        Plans plans;
        size_t work_size;
        CufftSafeCall(cufftCreate(&plans.kernel));
        CufftSafeCall(cufftCreate(&plans.dft));
        CufftSafeCall(cufftCreate(&plans.idft));
        // The kernels' transforms, the density's, and the convolutions'
        // inverses
        CufftSafeCall(cufftMakePlanMany(plans.kernel, D, dims,
                                        NULL, 1, real,
                                        NULL, 1, complex_values,
                                        CUFFT_R2C, kOutputs, &work_size));
        CufftSafeCall(cufftMakePlanMany(plans.dft, D, dims,
                                        NULL, 1, real,
                                        NULL, 1, complex_values,
                                        CUFFT_R2C, 1, &work_size));
        CufftSafeCall(cufftMakePlanMany(plans.idft, D, dims,
                                        NULL, 1, complex_values,
                                        NULL, 1, real,
                                        CUFFT_C2R, kOutputs, &work_size));
        found = plans_.emplace(n_boxes, plans).first;
    }
    found->second.last_used = steps_;
    return found->second;
}

template <int D>
void tsnecuda::FftRepulsion<D>::Compute(GpuOptions &gpu_opt, thrust::device_vector<float> &points,
                                        thrust::device_vector<float> &repulsive_forces, float *z)
{
    constexpr int E = kOutputs;
    const int N = num_points_;
    steps_++;

    // The grid covers the cube [min, min + n_boxes * box_width]^D.
    auto minmax = thrust::minmax_element(TSNE_THRUST_ASYNC(allocator_), points.begin(), points.end());
    const float min_coord = minmax.first[0];
    const float max_coord = minmax.second[0];
    const GridChoice choice = ChooseGrid(max_coord - min_coord);
    Resize(choice.n_boxes);
    Plans &plans = PlansFor(n_boxes_);

    const int n_boxes = n_boxes_;
    const float box_width = choice.box_width;
    const int n1d = kP * n_boxes;
    const int n_fft = 2 * n1d;
    const long long n_total_boxes = LongPow(n_boxes, D);
    const long long nodes = LongPow(n1d, D);
    const long long fft_size = LongPow(n_fft, D);
    const long long complex_values = LongPow(n_fft, D - 1) * (n_fft / 2 + 1);
    const int num_threads = gpu_opt.fft_kernel_threads;

    // The kernels' transforms depend only on the grid's size and the nodes'
    // spacing, which change rarely. fft_output_ is their scratch space.
    const float h = box_width / (float)kP;
    if (n_boxes != kernel_boxes_ || h != kernel_h_)
    {
        GpuErrorCheck(cudaMemsetAsync(thrust::raw_pointer_cast(fft_output_.data()), 0, E * fft_size * sizeof(float)));
        compute_kernels_tilde<D><<<NumBlocks(nodes, 256), 256>>>(
            thrust::raw_pointer_cast(fft_output_.data()), h, n1d, n_fft, nodes, fft_size);
        TSNE_MAYBE_SYNC();
        CufftSafeCall(cufftExecR2C(plans.kernel,
                                   reinterpret_cast<cufftReal *>(thrust::raw_pointer_cast(fft_output_.data())),
                                   reinterpret_cast<cufftComplex *>(thrust::raw_pointer_cast(fft_kernels_.data()))));
        kernel_boxes_ = n_boxes;
        kernel_h_ = h;
    }

    // Each point's box, and its Lagrange weights in each dimension
    compute_point_box_idx<D><<<NumBlocks(N, num_threads), num_threads>>>(
        thrust::raw_pointer_cast(point_box_idx_.data()), thrust::raw_pointer_cast(in_box_.data()),
        thrust::raw_pointer_cast(points.data()), min_coord, box_width, n_boxes, N);
    TSNE_MAYBE_SYNC();
    for (int d = 0; d < D; d++)
    {
        interpolate_device<<<NumBlocks(static_cast<long long>(N) * kP, num_threads), num_threads>>>(
            thrust::raw_pointer_cast(interpolated_.data()) + d * kP * N,
            thrust::raw_pointer_cast(in_box_.data()) + d * N,
            thrust::raw_pointer_cast(y_tilde_spacings_.data()),
            thrust::raw_pointer_cast(denominator_.data()),
            kP, N);
        TSNE_MAYBE_SYNC();
    }

    // Step 1: spread the points to the nodes. Sort them by box; a stable
    // sort keeps each box's points in index order. box_start_[b] is where box
    // b's points start, chunk_start_[b] its first chunk of at most
    // kChunkPoints points, and chunk_start_[n_total_boxes] the number of
    // chunks.
    thrust::copy(TSNE_THRUST_ASYNC(allocator_), point_box_idx_.begin(), point_box_idx_.end(), box_keys_.begin());
    thrust::sequence(TSNE_THRUST_ASYNC(allocator_), points_by_box_.begin(), points_by_box_.end());
    thrust::stable_sort_by_key(TSNE_THRUST_ASYNC(allocator_), box_keys_.begin(), box_keys_.end(),
                               points_by_box_.begin());
    thrust::lower_bound(TSNE_THRUST_ASYNC(allocator_), box_keys_.begin(), box_keys_.end(),
                        thrust::counting_iterator<int>(0),
                        thrust::counting_iterator<int>(static_cast<int>(n_total_boxes) + 1),
                        box_start_.begin());
    const int box_blocks = static_cast<int>(NumBlocks(n_total_boxes + 1, 256));
    count_box_chunks<<<box_blocks, 256>>>(
        thrust::raw_pointer_cast(box_chunks_.data()), thrust::raw_pointer_cast(box_start_.data()),
        static_cast<int>(n_total_boxes));
    thrust::exclusive_scan(TSNE_THRUST_ASYNC(allocator_), box_chunks_.begin(),
                           box_chunks_.begin() + n_total_boxes + 1, chunk_start_.begin());
    write_chunks<<<box_blocks, 256>>>(
        thrust::raw_pointer_cast(chunk_box_.data()), thrust::raw_pointer_cast(chunk_begin_.data()),
        thrust::raw_pointer_cast(box_start_.data()), thrust::raw_pointer_cast(chunk_start_.data()),
        static_cast<int>(n_total_boxes));
    TSNE_MAYBE_SYNC();
    compute_chunk_sums<D><<<MaxChunks(n_total_boxes, N), kBoxBlockSize>>>(
        thrust::raw_pointer_cast(chunk_sums_.data()),
        thrust::raw_pointer_cast(chunk_box_.data()),
        thrust::raw_pointer_cast(chunk_begin_.data()),
        thrust::raw_pointer_cast(chunk_start_.data()) + n_total_boxes,
        thrust::raw_pointer_cast(points_by_box_.data()),
        thrust::raw_pointer_cast(box_start_.data()),
        thrust::raw_pointer_cast(interpolated_.data()),
        N);
    TSNE_MAYBE_SYNC();
    const long long num_values = n_total_boxes * IntPow(kP, D);
    compute_w_coefficients<D><<<NumBlocks(num_values, 256), 256>>>(
        thrust::raw_pointer_cast(w_coefficients_.data()),
        thrust::raw_pointer_cast(chunk_sums_.data()),
        thrust::raw_pointer_cast(chunk_start_.data()),
        n_boxes, num_values);
    TSNE_MAYBE_SYNC();

    // Step 2: convolve the density with K and G_1, ..., G_D by FFT
    copy_to_fft_input<D><<<NumBlocks(nodes, num_threads), num_threads>>>(
        thrust::raw_pointer_cast(fft_input_.data()),
        thrust::raw_pointer_cast(w_coefficients_.data()),
        n1d, n_fft, nodes);
    TSNE_MAYBE_SYNC();
    CufftSafeCall(cufftExecR2C(plans.dft,
                               reinterpret_cast<cufftReal *>(thrust::raw_pointer_cast(fft_input_.data())),
                               reinterpret_cast<cufftComplex *>(thrust::raw_pointer_cast(fft_density_.data()))));
    multiply_transforms<<<NumBlocks(E * complex_values, 256), 256>>>(
        thrust::raw_pointer_cast(fft_products_.data()),
        thrust::raw_pointer_cast(fft_density_.data()),
        thrust::raw_pointer_cast(fft_kernels_.data()),
        complex_values, E * complex_values);
    TSNE_MAYBE_SYNC();
    CufftSafeCall(cufftExecC2R(plans.idft,
                               reinterpret_cast<cufftComplex *>(thrust::raw_pointer_cast(fft_products_.data())),
                               reinterpret_cast<cufftReal *>(thrust::raw_pointer_cast(fft_output_.data()))));
    copy_from_fft_output<D><<<NumBlocks(E * nodes, num_threads), num_threads>>>(
        thrust::raw_pointer_cast(y_tilde_.data()),
        thrust::raw_pointer_cast(fft_output_.data()),
        n1d, n_fft, nodes, fft_size, static_cast<float>(fft_size));
    TSNE_MAYBE_SYNC();

    // Step 3: interpolate Z's sums and the forces back to the points
    interpolate_outputs<D><<<NumBlocks(static_cast<long long>(E) * N, num_threads), num_threads>>>(
        thrust::raw_pointer_cast(normalization_.data()),
        thrust::raw_pointer_cast(repulsive_forces.data()),
        thrust::raw_pointer_cast(point_box_idx_.data()),
        thrust::raw_pointer_cast(y_tilde_.data()),
        thrust::raw_pointer_cast(interpolated_.data()),
        N, n_boxes);
    TSNE_MAYBE_SYNC();
    tsnecuda::util::SumOnDevice(thrust::raw_pointer_cast(normalization_.data()), N, z, sum_partials_);
}

template class tsnecuda::FftRepulsion<1>;
template class tsnecuda::FftRepulsion<2>;
template class tsnecuda::FftRepulsion<3>;
