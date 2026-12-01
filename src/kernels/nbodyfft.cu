// The repulsive forces of t-SNE with FIt-SNE's FFT-accelerated interpolation,
// for embeddings in 1, 2 or 3 dimensions. The kernels are templates on the
// dimension D; loops over D, over the 3^D interpolation nodes of a box and
// over the 2^D mirrored copies of the kernel are unrolled at compile time.
//
// Layouts: points and forces are D x N (all first coordinates, then all
// second coordinates, ...). Boxes are numbered with the first dimension
// fastest; the grid of interpolation nodes and the FFT arrays have the first
// dimension slowest, as 4.2 had them in 2D.

#include "include/kernels/nbodyfft.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <thrust/binary_search.h>
#include <thrust/extrema.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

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
__global__ void compute_charges(float *__restrict__ charges, const float *__restrict__ points, const int N)
{
    constexpr int T = D + 2;
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= N)
        return;

    float y[D];
#pragma unroll
    for (int d = 0; d < D; d++)
        y[d] = points[d * N + i];

    charges[i * T + 0] = 1;
#pragma unroll
    for (int d = 0; d < D; d++)
        charges[i * T + 1 + d] = y[d];
    float squared_norm = y[0] * y[0];
#pragma unroll
    for (int d = 1; d < D; d++)
        squared_norm += y[d] * y[d];
    charges[i * T + D + 1] = squared_norm;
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

// The default kernels for the w coefficients and the potentials accumulate
// with atomicAdd. The order of the additions changes from run to run, so the
// embedding does too, even with the same input and starting layout.
template <int D>
__global__ void compute_interpolated_indices(
    float *__restrict__ w_coefficients,
    const int *__restrict__ point_box_idx,
    const float *__restrict__ charges,
    const float *__restrict__ interpolated,
    const int N,
    const int n_boxes)
{
    constexpr int T = D + 2;
    constexpr int kNodes = IntPow(kP, D);
    const long long TID = threadIdx.x + static_cast<long long>(blockIdx.x) * blockDim.x;
    if (TID >= static_cast<long long>(T) * kNodes * N)
        return;

    const int t = static_cast<int>(TID % T);
    const int i = static_cast<int>((TID / T) % N);
    const int node = static_cast<int>((TID / T) / N);
    atomicAdd(w_coefficients + GridIndex<D>(point_box_idx[i], node, n_boxes) * T + t,
              NodeWeight<D>(interpolated, i, node, N) * charges[i * T + t]);
}

template <int D>
__global__ void compute_potential_indices(
    float *__restrict__ potentials,
    const int *__restrict__ point_box_idx,
    const float *__restrict__ y_tilde,
    const float *__restrict__ interpolated,
    const int N,
    const int n_boxes)
{
    constexpr int T = D + 2;
    constexpr int kNodes = IntPow(kP, D);
    const long long TID = threadIdx.x + static_cast<long long>(blockIdx.x) * blockDim.x;
    if (TID >= static_cast<long long>(T) * kNodes * N)
        return;

    const int t = static_cast<int>(TID % T);
    const int i = static_cast<int>((TID / T) % N);
    const int node = static_cast<int>((TID / T) / N);
    atomicAdd(potentials + i * T + t,
              NodeWeight<D>(interpolated, i, node, N) *
                  y_tilde[GridIndex<D>(point_box_idx[i], node, n_boxes) * T + t]);
}

// The strict kernels give the same result on every run (#129). For the w
// coefficients, Compute sorts the points by box with a stable sort, and one
// block per box adds up its points in that order and combines the per-thread
// sums in a fixed tree.
constexpr int kBoxBlockSize = 64;

template <int D>
__global__ void compute_w_coefficients(
    float *__restrict__ w_coefficients,
    const int *__restrict__ points_by_box,
    const int *__restrict__ box_start,
    const float *__restrict__ charges,
    const float *__restrict__ interpolated,
    const int N,
    const int n_boxes)
{
    constexpr int T = D + 2;
    constexpr int kNodes = IntPow(kP, D);
    // A box has kNodes * T values, one per thread in the final step. In 3D
    // (135 values) they don't fit in a block, so the block goes through the
    // nodes in slices of one first-dimension node each (45 values). Every
    // value is still the sum over the box's points in the same order.
    constexpr int kSlice = kNodes * T <= kBoxBlockSize ? kNodes : kNodes / kP;
    constexpr int V = kSlice * T;
    static_assert(V <= kBoxBlockSize, "one thread writes each value of a slice");
    __shared__ float partial[V][kBoxBlockSize];

    const int box = blockIdx.x;
    const int begin = box_start[box];
    const int end = box_start[box + 1];
    if (begin == end)
    {
        // No points: every coefficient of the box is zero.
        for (int v = threadIdx.x; v < kNodes * T; v += kBoxBlockSize)
            w_coefficients[GridIndex<D>(box, v / T, n_boxes) * T + v % T] = 0.0f;
        return;
    }

    for (int first = 0; first < kNodes; first += kSlice)
    {
        float acc[V];
#pragma unroll
        for (int v = 0; v < V; v++)
            acc[v] = 0.0f;
        for (int s = begin + threadIdx.x; s < end; s += kBoxBlockSize)
        {
            const int i = points_by_box[s];
            float c[T];
#pragma unroll
            for (int t = 0; t < T; t++)
                c[t] = charges[i * T + t];
#pragma unroll
            for (int n = 0; n < kSlice; n++)
            {
                const float weight = NodeWeight<D>(interpolated, i, first + n, N);
#pragma unroll
                for (int t = 0; t < T; t++)
                    acc[n * T + t] += weight * c[t];
            }
        }

#pragma unroll
        for (int v = 0; v < V; v++)
            partial[v][threadIdx.x] = acc[v];
        __syncthreads();
        for (int stride = kBoxBlockSize / 2; stride > 0; stride /= 2)
        {
            if (threadIdx.x < stride)
                for (int v = 0; v < V; v++)
                    partial[v][threadIdx.x] += partial[v][threadIdx.x + stride];
            __syncthreads();
        }

        if (threadIdx.x < V)
        {
            const int v = threadIdx.x;
            w_coefficients[GridIndex<D>(box, first + v / T, n_boxes) * T + v % T] = partial[v][0];
        }
        __syncthreads();
    }
}

// Strict: each point's potentials are sums over the interpolation nodes of its
// box, and one thread computes each sum.
template <int D>
__global__ void compute_potentials(
    float *__restrict__ potentials,
    const int *__restrict__ point_box_idx,
    const float *__restrict__ y_tilde,
    const float *__restrict__ interpolated,
    const int N,
    const int n_boxes)
{
    constexpr int T = D + 2;
    constexpr int kNodes = IntPow(kP, D);
    const int TID = threadIdx.x + blockIdx.x * blockDim.x;
    if (TID >= N * T)
        return;

    const int t = TID % T;
    const int i = TID / T;
    const int box = point_box_idx[i];

    float sum = 0.0f;
#pragma unroll
    for (int node = 0; node < kNodes; node++)
        sum += NodeWeight<D>(interpolated, i, node, N) * y_tilde[GridIndex<D>(box, node, n_boxes) * T + t];
    potentials[i * T + t] = sum;
}

// The kernel (1 + r^2)^-2 between the first node and every node of the grid,
// written into the array of twice the grid's size in each dimension whose
// circular convolution is the grid's ordinary convolution: entry
// n1d + c and n1d - c along each dimension, for each of the 2^D sign choices.
template <int D>
__global__ void compute_kernel_tilde(
    float *__restrict__ kernel_tilde,
    const float coord_min,
    const float h,
    const int n1d,
    const int n_fft,
    const long long nodes)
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

    // As 4.2 computed it: the offsets in float, the kernel in double.
    double r2 = 1.0;
#pragma unroll
    for (int d = 0; d < D; d++)
        r2 += pow(coord_min + h / 2 - (coord_min + h / 2 + c[d] * h), 2);
    const float value = pow(r2, -2);

#pragma unroll
    for (int m = 0; m < (1 << D); m++)
    {
        long long idx = 0;
#pragma unroll
        for (int d = 0; d < D; d++)
            idx = idx * n_fft + (((m >> d) & 1) ? n1d - c[d] : n1d + c[d]);
        kernel_tilde[idx] = value;
    }
}

// The w coefficients of each term into the first corner of its FFT array,
// whose other entries stay zero.
template <int D>
__global__ void copy_to_fft_input(
    float *__restrict__ fft_input,
    const float *__restrict__ w_coefficients,
    const int n1d,
    const int n_fft,
    const long long nodes,
    const long long fft_size)
{
    constexpr int T = D + 2;
    const long long TID = threadIdx.x + static_cast<long long>(blockIdx.x) * blockDim.x;
    if (TID >= T * nodes)
        return;

    const int term = static_cast<int>(TID / nodes);
    const long long loc = TID % nodes;
    long long rem = loc, out = 0, stride = 1;
#pragma unroll
    for (int d = D - 1; d >= 0; d--)
    {
        out += (rem % n1d) * stride;
        rem /= n1d;
        stride *= n_fft;
    }
    fft_input[term * fft_size + out] = w_coefficients[term + loc * T];
}

// The values at the nodes from the convolution, which starts n1d entries into
// each dimension of the FFT output, divided by cuFFT's scale.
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
    constexpr int T = D + 2;
    const long long TID = threadIdx.x + static_cast<long long>(blockIdx.x) * blockDim.x;
    if (TID >= T * nodes)
        return;

    const int term = static_cast<int>(TID / nodes);
    const long long loc = TID % nodes;
    long long rem = loc, out = 0, stride = 1;
#pragma unroll
    for (int d = D - 1; d >= 0; d--)
    {
        out += (rem % n1d + n1d) * stride;
        rem /= n1d;
        stride *= n_fft;
    }
    y_tilde[term + T * loc] = fft_output[term * fft_size + out] / scale;
}

// The forces and each point's sum of q_ij (including q_ii = 1) from its
// potentials phi, the sums over j of (1 + |y_i - y_j|^2)^-2 times 1, y_j and
// |y_j|^2.
template <int D>
__global__ void compute_repulsive_forces_kernel(
    float *__restrict__ repulsive_forces,
    float *__restrict__ normalization,
    const float *__restrict__ points,
    const float *__restrict__ potentials,
    const int N)
{
    constexpr int T = D + 2;
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= N)
        return;

    float y[D], phi[T];
#pragma unroll
    for (int d = 0; d < D; d++)
        y[d] = points[d * N + i];
#pragma unroll
    for (int t = 0; t < T; t++)
        phi[t] = potentials[i * T + t];

    float r2 = 1;
#pragma unroll
    for (int d = 0; d < D; d++)
        r2 += y[d] * y[d];
    float dot = y[0] * phi[1];
#pragma unroll
    for (int d = 1; d < D; d++)
        dot += y[d] * phi[1 + d];
    normalization[i] = r2 * phi[0] - 2 * dot + phi[D + 1];

#pragma unroll
    for (int d = 0; d < D; d++)
        repulsive_forces[d * N + i] = y[d] * phi[0] - phi[1 + d];
}

// The smallest n >= n with no prime factor above 7, so that the FFT size 6n
// has none either.
int RoundUpToFftSize(int n)
{
    for (;; n++)
    {
        int m = n;
        for (int p : {2, 3, 5, 7})
            while (m % p == 0)
                m /= p;
        if (m == 1)
            return n;
    }
}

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

constexpr int kMaxCachedPlans = 4;

} // namespace

template <int D>
tsnecuda::FftRepulsion<D>::FftRepulsion(int num_points, bool strict, const FftGridOptions &grid)
    : num_points_(num_points), strict_(strict), grid_(grid),
      charges_(num_points * kTerms), potentials_(num_points * kTerms), normalization_(num_points),
      point_box_idx_(num_points), in_box_(D * num_points), interpolated_(D * kP * num_points),
      box_keys_(strict ? num_points : 0), points_by_box_(strict ? num_points : 0)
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
size_t tsnecuda::FftRepulsion<D>::GridBytes(int n_boxes, bool strict)
{
    const long long n1d = kP * static_cast<long long>(n_boxes), n_fft = 2 * n1d;
    const long long nodes = LongPow(n1d, D);
    const long long real = LongPow(n_fft, D);
    const long long complex_values = LongPow(n_fft, D - 1) * (n_fft / 2 + 1);
    // w coefficients and y tilde; the kernel and the terms' FFT inputs and
    // outputs; the kernel's and the terms' transforms (2 floats each); and
    // cuFFT's work area, taken as one more set of the terms' transforms.
    long long floats = 2 * nodes * kTerms + real * (1 + 2 * kTerms) + 2 * complex_values * (1 + 2 * kTerms);
    long long bytes = floats * static_cast<long long>(sizeof(float));
    if (strict)
        bytes += (LongPow(n_boxes, D) + 1) * static_cast<long long>(sizeof(int));
    return static_cast<size_t>(bytes);
}

template <int D>
int tsnecuda::FftRepulsion<D>::MaxBoxesFor(size_t bytes, bool strict)
{
    int best = 0;
    for (int n = 1; n <= (1 << 24); n++)
    {
        const long long n1d = kP * static_cast<long long>(n), n_fft = 2 * n1d;
        // cuFFT plans and the broadcast multiply take int sizes.
        if (LongPow(n_fft, D) > INT_MAX ||
            LongPow(n_fft, D - 1) * (n_fft / 2 + 1) * kTerms > INT_MAX ||
            LongPow(n1d, D) * kTerms > INT_MAX ||
            GridBytes(n, strict) > bytes)
            break;
        best = n;
    }
    return best;
}

template <int D>
int tsnecuda::FftRepulsion<D>::BoxesFor(float extent) const
{
    if (grid_.box_width <= 0.0f)
        return grid_.fixed_boxes;
    int n;
    if (!std::isfinite(extent))
        n = grid_.max_boxes > 0 ? grid_.max_boxes : grid_.fixed_boxes;
    else
        n = static_cast<int>(std::min(1e6, std::max(1.0, std::ceil(static_cast<double>(extent) / grid_.box_width))));
    n = std::max(n, grid_.min_boxes);
    if (grid_.max_boxes > 0)
        n = std::min(n, grid_.max_boxes);
    int rounded = RoundUpToFftSize(n);
    if (grid_.max_boxes > 0 && rounded > grid_.max_boxes)
    {
        // The largest size cuFFT is fast at under the limit
        for (rounded = n; rounded > 1 && RoundUpToFftSize(rounded) != rounded; rounded--)
            ;
    }
    return rounded;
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
    Grow(w_coefficients_, nodes * kTerms);
    Grow(y_tilde_, nodes * kTerms);
    Grow(kernel_tilde_, real);
    Grow(fft_kernel_tilde_, complex_values);
    Grow(fft_input_, kTerms * real);
    Grow(fft_w_coefficients_, kTerms * complex_values);
    Grow(fft_output_, kTerms * real);
    if (strict_)
        Grow(box_start_, LongPow(n_boxes, D) + 1);
    // Only part of the kernel's and the terms' FFT inputs is written each
    // step; the rest has to be zero.
    GpuErrorCheck(cudaMemsetAsync(thrust::raw_pointer_cast(kernel_tilde_.data()), 0, real * sizeof(float)));
    GpuErrorCheck(cudaMemsetAsync(thrust::raw_pointer_cast(fft_input_.data()), 0, kTerms * real * sizeof(float)));
}

template <int D>
typename tsnecuda::FftRepulsion<D>::Plans &tsnecuda::FftRepulsion<D>::PlansFor(int n_boxes)
{
    auto found = plans_.find(n_boxes);
    if (found == plans_.end())
    {
        if (plans_.size() >= kMaxCachedPlans)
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
        if (D == 1)
            CufftSafeCall(cufftMakePlan1d(plans.kernel, n_fft, CUFFT_R2C, 1, &work_size));
        else if (D == 2)
            CufftSafeCall(cufftMakePlan2d(plans.kernel, n_fft, n_fft, CUFFT_R2C, &work_size));
        else
            CufftSafeCall(cufftMakePlan3d(plans.kernel, n_fft, n_fft, n_fft, CUFFT_R2C, &work_size));
        CufftSafeCall(cufftMakePlanMany(plans.dft, D, dims,
                                        NULL, 1, real,
                                        NULL, 1, complex_values,
                                        CUFFT_R2C, kTerms, &work_size));
        CufftSafeCall(cufftMakePlanMany(plans.idft, D, dims,
                                        NULL, 1, complex_values,
                                        NULL, 1, real,
                                        CUFFT_C2R, kTerms, &work_size));
        found = plans_.emplace(n_boxes, plans).first;
    }
    found->second.last_used = steps_;
    return found->second;
}

template <int D>
float tsnecuda::FftRepulsion<D>::Compute(GpuOptions &gpu_opt, thrust::device_vector<float> &points,
                                         thrust::device_vector<float> &repulsive_forces)
{
    constexpr int T = kTerms;
    const int N = num_points_;
    steps_++;

    // The terms each point contributes: 1, its coordinates and |y|^2.
    const int rep_threads = gpu_opt.rep_kernel_threads;
    compute_charges<D><<<NumBlocks(N, rep_threads), rep_threads>>>(
        thrust::raw_pointer_cast(charges_.data()), thrust::raw_pointer_cast(points.data()), N);
    TSNE_MAYBE_SYNC();

    // The grid covers the cube [min, max]^D of all the coordinates.
    auto minmax = thrust::minmax_element(points.begin(), points.end());
    const float min_coord = minmax.first[0];
    const float max_coord = minmax.second[0];
    Resize(BoxesFor(max_coord - min_coord));
    Plans &plans = PlansFor(n_boxes_);

    const int n_boxes = n_boxes_;
    const float box_width = (max_coord - min_coord) / (float)n_boxes;
    const int n1d = kP * n_boxes;
    const int n_fft = 2 * n1d;
    const long long n_total_boxes = LongPow(n_boxes, D);
    const long long nodes = LongPow(n1d, D);
    const long long fft_size = LongPow(n_fft, D);
    const long long complex_values = LongPow(n_fft, D - 1) * (n_fft / 2 + 1);

    // The kernel between the nodes, and its transform
    const float h = box_width / (float)kP;
    compute_kernel_tilde<D><<<NumBlocks(nodes, 256), 256>>>(
        thrust::raw_pointer_cast(kernel_tilde_.data()), min_coord, h, n1d, n_fft, nodes);
    TSNE_MAYBE_SYNC();
    CufftSafeCall(cufftExecR2C(plans.kernel,
                               reinterpret_cast<cufftReal *>(thrust::raw_pointer_cast(kernel_tilde_.data())),
                               reinterpret_cast<cufftComplex *>(thrust::raw_pointer_cast(fft_kernel_tilde_.data()))));

    // Each point's box, and its Lagrange weights in each dimension
    const int num_threads = gpu_opt.fft_kernel_threads;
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

    // Step 1: spread the charges to the nodes (the w coefficients)
    if (strict_)
    {
        // Sort the points by box. A stable sort keeps the points of each box
        // in index order, so compute_w_coefficients always adds them in the
        // same order. box_start_[b] is where box b's points start.
        thrust::copy(point_box_idx_.begin(), point_box_idx_.end(), box_keys_.begin());
        thrust::sequence(points_by_box_.begin(), points_by_box_.end());
        thrust::stable_sort_by_key(box_keys_.begin(), box_keys_.end(), points_by_box_.begin());
        thrust::lower_bound(box_keys_.begin(), box_keys_.end(),
                            thrust::counting_iterator<int>(0),
                            thrust::counting_iterator<int>(static_cast<int>(n_total_boxes) + 1),
                            box_start_.begin());
        // Every box writes all of its coefficients, so they need no zeroing.
        compute_w_coefficients<D><<<n_total_boxes, kBoxBlockSize>>>(
            thrust::raw_pointer_cast(w_coefficients_.data()),
            thrust::raw_pointer_cast(points_by_box_.data()),
            thrust::raw_pointer_cast(box_start_.data()),
            thrust::raw_pointer_cast(charges_.data()),
            thrust::raw_pointer_cast(interpolated_.data()),
            N, n_boxes);
    }
    else
    {
        // cudaMemsetAsync rather than thrust::fill, which would synchronize.
        GpuErrorCheck(cudaMemsetAsync(thrust::raw_pointer_cast(w_coefficients_.data()), 0,
                                      nodes * T * sizeof(float)));
        compute_interpolated_indices<D><<<NumBlocks(static_cast<long long>(T) * IntPow(kP, D) * N, num_threads),
                                          num_threads>>>(
            thrust::raw_pointer_cast(w_coefficients_.data()),
            thrust::raw_pointer_cast(point_box_idx_.data()),
            thrust::raw_pointer_cast(charges_.data()),
            thrust::raw_pointer_cast(interpolated_.data()),
            N, n_boxes);
    }
    TSNE_MAYBE_SYNC();

    // Step 2: convolve the w coefficients with the kernel by FFT
    copy_to_fft_input<D><<<NumBlocks(T * nodes, num_threads), num_threads>>>(
        thrust::raw_pointer_cast(fft_input_.data()),
        thrust::raw_pointer_cast(w_coefficients_.data()),
        n1d, n_fft, nodes, fft_size);
    TSNE_MAYBE_SYNC();
    CufftSafeCall(cufftExecR2C(plans.dft,
                               reinterpret_cast<cufftReal *>(thrust::raw_pointer_cast(fft_input_.data())),
                               reinterpret_cast<cufftComplex *>(thrust::raw_pointer_cast(fft_w_coefficients_.data()))));
    // Each term's transform times the kernel's
    tsnecuda::util::BroadcastMatrixVector(
        fft_w_coefficients_, fft_kernel_tilde_, static_cast<int>(complex_values), T,
        thrust::multiplies<thrust::complex<float>>(), 0, thrust::complex<float>(1.0));
    CufftSafeCall(cufftExecC2R(plans.idft,
                               reinterpret_cast<cufftComplex *>(thrust::raw_pointer_cast(fft_w_coefficients_.data())),
                               reinterpret_cast<cufftReal *>(thrust::raw_pointer_cast(fft_output_.data()))));
    copy_from_fft_output<D><<<NumBlocks(T * nodes, num_threads), num_threads>>>(
        thrust::raw_pointer_cast(y_tilde_.data()),
        thrust::raw_pointer_cast(fft_output_.data()),
        n1d, n_fft, nodes, fft_size, static_cast<float>(fft_size));
    TSNE_MAYBE_SYNC();

    // Step 3: interpolate the values at the nodes back to the points (the
    // potentials)
    if (strict_)
    {
        // Every point's potentials are written, so they need no zeroing.
        compute_potentials<D><<<NumBlocks(static_cast<long long>(T) * N, num_threads), num_threads>>>(
            thrust::raw_pointer_cast(potentials_.data()),
            thrust::raw_pointer_cast(point_box_idx_.data()),
            thrust::raw_pointer_cast(y_tilde_.data()),
            thrust::raw_pointer_cast(interpolated_.data()),
            N, n_boxes);
    }
    else
    {
        GpuErrorCheck(cudaMemsetAsync(thrust::raw_pointer_cast(potentials_.data()), 0,
                                      potentials_.size() * sizeof(float)));
        compute_potential_indices<D><<<NumBlocks(static_cast<long long>(T) * IntPow(kP, D) * N, num_threads),
                                       num_threads>>>(
            thrust::raw_pointer_cast(potentials_.data()),
            thrust::raw_pointer_cast(point_box_idx_.data()),
            thrust::raw_pointer_cast(y_tilde_.data()),
            thrust::raw_pointer_cast(interpolated_.data()),
            N, n_boxes);
    }
    TSNE_MAYBE_SYNC();

    // The forces, and Z
    compute_repulsive_forces_kernel<D><<<NumBlocks(N, rep_threads), rep_threads>>>(
        thrust::raw_pointer_cast(repulsive_forces.data()),
        thrust::raw_pointer_cast(normalization_.data()),
        thrust::raw_pointer_cast(points.data()),
        thrust::raw_pointer_cast(potentials_.data()),
        N);
    TSNE_MAYBE_SYNC();
    const float sum_q = thrust::reduce(normalization_.begin(), normalization_.end(), 0.0f,
                                       thrust::plus<float>());
    return sum_q - N;
}

template class tsnecuda::FftRepulsion<1>;
template class tsnecuda::FftRepulsion<2>;
template class tsnecuda::FftRepulsion<3>;
