#include "include/kernels/nbodyfft.h"
#include <thrust/binary_search.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

__global__ void copy_to_fft_input(volatile float *__restrict__ fft_input,
                                  const float *w_coefficients_device,
                                  const int n_fft_coeffs,
                                  const int n_fft_coeffs_half,
                                  const int n_terms)
{
    register int i, j;
    register int TID = threadIdx.x + blockIdx.x * blockDim.x;
    if (TID >= n_terms * n_fft_coeffs_half * n_fft_coeffs_half)
        return;

    register int current_term = TID / (n_fft_coeffs_half * n_fft_coeffs_half);
    register int current_loc = TID % (n_fft_coeffs_half * n_fft_coeffs_half);

    i = current_loc / n_fft_coeffs_half;
    j = current_loc % n_fft_coeffs_half;

    fft_input[current_term * (n_fft_coeffs * n_fft_coeffs) + i * n_fft_coeffs + j] = w_coefficients_device[current_term + current_loc * n_terms];
}

__global__ void copy_from_fft_output(volatile float *__restrict__ y_tilde_values,
                                     const float *fft_output,
                                     const int n_fft_coeffs,
                                     const int n_fft_coeffs_half,
                                     const int n_terms)
{
    register int i, j;
    register int TID = threadIdx.x + blockIdx.x * blockDim.x;
    if (TID >= n_terms * n_fft_coeffs_half * n_fft_coeffs_half)
        return;

    register int current_term = TID / (n_fft_coeffs_half * n_fft_coeffs_half);
    register int current_loc = TID % (n_fft_coeffs_half * n_fft_coeffs_half);

    i = current_loc / n_fft_coeffs_half + n_fft_coeffs_half;
    j = current_loc % n_fft_coeffs_half + n_fft_coeffs_half;

    y_tilde_values[current_term + n_terms * current_loc] = fft_output[current_term * (n_fft_coeffs * n_fft_coeffs) + i * n_fft_coeffs + j] / (float)(n_fft_coeffs * n_fft_coeffs);
}

__global__ void compute_point_box_idx(volatile int *__restrict__ point_box_idx,
                                      volatile float *__restrict__ x_in_box,
                                      volatile float *__restrict__ y_in_box,
                                      const float *const xs,
                                      const float *const ys,
                                      const float *const box_lower_bounds,
                                      const float coord_min,
                                      const float box_width,
                                      const int n_boxes,
                                      const int n_total_boxes,
                                      const int N)
{
    register int TID = threadIdx.x + blockIdx.x * blockDim.x;
    if (TID >= N)
        return;

    register int x_idx = (int)((xs[TID] - coord_min) / box_width);
    register int y_idx = (int)((ys[TID] - coord_min) / box_width);

    x_idx = max(0, x_idx);
    x_idx = min(n_boxes - 1, x_idx);

    y_idx = max(0, y_idx);
    y_idx = min(n_boxes - 1, y_idx);

    register int box_idx = y_idx * n_boxes + x_idx;
    point_box_idx[TID] = box_idx;

    x_in_box[TID] = (xs[TID] - box_lower_bounds[box_idx]) / box_width;
    y_in_box[TID] = (ys[TID] - box_lower_bounds[n_total_boxes + box_idx]) / box_width;
}

__global__ void interpolate_device(
    volatile float *__restrict__ interpolated_values,
    const float *const y_in_box,
    const float *const y_tilde_spacings,
    const float *const denominator,
    const int n_interpolation_points,
    const int N)
{
    register int TID, i, j, k;
    register float value, ybox_i;

    TID = threadIdx.x + blockIdx.x * blockDim.x;
    if (TID >= N * n_interpolation_points)
        return;

    i = TID % N;
    j = TID / N;

    value = 1;
    ybox_i = y_in_box[i];

    for (k = 0; k < n_interpolation_points; k++)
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
__global__ void compute_interpolated_indices(
    float *__restrict__ w_coefficients_device,
    const int *const point_box_indices,
    const float *const chargesQij,
    const float *const x_interpolated_values,
    const float *const y_interpolated_values,
    const int N,
    const int n_interpolation_points,
    const int n_boxes,
    const int n_terms)
{
    register int TID, current_term, i, interp_i, interp_j, box_idx, box_i, box_j, idx;
    TID = threadIdx.x + blockIdx.x * blockDim.x;
    if (TID >= n_terms * n_interpolation_points * n_interpolation_points * N)
        return;

    current_term = TID % n_terms;
    i = (TID / n_terms) % N;
    interp_j = ((TID / n_terms) / N) % n_interpolation_points;
    interp_i = ((TID / n_terms) / N) / n_interpolation_points;

    box_idx = point_box_indices[i];
    box_i = box_idx % n_boxes;
    box_j = box_idx / n_boxes;

    idx = (box_i * n_interpolation_points + interp_i) * (n_boxes * n_interpolation_points) +
          (box_j * n_interpolation_points) + interp_j;
    atomicAdd(
        w_coefficients_device + idx * n_terms + current_term,
        x_interpolated_values[i + interp_i * N] * y_interpolated_values[i + interp_j * N] * chargesQij[i * n_terms + current_term]);
}

__global__ void compute_potential_indices(
    float *__restrict__ potentialsQij,
    const int *const point_box_indices,
    const float *const y_tilde_values,
    const float *const x_interpolated_values,
    const float *const y_interpolated_values,
    const int N,
    const int n_interpolation_points,
    const int n_boxes,
    const int n_terms)
{
    register int TID, current_term, i, interp_i, interp_j, box_idx, box_i, box_j, idx;
    TID = threadIdx.x + blockIdx.x * blockDim.x;
    if (TID >= n_terms * n_interpolation_points * n_interpolation_points * N)
        return;

    current_term = TID % n_terms;
    i = (TID / n_terms) % N;
    interp_j = ((TID / n_terms) / N) % n_interpolation_points;
    interp_i = ((TID / n_terms) / N) / n_interpolation_points;

    box_idx = point_box_indices[i];
    box_i = box_idx % n_boxes;
    box_j = box_idx / n_boxes;

    idx = (box_i * n_interpolation_points + interp_i) * (n_boxes * n_interpolation_points) +
          (box_j * n_interpolation_points) + interp_j;
    atomicAdd(
        potentialsQij + i * n_terms + current_term,
        x_interpolated_values[i + interp_i * N] * y_interpolated_values[i + interp_j * N] * y_tilde_values[idx * n_terms + current_term]);
}

// The strict kernels give the same result on every run (#129). For the w
// coefficients, NbodyFFT2D sorts the points by box with a stable sort, and one
// block per box adds up its points in that order and combines the per-thread
// sums in a fixed tree.
constexpr int kBoxBlockSize = 64;

template <int P, int T> // P interpolation points per dimension, T terms
__global__ void compute_w_coefficients(
    float *__restrict__ w_coefficients_device,
    const int *__restrict__ points_by_box,
    const int *__restrict__ box_start,
    const float *__restrict__ chargesQij,
    const float *__restrict__ x_interpolated_values,
    const float *__restrict__ y_interpolated_values,
    const int N,
    const int n_boxes)
{
    constexpr int V = P * P * T; // values per box
    static_assert(V <= kBoxBlockSize, "one thread writes each value of the box");
    __shared__ float partial[V][kBoxBlockSize];

    const int box = blockIdx.x;
    const int end = box_start[box + 1];

    float acc[V];
    for (int v = 0; v < V; v++)
        acc[v] = 0.0f;
    for (int s = box_start[box] + threadIdx.x; s < end; s += kBoxBlockSize)
    {
        const int i = points_by_box[s];
        float charges[T];
        for (int t = 0; t < T; t++)
            charges[t] = chargesQij[i * T + t];
        for (int a = 0; a < P; a++)
        {
            const float x_value = x_interpolated_values[i + a * N];
            for (int b = 0; b < P; b++)
            {
                const float xy_value = x_value * y_interpolated_values[i + b * N];
                for (int t = 0; t < T; t++)
                    acc[(a * P + b) * T + t] += xy_value * charges[t];
            }
        }
    }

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
        const int a = v / (P * T);
        const int b = (v / T) % P;
        const int t = v % T;
        const int box_i = box % n_boxes;
        const int box_j = box / n_boxes;
        const int idx = (box_i * P + a) * (n_boxes * P) + (box_j * P) + b;
        w_coefficients_device[idx * T + t] = partial[v][0];
    }
}

// Strict: each point's potentials are sums over the interpolation nodes of its
// box, and one thread computes each sum.
template <int P, int T>
__global__ void compute_potentials(
    float *__restrict__ potentialsQij,
    const int *__restrict__ point_box_indices,
    const float *__restrict__ y_tilde_values,
    const float *__restrict__ x_interpolated_values,
    const float *__restrict__ y_interpolated_values,
    const int N,
    const int n_boxes)
{
    const int TID = threadIdx.x + blockIdx.x * blockDim.x;
    if (TID >= N * T)
        return;

    const int t = TID % T;
    const int i = TID / T;
    const int box_idx = point_box_indices[i];
    const int box_i = box_idx % n_boxes;
    const int box_j = box_idx / n_boxes;

    float sum = 0.0f;
    for (int a = 0; a < P; a++)
    {
        const float x_value = x_interpolated_values[i + a * N];
        for (int b = 0; b < P; b++)
        {
            const int idx = (box_i * P + a) * (n_boxes * P) + (box_j * P) + b;
            sum += x_value * y_interpolated_values[i + b * N] * y_tilde_values[idx * T + t];
        }
    }
    potentialsQij[i * T + t] = sum;
}

__host__ __device__ float squared_cauchy_2d(float x1, float x2, float y1, float y2)
{
    return pow(1.0 + pow(x1 - y1, 2) + pow(x2 - y2, 2), -2);
}

__global__ void compute_kernel_tilde(
    volatile float *__restrict__ kernel_tilde,
    const float x_min,
    const float y_min,
    const float h,
    const int n_interpolation_points_1d,
    const int n_fft_coeffs)
{
    register int TID, i, j;
    register float tmp;
    TID = threadIdx.x + blockIdx.x * blockDim.x;
    if (TID >= n_interpolation_points_1d * n_interpolation_points_1d)
        return;

    i = TID / n_interpolation_points_1d;
    j = TID % n_interpolation_points_1d;

    // TODO: Possibly issuing a memory pre-fetch here could help the code.
    tmp = squared_cauchy_2d(y_min + h / 2, x_min + h / 2, y_min + h / 2 + i * h, x_min + h / 2 + j * h);
    kernel_tilde[(n_interpolation_points_1d + i) * n_fft_coeffs + (n_interpolation_points_1d + j)] = tmp;
    kernel_tilde[(n_interpolation_points_1d - i) * n_fft_coeffs + (n_interpolation_points_1d + j)] = tmp;
    kernel_tilde[(n_interpolation_points_1d + i) * n_fft_coeffs + (n_interpolation_points_1d - j)] = tmp;
    kernel_tilde[(n_interpolation_points_1d - i) * n_fft_coeffs + (n_interpolation_points_1d - j)] = tmp;
}

__global__ void compute_upper_and_lower_bounds(
    volatile float *__restrict__ box_upper_bounds,
    volatile float *__restrict__ box_lower_bounds,
    const float box_width,
    const float x_min,
    const float y_min,
    const int n_boxes,
    const int n_total_boxes)
{
    register int TID, i, j;
    TID = threadIdx.x + blockIdx.x * blockDim.x;
    if (TID >= n_boxes * n_boxes)
        return;

    i = TID / n_boxes;
    j = TID % n_boxes;

    box_lower_bounds[i * n_boxes + j] = j * box_width + x_min;
    box_upper_bounds[i * n_boxes + j] = (j + 1) * box_width + x_min;

    box_lower_bounds[n_total_boxes + i * n_boxes + j] = i * box_width + y_min;
    box_upper_bounds[n_total_boxes + i * n_boxes + j] = (i + 1) * box_width + y_min;
}

__global__ void copy_to_w_coefficients(
    volatile float *__restrict__ w_coefficients_device,
    const int *const output_indices,
    const float *const output_values,
    const int num_elements)
{
    register int TID = threadIdx.x + blockIdx.x * blockDim.x;
    if (TID >= num_elements)
        return;

    w_coefficients_device[output_indices[TID]] = output_values[TID];
}

void tsnecuda::PrecomputeFFT2D(
    cufftHandle &plan_kernel_tilde,
    float x_max,
    float x_min,
    float y_max,
    float y_min,
    int n_boxes,
    int n_interpolation_points,
    thrust::device_vector<float> &box_lower_bounds_device,
    thrust::device_vector<float> &box_upper_bounds_device,
    thrust::device_vector<float> &kernel_tilde_device,
    thrust::device_vector<thrust::complex<float>> &fft_kernel_tilde_device)
{
    const int num_threads = 32;
    int num_blocks = (n_boxes * n_boxes + num_threads - 1) / num_threads;
    /*
     * Set up the boxes
     */
    int n_total_boxes = n_boxes * n_boxes;
    float box_width = (x_max - x_min) / (float)n_boxes;

    // Left and right bounds of each box, first the lower bounds in the x direction, then in the y direction
    compute_upper_and_lower_bounds<<<num_blocks, num_threads>>>(
        thrust::raw_pointer_cast(box_upper_bounds_device.data()),
        thrust::raw_pointer_cast(box_lower_bounds_device.data()),
        box_width, x_min, y_min, n_boxes, n_total_boxes);
    TSNE_MAYBE_SYNC();

    // Coordinates of all the equispaced interpolation points
    int n_interpolation_points_1d = n_interpolation_points * n_boxes;
    int n_fft_coeffs = 2 * n_interpolation_points_1d;

    float h = box_width / (float)n_interpolation_points;

    /*
     * Evaluate the kernel at the interpolation nodes and form the embedded generating kernel vector for a circulant
     * matrix
     */
    // thrust::device_vector<float> kernel_tilde_device(n_fft_coeffs * n_fft_coeffs);
    num_blocks = (n_interpolation_points_1d * n_interpolation_points_1d + num_threads - 1) / num_threads;
    compute_kernel_tilde<<<num_blocks, num_threads>>>(
        thrust::raw_pointer_cast(kernel_tilde_device.data()),
        x_min, y_min, h, n_interpolation_points_1d, n_fft_coeffs);
    TSNE_MAYBE_SYNC();

    // Precompute the FFT of the kernel generating matrix

    cufftExecR2C(plan_kernel_tilde,
                 reinterpret_cast<cufftReal *>(thrust::raw_pointer_cast(kernel_tilde_device.data())),
                 reinterpret_cast<cufftComplex *>(thrust::raw_pointer_cast(fft_kernel_tilde_device.data())));
}

void tsnecuda::NbodyFFT2D(
    tsnecuda::GpuOptions &gpu_opt,
    cufftHandle &plan_dft,
    cufftHandle &plan_idft,
    int N,
    int n_terms,
    int n_boxes,
    int n_interpolation_points,
    thrust::device_vector<thrust::complex<float>> &fft_kernel_tilde_device,
    int n_total_boxes,
    int total_interpolation_points,
    float coord_min,
    float box_width,
    int n_fft_coeffs_half,
    int n_fft_coeffs,
    thrust::device_vector<float> &fft_input,
    thrust::device_vector<thrust::complex<float>> &fft_w_coefficients,
    thrust::device_vector<float> &fft_output,
    thrust::device_vector<int> &point_box_idx_device,
    thrust::device_vector<float> &x_in_box_device,
    thrust::device_vector<float> &y_in_box_device,
    thrust::device_vector<float> &points_device,
    thrust::device_vector<float> &box_lower_bounds_device,
    thrust::device_vector<float> &y_tilde_spacings_device,
    thrust::device_vector<float> &denominator_device,
    thrust::device_vector<float> &y_tilde_values,
    thrust::device_vector<int> &box_keys_device,
    thrust::device_vector<int> &points_by_box_device,
    thrust::device_vector<int> &box_start_device,
    thrust::device_vector<float> &w_coefficients_device,
    thrust::device_vector<float> &chargesQij_device,
    thrust::device_vector<float> &x_interpolated_values_device,
    thrust::device_vector<float> &y_interpolated_values_device,
    thrust::device_vector<float> &potentialsQij_device,
    const bool strict)
{
    // The strict kernels are written for the values fit_tsne.cu uses.
    if (strict && (n_interpolation_points != 3 || n_terms != 4))
    {
        std::cerr << "E: NbodyFFT2D needs 3 interpolation points and 4 terms" << std::endl;
        exit(1);
    }
    const int num_threads = gpu_opt.fft_kernel_threads;
    int num_blocks = (N + num_threads - 1) / num_threads;

    // Compute box indices and the relative position of each point in its box in the interval [0, 1]
    compute_point_box_idx<<<num_blocks, num_threads>>>(
        thrust::raw_pointer_cast(point_box_idx_device.data()),
        thrust::raw_pointer_cast(x_in_box_device.data()),
        thrust::raw_pointer_cast(y_in_box_device.data()),
        thrust::raw_pointer_cast(points_device.data()),
        thrust::raw_pointer_cast(points_device.data() + N),
        thrust::raw_pointer_cast(box_lower_bounds_device.data()),
        coord_min,
        box_width,
        n_boxes,
        n_total_boxes,
        N);
    TSNE_MAYBE_SYNC();


    /*
     * Step 1: Interpolate kernel using Lagrange polynomials and compute the w coefficients
     */
    // TODO: We can stream-parallelize these two interpolation functions
    // Compute the interpolated values at each real point with each Lagrange polynomial in the `x` direction
    num_blocks = (N * n_interpolation_points + num_threads - 1) / num_threads;
    interpolate_device<<<num_blocks, num_threads>>>(
        thrust::raw_pointer_cast(x_interpolated_values_device.data()),
        thrust::raw_pointer_cast(x_in_box_device.data()),
        thrust::raw_pointer_cast(y_tilde_spacings_device.data()),
        thrust::raw_pointer_cast(denominator_device.data()),
        n_interpolation_points,
        N);
    TSNE_MAYBE_SYNC();

    // Compute the interpolated values at each real point with each Lagrange polynomial in the `y` direction
    interpolate_device<<<num_blocks, num_threads>>>(
        thrust::raw_pointer_cast(y_interpolated_values_device.data()),
        thrust::raw_pointer_cast(y_in_box_device.data()),
        thrust::raw_pointer_cast(y_tilde_spacings_device.data()),
        thrust::raw_pointer_cast(denominator_device.data()),
        n_interpolation_points,
        N);
    TSNE_MAYBE_SYNC();

    if (strict)
    {
        // Sort the points by box. A stable sort keeps the points of each box
        // in index order, so compute_w_coefficients always adds them in the
        // same order. box_start_device[b] is where box b's points start.
        thrust::copy(point_box_idx_device.begin(), point_box_idx_device.end(), box_keys_device.begin());
        thrust::sequence(points_by_box_device.begin(), points_by_box_device.end());
        thrust::stable_sort_by_key(box_keys_device.begin(), box_keys_device.end(), points_by_box_device.begin());
        thrust::lower_bound(box_keys_device.begin(), box_keys_device.end(),
                            thrust::counting_iterator<int>(0),
                            thrust::counting_iterator<int>(n_total_boxes + 1),
                            box_start_device.begin());

        // Every box writes all of its coefficients, so w_coefficients_device
        // needs no zeroing.
        compute_w_coefficients<3, 4><<<n_total_boxes, kBoxBlockSize>>>(
            thrust::raw_pointer_cast(w_coefficients_device.data()),
            thrust::raw_pointer_cast(points_by_box_device.data()),
            thrust::raw_pointer_cast(box_start_device.data()),
            thrust::raw_pointer_cast(chargesQij_device.data()),
            thrust::raw_pointer_cast(x_interpolated_values_device.data()),
            thrust::raw_pointer_cast(y_interpolated_values_device.data()),
            N,
            n_boxes);
    }
    else
    {
        // cudaMemsetAsync rather than thrust::fill, which would synchronize.
        cudaMemsetAsync(thrust::raw_pointer_cast(w_coefficients_device.data()), 0,
                        w_coefficients_device.size() * sizeof(float));
        num_blocks = (n_terms * n_interpolation_points * n_interpolation_points * N + num_threads - 1) / num_threads;
        compute_interpolated_indices<<<num_blocks, num_threads>>>(
            thrust::raw_pointer_cast(w_coefficients_device.data()),
            thrust::raw_pointer_cast(point_box_idx_device.data()),
            thrust::raw_pointer_cast(chargesQij_device.data()),
            thrust::raw_pointer_cast(x_interpolated_values_device.data()),
            thrust::raw_pointer_cast(y_interpolated_values_device.data()),
            N,
            n_interpolation_points,
            n_boxes,
            n_terms);
    }
    TSNE_MAYBE_SYNC();

    /*
     * Step 2: Compute the values v_{m, n} at the equispaced nodes, multiply the kernel matrix with the coefficients w
     */

    num_blocks = ((n_terms * n_fft_coeffs_half * n_fft_coeffs_half) + num_threads - 1) / num_threads;
    copy_to_fft_input<<<num_blocks, num_threads>>>(
        thrust::raw_pointer_cast(fft_input.data()),
        thrust::raw_pointer_cast(w_coefficients_device.data()),
        n_fft_coeffs,
        n_fft_coeffs_half,
        n_terms);
    TSNE_MAYBE_SYNC();
    // Compute fft values at interpolated nodes
    cufftExecR2C(plan_dft,
                 reinterpret_cast<cufftReal *>(thrust::raw_pointer_cast(fft_input.data())),
                 reinterpret_cast<cufftComplex *>(thrust::raw_pointer_cast(fft_w_coefficients.data())));

    // Take the broadcasted Hadamard product of a complex matrix and a complex vector
    // TODO: Check timing on this kernel
    tsnecuda::util::BroadcastMatrixVector(
        fft_w_coefficients, fft_kernel_tilde_device, n_fft_coeffs * (n_fft_coeffs / 2 + 1), n_terms,
        thrust::multiplies<thrust::complex<float>>(), 0, thrust::complex<float>(1.0));

    // Invert the computed values at the interpolated nodes
    cufftExecC2R(plan_idft,
                 reinterpret_cast<cufftComplex *>(thrust::raw_pointer_cast(fft_w_coefficients.data())),
                 reinterpret_cast<cufftReal *>(thrust::raw_pointer_cast(fft_output.data())));
    copy_from_fft_output<<<num_blocks, num_threads>>>(
        thrust::raw_pointer_cast(y_tilde_values.data()),
        thrust::raw_pointer_cast(fft_output.data()),
        n_fft_coeffs,
        n_fft_coeffs_half,
        n_terms);
    TSNE_MAYBE_SYNC();

    /*
     * Step 3: Compute the potentials \tilde{\phi}
     */
    if (strict)
    {
        // Every point's potentials are written, so potentialsQij_device needs
        // no zeroing.
        num_blocks = (n_terms * N + num_threads - 1) / num_threads;
        compute_potentials<3, 4><<<num_blocks, num_threads>>>(
            thrust::raw_pointer_cast(potentialsQij_device.data()),
            thrust::raw_pointer_cast(point_box_idx_device.data()),
            thrust::raw_pointer_cast(y_tilde_values.data()),
            thrust::raw_pointer_cast(x_interpolated_values_device.data()),
            thrust::raw_pointer_cast(y_interpolated_values_device.data()),
            N,
            n_boxes);
    }
    else
    {
        cudaMemsetAsync(thrust::raw_pointer_cast(potentialsQij_device.data()), 0,
                        potentialsQij_device.size() * sizeof(float));
        num_blocks = (n_terms * n_interpolation_points * n_interpolation_points * N + num_threads - 1) / num_threads;
        compute_potential_indices<<<num_blocks, num_threads>>>(
            thrust::raw_pointer_cast(potentialsQij_device.data()),
            thrust::raw_pointer_cast(point_box_idx_device.data()),
            thrust::raw_pointer_cast(y_tilde_values.data()),
            thrust::raw_pointer_cast(x_interpolated_values_device.data()),
            thrust::raw_pointer_cast(y_interpolated_values_device.data()),
            N,
            n_interpolation_points,
            n_boxes,
            n_terms);
    }
    TSNE_MAYBE_SYNC();
}
