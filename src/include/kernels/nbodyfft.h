#ifndef NBODYFFT_H
#define NBODYFFT_H

#include <cufft.h>
#include <map>
#include <thrust/complex.h>
#include "common.h"
#include "options.h"
#include "util/cuda_utils.h"
#include "util/matrix_broadcast_utils.h"

namespace tsnecuda
{

// How FftRepulsion sizes its grid of boxes.
struct FftGridOptions
{
    // Box width in embedding units. Each step uses enough boxes per
    // dimension to cover the embedding, from a ladder of sizes about 15%
    // apart that cuFFT is fast at. With 0, every step uses fixed_boxes boxes
    // per dimension, as wide as the embedding needs (4.2's grid).
    float box_width = 0.0f;
    int fixed_boxes = 130;
    // Bounds on the number of boxes per dimension (0: none). Past
    // max_boxes the boxes get wider instead.
    int min_boxes = 0;
    int max_boxes = 0;
};

// The repulsive forces of t-SNE in D = 1, 2 or 3 dimensions by FFT-accelerated
// interpolation (Linderman et al., Nature Methods 2019). The points are
// spread to the 3 interpolation nodes per dimension of their boxes, the grid
// is convolved by FFT with the kernels of Z and of the force, and the results
// are interpolated back to the points (see nbodyfft.cu). One set of kernels
// covers every D. There are no atomics, so the result is the same on every
// run.
template <int D>
class FftRepulsion
{
public:
    static constexpr int kInterpolationPoints = 3;
    // The convolutions: Z's, then each component of the force.
    static constexpr int kOutputs = D + 1;

    FftRepulsion(int num_points, const FftGridOptions &grid);
    ~FftRepulsion();
    FftRepulsion(const FftRepulsion &) = delete;
    FftRepulsion &operator=(const FftRepulsion &) = delete;

    // Writes the unnormalized repulsive forces sum_j q_ij^2 (y_i - y_j) of
    // the points (D x num_points: all of the first coordinates, then all of
    // the second, ...), and Z = sum over i != j of q_ij, where
    // q_ij = 1 / (1 + |y_i - y_j|^2), to z on the GPU. It waits for the GPU
    // once, to size the grid.
    void Compute(GpuOptions &gpu_opt, thrust::device_vector<float> &points,
                 thrust::device_vector<float> &repulsive_forces, float *z);

    // Boxes per dimension in the last Compute.
    int boxes_per_dim() const { return n_boxes_; }

    // GPU memory the grid takes with n_boxes boxes per dimension, including
    // an estimate of cuFFT's work area.
    static size_t GridBytes(int n_boxes, int num_points);

    // The largest number of boxes per dimension whose grid fits in bytes.
    static int MaxBoxesFor(size_t bytes, int num_points);

    // t-SNE's grid for D dimensions, chosen for speed (see kDefaultBoxWidth in
    // nbodyfft.cu), with at most what fits in half of the free GPU memory.
    // For tuning, the environment variables TSNE_FFT_BOX_WIDTH and
    // TSNE_FFT_MAX_BOXES override the box width and the limit on boxes per
    // dimension; a width of 0 gives a fixed 130 boxes per dimension.
    static FftGridOptions DefaultGrid(int num_points);

private:
    struct Plans
    {
        cufftHandle kernel, dft, idft;
        long long last_used;
    };
    struct GridChoice
    {
        int n_boxes;
        float box_width;
    };
    GridChoice ChooseGrid(float extent) const;
    void Resize(int n_boxes);
    Plans &PlansFor(int n_boxes);

    int num_points_;
    FftGridOptions grid_;
    int n_boxes_ = 0;
    long long steps_ = 0;
    std::map<int, Plans> plans_;
    tsnecuda::util::ThrustCachingAllocator allocator_;
    thrust::device_vector<float> sum_partials_;
    // The grid size and node spacing the kernels' transforms are for
    int kernel_boxes_ = 0;
    float kernel_h_ = 0.0f;

    // Per point
    thrust::device_vector<float> normalization_;  // N: each point's sum of q_ij
    thrust::device_vector<int> point_box_idx_;    // N
    thrust::device_vector<float> in_box_;         // D x N, position in the box in [0, 1]
    thrust::device_vector<float> interpolated_;   // D x 3 x N Lagrange weights
    // The points sorted by box, where each box starts, and its chunks
    thrust::device_vector<int> box_keys_;
    thrust::device_vector<int> points_by_box_;
    thrust::device_vector<int> box_start_;
    thrust::device_vector<int> box_chunks_;
    thrust::device_vector<int> chunk_start_;
    thrust::device_vector<int> chunk_box_;
    thrust::device_vector<int> chunk_begin_;
    thrust::device_vector<float> chunk_sums_;
    // Per grid size
    thrust::device_vector<float> w_coefficients_; // nodes: the density
    thrust::device_vector<float> y_tilde_;        // nodes x kOutputs: the convolutions
    thrust::device_vector<float> fft_input_;
    thrust::device_vector<float> fft_output_;     // kOutputs FFT arrays
    thrust::device_vector<thrust::complex<float>> fft_density_;
    thrust::device_vector<thrust::complex<float>> fft_kernels_;
    thrust::device_vector<thrust::complex<float>> fft_products_;
    // Lagrange interpolation nodes in [0, 1] and their denominators
    thrust::device_vector<float> y_tilde_spacings_;
    thrust::device_vector<float> denominator_;
};

} // namespace tsnecuda

#endif
