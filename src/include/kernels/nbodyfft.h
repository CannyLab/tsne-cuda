#ifndef NBODYFFT_H
#define NBODYFFT_H

#include <complex>
#include <cufft.h>
#include <thrust/complex.h>
#include "common.h"
#include "options.h"
#include "util/cuda_utils.h"
#include "util/matrix_broadcast_utils.h"

namespace tsnecuda
{

void PrecomputeFFT2D(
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
    thrust::device_vector<thrust::complex<float>> &fft_kernel_tilde_device);

void NbodyFFT2D(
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
    // Used only when strict is set; they can be empty otherwise.
    thrust::device_vector<int> &box_keys_device,
    thrust::device_vector<int> &points_by_box_device,
    thrust::device_vector<int> &box_start_device,
    thrust::device_vector<float> &w_coefficients_device,
    thrust::device_vector<float> &chargesQij_device,
    thrust::device_vector<float> &x_interpolated_values_device,
    thrust::device_vector<float> &y_interpolated_values_device,
    thrust::device_vector<float> &potentialsQij_device,
    // Accumulate in a fixed order, so the result is the same on every run.
    const bool strict);

} // namespace tsnecuda

#endif
