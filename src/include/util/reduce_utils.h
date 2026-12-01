/**
 * @brief Utilities for reduction across a matrix on an axis
 * 
 * @file reduce_utils.h
 * @author David Chan
 * @date 2018-04-04
 * Copyright (c) 2018, Regents of the University of California
 */

#ifndef SRC_INCLUDE_UTIL_REDUCE_UTILS_H_
#define SRC_INCLUDE_UTIL_REDUCE_UTILS_H_

#include "include/common.h"
#include "include/util/cuda_utils.h"

namespace tsnecuda {
namespace util {

// Writes the sum of n floats to result, on the GPU, without returning to the
// host, and in a fixed order, so the same on every run. partials is a
// workspace.
void SumOnDevice(const float *values, const int n, float *result,
                 thrust::device_vector<float> &partials);


/**
* @brief Reduce a matrix by summing then multiplying by alpha along the reduction axis
* 
* @param handle CUBLAS handle
* @param d_matrix The NxM matrix to reduce
* @param N The number of rows in the matrix
* @param M The number of columns in the matrix
* @param alpha The alpha to multiply by
* @param axis The axis to reduce on (0 = rows, 1 = cols)
* @return thrust::device_vector<float> The reduced vector 
*/
thrust::device_vector<float> ReduceAlpha(cublasHandle_t &handle,
                            const thrust::device_vector<float> &d_matrix,
                            const int N,
                            const int M,
                            float alpha,
                            const int axis);

/**
* @brief Reduce a matrix by computing the mean of the reduction axis
* 
* @param handle CUBLAS handle
* @param d_matrix The NxM matrix to reduce
* @param N The number of rows in the matrix
* @param M The number of columns in the matrix
* @param axis The axis to reduce on (0 = rows, 1 = cols)
* @return thrust::device_vector<float> The reduced vector 
*/
thrust::device_vector<float> ReduceMean(cublasHandle_t &handle,
                                const thrust::device_vector<float> &d_matrix,
                                const int N,
                                const int M,
                                const int axis);

/**
* @brief Reduce a matrix by computing the sum of the reduction axis
* 
* @param handle CUBLAS handle
* @param d_matrix The NxM matrix to reduce
* @param N The number of rows in the matrix
* @param M The number of columns in the matrix
* @param axis The axis to reduce on (0 = rows, 1 = cols)
* @return thrust::device_vector<float> The reduced vector 
*/
thrust::device_vector<float> ReduceSum(cublasHandle_t &handle,
                                const thrust::device_vector<float> &d_matrix,
                                const int N,
                                const int M,
                                const int axis);

}  // namespace util
}  // namespace tsnecuda

#endif  // SRC_INCLUDE_UTIL_REDUCE_UTILS_H_
