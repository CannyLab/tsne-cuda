/**
 * @brief Utility/Error Checking code.
 *
 * @file cuda_utils.cu
 * @date 2018-04-04
 * Copyright (C) 2012-2017 Orange Owl Solutions.
 */

 /*
 CUDA Utilities - Utilities for high performance CPUs/C/C++ and GPUs/CUDA computing library.

    Copyright (C) 2012-2017 Orange Owl Solutions.


    CUDA Utilities is free software: you can redistribute it and/or modify
    it under the terms of the Lesser GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    CUDA Utilities is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    Lesser GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with Bluebird Library.  If not, see <http://www.gnu.org/licenses/>.


    For any request, question or bug reporting please visit http://www.orangeowlsolutions.com/
    or send an e-mail to: info@orangeowlsolutions.com
*/


#ifndef CUDA_UTILITIES_CUH
#define CUDA_UTILITIES_CUH

#include <cstdlib>
#include <map>
#include <thrust/execution_policy.h>
#include <stdexcept>
#include <string>
#include "common.h"

namespace tsnecuda
{
    // Thrown for CUDA and library errors and for invalid options.
    // pymodule_tsne passes the message to Python, which raises RuntimeError,
    // instead of the process exiting.
    class Error : public std::runtime_error
    {
    public:
        explicit Error(const std::string &message) : std::runtime_error(message) {}
    };
} // namespace tsnecuda

__host__ __device__ int iDivUp(int, int);
// These throw tsnecuda::Error when the status is not success. They are C++
// functions, not extern "C", because MSVC assumes extern "C" functions never
// throw.
void CublasSafeCall(cublasStatus_t);
void CufftSafeCall(cufftResult err);
void GpuErrorCheck(cudaError_t ans);

// Kernel-synchronization mode. By default the per-iteration kernels run
// asynchronously - kernels issued on the default stream are already correctly
// ordered, so the previous per-kernel cudaDeviceSynchronize() calls were pure
// host<->device latency (removing them is a ~2.5x speedup on the A100). Set the
// environment variable TSNE_SYNC_KERNELS=1 (or compile with -DTSNE_FORCE_SYNC)
// to synchronize after every kernel again: useful for debugging illegal memory
// accesses and for getting accurate per-phase timers out of fit_tsne.
inline bool KernelSyncEnabled()
{
#ifdef TSNE_FORCE_SYNC
    return true;
#else
    static const bool enabled = []() {
        const char *v = std::getenv("TSNE_SYNC_KERNELS");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return enabled;
#endif
}

// Shuffle down within groups of width lanes (a power of 2 up to 32), for
// both CUDA and HIP. All lanes of the warp must take part.
#if defined(__HIP_PLATFORM_AMD__)
#define TSNE_SHFL_DOWN(value, delta, width) __shfl_down((value), (delta), (width))
#else
#define TSNE_SHFL_DOWN(value, delta, width) __shfl_down_sync(0xffffffffu, (value), (delta), (width))
#endif

namespace tsnecuda
{
namespace util
{

// Thrust's temporary memory (for sorts and scans) from a cache instead of
// cudaMalloc and cudaFree, which waits for the GPU: with this and
// TSNE_THRUST_ASYNC, Thrust calls queue behind each other instead of
// stopping the host at every step. Blocks are kept until the cache goes.
class ThrustCachingAllocator
{
public:
    typedef char value_type;

    ThrustCachingAllocator() = default;
    ThrustCachingAllocator(const ThrustCachingAllocator &) = delete;
    ThrustCachingAllocator &operator=(const ThrustCachingAllocator &) = delete;
    ~ThrustCachingAllocator()
    {
        for (auto &block : free_)
            cudaFree(block.second);
        for (auto &block : allocated_)
            cudaFree(block.first);
    }

    char *allocate(std::ptrdiff_t size)
    {
        auto found = free_.lower_bound(size);
        char *block;
        if (found != free_.end())
        {
            size = found->first;
            block = found->second;
            free_.erase(found);
        }
        else
        {
            void *memory = nullptr;
            GpuErrorCheck(cudaMalloc(&memory, size));
            block = static_cast<char *>(memory);
        }
        allocated_[block] = size;
        return block;
    }

    void deallocate(char *block, size_t)
    {
        auto found = allocated_.find(block);
        free_.emplace(found->second, block);
        allocated_.erase(found);
    }

private:
    std::multimap<std::ptrdiff_t, char *> free_;
    std::map<char *, std::ptrdiff_t> allocated_;
};

} // namespace util
} // namespace tsnecuda

// An execution policy for Thrust calls that don't return a value to the host:
// no synchronization after the call, and temporary memory from alloc.
#if defined(__HIP_PLATFORM_AMD__)
#define TSNE_THRUST_ASYNC(alloc) thrust::hip::par(alloc)
#else
#define TSNE_THRUST_ASYNC(alloc) thrust::cuda::par_nosync(alloc)
#endif

#define TSNE_MAYBE_SYNC()                            \
    do {                                            \
        if (KernelSyncEnabled())                    \
            GpuErrorCheck(cudaDeviceSynchronize()); \
    } while (0)

#endif
