/*
    t-SNE into 1, 2 or 3 dimensions, with FIt-SNE's FFT-accelerated
    interpolation for the repulsive forces.
*/

#include "include/fit_tsne.h"
#include <chrono>
#include <cstdlib>
#include <memory>
#include <string>

#define START_IL_TIMER() start = std::chrono::high_resolution_clock::now();
#define END_IL_TIMER(x)                                                             \
    stop = std::chrono::high_resolution_clock::now();                               \
    duration = std::chrono::duration_cast<std::chrono::microseconds>(stop - start); \
    x += duration;                                                                  \
    total_time += duration;
#define PRINT_IL_TIMER(x) std::cout << #x << ": " << ((float)x.count()) / 1000000.0 << "s" << std::endl

namespace
{

// Up to this many points (index: dimensions), summing the repulsion over
// every pair is faster than the FFT approximation on an RTX 4090.
constexpr int kDirectMaxPoints[4] = {0, 25000, 25000, 30000};

// Whether to sum the repulsion over every pair. TSNE_REPULSION=direct or fft
// overrides the choice, for tuning and testing.
bool UseDirectRepulsion(int num_components, int num_points)
{
    if (const char *v = std::getenv("TSNE_REPULSION"))
    {
        if (std::string(v) == "direct")
            return true;
        if (std::string(v) == "fft")
            return false;
    }
    return num_points <= kDirectMaxPoints[num_components];
}

// Relabeling the points (see RunTsneD). new_to_old[n] is the original index
// of point n.
__global__ void RelabelNeighbors(int64_t *__restrict__ new_indices, float *__restrict__ new_distances,
                                 const int64_t *__restrict__ indices, const float *__restrict__ distances,
                                 const int *__restrict__ new_to_old, const int *__restrict__ old_to_new,
                                 const int num_points, const int k)
{
    const long long t = threadIdx.x + static_cast<long long>(blockIdx.x) * blockDim.x;
    if (t >= static_cast<long long>(num_points) * k)
        return;
    const long long source = static_cast<long long>(new_to_old[t / k]) * k + t % k;
    const int64_t neighbor = indices[source];
    new_indices[t] = neighbor < 0 ? neighbor : old_to_new[neighbor];
    new_distances[t] = distances[source];
}

__global__ void InvertPermutation(int *__restrict__ old_to_new, const int *__restrict__ new_to_old, const int n)
{
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n)
        old_to_new[new_to_old[i]] = i;
}

// Embeddings are num_components x num_points. Gather: from the original order
// to the new one; scatter: back.
__global__ void GatherPoints(float *__restrict__ out, const float *__restrict__ in,
                             const int *__restrict__ new_to_old, const int num_points, const long long num_values)
{
    const long long t = threadIdx.x + static_cast<long long>(blockIdx.x) * blockDim.x;
    if (t < num_values)
        out[t] = in[(t / num_points) * num_points + new_to_old[t % num_points]];
}

__global__ void ScatterPoints(float *__restrict__ out, const float *__restrict__ in,
                              const int *__restrict__ new_to_old, const int num_points, const long long num_values)
{
    const long long t = threadIdx.x + static_cast<long long>(blockIdx.x) * blockDim.x;
    if (t < num_values)
        out[(t / num_points) * num_points + new_to_old[t % num_points]] = in[t];
}

// t-SNE into D dimensions. The embedding is D x num_points: all of the first
// coordinates, then all of the second, and so on.
template <int D>
void RunTsneD(tsnecuda::Options &opt, tsnecuda::GpuOptions &gpu_opt)
{
    auto start = std::chrono::high_resolution_clock::now();
    auto stop = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(stop - start);

    auto total_time = duration;
    auto _time_initialization = duration;
    auto _time_knn = duration;
    auto _time_symmetry = duration;
    auto _time_init_low_dim = duration;
    auto _time_init_fft = duration;
    auto _time_repulsion = duration;
    auto _time_other = duration;
    auto _time_attr = duration;
    auto _time_apply_forces = duration;

    // Check the validity of the options file
    if (!opt.validate())
        throw tsnecuda::Error("Invalid options: no points, fewer than 2 snapshots with return_style='snapshots', "
                              "or n_components other than 1, 2 or 3.");

    START_IL_TIMER();

    if (opt.verbosity > 0)
    {
        std::cout << "Initializing cuda handles... " << std::flush;
    }

    // Construct the handles
    // TODO: Move this outside of the timing code, since RAPIDs is cheating by pre-initializing the handle.
    // TODO: Allow for multi-stream on the computation, since we can overlap portions of our computation to be quicker.
    cublasHandle_t dense_handle;
    CublasSafeCall(cublasCreate(&dense_handle));

    // TODO: Pre-allocate device memory, and look for the ability to reuse in our code

    // Set CUDA device properties
    // TODO: Add new GPUs to the gpu_opt, and tune for that.
    const int num_blocks = gpu_opt.sm_count;


    // Setup some return information if we're working on snapshots
    // TODO: Add compile flag to remove snapshotting for timing parity
    // return_data holds num_snapshots embeddings: num_snapshots - 1 taken
    // every snap_interval steps from step 0, then the final one.
    int snap_num = 0;
    int snap_interval = 1;
    if (opt.return_style == tsnecuda::RETURN_STYLE::SNAPSHOT)
    {
        snap_interval = std::max(1, opt.iterations / (opt.num_snapshots - 1));
    }

    // Get constants from options
    const int num_points = opt.num_points;

    // TODO: Warn if the number of neighbors is more than the number of points
    const int num_neighbors = (opt.num_neighbors < num_points) ? opt.num_neighbors : num_points;
    const float *high_dim_points = opt.points;
    const int high_dim = opt.num_dims;
    const float perplexity = opt.perplexity;
    const float perplexity_search_epsilon = opt.perplexity_search_epsilon;
    const float eta = opt.learning_rate;
    float momentum = opt.pre_exaggeration_momentum;
    float attr_exaggeration = opt.early_exaggeration;
    float normalization;

    // Allocate host memory
    // TODO: Pre-determine GPU/CPU memory requirements, since we will know them ahead of time, and can estimate
    // if you're going to run out of GPU memory
    // TODO: Investigate what it takes to use unified memory + Async fetch and execution

    // Set cache configs
    // cudaFuncSetCacheConfig(tsnecuda::IntegrationKernel, cudaFuncCachePreferL1);
    // cudaFuncSetCacheConfig(tsnecuda::ComputePijxQijKernel, cudaFuncCachePreferShared);
    GpuErrorCheck(cudaDeviceSynchronize());

    END_IL_TIMER(_time_initialization);
    START_IL_TIMER();

    if (opt.verbosity > 0)
    {
        std::cout << "done.\nKNN Computation... " << std::flush;
    }
    // Compute approximate K Nearest Neighbors and squared distances
    // TODO: See if we can gain some time here by updating FAISS, and building better indicies
    // TODO: Add suport for arbitrary metrics on GPU (Introduced by recent FAISS computation)
    // TODO: Expose Multi-GPU computation (+ Add streaming memory support for GPU optimization)
    thrust::device_vector<int64_t> knn_indices_long_device;
    thrust::device_vector<float> knn_squared_distances_device;
    std::vector<int> locality_order;
    if (opt.knn_indices != nullptr)
    {
        // Precomputed neighbors and squared distances (#109)
        const long long num_entries = static_cast<long long>(num_points) * num_neighbors;
        knn_indices_long_device.assign(opt.knn_indices, opt.knn_indices + num_entries);
        knn_squared_distances_device.assign(opt.points, opt.points + num_entries);
    }
    else
    {
        tsnecuda::util::KNearestNeighbors(gpu_opt, opt, knn_indices_long_device, knn_squared_distances_device,
                                          high_dim_points, high_dim, num_points, num_neighbors, &locality_order);
    }

    // For large inputs, renumber the points in an order where neighbors are
    // mostly near each other in memory, from the neighbor search. The
    // attractive forces then read each point's neighbors from nearby memory
    // instead of all over it. Embeddings are put back in the original order
    // whenever they are copied out. TSNE_RELABEL=0 turns this off, for tuning.
    const char *relabel_setting = std::getenv("TSNE_RELABEL");
    const bool relabeled = !locality_order.empty() &&
                           !(relabel_setting != nullptr && std::string(relabel_setting) == "0");
    thrust::device_vector<int> new_to_old_device;
    if (relabeled)
    {
        const long long num_entries = static_cast<long long>(num_points) * num_neighbors;
        new_to_old_device.assign(locality_order.begin(), locality_order.end());
        thrust::device_vector<int> old_to_new_device(num_points);
        InvertPermutation<<<(num_points + 255) / 256, 256>>>(
            thrust::raw_pointer_cast(old_to_new_device.data()), thrust::raw_pointer_cast(new_to_old_device.data()),
            num_points);
        thrust::device_vector<int64_t> relabeled_indices(num_entries);
        thrust::device_vector<float> relabeled_distances(num_entries);
        RelabelNeighbors<<<static_cast<int>((num_entries + 255) / 256), 256>>>(
            thrust::raw_pointer_cast(relabeled_indices.data()), thrust::raw_pointer_cast(relabeled_distances.data()),
            thrust::raw_pointer_cast(knn_indices_long_device.data()),
            thrust::raw_pointer_cast(knn_squared_distances_device.data()),
            thrust::raw_pointer_cast(new_to_old_device.data()), thrust::raw_pointer_cast(old_to_new_device.data()),
            num_points, num_neighbors);
        GpuErrorCheck(cudaGetLastError());
        knn_indices_long_device.swap(relabeled_indices);
        knn_squared_distances_device.swap(relabeled_distances);
    }
    thrust::device_vector<int> pij_indices_device(num_points * num_neighbors);
    tsnecuda::util::PostprocessNeighborIndices(gpu_opt, pij_indices_device, knn_indices_long_device,
                                               num_points, num_neighbors);

    // Max-norm the distances to avoid exponentiating by large numbers
    tsnecuda::util::MaxNormalizeDeviceVector(knn_squared_distances_device);

    END_IL_TIMER(_time_knn);
    START_IL_TIMER();

    if (opt.verbosity > 0)
    {
        std::cout << "done.\nComputing Pij matrix... " << std::endl;
    }

    // Search Perplexity
    thrust::device_vector<float> pij_non_symmetric_device(num_points * num_neighbors);
    tsnecuda::SearchPerplexity(gpu_opt, dense_handle, pij_non_symmetric_device, knn_squared_distances_device,
                               perplexity, perplexity_search_epsilon, num_points, num_neighbors);

    // Clean up memory
    cudaDeviceSynchronize();
    knn_squared_distances_device.clear();
    knn_squared_distances_device.shrink_to_fit();
    // knn_indices_long_device.clear();
    // knn_indices_long_device.shrink_to_fit();

    // Symmetrize the pij matrix
    thrust::device_vector<float> pij_device(num_points * num_neighbors);
    thrust::device_vector<uint8_t> pij_kl_weights_device(num_points * num_neighbors);
    tsnecuda::util::SymmetrizeMatrixV2(pij_device, pij_kl_weights_device, pij_non_symmetric_device,
                                       pij_indices_device, num_points, num_neighbors);
    // For applying one-way entries to their other point
    tsnecuda::OneWayEntries one_way;
    if (opt.symmetric)
        tsnecuda::BuildOneWayEntries(one_way, pij_device, pij_indices_device, pij_kl_weights_device,
                                     num_points, num_neighbors);

    // Clean up memory
    pij_non_symmetric_device.clear();
    pij_non_symmetric_device.shrink_to_fit();

    // Declare memory
    thrust::device_vector<float> repulsive_forces_device(opt.num_points * D, 0);
    thrust::device_vector<float> attractive_forces_device(opt.num_points * D, 0);
    thrust::device_vector<float> packed_points_device(opt.num_points * 4);
    thrust::device_vector<float> gains_device(opt.num_points * D, 1);
    thrust::device_vector<float> old_forces_device(opt.num_points * D, 0); // for momentum

    END_IL_TIMER(_time_symmetry);
    START_IL_TIMER();

    if (opt.verbosity > 0)
    {
        std::cout << "done.\nInitializing low dim points... " << std::flush;
    }

    // Initialize Low-Dim Points
    thrust::device_vector<float> points_device(num_points * D);
    // Copying embeddings in and out, in the original order
    thrust::device_vector<float> order_workspace(relabeled ? num_points * D : 0);
    auto copy_in = [&](const float *host)
    {
        if (!relabeled)
        {
            thrust::copy(host, host + points_device.size(), points_device.begin());
            return;
        }
        thrust::copy(host, host + points_device.size(), order_workspace.begin());
        GatherPoints<<<static_cast<int>((points_device.size() + 255) / 256), 256>>>(
            thrust::raw_pointer_cast(points_device.data()), thrust::raw_pointer_cast(order_workspace.data()),
            thrust::raw_pointer_cast(new_to_old_device.data()), num_points, points_device.size());
    };
    auto copy_out = [&](float *host)
    {
        if (!relabeled)
        {
            thrust::copy(points_device.begin(), points_device.end(), host);
            return;
        }
        ScatterPoints<<<static_cast<int>((points_device.size() + 255) / 256), 256>>>(
            thrust::raw_pointer_cast(order_workspace.data()), thrust::raw_pointer_cast(points_device.data()),
            thrust::raw_pointer_cast(new_to_old_device.data()), num_points, points_device.size());
        thrust::copy(order_workspace.begin(), order_workspace.end(), host);
    };
    thrust::device_vector<float> random_vector_device(points_device.size());

    std::default_random_engine generator(opt.random_seed);
    std::normal_distribution<float> distribution1(0.0, 1.0);
    thrust::host_vector<float> h_points_device(num_points * D);

    // Initialize random noise vector
    for (int i = 0; i < h_points_device.size(); i++)
        h_points_device[i] = 0.001 * distribution1(generator);
    thrust::copy(h_points_device.begin(), h_points_device.end(), random_vector_device.begin());

    // TODO: this will only work with gaussian init
    if (opt.initialization == tsnecuda::TSNE_INIT::UNIFORM)
    { // Random uniform initialization
        points_device = tsnecuda::util::RandomDeviceVectorInRange(generator, points_device.size(), -5, 5);
    }
    else if (opt.initialization == tsnecuda::TSNE_INIT::GAUSSIAN)
    { // Random gaussian initialization
        // Generate some Gaussian noise for the points
        for (int i = 0; i < h_points_device.size(); i++)
            h_points_device[i] = 0.0001 * distribution1(generator);
        thrust::copy(h_points_device.begin(), h_points_device.end(), points_device.begin());
    }
    else if (opt.initialization == tsnecuda::TSNE_INIT::RESUME)
    { // Preinit from vector
        // Load from vector
        if (opt.preinit_data != nullptr)
        {
            copy_in(opt.preinit_data);
        }
        else
        {
            throw tsnecuda::Error("Invalid initialization: the initial points are null.");
        }
    }
    else if (opt.initialization == tsnecuda::TSNE_INIT::VECTOR)
    { // Preinit from vector points only
        // Copy the pre-init data
        if (opt.preinit_data != nullptr)
        {
            copy_in(opt.preinit_data);
        }
        else
        {
            throw tsnecuda::Error("Invalid initialization: the initial points are null.");
        }
    }
    else
    { // Invalid initialization
        throw tsnecuda::Error("Invalid initialization type.");
    }

    END_IL_TIMER(_time_init_low_dim);
    START_IL_TIMER();

    if (opt.verbosity > 0)
    {
        std::cout << "done.\nInitializing CUDA memory... " << std::flush;
    }

    // The repulsive forces: summed over every pair of points for small inputs,
    // where that is faster, and otherwise with FIt-SNE's interpolation on a
    // grid that follows the embedding's extent.
    const bool direct = UseDirectRepulsion(D, num_points);
    std::unique_ptr<tsnecuda::FftRepulsion<D>> repulsion;
    thrust::device_vector<float> row_sums_device(direct ? num_points : 0);
    if (!direct)
        repulsion.reset(new tsnecuda::FftRepulsion<D>(num_points,
                                                      tsnecuda::FftRepulsion<D>::DefaultGrid(num_points)));

    // Dump file
    float *host_ys = nullptr;
    std::ofstream dump_file;
    if (opt.get_dump_points())
    {
        dump_file.open(opt.get_dump_file());
        host_ys = new float[num_points * D];
        dump_file << num_points << " " << D << std::endl;
    }

#ifndef NO_ZMQ
    // The visualization shows 2D embeddings.
    bool send_zmq = opt.get_use_interactive() && D == 2;
    zmq::context_t context(1);
    zmq::socket_t publisher(context, ZMQ_REQ);
    if (opt.get_use_interactive() && D != 2)
        std::cout << "The interactive visualization only shows 2D embeddings, continuing without it." << std::endl;
    if (send_zmq)
    {

        // Try to connect to the socket
        if (opt.verbosity >= 1)
            std::cout << "Initializing Connection...." << std::endl;
        publisher.setsockopt(ZMQ_RCVTIMEO, opt.get_viz_timeout());
        publisher.setsockopt(ZMQ_SNDTIMEO, opt.get_viz_timeout());
        if (opt.verbosity >= 1)
            std::cout << "Waiting for connection to visualization for 10 secs...." << std::endl;
        publisher.connect(opt.get_viz_server());

        // Send the number of points we should be expecting to the server
        std::string message = std::to_string(opt.num_points);
        send_zmq = publisher.send(message.c_str(), message.length());

        // Wait for server reply
        zmq::message_t request;
        send_zmq = publisher.recv(&request);

        // If there's a time-out, don't bother.
        if (send_zmq)
        {
            if (opt.verbosity >= 1)
                std::cout << "Visualization connected!" << std::endl;
        }
        else
        {
            std::cout << "No Visualization Terminal, continuing..." << std::endl;
            send_zmq = false;
        }
    }
#else
    if (opt.get_use_interactive())
        std::cout << "This version is not built with ZMQ for interative viz. Rebuild with WITH_ZMQ=TRUE for viz." << std::endl;
#endif

    if (opt.verbosity > 0)
    {
        std::cout << "done." << std::endl;
    }

    END_IL_TIMER(_time_init_fft);

    // Computes the repulsive forces for the current points and the
    // normalization Z = sum over i != j of 1 / (1 + |y_i - y_j|^2), which
    // stays on the GPU: the host only reads it to print or at the end.
    thrust::device_vector<float> z_device(1);
    thrust::device_vector<float> sum_partials_device, direct_workspace_device;
    float *z = thrust::raw_pointer_cast(z_device.data());
    auto compute_repulsive_forces = [&]()
    {
        START_IL_TIMER();
        if (direct)
            tsnecuda::DirectRepulsion(points_device, repulsive_forces_device, row_sums_device,
                                      direct_workspace_device, sum_partials_device, z, num_points, D);
        else
            repulsion->Compute(gpu_opt, points_device, repulsive_forces_device, z);
        END_IL_TIMER(_time_repulsion);
    };

    float kl_divergence = 0.0f;

    // Support for infinite iteration
    for (size_t step = 0; step != opt.iterations; step++)
    {
        START_IL_TIMER();
        // Setup learning rate schedule
        if (step == opt.force_magnify_iters)
        {
            momentum = opt.post_exaggeration_momentum;
            attr_exaggeration = 1.0f;
        }
        END_IL_TIMER(_time_other);

        compute_repulsive_forces();

        // Printed with the gradient norm below. It needs the points before
        // this step moves them.
        const bool print_step = opt.verbosity >= 1 && step % opt.print_interval == 0;
        if (print_step)
            normalization = z_device[0];
        if (print_step)
            kl_divergence = tsnecuda::ComputeKlDivergence(
                pij_device, pij_indices_device, pij_kl_weights_device, points_device,
                normalization, num_points, num_neighbors, D);

        START_IL_TIMER();

        // Calculate Attractive Forces
        tsnecuda::ComputeAttractiveForces(attractive_forces_device,
                                          pij_device,
                                          pij_indices_device,
                                          points_device,
                                          packed_points_device,
                                          num_points,
                                          num_neighbors,
                                          D,
                                          opt.symmetric ? &one_way : nullptr);

        END_IL_TIMER(_time_attr);
        START_IL_TIMER();

        // TODO: Add stream synchronization here.

        // Apply Forces
        tsnecuda::ApplyForces(gpu_opt,
                              points_device,
                              attractive_forces_device,
                              repulsive_forces_device,
                              gains_device,
                              old_forces_device,
                              eta,
                              z,
                              momentum,
                              attr_exaggeration,
                              num_points * D,
                              num_blocks);

        // The gradient-norm reduce is a host-synchronizing transform_reduce, so
        // only compute it when it is actually used: when a positive
        // min_gradient_norm early-stop is configured, or when we are about to
        // print it. min_gradient_norm defaults to 0, so by default (and with
        // verbose off) this expensive per-iteration sync is skipped entirely.
        const bool need_grad_norm =
            (opt.min_gradient_norm > 0.0f) ||
            (opt.verbosity >= 1 && step % opt.print_interval == 0);
        float grad_norm = 0.0f;
        if (need_grad_norm)
            grad_norm = tsnecuda::util::L2NormDeviceVector(old_forces_device);

        if (opt.min_gradient_norm > 0.0f && grad_norm < opt.min_gradient_norm)
        {
            if (opt.verbosity >= 1)
                std::cout << "Reached minimum gradient norm: " << grad_norm << std::endl;
            break;
        }

        if (print_step)
        {
            std::cout << "[Step " << step << "] Avg. Gradient Norm: " << grad_norm
                      << " KL Divergence: " << kl_divergence << std::endl;
        }

        END_IL_TIMER(_time_apply_forces);

#ifndef NO_ZMQ
        if (send_zmq)
        {
            zmq::message_t message(sizeof(float) * opt.num_points * D);
            copy_out(static_cast<float *>(message.data()));
            bool res = false;
            res = publisher.send(message);
            zmq::message_t request;
            res = publisher.recv(&request);
            if (!res)
            {
                std::cout << "Server Disconnected, Not sending anymore for this session." << std::endl;
            }
            send_zmq = res;
        }
#endif

        if (opt.get_dump_points() && step % opt.get_dump_interval() == 0)
        {
            copy_out(host_ys);
            for (int i = 0; i < opt.num_points; i++)
            {
                for (int d = 0; d < D; d++)
                    dump_file << (d > 0 ? " " : "") << host_ys[i + d * num_points];
                dump_file << std::endl;
            }
        }

        // Handle snapshoting
        if (opt.return_style == tsnecuda::RETURN_STYLE::SNAPSHOT && step % snap_interval == 0 &&
            snap_num < opt.num_snapshots - 1 && opt.return_data != nullptr)
        {
            copy_out(snap_num * opt.num_points * D + opt.return_data);
            snap_num += 1;
        }
    } // End for loop

    // The KL divergence of the embedding that is returned. The last step
    // moved the points, so compute Z for them again.
    compute_repulsive_forces();
    const float final_normalization = z_device[0];
    normalization = final_normalization;
    opt.kl_divergence = tsnecuda::ComputeKlDivergence(
        pij_device, pij_indices_device, pij_kl_weights_device, points_device,
        final_normalization, num_points, num_neighbors, D);
    if (opt.verbosity >= 1)
        std::cout << "KL Divergence: " << opt.kl_divergence << std::endl;

    if (opt.verbosity > 0)
    {
        PRINT_IL_TIMER(_time_initialization);
        PRINT_IL_TIMER(_time_knn);
        PRINT_IL_TIMER(_time_symmetry);
        PRINT_IL_TIMER(_time_init_low_dim);
        PRINT_IL_TIMER(_time_init_fft);
        PRINT_IL_TIMER(_time_repulsion);
        PRINT_IL_TIMER(_time_attr);
        PRINT_IL_TIMER(_time_apply_forces);
        PRINT_IL_TIMER(_time_other);
        PRINT_IL_TIMER(total_time);
    }

    // Clean up the dump file if we are dumping points
    if (opt.get_dump_points())
    {
        delete[] host_ys;
        dump_file.close();
    }

    // Handle a once off return type
    if (opt.return_style == tsnecuda::RETURN_STYLE::ONCE && opt.return_data != nullptr)
    {
        copy_out(opt.return_data);
    }

    // Handle snapshoting: the final embedding fills the remaining snapshots
    // (more than one if min_gradient_norm stopped the run early).
    if (opt.return_style == tsnecuda::RETURN_STYLE::SNAPSHOT && opt.return_data != nullptr)
    {
        for (; snap_num < opt.num_snapshots; snap_num++)
            copy_out(snap_num * opt.num_points * D + opt.return_data);
    }

    // Return some final values
    opt.trained = true;
    opt.trained_norm = normalization;
}

} // namespace

void tsnecuda::RunTsne(tsnecuda::Options &opt,
                       tsnecuda::GpuOptions &gpu_opt)
{
    switch (opt.num_components)
    {
    case 1:
        RunTsneD<1>(opt, gpu_opt);
        break;
    case 2:
        RunTsneD<2>(opt, gpu_opt);
        break;
    case 3:
        RunTsneD<3>(opt, gpu_opt);
        break;
    default:
        throw tsnecuda::Error("n_components has to be 1, 2 or 3.");
    }
}
