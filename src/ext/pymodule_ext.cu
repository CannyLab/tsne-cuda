
// Implementation file for the python extensions

#include "ext/pymodule_ext.h"
#include <cstring>

namespace
{
void WriteErrorMessage(char *error_message, int error_message_size, const char *what)
{
    if (error_message == nullptr || error_message_size <= 0)
        return;
    std::strncpy(error_message, what, error_message_size - 1);
    error_message[error_message_size - 1] = '\0';
}
} // namespace

int pymodule_tsne(float *result,
                  float *points,
                  ssize_t *dims,
                  float perplexity,
                  float learning_rate,
                  float early_exaggeration,
                  float magnitude_factor,
                  int num_neighbors,
                  int iterations,
                  int iterations_no_progress,
                  int force_magnify_iters,
                  float perplexity_search_epsilon,
                  float pre_exaggeration_momentum,
                  float post_exaggeration_momentum,
                  float theta,
                  float epssq,
                  float min_gradient_norm,
                  int initialization_type,
                  float *preinit_data,
                  bool dump_points,
                  char *dump_file,
                  int dump_interval,
                  bool use_interactive,
                  char *viz_server,
                  int viz_timeout,
                  int verbosity,
                  int print_interval,
                  int gpu_device,
                  int return_style,
                  int num_snapshots,
                  int distance_metric,
                  bool strict,
                  bool symmetric,
                  int num_components,
                  int64_t *knn_indices,
                  float *kl_divergence,
                  char *error_message,
                  int error_message_size)
{
    // Errors (CUDA, cuBLAS, FAISS, out of memory, bad options) are C++
    // exceptions. Catch them all here: one that left this extern "C" function
    // would abort the Python process (#124, #132). The message goes back to
    // Python, which raises RuntimeError.
    try
    {
        // Extract the dimensions of the points array
        ssize_t num_points = dims[0];
        ssize_t num_dims = dims[1];

        // Construct the GPU options
        tsnecuda::GpuOptions gpu_opt(gpu_device);

        // Construct the options
        tsnecuda::Options opt(result, points, num_points, num_dims);

        // Setup one-off options
        opt.perplexity = perplexity;
        opt.learning_rate = learning_rate;
        opt.early_exaggeration = early_exaggeration;
        opt.magnitude_factor = magnitude_factor;
        opt.num_neighbors = num_neighbors;
        opt.iterations = iterations;
        opt.iterations_no_progress = iterations_no_progress;
        opt.force_magnify_iters = force_magnify_iters;
        opt.perplexity_search_epsilon = perplexity_search_epsilon;
        opt.pre_exaggeration_momentum = pre_exaggeration_momentum;
        opt.post_exaggeration_momentum = post_exaggeration_momentum;
        opt.theta = theta;
        opt.epssq = epssq;
        opt.min_gradient_norm = min_gradient_norm;
        opt.verbosity = verbosity;
        opt.print_interval = print_interval;
        opt.strict = strict;
        opt.symmetric = symmetric;
        opt.num_components = num_components;
        if (knn_indices != nullptr)
        {
            opt.knn_indices = knn_indices;
            opt.num_neighbors = static_cast<int>(num_dims);
        }

        // Set distance metric
        opt.distance_metric = faiss::MetricType(distance_metric);

        // Initialization
        switch (initialization_type)
        {
        case 0:
            opt.initialization = tsnecuda::TSNE_INIT::UNIFORM;
            break;
        case 1:
            opt.initialization = tsnecuda::TSNE_INIT::GAUSSIAN;
            break;
        case 2:
            //opt.initialization = tsnecuda::TSNE_INIT::RESUME;
            throw tsnecuda::Error("RESUME initialization is not supported.");
        case 3:
            opt.initialization = tsnecuda::TSNE_INIT::VECTOR;
            opt.preinit_data = preinit_data;
            break;
        default:
            throw tsnecuda::Error("Invalid initialization type.");
        }

        // Point dumping
        if (dump_points)
        {
            opt.enable_dump(std::string(dump_file), dump_interval);
        }

        // Enable Interactive Visualization
        if (use_interactive)
        {
            opt.enable_viz(std::string(viz_server), viz_timeout);
        }

        // Return data setup
        switch (return_style)
        {
        case 0:
            opt.return_style = tsnecuda::RETURN_STYLE::ONCE;
            break;
        case 1:
            opt.return_style = tsnecuda::RETURN_STYLE::SNAPSHOT;
            opt.num_snapshots = num_snapshots;
            break;
        default:
            throw tsnecuda::Error("Invalid return style.");
        }

        // Do the t-SNE
        tsnecuda::RunTsne(opt, gpu_opt);
        if (kl_divergence != nullptr)
            *kl_divergence = opt.kl_divergence;

        // Copy the data back from the GPU
        GpuErrorCheck(cudaDeviceSynchronize());
        return 0;
    }
    catch (const std::exception &e)
    {
        WriteErrorMessage(error_message, error_message_size, e.what());
    }
    catch (...)
    {
        WriteErrorMessage(error_message, error_message_size, "unknown error");
    }
    return 1;
}

namespace
{
template <int D>
float FftRepulsionOnce(tsnecuda::GpuOptions &gpu_opt, thrust::device_vector<float> &points,
                       thrust::device_vector<float> &forces, int num_points,
                       const tsnecuda::FftGridOptions &grid, int *boxes_used)
{
    tsnecuda::FftRepulsion<D> repulsion(num_points, grid);
    thrust::device_vector<float> z(1);
    repulsion.Compute(gpu_opt, points, forces, thrust::raw_pointer_cast(z.data()));
    *boxes_used = repulsion.boxes_per_dim();
    return z[0];
}
} // namespace

int pymodule_repulsion(float *points,
                       int num_points,
                       int num_components,
                       int method,
                       float box_width,
                       int boxes,
                       float *forces,
                       double *z,
                       int *boxes_used,
                       int gpu_device,
                       char *error_message,
                       int error_message_size)
{
    try
    {
        if (num_components < 1 || num_components > 3)
            throw tsnecuda::Error("n_components has to be 1, 2 or 3.");
        tsnecuda::GpuOptions gpu_opt(gpu_device);
        const int num_values = num_points * num_components;
        thrust::device_vector<float> points_device(points, points + num_values);
        thrust::device_vector<float> forces_device(num_values);
        *boxes_used = 0;
        if (method == 2)
        {
            *z = tsnecuda::ExactRepulsion(points_device, forces_device, num_points, num_components);
        }
        else if (method == 3)
        {
            thrust::device_vector<float> row_sums(num_points), workspace, partials, z_device(1);
            tsnecuda::DirectRepulsion(points_device, forces_device, row_sums, workspace, partials,
                                      thrust::raw_pointer_cast(z_device.data()), num_points, num_components);
            *z = z_device[0];
        }
        else
        {
            // t-SNE's default grid, or the one asked for
            tsnecuda::FftGridOptions grid;
            if (num_components == 1)
                grid = tsnecuda::FftRepulsion<1>::DefaultGrid(num_points);
            else if (num_components == 2)
                grid = tsnecuda::FftRepulsion<2>::DefaultGrid(num_points);
            else
                grid = tsnecuda::FftRepulsion<3>::DefaultGrid(num_points);
            if (boxes > 0)
            {
                grid.box_width = 0.0f;
                grid.fixed_boxes = boxes;
            }
            else if (box_width > 0.0f)
            {
                grid.box_width = box_width;
            }
            if (num_components == 1)
                *z = FftRepulsionOnce<1>(gpu_opt, points_device, forces_device, num_points, grid, boxes_used);
            else if (num_components == 2)
                *z = FftRepulsionOnce<2>(gpu_opt, points_device, forces_device, num_points, grid, boxes_used);
            else
                *z = FftRepulsionOnce<3>(gpu_opt, points_device, forces_device, num_points, grid, boxes_used);
        }
        thrust::copy(forces_device.begin(), forces_device.end(), forces);
        GpuErrorCheck(cudaDeviceSynchronize());
        return 0;
    }
    catch (const std::exception &e)
    {
        WriteErrorMessage(error_message, error_message_size, e.what());
    }
    catch (...)
    {
        WriteErrorMessage(error_message, error_message_size, "unknown error");
    }
    return 1;
}

int pymodule_knn(float *points,
                 int num_points,
                 int num_dims,
                 int num_neighbors,
                 int gpu_device,
                 int64_t *indices,
                 float *distances,
                 char *error_message,
                 int error_message_size)
{
    try
    {
        tsnecuda::GpuOptions gpu_opt(gpu_device);
        tsnecuda::Options opt;
        thrust::device_vector<int64_t> indices_device;
        thrust::device_vector<float> distances_device;
        tsnecuda::util::KNearestNeighbors(gpu_opt, opt, indices_device, distances_device, points, num_dims,
                                          num_points, num_neighbors);
        thrust::copy(indices_device.begin(), indices_device.end(), indices);
        thrust::copy(distances_device.begin(), distances_device.end(), distances);
        return 0;
    }
    catch (const std::exception &e)
    {
        WriteErrorMessage(error_message, error_message_size, e.what());
    }
    catch (...)
    {
        WriteErrorMessage(error_message, error_message_size, "unknown error");
    }
    return 1;
}
