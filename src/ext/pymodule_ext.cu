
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
