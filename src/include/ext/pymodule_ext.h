#ifndef PYMODULE_EXT_H
#define PYMODULE_EXT_H

#ifdef _WIN32
#include <BaseTsd.h>
typedef SSIZE_T ssize_t;
#define TSNECUDA_EXPORT __declspec(dllexport)
#else
#include <sys/types.h>
#define TSNECUDA_EXPORT
#endif
#include "common.h"
#include "options.h"
#include "util/distance_utils.h"
#include "fit_tsne.h"

extern "C"
{
    // Returns 0 on success. On an error it returns 1 and writes a message to
    // error_message. With knn_indices not null, the neighbor search is
    // skipped: points then holds each point's squared distances to its
    // nearest neighbors (dims[0] points x dims[1] neighbors, the first being
    // the point itself at 0), and knn_indices their indices.
    TSNECUDA_EXPORT int pymodule_tsne(float *result,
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
                      int error_message_size);

    // For testing: the unnormalized repulsive forces of an embedding
    // (num_components x num_points, one dimension after another) and Z.
    // method 0 is the FFT approximation, 1 the same in strict mode, 2 the sum
    // over every pair in double, and 3 the same in float as t-SNE uses it. boxes > 0 fixes the FFT grid's boxes per
    // dimension; otherwise box_width > 0 sets its target box width, and 0
    // uses t-SNE's default grid. boxes_used gets the boxes per dimension.
    TSNECUDA_EXPORT int pymodule_repulsion(float *points,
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
                      int error_message_size);

    // For testing: the num_neighbors nearest neighbors of each point (the
    // first is the point itself), as t-SNE finds them.
    TSNECUDA_EXPORT int pymodule_knn(float *points,
                      int num_points,
                      int num_dims,
                      int num_neighbors,
                      int gpu_device,
                      int64_t *indices,
                      float *distances,
                      char *error_message,
                      int error_message_size);
}

#endif
