"""Bindings for the Barnes Hut TSNE algorithm with fast nearest neighbors

Refs:
References
[1] van der Maaten, L.J.P.; Hinton, G.E. Visualizing High-Dimensional Data
Using t-SNE. Journal of Machine Learning Research 9:2579-2605, 2008.
[2] van der Maaten, L.J.P. t-Distributed Stochastic Neighbor Embedding
http://homepage.tudelft.nl/19j49/t-SNE.html

"""

import numpy as N
import ctypes
from ctypes import c_int, c_float, c_bool, POINTER
import os
import warnings
import sys
from collections import namedtuple


_dll_directories = []
_lib = None

# The pip wheel takes cuBLAS and cuFFT from NVIDIA's pip packages
# (nvidia-cublas, nvidia-cufft), which install the CUDA 13 libraries under
# site-packages/nvidia/cu13. Listed so that each library's dependencies are
# loaded before it (cuFFT needs nvJitLink).
_PIP_CUDA_LIBRARIES = ['libnvJitLink.so.13', 'libcublasLt.so.13', 'libcublas.so.13',
                       'libcufft.so.12']


def _pip_cuda_directories(*parts):
    # The nvidia/cu13/<parts> directories in the sys.path entries.
    directories = []
    for entry in sys.path:
        directory = os.path.join(entry or os.getcwd(), 'nvidia', 'cu13', *parts)
        if os.path.isdir(directory) and directory not in directories:
            directories.append(directory)
    return directories


def _add_dll_directories(package_dir):
    # Since Python 3.8, Windows does not search PATH for the DLLs that
    # libtsnecuda.dll depends on (FAISS, cuBLAS, cuFFT, ...). Add the places
    # they are installed: this package, a conda environment's Library\bin,
    # NVIDIA's pip packages, and a CUDA toolkit named by CUDA_PATH.
    if os.name != 'nt' or not hasattr(os, 'add_dll_directory') or _dll_directories:
        return
    candidates = [package_dir, os.path.join(sys.prefix, 'Library', 'bin')]
    candidates += _pip_cuda_directories('bin', 'x86_64')
    cuda_path = os.environ.get('CUDA_PATH')
    if cuda_path:
        candidates += [os.path.join(cuda_path, 'bin'),
                       os.path.join(cuda_path, 'bin', 'x64')]
    for directory in candidates:
        if os.path.isdir(directory):
            _dll_directories.append(os.add_dll_directory(directory))


def _preload_pip_cuda_libraries():
    # Load NVIDIA's CUDA libraries by path. Once loaded, they satisfy
    # libtsnecuda.so's dependencies wherever pip installed them.
    for directory in _pip_cuda_directories('lib'):
        paths = [os.path.join(directory, name) for name in _PIP_CUDA_LIBRARIES]
        if all(os.path.exists(path) for path in paths):
            for path in paths:
                ctypes.CDLL(path)
            return True
    return False


def _load_library(package_dir):
    # ctypes.CDLL rather than numpy.ctypeslib.load_library, which goes through
    # ctypes.cdll[...] and turns a failed load into an AttributeError that
    # hides the reason (such as a missing libcublas).
    global _lib
    if _lib is None:
        _add_dll_directories(package_dir)
        path = os.path.join(package_dir, 'libtsnecuda.dll' if os.name == 'nt' else 'libtsnecuda.so')
        try:
            _lib = ctypes.CDLL(path)
        except OSError:
            # The wheel's libtsnecuda.so finds NVIDIA's libraries when pip
            # installed them in the same site-packages. If they are elsewhere,
            # for example in the user site-packages, load them first and retry.
            if os.name == 'nt' or not _preload_pip_cuda_libraries():
                raise
            _lib = ctypes.CDLL(path)
    return _lib


def _repulsion(Y, method='fft', box_width=0.0, boxes=0, device=0):
    """For testing: t-SNE's repulsive forces on an embedding.

    Y is an (n_points, n_components) array with 1 to 3 components. Returns
    (forces, Z, boxes): the unnormalized forces sum_j q_ij^2 (y_i - y_j) as an
    (n_points, n_components) array, Z = sum over i != j of q_ij, where
    q_ij = 1 / (1 + |y_i - y_j|^2), and the FFT grid's boxes per dimension.
    method='fft' uses the FFT approximation t-SNE uses: boxes > 0 fixes the
    boxes per dimension, box_width > 0 sets the box width, and otherwise the
    grid is t-SNE's default.
    method='exact' sums over every pair of points, in double, and
    method='direct' in float, as t-SNE does for small inputs.
    """
    lib = _load_library(os.path.dirname(__file__))
    Y = N.require(Y, N.float32, ['F_CONTIGUOUS', 'ALIGNED'])
    if Y.ndim != 2 or not 1 <= Y.shape[1] <= 3:
        raise ValueError('Y has to have shape (n_points, n_components) with 1 to 3 components.')
    if method not in ('fft', 'exact', 'direct'):
        raise ValueError("method has to be 'fft', 'exact' or 'direct'.")
    forces = N.zeros(Y.shape, dtype=N.float32, order='F')
    z = N.zeros(1, dtype=N.float64)
    boxes_used = N.zeros(1, dtype=N.int32)
    error_message = N.zeros(4096, dtype=N.uint8)
    function = lib.pymodule_repulsion
    function.restype = c_int
    function.argtypes = [
        N.ctypeslib.ndpointer(N.float32, ndim=2, flags='ALIGNED, F_CONTIGUOUS'), c_int, c_int, c_int,
        c_float, c_int,
        N.ctypeslib.ndpointer(N.float32, ndim=2, flags='ALIGNED, F_CONTIGUOUS, WRITEABLE'),
        N.ctypeslib.ndpointer(N.float64, ndim=1, flags='ALIGNED, C_CONTIGUOUS, WRITEABLE'),
        N.ctypeslib.ndpointer(N.int32, ndim=1, flags='ALIGNED, C_CONTIGUOUS, WRITEABLE'),
        c_int,
        N.ctypeslib.ndpointer(N.uint8, ndim=1, flags='ALIGNED, C_CONTIGUOUS, WRITEABLE'),
        c_int]
    code = {'fft': 0, 'exact': 2, 'direct': 3}[method]
    if function(Y, Y.shape[0], Y.shape[1], code, float(box_width), int(boxes), forces, z, boxes_used,
                int(device), error_message, error_message.size) != 0:
        message = error_message.tobytes().split(b'\0', 1)[0]
        raise RuntimeError('tsnecuda: ' + message.decode('utf-8', 'replace'))
    return forces, float(z[0]), int(boxes_used[0])


def _knn(X, k, device=0):
    """For testing: the k nearest neighbors of each row of X as t-SNE finds
    them, as (indices, squared distances), each of shape (n_points, k)."""
    lib = _load_library(os.path.dirname(__file__))
    X = N.require(X, N.float32, ['C_CONTIGUOUS', 'ALIGNED'])
    indices = N.zeros((X.shape[0], k), dtype=N.int64)
    distances = N.zeros((X.shape[0], k), dtype=N.float32)
    error_message = N.zeros(4096, dtype=N.uint8)
    function = lib.pymodule_knn
    function.restype = c_int
    function.argtypes = [
        N.ctypeslib.ndpointer(N.float32, ndim=2, flags='ALIGNED, C_CONTIGUOUS'), c_int, c_int, c_int, c_int,
        N.ctypeslib.ndpointer(N.int64, ndim=2, flags='ALIGNED, C_CONTIGUOUS, WRITEABLE'),
        N.ctypeslib.ndpointer(N.float32, ndim=2, flags='ALIGNED, C_CONTIGUOUS, WRITEABLE'),
        N.ctypeslib.ndpointer(N.uint8, ndim=1, flags='ALIGNED, C_CONTIGUOUS, WRITEABLE'),
        c_int]
    if function(X, X.shape[0], X.shape[1], k, int(device), indices, distances, error_message,
                error_message.size) != 0:
        message = error_message.tobytes().split(b'\0', 1)[0]
        raise RuntimeError('tsnecuda: ' + message.decode('utf-8', 'replace'))
    return indices, distances


def _is_sparse(X):
    try:
        import scipy.sparse
    except ImportError:
        return False
    return scipy.sparse.issparse(X)


def _neighbors_from_dense(D, k):
    # Each row's k - 1 nearest other points (in no particular order) after
    # the point itself at distance 0. A block of rows at a time, to bound the
    # memory.
    n = D.shape[0]
    indices = N.empty((n, k), dtype=N.int64)
    distances = N.zeros((n, k), dtype=N.float32)
    indices[:, 0] = N.arange(n)
    block_rows = max(1, (1 << 25) // max(n, 1))
    for start in range(0, n, block_rows):
        stop = min(n, start + block_rows)
        block = N.array(D[start:stop], dtype=N.float32)
        if not N.isfinite(block).all() or (block < 0).any():
            raise ValueError("With metric='precomputed', the distances have to be finite and non-negative.")
        block[N.arange(stop - start), N.arange(start, stop)] = N.inf
        if k > 1:
            nearest = N.argpartition(block, k - 2, axis=1)[:, :k - 1]
            indices[start:stop, 1:] = nearest
            distances[start:stop, 1:] = N.take_along_axis(block, nearest, axis=1)
    return indices, distances


def _select_nearest(row_distances, row_cols, k):
    # The k - 1 nearest of each row's entries (all of them if it has k - 1)
    if row_distances.shape[1] > k - 1:
        nearest = N.argpartition(row_distances, k - 2, axis=1)[:, :k - 1]
        return N.take_along_axis(row_distances, nearest, axis=1), N.take_along_axis(row_cols, nearest, axis=1)
    return row_distances, row_cols


def _neighbors_from_sparse(S, k):
    # Each row's k - 1 nearest stored neighbors (in no particular order) after
    # the point itself at distance 0, or fewer if some row stores fewer, in
    # which case every row uses that many.
    S = S.tocsr()
    n = S.shape[0]
    data = N.asarray(S.data, dtype=N.float32)
    if not N.isfinite(data).all() or (data < 0).any():
        raise ValueError("With metric='precomputed', the distances have to be finite and non-negative.")
    cols = S.indices
    counts = N.diff(S.indptr)
    rows = N.repeat(N.arange(n, dtype=cols.dtype), counts)
    others = cols != rows
    del rows
    if not others.all():
        data, cols = data[others], cols[others]
        counts = N.bincount(N.repeat(N.arange(n), N.diff(S.indptr))[others], minlength=n)
    del others
    if counts.min() == 0:
        raise ValueError("With metric='precomputed', every point needs at least one neighbor in the "
                         "sparse distance matrix; point %d has none." % int(N.argmin(counts)))
    k = min(k, int(counts.min()) + 1)
    indices = N.empty((n, k), dtype=N.int64)
    distances = N.zeros((n, k), dtype=N.float32)
    indices[:, 0] = N.arange(n)
    if k == 1:
        return indices, distances
    if counts.min() == counts.max():
        # Every row stores the same number of neighbors, as from a k-nearest
        # neighbor graph: the rows are views of the CSR arrays.
        length = int(counts[0])
        distances[:, 1:], indices[:, 1:] = _select_nearest(
            data.reshape(n, length), cols.reshape(n, length), k)
        return indices, distances
    # Otherwise a group of rows with the same number of entries at a time
    starts = N.concatenate(([0], N.cumsum(counts)[:-1]))
    for length in N.unique(counts):
        group = N.nonzero(counts == length)[0]
        take = starts[group, None] + N.arange(length)
        distances[group, 1:], indices[group, 1:] = _select_nearest(data[take], cols[take], k)
    return indices, distances


def _precomputed_neighbors(X, num_neighbors):
    """The nearest neighbors of each point and their squared distances, as
    (indices, squared distances), each (n_points, k), from a square matrix of
    distances, dense or sparse. Each row starts with the point itself at
    distance 0; the others are in no particular order."""
    if len(X.shape) != 2 or X.shape[0] != X.shape[1]:
        raise ValueError("With metric='precomputed', X has to be a square matrix of distances; "
                         "its shape is %s." % (X.shape,))
    k = min(num_neighbors, X.shape[0])
    if _is_sparse(X):
        indices, distances = _neighbors_from_sparse(X, k)
    else:
        indices, distances = _neighbors_from_dense(N.asarray(X), k)
    # As scikit-learn does, the distances are squared, so Euclidean distances
    # give the same P as metric='euclidean'.
    distances = N.require(distances, N.float32, ['C_CONTIGUOUS', 'ALIGNED'])
    N.square(distances, out=distances)
    return N.require(indices, N.int64, ['C_CONTIGUOUS', 'ALIGNED']), distances


def ord_string(s):
    b = bytearray()
    arr = b.extend(map(ord, s))
    return N.array([x for x in b] + [0]).astype(N.uint8)


TsneConfig = namedtuple(
    'TsneConfig',
    ['result', 'points', 'dims', 'perplexity', 'learning_rate', 'early_exaggeration',
     'magnitude_factor', 'num_neighbors', 'iterations', 'iterations_no_progress',
     'force_magnify_iters', 'perplexity_search_epsilon', 'pre_exaggeration_momentum',
     'post_exaggeration_momentum', 'theta', 'epssq', 'min_gradient_norm', 'initialization_type',
     'preinit_data', 'dump_points', 'dump_file', 'dump_interval', 'use_interactive',
     'viz_server', 'viz_timeout', 'verbosity', 'print_interval', 'gpu_device', 'return_style',
     'num_snapshots', 'distance_metric', 'strict', 'symmetric', 'num_components', 'knn_indices',
     'kl_divergence', 'error_message', 'error_message_size'])


class TSNE(object):

    def __init__(self,
                 n_components=2,
                 perplexity=30.0,
                 early_exaggeration=12.0,
                 learning_rate='auto',
                 num_neighbors=32,
                 force_magnify_iters=250,
                 pre_momentum=0.5,
                 post_momentum=0.8,
                 theta=0.5,
                 epssq=0.0025,
                 n_iter=1000,
                 n_iter_without_progress=1000,
                 min_grad_norm=0.0,
                 perplexity_epsilon=1e-3,
                 metric='euclidean',
                 init='random',
                 return_style='once',
                 num_snapshots=5,
                 verbose=0,
                 random_seed=None,
                 use_interactive=False,
                 viz_timeout=10000,
                 viz_server="tcp://localhost:5556",
                 dump_points=False,
                 dump_file="dump.txt",
                 dump_interval=1,
                 print_interval=10,
                 device=0,
                 magnitude_factor=5,
                 strict=None,
                 symmetric=True):
        """Initialization method for barnes hut T-SNE class.

        n_components: the dimensions of the embedding, 1, 2 or 3.

        metric: 'euclidean' (the default), 'innerproduct', or 'precomputed'
        (#109): fit_transform then takes the distances between the points
        instead of the points, as a square matrix, dense or scipy.sparse. A
        sparse matrix only needs each point's distances to its nearest
        neighbors, such as sklearn.neighbors.kneighbors_graph(X, k,
        mode='distance') gives; if it stores fewer than num_neighbors - 1 for
        some point, every point uses that many. As in scikit-learn, the
        distances are squared, so Euclidean distances give the same result as
        metric='euclidean'.

        learning_rate: a number, or 'auto' (the default), which is
        max(200, n_points / early_exaggeration), as in FIt-SNE and openTSNE
        (Belkina et al., 2019). Up to 4.2 the default was 200, which leaves
        large embeddings unconverged after the default 1000 iterations.

        random_seed: an integer from 0 to 2**32 - 1, or None. With a seed,
        fit_transform starts from a random layout drawn from that seed, and
        repeated runs give the same embedding for the same data on the same
        GPU model, with the same tsnecuda and FAISS builds. With None, the
        starting layout is different on every run.

        strict: has no effect, and is kept for compatibility. In 4.2.1 it
        added up forces in a fixed order, which was off by default for speed;
        since 4.3 every run adds them up in a fixed order, and is as fast.

        perplexity: the effective number of neighbors each point's
        similarities spread over. It has to be below num_neighbors - 1 (the
        first neighbor is the point itself); a perplexity of about a third of
        num_neighbors gives each point's similarities room to fall off. The
        default changed from 50 to 30 in 4.2.1: with the default 32
        neighbors, 50 could not be reached.

        symmetric: whether each pair of neighbors pulls both of its points
        together, as t-SNE defines it (the default). When point i has j among
        its nearest neighbors but j does not have i, symmetric=False pulls
        only i toward j, as tsnecuda 3.0 to 4.2 did. That is faster (about 10%
        on a million points), but clusters can break into islands (#138).

        After fit_transform, kl_divergence_ holds the KL divergence of the
        embedding, as in sklearn.manifold.TSNE. It is measured against the
        symmetric P whether or not symmetric is set, so the two can be
        compared.
        """

        # Initialize the variables
        self.n_components = int(n_components)
        if self.n_components not in (1, 2, 3):
            raise ValueError('n_components has to be 1, 2 or 3.')
        self.precomputed = metric == 'precomputed'
        if metric in ('euclidean', 'L2', 'precomputed'):
            self.metric = 1
        elif metric == 'innerproduct':
            self.metric = 0
        # elif metric == 'L1':
        #     self.metric = 3
        # elif metric == 'LInf':
        #     self.metric = 4
        # elif metric == 'canberra':
        #     self.metric = 20
        # elif metric == 'braycurtis':
        #     self.metric = 5
        # elif metric == 'jensenshannon':
        #     self.metric = 6
        else:
            raise NotImplementedError(
                "Only the 'euclidean', 'innerproduct' and 'precomputed' metrics are currently supported.")
        if init not in ['random']:
            raise NotImplementedError("Non-Random initialization is not currently supported. "
                                      "Please use init='random' for now.")

        self.perplexity = float(perplexity)
        if isinstance(learning_rate, str):
            if learning_rate != 'auto':
                raise ValueError("learning_rate has to be a number or 'auto'.")
            self.learning_rate = 'auto'
        else:
            self.learning_rate = float(learning_rate)
        self.early_exaggeration = float(early_exaggeration)
        self.iterations = int(n_iter)
        self.iterations_no_progress = int(n_iter_without_progress)
        self.min_gradient_norm = float(min_grad_norm)
        self.init = init
        self.verbosity = int(verbose)
        if random_seed is not None:
            N.random.RandomState(random_seed)  # Raises if the seed is invalid
        self.random_seed = random_seed
        self.strict = (random_seed is not None) if strict is None else bool(strict)
        self.symmetric = bool(symmetric)
        self.kl_divergence_ = None

        # Initialize non-sklearn variables
        self.num_neighbors = int(num_neighbors)
        self.force_magnify_iters = int(force_magnify_iters)
        self.perplexity_search_epsilon = float(perplexity_epsilon)
        self.pre_exaggeration_momentum = float(pre_momentum)
        self.post_exaggeration_momentum = float(post_momentum)
        self.theta = float(theta)
        self.epssq = float(epssq)
        self.gpu_device = int(device)
        self.print_interval = int(print_interval)
        self.magnitude_factor = float(magnitude_factor)

        # Point dumping
        self.dump_file = str(dump_file)
        self.dump_points = bool(dump_points)
        self.dump_interval = int(dump_interval)

        # Viz
        self.use_interactive = bool(use_interactive)
        self.viz_server = str(viz_server)
        self.viz_timeout = int(viz_timeout)

        # Return style
        if return_style not in ['once', 'snapshots']:
            raise ValueError('Invalid return style...')
        elif return_style == 'once':
            self.return_style = 0
        elif return_style == 'snapshots':
            self.return_style = 1
        self.num_snapshots = int(num_snapshots)
        if self.return_style == 1 and self.num_snapshots < 2:
            raise ValueError("return_style='snapshots' needs num_snapshots >= 2.")

        # Build the hooks for the BH T-SNE library
        self._path = os.path.dirname(__file__)
        self._lib = _load_library(self._path)  # Load the ctypes library

        # Hook the BH T-SNE function. It returns 0, or 1 after writing an
        # error message.
        self._lib.pymodule_tsne.restype = c_int
        tsne_argtypes = TsneConfig(
            # An (n, n_components) array in Fortran order, or
            # (num_snapshots, n_components, n) in C order for snapshots: either
            # way each embedding is all the first coordinates, then all the
            # second coordinates, and so on.
            result=N.ctypeslib.ndpointer(N.float32, flags='ALIGNED, WRITEABLE'),
            points=N.ctypeslib.ndpointer(
                N.float32, ndim=2, flags='ALIGNED, CONTIGUOUS'),
            dims=POINTER(N.ctypeslib.c_intp),
            perplexity=c_float,
            learning_rate=c_float,
            early_exaggeration=c_float,
            magnitude_factor=c_float,
            num_neighbors=c_int,
            iterations=c_int,
            iterations_no_progress=c_int,
            force_magnify_iters=c_int,
            perplexity_search_epsilon=c_float,
            pre_exaggeration_momentum=c_float,
            post_exaggeration_momentum=c_float,
            theta=c_float,
            epssq=c_float,
            min_gradient_norm=c_float,
            initialization_type=c_int,
            preinit_data=N.ctypeslib.ndpointer(
                N.float32, ndim=2, flags='ALIGNED, F_CONTIGUOUS'),
            dump_points=c_bool,
            dump_file=N.ctypeslib.ndpointer(
                N.uint8, flags='ALIGNED, CONTIGUOUS'),
            dump_interval=c_int,
            use_interactive=c_bool,
            viz_server=N.ctypeslib.ndpointer(
                N.uint8, flags='ALIGNED, CONTIGUOUS'),
            viz_timeout=c_int,
            verbosity=c_int,
            print_interval=c_int,
            gpu_device=c_int,
            return_style=c_int,
            num_snapshots=c_int,
            distance_metric=c_int,
            strict=c_bool,
            symmetric=c_bool,
            num_components=c_int,
            knn_indices=ctypes.c_void_p,
            kl_divergence=N.ctypeslib.ndpointer(
                N.float32, ndim=1, flags='ALIGNED, C_CONTIGUOUS, WRITEABLE'),
            error_message=N.ctypeslib.ndpointer(
                N.uint8, ndim=1, flags='ALIGNED, C_CONTIGUOUS, WRITEABLE'),
            error_message_size=c_int,
        )

        self._lib.pymodule_tsne.argtypes = list(tsne_argtypes)

    def fit_transform(self, X, y=None):
        """Fit X into an embedded space and return that transformed output.

        Arguments:
            X {array} -- Input array, shape: (n_points, n_dimensions). With
                metric='precomputed', the distances between the points,
                shape (n_points, n_points): a dense array, or a scipy.sparse
                matrix that stores each point's distances to (at least)
                num_neighbors - 1 of its nearest neighbors.

        Keyword Arguments:
            y {None} -- The starting layout, shape (n_points, n_components)
                (default: {None})

        Returns:
            The embedding, shape (n_points, n_components). With
            return_style='snapshots', shape (num_snapshots, n_points,
            n_components): the embedding at evenly spaced iterations from the
            first, ending with the final embedding.
        """

        # Setup points/embedding requirements. With precomputed distances, the
        # library gets each point's nearest neighbors and squared distances
        # instead of the points, and skips its neighbor search.
        if self.precomputed:
            self._knn_indices, self.points = _precomputed_neighbors(X, self.num_neighbors)
            neighbors = self._knn_indices.shape[1] - 1
            if neighbors + 1 < min(self.num_neighbors, X.shape[0]):
                warnings.warn(
                    'The sparse distance matrix stores only %d neighbors for some points, so '
                    'num_neighbors=%d is used instead of %d.'
                    % (neighbors, neighbors + 1, self.num_neighbors), stacklevel=2)
        else:
            self._knn_indices = None
            self.points = N.require(X, N.float32, ['CONTIGUOUS', 'ALIGNED'])
            neighbors = min(self.num_neighbors, X.shape[0]) - 1

        # Each point's similarities spread over its num_neighbors - 1 nearest
        # other points (the first neighbor is the point itself). Spread evenly,
        # they have a perplexity of exactly that many, so a perplexity at least
        # that high cannot be reached, and every neighbor gets the same weight.
        if self.perplexity >= neighbors:
            warnings.warn(
                'perplexity=%g cannot be reached with %d neighbors per point, so all of them get '
                'the same weight. Use a lower perplexity, or num_neighbors of about '
                '3 * perplexity.' % (self.perplexity, neighbors), stacklevel=2)
        if self.return_style == 1:
            # The library writes num_snapshots embeddings, one after another.
            self._result = N.zeros((self.num_snapshots, self.n_components, X.shape[0]),
                                   dtype=N.float32)
        else:
            self._result = N.zeros((X.shape[0], self.n_components), dtype=N.float32, order='F')

        if y is not None and N.shape(y) != (X.shape[0], self.n_components):
            raise ValueError('The starting layout has shape %s; it has to be (%d, %d).'
                             % (N.shape(y), X.shape[0], self.n_components))

        # Handle Initialization
        if y is None and self.random_seed is not None:
            # The same Gaussian start as the library's own (initialization
            # type 1), drawn with NumPy's RandomState, whose stream does not
            # change between NumPy versions or platforms.
            self.initialization_type = 3
            start = 1e-4 * N.random.RandomState(self.random_seed).standard_normal(
                (X.shape[0], self.n_components))
            self.preinit_data = N.require(start, N.float32, ['F_CONTIGUOUS', 'ALIGNED'])
        elif y is None:
            self.initialization_type = 1
            self.preinit_data = N.require(N.zeros((1, 1)), N.float32, [
                                          'CONTIGUOUS', 'ALIGNED'])
        else:
            self.initialization_type = 3
            self.preinit_data = N.require(
                y, N.float32, ['F_CONTIGUOUS', 'ALIGNED'])

        # Handle dumping and viz strings
        self.dump_file_ = N.require(ord_string(self.dump_file), N.uint8, [
                                    'CONTIGUOUS', 'ALIGNED'])
        self.viz_server_ = N.require(ord_string(self.viz_server), N.uint8, [
                                     'CONTIGUOUS', 'ALIGNED'])

        self._kl_divergence = N.zeros(1, dtype=N.float32)
        self._error_message = N.zeros(4096, dtype=N.uint8)
        tsne_args = self._construct_tsne_args(self._result, self.points)

        if self._lib.pymodule_tsne(*tsne_args) != 0:
            message = self._error_message.tobytes().split(b'\0', 1)[0]
            raise RuntimeError('tsnecuda: ' + message.decode('utf-8', 'replace'))
        self.kl_divergence_ = float(self._kl_divergence[0])
        if self.return_style == 1:
            # Shape (num_snapshots, n_samples, n_components); the last is the
            # final embedding.
            self.embedding = N.ascontiguousarray(self._result.transpose(0, 2, 1))
        else:
            self.embedding = self._result
        return self.embedding

    def _learning_rate(self, n_points):
        if self.learning_rate == 'auto':
            return max(200.0, n_points / self.early_exaggeration)
        return self.learning_rate

    def _construct_tsne_args(self, result_array, input_array):
        tsne_args = TsneConfig(
            result=result_array,
            points=input_array,
            dims=input_array.ctypes.shape,
            perplexity=c_float(self.perplexity),
            learning_rate=c_float(self._learning_rate(input_array.shape[0])),
            early_exaggeration=c_float(self.early_exaggeration),
            magnitude_factor=c_float(self.magnitude_factor),
            num_neighbors=c_int(self.num_neighbors),
            iterations=c_int(self.iterations),
            iterations_no_progress=c_int(self.iterations_no_progress),
            force_magnify_iters=c_int(self.force_magnify_iters),
            perplexity_search_epsilon=c_float(self.perplexity_search_epsilon),
            pre_exaggeration_momentum=c_float(self.pre_exaggeration_momentum),
            post_exaggeration_momentum=c_float(
                self.post_exaggeration_momentum),
            theta=c_float(self.theta),
            epssq=c_float(self.epssq),
            min_gradient_norm=c_float(self.min_gradient_norm),
            initialization_type=c_int(self.initialization_type),
            preinit_data=self.preinit_data,
            dump_points=c_bool(self.dump_points),
            dump_file=ord_string(self.dump_file),
            dump_interval=c_int(self.dump_interval),
            use_interactive=c_bool(self.use_interactive),
            viz_server=ord_string(self.viz_server),
            viz_timeout=c_int(self.viz_timeout),
            verbosity=c_int(self.verbosity),
            print_interval=c_int(self.print_interval),
            gpu_device=c_int(self.gpu_device),
            return_style=c_int(self.return_style),
            num_snapshots=c_int(self.num_snapshots),
            distance_metric=c_int(self.metric),
            strict=c_bool(self.strict),
            symmetric=c_bool(self.symmetric),
            num_components=c_int(self.n_components),
            knn_indices=self._knn_indices.ctypes.data_as(ctypes.c_void_p) if self._knn_indices is not None else None,
            kl_divergence=self._kl_divergence,
            error_message=self._error_message,
            error_message_size=c_int(self._error_message.size),
        )

        return tsne_args
