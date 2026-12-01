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
     'num_snapshots', 'distance_metric', 'strict', 'symmetric', 'num_components', 'kl_divergence',
     'error_message', 'error_message_size'])


class TSNE(object):

    def __init__(self,
                 n_components=2,
                 perplexity=30.0,
                 early_exaggeration=12.0,
                 learning_rate=200.0,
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

        random_seed: an integer from 0 to 2**32 - 1, or None. With a seed,
        fit_transform starts from a random layout drawn from that seed, and
        (with strict on) repeated runs give the same embedding for the same
        data on the same GPU model, with the same tsnecuda and FAISS builds.
        With None, the starting layout is different on every run.

        strict: whether to add up forces in a fixed order, so that runs from
        the same starting layout give the same embedding. The default, None,
        turns it on when random_seed is set. Without it, the GPU adds forces
        in whatever order its threads run, which can be faster.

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
        if self.n_components != 2:
            raise NotImplementedError('The current fit-tsne implementation does not support '
                                      'projection into dimensions other than 2 for now.')
        if metric in ('euclidean', 'L2'):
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
                "Only 'euclidean' and 'innerproduct' metrics are currently supported.")
        if init not in ['random']:
            raise NotImplementedError("Non-Random initialization is not currently supported. "
                                      "Please use init='random' for now.")

        self.perplexity = float(perplexity)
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
            # An (n, 2) array in Fortran order, or (num_snapshots, 2, n) in C
            # order for snapshots: either way each embedding is all the x
            # coordinates, then all the y coordinates.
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
            X {array} -- Input array, shape: (n_points, n_dimensions)

        Keyword Arguments:
            y {None} -- The initialization to use for the T-SNE (default: {None})

        Returns:
            The embedding, shape (n_points, 2). With return_style='snapshots',
            shape (num_snapshots, n_points, 2): the embedding at evenly spaced
            iterations from the first, ending with the final embedding.
        """

        # Setup points/embedding requirements
        self.points = N.require(X, N.float32, ['CONTIGUOUS', 'ALIGNED'])

        # Each point's similarities spread over its num_neighbors - 1 nearest
        # other points (the first neighbor is the point itself). Spread evenly,
        # they have a perplexity of exactly that many, so a perplexity at least
        # that high cannot be reached, and every neighbor gets the same weight.
        neighbors = min(self.num_neighbors, X.shape[0]) - 1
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
            # Shape (num_snapshots, n_samples, 2); the last is the final embedding.
            self.embedding = N.ascontiguousarray(self._result.transpose(0, 2, 1))
        else:
            self.embedding = self._result
        return self.embedding

    def _construct_tsne_args(self, result_array, input_array):
        tsne_args = TsneConfig(
            result=result_array,
            points=input_array,
            dims=input_array.ctypes.shape,
            perplexity=c_float(self.perplexity),
            learning_rate=c_float(self.learning_rate),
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
            kl_divergence=self._kl_divergence,
            error_message=self._error_message,
            error_message_size=c_int(self._error_message.size),
        )

        return tsne_args
