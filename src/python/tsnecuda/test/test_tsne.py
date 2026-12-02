"""GPU tests of embedding quality.

Most tests check quality metrics rather than exact values: a run with a
random_seed is bitwise reproducible, but only on the same GPU model. They need
a GPU and scikit-learn. Run them with

    python -m pytest -v build/python/tsnecuda/test

TSNECUDA_TEST_BLOBS_N sets the size of the large clustering test (default
50000); lower it on GPUs with little memory.
"""
import json
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.datasets import load_digits, make_blobs  # noqa: E402
from sklearn.manifold import TSNE as SklearnTSNE, trustworthiness  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402
from sklearn.model_selection import cross_val_score  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from tsnecuda import TSNE  # noqa: E402
from tsnecuda.TSNE import _repulsion  # noqa: E402

TRUSTWORTHINESS_MIN = 0.97
KNN_ACCURACY_MIN = 0.95
SKLEARN_TRUSTWORTHINESS_GAP = 0.02
# The FFT grid's force error against exact sums: its boxes are 0.5 wide in
# 1D, 0.75 in 2D and 2 in 3D, chosen for speed.
REPULSION_ERROR_MAX = {1: 0.01, 2: 0.01, 3: 0.1}


def _digits():
    X, y = load_digits(return_X_y=True)
    return X.astype(np.float32), y


def _embed_digits():
    X, _ = _digits()
    return TSNE(perplexity=30, learning_rate=200, n_iter=1000,
                random_seed=0).fit_transform(X)


def _digits_metrics(Y):
    X, y = _digits()
    knn = KNeighborsClassifier(n_neighbors=10)
    return {
        "finite": bool(np.isfinite(Y).all()),
        "trustworthiness": float(trustworthiness(X, Y, n_neighbors=10)),
        "knn_accuracy": float(cross_val_score(knn, Y, y, cv=5).mean()),
    }


def _check_digits(metrics):
    assert metrics["finite"]
    assert metrics["trustworthiness"] >= TRUSTWORTHINESS_MIN, metrics
    assert metrics["knn_accuracy"] >= KNN_ACCURACY_MIN, metrics


def _blobs_ari(n_samples, num_neighbors=32):
    X, labels = make_blobs(n_samples=n_samples, centers=10, n_features=50,
                           cluster_std=2.0, random_state=0)
    Y = TSNE(num_neighbors=num_neighbors, random_seed=0).fit_transform(
        X.astype(np.float32))
    assert np.isfinite(Y).all()
    # KMeans can crash inside OpenBLAS when OpenMP starts a thread per core on
    # hosts with very many cores; a few threads are plenty for 2-D points.
    with threadpool_limits(limits=8):
        predicted = KMeans(n_clusters=10, n_init=10,
                           random_state=0).fit_predict(Y)
    return adjusted_rand_score(labels, predicted)


def _small_clusters_metrics(n_samples, n_features, num_neighbors):
    # Three blobs, each holding fewer points than num_neighbors.
    X, labels = make_blobs(n_samples=n_samples, centers=3,
                           n_features=n_features, random_state=0)
    Y = TSNE(num_neighbors=num_neighbors, random_seed=0).fit_transform(
        X.astype(np.float32))
    if not np.isfinite(Y).all():
        return {"finite": False, "ari": None}
    with threadpool_limits(limits=8):
        predicted = KMeans(n_clusters=3, n_init=10,
                           random_state=0).fit_predict(Y)
    return {"finite": True,
            "ari": float(adjusted_rand_score(labels, predicted))}


def _json_in_subprocess(expression, env_overrides=None):
    # Runs `expression` (using `t` for this module) in a fresh interpreter and
    # returns its JSON-encoded value. pytest may have put the package on
    # sys.path itself, so pass its parent directory to the child explicitly.
    env = dict(os.environ, **(env_overrides or {}))
    package_parent = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [package_parent, env.get("PYTHONPATH")]))
    code = ("import json; from tsnecuda.test import test_tsne as t; "
            "print(json.dumps(%s))" % expression)
    result = subprocess.run([sys.executable, "-c", code], env=env,
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def _digits_in_subprocess(env_overrides):
    # Kernel synchronization is read once per process, so environment
    # variants run in a fresh interpreter.
    return _json_in_subprocess("t._digits_metrics(t._embed_digits())",
                               env_overrides)


def test_random_points_finite():
    X = np.random.RandomState(0).random_sample((5000, 50))
    Y = TSNE().fit_transform(X)
    assert Y.shape == (5000, 2)
    assert np.isfinite(Y).all()


def test_digits_quality():
    _check_digits(_digits_metrics(_embed_digits()))


def test_digits_matches_sklearn():
    X, _ = _digits()
    ours = trustworthiness(X, _embed_digits(), n_neighbors=10)
    reference = trustworthiness(
        X, SklearnTSNE(perplexity=30, init="random", random_state=0)
        .fit_transform(X), n_neighbors=10)
    assert ours >= reference - SKLEARN_TRUSTWORTHINESS_GAP, (ours, reference)


def test_digits_quality_synchronized_kernels():
    _check_digits(_digits_in_subprocess({"TSNE_SYNC_KERNELS": "1"}))


def test_digits_quality_launch_overrides():
    _check_digits(_digits_in_subprocess({
        "TSNE_FFT_THREADS": "64",
        "TSNE_ATTR_THREADS": "256",
        "TSNE_REP_THREADS": "256",
        "TSNE_INTEG_THREADS": "256",
    }))


def test_blobs_clusters():
    n_samples = int(os.environ.get("TSNECUDA_TEST_BLOBS_N", "50000"))
    assert _blobs_ari(n_samples) >= 0.95


def test_blobs_clusters_cpu_neighbors():
    # 1024 or more neighbors takes the CPU FAISS search path. With fewer
    # points the probed cells can hold fewer than 1024 points, and FAISS then
    # pads the neighbor list with -1.
    assert _blobs_ari(10000, num_neighbors=1024) >= 0.9


@pytest.mark.parametrize("n_components", [1, 2, 3])
def test_random_seed_reproducible(n_components):
    # #44, #129: the same seed gives the same embedding, a different one not.
    X, _ = _digits()
    first = TSNE(n_components=n_components, perplexity=30, random_seed=7)
    a = first.fit_transform(X)
    second = TSNE(n_components=n_components, perplexity=30, random_seed=7)
    b = second.fit_transform(X)
    c = TSNE(n_components=n_components, perplexity=30, random_seed=8).fit_transform(X)
    assert np.array_equal(a, b)
    assert first.kl_divergence_ == second.kl_divergence_
    assert not np.array_equal(a, c)


def test_strict_with_initial_layout():
    # Runs from the same starting layout are identical.
    X, _ = _digits()
    start = np.asfortranarray(
        1e-4 * np.random.RandomState(0).standard_normal((X.shape[0], 2)),
        dtype=np.float32)
    a = TSNE(perplexity=30, strict=True).fit_transform(X, start.copy(order="F"))
    b = TSNE(perplexity=30, strict=True).fit_transform(X, start.copy(order="F"))
    assert np.array_equal(a, b)


def test_strict_off_with_seed():
    # strict has no effect since 4.3: every run adds up forces in a fixed
    # order. 30,000 points take the FFT path.
    _check_digits(_digits_metrics(TSNE(perplexity=30, random_seed=0,
                                       strict=False).fit_transform(_digits()[0])))
    X = make_blobs(n_samples=30000, n_features=20, centers=10, random_state=0)[0].astype(np.float32)
    a = TSNE(random_seed=1, strict=False).fit_transform(X)
    assert np.array_equal(a, TSNE(random_seed=1, strict=False).fit_transform(X))
    assert np.array_equal(a, TSNE(random_seed=1, strict=True).fit_transform(X))


def _reference_p(X, num_neighbors, perplexity):
    # P as tsnecuda computes it, exactly: Gaussian conditionals over the
    # num_neighbors - 1 nearest other points, symmetrized.
    n = X.shape[0]
    d2 = ((X[:, None, :].astype(np.float64) - X[None, :, :]) ** 2).sum(-1)
    P = np.zeros((n, n))
    for i in range(n):
        neighbors = np.argsort(d2[i])[:num_neighbors]
        neighbors = neighbors[neighbors != i][:num_neighbors - 1]
        d = d2[i, neighbors] / d2[i, neighbors].max()
        lo, hi, beta = 0.0, np.inf, 1.0
        for _ in range(200):
            p = np.exp(-beta * d)
            p /= p.sum()
            entropy = -(p * np.log(np.maximum(p, 1e-300))).sum()
            if abs(entropy - np.log(perplexity)) < 1e-10:
                break
            if entropy > np.log(perplexity):
                lo, beta = beta, beta * 2 if hi == np.inf else (beta + hi) / 2
            else:
                hi, beta = beta, (beta + lo) / 2
        P[i, neighbors] = p
    return (P + P.T) / (2 * n)


@pytest.mark.parametrize("n_components", [1, 2, 3])
def test_kl_divergence(n_components):
    # #75: kl_divergence_ is KL(P || Q) of the returned embedding. Q's
    # normalization comes from the FFT approximation, so allow 2%.
    X, _ = make_blobs(n_samples=1500, n_features=20, centers=6,
                      cluster_std=3.0, random_state=1)
    X = X.astype(np.float32)
    model = TSNE(n_components=n_components, num_neighbors=32, perplexity=10,
                 random_seed=0, perplexity_epsilon=1e-5)
    Y = model.fit_transform(X).astype(np.float64)
    P = _reference_p(X, 32, 10)
    W = 1.0 / (1.0 + ((Y[:, None, :] - Y[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(W, 0.0)
    Q = W / W.sum()
    nonzero = P > 0
    exact = (P[nonzero] * np.log(P[nonzero] / Q[nonzero])).sum()
    assert model.kl_divergence_ == pytest.approx(exact, rel=0.02)


def test_full_symmetric_p():
    # #138: both points of a one-way neighbor pair attract each other. With
    # only one of them pulled (3.0 to 4.2), digits reached a KL divergence of
    # about 1.30 with these settings and broke into tight islands.
    X, _ = _digits()
    model = TSNE(perplexity=50, num_neighbors=32, random_seed=0)
    with pytest.warns(UserWarning, match="cannot be reached"):
        model.fit_transform(X)
    assert model.kl_divergence_ < 1.2


@pytest.mark.parametrize("strict", [False, True])
def test_symmetric_off(strict):
    # symmetric=False pulls only one point of a one-way pair, as in 3.0 to
    # 4.2: still a usable embedding, but a higher KL divergence than the
    # default on the same start.
    X, _ = _digits()
    off = TSNE(perplexity=30, random_seed=0, strict=strict, symmetric=False)
    Y = off.fit_transform(X)
    _check_digits(_digits_metrics(Y))
    on = TSNE(perplexity=30, random_seed=0, strict=strict)
    on.fit_transform(X)
    assert on.kl_divergence_ < off.kl_divergence_
    if strict:
        again = TSNE(perplexity=30, random_seed=0, strict=True, symmetric=False)
        assert np.array_equal(again.fit_transform(X), Y)


def test_perplexity_warning():
    X, _ = _digits()
    with pytest.warns(UserWarning, match="cannot be reached"):
        TSNE(perplexity=40, num_neighbors=32, n_iter=10).fit_transform(X)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        TSNE(perplexity=10, num_neighbors=32, n_iter=10).fit_transform(X)


@pytest.mark.parametrize("n_components", [2, 3])
def test_snapshots(n_components):
    X, _ = _digits()
    snapshots = TSNE(n_components=n_components, perplexity=30, random_seed=3,
                     return_style="snapshots", num_snapshots=5).fit_transform(X)
    assert snapshots.shape == (5, X.shape[0], n_components)
    assert np.isfinite(snapshots).all()
    # The last snapshot is the embedding a normal run returns.
    final = TSNE(n_components=n_components, perplexity=30,
                 random_seed=3).fit_transform(X)
    assert np.array_equal(snapshots[-1], final)
    with pytest.raises(ValueError):
        TSNE(return_style="snapshots", num_snapshots=1)


def test_errors_raise():
    # Errors raise RuntimeError instead of ending the process (#124, #132).
    X, _ = _digits()
    with pytest.raises(RuntimeError, match="device 99"):
        TSNE(device=99).fit_transform(X)
    with pytest.raises(ValueError):
        TSNE(random_seed=-1)
    with pytest.raises(ValueError):
        TSNE(n_components=4)
    with pytest.raises(ValueError, match="starting layout"):
        TSNE(n_components=3).fit_transform(X, np.zeros((X.shape[0], 2), np.float32))
    assert np.isfinite(TSNE(perplexity=30).fit_transform(X)).all()


@pytest.mark.parametrize("n_components", [1, 3])
def test_n_components(n_components):
    # 1D (#118) and 3D (#71) embeddings, as good as scikit-learn's Barnes-Hut
    # t-SNE in the same dimensions.
    X, _ = _digits()
    Y = TSNE(n_components=n_components, perplexity=30,
             random_seed=0).fit_transform(X)
    assert Y.shape == (X.shape[0], n_components)
    assert np.isfinite(Y).all()
    ours = trustworthiness(X, Y, n_neighbors=10)
    reference = trustworthiness(
        X, SklearnTSNE(n_components=n_components, perplexity=30, init="random",
                       random_state=0).fit_transform(X), n_neighbors=10)
    assert ours >= reference - SKLEARN_TRUSTWORTHINESS_GAP, (ours, reference)


@pytest.mark.parametrize("n_components", [1, 2, 3])
def test_repulsion_matches_exact(n_components):
    # The FFT approximation of the repulsive forces and of Z, and the float
    # sums small inputs use, against sums over every pair of points in double,
    # on clusters spanning about 60 units.
    rng = np.random.RandomState(0)
    centers = rng.uniform(-30, 30, size=(10, n_components))
    Y = centers[rng.randint(0, 10, 4000)] + rng.normal(size=(4000, n_components))
    exact_forces, exact_z, _ = _repulsion(Y, method="exact")
    norm = np.linalg.norm(exact_forces)
    forces, z, _ = _repulsion(Y)
    assert np.linalg.norm(forces - exact_forces) / norm < REPULSION_ERROR_MAX[n_components]
    assert z == pytest.approx(exact_z, rel=2e-2 if n_components == 3 else 1e-3)
    forces, z, _ = _repulsion(Y, method="direct")
    assert np.linalg.norm(forces - exact_forces) / norm < 1e-5
    assert z == pytest.approx(exact_z, rel=1e-5)


def test_precomputed_distances():
    # metric='precomputed' (#109). Euclidean distances, squared as in
    # scikit-learn, give the same neighbors and P as metric='euclidean'.
    from sklearn.metrics import pairwise_distances
    from sklearn.neighbors import kneighbors_graph
    X, _ = _digits()
    model = TSNE(metric="precomputed", random_seed=0)
    Y = model.fit_transform(pairwise_distances(X))
    _check_digits(_digits_metrics(Y))
    reference = TSNE(random_seed=0)
    reference.fit_transform(X)
    assert model.kl_divergence_ == pytest.approx(reference.kl_divergence_, rel=0.02)

    # A sparse graph of each point's nearest neighbors
    graph = kneighbors_graph(X, 40, mode="distance")
    _check_digits(_digits_metrics(TSNE(metric="precomputed", random_seed=0).fit_transform(graph)))
    # With fewer neighbors stored than num_neighbors - 1, every point uses
    # that many.
    with pytest.warns(UserWarning, match="num_neighbors=16"):
        Y = TSNE(metric="precomputed", perplexity=5, random_seed=0).fit_transform(
            kneighbors_graph(X, 15, mode="distance"))
    assert np.isfinite(Y).all()


def test_precomputed_errors():
    from sklearn.metrics import pairwise_distances
    from sklearn.neighbors import kneighbors_graph
    X, _ = _digits()
    with pytest.raises(ValueError, match="square"):
        TSNE(metric="precomputed").fit_transform(X)
    D = pairwise_distances(X[:500])
    D[3, 4] = -1
    with pytest.raises(ValueError, match="non-negative"):
        TSNE(metric="precomputed").fit_transform(D)
    graph = kneighbors_graph(X[:500], 40, mode="distance").tolil()
    graph[7, :] = 0
    with pytest.raises(ValueError, match="point 7 has none"):
        TSNE(metric="precomputed").fit_transform(graph.tocsr())


def test_learning_rate_auto():
    assert TSNE()._learning_rate(1000) == 200
    assert TSNE()._learning_rate(120000) == 10000
    assert TSNE(early_exaggeration=4)._learning_rate(120000) == 30000
    assert TSNE(learning_rate=50)._learning_rate(120000) == 50
    with pytest.raises(ValueError):
        TSNE(learning_rate="fast")


@pytest.mark.parametrize("n_samples,n_features,num_neighbors", [
    (3000, 50, 1024),  # CPU FAISS search path
    (2000, 10, 1000),  # GPU FAISS search path
])
def test_clusters_smaller_than_num_neighbors(n_samples, n_features,
                                             num_neighbors):
    # The probed IVF cells hold fewer than num_neighbors points, so FAISS pads
    # the neighbor lists with -1. That used to fault the process (#143), so
    # run it in a subprocess.
    metrics = _json_in_subprocess("t._small_clusters_metrics(%d, %d, %d)" % (
        n_samples, n_features, num_neighbors))
    assert metrics["finite"], metrics
    assert metrics["ari"] >= 0.99, metrics
