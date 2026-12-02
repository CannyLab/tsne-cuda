# Check an installed tsnecuda wheel on a machine without a GPU: the library and
# every DLL or shared library it needs must load, from the wheel and from
# NVIDIA's pip packages. Prints the CUDA, BLAS and runtime libraries in use.
import os
import re
import sys

import psutil

import tsnecuda
from tsnecuda import TSNE

TSNE()  # loads libtsnecuda
print("tsnecuda", tsnecuda.__version__, "on Python", sys.version.split()[0])
# Every entry point TSNE.py calls has to be exported (on Linux, by
# libtsnecuda.version).
from tsnecuda.TSNE import _load_library
library = _load_library(os.path.dirname(tsnecuda.__file__))
for name in ("pymodule_tsne", "pymodule_repulsion", "pymodule_knn"):
    assert hasattr(library, name), name + " isn't exported"
pattern = re.compile(r"(tsnecuda|cublas|cufft|nvjitlink|cudart|openblas|"
                     r"gomp|vcomp|msvcp|vcruntime|libomp|faiss)", re.I)
paths = sorted({m.path for m in psutil.Process().memory_maps() if pattern.search(os.path.basename(m.path))})
for path in paths:
    print("  loaded:", path)
names = [os.path.basename(p).lower() for p in paths]
assert not any("faiss" in n or n.startswith("cudart") for n in names), "FAISS and the CUDA runtime should be linked in"
for lib in ("cublas", "cufft"):
    found = [p for p in paths if lib in os.path.basename(p).lower()]
    assert found and all(os.sep + "nvidia" + os.sep in p for p in found), (lib, found)
