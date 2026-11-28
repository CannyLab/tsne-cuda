import os

from setuptools import Distribution, setup

# Get version from version.txt
with open('VERSION.txt', 'r') as vf:
    version = vf.read().strip()

# Other builds need FAISS and the CUDA libraries installed separately, for
# example from conda-forge.
install_requires = ['numpy>=1.14.1']
cmdclass = {}
distclass = Distribution
if os.environ.get('TSNECUDA_PIP_WHEEL') == '1':
    # The pip wheel (built with -DTSNECUDA_PIP_WHEEL=ON) links FAISS, BLAS and
    # the CUDA runtime into libtsnecuda, and takes cuBLAS, cuFFT and cuSPARSE
    # for CUDA 13 from NVIDIA's pip packages.
    install_requires += [
        'nvidia-cublas>=13.0,<14',
        'nvidia-cufft>=12.0,<13',
        'nvidia-cusparse>=12.6,<13',
    ]
    try:
        from setuptools.command.bdist_wheel import bdist_wheel
    except ImportError:  # setuptools < 70.1
        from wheel.bdist_wheel import bdist_wheel

    class BinaryDistribution(Distribution):
        # The package holds a native library, so it installs to platlib and
        # the wheel gets a platform tag.
        def has_ext_modules(self):
            return True

    class PlatformWheel(bdist_wheel):
        # libtsnecuda is loaded with ctypes, not as a Python extension, so one
        # wheel serves every Python 3 version: tag it py3-none-<platform>.
        def get_tag(self):
            return ('py3', 'none') + tuple(super().get_tag()[2:])

    distclass = BinaryDistribution
    cmdclass['bdist_wheel'] = PlatformWheel

setup(
    name='tsnecuda',
    version=version,
    author='Chan, David M., Huang, Forrest., Rao, Roshan.',
    author_email='davidchan@berkeley.edu',
    packages=['tsnecuda', 'tsnecuda.test'],
    package_data={'tsnecuda': ['libtsnecuda.so', 'libtsnecuda.dll']},
    scripts=[],
    url='https://github.com/CannyLab/tsne-cuda',
    license='LICENSE.txt',
    description='CUDA Implementation of T-SNE with Python bindings',
    long_description=open('README.txt').read(),
    long_description_content_type='text/x-rst',
    install_requires=install_requires,
    cmdclass=cmdclass,
    distclass=distclass,
    classifiers=[
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
        'Programming Language :: Python :: 3.13',
        'Programming Language :: Python :: 3.14',
        'Operating System :: POSIX :: Linux',
        'Operating System :: Microsoft :: Windows',
        'Environment :: GPU :: NVIDIA CUDA :: 13',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering :: Artificial Intelligence'
    ],
    keywords=[
        'TSNE',
        'CUDA',
        'Machine Learning',
        'AI'
    ]

)
