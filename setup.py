"""Optional native contact kernel for a preconfigured Cython/SciPy environment."""
import os

from setuptools import Extension, setup

extensions = []
if os.environ.get("KWANTGPU_BUILD_LAPACK") == "1":
    from Cython.Build import cythonize

    extensions = cythonize([Extension("_kwantgpu.wire_lapack", ["wire_lapack.pyx"])],
                           build_dir="build/cython", language_level=3)
setup(ext_modules=extensions)
