#!/usr/bin/env bash
# Requires Cython 3, SciPy's Cython LAPACK declarations and a C compiler.
set -eu
cd "$(dirname "$0")"
python=env/bin/python
if [[ ! -x "$python" ]]; then python=.env/bin/python; fi
compiler=compiler/bin/x86_64-conda-linux-gnu-gcc
if [[ ! -x "$compiler" ]]; then compiler=cc; fi
include=$("$python" -c 'import sysconfig; print(sysconfig.get_path("include"))')
suffix=$("$python" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
"$python" -m cython -3 -o wire_lapack.c wire_lapack.pyx
"${CC:-$compiler}" -O3 -shared -fPIC -I"$include" wire_lapack.c -o "wire_lapack$suffix"
