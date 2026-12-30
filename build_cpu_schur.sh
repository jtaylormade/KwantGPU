#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
prefix="$PWD/env"
if [[ ! -f "$prefix/include/zmumps_c.h" ]]; then
    prefix="$PWD/.env"
fi
compiler="$PWD/compiler/bin/x86_64-conda-linux-gnu-gcc"
if [[ ! -x "$compiler" ]]; then
    compiler=cc
fi
"${CC:-$compiler}" -std=c11 -O3 -Wall -Wextra -fPIC -shared -Wl,-z,defs \
    -I"$prefix/include" cpu_schur.c -L"$prefix/lib" -lzmumps_seq \
    -Wl,-rpath,"$prefix/lib" -o libcpu_schur.so
