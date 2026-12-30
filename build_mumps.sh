#!/usr/bin/env bash
# Run from the directory containing the compiler and env prefixes.
set -eu
base=$PWD
export PATH="$base/compiler/bin:$PATH"
export PREFIX="$base/env"
export NV="$PREFIX/lib/python3.11/site-packages/nvidia"
export TOOLCHAIN=x86_64-conda-linux-gnu
cd MUMPS_5.9.2
cp Make.inc/Makefile.inc.generic.SEQ Makefile.inc
cat >> Makefile.inc <<'MAKE'
CC = $(TOOLCHAIN)-gcc
FC = $(TOOLCHAIN)-gfortran
FL = $(FC)
empty :=
space := $(empty) $(empty)
AR = $(TOOLCHAIN)-ar rcs$(space)
RANLIB = $(TOOLCHAIN)-ranlib
ORDERINGSF = -Dpord -Dmetis
IMETIS = -I$(PREFIX)/include
LMETIS = -L$(PREFIX)/lib -lmetis
OPTF = -O3 -fPIC -fallow-argument-mismatch -DUSE_GPU
OPTC = -O3 -fPIC -I. -DUSE_GPU -I$(NV)/cuda_runtime/include -I$(NV)/cuda_nvcc/include -I$(NV)/cublas/include -I$(NV)/cuda_cccl/include
MAKE
make -j4 prerequisites
make -j4 -C src z
cd "$base"
"$TOOLCHAIN-gcc" -O2 -fPIC -IMUMPS_5.9.2/include -c mumps_bridge.c -o mumps_bridge.o
"$TOOLCHAIN-gfortran" -shared -Wl,--exclude-libs,ALL -Wl,-z,defs -o libtransport.so \
    mumps_bridge.o -LMUMPS_5.9.2/lib -lzmumps -lcmumps -lmumps_common -lpord -lmpiseq \
    -L"$PREFIX/lib" -lmetis -llapack -lblas -lpthread \
    -L"$NV/cublas/lib" -l:libcublas.so.12 -L"$NV/cuda_runtime/lib" -l:libcudart.so.12 \
    -Wl,-rpath,"$PREFIX/lib:$NV/cublas/lib:$NV/cuda_runtime/lib"
