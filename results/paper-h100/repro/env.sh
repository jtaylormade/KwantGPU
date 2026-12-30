D=/scratch/zt1/project/cmtc/user/jrtaylo/jacob/kwantgpu-h100
export PY=$D/cenv/bin/python
export PYTHONPATH=$D/KwantGPU:$D/site
S=$D/site/nvidia
export LD_LIBRARY_PATH=$S/cuda_nvrtc/lib:$S/cuda_runtime/lib:$S/cusolver/lib:$S/cusparse/lib:$S/cu12/lib:$S/nvjitlink/lib:$S/cublas/lib:$S/cuda_nvcc/lib
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONNOUSERSITE=1
