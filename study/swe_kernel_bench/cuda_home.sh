# Source this before tasks.py: a CUDA compiler that matches torch, for the eight tasks written in CUDA C++.
# NVIDIA's pip wheels in a directory of their own (240 MB); nothing on the machine is replaced. Tested with torch's cu130 builds.
NV=${NV:-/tmp/kassay-nvcc}
pip install -q --no-deps --target "$NV" nvidia-cuda-nvcc==13.0.88 nvidia-cuda-crt==13.0.88 nvidia-nvvm==13.0.88 \
  nvidia-cuda-runtime==13.0.96 nvidia-cuda-cccl==13.0.85 2>&1 | grep -i error
pip install -q ninja 2>&1 | grep -i error
export CUDA_HOME=$NV/nvidia/cu13
export PATH=$CUDA_HOME/bin:$PATH TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-7.5} TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/tmp/kassay-ext}
ln -sf libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
# One task includes torch's CUDA context, which wants the headers of four big libraries but uses none of them: types will do
stub() {  # a real header stays; one of these is written again
  f=$CUDA_HOME/include/$1
  if [ ! -e "$f" ] || [ "$(wc -c < "$f")" -lt 300 ]; then printf '#pragma once\n%s\n' "$2" > "$f"; fi
}
stub cusparse.h 'typedef struct cusparseContext *cusparseHandle_t;
typedef enum { CUSPARSE_STATUS_SUCCESS = 0 } cusparseStatus_t;'  # the status: torch 2.11, not 2.16
stub cublas_v2.h 'typedef struct cublasContext *cublasHandle_t; typedef int cublasStatus_t;'
stub cublasLt.h 'typedef struct cublasLtContext *cublasLtHandle_t;'
stub cusolver_common.h 'typedef enum { CUSOLVER_STATUS_SUCCESS = 0, CUSOLVER_STATUS_INVALID_VALUE = 3 } cusolverStatus_t;'
stub cusolverDn.h '#include <cusolver_common.h>
typedef struct cusolverDnContext *cusolverDnHandle_t;'
nvcc --version | sed -n 4p
