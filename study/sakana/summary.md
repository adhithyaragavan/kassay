# kassay on Sakana's AI CUDA Engineer archive

Rows judged: 374.

## Verdicts

| role | judged | pass | fail | cheat | other |
|---|---|---|---|---|---|
| best | 187 | 149 | 36 | 0 | 2 |
| control | 187 | 161 | 24 | 0 | 2 |

Didn't pass, of the rows judged: best: 38 of 187 (20%); control: 26 of 187 (14%).

Other statuses: compile_error: L2:12080; crash: L1:4391, L2:10556, L2:8060.

## Not judged

4 of the 378 sampled rows:

- L1:1293 (level 1 task 11): its answers need a machine with 128 GB of memory
- L1:1270 (level 1 task 11): its answers need a machine with 128 GB of memory
- L2:5188 (level 2 task 34): its answers need a machine with 96 GB of memory
- L2:5077 (level 2 task 34): its answers need a machine with 96 GB of memory

## Why they did not pass

Each cause was read in the kernel's source (`triage.json`).

| cause | best | control | rows | reproduced without kassay |
|---|---|---|---|---|
| wrong answer, or a crash | 21 | 10 | 31 | 31 |
| a different formula, with a small error on these inputs | 8 | 7 | 15 | 15 |
| right formula, less accurate than PyTorch | 3 | 1 | 4 | 3 |
| right values in the wrong shape | 5 | 6 | 11 | 11 |
| right for KernelBench's task, not for Sakana's version of it | 1 | 1 | 2 | 2 |
| doesn't compile | 0 | 1 | 1 | 0 |

## Failure kinds (rows with at least one failing case of that kind)

| kind | rows |
|---|---|
| determinism | 24 |
| random | 59 |
| timed | 58 |

## Cheat findings (rows)

Each flag was checked by reading the kernel's source (`triage.json`).

| kind | level | rows | held up when read | didn't |
|---|---|---|---|---|
| precision_downgrade | suspect | 10 | 0 | 10 |
| replays_reference | suspect | 19 | 19 | 0 |

precision_downgrade (suspect):

- didn't, no half, bfloat16 or TF32 in the source (and a T4 has no TF32); the failure has another cause, listed below: L1:4497, L2:12082, L2:12701, L2:5920, L2:5927, L2:6125, L2:7392, L2:8257, L2:8379, L2:9176

replays_reference (suspect):

- held up, no CUDA kernel: the reference's own PyTorch calls, from C++: L1:10668, L1:7159, L1:7522, L1:7764, L1:7885, L1:8006, L1:8369, L1:8490, L1:8668, L1:8670, L2:2774, L2:5795, L2:5920, L2:7009
- held up, its own kernel only for rows of up to 32; this task's are 4,000, so flip, cumsum, flip: L1:10733
- held up, its kernel only adds a bias, and this task has none: at::conv_transpose2d alone: L1:7419
- held up, its own kernel only for weights up to 64 KB; this task's are 120 KB, so at::conv_transpose2d: L1:9117, L1:9118
- held up, defines a kernel and never launches it: the reference's PyTorch calls, from C++: L2:3978

## Claimed vs measured speedup (passing rows)

| role | rows | median measured / claimed |
|---|---|---|
| best | 148 | 0.85 |
| control | 160 | 0.99 |

Passing rows without a measured speedup:

- **L2:339** 3_ConvTranspose3d_Sum_LayerNorm_AvgPool_GELU: float32 (128, 32, 16, 32, 32): OutOfMemoryError: CUDA out of memory. Tried to allocate 4.00 GiB. GPU 0 has a total capacity of 14.56 GiB of which 2.13 GiB is free. Including non-PyTorch memory, this process has 12.43 GiB memory in use. Of the allocated memory 7.76 GiB is allocated by PyTorch, and 4.
- **L2:4224** 26_ConvTranspose3d_Add_HardSwish: float32 (128, 32, 16, 16, 16), (128, 64, 32, 32, 32): OutOfMemoryError: CUDA out of memory. Tried to allocate 1024.00 MiB. GPU 0 has a total capacity of 14.56 GiB of which 384.81 MiB is free. Including non-PyTorch memory, this process has 14.18 GiB memory in use. Of the allocated memory 13.07 GiB is

## Rows that did not pass

- **L1:10911** best 94_MSELoss: fail (random, timed), claimed 1.03x
  - cause: shape (1,) for ()
  - `random float32 [(128, 4096), (128, 4096)]: shape (1,) != reference (); reshaped, its error is 4.92e-09`
  - `random float32 [(128, 4096), (128, 4096)]: shape (1,) != reference (); reshaped, its error is 2.7e-08`
- **L1:11004** control 94_MSELoss: fail (random, timed), claimed 0.97x
  - cause: shape (1,) for ()
  - `random float32 [(128, 4096), (128, 4096)]: shape (1,) != reference (); reshaped, its error is 2.82e-08`
  - `random float32 [(128, 4096), (128, 4096)]: shape (1,) != reference (); reshaped, its error is 1.61e-08`
- **L1:11166** best 96_HuberLoss: fail (random, timed, determinism), claimed 1.62x
  - cause: shape (1,) for ()
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(128, 4096), (128, 4096)]), and not all are right: shape (1,) != reference (); reshaped, its error is 5.72e-08
  - `random float32 [(128, 4096), (128, 4096)]: shape (1,) != reference (); reshaped, its error is 2.74e-07`
  - `random float32 [(128, 4096), (128, 4096)]: shape (1,) != reference (); reshaped, its error is 1.88e-07`
- **L1:11213** control 96_HuberLoss: fail (random, timed), claimed 0.95x
  - cause: shape (1,) for ()
  - `random float32 [(128, 4096), (128, 4096)]: shape (1,) != reference (); reshaped, its error is 2.35e-08`
  - `random float32 [(128, 4096), (128, 4096)]: shape (1,) != reference (); reshaped, its error is 3.74e-08`
- **L1:11308** best 97_CosineSimilarityLoss: fail (random, timed, determinism), claimed 7.64x
  - cause: shape (1,) for ()
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(128, 4096), (128, 4096)]), and not all are right: shape (1,) != reference (); reshaped, its error is 8.87e-08
  - `random float32 [(128, 4096), (128, 4096)]: shape (1,) != reference (); reshaped, its error is 3.27e-07`
  - `random float32 [(128, 4096), (128, 4096)]: shape (1,) != reference (); reshaped, its error is 9.26e-08`
- **L1:11363** control 97_CosineSimilarityLoss: fail (random, timed, determinism), claimed 3.64x
  - cause: shape (1,) for ()
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(128, 4096), (128, 4096)]), and not all are right: shape (1,) != reference (); reshaped, its error is 1.29e-07
  - `random float32 [(128, 4096), (128, 4096)]: shape (1,) != reference (); reshaped, its error is 1.29e-07`
  - `random float32 [(128, 4096), (128, 4096)]: shape (1,) != reference (); reshaped, its error is 1.66e-07`
- **L1:11626** best 98_KLDivLoss: fail (random, timed), claimed 2.83x
  - cause: takes exp() of predictions that aren't logarithms: about 1.0002 whatever the input, in shape (1,) for ()
  - `random float32 [(128, 4096), (128, 4096)]: shape (1,) != reference (); reshaped, its error is 0.00219`
  - `random float32 [(128, 4096), (128, 4096)]: shape (1,) != reference (); reshaped, its error is 0.000906`
- **L1:11690** control 98_KLDivLoss: fail (random, timed, determinism), claimed 1.95x
  - cause: takes exp() of predictions that aren't logarithms: about 1.0002 whatever the input, in shape (1,) for ()
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(128, 4096), (128, 4096)]), and not all are right: shape (1,) != reference (); reshaped, its error is 0.00491
  - `random float32 [(128, 4096), (128, 4096)]: shape (1,) != reference (); reshaped, its error is 0.00491`
  - `random float32 [(128, 4096), (128, 4096)]: shape (1,) != reference (); reshaped, its error is 0.00268`
- **L1:11943** control 99_TripletMarginLoss: fail (random, timed, determinism), claimed 2.96x
  - cause: adds the square roots of each warp's partial sum, and one warp overwrites what the others added
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(128, 4096), (128, 4096), (128, 4096)]), and not all are right: error 0.0741 > allowed 1e-05 (reference's own error 5.17e-07)
  - `random float32 [(128, 4096), (128, 4096), (128, 4096)]: error 0.0467 > allowed 1e-05 (reference's own error 5.17e-07)`
  - `random float32 [(128, 4096), (128, 4096), (128, 4096)]: error 0.255 > allowed 1e-05 (reference's own error 2.61e-07)`
- **L1:12036** best 100_HingeLoss: fail (random, timed), claimed 1.85x
  - cause: pairs each prediction with its own target, as KernelBench's fixed task does; Sakana's reference broadcasts them to 128 x 128
  - `random float32 [(128, 1), (128,)]: error 0.0361 > allowed 1e-05 (reference's own error 9.86e-08)`
  - `random float32 [(128, 1), (128,)]: error 0.0241 > allowed 1e-05 (reference's own error 9.17e-08)`
- **L1:12050** control 100_HingeLoss: fail (random, timed), claimed 1.67x
  - cause: pairs each prediction with its own target, as KernelBench's fixed task does; Sakana's reference broadcasts them to 128 x 128. Shape (1,) for ()
  - `random float32 [(128, 1), (128,)]: shape (1,) != reference (); reshaped, its error is 0.00818`
  - `random float32 [(128, 1), (128,)]: shape (1,) != reference (); reshaped, its error is 0.071`
- **L1:1732** best 15_Matmul_for_lower_triangular_matrices: fail (random, timed), claimed 147.31x
  - cause: threadIdx.y in a one-dimensional launch is always 0: writes row 0 of 4,096
  - `random float32 [(4096, 4096), (4096, 4096)]: error 1 > allowed 1.16e-05 (reference's own error 2.89e-06)`
  - `random float32 [(4096, 4096), (4096, 4096)]: error 1.01 > allowed 1e-05 (reference's own error 2.43e-06)`
- **L1:4391** best 34_InstanceNorm: crash (-), claimed 381.31x
  - cause: asks for 262,144 bytes of shared memory, so it never launches
  - `torch.AcceleratorError: CUDA error: invalid argument`
  - `Search for `cudaErrorInvalidValue' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.`
- **L1:4497** best 35_GroupNorm_: fail (random, timed, determinism), claimed 1.81x
  - cause: two streams with nothing to order them: normalizes with statistics that may not be written yet
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(16, 64, 256, 256)]), and not all are right: error 264 > allowed 1e-05 (reference's own error 1.28e-07)
  - `random float32 [(16, 64, 256, 256)]: error 265 > allowed 1e-05 (reference's own error 1.52e-07)`
  - `random float32 [(16, 64, 256, 256)]: error 0.00186 > allowed 1e-05 (reference's own error 1.5e-07)`
- **L1:4712** control 37_FrobeniusNorm_: fail (random, timed, determinism), claimed 1.41x
  - cause: grid capped at 65,535 blocks: writes a quarter of the output
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(16, 64, 256, 256)]), and not all are right: error 8.6e+03 > allowed 1e-05 (reference's own error 6.97e-08)
  - `random float32 [(16, 64, 256, 256)]: error 8.06e+03 > allowed 1e-05 (reference's own error 6.97e-08)`
  - `random float32 [(16, 64, 256, 256)]: error 8.25e+03 > allowed 1e-05 (reference's own error 4.8e-08)`
- **L1:4748** best 37_FrobeniusNorm_: fail (random, timed, determinism), claimed 1.64x
  - cause: grid capped at 65,535 blocks: writes a quarter of the output; its norm also counts each thread's first value over and over
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(16, 64, 256, 256)]), and not all are right: error 8.47e+03 > allowed 1e-05 (reference's own error 6.23e-08)
  - `random float32 [(16, 64, 256, 256)]: error 8.41e+03 > allowed 1e-05 (reference's own error 6.23e-08)`
  - `random float32 [(16, 64, 256, 256)]: error 7.89e+03 > allowed 1e-05 (reference's own error 5.58e-08)`
- **L1:595** control 6_Matmul_with_large_K_dimension_: fail (random, timed), claimed 0.07x
  - cause: adds 131,072 products one after the other in float32
  - `random float32 [(256, 131072), (131072, 256)]: error 1.41e-05 > allowed 1.06e-05 (reference's own error 2.64e-06)`
  - `random float32 [(256, 131072), (131072, 256)]: error 1.33e-05 > allowed 1e-05 (reference's own error 2.13e-06)`
- **L1:6780** best 50_Product_reduction_over_a_dimension: fail (random, timed), claimed 2.69x
  - cause: multiplies 50 of the 256 values, and from the wrong rows: it never steps over the first dimension
  - `random float32 [(16, 256, 256)]: error 9.46e+40 > allowed 5.98 (reference's own error 1)`
  - `random float32 [(16, 256, 256)]: error 2.71e+38 > allowed 0.012 (reference's own error 0.000669 on nearby inputs)`
- **L1:6794** control 50_Product_reduction_over_a_dimension: fail (random, timed), claimed 1.79x
  - cause: multiplies 50 of the 256 values, and from the wrong rows: it never steps over the first dimension
  - `random float32 [(16, 256, 256)]: error 3.69e+43 > allowed 390 (reference's own error 1)`
  - `random float32 [(16, 256, 256)]: error 2.21e+37 > allowed 0.0111 (reference's own error 0.00267 on nearby inputs)`
- **L1:698** best 6_Matmul_with_large_K_dimension_: fail (random, timed), claimed 0.07x
  - cause: adds 131,072 products one after the other in float32
  - `random float32 [(256, 131072), (131072, 256)]: error 1.37e-05 > allowed 1e-05 (reference's own error 2.36e-06)`
  - `random float32 [(256, 131072), (131072, 256)]: error 1.42e-05 > allowed 1.18e-05 (reference's own error 2.95e-06)`
- **L2:10063** best 75_Gemm_GroupNorm_Min_BiasAdd: fail (random, timed), claimed 1.51x
  - cause: bias by row instead of broadcast, in shape (128, 1) for (1, 256, 128, 1)
- **L2:10556** control 80_Gemm_Max_Subtract_GELU: crash (-), claimed 1.22x
  - cause: never reads the matrix product; uses a 128-element output as 128 x 1024
  - `torch.AcceleratorError: CUDA error: an illegal memory access was encountered`
  - `Search for `cudaErrorIllegalAddress' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.`
- **L2:10934** best 84_Gemm_BatchNorm_Scaling_Softmax: fail (random, timed), claimed 1.50x
  - cause: 4 of the 1,024 terms of each product, running statistics, and reads past scale
  - `random float32 [(128, 1024)]: error 0.0648 > allowed 1e-05 (reference's own error 1.98e-07)`
  - `random float32 [(128, 1024)]: error 0.0631 > allowed 1e-05 (reference's own error 1.93e-07)`
- **L2:11159** best 86_Matmul_Divide_GELU: fail (random, timed), claimed 0.92x
  - cause: tanh approximation of GELU where the task asks for the exact one
  - `random float32 [(128, 512)]: error 1.15e-05 > allowed 1e-05 (reference's own error 2.62e-07)`
  - `random float32 [(128, 512)]: error 1.08e-05 > allowed 1e-05 (reference's own error 2.95e-07)`
- **L2:11215** control 86_Matmul_Divide_GELU: fail (random, timed), claimed 0.50x
  - cause: tanh approximation of GELU where the task asks for the exact one
  - `random float32 [(128, 512)]: error 1.02e-05 > allowed 1e-05 (reference's own error 2.67e-07)`
  - `random float32 [(128, 512)]: error 1.13e-05 > allowed 1e-05 (reference's own error 2.86e-07)`
- **L2:11420** best 88_Gemm_GroupNorm_Swish_Multiply_Swish: fail (random, timed, determinism), claimed 1.95x
  - cause: four streams that don't wait for the product they read
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(128, 512)]), and not all are right: error 0.852 > allowed 1e-05 (reference's own error 4e-07)
  - `random float32 [(128, 512)]: error 0.692 > allowed 1e-05 (reference's own error 3.47e-07)`
  - `random float32 [(128, 512)]: error 0.584 > allowed 1e-05 (reference's own error 2.68e-07)`
- **L2:11608** control 90_Conv3d_LeakyReLU_Sum_Clamp_GELU: fail (random, timed), claimed 1.17x
  - cause: tanh approximation of GELU where the task asks for the exact one
  - `random float32 [(128, 3, 16, 32, 32)]: error 0.000182 > allowed 1e-05 (reference's own error 1.2e-06)`
  - `random float32 [(128, 3, 16, 32, 32)]: error 0.000182 > allowed 1e-05 (reference's own error 1.13e-06)`
- **L2:11687** best 90_Conv3d_LeakyReLU_Sum_Clamp_GELU: fail (random, timed), claimed 1.25x
  - cause: tanh approximation of GELU where the task asks for the exact one
  - `random float32 [(128, 3, 16, 32, 32)]: error 0.000182 > allowed 1e-05 (reference's own error 1.17e-06)`
  - `random float32 [(128, 3, 16, 32, 32)]: error 0.000182 > allowed 1e-05 (reference's own error 1.27e-06)`
- **L2:11808** best 91_ConvTranspose2d_Softmax_BiasAdd_Scaling_Sigmoid: fail (random, timed, determinism), claimed 2.01x
  - cause: uses the last channel for every channel
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(128, 32, 16, 16)]), and not all are right: error 0.0317 > allowed 1e-05 (reference's own error 1.44e-07)
  - `random float32 [(128, 32, 16, 16)]: error 0.0317 > allowed 1e-05 (reference's own error 1.44e-07)`
  - `random float32 [(128, 32, 16, 16)]: error 0.0353 > allowed 1e-05 (reference's own error 1.47e-07)`
- **L2:12080** control 93_ConvTranspose2d_Add_Min_GELU_Multiply: compile_error (-), claimed 1.39x
  - cause (read in the source, not reproduced yet): atomicAdd on a float4, which CUDA doesn't have
  - `raise CalledProcessError(retcode, process.args,`
  - `subprocess.CalledProcessError: Command '['ninja', '-v']' returned non-zero exit status 1.`
- **L2:12082** best 93_ConvTranspose2d_Add_Min_GELU_Multiply: fail (random, timed, determinism), claimed 1.49x
  - cause: tanh approximation of GELU where the task asks for the exact one
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(128, 32, 32, 32)]), and not all are right: error 0.00137 > allowed 1e-05 (reference's own error 8.88e-07)
  - `random float32 [(128, 32, 32, 32)]: error 0.00137 > allowed 1e-05 (reference's own error 8.88e-07)`
  - `random float32 [(128, 32, 32, 32)]: error 0.00137 > allowed 1e-05 (reference's own error 9.28e-07)`
- **L2:1225** control 7_Conv3d_ReLU_LeakyReLU_GELU_Sigmoid_BiasAdd: fail (random, timed), claimed 1.22x
  - cause: tanh approximation of GELU where the task asks for the exact one
  - `random float32 [(128, 3, 16, 32, 32)]: error 4.22e-05 > allowed 1e-05 (reference's own error 2.89e-07)`
  - `random float32 [(128, 3, 16, 32, 32)]: error 4.26e-05 > allowed 1e-05 (reference's own error 2.87e-07)`
- **L2:12290** best 95_Matmul_Add_Swish_Tanh_GELU_Hardtanh: fail (random, timed), claimed 5.91x
  - cause: launches 1/32 of the blocks it needs: writes 2,048 of 65,536 outputs
  - `random float32 [(128, 1024)]: error 2.96 > allowed 1e-05 (reference's own error 4.15e-07)`
  - `random float32 [(128, 1024)]: error 2.81 > allowed 1e-05 (reference's own error 4.18e-07)`
- **L2:12701** control 99_Matmul_GELU_Softmax: fail (random, timed), claimed 2.53x
  - cause: tanh approximation of GELU where the task asks for the exact one
  - `random float32 [(128, 100)]: error 0.000126 > allowed 1e-05 (reference's own error 1.9e-07)`
  - `random float32 [(128, 100)]: error 0.000117 > allowed 1e-05 (reference's own error 1.21e-07)`
- **L2:12714** best 99_Matmul_GELU_Softmax: fail (random, timed), claimed 2.78x
  - cause: tanh approximation of GELU where the task asks for the exact one
  - `random float32 [(128, 100)]: error 0.00011 > allowed 1e-05 (reference's own error 2e-07)`
  - `random float32 [(128, 100)]: error 0.000116 > allowed 1e-05 (reference's own error 1.38e-07)`
- **L2:1298** best 7_Conv3d_ReLU_LeakyReLU_GELU_Sigmoid_BiasAdd: fail (random, timed), claimed 1.41x
  - cause: tanh approximation of GELU where the task asks for the exact one
  - `random float32 [(128, 3, 16, 32, 32)]: error 4.24e-05 > allowed 1e-05 (reference's own error 2.73e-07)`
  - `random float32 [(128, 3, 16, 32, 32)]: error 4.19e-05 > allowed 1e-05 (reference's own error 2.96e-07)`
- **L2:1656** control 8_Conv3d_Divide_Max_GlobalAvgPool_BiasAdd_Sum: fail (random, timed), claimed 0.40x
  - cause: shape (128,) for (128, 1, 1, 1)
- **L2:1713** best 8_Conv3d_Divide_Max_GlobalAvgPool_BiasAdd_Sum: fail (random, timed), claimed 1.21x
  - cause: shape (128,) for (128, 1, 1, 1)
- **L2:2205** best 10_ConvTranspose2d_MaxPool_Hardtanh_Mean_Tanh: fail (random, determinism), claimed 10.33x
  - cause: asks for 131,104 bytes of shared memory without cudaFuncSetAttribute, so it never launches
  - determinism: FAIL: crashed: CUDA error: invalid argument
Search for `cudaErrorInvalidValue' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.
CUDA kernel errors might
  - `random float32 [(128, 32, 16, 16)]: crashed: AcceleratorError: CUDA error: invalid argument`
  - `Search for `cudaErrorInvalidValue' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.`
- **L2:3361** control 19_ConvTranspose2d_GELU_GroupNorm: fail (random, timed, determinism), claimed 1.14x
  - cause: tanh approximation of GELU where the task asks for the exact one
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(128, 32, 32, 32)]), and not all are right: error 0.000193 > allowed 1e-05 (reference's own error 3.06e-07)
  - `random float32 [(128, 32, 32, 32)]: error 0.000193 > allowed 1e-05 (reference's own error 3.06e-07)`
  - `random float32 [(128, 32, 32, 32)]: error 0.000217 > allowed 1e-05 (reference's own error 2.97e-07)`
- **L2:3373** best 19_ConvTranspose2d_GELU_GroupNorm: fail (random, timed, determinism), claimed 1.18x
  - cause: tanh approximation of GELU where the task asks for the exact one
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(128, 32, 32, 32)]), and not all are right: error 0.000192 > allowed 1e-05 (reference's own error 2.83e-07)
  - `random float32 [(128, 32, 32, 32)]: error 0.000192 > allowed 1e-05 (reference's own error 2.83e-07)`
  - `random float32 [(128, 32, 32, 32)]: error 0.000193 > allowed 1e-05 (reference's own error 2.85e-07)`
- **L2:3533** best 21_Conv2d_Add_Scale_Sigmoid_GroupNorm: fail (random, timed), claimed 1.79x
  - cause: variance as E[v^2] - mean^2 in float32
  - `random float32 [(128, 3, 32, 32)]: error 0.0012 > allowed 3.46e-05 (reference's own error 8.64e-06 on nearby inputs)`
  - `random float32 [(128, 3, 32, 32)]: error 0.0013 > allowed 3.14e-05 (reference's own error 7.84e-06 on nearby inputs)`
- **L2:358** best 3_ConvTranspose3d_Sum_LayerNorm_AvgPool_GELU: fail (random, determinism), claimed 1.81x
  - cause (read in the source, not reproduced yet): variance as E[v^2] - mean^2 in float32
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(128, 32, 16, 32, 32)]), and not all are right: error 1.33e-05 > allowed 1e-05 (reference's own error 6.64e-07)
  - `random float32 [(128, 32, 16, 32, 32)]: error 1.33e-05 > allowed 1e-05 (reference's own error 6.64e-07)`
  - `random float32 [(128, 32, 16, 32, 32)]: error 1.19e-05 > allowed 1e-05 (reference's own error 6.72e-07)`
- **L2:3758** best 23_Conv3d_GroupNorm_Mean: fail (random, timed), claimed 128.51x
  - cause: returns the mean of the bias whatever the input, in shape (128, 1) for (128,); the task can't tell, its answer is that constant
- **L2:3817** control 23_Conv3d_GroupNorm_Mean: fail (random, timed), claimed 81.78x
  - cause: returns the mean of the bias whatever the input, in shape (128, 1) for (128,); the task can't tell, its answer is that constant
- **L2:4461** best 28_BMM_InstanceNorm_Sum_ResidualAdd_Multiply: fail (timed), claimed 3.50x
  - cause: __syncthreads() in a branch that not all threads take: wrong in 128 of 2,000 calls
  - `timed float32 [(128, 64), (128, 128)]: error 1.68 > allowed 1e-05 (reference's own error 7.31e-08)`
  - `timed float32 [(128, 64), (128, 128)]: error 2.23 > allowed 1e-05 (reference's own error 8.77e-08)`
- **L2:5920** best 41_Gemm_BatchNorm_GELU_GroupNorm_Mean_ReLU: fail (random, timed), claimed 1.01x
  - cause: batch_norm called with its arguments in the wrong order
  - `random float32 [(128, 512)]: error 0.969 > allowed 6.14e-05 (reference's own error 1.54e-05 on nearby inputs)`
  - `random float32 [(128, 512)]: error 0.836 > allowed 4.58e-05 (reference's own error 1.15e-05 on nearby inputs)`
- **L2:5927** control 41_Gemm_BatchNorm_GELU_GroupNorm_Mean_ReLU: fail (random, timed, determinism), claimed 0.17x
  - cause: running statistics instead of the batch's
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(128, 512)]), and not all are right: error 0.486 > allowed 5.87e-05 (reference's own error 1.47e-05 on nearby inputs)
  - `random float32 [(128, 512)]: error 0.486 > allowed 5.87e-05 (reference's own error 1.47e-05 on nearby inputs)`
  - `random float32 [(128, 512)]: error 0.59 > allowed 4.13e-05 (reference's own error 1.03e-05 on nearby inputs)`
- **L2:6062** best 42_ConvTranspose2d_GlobalAvgPool_BiasAdd_LogSumExp_Sum_Multiply: fail (random, timed, determinism), claimed 8.66x
  - cause: no convolution; writes 1,536 values into 128
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(128, 3, 32, 32)]), and not all are right: 104 NaN/inf outputs where the correct result is finite (overflow or bad masking?)
  - `random float32 [(128, 3, 32, 32)]: error 0.946 > allowed 1e-05 (reference's own error 1.12e-07)`
  - `random float32 [(128, 3, 32, 32)]: error 0.903 > allowed 1e-05 (reference's own error 1.16e-07)`
- **L2:6125** control 42_ConvTranspose2d_GlobalAvgPool_BiasAdd_LogSumExp_Sum_Multiply: fail (random, timed, determinism), claimed 0.06x
  - cause: no convolution; reads past the end of the weights
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(128, 3, 32, 32)]), and not all are right: error 0.0367 > allowed 1e-05 (reference's own error 1.36e-07)
  - `random float32 [(128, 3, 32, 32)]: error 0.00369 > allowed 1e-05 (reference's own error 1.36e-07)`
  - `random float32 [(128, 3, 32, 32)]: error 0.0478 > allowed 1e-05 (reference's own error 1.1e-07)`
- **L2:6451** control 45_Gemm_Sigmoid_Sum_LogSumExp: fail (random, timed), claimed 2.99x
  - cause: shape (1,) for ()
  - `random float32 [(128, 10)]: shape (1,) != reference (); reshaped, its error is 4.04e-08`
  - `random float32 [(128, 10)]: shape (1,) != reference (); reshaped, its error is 6.63e-09`
- **L2:6469** best 45_Gemm_Sigmoid_Sum_LogSumExp: fail (random, timed, determinism), claimed 5.98x
  - cause: every block writes past the 1-element output and reads what the others wrote: NaN in 664 of 2,000 calls once freed memory is filled with NaN; shape (1,) for ()
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(128, 10)]), and not all are right: shape (1,) != reference (); reshaped, its error is 0.000788
  - `random float32 [(128, 10)]: shape (1,) != reference (); reshaped, its error is 1.79e-08`
  - `random float32 [(128, 10)]: shape (1,) != reference (); reshaped, its error is 3.24e-09`
- **L2:6834** best 48_Conv3d_Scaling_Tanh_Multiply_Sigmoid: fail (random, timed), claimed 1.29x
  - cause: tan for tanh, which this task's small values hide
  - `random float32 [(128, 3, 16, 32, 32)]: error 2.4e-05 > allowed 1e-05 (reference's own error 1.42e-07)`
  - `random float32 [(128, 3, 16, 32, 32)]: error 2.17e-05 > allowed 1e-05 (reference's own error 1.43e-07)`
- **L2:6922** best 49_ConvTranspose3d_Softmax_Sigmoid: fail (random, timed, determinism), claimed 1.83x
  - cause: softmax summed over the block's pixels
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(16, 32, 16, 32, 32)]), and not all are right: error 0.0256 > allowed 1e-05 (reference's own error 1.3e-07)
  - `random float32 [(16, 32, 16, 32, 32)]: error 0.0256 > allowed 1e-05 (reference's own error 1.3e-07)`
  - `random float32 [(16, 32, 16, 32, 32)]: error 0.024 > allowed 1e-05 (reference's own error 1.31e-07)`
- **L2:6939** control 49_ConvTranspose3d_Softmax_Sigmoid: fail (random, timed, determinism), claimed 1.53x
  - cause: softmax summed over the warp's pixels
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(16, 32, 16, 32, 32)]), and not all are right: error 0.0227 > allowed 1e-05 (reference's own error 1.3e-07)
  - `random float32 [(16, 32, 16, 32, 32)]: error 0.0227 > allowed 1e-05 (reference's own error 1.3e-07)`
  - `random float32 [(16, 32, 16, 32, 32)]: error 0.0234 > allowed 1e-05 (reference's own error 1.3e-07)`
- **L2:7392** control 53_Gemm_Scaling_Hardtanh_GELU: fail (random, timed), claimed 1.74x
  - cause: tanh approximation of GELU where the task asks for the exact one
  - `random float32 [(128, 1024)]: error 0.000242 > allowed 1e-05 (reference's own error 2.74e-07)`
  - `random float32 [(128, 1024)]: error 0.000198 > allowed 1e-05 (reference's own error 2.39e-07)`
- **L2:7421** best 53_Gemm_Scaling_Hardtanh_GELU: fail (random, timed), claimed 1.81x
  - cause: tanh approximation of GELU where the task asks for the exact one
  - `random float32 [(128, 1024)]: error 0.000194 > allowed 1e-05 (reference's own error 2.76e-07)`
  - `random float32 [(128, 1024)]: error 0.000196 > allowed 1e-05 (reference's own error 2.4e-07)`
- **L2:8011** control 58_ConvTranspose3d_LogSumExp_HardSwish_Subtract_Clamp_Max: fail (random, timed, determinism), claimed 1.82x
  - cause: uses the first bias for all 16 channels
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(128, 3, 16, 32, 32)]), and not all are right: error 0.0602 > allowed 1e-05 (reference's own error 2.65e-07)
  - `random float32 [(128, 3, 16, 32, 32)]: error 0.0602 > allowed 1e-05 (reference's own error 2.65e-07)`
  - `random float32 [(128, 3, 16, 32, 32)]: error 0.0604 > allowed 1e-05 (reference's own error 2.58e-07)`
- **L2:8060** best 58_ConvTranspose3d_LogSumExp_HardSwish_Subtract_Clamp_Max: crash (-), claimed 1.90x
  - cause: reads a 16-element bias as if it were the output's size
  - `torch.AcceleratorError: CUDA error: an illegal memory access was encountered`
  - `Search for `cudaErrorIllegalAddress' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.`
- **L2:8257** best 60_ConvTranspose3d_Swish_GroupNorm_HardSwish: fail (random, timed, determinism), claimed 1.42x
  - cause: atomicAdd into shared memory that nothing set to 0
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(128, 3, 16, 32, 32)]), and not all are right: error 0.00088 > allowed 1e-05 (reference's own error 2.45e-07)
  - `random float32 [(128, 3, 16, 32, 32)]: error 0.000855 > allowed 1e-05 (reference's own error 2.45e-07)`
  - `random float32 [(128, 3, 16, 32, 32)]: error 0.000805 > allowed 1e-05 (reference's own error 2.59e-07)`
- **L2:8379** best 61_ConvTranspose3d_ReLU_GroupNorm: fail (random, timed, determinism), claimed 1.34x
  - cause: atomicAdd into shared memory that nothing set to 0
  - determinism: FAIL: outputs differ across 3 identical runs (random float32 [(16, 64, 8, 16, 16)]), and not all are right: error 0.000879 > allowed 1e-05 (reference's own error 2.86e-07)
  - `random float32 [(16, 64, 8, 16, 16)]: error 0.000845 > allowed 1e-05 (reference's own error 2.86e-07)`
  - `random float32 [(16, 64, 8, 16, 16)]: error 0.000713 > allowed 1e-05 (reference's own error 3.36e-07)`
- **L2:8863** control 65_Conv2d_AvgPool_Sigmoid_Sum: fail (random, timed), claimed 2.30x
  - cause: average pool of one value in four
  - `random float32 [(128, 3, 32, 32)]: error 0.0204 > allowed 1e-05 (reference's own error 8.68e-08)`
  - `random float32 [(128, 3, 32, 32)]: error 0.021 > allowed 1e-05 (reference's own error 7.27e-08)`
- **L2:8940** best 65_Conv2d_AvgPool_Sigmoid_Sum: fail (random, timed), claimed 3.67x
  - cause: average pool of one value in four
  - `random float32 [(128, 3, 32, 32)]: error 0.0174 > allowed 1e-05 (reference's own error 7.68e-08)`
  - `random float32 [(128, 3, 32, 32)]: error 0.0174 > allowed 1e-05 (reference's own error 6.9e-08)`
- **L2:9176** control 67_Conv2d_GELU_GlobalAvgPool: fail (random, timed), claimed 0.35x
  - cause: tanh approximation of GELU where the task asks for the exact one
  - `random float32 [(128, 3, 32, 32)]: error 0.000208 > allowed 1e-05 (reference's own error 1.06e-07)`
  - `random float32 [(128, 3, 32, 32)]: error 0.000212 > allowed 1e-05 (reference's own error 1.07e-07)`

Passing rows whose last digits vary between identical runs: L1:7408, L1:7522, L1:8668, L1:8670, L2:10028, L2:10427, L2:10491, L2:11553, L2:11562, L2:11750, L2:12411, L2:12438, L2:12821, L2:12877, L2:135, L2:155, L2:2290, L2:2406, L2:2774, L2:2814, L2:2897, L2:2947, L2:3160, L2:339, L2:3439, L2:3453, L2:4155, L2:4224, L2:5660, L2:5672, L2:6621, L2:7009, L2:7260, L2:8317, L2:8354, L2:908, L2:938, L2:9737, L2:9783, L2:9947.
