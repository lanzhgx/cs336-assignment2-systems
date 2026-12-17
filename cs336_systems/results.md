| Model | Forward (ms, mean ± SD) | Forward + backward (ms, mean ± SD) | Train (ms, mean ± SD) |
|---|---:|---:|---:|
| small | 15.690 ± 0.115 | 46.713 ± 0.046 | 52.074 ± 0.781 |
| medium | 46.375 ± 0.717 | 136.652 ± 0.080 | 154.786 ± 1.700 |
| large | 105.117 ± 0.113 | 308.490 ± 0.112 | 331.569 ± 0.365 |
| xl | 303.329 ± 0.374 | 866.190 ± 1.930 | 940.411 ± 0.601 |
| 10B | 943.483 ± 0.174 | 2811.246 ± 3.052 | CUDA out of memory |

## Nsight Systems profiling

One FP32 training step per row on a single B200, batch size 4, vocabulary size 10,000. Each capture began after five warm-up steps. The forward pass excludes cross-entropy. Context lengths are the three requested values; this sweep did not establish the maximum length that fits.

### (a) Forward timing

The Nsight GPU span runs from the first forward GPU kernel start to the last forward GPU kernel end, including gaps. In the large 256-token trace, the CPU-side `forward` NVTX bar lasts 52.113 ms. The last GPU kernel launched by that range ends 9.832 ms after the bar closes, giving a GPU span of 61.809 ms. The stopwatch includes CPU dispatch and synchronization. Its mean and standard deviation use ten unprofiled forward-only steps; the Nsight values come from a single instrumented step.

| Model · tokens (trace) | Stopwatch, ms | Nsight GPU span, ms | Sum of forward kernels, ms | GPU span vs. stopwatch |
|---|---|---|---|---|
| [large · 256](artifacts/nsys-rep/large-256.nsys-rep) | 60.59 ± 0.71 | 61.81 | 59.87 | +2.0% |
| [large · 512](artifacts/nsys-rep/large-512.nsys-rep) | 105.12 ± 0.11 | 105.06 | 104.20 | -0.1% |
| [large · 1024](artifacts/nsys-rep/large-1024.nsys-rep) | 229.26 ± 0.07 | 232.62 | 229.62 | +1.5% |
| [xl · 256](artifacts/nsys-rep/xl-256.nsys-rep) | 155.48 ± 0.09 | 155.83 | 155.07 | +0.2% |
| [xl · 512](artifacts/nsys-rep/xl-512.nsys-rep) | 303.33 ± 0.37 | 305.48 | 304.53 | +0.7% |
| [xl · 1024](artifacts/nsys-rep/xl-1024.nsys-rep) | 582.43 ± 0.18 | 585.09 | 584.26 | +0.5% |

At 512 tokens both GPU intervals are within 1% of the earlier stopwatch means. Differences elsewhere should be read against the single-step capture, profiler overhead, and run-to-run variation.

### (b) Kernel with the most cumulative GPU time

| Model · tokens | Forward leader | Calls | ms | Forward + loss + backward leader | Calls | ms | Same? |
|---|---|---|---|---|---|---|---|
| [large · 256](artifacts/nsys-rep/large-256.nsys-rep) | K1 | 180 | 26.45 | K2 | 288 | 38.83 | No |
| [large · 512](artifacts/nsys-rep/large-512.nsys-rep) | K3 | 180 | 41.38 | K4 | 252 | 68.83 | No |
| [large · 1024](artifacts/nsys-rep/large-1024.nsys-rep) | K5 | 109 | 84.22 | K4 | 288 | 143.02 | No |
| [xl · 256](artifacts/nsys-rep/xl-256.nsys-rep) | K6 | 97 | 67.69 | K7 | 97 | 88.25 | No |
| [xl · 512](artifacts/nsys-rep/xl-512.nsys-rep) | K5 | 65 | 124.78 | K8 | 193 | 187.47 | No |
| [xl · 1024](artifacts/nsys-rep/xl-1024.nsys-rep) | K6 | 160 | 244.61 | K9 | 193 | 347.07 | No |

Every forward leader is a CUTLASS single-precision GEMM. Including loss and backward changes the leading kernel in all six configurations.

| ID | Full CUDA kernel name |
|---|---|
| K1 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_64x32x16_1x1x1_3_tnn_align1_bias_f32_relu` |
| K2 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_64x32x16_1x1x1_3_nnn_align1_bias_f32_relu` |
| K3 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_64x64x16_1x1x1_3_tnn_align1_bias_f32_relu` |
| K4 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_64x64x16_1x1x1_3_ntn_align1_bias_f32_relu` |
| K5 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x128x16_1x1x1_3_tnn_align1_bias_f32_relu` |
| K6 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x64x16_1x1x1_3_tnn_align1_bias_f32_relu` |
| K7 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x128x16_1x1x1_3_ntn_align1_bias_f32_relu` |
| K8 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_64x64x16_1x1x1_3_nnn_align1_bias_f32_relu` |
| K9 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x64x16_1x1x1_3_nnn_align1_bias_f32_relu` |

### (c) Forward kernels outside matrix multiplication

The table gives cumulative GPU milliseconds from representative forward kernels. Reduction kernels implement operations such as row-wise maxima and sums. Elementwise multiplication also runs throughout the model, so it cannot all be attributed to attention.

| Model · tokens | elementwise multiply | reductions | elementwise add | copy/concatenate | elementwise divide | mask/select |
|---|---|---|---|---|---|---|
| [large · 256](artifacts/nsys-rep/large-256.nsys-rep) | 2.56 | 1.45 | 1.10 | 1.15 | 0.66 | 0.51 |
| [large · 512](artifacts/nsys-rep/large-512.nsys-rep) | 4.88 | 2.71 | 2.88 | 1.84 | 2.46 | 2.28 |
| [large · 1024](artifacts/nsys-rep/large-1024.nsys-rep) | 11.09 | 7.27 | 9.78 | 3.32 | 10.42 | 8.87 |
| [xl · 256](artifacts/nsys-rep/xl-256.nsys-rep) | 3.78 | 1.60 | 1.38 | 1.64 | 0.82 | 0.66 |
| [xl · 512](artifacts/nsys-rep/xl-512.nsys-rep) | 7.89 | 3.67 | 4.14 | 2.92 | 3.54 | 3.20 |
| [xl · 1024](artifacts/nsys-rep/xl-1024.nsys-rep) | 17.64 | 9.32 | 14.12 | 5.67 | 14.04 | 12.34 |

### (d) Matrix multiplication in forward and full AdamW steps

Percentages use the summed durations of CUDA kernels in the respective range. The full step includes forward, loss, backward, and AdamW. The last column shows time in optimizer kernels alone; their elementwise work contributes to the change in the non-matmul share.

| Model · tokens | Forward matmul | Full-step matmul | Forward other | Full-step other | Optimizer GPU ms |
|---|---|---|---|---|---|
| [large · 256](artifacts/nsys-rep/large-256.nsys-rep) | 85.4% | 72.0% | 14.6% | 28.0% | 23.66 |
| [large · 512](artifacts/nsys-rep/large-512.nsys-rep) | 81.6% | 74.2% | 18.4% | 25.8% | 23.58 |
| [large · 1024](artifacts/nsys-rep/large-1024.nsys-rep) | 75.5% | 71.4% | 24.5% | 28.6% | 22.88 |
| [xl · 256](artifacts/nsys-rep/xl-256.nsys-rep) | 92.7% | 76.7% | 7.3% | 23.3% | 73.45 |
| [xl · 512](artifacts/nsys-rep/xl-512.nsys-rep) | 90.7% | 81.7% | 9.3% | 18.3% | 72.96 |
| [xl · 1024](artifacts/nsys-rep/xl-1024.nsys-rep) | 86.2% | 81.8% | 13.8% | 18.2% | 73.45 |

Matrix multiplication takes a smaller fraction of full-step kernel time in all six profiles. AdamW alone contributes roughly 23 ms for large and 73 ms for xl at all three lengths, consistent with updating a fixed number of parameters per model.

### (e) Softmax versus the two attention matmuls

Times sum the kernels launched by each attention operation across all forward layers. The two matmul columns count GEMM kernels only, excluding any copies in the same range. The softmax column includes its reductions and elementwise kernels. Scaling and causal masking have a separate range.

| Model · tokens | QKᵀ GEMM, ms | Softmax, ms | PV GEMM, ms | (QKᵀ + PV) / softmax time |
|---|---|---|---|---|
| [large · 256](artifacts/nsys-rep/large-256.nsys-rep) | 0.924 | 2.318 | 0.774 | 0.73× |
| [large · 512](artifacts/nsys-rep/large-512.nsys-rep) | 3.002 | 7.659 | 2.397 | 0.70× |
| [large · 1024](artifacts/nsys-rep/large-1024.nsys-rep) | 11.713 | 29.247 | 8.010 | 0.67× |
| [xl · 256](artifacts/nsys-rep/xl-256.nsys-rep) | 1.357 | 2.682 | 1.437 | 1.04× |
| [xl · 512](artifacts/nsys-rep/xl-512.nsys-rep) | 4.842 | 10.887 | 4.813 | 0.89× |
| [xl · 1024](artifacts/nsys-rep/xl-1024.nsys-rep) | 18.493 | 39.731 | 17.111 | 0.90× |

For a dense attention matrix at batch B, H heads, sequence length S, and head width D, the two matmuls cost approximately 4BHS²D FLOPs combined. Stable softmax uses about 5BHS² scalar operations when max comparisons and exponentials count as one operation each. This gives matmul-to-softmax operation ratios of about 51× for large (D = 64) and 64× for xl (D = 80). The measured time ratios are much smaller. Softmax here makes separate passes over the attention matrix and performs reductions, while GEMM reuses data across many multiply-adds. This is a runtime interpretation; these traces contain no bandwidth counters.

Attribution uses CUDA runtime launch timestamps inside the NVTX ranges, joined to GPU kernel records by correlation ID. Backward includes autograd-worker launches inside the blocking backward call. Matrix multiplication includes kernels identified as GEMM or GEMV by their demangled names.

### Reproduce the phase timings and kernel rankings

Run this from the assignment repo root with the Nsight Systems CLI on your PATH.

```bash
python3 cs336_systems/nsys_phase_summary.py \
  cs336_systems/artifacts/nsys-rep/large-256.nsys-rep --top 1
```

The script exports a temporary SQLite database and prints the GPU span, summed kernel time, and top kernels for each phase, the full step, and forward plus loss plus backward. It checks that the phase totals account for every launch in the step exactly once. This attribution assumes one benchmark process and one captured training step. The CPU interval for the blocking backward call includes launches from its autograd worker.

For an independent check of the forward span, run `nsys stats --report nvtx_gpu_proj_sum` on the same report. Its `Total Proj Time` for `forward` is 61,809,429 ns for large at 256 tokens. The same built-in report projects only one backward kernel in this capture because the other backward launches came from the autograd worker thread.

## CUDA BF16 mixed precision

Single B200, batch size 4, five warm-up steps, and one profiled training step per configuration. BF16 autocast covers the forward and loss calls, with FP32 model parameters. Both sets of captures use manual NVTX ranges. The table sums GPU kernel durations in each phase. Backward covers `loss.backward()`, and train includes forward, loss, backward, and AdamW. These sums exclude idle time between kernels. Speedup is FP32 time divided by BF16 time.

| Model | Tokens | Forward FP32 → BF16 (ms) | Speedup | Backward FP32 → BF16 (ms) | Speedup | Train FP32 → BF16 (ms) | Speedup | Traces |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| large | 256 | 59.87 → 14.39 | 4.16× | 107.65 → 31.24 | 3.45× | 191.30 → 68.73 | 2.78× | [FP32](artifacts/nsys-rep/large-256.nsys-rep) · [BF16](artifacts/nsys-rep/large-256-bf16-train.nsys-rep) |
| large | 512 | 104.20 → 27.57 | 3.78× | 202.01 → 54.73 | 3.69× | 330.02 → 106.20 | 3.11× | [FP32](artifacts/nsys-rep/large-512.nsys-rep) · [BF16](artifacts/nsys-rep/large-512-bf16-train.nsys-rep) |
| large | 1024 | 229.62 → 73.61 | 3.12× | 425.27 → 136.59 | 3.11× | 678.23 → 234.43 | 2.89× | [FP32](artifacts/nsys-rep/large-1024.nsys-rep) · [BF16](artifacts/nsys-rep/large-1024-bf16-train.nsys-rep) |
| xl | 256 | 155.07 → 22.81 | 6.80× | 296.82 → 60.06 | 4.94× | 525.47 → 156.06 | 3.37× | [FP32](artifacts/nsys-rep/xl-256.nsys-rep) · [BF16](artifacts/nsys-rep/xl-256-bf16-train.nsys-rep) |
| xl | 512 | 304.53 → 45.95 | 6.63× | 560.78 → 103.19 | 5.43× | 938.50 → 222.36 | 4.22× | [FP32](artifacts/nsys-rep/xl-512.nsys-rep) · [BF16](artifacts/nsys-rep/xl-512-bf16-train.nsys-rep) |
| xl | 1024 | 584.26 → 116.81 | 5.00× | 1148.07 → 230.52 | 4.98× | 1806.23 → 421.02 | 4.29× | [FP32](artifacts/nsys-rep/xl-1024.nsys-rep) · [BF16](artifacts/nsys-rep/xl-1024-bf16-train.nsys-rep) |

### Elapsed time

Forward and backward elapsed times are GPU spans, from the first kernel start through the last kernel end in each phase. Train elapsed is the synchronized wall-clock timer printed by the benchmark under Nsight, including CPU dispatch. These are single profiled measurements.

| Model | Tokens | Forward GPU span FP32 → BF16 (ms) | Backward GPU span FP32 → BF16 (ms) | Train wall time FP32 → BF16 (ms) | Train speedup |
|---|---:|---:|---:|---:|---:|
| large | 256 | 61.81 → 63.15 | 109.15 → 113.66 | 213.57 → 240.89 | 0.89× |
| large | 512 | 105.06 → 29.43 | 203.60 → 55.89 | 340.21 → 111.69 | 3.05× |
| large | 1024 | 232.62 → 74.61 | 427.25 → 137.70 | 705.12 → 238.73 | 2.95× |
| xl | 256 | 155.83 → 58.66 | 298.22 → 101.57 | 529.55 → 239.19 | 2.21× |
| xl | 512 | 305.48 → 46.88 | 562.50 → 103.94 | 943.47 → 226.44 | 4.17× |
| xl | 1024 | 585.09 → 117.76 | 1150.22 → 231.91 | 1811.45 → 425.65 | 4.26× |

BF16 reduced forward and backward kernel time in all six configurations. At each context length, XL gained more than large in both phases and in full-step kernel time. Forward kernel speedup decreased as context length grew for both models. Profiled wall time improved in five of six runs. For large at 256 tokens, the BF16 trace spent more time between kernels, and the synchronized step took 240.89 ms versus 213.57 ms in FP32. The single profiled sample per configuration cannot establish steady-state throughput.

## Memory profiling

Eight XL configurations on a single B200, with batch size 4, vocabulary size 10,000, five warm-up steps, and one recorded step per successful run. Forward mode uses `torch.no_grad()`. Train includes model forward, cross-entropy, backward, and AdamW. The peaks below come from replaying the PyTorch allocator's active allocation history, including blocks already live when recording begins.

### (a) Active Memory Timeline

![PyTorch Active Memory Timeline for FP32 XL inference at 128 tokens](artifacts/memory-snapshots/xl-128-fp32-forward.png)

![PyTorch Active Memory Timeline for FP32 XL training at 128 tokens](artifacts/memory-snapshots/xl-128-fp32-train.png)

Inference stays near the model's 12.70 GiB baseline because each layer's temporaries can be freed as the forward pass progresses. Training first drops as `zero_grad` releases warm-up gradients, then climbs as forward retains activations. During backward the old bands fade as gradients replace saved activations, and the highest point in this 128-token run occurs when AdamW allocates a temporary near the start of the update.

### (b) FP32 peak active memory

| Context length | Forward peak (GiB) | Full training peak (GiB) |
|---:|---:|---:|
| 128 | [12.78](artifacts/memory-snapshots/xl-128-fp32-forward.pickle) | [51.29](artifacts/memory-snapshots/xl-128-fp32-train.pickle) |
| 2048 | [21.17](artifacts/memory-snapshots/xl-2048-fp32-forward.pickle) | [OOM during warm-up](artifacts/logs/memory-profiling/xl-2048-fp32-train.log) |

At 2048 tokens, PyTorch reported 176.07 GiB allocated when a 2.00 GiB attention-softmax allocation failed on the 178.36 GiB B200. That figure is the allocation at failure. The run ended before a complete-step peak could be measured.

### (c) BF16 peak active memory

| Context length | Forward peak (GiB) | Full training peak (GiB) |
|---:|---:|---:|
| 128 | [19.02](artifacts/memory-snapshots/xl-128-bf16-forward.pickle) | [51.28](artifacts/memory-snapshots/xl-128-bf16-train.pickle) |
| 2048 | [25.23](artifacts/memory-snapshots/xl-2048-bf16-forward.pickle) | [OOM during warm-up](artifacts/logs/memory-profiling/xl-2048-bf16-train.log) |

BF16 raised the inference peak at both lengths. At 128 tokens, about 6.30 GiB of allocations from dtype conversion were live at the peak, consistent with autocast caching BF16 weight copies alongside the FP32 parameters. At batch size 4, training peaked at essentially the same size at 128 tokens, where FP32 weights, gradients, and AdamW state dominate, and both precisions ran out of memory at 2048 tokens. The BF16 run had 175.68 GiB allocated when the same 2.00 GiB softmax `exp` allocation failed. CUDA autocast runs `exp` in FP32, so that attention-sized allocation remains 2.00 GiB.

### (d) One FP32 residual-stream activation

The activation shape is `[batch, sequence, d_model] = [4, S, 2560]`. At four bytes per FP32 element, that is `4 × S × 2560 × 4 / 2²⁰` MiB, or **5 MiB** at 128 tokens and **80 MiB** at 2048 tokens.

### (e) Largest forward allocations

At 2048 tokens the largest FP32 forward allocations are **2,048 MiB** each. One comes from the QKᵀ attention-score matmul in `scaled_dot_product_attention`. The score tensor has shape `[4, 32, 2048, 2048]`. At 128 tokens the largest allocations already present in the timeline are **100 MiB** each, matching XL's feed-forward weight matrices, and the largest new allocation during the forward pass is **20 MiB** from a SwiGLU linear projection.

### (f) Saved activations and gradients in one TransformerBlock

![Nsight Systems overview showing the PyTorch and NVTX rows for the XL training step](artifacts/memory-snapshots/xl-128-nsight-training.png)

![Nsight Systems focus on repeated PyTorch module ranges around block 16](artifacts/memory-snapshots/xl-128-nsight-blocks.png)

![PyTorch active allocation changes aligned to Nsight's forward and backward ranges for block 16](artifacts/memory-snapshots/xl-128-block-memory.png)

In the [128-token FP32 Nsight capture](artifacts/nsys-rep/xl-128-fp32-train-memory.nsys-rep), block 16's forward module range is 88.559–91.351 ms. I aligned the [same run's allocator events](artifacts/memory-snapshots/xl-128-fp32-train.pickle) to the Nsight clock using the capture's UTC start timestamp. I counted allocations created inside the module range that were still live when backward started, and grouped them by their innermost PyTorch operator range. This gives **166.21 MiB** retained. The same values held in four other sampled middle blocks.

| Operation | Retained (MiB) | Share of block's retained allocations |
|---|---:|---:|
| `aten::mul` | 60.00 | 36.10% |
| `aten::bmm` | 40.00 | 24.07% |
| `aten::sigmoid` | 20.00 | 12.03% |
| `aten::add` | 10.00 | 6.02% |
| `aten::cat` | 10.00 | 6.02% |

`aten::empty` also contributes 10.00 MiB (6.02%). The five displayed operations account for **84.23%**.

I matched each block's final residual addition to its `AddBackward0` event by PyTorch's sequence number. Between block 16's backward boundary and block 15's (235.444–241.233 ms), **166.21 MiB** of saved tensors were freed and live memory increased by **233.81 MiB**. Adding those amounts gives **400.02 MiB** of gradients, which matches the allocations still live after the step. The model predicts the same value from four (2560 × 2560) attention matrices, three (2560 × 10240) feed-forward matrices, and two 2560-element RMSNorm vectors, each with an FP32 gradient.

## Gradient checkpointing (b)

XL from Table 1 (32 blocks and 32 heads), batch size 4, context length 2048, FP32, and one B200. Each Transformer block was compiled in all three configurations. Checkpoints covered consecutive blocks without nesting and used `use_reentrant=False`. For runs that completed warm-up, I reset PyTorch's CUDA peak counter after five warm-up steps, then recorded peak allocated memory and synchronized wall time for one full training step.

| Blocks per checkpoint | Checkpoints | Peak CUDA allocated (GiB) | Profiled train step (s) | Log |
|---|---:|---:|---:|---|
| 1 | 32 | 59.99 | 4.478 | [Modal output](artifacts/logs/checkpointing/xl-2048-fp32-checkpoint-1-peak.log) |
| 2 | 16 | 65.16 | 4.479 | [Modal output](artifacts/logs/checkpointing/xl-2048-fp32-checkpoint-2-peak.log) |
| None | 0 | OOM during warm-up | — | [Modal output](artifacts/logs/checkpointing/xl-2048-fp32-checkpoint-0-peak.log) |

**One block per checkpoint had the lowest measured peak**, using 5.18 GiB less memory than two blocks per checkpoint. Two-block groups need fewer checkpoint inputs but materialize two blocks' saved tensors during recomputation. One block is the smallest possible group, so I used no checkpointing as the baseline. That run reached 176.80 GiB of PyTorch allocations during warm-up and failed on a 2.00 GiB allocation of an attention-sized tensor, so its full-training peak is unavailable.

An initial attempt to use memory-history snapshots hit a [PyTorch 2.11 error](https://github.com/pytorch/pytorch/issues/179536) during compiled checkpoint recomputation. The runs in the table use the allocator counter (`--peak-memory`) with memory-history recording disabled.

## PyTorch Attention Benchmarking

Timing change is (compiled time − eager time) ÷ eager time × 100. Negative values indicate faster execution. Memory is the peak allocated immediately before backward across measured iterations. All 20 configurations completed in both modes.

| Head dimension | Sequence length | Forward eager → compiled (ms) | Forward change (%) | Backward eager → compiled (ms) | Backward change (%) | Pre-backward memory eager → compiled (MiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 256 | 0.104 → 0.239 | +129.8% | 0.229 → 0.337 | +47.2% | 20.90 → 20.91 |
| 16 | 1024 | 0.160 → 0.250 | +56.2% | 0.344 → 0.357 | +3.8% | 82.84 → 82.88 |
| 16 | 4096 | 1.762 → 0.881 | -50.0% | 3.850 → 1.624 | -57.8% | 1050.62 → 1050.75 |
| 16 | 8192 | 7.229 → 2.941 | -59.3% | 15.072 → 5.824 | -61.4% | 4133.00 → 4133.25 |
| 16 | 16384 | 27.239 → 10.870 | -60.1% | 57.799 → 21.895 | -62.1% | 16441.75 → 16442.25 |
| 32 | 256 | 0.100 → 0.230 | +130.0% | 0.224 → 0.329 | +46.9% | 21.52 → 21.53 |
| 32 | 1024 | 0.161 → 0.237 | +47.2% | 0.347 → 0.341 | -1.7% | 85.34 → 85.38 |
| 32 | 4096 | 1.867 → 0.959 | -48.6% | 3.958 → 1.695 | -57.2% | 1060.62 → 1060.75 |
| 32 | 8192 | 7.541 → 3.223 | -57.3% | 15.402 → 6.110 | -60.3% | 4153.00 → 4153.25 |
| 32 | 16384 | 28.725 → 12.288 | -57.2% | 59.311 → 23.312 | -60.7% | 16481.75 → 16482.25 |
| 64 | 256 | 0.103 → 0.232 | +125.2% | 0.218 → 0.333 | +52.8% | 22.77 → 22.78 |
| 64 | 1024 | 0.179 → 0.241 | +34.6% | 0.373 → 0.344 | -7.8% | 90.34 → 90.38 |
| 64 | 4096 | 2.160 → 1.277 | -40.9% | 4.506 → 2.289 | -49.2% | 1080.62 → 1080.75 |
| 64 | 8192 | 8.746 → 4.429 | -49.4% | 17.548 → 8.293 | -52.7% | 4193.00 → 4193.25 |
| 64 | 16384 | 33.794 → 16.452 | -51.3% | 69.247 → 32.521 | -53.0% | 16561.75 → 16562.25 |
| 128 | 256 | 0.108 → 0.232 | +114.8% | 0.225 → 0.331 | +47.1% | 25.27 → 25.28 |
| 128 | 1024 | 0.230 → 0.241 | +4.8% | 0.448 → 0.402 | -10.3% | 100.34 → 100.38 |
| 128 | 4096 | 2.780 → 1.823 | -34.4% | 5.686 → 3.389 | -40.4% | 1120.62 → 1120.75 |
| 128 | 8192 | 11.059 → 6.737 | -39.1% | 22.411 → 13.159 | -41.3% | 4273.00 → 4273.25 |
| 128 | 16384 | 41.170 → 24.092 | -41.5% | 84.614 → 47.860 | -43.4% | 16721.75 → 16722.25 |

### Dense attention memory accounting

The original Modal sweep used batch size 8, no head dimension, and FP32. All 20 requested shapes completed. With the same eager benchmark and head dimension 16, extending the sequence-length sweep to the next two powers of two produced the following [Modal results](artifacts/logs/section4/attention-memory-extension.log).

| Head dimension | Sequence length | Eager forward and backward |
|---:|---:|---|
| 16 | 32768 | OOM in backward |
| 16 | 65536 | OOM in forward |

The eager implementation saves both the exponentiated shifted scores and the normalized attention weights for backward. Each has shape `[8, S, S]` and uses `8 × S² × 4` bytes. At 32,768 tokens, each is 32 GiB, for 64 GiB retained in those two tensors alone. Q, K, V, the output, and its upstream gradient total 80 MiB for head dimension 16. The maximum indices and denominator saved per row add 3 MiB. Temporary score matrices and gradients add to the peak during the step, so the two retained matrices only give a lower bound on the memory needed to finish it.

The 32,768-token probe measured **64.089 GiB** allocated before backward. Backward failed on another 32 GiB allocation with 128.11 GiB allocated and 31.97 GiB reserved but unused by PyTorch. At 65,536 tokens, one score-sized buffer is already 128 GiB. Forward failed when it requested another buffer of that size. Both measurements used the default allocator on a B200 with 178.36 GiB available. [Allocation probe](artifacts/logs/section4/attention-memory-probe.log)

Doubling sequence length quadruples the size of the saved attention matrices. At head dimension 16, measured pre-backward memory rises from 4,133.00 MiB at 8,192 tokens to 16,441.75 MiB at 16,384 tokens. Tiled attention keeps only per-row log-sum-exp values along with Q, K, V, and the output. Backward can recover each tile of probabilities from its scores and the saved log-sum-exp. Tiling backward as well keeps these recomputed probabilities and their gradients from becoming full `S × S` allocations.

In the original attention table, compilation increases forward latency at all four head dimensions through 1,024 tokens. At 4,096 tokens and up, every forward and backward case improves. Peak pre-backward memory remains close to eager because the compiled implementation still retains sequence-length-squared tensors.

## Compiling the entire Transformer

Small and Large from Table 1, FP32, batch size 4, context length 512, and vocabulary size 10,000 on one B200. Each configuration used a fresh Python process, five untimed warm-up steps, and ten CUDA-synchronized timed steps. `--compile-model` compiles the Transformer. The optimizer remains the same eager AdamW implementation in both runs. Negative percentages indicate lower latency. [Modal output](artifacts/logs/section4/transformer-compile.log)

| Model | Mode | Eager mean ± std (ms) | Compiled mean ± std (ms) | Change |
|---|---|---:|---:|---:|
| Small | forward | 15.951 ± 0.053 | 12.318 ± 0.024 | -22.8% |
| Small | forward-backward | 46.661 ± 0.102 | 36.937 ± 0.152 | -20.8% |
| Small | train | 53.358 ± 1.958 | 41.661 ± 0.060 | -21.9% |
| Large | forward | 104.424 ± 0.076 | 88.240 ± 0.120 | -15.5% |
| Large | forward-backward | 308.415 ± 0.051 | 263.010 ± 0.195 | -14.7% |
| Large | train | 337.158 ± 2.411 | 293.406 ± 1.643 | -13.0% |

Whole-model compilation changed Small's forward, forward-backward, and train times by **-22.8%**, **-20.8%**, and **-21.9%**. For Large, the corresponding changes were **-15.5%**, **-14.7%**, and **-13.0%**. The training measurements include the eager optimizer update.

## FlashAttention-2 implementations

The tiled PyTorch forward and Triton forward save the output and row log-sum-exp with Q, K, and V. The Triton forward supports causal masking by setting masked scores to negative infinity. The required backward path reconstructs probabilities in compiled PyTorch from the scores and log-sum-exp and computes each row's `D = sum(O * dO)`. The optional Triton backward computes `D` in a preprocessing kernel. Each query tile owns its dQ, and each key/value tile owns its dK and dV. The two passes recompute probability tiles independently, so they can write gradients directly without atomic accumulation or full attention-matrix allocations.

All six assignment attention tests passed on Modal. Both Triton backward implementations also matched a dense FP32 reference in additional FP32 and BF16 cases with causal and noncausal attention, including partial tiles. [Validation output](artifacts/logs/section4/flash-validation.log)

## FlashAttention-2 benchmarking

One Modal B200, PyTorch 2.11.0 with CUDA 13.0, batch size 1, and causal masking. Q, K, V, and the upstream gradient were generated before timing. Dense PyTorch uses the assignment's scaled dot-product attention with a precomputed mask. Both FlashAttention variants use the same Triton forward, with 64 × 64 tiles for BF16 and 32 × 32 for FP32. **Compiled backward** uses the assignment's PyTorch recomputation equations under `torch.compile`. **Triton backward** uses the optional tiled implementation. [Modal output](artifacts/logs/section4/flash-benchmark.log)

Each cell reports **forward / backward / end-to-end**, in milliseconds. The values are separate medians from `triton.testing.do_bench` with 10 ms warm-up and a 30 ms timing target. Forward records the autograd state. Standalone backward reuses one forward graph, while end-to-end regenerates it on every iteration. OOM means that phase ran out of memory. An em dash means a prerequisite phase failed.

```bash
modal run -m cs336_systems.submit_modal --module cs336_systems.flash_attention_benchmark
```

### BF16

| Sequence length | Head dimension | Dense PyTorch | Compiled backward | Triton backward |
|---:|---:|---:|---:|---:|
| 128 | 16 | 0.1289 / 0.3434 / 0.6305 | 0.0179 / 0.2797 / 0.4351 | 0.0184 / 0.1076 / 0.1702 |
| 128 | 32 | 0.1296 / 0.3450 / 0.6525 | 0.0190 / 0.2752 / 0.4396 | 0.0193 / 0.1112 / 0.1739 |
| 128 | 64 | 0.1342 / 0.3754 / 0.7006 | 0.0203 / 0.2732 / 0.4334 | 0.0195 / 0.1193 / 0.1869 |
| 128 | 128 | 0.1343 / 0.3852 / 0.6780 | 0.0201 / 0.3219 / 0.4515 | 0.0192 / 0.1204 / 0.1798 |
| 256 | 16 | 0.1435 / 0.3891 / 0.6700 | 0.0175 / 0.2990 / 0.4380 | 0.0190 / 0.1237 / 0.1965 |
| 256 | 32 | 0.1356 / 0.3707 / 0.7143 | 0.0203 / 0.2859 / 0.4646 | 0.0196 / 0.1130 / 0.1883 |
| 256 | 64 | 0.1409 / 0.3680 / 0.6877 | 0.0196 / 0.3096 / 0.4692 | 0.0190 / 0.1142 / 0.1746 |
| 256 | 128 | 0.1412 / 0.3576 / 0.6428 | 0.0176 / 0.2930 / 0.4476 | 0.0202 / 0.1185 / 0.1833 |
| 512 | 16 | 0.1473 / 0.3864 / 0.6928 | 0.0213 / 0.2957 / 0.4708 | 0.0205 / 0.1193 / 0.1921 |
| 512 | 32 | 0.1567 / 0.4080 / 0.7195 | 0.0188 / 0.2992 / 0.4723 | 0.0216 / 0.1226 / 0.1791 |
| 512 | 64 | 0.1437 / 0.3697 / 0.6923 | 0.0193 / 0.2825 / 0.4422 | 0.0204 / 0.1280 / 0.1880 |
| 512 | 128 | 0.1470 / 0.3768 / 0.7041 | 0.0193 / 0.2853 / 0.4479 | 0.0209 / 0.1183 / 0.1836 |
| 1024 | 16 | 0.1546 / 0.3649 / 0.7068 | 0.0200 / 0.2843 / 0.4506 | 0.0210 / 0.1163 / 0.1808 |
| 1024 | 32 | 0.1454 / 0.3665 / 0.7317 | 0.0230 / 0.2987 / 0.4593 | 0.0226 / 0.1251 / 0.1824 |
| 1024 | 64 | 0.1537 / 0.3956 / 0.7061 | 0.0215 / 0.2809 / 0.4404 | 0.0215 / 0.1111 / 0.1759 |
| 1024 | 128 | 0.1570 / 0.3749 / 0.6929 | 0.0276 / 0.3100 / 0.4640 | 0.0276 / 0.1278 / 0.1903 |
| 2048 | 16 | 0.1469 / 0.3677 / 0.6850 | 0.0297 / 0.3011 / 0.4463 | 0.0297 / 0.1192 / 0.1825 |
| 2048 | 32 | 0.1410 / 0.3645 / 0.6831 | 0.0358 / 0.2790 / 0.4487 | 0.0358 / 0.1162 / 0.1796 |
| 2048 | 64 | 0.1415 / 0.3588 / 0.6794 | 0.0318 / 0.2957 / 0.4510 | 0.0318 / 0.1167 / 0.1864 |
| 2048 | 128 | 0.1446 / 0.3715 / 0.6731 | 0.0480 / 0.2892 / 0.4559 | 0.0480 / 0.1167 / 0.1874 |
| 4096 | 16 | 0.1998 / 0.3820 / 0.6821 | 0.0501 / 0.2755 / 0.4308 | 0.0501 / 0.1188 / 0.1833 |
| 4096 | 32 | 0.1997 / 0.3820 / 0.6947 | 0.0624 / 0.2726 / 0.4297 | 0.0624 / 0.1228 / 0.1946 |
| 4096 | 64 | 0.1997 / 0.3800 / 0.6994 | 0.0563 / 0.3000 / 0.4583 | 0.0563 / 0.1342 / 0.1874 |
| 4096 | 128 | 0.2018 / 0.3820 / 0.6938 | 0.0850 / 0.2950 / 0.4731 | 0.0850 / 0.1607 / 0.2407 |
| 8192 | 16 | 0.8345 / 1.4552 / 2.2758 | 0.0931 / 0.4414 / 0.5294 | 0.0932 / 0.1956 / 0.2838 |
| 8192 | 32 | 0.8305 / 1.4430 / 2.2580 | 0.1177 / 0.5375 / 0.6502 | 0.1177 / 0.2038 / 0.3174 |
| 8192 | 64 | 0.8305 / 1.4429 / 2.2562 | 0.1054 / 0.7036 / 0.8079 | 0.1055 / 0.2550 / 0.3565 |
| 8192 | 128 | 0.8366 / 1.4500 / 2.2702 | 0.1628 / 0.9666 / 1.1305 | 0.1628 / 0.3062 / 0.4649 |
| 16384 | 16 | 3.0251 / 5.3853 / 8.3887 | 0.2089 / 1.6107 / 1.8135 | 0.2089 / 0.4249 / 0.6279 |
| 16384 | 32 | 3.0239 / 5.3771 / 8.3764 | 0.2590 / 2.1084 / 2.3680 | 0.2590 / 0.4393 / 0.6903 |
| 16384 | 64 | 3.0360 / 5.3852 / 8.4031 | 0.2468 / 2.6712 / 2.9169 | 0.2469 / 0.5459 / 0.7885 |
| 16384 | 128 | 3.0414 / 5.4059 / 8.4276 | 0.3523 / 3.6740 / 4.0244 | 0.3532 / 0.7035 / 1.0517 |
| 32768 | 16 | 11.6250 / 20.9799 / 32.5877 | 0.5458 / 7.0402 / 7.5709 | 0.5457 / 1.0496 / 1.5953 |
| 32768 | 32 | 11.6242 / 20.9616 / 32.5623 | 0.6380 / 8.3353 / 8.9530 | 0.6379 / 1.0675 / 1.7111 |
| 32768 | 64 | 11.6347 / 20.9820 / 32.6043 | 0.6952 / 10.4602 / 11.1472 | 0.6932 / 1.4511 / 2.1617 |
| 32768 | 128 | 11.7069 / 21.0209 / 32.7108 | 1.0107 / 14.5049 / 15.5373 | 1.0076 / 2.3618 / 3.3629 |
| 65536 | 16 | 46.1149 / 83.6179 / 129.7470 | 1.6917 / 28.2595 / 29.9470 | 1.6946 / 3.0474 / 4.7324 |
| 65536 | 32 | 46.1117 / 83.5627 / 129.6405 | 1.9160 / 33.5915 / 35.5116 | 1.9159 / 3.2052 / 5.1251 |
| 65536 | 64 | 45.9675 / 83.5074 / 129.4604 | 2.0567 / 42.2421 / 44.3025 | 2.0543 / 4.6930 / 6.7481 |
| 65536 | 128 | 46.4754 / 83.9355 / 130.3572 | 3.2293 / 59.0726 / 62.2753 | 3.2307 / 8.5647 / 11.7923 |

### FP32

| Sequence length | Head dimension | Dense PyTorch | Compiled backward | Triton backward |
|---:|---:|---:|---:|---:|
| 128 | 16 | 0.1282 / 0.3492 / 0.6500 | 0.0212 / 0.2142 / 0.3645 | 0.0199 / 0.1081 / 0.1716 |
| 128 | 32 | 0.1332 / 0.3626 / 0.6564 | 0.0183 / 0.2194 / 0.3631 | 0.0191 / 0.1133 / 0.1759 |
| 128 | 64 | 0.1333 / 0.3728 / 0.7041 | 0.0204 / 0.2274 / 0.3715 | 0.0195 / 0.1183 / 0.1736 |
| 128 | 128 | 0.1391 / 0.3627 / 0.6816 | 0.0210 / 0.2165 / 0.3718 | 0.0200 / 0.1218 / 0.1889 |
| 256 | 16 | 0.1417 / 0.3604 / 0.6755 | 0.0176 / 0.2218 / 0.3634 | 0.0193 / 0.1122 / 0.1762 |
| 256 | 32 | 0.1392 / 0.3682 / 0.6705 | 0.0175 / 0.2308 / 0.3799 | 0.0185 / 0.1203 / 0.1796 |
| 256 | 64 | 0.1387 / 0.3601 / 0.6675 | 0.0204 / 0.2283 / 0.3689 | 0.0204 / 0.1167 / 0.1753 |
| 256 | 128 | 0.1479 / 0.3830 / 0.6887 | 0.0258 / 0.2333 / 0.3806 | 0.0259 / 0.1270 / 0.1895 |
| 512 | 16 | 0.1593 / 0.4153 / 0.7412 | 0.0195 / 0.2451 / 0.4179 | 0.0206 / 0.1205 / 0.1912 |
| 512 | 32 | 0.1551 / 0.4069 / 0.7403 | 0.0239 / 0.2513 / 0.3973 | 0.0239 / 0.1260 / 0.1824 |
| 512 | 64 | 0.1460 / 0.3958 / 0.7211 | 0.0318 / 0.2523 / 0.4082 | 0.0328 / 0.1271 / 0.1955 |
| 512 | 128 | 0.1463 / 0.3772 / 0.6868 | 0.0441 / 0.2327 / 0.3798 | 0.0441 / 0.2223 / 0.2600 |
| 1024 | 16 | 0.1484 / 0.3889 / 0.7180 | 0.0297 / 0.2389 / 0.4057 | 0.0297 / 0.1219 / 0.1864 |
| 1024 | 32 | 0.1421 / 0.4241 / 0.7134 | 0.0420 / 0.2424 / 0.4020 | 0.0420 / 0.1464 / 0.1905 |
| 1024 | 64 | 0.1393 / 0.3758 / 0.7662 | 0.0563 / 0.2525 / 0.4011 | 0.0563 / 0.1669 / 0.2068 |
| 1024 | 128 | 0.1444 / 0.3851 / 0.6860 | 0.0828 / 0.2532 / 0.4009 | 0.0828 / 0.4311 / 0.4987 |
| 2048 | 16 | 0.1516 / 0.3888 / 0.7141 | 0.0522 / 0.2391 / 0.4111 | 0.0522 / 0.1935 / 0.2213 |
| 2048 | 32 | 0.1475 / 0.3836 / 0.7063 | 0.0768 / 0.2448 / 0.3860 | 0.0768 / 0.2795 / 0.3258 |
| 2048 | 64 | 0.1463 / 0.3827 / 0.7061 | 0.1055 / 0.2448 / 0.3797 | 0.1055 / 0.3226 / 0.3974 |
| 2048 | 128 | 0.1597 / 0.3779 / 0.7041 | 0.1547 / 0.2315 / 0.3968 | 0.1548 / 0.8479 / 0.9770 |
| 4096 | 16 | 0.3697 / 0.7413 / 1.1049 | 0.0953 / 0.3420 / 0.4362 | 0.0953 / 0.3779 / 0.4321 |
| 4096 | 32 | 0.3820 / 0.7159 / 1.0926 | 0.1463 / 0.3767 / 0.5182 | 0.1464 / 0.5478 / 0.6431 |
| 4096 | 64 | 0.4025 / 0.7731 / 1.1674 | 0.2058 / 0.4259 / 0.6287 | 0.2058 / 0.6379 / 0.7844 |
| 4096 | 128 | 0.4454 / 0.9001 / 1.3302 | 0.3061 / 0.5733 / 0.8774 | 0.3061 / 1.6876 / 1.9468 |
| 8192 | 16 | 1.2545 / 2.4444 / 3.6935 | 0.2508 / 0.9120 / 1.1582 | 0.2508 / 0.7976 / 1.0342 |
| 8192 | 32 | 1.3058 / 2.4321 / 3.7313 | 0.3891 / 1.0229 / 1.4075 | 0.3882 / 1.2316 / 1.6150 |
| 8192 | 64 | 1.4081 / 2.6593 / 4.0531 | 0.4741 / 1.3230 / 1.7952 | 0.4741 / 1.4198 / 1.8892 |
| 8192 | 128 | 1.6437 / 3.1324 / 4.7703 | 0.7209 / 1.9005 / 2.6205 | 0.7208 / 3.7764 / 4.4913 |
| 16384 | 16 | 4.3827 / 8.7061 / 13.0709 | 0.7915 / 2.8974 / 3.6830 | 0.7915 / 2.2241 / 3.0116 |
| 16384 | 32 | 4.6387 / 8.8146 / 13.4416 | 1.0721 / 3.3967 / 4.4606 | 1.0711 / 3.2625 / 4.3265 |
| 16384 | 64 | 5.0587 / 9.6358 / 14.6894 | 1.2421 / 4.4759 / 5.7070 | 1.2411 / 3.5446 / 4.7535 |
| 16384 | 128 | 6.1420 / 11.7797 / 17.9090 | 2.0848 / 7.1346 / 9.2159 | 2.0839 / 8.8433 / 10.9179 |
| 32768 | 16 | 17.4818 / 34.5682 / 52.0387 | 2.2555 / 12.0643 / 14.3075 | 2.2536 / 6.6857 / 8.9335 |
| 32768 | 32 | 18.1156 / 34.7209 / 52.8313 | 3.5507 / 13.3289 / 16.8776 | 3.5492 / 11.3357 / 14.8700 |
| 32768 | 64 | 19.7543 / 37.8431 / 57.5847 | 4.0088 / 17.5084 / 21.5060 | 4.0121 / 12.9009 / 16.8675 |
| 32768 | 128 | 24.0447 / 46.4159 / 70.4371 | 6.9514 / 28.1344 / 35.0669 | 6.9530 / 32.2345 / 39.1690 |
| 65536 | 16 | 67.9425 / 132.3532 / 200.2975 | 8.2207 / 44.4242 / 52.6306 | 8.2207 / 24.1766 / 32.3901 |
| 65536 | 32 | 70.6603 / 135.0269 / 205.6982 | 12.9792 / 49.8995 / 62.7794 | 12.9782 / 42.7684 / 55.7415 |
| 65536 | 64 | 78.1260 / 149.6322 / 227.7531 | 14.2470 / 68.6828 / 82.9246 | 14.2479 / 49.1430 / 63.3652 |
| 65536 | 128 | 94.1399 / 186.3793 / 280.4635 | 25.1330 / 113.7418 / 138.8954 | 25.1310 / 122.2123 / 147.3294 |

### Observations

- All 80 batch-size-1 configurations completed for all three implementations. FlashAttention with compiled backward reduced end-to-end time in every configuration compared with dense PyTorch.
- The optional Triton kernel reduced standalone backward time relative to compiled backward in all 40 BF16 cases and 26 of 40 FP32 cases. At 65,536 tokens and head dimension 128 in BF16, end-to-end time fell from 130.36 ms with dense PyTorch to 62.28 ms with compiled backward and 11.79 ms with Triton backward. At the same shape in FP32, compiled backward was faster end to end (138.90 ms versus 147.33 ms with Triton backward).

## Single-node all-reduce on CPU

Local Apple M1 Pro with 16 GiB RAM, PyTorch 2.11.0, and Gloo. Each rank held one FP32 tensor of the listed size in decimal units. Each configuration used 5 warm-up calls and 30 timed calls. The reported latency is the elapsed wall time from the first rank entering the measured loop to the last rank finishing it, divided by 30.

| Tensor size per rank | 2 processes (ms) | 4 processes (ms) | 6 processes (ms) |
|---|---:|---:|---:|
| 1 MB | 0.734 | 1.667 | 3.445 |
| 10 MB | 3.486 | 7.598 | 13.251 |
| 100 MB | 35.483 | 73.161 | 124.804 |
| 1 GB | 349.860 | 870.550 | 2424.954 |

Each tensor size took longer as the process count increased. From 100 MB to 1 GB, latency grew about 9.9× with two processes and 19.4× with six. At 1 GB, six ranks hold 6 GB of input tensors on the same machine, so memory pressure may contribute to the larger increase.

Raw results for [2 processes](artifacts/logs/distributed/cpu-2.csv), [4 processes](artifacts/logs/distributed/cpu-4.csv), and [6 processes](artifacts/logs/distributed/cpu-6.csv).

## Single-node all-reduce on GPU

The Modal run used six B200 GPUs in one container and ran the 2-, 4-, and 6-rank sweeps sequentially on that machine. Each rank used one GPU and NCCL with PyTorch 2.11.0 and CUDA 13.0. The sweep used the same FP32 tensor sizes as the CPU run (1 MB, 10 MB, 100 MB, and 1 GB per rank), with 5 warm-up calls and 30 measured calls per configuration.

Each rank synchronizes its own GPU after warm-up and after each timed `all_reduce`. The timer spans the entire measured loop. The reported latency is the wall time from the first rank starting the loop to the last rank finishing it, divided by 30. The benchmark collects timestamps after the timed loop.

```bash
mkdir -p cs336_systems/artifacts/logs/distributed
modal run -m cs336_systems.submit_modal --gpu B200:6 \
  --module cs336_systems.all_reduce_benchmark --device cuda \
  --world-size 2 4 6 --sizes-mb 1 10 100 1000 \
  > cs336_systems/artifacts/logs/distributed/gpu-b200.log 2>&1
```

| Tensor size per rank | 2 GPUs (ms) | 4 GPUs (ms) | 6 GPUs (ms) |
|---|---:|---:|---:|
| 1 MB | 0.034 | 0.048 | 0.047 |
| 10 MB | 0.064 | 0.078 | 0.109 |
| 100 MB | 0.247 | 0.292 | 0.310 |
| 1 GB | 1.812 | 2.380 | 2.608 |

Latency increased with tensor size at every GPU count. At 1 MB, four and six GPUs had nearly identical timings. At 1 GB, latency rose by 44% from two to six GPUs, compared with about 6.9× from two to six processes in the local CPU run.

[Raw Modal log](artifacts/logs/distributed/gpu-b200.log) · [Modal run](https://modal.com/apps/lanzhgx/main/ap-JcvLH6hzpBnmdnUekd5u6x)
