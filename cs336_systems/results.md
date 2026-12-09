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
