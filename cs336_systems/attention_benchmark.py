"""Benchmark FP32 scaled dot-product attention on CUDA."""

import argparse
import csv
import sys
from itertools import product
from statistics import mean
from timeit import default_timer

import torch

from cs336_basics.model import scaled_dot_product_attention

BATCH_SIZE = 8


def benchmark_case(
    head_dim: int, seq_len: int, warmup_steps: int, measure_steps: int, *, compile_attention: bool = False
) -> tuple[float, float, float]:
    attention = scaled_dot_product_attention
    if compile_attention:
        # Each shape gets its own specialization without consuming the sweep's recompile budget.
        torch.compiler.reset()
        attention = torch.compile(attention, fullgraph=True, dynamic=False)
        warmup_steps = max(1, warmup_steps)

    shape = (BATCH_SIZE, seq_len, head_dim)
    q, k, v = (
        torch.randn(shape, device="cuda", dtype=torch.float32, requires_grad=True)
        for _ in range(3)
    )
    grad_output = torch.ones(shape, device="cuda", dtype=torch.float32)
    forward_times = []
    backward_times = []
    pre_backward_bytes = 0

    for step in range(warmup_steps + measure_steps):
        q.grad = k.grad = v.grad = None
        torch.cuda.synchronize()

        forward_start = default_timer()
        output = attention(q, k, v)
        torch.cuda.synchronize()
        forward_ms = (default_timer() - forward_start) * 1_000

        if step >= warmup_steps:
            pre_backward_bytes = max(pre_backward_bytes, torch.cuda.memory_allocated())

        backward_start = default_timer()
        output.backward(grad_output)
        torch.cuda.synchronize()
        backward_ms = (default_timer() - backward_start) * 1_000
        del output

        if step >= warmup_steps:
            forward_times.append(forward_ms)
            backward_times.append(backward_ms)

    return mean(forward_times), mean(backward_times), pre_backward_bytes / 2**20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head-dims", nargs="+", type=int, default=[16, 32, 64, 128])
    parser.add_argument("--sequence-lengths", nargs="+", type=int, default=[256, 1024, 4096, 8192, 16384])
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--measure-steps", type=int, default=100)
    parser.add_argument("--compile", action="store_true", help="Compile attention with torch.compile")
    args = parser.parse_args()
    if min(*args.head_dims, *args.sequence_lengths, args.measure_steps) <= 0 or args.warmup_steps < 0:
        parser.error("dimensions, sequence lengths, and measure steps must be positive, and warm-up steps must be nonnegative")
    if not torch.cuda.is_available():
        parser.error("this benchmark requires CUDA")

    writer = csv.writer(sys.stdout)
    writer.writerow(["head_dim", "seq_len", "forward_mean_ms", "backward_mean_ms", "pre_backward_max_mib", "status"])
    sys.stdout.flush()
    for head_dim, seq_len in product(args.head_dims, args.sequence_lengths):
        try:
            forward_ms, backward_ms, memory_mib = benchmark_case(
                head_dim, seq_len, args.warmup_steps, args.measure_steps, compile_attention=args.compile
            )
        except torch.cuda.OutOfMemoryError:
            row = [head_dim, seq_len, "", "", "", "oom"]
        else:
            row = [head_dim, seq_len, f"{forward_ms:.3f}", f"{backward_ms:.3f}", f"{memory_mib:.2f}", "ok"]
        if row[-1] == "oom":
            # Clear unused cached blocks after the failed case has unwound.
            torch.cuda.empty_cache()
        writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
