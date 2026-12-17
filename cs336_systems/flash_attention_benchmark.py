"""Compare causal dense PyTorch and FlashAttention-2 on a single CUDA GPU."""

import argparse
import csv
import sys
from functools import partial
from itertools import product

import torch
from triton.testing import do_bench

from cs336_basics.model import scaled_dot_product_attention
from cs336_systems.flash_attention_triton import FlashAttentionTriton, FlashAttentionTritonBackward


def _measure(phases, phase, fn, warmup_ms, repeat_ms):
    try:
        fn()
        torch.cuda.synchronize()
        phases[phase] = f"{do_bench(fn, warmup=warmup_ms, rep=repeat_ms, return_mode='median'):.4f}"
    except torch.cuda.OutOfMemoryError:
        phases[phase] = "OOM"
    if phases[phase] == "OOM":
        torch.cuda.empty_cache()


def _measure_case(attention, inputs, upstream, warmup_ms, repeat_ms):
    def forward():
        return attention(*inputs)

    def forward_backward():
        return torch.autograd.grad(forward(), inputs, upstream)

    phases = {"forward": "", "backward": "", "forward_backward": ""}
    _measure(phases, "forward", forward, warmup_ms, repeat_ms)
    if phases["forward"] == "OOM":
        return phases.values()

    output = forward()
    _measure(
        phases,
        "backward",
        partial(torch.autograd.grad, output, inputs, upstream, retain_graph=True),
        warmup_ms,
        repeat_ms,
    )
    del output
    _measure(phases, "forward_backward", forward_backward, warmup_ms, repeat_ms)
    return phases.values()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-lengths", nargs="+", type=int, default=[2**power for power in range(7, 17)])
    parser.add_argument("--head-dims", nargs="+", type=int, default=[16, 32, 64, 128])
    parser.add_argument("--dtypes", nargs="+", choices=["bf16", "fp32"], default=["bf16", "fp32"])
    parser.add_argument("--warmup-ms", type=int, default=10)
    parser.add_argument("--repeat-ms", type=int, default=30)
    args = parser.parse_args()
    if min(*args.sequence_lengths, *args.head_dims, args.warmup_ms, args.repeat_ms) <= 0:
        parser.error("all dimensions and durations must be positive")
    if not torch.cuda.is_available():
        parser.error("this benchmark requires CUDA")

    print(f"{torch.cuda.get_device_name()}, PyTorch {torch.__version__}", file=sys.stderr, flush=True)
    torch.manual_seed(42)
    writer = csv.writer(sys.stdout)
    writer.writerow(["seq_len", "head_dim", "dtype", "implementation", "forward_ms", "backward_ms", "forward_backward_ms"])

    for length, dim, precision in product(args.sequence_lengths, args.head_dims, args.dtypes):
        dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[precision]
        inputs = tuple(torch.randn(1, length, dim, device="cuda", dtype=dtype, requires_grad=True) for _ in range(3))
        upstream = torch.randn_like(inputs[0])
        idx = torch.arange(length, device="cuda")

        try:
            mask = idx[:, None] >= idx
        except torch.cuda.OutOfMemoryError:
            mask = None
        if mask is None:
            writer.writerow([length, dim, precision, "pytorch", "OOM", "", ""])
            torch.cuda.empty_cache()
        else:
            latencies = _measure_case(partial(scaled_dot_product_attention, mask=mask), inputs, upstream, args.warmup_ms, args.repeat_ms)
            writer.writerow([length, dim, precision, "pytorch", *latencies])
        del mask
        sys.stdout.flush()

        torch.compiler.reset()
        for name, impl in (("flash_compiled_backward", FlashAttentionTriton), ("flash_triton_backward", FlashAttentionTritonBackward)):

            def flash(q, k, v):
                return impl.apply(q, k, v, True)

            latencies = _measure_case(flash, inputs, upstream, args.warmup_ms, args.repeat_ms)
            writer.writerow([length, dim, precision, name, *latencies])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
