"""Command-line skeleton for the end-to-end Transformer benchmark."""

import argparse
import math
from contextlib import nullcontext
from unittest.mock import patch

from einops import einsum
import numpy as np
from timeit import default_timer
import torch

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.data import get_batch
from cs336_basics.nn_utils import cross_entropy, softmax
from cs336_basics.optimizer import AdamW

@torch.cuda.nvtx.range("scaled dot product attention")
def annotated_attention(Q, K, V, mask=None):
    with torch.cuda.nvtx.range("computing attention scores"):
        scores = einsum(Q, K, "... query d_k, ... key d_k -> ... query key")
    with torch.cuda.nvtx.range("scale and mask"):
        scores = scores / math.sqrt(K.shape[-1])
        if mask is not None:
            scores = torch.where(mask, scores, float("-inf"))
    with torch.cuda.nvtx.range("computing softmax"):
        weights = softmax(scores, dim=-1)
    with torch.cuda.nvtx.range("final matmul"):
        return einsum(weights, V, "... query key, ... key d_v -> ... query d_v")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    model = parser.add_argument_group("model and data (small model by default)")
    model.add_argument("--d-model", type=int, default=768, help="Embedding width")
    model.add_argument("--d-ff", type=int, default=3072, help="Feed-forward width")
    model.add_argument("--num-layers", type=int, default=12, help="Transformer blocks")
    model.add_argument("--num-heads", type=int, default=12, help="Attention heads")
    model.add_argument("--vocab-size", type=int, default=10_000, help="Vocabulary size")
    model.add_argument("--context-length", type=int, default=512, help="Tokens per sequence")
    model.add_argument("--batch-size", type=int, default=4, help="Sequences per batch")

    run = parser.add_argument_group("benchmark")
    run.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu", help="PyTorch device")
    run.add_argument(
        "--mode", choices=["forward", "forward-backward", "train"], default="forward",
        help="Work per step (train includes the optimizer update)",
    )
    run.add_argument("--warmup-steps", type=int, default=5, help="Untimed steps")
    run.add_argument("--measure-steps", type=int, default=10, help="Timed steps")
    run.add_argument("--bf16", action="store_true", help="Use BF16 autocast for forward and loss")
    run.add_argument("--checkpoint-blocks", type=int, default=0, help="Consecutive blocks per checkpoint (0 disables checkpointing)")
    run.add_argument("--compile-blocks", action="store_true", help="Compile each Transformer block")
    run.add_argument("--compile-model", action="store_true", help="Compile the entire Transformer model")
    run.add_argument("--nvtx", action="store_true", help="Annotate CUDA benchmark phases for Nsight Systems")
    run.add_argument("--memory-snapshot", metavar="PATH", help="Save a CUDA memory snapshot of the measured steps")
    run.add_argument("--peak-memory", action="store_true", help="Print peak CUDA memory allocated during measurement")
    args = parser.parse_args()
    if args.nvtx and args.device != "cuda":
        parser.error("--nvtx requires --device cuda")
    if args.memory_snapshot is not None and args.device != "cuda":
        parser.error("--memory-snapshot requires --device cuda")
    if args.peak_memory and args.device != "cuda":
        parser.error("--peak-memory requires --device cuda")
    for name in ("d_model", "d_ff", "num_layers", "num_heads", "vocab_size",
                 "context_length", "batch_size", "measure_steps"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.d_model % args.num_heads:
        parser.error("--d-model must be divisible by --num-heads")
    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be nonnegative")
    if args.checkpoint_blocks < 0:
        parser.error("--checkpoint-blocks must be nonnegative")
    if args.checkpoint_blocks and args.mode == "forward":
        parser.error("--checkpoint-blocks requires a mode with backward")
    if args.compile_model and (args.compile_blocks or args.nvtx):
        parser.error("--compile-model requires block compilation and NVTX instrumentation to be disabled")
    return args


def run_benchmark(args: argparse.Namespace) -> None:
    """Set up the model and batch, run the selected mode, and summarize timings."""
    rng = np.random.default_rng(42)
    dataset = rng.integers(0, args.vocab_size, size=10 * args.context_length, dtype=np.int64)
    model = BasicsTransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff
    ).to(args.device)
    if args.compile_blocks:
        for block in model.layers:
            block.compile(fullgraph=True)
    if args.compile_model:
        model.compile(fullgraph=True)
    optimizer = AdamW(model.parameters())

    def synchronize():
        if args.device == "cuda":
            torch.cuda.synchronize()
        elif args.device == "mps":
            torch.mps.synchronize()

    span = torch.cuda.nvtx.range if args.nvtx else nullcontext
    grad_context = torch.no_grad if args.mode == "forward" else nullcontext

    def run_step(x, y):
        optimizer.zero_grad(set_to_none=True)
        autocast = (
            torch.autocast(device_type=args.device, dtype=torch.bfloat16)
            if args.bf16 else nullcontext()
        )
        with grad_context(), autocast:
            with span("forward"):
                y_pred = model(x, checkpoint_blocks=args.checkpoint_blocks)
            if args.mode == "forward":
                return
            with span("loss"):
                loss = cross_entropy(y_pred, y)
        with span("backward"):
            loss.backward()
        if args.mode == "train":
            with span("optimizer"):
                optimizer.step()

    for _ in range(args.warmup_steps):
        x, y = get_batch(dataset, args.batch_size, args.context_length, args.device)
        run_step(x, y)

    synchronize()
    metrics = []
    attention = (patch("cs336_basics.model.scaled_dot_product_attention", annotated_attention)
                 if args.nvtx else nullcontext())
    if args.peak_memory or args.memory_snapshot is not None:
        torch.cuda.reset_peak_memory_stats()
    if args.memory_snapshot is not None:
        torch.cuda.memory._record_memory_history(max_entries=1_000_000)
    try:
        with attention, span("measure"):
            for _ in range(args.measure_steps):
                x, y = get_batch(dataset, args.batch_size, args.context_length, args.device)
                synchronize()
                with span("step"):
                    start = default_timer()
                    run_step(x, y)
                    synchronize()
                    metrics.append((default_timer() - start) * 1000)
        if args.memory_snapshot is not None:
            torch.cuda.memory._dump_snapshot(args.memory_snapshot)
    finally:
        if args.memory_snapshot is not None:
            torch.cuda.memory._record_memory_history(enabled=None)

    if args.peak_memory or args.memory_snapshot is not None:
        print(f"Peak CUDA allocated: {torch.cuda.max_memory_allocated() / 2**30:.4f} GiB")
    print(f"{args.mode}: mean {np.mean(metrics):.3f} ms, std {np.std(metrics):.3f} ms")


if __name__ == "__main__":
    run_benchmark(parse_args())
