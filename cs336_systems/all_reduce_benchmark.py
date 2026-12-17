"""Benchmark single-node FP32 all-reduce with Gloo on CPU or NCCL on CUDA."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def benchmark_worker(rank, world_size, rendezvous, device, sizes_mb, warmup_steps, measure_steps):
    use_cuda = device == "cuda"
    if use_cuda:
        torch.cuda.set_device(rank)
    backend = "nccl" if use_cuda else "gloo"
    dist.init_process_group(backend, init_method=rendezvous, rank=rank, world_size=world_size)
    try:
        for size_mb in sizes_mb:
            # Four bytes per FP32 element. Zeros stay unchanged across repeated sums.
            tensor = torch.zeros(size_mb * 1_000_000 // 4, dtype=torch.float32, device=device)
            for _ in range(warmup_steps):
                dist.all_reduce(tensor)

            if use_cuda:
                torch.cuda.synchronize()
            start = perf_counter()
            for _ in range(measure_steps):
                dist.all_reduce(tensor)
                if use_cuda:
                    torch.cuda.synchronize()
            end = perf_counter()

            # All ranks use the same monotonic clock on this machine.
            intervals = [None] * world_size if rank == 0 else None
            dist.gather_object((start, end), intervals, dst=0)
            if rank == 0:
                first_start = min(start for start, _ in intervals)
                last_end = max(end for _, end in intervals)
                total_ms = (last_end - first_start) * 1_000
                print(f"{world_size},{size_mb},{total_ms:.3f},{total_ms / measure_steps:.3f}", flush=True)
            del tensor
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Device used for all-reduce")
    parser.add_argument("--world-size", type=int, nargs="+", choices=[2, 4, 6], default=[2], help="Worker counts to run sequentially")
    parser.add_argument("--sizes-mb", type=int, nargs="+", default=[1, 10], help="Tensor sizes per process in decimal MB")
    parser.add_argument("--warmup-steps", type=int, default=5, help="Untimed all-reduces per size")
    parser.add_argument("--measure-steps", type=int, default=30, help="Timed all-reduces per size")
    args = parser.parse_args()
    if min(args.sizes_mb) <= 0 or args.warmup_steps < 0 or args.measure_steps <= 0:
        parser.error("sizes and measure steps must be positive, and warm-up steps must be nonnegative")
    if args.device == "cuda":
        if not dist.is_available() or not dist.is_nccl_available():
            parser.error("CUDA all-reduce requires a PyTorch build with NCCL support")
        if torch.cuda.device_count() < max(args.world_size):
            parser.error("CUDA all-reduce requires one visible GPU per worker on this machine")
        print(f"{torch.cuda.get_device_name(0)}, PyTorch {torch.__version__}, NCCL", file=sys.stderr, flush=True)
    elif not dist.is_available() or not dist.is_gloo_available():
        parser.error("CPU all-reduce requires a PyTorch build with Gloo support")

    print("world_size,size_mb,total_ms,ms_per_all_reduce", flush=True)
    for world_size in args.world_size:
        with TemporaryDirectory() as directory:
            rendezvous = (Path(directory).resolve() / "rendezvous").as_uri()
            mp.spawn(
                benchmark_worker,
                args=(world_size, rendezvous, args.device, args.sizes_mb, args.warmup_steps, args.measure_steps),
                nprocs=world_size,
                join=True,
            )


if __name__ == "__main__":
    main()
