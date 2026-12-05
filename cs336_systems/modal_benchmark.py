"""Submit one benchmark to Modal, e.g. modal run -m cs336_systems.modal_benchmark --mode train."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import modal


ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/root/assignment2"
app = modal.App("cs336-benchmark")

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-base-ubuntu24.04", add_python="3.12")
    .apt_install("cuda-nsight-systems-13-0")
    .pip_install("uv")
    .workdir(REMOTE)
    .add_local_file(ROOT / "pyproject.toml", f"{REMOTE}/pyproject.toml", copy=True)
    .add_local_file(ROOT / "uv.lock", f"{REMOTE}/uv.lock", copy=True)
    .add_local_file(ROOT / "cs336-basics/pyproject.toml", f"{REMOTE}/cs336-basics/pyproject.toml", copy=True)
    .run_commands("uv sync --frozen --no-install-local", "nsys --version")
    .add_local_dir(ROOT / "cs336_systems", f"{REMOTE}/cs336_systems", ignore=["**/__pycache__/**"])
    .add_local_dir(ROOT / "cs336-basics/cs336_basics", f"{REMOTE}/cs336_basics", ignore=["**/__pycache__/**"])
)


@app.function(image=image, gpu="B200", timeout=1800)
def benchmark(args: list[str], profile: bool, pytorch_trace: bool = True) -> bytes | None:
    command = [f"{REMOTE}/.venv/bin/python", "-m", "cs336_systems.benchmark", "--device", "cuda", *args]
    if not profile:
        subprocess.run(command, check=True)
        return None

    with TemporaryDirectory() as directory:
        output = Path(directory) / "benchmark"
        pytorch_flags = ["--pytorch=functions-trace,autograd-shapes-nvtx"] if pytorch_trace else []
        subprocess.run(
            ["nsys", "profile", "--trace=cuda,nvtx", *pytorch_flags, "--sample=none", "--cpuctxsw=none",
             "--capture-range=nvtx", "--nvtx-capture=measure", "--capture-range-end=stop",
             "-e", "NSYS_NVTX_PROFILER_REGISTER_ONLY=0", "--output", str(output), *command, "--nvtx"], check=True,
        )
        return output.with_suffix(".nsys-rep").read_bytes()


@app.local_entrypoint()
def main(*args):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--trace-file", type=Path)
    parser.add_argument("--no-pytorch-trace", action="store_true", help="Record manual NVTX ranges without automatic PyTorch instrumentation")
    options, benchmark_args = parser.parse_known_args(args)
    output = options.trace_file
    if output is not None and (output.exists() or not output.parent.is_dir()):
        parser.error("Choose a new trace filename in an existing directory.")

    report = benchmark.remote(benchmark_args, output is not None, not options.no_pytorch_trace)
    if output is not None:
        with output.open("xb") as file:
            file.write(report)
        print(f"Saved {output}")
