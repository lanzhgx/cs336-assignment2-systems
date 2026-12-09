"""Submit one benchmark to Modal, e.g. modal run -m cs336_systems.modal_benchmark --mode train."""

import argparse
import os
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
    .apt_install("build-essential")
    .add_local_dir(ROOT / "cs336_systems", f"{REMOTE}/cs336_systems", ignore=["**/__pycache__/**"])
    .add_local_dir(ROOT / "cs336-basics/cs336_basics", f"{REMOTE}/cs336_basics", ignore=["**/__pycache__/**"])
)


@app.function(image=image, gpu="B200", timeout=1800)
def benchmark(
    args: list[str],
    profile: bool,
    pytorch_trace: bool = True,
    memory_snapshot: bool = False,
) -> tuple[bytes | None, bytes | None]:
    command = [f"{REMOTE}/.venv/bin/python", "-m", "cs336_systems.benchmark", "--device", "cuda", *args]

    with TemporaryDirectory() as directory:
        output = Path(directory) / "benchmark"
        snapshot = Path(directory) / "memory_snapshot.pickle"
        env = None
        if memory_snapshot:
            command += ["--memory-snapshot", str(snapshot)]
            # Native source-line lookup can fail while serializing CUDA allocation stacks.
            env = {**os.environ, "TORCH_DISABLE_ADDR2LINE": "1"}
        if profile:
            pytorch_flags = ["--pytorch=functions-trace,autograd-shapes-nvtx"] if pytorch_trace else []
            memory_flags = ["--cuda-memory-usage=true"] if memory_snapshot else []
            command = [
                "nsys", "profile", "--trace=cuda,nvtx", *pytorch_flags, *memory_flags, "--sample=none", "--cpuctxsw=none",
                "--capture-range=nvtx", "--nvtx-capture=measure", "--capture-range-end=stop",
                "-e", "NSYS_NVTX_PROFILER_REGISTER_ONLY=0", "--output", str(output), *command, "--nvtx",
            ]
        subprocess.run(command, check=True, env=env)
        return (
            output.with_suffix(".nsys-rep").read_bytes() if profile else None,
            snapshot.read_bytes() if memory_snapshot else None,
        )


@app.local_entrypoint()
def main(*args):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--trace-file", type=Path)
    parser.add_argument("--memory-snapshot", type=Path, help="Download a CUDA memory snapshot to this local path")
    parser.add_argument("--no-pytorch-trace", action="store_true", help="Record manual NVTX ranges without automatic PyTorch instrumentation")
    options, benchmark_args = parser.parse_known_args(args)
    outputs = (options.trace_file, options.memory_snapshot)
    destinations = [path.resolve() for path in outputs if path is not None]
    if len(set(destinations)) != len(destinations):
        parser.error("The Nsight report and memory snapshot need distinct filenames.")
    for path in destinations:
        if path.exists() or not path.parent.is_dir():
            parser.error(f"Choose a new output filename in an existing directory: {path}")

    artifacts = benchmark.remote(
        benchmark_args,
        options.trace_file is not None,
        not options.no_pytorch_trace,
        options.memory_snapshot is not None,
    )
    for output, contents in zip(outputs, artifacts, strict=True):
        if output is not None and contents is not None:
            with output.open("xb") as file:
                file.write(contents)
            print(f"Saved {output}")
