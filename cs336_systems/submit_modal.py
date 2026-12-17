"""Run a Python module or local script on the assignment Modal image."""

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
def run_python(
    python_args: list[str],
    script: tuple[str, bytes] | None,
    profile: bool,
    pytorch_trace: bool,
    capture_nvtx: str | None,
    memory_snapshot: bool,
) -> tuple[bytes | None, bytes | None]:
    with TemporaryDirectory() as directory:
        directory = Path(directory)
        command = [f"{REMOTE}/.venv/bin/python"]
        env = os.environ.copy()
        if script is not None:
            name, source = script
            script_path = directory / name
            script_path.write_bytes(source)
            command.append(str(script_path))
            import_paths = [REMOTE, env.get("PYTHONPATH", "")]
            env["PYTHONPATH"] = os.pathsep.join(path for path in import_paths if path)
        command.extend(python_args)

        output = directory / "trace"
        snapshot = directory / "memory_snapshot.pickle"
        if memory_snapshot:
            command += ["--memory-snapshot", str(snapshot)]
            # Native source-line lookup can fail while serializing CUDA allocation stacks.
            env["TORCH_DISABLE_ADDR2LINE"] = "1"
        if profile:
            pytorch_flags = ["--pytorch=functions-trace,autograd-shapes-nvtx"] if pytorch_trace else []
            memory_flags = ["--cuda-memory-usage=true"] if memory_snapshot else []
            capture_flags = []
            if capture_nvtx:
                capture_flags = [
                    "--capture-range=nvtx", f"--nvtx-capture={capture_nvtx}", "--capture-range-end=stop",
                    "-e", "NSYS_NVTX_PROFILER_REGISTER_ONLY=0",
                ]
            command = [
                "nsys", "profile", "--trace=cuda,nvtx", *pytorch_flags, *memory_flags, "--sample=none", "--cpuctxsw=none",
                *capture_flags, "--output", str(output), *command,
            ]
        subprocess.run(command, check=True, env=env)
        return (
            output.with_suffix(".nsys-rep").read_bytes() if profile else None,
            snapshot.read_bytes() if memory_snapshot else None,
        )


@app.local_entrypoint()
def main(*args):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Place launcher options before --module NAME or --script PATH. Remaining arguments go to Python.",
        allow_abbrev=False,
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--module", help="Run an importable Python module using python -m")
    target.add_argument("--script", type=Path, help="Upload and run a standalone local Python file")
    parser.add_argument("--gpu", help="Override the default B200 allocation, for example B200:6")
    parser.add_argument("--trace-file", type=Path, help="Download an Nsight Systems report to this local path")
    parser.add_argument("--capture-nvtx", help="Limit Nsight capture to this NVTX range")
    parser.add_argument("--memory-snapshot", type=Path, help="Ask the script to save --memory-snapshot and download the pickle")
    parser.add_argument("--pytorch-trace", action=argparse.BooleanOptionalAction, help="Enable automatic PyTorch instrumentation in Nsight")

    # Split at the target so even arguments named like launcher options can be forwarded.
    target_index = next((i for i, arg in enumerate(args) if arg.partition("=")[0] in ("--module", "--script")), len(args))
    boundary = target_index
    if target_index < len(args):
        boundary += 1 if "=" in args[target_index] else 2
    options = parser.parse_args(args[:boundary])
    python_args = list(args[boundary:])

    script = None
    if options.module is not None:
        python_args = ["-m", options.module, *python_args]
    else:
        if not options.script.is_file():
            parser.error(f"Script file not found: {options.script}")
        script = (options.script.name, options.script.read_bytes())

    outputs = (options.trace_file, options.memory_snapshot)
    destinations = [path.resolve() for path in outputs if path is not None]
    if len(set(destinations)) != len(destinations):
        parser.error("The Nsight report and memory snapshot need distinct filenames.")
    for path in destinations:
        if path.exists() or not path.parent.is_dir():
            parser.error(f"Choose a new output filename in an existing directory: {path}")

    runner = run_python.with_options(gpu=options.gpu) if options.gpu else run_python
    artifacts = runner.remote(
        python_args,
        script,
        options.trace_file is not None,
        bool(options.pytorch_trace),
        options.capture_nvtx,
        options.memory_snapshot is not None,
    )
    for output, contents in zip(outputs, artifacts, strict=True):
        if output is not None and contents is not None:
            with output.open("xb") as file:
                file.write(contents)
            print(f"Saved {output}")
