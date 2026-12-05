"""Show CUDA kernel timings for a single captured training step."""

import argparse
from collections import Counter
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory


PHASES = ("forward", "loss", "backward", "optimizer")
KERNELS_BY_PHASE = """
SELECT phase.text, kernel.start, kernel.end, names.value
FROM CUPTI_ACTIVITY_KIND_KERNEL AS kernel
JOIN CUPTI_ACTIVITY_KIND_RUNTIME AS launch USING (correlationId)
JOIN StringIds AS names ON names.id = kernel.demangledName
JOIN NVTX_EVENTS AS phase
    ON launch.start >= phase.start AND launch.start < phase.end
WHERE phase.text IN ('forward', 'loss', 'backward', 'optimizer', 'step')
ORDER BY kernel.start
"""


def summarize(db, top):
    # The capture contains one benchmark process. Backward can launch from a
    # worker thread while the main thread is inside loss.backward().
    for phase in (*PHASES, "step"):
        count, = db.execute(
            "SELECT count(*) FROM NVTX_EVENTS WHERE text = ? AND end > start",
            (phase,),
        ).fetchone()
        if count != 1:
            raise ValueError(f"Expected one {phase!r} range, found {count}")

    kernels = {phase: [] for phase in (*PHASES, "step")}
    for phase, start, end, name in db.execute(KERNELS_BY_PHASE):
        kernels[phase].append((start, end, name))

    training = [kernel for phase in PHASES for kernel in kernels[phase]]
    if Counter(training) != Counter(kernels["step"]):
        raise ValueError("The four phases do not account for every step kernel exactly once")

    kernels["forward + loss + backward"] = [
        kernel for phase in PHASES[:3] for kernel in kernels[phase]
    ]
    for phase, rows in kernels.items():
        totals = Counter()
        calls = Counter()
        for start, end, name in rows:
            totals[name] += end - start
            calls[name] += 1
        span = (max(end for _, end, _ in rows) - rows[0][0]) if rows else 0
        print(f"\n{phase}: {len(rows):,} launches, GPU span {span / 1e6:.3f} ms, "
              f"kernel sum {sum(totals.values()) / 1e6:.3f} ms")
        for name, total in totals.most_common(top):
            print(f"  {total / 1e6:9.3f} ms  {calls[name]:5} calls  {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="A single-step .nsys-rep or exported .sqlite")
    parser.add_argument("--top", type=int, default=5, help="Number of kernels to list per phase")
    args = parser.parse_args()
    report = args.report.resolve()
    if not report.is_file() or report.suffix not in {".nsys-rep", ".sqlite"}:
        parser.error("provide an existing .nsys-rep or .sqlite file")

    with TemporaryDirectory() as temp:
        database = report
        if report.suffix == ".nsys-rep":
            database = Path(temp) / "trace.sqlite"
            subprocess.run(
                ["nsys", "export", "--type=sqlite", "--output", str(database), str(report)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
        with sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True) as db:
            summarize(db, args.top)


if __name__ == "__main__":
    main()
