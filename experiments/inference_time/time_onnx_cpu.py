"""Time the exported seagrass model (model.onnx) on one 256 x 256 tile on the CPU with ONNX Runtime.

Model only: a random 3 x 256 x 256 float32 input, no image loading and no polygons. For each thread count and
batch size: warm-up runs, then timed runs; the time per call is divided by the batch size.

    python experiments/inference_time/time_onnx_cpu.py <model.onnx> [--out inference_time_cpu.json]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def cpu_name() -> str:
    if platform.system() == "Windows":
        r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                           capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    return platform.processor() or platform.machine()


def time_session(path: Path, threads: int, batch: int, warmup: int, runs: int) -> dict:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    x = np.random.default_rng(0).random((batch, 3, 256, 256), dtype=np.float32)
    times = []
    for i in range(warmup + runs):
        t0 = time.perf_counter()
        session.run(None, {name: x})
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000 / batch)
    t = np.array(times)
    return {"threads": threads, "batch": batch, "runs": runs, "median_ms_per_tile": float(np.median(t)),
            "p90_ms_per_tile": float(np.percentile(t, 90)), "tiles_per_s": float(1000 / np.median(t))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path, help="model.onnx")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 12])
    parser.add_argument("--out", type=Path, default=None, help="write the results as JSON here")
    args = parser.parse_args()

    results = []
    print("threads  batch | median ms/tile  p90 ms/tile | tiles/s")
    for threads in args.threads:
        for batch in (1, 16):
            r = time_session(args.model, threads, batch, warmup=10 if batch == 1 else 3,
                             runs=(100 if batch == 1 else 10) if threads == 1 else (40 if batch == 1 else 8))
            results.append(r)
            median, p90 = r["median_ms_per_tile"], r["p90_ms_per_tile"]
            print(f"{threads:7d}  {batch:5d} | {median:14.1f}  {p90:11.1f} | {r['tiles_per_s']:7.1f}")
    if args.out:
        args.out.write_text(json.dumps(
            {"cpu": cpu_name(), "logical_cpus": os.cpu_count(), "onnxruntime": ort.__version__,
             "model": args.model.name, "tile": [3, 256, 256],
             "what": "model only (ONNX Runtime run), random input",
             "results": results}, indent=2) + "\n")
        print("saved", args.out)


if __name__ == "__main__":
    main()
