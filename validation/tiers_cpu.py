"""jaxdd on a CPU on the devices of the three tiers (`tiers.py`): curves per second.

    python validation/tiers_cpu.py [--n 1024] [--procs 32] [--batch 2] [--repeats 8]
        [--tiers easy,medium,hard] [--out DIR]

As `benchmarks/run.py` runs jaxdd on a CPU, its fastest use of one (docs/hardware.md): one
single-threaded process per core, each pinned to its core, all started together. Here the
processes share the tier's `--n` devices (process `i` of `P` takes every `P`-th from the
`i`-th), on SIMsalabim's grid, the devices SimSS solves in `tiers_simss.py`; each solves its
devices in batches of `--batch` once to compile every shape it meets (the second pass's sizes
vary), then `--repeats` times more, timed: ten seconds or more, as a round of a second or two
depends on what else the machine does in it (docs/hardware.md). Curves per second are the
curves solved over the wall time of those rounds.

Writes `tiers_cpu_<tier>.json` to `--out` (default: this directory).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from run import SINGLE_THREAD_XLA, _collect  # noqa: E402

V = np.round(np.arange(-0.2, 1.3 + 1e-9, 0.025), 6)
TIERS = ("easy", "medium", "hard")


def _worker(index: int, procs: int, tier: str, n: int, batch: int, repeats: int, go, queue) -> None:
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_FLAGS"] = SINGLE_THREAD_XLA
    if hasattr(os, "sched_setaffinity"):  # before JAX loads (benchmarks/run.py, `_cpu_worker`)
        cpus = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpus[index % len(cpus)]})
    from tiers import tier_setups

    from jaxdd.batch import prepare, solve_batch
    from jaxdd.device import build_device

    devices = [build_device(s, grid="simss") for s in tier_setups(tier, n)[index::procs]]
    batches = [prepare(devices[i : i + batch]) for i in range(0, len(devices), batch)]
    for b in batches:
        solve_batch(b, V)[0].block_until_ready()
    queue.put(("ready", index))
    go.wait()
    start = time.perf_counter()
    for _ in range(repeats):
        ok, needed, paid = [], [], []
        for b in batches:
            J, k, its = solve_batch(b, V)
            J.block_until_ready()
            its = np.asarray(its)
            ok.append(np.asarray(k))
            needed.append(its.mean(axis=0))
            paid.append(its.max(axis=0))
    queue.put(("done", (time.perf_counter() - start, len(devices) * repeats, np.concatenate(ok),
                        np.array(needed), np.array(paid))))  # fmt: skip


def measure(tier: str, n: int, procs: int, batch: int, repeats: int) -> dict | None:
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    context = multiprocessing.get_context("spawn")
    go, queue = context.Event(), context.Queue()
    workers = [
        context.Process(target=_worker, args=(i, procs, tier, n, batch, repeats, go, queue))
        for i in range(procs)
    ]
    for w in workers:
        w.start()
    deadline = time.perf_counter() + 3600
    results = None
    if _collect(queue, "ready", procs, workers, deadline) is not None:
        go.set()
        start = time.perf_counter()
        results = _collect(queue, "done", procs, workers, deadline)
        wall = time.perf_counter() - start
    for w in workers:
        if results is None:
            w.terminate()
        w.join()
    if results is None:
        return None
    ok = np.concatenate([r[2] for r in results])
    return {
        "tier": tier, "solver": "jaxdd", "device": "cpu", "grid": "simss", "procs": procs,
        "batch": batch, "devices": n, "repeats": repeats,
        "curves": int(sum(r[1] for r in results)), "seconds": wall,
        "curves_per_s": sum(r[1] for r in results) / wall,
        "per_process_curves_per_s": float(np.mean([r[1] / r[0] for r in results])),
        "unconverged_voltages": int((~ok).sum()),
        "steps_needed": float(np.mean(np.concatenate([r[3] for r in results]))),
        "steps_paid": float(np.mean(np.concatenate([r[4] for r in results]))),
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=1024, help="devices per tier")
    parser.add_argument("--procs", type=int, default=os.cpu_count())
    parser.add_argument("--batch", type=int, default=2, help="devices per batch of a process")
    parser.add_argument("--repeats", type=int, default=8, help="timed rounds over the devices")
    parser.add_argument("--tiers", default=",".join(TIERS))
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for tier in args.tiers.split(","):
        row = measure(tier, args.n, args.procs, args.batch, args.repeats)
        if row is None:
            return 1
        (args.out / f"tiers_cpu_{tier}.json").write_text(json.dumps(row, indent=1) + "\n")
        print(json.dumps(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
