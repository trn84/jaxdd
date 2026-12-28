"""The CUDA kernel's J-V curves per second, and its currents against the JAX solver's.

    python cuda/bench.py [curves] [distinct] [--hard] [--double] [--lanes 256] [--regs 0]
                         [--iters 8] [--no-jax]

`distinct` devices of `validation/bench.py` (`--hard`: of `validation/hard.py`) are built and
repeated to `curves`. The JAX solver runs the first 1024 of them: its rate at that batch, and its
strictly converged currents as the reference. `--double`: the kernel in FP64 throughout.
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))

import numpy as np
from bench import V, variant_setups
from hard import hard_setups
from kernel import Cards, Gpu, compact, solve, take

from jaxdd.batch import prepare, solve_batch
from jaxdd.device import build_device

REFERENCE = 1024


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("curves", type=int, nargs="?", default=98304)
    p.add_argument("distinct", type=int, nargs="?", default=2048)
    p.add_argument("--hard", action="store_true")
    p.add_argument("--double", action="store_true")
    p.add_argument("--no-jax", action="store_true")
    p.add_argument("--cards", action="store_true", help="on all GPUs together")
    p.add_argument("--lanes", type=int, default=256, help="per streaming multiprocessor")
    p.add_argument("--regs", type=int, default=0, help="the registers of a thread at most")
    p.add_argument("--iters", type=int, help="Newton steps of a lane per launch")
    a = p.parse_args()

    t = time.perf_counter()
    setups = (hard_setups if a.hard else variant_setups)(a.distinct)
    batches = [prepare([build_device(s) for s in setups[i : i + REFERENCE]])
               for i in range(0, a.distinct, REFERENCE)]  # fmt: skip
    parts = [compact(b, V) for b in batches]
    c = {k: parts[0][k] if k == "volt" else np.concatenate([q[k] for q in parts]) for k in parts[0]}
    print(f"{a.distinct} devices built in {time.perf_counter() - t:.0f} s")

    gpu = Cards() if a.cards else Gpu()
    many = take(c, np.resize(np.arange(a.distinct), a.curves))
    options = {"lanes": a.lanes, "regs": a.regs, "iters": a.iters or (2 if a.double else 8),
               "real": "double" if a.double else "float"}  # fmt: skip
    for _ in range(3):
        t = time.perf_counter()
        J, its, info = solve(many, gpu, **options)
        wall = time.perf_counter() - t
        print(f"{gpu.name}: {a.curves / info['seconds']:.0f} curves/s in the kernel, "
              f"{a.curves / wall:.0f} with its compilation and copies; Newton steps per voltage "
              f"{its[its > 0].mean():.2f}; {(its == 0).sum()} voltages of {its.size} unconverged, "
              f"{info['again']} devices solved again in FP64")  # fmt: skip
    for r in info["runs"]:
        rate = r["steps"] / r["seconds"] * c["h"].shape[1] / 1e9
        print(f"  {'with' if r['ions'] else 'without'} the ions' border: {r['devices']} devices, "
              f"{r['seconds']:.2f} s, {rate:.2f}e9 points x steps/s, lanes busy {r['busy']:.0%}, "
              f"longest launch {r['longest'] * 1e3:.0f} ms, {r['bytes'] / 1e9:.1f} GB")  # fmt: skip
    if a.no_jax:
        return
    b = batches[0]
    solve_batch(b, V)[0].block_until_ready()
    t = time.perf_counter()
    solve_batch(b, V)[0].block_until_ready()
    n = min(REFERENCE, a.distinct)
    print(f"the JAX solver at batch {n}: {n / (time.perf_counter() - t):.0f} curves/s")
    ref, ok, _ = (np.asarray(x) for x in solve_batch(b, V, strict=True))
    err = np.abs(J[:n] - ref) / (np.asarray(b["J_scale"])[:, None] + np.abs(ref))
    both = ok & (its[:n] > 0)
    worst = np.where(both, err, 0).max(1)
    print(f"currents against its strict solution, over their scale: median "
          f"{np.median(err[both]):.1e}, "
          f"99.9 % {np.quantile(err[both], 0.999):.1e}, most {worst.max():.1e}; devices above 1e-5 "
          f"{(worst > 1e-5).sum()}, above 1e-4 {(worst > 1e-4).sum()} of {n}")  # fmt: skip


if __name__ == "__main__":
    main()
