"""The CUDA kernel's transients per second, and its voltages and currents against jaxdd's.

    python cuda/bench_transients.py [transients=16384] [distinct=256] [--lanes 256] [--regs 0]

Two of the committed ZimT inputs, their devices drawn as `validation/transient_bench.py` draws
them: the photovoltage after a pulse at the open circuit (`zimt_tpv_light`) and a light pulse on a
device whose traps are several charged levels (`zimt_trapfiles_photo_light`, without its interface
traps, which the kernel does not have). The reference takes
the current from the fluxes (`currDiffInt = 1`), as the kernel does; the integral form's differs by
the grid's error.
"""

import argparse
import dataclasses
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))

import numpy as np
from kernel import Gpu
from transient import compact, program, solve, take
from transient_bench import variant_setups  # validation's

from jaxdd import build_device, prepare, read_tvg, solve_transient

CASES = ("zimt_tpv_light", "zimt_trapfiles_photo_light")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("transients", type=int, nargs="?", default=16384)
    p.add_argument("distinct", type=int, nargs="?", default=256)
    p.add_argument("--lanes", type=int, default=256, help="per streaming multiprocessor")
    p.add_argument("--regs", type=int, default=0, help="the registers of a thread at most")
    a = p.parse_args()
    gpu = Gpu()
    for case in CASES:
        setups = variant_setups(case, a.distinct)
        for layer in (y for s in setups for y in s.layers):
            layer.raw.update(N_t_int="0", intTrapFile="none")
        batch = prepare([build_device(s) for s in setups])
        batch["curr_diff"] = np.ones(a.distinct)
        tvg = read_tvg(setups[0])
        tvg = dataclasses.replace(tvg, track=np.zeros(len(tvg.t), int))
        rows = [np.broadcast_to(v, (a.distinct, len(tvg.t))) for v in (
            tvg.t, tvg.Vext, tvg.oc, tvg.G_frac, np.zeros(len(tvg.t), bool))]  # fmt: skip
        c, steps = compact(batch), program(*rows)
        many = np.resize(np.arange(a.distinct), a.transients)
        V, J, its, info = solve(take(c, many), steps[many], gpu, lanes=a.lanes, regs=a.regs)
        solve_transient(batch, tvg)
        t = time.perf_counter()
        ref = solve_transient(batch, tvg)
        t = time.perf_counter() - t
        n = a.distinct
        good = (its[:n] > 0).all(1) & ref.converged.all(1)
        dV, dJ = np.abs(V[:n] - ref.V_ext)[good], np.abs(J[:n] - ref.J_ext)[good]
        print(f"{case}, {len(tvg.t)} steps, {c['lev'].shape[2]} trap levels, {gpu.name}: "
              f"{a.transients / info['seconds']:.0f} transients/s in the kernel (jaxdd at batch "
              f"{n}: {n / t:.0f}); Newton steps per time step {its[its > 0].mean():.2f} "
              f"({ref.iterations.mean():.2f}); {(its == 0).any(1).sum()} unconverged, "
              f"{info['again']} solved again in FP64")  # fmt: skip
        print(f"  against jaxdd: V {np.median(dV):.1e} V at the median, {dV.max():.1e} at most; J "
              f"{np.median(dJ):.1e} and {dJ.max():.1e} A/m^2, of {np.abs(ref.J_ext).max():.1e}; "
              f"{good.sum()} of {n} compared")  # fmt: skip


if __name__ == "__main__":
    main()
