"""Three sets of devices by difficulty, for a benchmark in tiers: easy, medium, hard.

    python validation/tiers.py [N] [batch] [grid] [tiers]    # 16384 16384 simss on an A100

One number of curves per second says little about a batched solver: a batch pays the Newton
steps of its slowest device (docs/batching.md), so the rate depends on how hard the devices are
and on how much they differ. The three sets, each drawn at random from a fixed seed:

* `easy` — `bench.py`'s devices, the README's benchmark: the three committed SimSS cases (no
  ions; 1e17 cm⁻³ frozen after a pre-bias; the same free) with the trap density, the ion
  density and the transport layers' doping varied.
* `medium` — `hard.py`'s devices over narrower ranges: 1e15–1e17 cm⁻³ of ions frozen at one of
  five accumulations, transport layers of 10–300 nm; absorber, traps, doping and the dark half
  as in `hard`.
* `hard` — `hard.py`'s devices: ions up to 4e18 cm⁻³ and transport layers down to 1 nm.

Prints per set what `hard.py` prints: curves per second in `solve_batch`'s two passes and in
one pass (compilation excluded), the voltages left unconverged, and from the one pass the Newton
steps per voltage the devices needed and a batch paid. `tier_setups` gives the same devices as
SIMsalabim inputs, to run SimSS on them (`tiers_simss.py`); with `grid` `simss` the devices
are built on SIMsalabim's grid, the ones SimSS solves, else on jaxdd's own (docs/model.md).
`tiers` names the sets to run, separated by commas (default all three): on a 16 GB card a
batch of 16384 of the three sets one after the other does not fit one process, set by set it
does.
"""

import gc
import sys
import time

import jax
import numpy as np
from bench import variant_setups
from hard import hard_setups, run

from jaxdd.batch import prepare
from jaxdd.device import build_device
from jaxdd.simss_input import Setup

TIERS = ("easy", "medium", "hard")
#: The medium set's ranges: the ions' density (decimal logarithms, m⁻³) and the transport
#: layers' thicknesses (nm). The hard set's are `hard.py`'s defaults.
MEDIUM_IONS = (21.0, 23.0)
MEDIUM_LAYER_NM = (10.0, 30.0, 50.0, 100.0, 200.0, 300.0)


def tier_setups(tier: str, n: int) -> list[Setup]:
    """`n` SIMsalabim inputs of the set `tier` (module docstring), the same for every caller."""
    if tier == "easy":
        return variant_setups(n)
    if tier == "medium":
        return hard_setups(n, ions=MEDIUM_IONS, layer_nm=MEDIUM_LAYER_NM)
    if tier == "hard":
        return hard_setups(n)
    raise ValueError(f"tier {tier!r}: one of {TIERS}")


def main(
    n: int = 1024, batch_size: int = 1024, grid: str = "graded", tiers: str = ",".join(TIERS)
) -> None:
    print(f"JAX {jax.__version__} on {jax.devices()}, grid {grid}")
    for tier in tiers.split(","):
        start = time.perf_counter()
        devices = [build_device(s, grid=grid) for s in tier_setups(tier, n)]
        built = time.perf_counter() - start
        batches = [prepare(devices[i : i + batch_size]) for i in range(0, n, batch_size)]
        two, one = run(batches, 6), run(batches, None)
        needed = np.mean([i.mean(axis=0).mean() for i in one["its"]])
        paid = np.mean([i.max(axis=0).mean() for i in one["its"]])
        top = max(int(i.max()) for i in one["its"])
        print(
            f"{tier:6s} {n} devices (built in {built:.1f} s), batch {batch_size}: "
            f"two passes {n / two['seconds']:7.1f} curves/s, one pass {n / one['seconds']:7.1f}; "
            f"Newton steps per voltage {needed:.2f} needed, {paid:.2f} paid in one pass, at most "
            f"{top} at one voltage; unconverged voltages {int((~two['ok']).sum())} of "
            f"{two['ok'].size} in two passes, {int((~one['ok']).sum())} in one",
            flush=True,
        )
        del devices, batches, two, one  # the next set's batch beside this one's does not fit
        jax.clear_caches()
        gc.collect()


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]), *sys.argv[3:5])
