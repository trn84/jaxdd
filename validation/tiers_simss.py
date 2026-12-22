"""SimSS and jaxdd on the same devices of the three tiers (`tiers.py`): rate, convergence, gap.

    python validation/tiers_simss.py --docker jaxdd/simss:5.36 [--n 1024] [--procs 32]
        [--tiers easy,medium,hard] [--tight 256] [--out DIR]
    python validation/tiers_simss.py --recheck [--n 1024] [--tiers …] [--out DIR]

Per tier, `--n` devices as SIMsalabim inputs, each solved

* by SimSS 5.36 as `benchmarks/run.py` runs it: one process per device, `--procs` at once, the
  release's `simss` or, with ions held, the patched `simss_fixed_ions` (`simss/`); the wall
  time of all runs gives its curves per second. A voltage SimSS does not converge at is
  reported in its log ("No convergence for Vint=") and missing from its `JV.dat`
  (`failureMode = 2`); a pre-bias it does not converge at is reported likewise, and the scan
  goes on from it. A run that ends without a `JV.dat` has failed.
* by jaxdd on SIMsalabim's grid with SimSS's Bernoulli series (`grid="simss"`,
  `bernoulli_name="simss"`): the same discrete equations (docs/differences.md §2, §12), so that
  what is left between the two is how far each was solved.

The gap of a device is `max |J_jaxdd − J_SimSS| / J_gen` over the voltages up to 1.0 V that both
solved, `J_gen` the generation current of the device in the light (a device in the dark takes
that of the same device lit): the handbook's measure (docs/validation.md). `gap_full` is the
README benchmark's: over all voltages, relative to the largest current of SimSS's curve.

With `--tight K` the devices whose gap exceeds 1e-3 (at most `K`, the largest gaps first) are
run once more by SimSS with `tolDens = tolPois = 1e-9` (docs/differences.md §1) and compared
again. Those still beyond 1e-3 whose pre-bias SimSS does not report as unconverged are solved
by jaxdd once more with SimSS's share of the grid points per layer (`grid_split="simss"`,
docs/differences.md §5) and compared with the tight run: `--recheck` does this step alone, from
the files of an earlier run in `--out`, without SimSS.

Writes `tiers_simss_<tier>.json` (the summary printed) and `tiers_simss_<tier>.npz` (voltages,
both programs' curves, jaxdd's flags and steps, `J_gen`, the gaps, the tight runs' curves) to
`--out` (default: this directory).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from run import _binary, write_simss_inputs  # noqa: E402
from tiers import TIERS, tier_setups  # noqa: E402

from jaxdd.batch import prepare, solve_batch  # noqa: E402
from jaxdd.device import build_device  # noqa: E402

V = np.round(np.arange(-0.2, 1.3 + 1e-9, 0.025), 6)
V_TOP = 1.0
TOL = 1e-3
#: A SimSS run is ended after this many seconds; none of the tiers' devices comes near it.
RUN_TIMEOUT = 1800


def run_simss(setups: list, procs: int, docker: str) -> dict:
    """Every setup through SimSS, `procs` at once: the wall time, each run's curve on `V` (nan
    where SimSS has no row), its `errJ`, its own seconds, and what its log says."""
    work = Path(tempfile.mkdtemp(prefix="jaxdd_tiers_"))
    try:
        for k, setup in enumerate(setups):
            write_simss_inputs(setup, work / f"r{k:05d}")
            (work / f"r{k:05d}" / "bin").write_text(_binary(setup, "simss", "simss_fixed_ions"))
        one_run = (
            f"cd {{}} && touch started && timeout {RUN_TIMEOUT} $(cat bin) simulation_setup.txt "
            "> log.out 2>&1; "
            "echo $? > rc"
        )
        script = f"ls -d /work/r* | xargs -P {procs} -I{{}} sh -c '{one_run}'"
        start = time.perf_counter()
        subprocess.run(
            ["docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}", "-v", f"{work}:/work",
             "--entrypoint", "sh", docker, "-c", script],
            check=True,
        )  # fmt: skip
        seconds = time.perf_counter() - start
        n = len(setups)
        J, err = np.full((n, V.size), np.nan), np.full((n, V.size), np.nan)
        failed, timed_out, no_convergence, pre_bias = [], [], np.zeros(n, int), np.zeros(n, bool)
        run_seconds = np.full(n, np.nan)
        version = None
        for k in range(n):
            directory = work / f"r{k:05d}"
            log = (directory / "log.out").read_text(errors="replace")
            found = re.search(r"SimSS version (\d+(?:\.\d+)+)", log)
            version = version or (found.group(1) if found else None)
            code = (directory / "rc").read_text().strip() if (directory / "rc").exists() else ""
            if code == "124":
                timed_out.append(k)
            if code:
                ended, began = (os.stat(directory / f).st_mtime for f in ("rc", "started"))
                run_seconds[k] = ended - began
            solves = re.findall(r"^(At|No convergence for) Vint=", log, flags=re.M)
            no_convergence[k] = sum(s != "At" for s in solves)
            # with a pre-bias that is SimSS's first solve, reported before the scan's voltages
            pre_bias[k] = bool(setups[k].i("preCond")) and bool(solves) and solves[0] != "At"
            curve = directory / "JV.dat"
            rows = curve.read_text().split("\n")[:-1] if curve.exists() else []
            if len(rows) < 2:  # no whole row below the header: a run ended at the limit, or failed
                failed.append(k)
                continue
            data = np.atleast_1d(np.genfromtxt(rows, names=True))
            if data.size == 0 or data.dtype.names is None:
                failed.append(k)
                continue
            where = np.rint((data["Vext"] - V[0]) / (V[1] - V[0])).astype(int)
            keep = (where >= 0) & (where < V.size)
            J[k, where[keep]] = data["Jext"][keep]
            err[k, where[keep]] = data["errJ"][keep]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {"seconds": seconds, "run_seconds": run_seconds, "J": J, "errJ": err,
            "failed": failed, "timed_out": timed_out,
            "no_convergence": no_convergence, "pre_bias": pre_bias, "version": version}  # fmt: skip


def run_jaxdd(setups: list) -> dict:
    """The same devices by jaxdd on SIMsalabim's grid with SimSS's Bernoulli series, and each
    device's generation current in the light."""
    devices = [build_device(s, grid="simss") for s in setups]
    batch = prepare(devices)
    np.asarray(solve_batch(batch, V, bernoulli_name="simss")[0])  # compiles
    start = time.perf_counter()
    J, ok, its = (np.asarray(a) for a in solve_batch(batch, V, bernoulli_name="simss"))
    seconds = time.perf_counter() - start
    lit = prepare([build_device(replace(s, raw={**s.raw, "G_frac": "1"}), grid="simss")
                   for s in setups])  # fmt: skip
    return {"J": J, "ok": ok, "its": its, "seconds": seconds, "J_gen": np.asarray(lit["J_scale"])}


def gaps(J: np.ndarray, ok: np.ndarray, J_simss: np.ndarray, J_gen: np.ndarray) -> tuple:
    """Per device: the gap up to `V_TOP` over `J_gen`, and over all voltages relative to SimSS's
    largest current; nan where the two share no voltage."""
    both = ok & np.isfinite(J_simss)
    diff = np.where(both, np.abs(J - np.where(both, J_simss, 0.0)), np.nan)
    low = V <= V_TOP + 1e-9
    with np.errstate(all="ignore"):
        gap = np.nanmax(np.where(low, diff, np.nan), axis=1) / J_gen
        scale = np.maximum(np.nanmax(np.abs(J_simss), axis=1), 1.0)
        full = np.nanmax(diff, axis=1) / scale
    return gap, full


def quantiles(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"devices": 0}
    q = np.quantile(x, [0.5, 0.9, 0.99, 1.0])
    return {
        "devices": int(x.size),
        "median": float(q[0]),
        "q90": float(q[1]),
        "q99": float(q[2]),
        "max": float(q[3]),
        "beyond_1e-3": int((x > TOL).sum()),
    }


def measure(tier: str, n: int, procs: int, docker: str, tight: int, out: Path) -> dict:
    setups = tier_setups(tier, n)
    simss = run_simss(setups, procs, docker)
    jaxdd = run_jaxdd(setups)
    gap, full = gaps(jaxdd["J"], jaxdd["ok"], simss["J"], jaxdd["J_gen"])
    skipped = np.isnan(simss["J"])
    alive = np.setdiff1d(np.arange(n), simss["failed"])
    report = {
        "tier": tier, "devices": n, "voltages": int(V.size), "simss_version": simss["version"],
        "simss": {
            "procs": procs, "seconds": simss["seconds"], "curves_per_s": n / simss["seconds"],
            "failed_runs": len(simss["failed"]), "timed_out_runs": len(simss["timed_out"]),
            "devices_with_skipped_voltage": int(skipped[alive].any(axis=1).sum()),
            "skipped_voltages": int(skipped[alive].sum()),
            "devices_with_no_convergence_message": int((simss["no_convergence"] > 0).sum()),
            "devices_pre_bias_not_converged": int(simss["pre_bias"].sum()),
        },
        "jaxdd": {
            "grid": "simss", "bernoulli": "simss", "seconds_one_batch": jaxdd["seconds"],
            "devices_with_unconverged_voltage": int((~jaxdd["ok"]).any(axis=1).sum()),
            "unconverged_voltages": int((~jaxdd["ok"]).sum()),
            "steps_needed": float(jaxdd["its"].mean()),
            "steps_paid": float(jaxdd["its"].max(axis=0).mean()),
        },
        "gap_to_1V_over_J_gen": quantiles(gap),
        "gap_full_over_J_max": quantiles(full),
    }  # fmt: skip
    arrays = {"V": V, "J_simss": simss["J"], "errJ_simss": simss["errJ"], "J_jaxdd": jaxdd["J"],
              "ok_jaxdd": jaxdd["ok"], "steps_jaxdd": jaxdd["its"], "J_gen": jaxdd["J_gen"],
              "gap": gap, "gap_full": full, "simss_no_convergence": simss["no_convergence"],
              "simss_pre_bias_not_converged": simss["pre_bias"]}  # fmt: skip
    far = np.flatnonzero(np.nan_to_num(gap, nan=0.0) > TOL)
    far = far[np.argsort(-gap[far])][:tight]
    if far.size:
        tight_setups = [
            replace(setups[k], raw={**setups[k].raw, "tolDens": "1e-9", "tolPois": "1e-9"})
            for k in far
        ]
        again = run_simss(tight_setups, procs, docker)
        gap_tight, _ = gaps(jaxdd["J"][far], jaxdd["ok"][far], again["J"], jaxdd["J_gen"][far])
        within = np.nan_to_num(gap_tight, nan=np.inf) <= TOL
        report["tight"] = {
            "tolDens": 1e-9, "tolPois": 1e-9, "devices": int(far.size),
            "of_devices_beyond_1e-3": report["gap_to_1V_over_J_gen"]["beyond_1e-3"],
            "seconds": again["seconds"], "failed_runs": len(again["failed"]),
            "within_1e-3_of_jaxdd": int(within.sum()),
            "still_beyond": int((~within).sum()),
            "still_beyond_with_pre_bias_not_converged": int((~within & again["pre_bias"]).sum()),
            "gap": quantiles(gap_tight),
        }  # fmt: skip
        arrays |= {"tight_devices": far, "J_simss_tight": again["J"], "gap_tight": gap_tight,
                   "tight_pre_bias_not_converged": again["pre_bias"]}  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    (out / f"tiers_simss_{tier}.json").write_text(json.dumps(report, indent=1) + "\n")
    np.savez_compressed(out / f"tiers_simss_{tier}.npz", **arrays)
    report = split_check(tier, n, out)
    print(json.dumps(report, indent=1))
    return report


def split_check(tier: str, n: int, out: Path) -> dict:
    """The devices of an earlier run still beyond `TOL` at the tight tolerances, their pre-bias
    converged in SimSS: jaxdd with SimSS's split of the grid points against the tight run.
    Adds the result to the run's files and returns its report."""
    path = out / f"tiers_simss_{tier}"
    report = json.loads(path.with_suffix(".json").read_text())
    arrays = dict(np.load(path.with_suffix(".npz")))
    if "tight_devices" not in arrays:
        return report
    still = np.nan_to_num(arrays["gap_tight"], nan=np.inf) > TOL
    rows = np.flatnonzero(still & ~arrays["tight_pre_bias_not_converged"])
    if rows.size == 0:
        return report
    devices = arrays["tight_devices"][rows]
    setups = tier_setups(tier, n)
    batch = prepare([build_device(setups[k], grid="simss", grid_split="simss") for k in devices])
    J, ok, _ = (np.asarray(a) for a in solve_batch(batch, V, bernoulli_name="simss"))
    gap, _ = gaps(J, ok, arrays["J_simss_tight"][rows], arrays["J_gen"][devices])
    report["tight"]["pre_bias_converged_still_beyond"] = {
        "devices": [int(k) for k in devices],
        "gap_at_tight_tolerances": [float(g) for g in arrays["gap_tight"][rows]],
        "gap_with_simss_grid_split": [float(g) for g in gap],
    }
    arrays |= {"split_devices": devices, "J_jaxdd_simss_split": J, "gap_simss_split": gap}
    path.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")
    np.savez_compressed(path.with_suffix(".npz"), **arrays)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--docker", help="image with both SimSS binaries")
    parser.add_argument("--recheck", action="store_true", help="the grid's split only")
    parser.add_argument("--n", type=int, default=1024, help="devices per tier")
    parser.add_argument("--procs", type=int, default=os.cpu_count(), help="SimSS runs at once")
    parser.add_argument("--tiers", default=",".join(TIERS))
    parser.add_argument("--tight", type=int, default=256, help="devices rerun at 1e-9, at most")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    if not args.recheck and not args.docker:
        parser.error("--docker IMAGE, or --recheck on the files of an earlier run")
    for tier in args.tiers.split(","):
        if args.recheck:
            print(json.dumps(split_check(tier, args.n, args.out), indent=1))
        else:
            measure(tier, args.n, args.procs, args.docker, args.tight, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
