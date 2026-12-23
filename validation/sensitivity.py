"""Which parameters decide what the mobile ions cost a perovskite cell? Sobol indices from curves.

    python validation/sensitivity.py plan    --stage 1            # what a stage solves; no solve
    python validation/sensitivity.py run     --stage 1 --out DIR  # resumes where it stopped
    python validation/sensitivity.py check   --stage 1 --out DIR  # build, grid, voltage step
    python validation/sensitivity.py simss   --out DIR --docker jaxdd/simss:5.36
    python validation/sensitivity.py analyse --out DIR

**The study.** Sixteen parameters (`PARAMETERS`) are drawn from a scrambled Sobol sequence over
their ranges and combined as Saltelli's matrices `A`, `B`, `A` with one column of `B` and (with
second order) `B` with one column of `A`: `d + 2` or `2d + 2` devices per point of the sequence,
a *block*. The same devices are solved in every *case*: without ions, with ions frozen after a
pre-bias and with free ions, at each ion density and light intensity. So a difference between
two cases is the case's and not the sample's.

**The targets** per device: `V_oc`, the fill factor `FF`, `J_sc/J_gen`, their product `P =
P_max/J_gen` (in V), and the ionic loss `P(no ions) − P` of the same device at the same light
(positive: the ions cost power). `J_gen` is the generation current. The profile of the
generation is the base case's file, stretched to the device: it is not recomputed for a
thickness, so the current that a thicker absorber gains by absorbing more is not in the study.

**Stages** (`STAGES`): 1, a test on a CPU; 2, first order and totals on a CPU; 3, the study, on
A100s, a process per GPU with its `--share` of the chunks (`STEPS=sens3 benchmarks/apptainer.sh`).
On a CPU single-threaded processes solve small batches, each device built by `build_device` on its
own grid; on a GPU one process solves large batches that `device_tree` builds there under `vmap`,
for which the points per layer are those of `REFERENCE_NM` in every device. `check` measures what
that, 400 points and the voltage step of 25 mV do to the targets.

**Flags.** A device counts if every voltage up to the second one beyond its `V_oc` converged. A
device that does not count, or has no `V_oc` in the range, is not replaced: its block is left
out of that case, and the numbers are reported.

Results: one `.npz` per chunk of devices in `DIR/<case>/`, `config.json` (what is solved; a run
into a directory with another one is refused), one `session_*.json` per run (version and commit
at its start, machine, seconds so far, `finished`), `analysis.json`.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import inspect
import json
import multiprocessing
import os
import platform
import sys
import time
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "validation"))

CASE = ROOT / "tests" / "data" / "frozen_1e17_x1_thin_light"
SEED = 20261222
#: From 0 V (the short circuit is on the grid) to 1.5 V: above any `V_oc` of a gap of 1.6 eV.
V = np.round(np.arange(0.0, 1.5 + 1e-9, 0.025), 6)

#: (name, logarithmic, lower, upper, source), SI units and eV. HEESTER: the bounds of `FREE` in
#: `validation/fit_measured.py`, after Table I of Heester et al. 2025. HARD: the ranges of
#: `validation/hard.py`; there the values are drawn from lists and a fifth of the layers is
#: undoped, here they are continuous.
HEESTER, HARD = "fit_measured.py FREE (Heester et al., Table I)", "hard.py"
PARAMETERS = (
    ("L_abs", True, 250e-9, 1000e-9, HARD),
    ("mu_n", True, 1e-6, 1e-3, HEESTER),
    ("mu_p", True, 1e-6, 1e-3, HEESTER),
    ("N_t", True, 1e19, 1e23, HEESTER),
    ("k", True, 1e-18, 1e-15, HEESTER),
    ("Nti_etl", True, 1e11, 1e15, HEESTER),
    ("Nti_htl", True, 1e11, 1e15, HEESTER),
    ("Ec_etl", False, 3.9, 4.3, HEESTER),
    ("Ev_htl", False, 5.4, 5.6, HEESTER),
    ("mu_etl", True, 1e-8, 1e-5, HEESTER),
    ("mu_htl", True, 1e-8, 1e-5, HEESTER),
    ("N_D_etl", True, 1e21, 1e24, HARD),
    ("N_A_htl", True, 1e21, 1e24, HARD),
    ("L_etl", True, 1e-9, 300e-9, HARD),
    ("L_htl", True, 1e-9, 300e-9, HARD),
    ("x_ion", False, 0.0, 1.0, HARD),
)
NAMES = tuple(p[0] for p in PARAMETERS)
D = len(NAMES)
#: The capture coefficient of the absorber's traps (m³/s) for which the range of `N_t` was given
#: (`tests/data/pin_iface_light`, the device of `fit_measured.py`): lifetimes `1/(C·N_t)` of 2 ns
#: to 20 µs. The base case has 5.2e-14, for which the same densities would mean a tenth of that.
CAPTURE = 5e-15
#: The work functions follow the transport layers' bands at the base case's distance: `W_L = E_c +
#: 0.275 eV` and `W_R = E_v − 0.275 eV`. Held at the base case's values they would leave the
#: layer's gap (`Ec_etl` up to 4.3 eV against 4.275 eV), which both programs refuse. The
#: built-in voltage `W_R − W_L` is then 0.55 V to 1.15 V, and the pre-bias `(1 − x_ion)·V_bi`.
WORK_FUNCTION_OFFSET = 0.275
#: The thicknesses (nm) that set the points per layer of a batch built under `vmap`: the middle of
#: the ranges in the logarithm.
REFERENCE_NM = (17.3, 500.0, 17.3)

DENSITIES_10 = tuple(float(f"{x:.4g}") for x in np.logspace(21, np.log10(4e24), 10))  # m⁻³
#: Stage 3: nine up to 2.5e23, a factor of 2 apart, and three above, a factor of 2.5 apart. In
#: stage 2 the indices of the loss change with the density below about 1e23 and hardly above.
DENSITIES_12 = tuple(float(f"{x:.4g}") for x in (*np.geomspace(1e21, 2.5e23, 9),
                                                 *np.geomspace(2.5e23, 4e24, 4)[1:]))  # fmt: skip
STAGES = {
    1: dict(n=256, second=True, kinds=["none", "frozen", "free"], densities=[1e23], suns=[1.0]),
    2: dict(n=8192, second=False, kinds=["none", "frozen"], densities=list(DENSITIES_10),
            suns=[1.0]),
    3: dict(n=16384, second=True, kinds=["none", "frozen", "free"],
            densities=list(DENSITIES_12), suns=[1.0, 0.1]),
}  # fmt: skip
#: Curves kept of every case, of the same devices drawn at random.
KEPT_CURVES = 1024
TARGETS = ("V_oc", "FF", "J_sc", "P")


# --------------------------------------------------------------------------------- the sample
def unit_sample(n: int, seed: int = SEED, d: int = D) -> tuple[np.ndarray, np.ndarray]:
    """Saltelli's `A` and `B`, each n × d in [0, 1): the two halves of a scrambled Sobol sequence
    in 2d dimensions. The first m rows are the sample of m, for m a power of two."""
    from scipy.stats import qmc

    known = inspect.signature(qmc.Sobol.__init__).parameters
    engine = qmc.Sobol(2 * d, scramble=True, **{"rng" if "rng" in known else "seed": seed})
    if n & (n - 1):
        raise ValueError(f"n = {n}: a Sobol sequence is balanced at powers of two")
    points = engine.random_base2(n.bit_length() - 1)
    return points[:, :d], points[:, d:]


def block_size(second: bool, d: int = D) -> int:
    return 2 * d + 2 if second else d + 2


def rows(A: np.ndarray, B: np.ndarray, index: np.ndarray, second: bool) -> np.ndarray:
    """The devices `index` of the study in the unit cube. Device `j·block_size + m` belongs to
    block `j`: m = 0 is A, 1 is B, 2 + i is A with column i of B, 2 + d + i is B with column i of
    A."""
    d = A.shape[1]
    j, m = np.divmod(np.asarray(index), block_size(second, d))
    from_b = (m == 1) | (m >= 2 + d)
    x, other = np.where(from_b[:, None], B[j], A[j]), np.where(from_b[:, None], A[j], B[j])
    swapped = np.where(m >= 2, (m - 2) % d, -1)
    return np.where(np.arange(d) == swapped[:, None], other, x)


def physical(u: np.ndarray) -> np.ndarray:
    """The unit cube on the ranges of `PARAMETERS`."""
    lo, hi = np.array([p[2] for p in PARAMETERS]), np.array([p[3] for p in PARAMETERS])
    log = np.array([p[1] for p in PARAMETERS])
    a, b = (np.where(log, np.log(np.where(log, v, 1.0)), v) for v in (lo, hi))
    y = a + u * (b - a)
    return np.where(log, np.exp(np.where(log, y, 0.0)), y)


# -------------------------------------------------------------------------------- the devices
def cases(config: dict) -> list[dict]:
    """The cases of a study: `kind`, `density` (m⁻³ of each species; 0 without ions), `suns`."""
    out = []
    for suns in config["suns"]:
        for kind in config["kinds"]:
            for density in [0.0] if kind == "none" else config["densities"]:
                name = f"{kind}_{suns:g}sun" + (f"_{density:.3e}" if density else "")
                out.append({"name": name, "kind": kind, "density": density, "suns": suns})
    return out


def _values(x: np.ndarray, case: dict) -> dict:
    """The parameters that the study sets: per name the layers' (ETL, absorber, HTL) values, None
    where the base case's stays, or one value of the device; `x` holds devices in its rows."""
    v = dict(zip(NAMES, np.asarray(x, dtype=float).T, strict=True))
    W_L, W_R = v["Ec_etl"] + WORK_FUNCTION_OFFSET, v["Ev_htl"] - WORK_FUNCTION_OFFSET
    one = np.ones_like(v["x_ion"])
    return {
        "layers": {
            "L": (v["L_etl"], v["L_abs"], v["L_htl"]),
            "mu_n": (v["mu_etl"], v["mu_n"], v["mu_htl"]),
            "mu_p": (v["mu_etl"], v["mu_p"], v["mu_htl"]),
            "E_c": (v["Ec_etl"], None, None),
            "E_v": (None, None, v["Ev_htl"]),
            "N_D": (v["N_D_etl"], None, None),
            "N_A": (None, None, v["N_A_htl"]),
            "N_t_bulk": (None, v["N_t"], None),
            "C_n_bulk": (None, CAPTURE * one, None),
            "C_p_bulk": (None, CAPTURE * one, None),
            "k_direct": (None, v["k"], None),
            "N_t_int": (v["Nti_etl"], v["Nti_htl"], None),  # of the interface to the layer's right
            "N_anion": (None, case["density"] * one, None),
            "N_cation": (None, case["density"] * one, None),
        },
        "device": {"W_L": W_L, "W_R": W_R, "V_pre": (1 - v["x_ion"]) * (W_R - W_L),
                   "G_frac": case["suns"] * one},
    }  # fmt: skip


@functools.cache
def _base():
    from jaxdd.simss_input import read_setup

    return read_setup(CASE / "simulation_setup.txt")


def setup_of(x: np.ndarray, case: dict):
    """One device as a SIMsalabim input."""
    from jaxdd.simss_input import Layer, Setup

    values = _values(np.asarray(x)[None], case)
    layers = [dict(layer.raw) for layer in _base().layers]
    for name, per_layer in values["layers"].items():
        for raw, v in zip(layers, per_layer, strict=True):
            if v is not None:
                raw[name] = f"{float(v[0]):.12g}"
    raw = dict(_base().raw)
    for name, v in values["device"].items():
        raw[{"V_pre": "Vpre"}.get(name, name)] = f"{float(v[0]):.12g}"
    raw |= {"fixIons": "1" if case["kind"] == "frozen" else "0", "preCond": "1",
            "Vmin": f"{V[0]:g}", "Vmax": f"{V[-1]:g}", "Vstep": f"{V[1] - V[0]:g}"}  # fmt: skip
    return Setup(raw=raw, layers=tuple(Layer(r) for r in layers), directory=_base().directory)


def host_batch(x: np.ndarray, case: dict, points: int | None = None) -> dict:
    """The devices by `build_device`, each on its own grid (of `points` points)."""
    from jaxdd.batch import prepare
    from jaxdd.device import build_device

    setups = [setup_of(row, case) for row in x]
    if points is not None:
        for s in setups:
            s.raw["NP"] = str(points)
    return prepare([build_device(s) for s in setups])


@functools.cache
def _builder(kind: str):
    """The compiled `vmap` of `device_tree` for the devices of one kind, and the parameters of the
    reference device whose thicknesses set the points per layer."""
    import jax

    from jaxdd.batch import device_tree
    from jaxdd.device import device_parameters

    x = physical(np.full((1, D), 0.5))[0]
    for name, nm in zip(("L_etl", "L_abs", "L_htl"), REFERENCE_NM, strict=True):
        x[NAMES.index(name)] = nm * 1e-9
    case = {"kind": kind, "density": 0.0 if kind == "none" else 1e23, "suns": 1.0}
    structure, params = device_parameters(setup_of(x, case))
    return jax.jit(jax.vmap(functools.partial(device_tree, structure))), params


def vmap_batch(x: np.ndarray, case: dict) -> dict:
    """The devices by `device_tree` under `vmap`, on JAX's device."""
    build, base = _builder(case["kind"])
    n = len(x)
    params = {k: np.repeat(np.asarray(v)[None], n, axis=0) for k, v in base.items()}
    values = _values(x, case)
    for name, per_layer in values["layers"].items():
        for k, v in enumerate(per_layer):
            if v is not None:
                params[name][:, k] = v
    for name, v in values["device"].items():
        params[name] = v
    return build(params)


# -------------------------------------------------------------------------------- the targets
def generation_current(batch: dict) -> np.ndarray:
    """Each device's generation current at one sun (A/m²), over the control volumes in which the
    solver generates carriers. The batch's own `J_scale`, a scale for the stopping criteria, sums
    the profile from the left of each interval: 0.5 % to 0.9 % more at 400 points."""
    from jaxdd.device import Q

    hm, hp = np.asarray(batch["s"]["hm"]), np.asarray(batch["s"]["hp"])
    G = np.asarray(batch["G"])[:, 1:-1]
    return Q * np.asarray(batch["L"]) * (0.5 * (hm + hp) * G).sum(axis=1)


#: The curves are interpolated in `ln(J/J_gen + SHIFT)`: close to a straight line where the diode
#: current rises, and finite at short circuit, where `J/J_gen ≥ −1`.
SHIFT = 1.02


def _cubic(u: np.ndarray, i: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The cubic through the four voltages around the interval `i` (per row of `u`), at `i + t`."""
    first = np.clip(i - 1, 0, u.shape[1] - 4)
    s = i + t - first
    f = np.take_along_axis(u, first[:, None] + np.arange(4), axis=1)
    w = np.stack([-(s - 1) * (s - 2) * (s - 3) / 6, s * (s - 2) * (s - 3) / 2,
                  -s * (s - 1) * (s - 3) / 2, s * (s - 1) * (s - 2) / 6], axis=1)  # fmt: skip
    return (f * w).sum(axis=1)


def targets(voltages, J, ok, J_gen) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`TARGETS` of each curve (n × 4; nan where there is none), whether it converged where they
    need it, and whether it has a `V_oc`. `voltages` equally spaced from 0 V, `J` and `ok` n ×
    voltages, `J_gen` the generation current at the curve's light."""
    J, ok, J_gen = np.asarray(J, float), np.asarray(ok, bool), np.asarray(J_gen, float)
    n, m, h = len(J), len(voltages), voltages[1] - voltages[0]
    # An unconverged current is no number to interpolate; the flags below rule on its device.
    y = np.where(ok & np.isfinite(J), J, 0.0) / J_gen[:, None]
    up = (y[:, :-1] < 0) & (y[:, 1:] >= 0)
    has = up.any(axis=1) & (y[:, 0] < 0)
    i = np.where(has, up.argmax(axis=1), 0)
    needed = np.where(has, np.minimum(i + 3, m - 1), m - 1)
    good = (ok | (np.arange(m) > needed[:, None])).all(axis=1)
    u = np.log(np.maximum(y + SHIFT, 1e-12))
    lo, hi = np.zeros(n), np.ones(n)
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        below = _cubic(u, i, mid) < np.log(SHIFT)
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    V_oc = voltages[0] + (i + 0.5 * (lo + hi)) * h
    # The largest power on 50 points per interval on both sides of the largest on the grid.
    k = np.clip(np.argmax(-voltages * y * (np.arange(m) <= i[:, None] + 1), axis=1), 1, m - 2)
    P = np.zeros(n)
    for left in (k - 1, k):
        for t in np.linspace(0.0, 1.0, 51):
            power = -(voltages[0] + (left + t) * h) * (np.exp(_cubic(u, left, t)) - SHIFT)
            P = np.maximum(P, power)
    J_sc = -y[:, 0]
    with np.errstate(all="ignore"):
        out = np.stack([V_oc, P / (V_oc * J_sc), J_sc, P], axis=1)
    out[~(has & good)] = np.nan
    return out, good, has


# ------------------------------------------------------------------------------------ the run
def config_of(stage: int, n: int | None = None, chunk: int = 0) -> dict:
    spec = dict(STAGES[stage])
    if n is not None:
        spec["n"] = n
    A, B = unit_sample(spec["n"])
    return spec | {
        "stage": stage, "seed": SEED, "chunk": chunk, "voltages": [float(v) for v in V],
        "parameters": [list(p) for p in PARAMETERS], "capture_bulk": CAPTURE,
        "work_function_offset": WORK_FUNCTION_OFFSET, "reference_nm": list(REFERENCE_NM),
        "base": CASE.name, "J_gen": "control volumes",
        "sample_sha256": hashlib.sha256(np.stack([A, B]).tobytes()).hexdigest(),
    }  # fmt: skip


def devices_per_case(config: dict) -> int:
    return config["n"] * block_size(config["second"], D)


def chunks(config: dict, out: Path, share=(0, 1)) -> tuple[list[tuple[dict, int]], int]:
    """The chunks (case, number) without a result, and how many there are; of `share` (k, n) every
    n-th from the k-th on, whatever is solved already: n processes never take the same one."""
    total = -(-devices_per_case(config) // config["chunk"])
    every = [(case, k) for case in cases(config) for k in range(total)][share[0] :: share[1]]
    return [(c, k) for c, k in every if not chunk_path(out, c, k).exists()], len(every)


def chunk_path(out: Path, case: dict, k: int) -> Path:
    return out / case["name"] / f"{k:05d}.npz"


def kept_rows(config: dict) -> np.ndarray:
    total = devices_per_case(config)
    rng = np.random.default_rng(config["seed"])
    return np.sort(rng.choice(total, min(KEPT_CURVES, total), replace=False))


def solve_chunk(config: dict, sample, case: dict, k: int, out: Path, batch: int, vmap: bool,
                between: int) -> dict:  # fmt: skip
    """Builds, solves and saves one chunk; returns its seconds."""
    from jaxdd.batch import solve_batch

    index = np.arange(k * config["chunk"], min((k + 1) * config["chunk"], devices_per_case(config)))
    x = physical(rows(*sample, index, config["second"]))
    J, ok = np.empty((len(x), V.size)), np.empty((len(x), V.size), dtype=bool)
    its, J_gen = np.empty((len(x), V.size), dtype=np.int32), np.empty(len(x))
    build = solve = 0.0
    for a in range(0, len(x), batch):
        part = x[a : a + batch]
        m = len(part)
        part = np.concatenate([part, np.repeat(part[-1:], batch - m, axis=0)])  # one shape
        t0 = time.perf_counter()
        devices = (vmap_batch if vmap else host_batch)(part, case)
        light = generation_current(devices)  # waits for the build
        t1 = time.perf_counter()
        result = [np.asarray(r)[:m] for r in solve_batch(devices, V, between=between)]
        build, solve = build + t1 - t0, solve + time.perf_counter() - t1
        J[a : a + m], ok[a : a + m], its[a : a + m] = result
        J_gen[a : a + m] = light[:m] * case["suns"]
        del devices  # a GPU then holds one batch, not two, while it builds the next
    values, good, has = targets(V, J, ok, J_gen)
    kept = np.flatnonzero(np.isin(index, kept_rows(config)))
    path = chunk_path(out, case, k)
    path.parent.mkdir(parents=True, exist_ok=True)
    part_file = path.with_suffix(f".{os.getpid()}.part")
    with part_file.open("wb") as f:
        np.savez(f, targets=values.astype(np.float32), converged=good, has_voc=has,
                 unconverged_voltages=(~ok).sum(axis=1).astype(np.uint8),
                 steps=its.mean(axis=1).astype(np.float32),
                 kept=index[kept], J=J[kept].astype(np.float32), J_gen=J_gen.astype(np.float32),
                 seconds=np.array([build, solve]))  # fmt: skip
    os.replace(part_file, path)  # a chunk is there whole or not at all
    return {"build": build, "solve": solve, "curves": len(x)}


def _count_compilation() -> list[float]:
    """A list that JAX appends the seconds of each compilation to."""
    import jax

    seconds: list[float] = []

    def listen(event: str, duration: float, **_) -> None:
        if event.endswith("backend_compile_duration"):
            seconds.append(duration)

    jax.monitoring.register_event_duration_secs_listener(listen)
    return seconds


def _worker(index: int, config: dict, out: Path, batch: int, between: int, tasks, done) -> None:
    from run import SINGLE_THREAD_XLA

    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_FLAGS"] = SINGLE_THREAD_XLA
    if hasattr(os, "sched_setaffinity"):  # before JAX loads (benchmarks/run.py, `_cpu_worker`)
        cpus = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpus[index % len(cpus)]})
    compiled = _count_compilation()
    sample = unit_sample(config["n"])
    while (task := tasks.get()) is not None:
        before = sum(compiled)
        try:
            row = solve_chunk(config, sample, *task, out, batch, False, between)
        except Exception as error:  # reported by the parent, which then stops
            done.put({"error": f"{task[0]['name']} chunk {task[1]}: {error!r}"})
            return
        done.put(row | {"compile": sum(compiled) - before, "worker": index})


def _on_cpu(config, out, todo, procs, batch, between, report) -> None:
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    context = multiprocessing.get_context("spawn")
    tasks, done = context.Queue(), context.Queue()
    for task in todo:
        tasks.put(task)
    for _ in range(procs):
        tasks.put(None)
    workers = [context.Process(target=_worker, args=(i, config, out, batch, between, tasks, done),
                               daemon=True) for i in range(procs)]  # fmt: skip
    for w in workers:
        w.start()
    try:
        for _ in todo:
            while True:
                try:
                    row = done.get(timeout=30)
                    break
                except Exception:  # queue.Empty: still running, unless a process has died
                    if any(w.exitcode not in (None, 0) for w in workers):
                        raise RuntimeError("a worker process ended (memory?); run again to "
                                           "resume, with fewer --procs") from None  # fmt: skip
            if "error" in row:
                raise RuntimeError(row["error"])
            report(row)
    finally:
        for w in workers:
            if w.is_alive() and sys.exc_info()[0] is not None:
                w.terminate()
            w.join()


def _on_gpu(config, out, todo, batch, between, report) -> None:
    compiled = _count_compilation()
    sample = unit_sample(config["n"])
    for case, k in todo:
        before = sum(compiled)
        row = solve_chunk(config, sample, case, k, out, batch, True, between)
        report(row | {"compile": sum(compiled) - before})


def _replace(file: Path, text: str) -> None:
    """`file` with this text, there whole or not at all, also where two processes write it."""
    part = file.with_suffix(f".{os.getpid()}.part")
    part.write_text(text)
    os.replace(part, file)


def run(config: dict, out: Path, gpu: bool, procs: int, batch: int, between: int,
        share: tuple[int, int] = (0, 1)) -> dict:  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    file = out / "config.json"
    if file.exists():
        if json.loads(file.read_text()) != json.loads(json.dumps(config)):
            raise SystemExit(f"{file} describes another study; use another --out")
    else:
        _replace(file, json.dumps(config, indent=1) + "\n")
    todo, total = chunks(config, out, share)
    of = f" (share {share[0]} of {share[1]})" if share[1] > 1 else ""
    print(f"{len(todo)} of {total} chunks to solve{of}", flush=True)
    sums = {"build": 0.0, "solve": 0.0, "compile": 0.0, "curves": 0}
    # The machine and the commit as the run starts: the checkout may change under a long one.
    stamp, about = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"), machine(gpu)
    stamp += f"_{share[0]}of{share[1]}" if share[1] > 1 else ""
    start, shown, count = time.perf_counter(), 0.0, 0

    def save() -> dict:
        """The session so far, in its file: one that is cut short leaves its seconds too."""
        wall = time.perf_counter() - start
        session = about | {
            "mode": "gpu" if gpu else "cpu", "procs": 1 if gpu else procs, "batch": batch,
            "between": between, "share": list(share),
            "finished": count == len(todo), "chunks": count, "curves": sums["curves"],
            "seconds_total": wall,
            "curves_per_s_total": sums["curves"] / wall if count else None,
            # Summed over the processes on a CPU; `solve` and `build` hold their compilation.
            "process_seconds": {k: sums[k] for k in ("build", "solve", "compile")},
        }  # fmt: skip
        if todo:
            _replace(out / f"session_{stamp}.json", json.dumps(session, indent=1) + "\n")
        return session

    save()

    def report(row: dict) -> None:
        nonlocal shown, count
        count += 1
        for key in sums:
            sums[key] += row[key]
        now = time.perf_counter() - start
        if now - shown > 30 or count == len(todo):
            shown = now
            left = now / count * (len(todo) - count)
            print(f"{count}/{len(todo)} chunks, {sums['curves'] / now:.0f} curves/s with "
                  f"everything, about {left / 60:.0f} min left", flush=True)  # fmt: skip
            save()

    if todo and gpu:
        _on_gpu(config, out, todo, batch, between, report)
    elif todo:
        _on_cpu(config, out, todo, min(procs, len(todo)), batch, between, report)
    session = save()
    print(json.dumps(session, indent=1))
    return session


def machine(gpu: bool) -> dict:
    import tomllib
    from importlib.metadata import version

    from run import _cpu_model, _jaxdd_commit, _memory_gb

    # The checkout's version: an editable install keeps the one it was installed with.
    source = tomllib.loads((ROOT / "pyproject.toml").read_text())
    report = {
        "date": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"), "commit": _jaxdd_commit(),
        "versions": {"jaxdd": source["project"]["version"]}
        | {p: version(p) for p in ("jax", "numpy", "scipy")}
        | {"python": platform.python_version()},
        "cpu": _cpu_model(), "logical_cores": os.cpu_count(), "memory_gb": _memory_gb(),
    }  # fmt: skip
    if gpu:
        import jax

        report["gpu"] = [d.device_kind for d in jax.devices()]
    return report


# --------------------------------------------------------------------------------- the checks
def _random_devices(n: int, seed: int) -> np.ndarray:
    return physical(np.random.default_rng(seed).random((n, D)))


def spread(x: np.ndarray) -> dict:
    x = np.abs(x[np.isfinite(x)])
    if not x.size:
        return {"devices": 0}
    q = np.quantile(x, [0.5, 0.9, 0.99, 1.0])
    return {"devices": int(x.size)} | {
        k: float(v) for k, v in zip(("median", "q90", "q99", "max"), q, strict=True)
    }


def check(config: dict, n: int, out: Path) -> dict:
    """What the batch build's points per layer, 400 grid points and the voltage step change in the
    targets, on `n` random devices of the study at the middle density and the first light."""
    from jaxdd.batch import solve_batch

    x = _random_devices(n, SEED + 1)
    density = config["densities"][len(config["densities"]) // 2]
    fine = np.round(np.arange(0.0, V[-1] + 1e-9, 0.005), 6)
    report: dict = {"devices": n, "density": density}
    for kind in config["kinds"]:
        case = {"name": kind, "kind": kind, "density": 0.0 if kind == "none" else density,
                "suns": config["suns"][0]}  # fmt: skip

        def solved(batch, voltages, case=case):
            J, ok, _ = (np.asarray(a) for a in solve_batch(batch, voltages))
            return targets(voltages, J, ok, generation_current(batch) * case["suns"])

        base, good, has = solved(host_batch(x, case), V)
        others = {
            "vmap_build": solved(vmap_batch(x, case), V)[0],
            "1600_points": solved(host_batch(x, case, 1600), V)[0],
            "5_mV": solved(host_batch(x, case), fine)[0],
        }
        report[kind] = {"unconverged": int((~good).sum()), "no_V_oc": int((good & ~has).sum())} | {
            name: {t: spread(other[:, i] - base[:, i]) for i, t in enumerate(TARGETS)}
            for name, other in others.items()
        }
    (out / "check.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return report


def compare_simss(n: int, procs: int, docker: str, tight: int, out: Path, limit: int) -> dict:
    """`n` random devices of the study at random ion densities, frozen and free, through SimSS and
    jaxdd on SIMsalabim's grid with SimSS's Bernoulli series, as `tiers_simss.py` compares. A
    SimSS run is ended after `limit` seconds and has no curve then."""
    from dataclasses import replace

    import tiers_simss as ts

    ts.V, ts.RUN_TIMEOUT = V, limit  # the study's voltages in its functions
    rng = np.random.default_rng(SEED + 2)
    x = _random_devices(n, SEED + 2)
    density = 10 ** rng.uniform(21, np.log10(4e24), n)
    report: dict = machine(False) | {"devices": n, "procs": procs, "run_limit_s": limit}
    arrays: dict = {"V": V, "x": x, "density": density}
    for kind in ("frozen", "free"):
        setups = [setup_of(row, {"kind": kind, "density": c, "suns": 1.0})
                  for row, c in zip(x, density, strict=True)]  # fmt: skip
        if kind == "free":  # a pre-bias changes nothing in the steady state of free ions
            for s in setups:
                s.raw["preCond"] = "0"
        simss, ours = ts.run_simss(setups, procs, docker), ts.run_jaxdd(setups)
        gap, _ = ts.gaps(ours["J"], ours["ok"], simss["J"], ours["J_gen"])
        t_ours = targets(V, ours["J"], ours["ok"], ours["J_gen"])[0]
        t_simss = targets(V, simss["J"], np.isfinite(simss["J"]), ours["J_gen"])[0]
        report[kind] = {
            "simss_version": simss["version"], "simss_seconds": simss["seconds"],
            # The last runs keep only some of the processes busy: the wall time of so few devices
            # overstates a long study's, the runs' own seconds spread over the processes do not.
            # Runs ended at the limit count with it, so the rate is an upper bound.
            "simss_curves_per_s_wall": n / simss["seconds"],
            "simss_curves_per_s_processes": procs * n / float(np.nansum(simss["run_seconds"])),
            "simss_run_seconds": spread(simss["run_seconds"]),
            "simss_failed_runs": len(simss["failed"]),
            "simss_timed_out_runs": len(simss["timed_out"]),
            "simss_skipped_voltages": int(np.isnan(simss["J"]).sum()),
            "simss_pre_bias_not_converged": int(simss["pre_bias"].sum()),
            "jaxdd_unconverged_voltages": int((~ours["ok"]).sum()),
            "gap_to_1V_over_J_gen": ts.quantiles(gap),
            "targets": {t: spread(t_ours[:, i] - t_simss[:, i]) for i, t in enumerate(TARGETS)},
        }  # fmt: skip
        arrays |= {f"J_simss_{kind}": simss["J"], f"J_jaxdd_{kind}": ours["J"],
                   f"ok_jaxdd_{kind}": ours["ok"], f"gap_{kind}": gap, "J_gen": ours["J_gen"],
                   f"simss_pre_bias_{kind}": simss["pre_bias"],
                   f"simss_run_seconds_{kind}": simss["run_seconds"]}  # fmt: skip
        _save_simss(out, report, arrays)
        far = np.flatnonzero(np.nan_to_num(gap, nan=0.0) > ts.TOL)
        far = far[np.argsort(-gap[far])][:tight]
        if far.size:
            again = ts.run_simss([replace(setups[k], raw={**setups[k].raw, "tolDens": "1e-9",
                                                          "tolPois": "1e-9"}) for k in far],
                                 procs, docker)  # fmt: skip
            closer, _ = ts.gaps(ours["J"][far], ours["ok"][far], again["J"], ours["J_gen"][far])
            still = ~(np.nan_to_num(closer, nan=np.inf) <= ts.TOL)
            report[kind]["at_tolerances_of_1e-9"] = {
                "devices": int(far.size), "seconds": again["seconds"],
                "still_beyond_1e-3": int(still.sum()),
                "of_these_pre_bias_not_converged": int((still & again["pre_bias"]).sum()),
            }  # fmt: skip
            arrays |= {f"tight_devices_{kind}": far, f"gap_tight_{kind}": closer}
            _save_simss(out, report, arrays)
    print(json.dumps(report, indent=1))
    return report


def _save_simss(out: Path, report: dict, arrays: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "simss.json").write_text(json.dumps(report, indent=1) + "\n")
    np.savez_compressed(out / "simss.npz", **arrays)


# ------------------------------------------------------------------------------- the analysis
def indices(f: np.ndarray, second: bool, resamples: int = 0, seed: int = SEED) -> dict:
    """Sobol indices of one target from its values `f`, blocks × `block_size` (`rows`' order):
    `S1` by Saltelli et al. 2010's estimator, `ST` by Jansen's, with `second` `S2` (d × d, above
    the diagonal) by Saltelli 2002's; with `resamples` the standard error of each (`S1_se`, …)
    from bootstrap samples of the blocks."""
    d = (f.shape[1] - 2) // (2 if second else 1)
    f = f - f[:, :2].mean()  # the indices do not depend on a constant, their scatter does
    A, B, AB = f[:, 0], f[:, 1], f[:, 2 : 2 + d]
    parts = [B[:, None] * (AB - A[:, None]), 0.5 * (A[:, None] - AB) ** 2]
    pairs = np.array(list(combinations(range(d), 2)))
    if second:
        BA = f[:, 2 + d :]
        parts.append(BA[:, pairs[:, 0]] * AB[:, pairs[:, 1]] - (A * B)[:, None])
    parts.append(np.stack([(A + B) / 2, (A**2 + B**2) / 2], axis=1))
    per_block = np.concatenate(parts, axis=1)

    def from_means(m: np.ndarray) -> list[np.ndarray]:
        variance = (m[:, -1] - m[:, -2] ** 2)[:, None]
        with np.errstate(all="ignore"):
            q = m[:, :-2] / variance
        first, total = q[:, :d], q[:, d : 2 * d]
        both = q[:, 2 * d :] - first[:, pairs[:, 0]] - first[:, pairs[:, 1]] if second else None
        return [first, total] + ([both] if second else [])

    def square(v: np.ndarray) -> np.ndarray:
        out = np.full((d, d), np.nan)
        out[pairs[:, 0], pairs[:, 1]] = v
        return out

    names = ["S1", "ST"] + (["S2"] if second else [])
    result = {}
    for name, v in zip(names, from_means(per_block.mean(axis=0)[None]), strict=True):
        result[name] = square(v[0]) if name == "S2" else v[0]
    result["variance"] = float(per_block[:, -1].mean() - per_block[:, -2].mean() ** 2)
    if resamples:
        rng, n, means = np.random.default_rng(seed), len(f), []
        for _ in range(0, resamples, 100):
            weights = rng.multinomial(n, np.full(n, 1 / n), size=100).astype(float) / n
            means.append(weights @ per_block)
        for name, v in zip(names, from_means(np.concatenate(means)), strict=True):
            se = v.std(axis=0, ddof=1)
            result[f"{name}_se"] = square(se) if name == "S2" else se
    return result


def load(out: Path, config: dict, case: dict) -> dict:
    """A case's results over all devices, or None where a chunk is missing."""
    total = -(-devices_per_case(config) // config["chunk"])
    paths = [chunk_path(out, case, k) for k in range(total)]
    if not all(p.exists() for p in paths):
        return {}
    parts = [np.load(p) for p in paths]
    keys = ("targets", "converged", "has_voc", "unconverged_voltages", "steps", "seconds")
    return {k: np.concatenate([np.atleast_1d(p[k]) for p in parts]) for k in keys}


def analyse(out: Path, resamples: int) -> dict:
    config = json.loads((out / "config.json").read_text())
    per_block, second, n = block_size(config["second"], D), config["second"], config["n"]
    report: dict = {"names": list(NAMES), "resamples": resamples, "cases": {}}
    without: dict = {}
    for case in cases(config):  # the ion-free case comes first at each light
        data = load(out, config, case)
        if not data:
            print(f"{case['name']}: not complete, left out")
            continue
        blocks = {t: data["targets"][:, i].astype(float).reshape(n, per_block)
                  for i, t in enumerate(TARGETS)}  # fmt: skip
        if case["kind"] == "none":
            without[case["suns"]] = blocks["P"]
        elif case["suns"] in without:
            blocks["loss"] = without[case["suns"]] - blocks["P"]
        lost = ~np.isfinite(blocks["P"])
        row = case | {
            "devices": int(lost.size), "devices_unconverged": int((~data["converged"]).sum()),
            "devices_without_V_oc": int((data["converged"] & ~data["has_voc"]).sum()),
            "unconverged_voltages": int(data["unconverged_voltages"].sum()),
            "blocks_left_out": int(lost.any(axis=1).sum()), "blocks": n,
            "steps_per_voltage": float(data["steps"].mean()),
            "process_seconds": data["seconds"].reshape(-1, 2).sum(axis=0).tolist(), "targets": {},
        }  # fmt: skip
        for name, f in blocks.items():
            keep = np.isfinite(f).all(axis=1)
            if keep.sum() < 2:
                continue
            values = f[keep][:, :2]  # A and B: the random devices of the study
            entry = {
                "blocks": int(keep.sum()),
                "mean": float(values.mean()),
                "quantiles_5_50_95": np.quantile(values, [0.05, 0.5, 0.95]).tolist(),
            }
            entry |= _lists(indices(f[keep], second, resamples))
            grown = {}
            m = 64
            while m <= n:  # the first m blocks are the study of m
                part = f[:m][keep[:m]]
                if len(part) > 1:
                    s = indices(part, second)
                    grown[m] = {"S1": s["S1"].tolist(), "ST": s["ST"].tolist()}
                m *= 2
            entry["against_n"] = grown
            row["targets"][name] = entry
        report["cases"][case["name"]] = row
        _show(row)
    # Without ions, and with free ones in the steady state, the pre-bias has no influence.
    k = NAMES.index("x_ion")
    control = {name: {t: [e["ST"][k], e["ST_se"][k] if resamples else None]
                      for t, e in row["targets"].items() if row["kind"] != "frozen"}
               for name, row in report["cases"].items() if row["kind"] != "frozen"}  # fmt: skip
    report["control_ST_of_x_ion"] = control
    print("control, the total index of x_ion where it must be zero:", json.dumps(control))
    (out / "analysis.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def _lists(result: dict) -> dict:
    """For JSON: arrays as lists, a nan (below the diagonal of `S2`) as None."""

    def plain(v):
        if isinstance(v, np.ndarray):
            return [plain(x) for x in v]
        return None if np.isnan(v) else float(v)

    return {k: plain(v) for k, v in result.items()}


def _show(row: dict) -> None:
    print(f"\n{row['name']}: {row['devices_unconverged']} of {row['devices']} devices not "
          f"converged, {row['devices_without_V_oc']} without V_oc, {row['blocks_left_out']} of "
          f"{row['blocks']} blocks left out")  # fmt: skip
    for name in ("P", "loss"):
        if (e := row["targets"].get(name)) is None:
            continue
        q = e["quantiles_5_50_95"]
        se = e.get("ST_se", [float("nan")] * D)
        top = sorted(range(D), key=lambda i: -e["ST"][i])[:6]
        print(f"  {name}: median {q[1]:.4f} V (5–95 %: {q[0]:.4f} to {q[2]:.4f}); total indices "
              + ", ".join(f"{NAMES[i]} {e['ST'][i]:.3f}±{se[i]:.3f}" for i in top))  # fmt: skip


def plan(config: dict) -> None:
    every = cases(config)
    total = len(every) * devices_per_case(config)
    print(f"stage {config['stage']}: N = {config['n']}, d = {D}, "
          f"{'first and second order' if config['second'] else 'first order'} and totals\n"
          f"{len(every)} cases × {devices_per_case(config)} devices = {total} curves of "
          f"{V.size} voltages")  # fmt: skip
    for name, log, lo, hi, source in PARAMETERS:
        print(f"  {name:8s} {lo:.4g} to {hi:.4g} {'(log)' if log else '':5s} {source}")
    # This study's devices, which cost more than the paper's sets: the start at the pre-bias waits
    # for a batch's slowest device, and the interfaces have traps. The CPU's rate is stage 2's
    # with everything. The A100s' is extrapolated, not measured: 230 to 280 curves/s on an RTX
    # 4070 Ti SUPER (batches of 1024 to 4096), times 2.7, the ratio of an A100 with 40 GB to it
    # on `hard.py`'s devices and on `bench.py`'s, times two cards.
    # SimSS's are those of its 256 runs (`simss`), upper bounds.
    for name, slow, fast in (("two A100s of 40 GB, extrapolated", 1100, 1500),
                             ("16-core desktop CPU", 372, 372),
                             ("SimSS on that CPU", 0.53, 0.68)):  # fmt: skip
        print(f"  {name}: {total / fast / 3600:.1f} h to {total / slow / 3600:.1f} h")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("plan", "run", "check", "simss", "analyse"))
    parser.add_argument("--stage", type=int, choices=tuple(STAGES), default=1)
    parser.add_argument("--n", type=int, help="points of the sequence, instead of the stage's")
    parser.add_argument("--out", type=Path, help="directory of the results")
    parser.add_argument("--gpu", action="store_true", help="one process, large batches on the GPU")
    parser.add_argument("--procs", type=int, default=os.cpu_count(), help="CPU processes")
    parser.add_argument("--batch", type=int, help="devices per batch: 16384 on a GPU, 2 on a CPU")
    parser.add_argument("--between", type=int, default=0,
                        help="solve_batch's: voltages put between where one failed")  # fmt: skip
    parser.add_argument("--share", default="0/1", metavar="K/N",
                        help="run: the K-th of N shares, for N processes at once")  # fmt: skip
    parser.add_argument("--devices", type=int, default=256, help="of check and simss")
    parser.add_argument("--docker", help="image with both SimSS binaries, for simss")
    parser.add_argument("--tight", type=int, default=64, help="simss: devices rerun at 1e-9")
    parser.add_argument("--limit", type=int, default=600, help="simss: seconds a run may take")
    parser.add_argument("--resamples", type=int, default=1000, help="bootstrap, of analyse")
    args = parser.parse_args(argv)
    if args.command != "plan" and args.out is None:
        parser.error("--out DIR")
    if args.command == "simss" and not args.docker:
        parser.error("--docker IMAGE")
    share = tuple(int(v) for v in args.share.split("/"))
    if len(share) != 2 or not 0 <= share[0] < share[1]:
        parser.error("--share K/N with 0 <= K < N")
    batch = args.batch or (16384 if args.gpu else 2)
    # A chunk is one batch on a GPU; on a CPU some seconds of one process.
    config = config_of(args.stage, args.n, batch if args.gpu else 272)
    if args.command == "plan":
        plan(config)
    elif args.command == "run":
        if not args.gpu:
            os.environ["JAX_PLATFORMS"] = "cpu"
        else:
            import jax

            if jax.default_backend() == "cpu":
                parser.error("--gpu: JAX sees no GPU")
        run(config, args.out, args.gpu, args.procs, batch, args.between, share)
    elif args.command == "check":
        args.out.mkdir(parents=True, exist_ok=True)
        check(config, args.devices, args.out)
    elif args.command == "simss":
        compare_simss(args.devices, args.procs, args.docker, args.tight, args.out, args.limit)
    else:
        analyse(args.out, args.resamples)
    return 0


if __name__ == "__main__":
    sys.exit(main())
