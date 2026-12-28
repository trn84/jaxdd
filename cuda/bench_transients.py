"""The CUDA kernel's transients per second, and its voltages and currents against jaxdd's.

    python cuda/bench_transients.py [transients=16384] [distinct=256] [--lanes N] [--regs N]
    python cuda/bench_transients.py 8192 32 --derivatives     # with those in 16 parameters
    python cuda/bench_transients.py 4096 32 --impedance       # the devices' impedance instead

Some of the committed ZimT inputs, their devices drawn as `validation/transient_bench.py` draws
them: the photovoltage after a pulse at the open circuit (`zimt_tpv_light`) and a light pulse on a
device whose traps are several charged levels, in the bulk and at both interfaces
(`zimt_trapfiles_photo_light`). The case `steady` is the J-V curves of the latter's devices in
light, with a series resistance, at external voltages: steps at t = 0. Mobile ions are in
`zimt_ions_fast_light`, a light pulse. `--case` takes one of them, or another input. The
reference takes the current from the fluxes (`currDiffInt = 1`), as the kernel does; the integral
form's differs by the grid's error.
"""

import argparse
import dataclasses
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))

import jax
import jax.numpy as jnp
import numpy as np
from kernel import Cards, Gpu
from transient import compact, impedance, program, solve, take
from transient_bench import variant_setups  # validation's

from jaxdd import (
    TVG,
    build_device,
    device_parameters,
    device_tree,
    prepare,
    read_tvg,
    solve_transient,
)
from jaxdd.impedance import solve_impedance

CASES = ("zimt_tpv_light", "zimt_trapfiles_photo_light", "zimt_ions_fast_light", "steady")

# What the derivatives are in: a parameter, its layer (None: all of them, or none), and the unit of
# its step, relative to the parameter (0) or absolute (eV, ohm m^2)
PARAMETERS = (("k_direct", 1, 0), ("mu_n", 1, 0), ("mu_p", 1, 0), ("eps_r", 1, 0), ("E_c", 1, 0.1),
              ("E_v", 1, 0.1), ("N_c", None, 0), ("N_D", 0, 0), ("N_t_bulk", 1, 0),
              ("C_n_bulk", 1, 0), ("E_t_bulk", 1, 0.1), ("W_L", None, 0.1), ("W_R", None, 0.1),
              ("L", None, 0), ("gen_G", None, 0), ("R_series", None, 1e-3))  # fmt: skip
IONS = (("N_anion", 1, 0), ("N_cation", 1, 0), ("mu_anion", 1, 0), ("mu_cation", 1, 0))


def with_tangents(setups, parameters=None) -> tuple[dict, list[dict]]:
    """The batch of `setups` and its derivatives in each of `parameters`, by `jax.jvp`."""
    parts = [device_parameters(s) for s in setups]
    params = jax.tree.map(lambda *v: jnp.stack([jnp.asarray(x, float) for x in v]),
                          *(p for _, p in parts))  # fmt: skip
    make = jax.jit(jax.vmap(lambda p: device_tree(parts[0][0], p)))
    tangents = []
    for name, layer, unit in parameters or PARAMETERS:
        v = params[name]
        step = jnp.full_like(v, unit) if unit else v
        if "bulk_trap_E" in params and name in ("E_t_bulk", "N_t_bulk"):  # the file's levels
            name = {"E_t_bulk": "bulk_trap_E", "N_t_bulk": "bulk_trap_N"}[name]
            step = jnp.full_like(params[name], unit) if unit else params[name]
        if layer is not None:
            of_layer = jnp.arange(step.shape[1]) == layer
            step = step * of_layer.reshape(-1, *[1] * (step.ndim - 2))
        zero = jax.tree.map(jnp.zeros_like, params)
        batch, d = jax.jvp(make, (params,), (dict(zero, **{name: step}),))
        tangents.append(d)
    return batch, tangents


def derivatives(setups, tvg, gpu, a) -> None:
    """The rate with the derivatives, and these against `jax.jvp` through `solve_transient`."""
    n = len(setups)
    ions = float(setups[0].layers[1].raw.get("N_anion", 0)) > 0
    parameters = PARAMETERS + IONS * ions
    batch, tangents = with_tangents(setups, parameters)
    batch["curr_diff"] = jnp.ones(n)
    for d in tangents:
        d["curr_diff"] = jnp.zeros(n)

    def real(tree):  # without the leaves that no derivative reaches (JAX's float0)
        return {k: real(v) if isinstance(v, dict) else np.asarray(v) for k, v in tree.items()
                if isinstance(v, dict) or v.dtype != jax.dtypes.float0}  # fmt: skip

    host = jax.tree.map(np.asarray, batch)
    rows = [np.broadcast_to(v, (n, len(tvg.t))) for v in (
        tvg.t, tvg.Vext, tvg.oc, tvg.G_frac, np.zeros(len(tvg.t), bool))]  # fmt: skip
    c, steps = compact(host, [real(d) for d in tangents]), program(*rows)
    many = np.resize(np.arange(n), a.transients)
    its, info = solve(take(c, many), steps[many], gpu, lanes=a.lanes, regs=a.regs)[2:]
    stacked = jax.tree.map(lambda *v: v[0] if v[0].dtype == jax.dtypes.float0 else jnp.stack(v),
                           *tangents)  # fmt: skip
    axes = jax.tree.map(lambda v: None if v.dtype == jax.dtypes.float0 else 0, stacked)

    @jax.jit
    def reference(batch, stacked):
        def outputs(b):
            r = solve_transient(b, tvg, ions=ions, vint=True)
            return r.V_ext, r.J_ext

        return jax.vmap(lambda d: jax.jvp(outputs, (batch,), (d,))[1], in_axes=(axes,))(stacked)

    reference(batch, stacked)
    t = time.perf_counter()
    dV, dJ = (np.moveaxis(np.asarray(v), 0, -1) for v in reference(batch, stacked))
    t = time.perf_counter() - t
    print(f"  with the derivatives in {len(parameters)} parameters: "
          f"{a.transients / info['seconds']:.0f} transients/s (jaxdd at batch {n}: {n / t:.1f}); "
          f"{(its == 0).any(1).sum()} unconverged, "
          f"{info['again']} solved again in FP64")  # fmt: skip
    good = (its[:n] > 0).all(1)
    for name, mine, ref in (("V", info["dV"][:n], dV), ("J", info["dJ"][:n], dJ)):
        own, off = np.abs(ref).max(1)[good], np.abs(mine - ref).max(1)[good]
        if own.max() < 1e-3:  # V where it is given, J at the open circuit
            continue
        off = np.where(own > 1e-5 * np.median(own), off / np.maximum(own, 1e-30), 0)
        worst = " ".join(f"{p[0]} {v:.0e}" for p, v in zip(parameters, off.max(0), strict=True))
        print(f"  d{name} against jaxdd, a curve's largest error over its largest value: "
              f"{np.median(off):.1e} at the median; at most, by parameter: {worst}")  # fmt: skip


def spectra(batch, c, gpu, a) -> None:
    """Impedances in light at 0 and 0.8 V, 21 frequencies from 0.01 Hz to 100 MHz."""
    n, f, volts = a.distinct, np.logspace(-2, 8, 21), (0.0, 0.8)
    many = np.resize(np.arange(n), a.transients)
    Y, _, ok, info = impedance(take(c, many), f, volts, gpu)[1:]
    solve_impedance(batch, f, volts[0], max_iter=100)
    t = time.perf_counter()
    ref = [solve_impedance(batch, f, v, max_iter=100) for v in volts]
    t = time.perf_counter() - t
    good, Yr = ok[:n].T & [r.converged for r in ref], np.array([r.Y for r in ref])
    off = np.abs(np.moveaxis(Y[:n], 1, 0) - Yr)[good] / np.abs(Yr[good])
    rate = ok.size / (info["seconds"] + info["spectra"])
    print(f"  {rate:.0f} spectra/s of {len(f)} frequencies with their steady states, "
          f"{ok.size / info['spectra']:.0f} without (jaxdd at batch {n}: {good.size / t:.0f}); "
          f"{(~ok).sum()} unconverged; |dY|/|Y| {np.median(off):.1e} at the median, "
          f"{off.max():.1e} at most; {good.sum()} of {good.size} compared")  # fmt: skip


def curve(setups) -> TVG:
    """The steps of a J-V curve, -0.2 to 1.2 V in 29 external voltages; gives the setups a series
    resistance."""
    for s in setups:
        s.raw["R_series"] = "2e-4"
    V, zero = np.linspace(-0.2, 1.2, 29), np.zeros(29)
    return TVG(t=zero, Vext=V, oc=zero > 0, G_frac=zero + 1, track=zero, dti=zero)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("transients", type=int, nargs="?", default=16384)
    p.add_argument("distinct", type=int, nargs="?", default=256)
    p.add_argument("--lanes", type=int, help="per streaming multiprocessor")
    p.add_argument("--regs", type=int, default=0, help="the registers of a thread at most")
    p.add_argument("--derivatives", action="store_true", help="in PARAMETERS; few `distinct`")
    p.add_argument("--impedance", action="store_true", help="at 0 and 0.8 V")
    p.add_argument("--cards", action="store_true", help="on all GPUs together")
    p.add_argument("--case", action="append", help=f"of {', '.join(CASES)}, or tests/data's")
    a = p.parse_args()
    gpu = Cards() if a.cards else Gpu()
    for case in a.case or CASES:
        steady = case == "steady"
        setups = variant_setups(CASES[1] if steady else case, a.distinct)
        tvg = curve(setups) if steady else read_tvg(setups[0])
        tvg = dataclasses.replace(tvg, track=np.zeros(len(tvg.t), int))
        if a.derivatives:
            print(f"{case}:")
            derivatives(setups, tvg, gpu, a)
            continue
        batch = prepare([build_device(s) for s in setups])
        batch["curr_diff"] = np.ones(a.distinct)
        if a.impedance:
            print(f"{case}, {gpu.name}:")
            spectra(batch, compact(batch), gpu, a)
            continue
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
