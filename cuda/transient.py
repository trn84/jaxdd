"""Transients of `jaxdd.batch.prepare`'s devices by the CUDA kernel `transient.cu` (prototype):
devices without mobile ions through `simss_input.TVG`'s steps, as `jaxdd.solve_transient` takes
them, at a given voltage, with a series resistance and at the open circuit."""

from __future__ import annotations

import ctypes as C

import numpy as np
from kernel import _ROUND_OFF, KNOWN, MU0, N0, Gpu, Q, compile_cubin, drain

SEG = np.dtype([("on", "f8"), ("op", "f8")]
               + [(k, "f4") for k in ("mun", "mup", "eps", "kd", "ni2", "dop")]
               + [("end", "i4"), ("pad", "i4")])  # fmt: skip
LEVEL = np.dtype([(k, "f4") for k in ("cn", "cp", "cn0", "cp0", "nt", "charged")])
DEV = np.dtype([(k, "f8") for k in ("v0", "vL", "dv", "lnL", "lpL", "lnR", "lpR", "wl", "wr", "gp",
                                    "R", "Gsh")]
               + [(k, "f4") for k in ("vol", "jn", "floor", "jscale")]
               + [("first", "i4"), ("count", "i4")])  # fmt: skip
STEP = np.dtype([("t", "f8"), ("V", "f8"), ("G", "f4"), ("flags", "i4")])
OC, RELATIVE, JUMP = 1, 2, 4


class Args(C.Structure):
    _fields_ = [(k, C.c_uint64) for k in ("pts", "lanes", "dev", "seg", "lev", "h", "G", "step",
                                          "V", "J", "its", "queue", "steps")] + [
        (k, C.c_int) for k in ("ndev", "iters", "maxit", "pad")]  # fmt: skip


def compact(b: dict) -> dict:
    """`prepare`'s batch as the kernel's arrays: the material and its trap levels by runs of equal
    points, the interval and the generation by point."""

    def g(*keys):
        v = b
        for k in keys:
            v = v[k]
        return np.asarray(v, dtype=float)

    if extra := set(b["s"]) - KNOWN - {"tq", "tcwe"}:
        raise ValueError(f"not in the prototype: {sorted(extra)}")
    if np.any(g("ion", "a_totals") > 0) or np.any(g("ion", "c_totals") > 0) or np.any(g("free")):
        raise ValueError("not in the prototype: mobile ions, free ends")
    n, P = g("x").shape
    vt = g("Vt")
    Vt, L = vt[:, None], g("L")[:, None]

    def ends(v):  # an interior point's array on every point
        return np.pad(v, ((0, 0), (1, 1), *[(0, 0)] * (v.ndim - 2)), mode="edge")

    seg = np.zeros((n, P), SEG)
    for k, v in {"on": g("offset_n") / Vt - np.log(N0), "op": g("offset_p") / Vt + np.log(N0),
                 "mun": g("mu_n") / MU0, "mup": g("mu_p") / MU0,
                 "eps": 2 * g("eps") * Vt / (Q * N0 * L**2), "kd": g("rec", "kd") * N0,
                 "ni2": g("rec", "ni2") / N0**2,
                 "dop": ends(g("s", "dop") + g("s", "a_fix") - g("s", "c_fix")) / N0,
                 }.items():  # fmt: skip
        seg[k] = v
    Nt = g("s", "Nt")
    several = Nt.ndim == 3

    def levels(v):  # points x levels, whatever the leaf carries
        v = np.asarray(v, dtype=float)
        v = v if v.ndim == 3 else v[..., None]
        return ends(np.broadcast_to(v, (n, P - 2, Nt.shape[2] if several else 1)))

    Nt = levels(Nt)
    lev = np.zeros(Nt.shape, LEVEL)
    Cn, Cp = levels(b["s"]["Cn"]), levels(b["s"]["Cp"])
    lev["nt"], lev["cn"], lev["cp"] = Nt / N0, Cn * N0, Cp * N0
    lev["cn0"], lev["cp0"] = Cn * levels(b["s"]["nt0"]), Cp * levels(b["s"]["pt0"])
    if "tq" in b["s"]:
        lev["charged"] = np.where(levels(b["s"]["tq"]) > 0,
                                  np.where(levels(b["s"]["tcwe"]) > 0, 1, -1), 0)  # fmt: skip
    lev[Nt <= 0] = np.zeros((), LEVEL)
    used = (Nt > 0).any((0, 1))  # a level no device has takes no time
    lev = np.ascontiguousarray(lev[:, :, used])
    raw = np.concatenate([seg.view("u1").reshape(n, P, SEG.itemsize),
                          lev.view("u1").reshape(n, P, -1)], axis=2)  # fmt: skip
    new = np.any(raw[:, 1:] != raw[:, :-1], axis=2)  # a run ends before each change
    runs = new.sum(1).max() + 1
    out, lout = np.zeros((n, runs), SEG), np.zeros((n, runs, lev.shape[2]), LEVEL)
    out["end"] = P
    for d in range(n):
        last = np.append(np.flatnonzero(new[d]), P - 1)
        out[d, : len(last)], lout[d, : len(last)] = seg[d, last], lev[d, last]
        out["end"][d, : len(last)] = last
    dev = np.zeros(n, DEV)
    ln_n = np.log(g("N_c")[:, 0]) + g("E_c")[:, 0] / vt  # `solver._initial`, as in kernel.py
    ref_n = ln_n - g("offset_n")[:, 0] / vt
    ref_p = 2 * np.log(g("ni")[:, 0]) - ln_n + g("offset_p")[:, 0] / vt
    for k, v in {"v0": g("V0") / vt, "vL": g("VL") / vt, "dv": 0.5 * g("left_elec") / vt,
                 "lnL": g("ln_n_left") - np.log(N0), "lpL": g("ln_p_left") - np.log(N0),
                 "lnR": g("ln_n_right") - np.log(N0), "lpR": g("ln_p_right") - np.log(N0),
                 "wl": g("W_L") / vt - ref_n, "wr": g("W_R") / vt - ref_n, "gp": ref_n + ref_p,
                 "R": g("R_series"), "Gsh": g("G_shunt"), "vol": 0.5 * L[:, 0] ** 2 / (vt * MU0),
                 "jn": -g("left_elec") * Q * MU0 * vt * N0 / L[:, 0],
                 "floor": g("s", "n_floor")[:, 0] / N0,
                 "jscale": g("J_scale") * L[:, 0] / (Q * MU0 * vt * N0)}.items():  # fmt: skip
        dev[k] = v
    return {"seg": out, "lev": lout, "dev": dev, "h": g("h").astype("f4"),
            "G": (g("G") / N0).astype("f4")}  # fmt: skip


def take(c: dict, idx) -> dict:
    return {k: v[idx] for k, v in c.items()}


def program(t, V, oc, G, relative) -> np.ndarray:
    """The steps (devices x steps) for the kernel. A step is a jump where the light, the circuit or
    the voltage's slope is not the step's before: nothing is extrapolated into it."""
    s = np.zeros(t.shape, STEP)
    s["t"], s["V"], s["G"] = t, np.where(oc, 0.0, V), G
    if np.any(t[:, 0] != 0) or np.any(np.diff(t, axis=1) <= 0):
        raise ValueError("not in the prototype: steps that do not start at 0 and rise")
    jump = np.zeros(t.shape, bool)
    jump[:, 1] = True
    for v in (oc, G, relative):
        jump[:, 1:] |= v[:, 1:] != v[:, :-1]
    slope = np.diff(s["V"], axis=1) / np.diff(t, axis=1)
    size = np.abs(slope).max(1, keepdims=True)
    jump[:, 2:] |= np.abs(np.diff(slope, axis=1)) > 1e-6 * size
    s["flags"] = OC * oc + RELATIVE * relative + JUMP * jump
    return s


def solve(c: dict, steps, gpu: Gpu, again=True, **options):
    """`(V_ext, J_ext, Newton steps, info)`, devices x steps: in FP32 (`one_pass`), and with `again`
    the devices with a step not converged, or whose current differs along the device, once more in
    FP64."""
    V, J, its, info = one_pass(c, steps, gpu, **options)
    left = np.flatnonzero((its == 0).any(1))
    info["again"] = len(left)
    if again and len(left):
        V[left], J[left], its[left], more = one_pass(
            take(c, left), steps[left], gpu, **{**options, "real": "double", "iters": 2}
        )
        info["seconds"] += more["seconds"]
    return V, J, its, info


def one_pass(c: dict, steps, gpu: Gpu, lanes=256, iters=8, maxit=100, block=128, real="float",
             pack=False, stop="((size) < 1e-4)", spread=1e-4, poisson_tol="1e-2",
             regs=0):  # fmt: skip
    """`solve` in one precision: a step not converged, and each one after it, has 0 Newton steps."""
    (n, count), P, NLEV = steps.shape, c["h"].shape[1], c["lev"].shape[2]
    pack = pack and real == "float"
    cubin = compile_cubin([
        f"-arch={gpu.arch}", "-use_fast_math", f"-DNP={P - 2}", f"-DNSEG={c['seg'].shape[1]}",
        f"-DNLEV={NLEV}", f"-DREAL={real}", f"-DPOISSON_TOL={poisson_tol}", f"-DPACK={int(pack)}",
        f"-DSPREAD={spread}", *([f"-maxrregcount={regs}"] if regs else []),
        f"-DSTOP(size,s1,s2,it)=({stop} || {_ROUND_OFF})"], "transient.cu")  # fmt: skip
    mod, fn = C.c_void_p(), C.c_void_p()
    gpu("cuModuleLoadData", C.byref(mod), cubin)
    gpu("cuModuleGetFunction", C.byref(fn), mod, b"transients")
    size = 4 if real == "float" else 8
    three = 8 if pack else 3 * size
    point = 32 * (24 + 3 * size + 8 + 5 * three + NLEV * size)
    lanes = min(lanes * gpu.sms, -(-n // block) * block)
    lane = np.zeros(lanes, [("d", "f8", 6), ("f", f"f{size}", 6), ("i", "i4", 6)])
    lane["i"][:, 0] = -1
    dev = c["dev"].copy()
    dev["first"], dev["count"] = np.arange(n) * count, count
    p = {}
    try:
        p.update({k: gpu.put(c[k]) for k in ("seg", "h", "G")})
        p["lev"] = gpu.put(c["lev"] if NLEV else np.zeros(1, LEVEL))
        p.update(dev=gpu.put(dev), step=gpu.put(steps), lanes=gpu.put(lane),
                 pts=gpu.alloc(lanes // 32 * (P - 1) * point), V=gpu.put(np.zeros((n, count))),
                 J=gpu.put(np.zeros((n, count), "f4")), its=gpu.put(np.zeros((n, count), "u1")),
                 queue=gpu.put(np.zeros(1, "u4")), steps=gpu.put(np.zeros(2, "u4")))  # fmt: skip
        args = Args(**{k: v.value for k, v in p.items()}, ndev=n, iters=iters, maxit=maxit)
        info = drain(gpu, fn, args, p["steps"], lanes, block, iters,
                     maxit * count * (n // lanes + 2))  # fmt: skip
        out = (gpu.get(p["V"], (n, count), "f8"), gpu.get(p["J"], (n, count), "f4"),
               gpu.get(p["its"], (n, count), "u1"))  # fmt: skip
    finally:
        for v in p.values():
            gpu("cuMemFree", v)
        gpu("cuModuleUnload", mod)
    return *out, info
