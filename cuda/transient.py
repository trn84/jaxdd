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
#: The derivatives in one parameter; `_r`: relative to the field itself
DSEG = np.dtype([(k, "f4") for k in ("on", "op", "mun_r", "mup_r", "eps_r", "kd", "ni2", "dop")])
DLEVEL = np.dtype([(k, "f4") for k in ("cn", "cp", "cn0", "cp0", "nt")])
DDEV = np.dtype([(k, "f4") for k in ("v0", "vL", "lnL", "lpL", "lnR", "lpR", "R", "Gsh", "vol_r",
                                     "jn_r")])  # fmt: skip
STEP = np.dtype([("t", "f8"), ("V", "f8"), ("G", "f4"), ("flags", "i4")])
OC, RELATIVE, JUMP = 1, 2, 4


class Args(C.Structure):
    _fields_ = [(k, C.c_uint64) for k in ("pts", "lanes", "dev", "seg", "lev", "h", "G", "step",
                                          "V", "J", "its", "queue", "steps", "ddev", "dseg", "dlev",
                                          "dG", "dlane", "dV", "dJ")] + [
        (k, C.c_int) for k in ("ndev", "iters", "maxit", "pad")]  # fmt: skip


def _fields(b: dict) -> tuple[dict, dict, dict, dict]:
    """`prepare`'s batch in the kernel's units, FP64: by point (devices x points), by level
    (devices x points x levels), by device, by interval and point."""

    def g(*keys):
        v = b
        for k in keys:
            v = v[k]
        return np.asarray(v, dtype=float)

    n, P = g("x").shape
    vt = g("Vt")
    Vt, L = vt[:, None], g("L")[:, None]

    def ends(v):  # an interior point's array on every point
        return np.pad(v, ((0, 0), (1, 1), *[(0, 0)] * (v.ndim - 2)), mode="edge")

    seg = {"on": g("offset_n") / Vt - np.log(N0), "op": g("offset_p") / Vt + np.log(N0),
           "mun": g("mu_n") / MU0, "mup": g("mu_p") / MU0,
           "eps": 2 * g("eps") * Vt / (Q * N0 * L**2), "kd": g("rec", "kd") * N0,
           "ni2": g("rec", "ni2") / N0**2,
           "dop": ends(g("s", "dop") + g("s", "a_fix") - g("s", "c_fix")) / N0}  # fmt: skip
    Nt = g("s", "Nt")
    several = Nt.shape[2] if Nt.ndim == 3 else 1

    def levels(v):  # points x levels, whatever the leaf carries
        v = np.asarray(v, dtype=float)
        v = v if v.ndim == 3 else v[..., None]
        return ends(np.broadcast_to(v, (n, P - 2, several)))

    Cn, Cp = levels(b["s"]["Cn"]), levels(b["s"]["Cp"])
    lev = {"cn": Cn * N0, "cp": Cp * N0, "cn0": Cn * levels(b["s"]["nt0"]),
           "cp0": Cp * levels(b["s"]["pt0"]), "nt": levels(Nt) / N0,
           "charged": np.zeros((n, P, several))}  # fmt: skip
    if "tq" in b["s"]:
        lev["charged"] = np.where(levels(b["s"]["tq"]) > 0,
                                  np.where(levels(b["s"]["tcwe"]) > 0, 1.0, -1.0), 0.0)  # fmt: skip
    ln_n = np.log(g("N_c")[:, 0]) + g("E_c")[:, 0] / vt  # `solver._initial`, as in kernel.py
    ref_n = ln_n - g("offset_n")[:, 0] / vt
    ref_p = 2 * np.log(g("ni")[:, 0]) - ln_n + g("offset_p")[:, 0] / vt
    dev = {"v0": g("V0") / vt, "vL": g("VL") / vt, "dv": 0.5 * g("left_elec") / vt,
           "lnL": g("ln_n_left") - np.log(N0), "lpL": g("ln_p_left") - np.log(N0),
           "lnR": g("ln_n_right") - np.log(N0), "lpR": g("ln_p_right") - np.log(N0),
           "wl": g("W_L") / vt - ref_n, "wr": g("W_R") / vt - ref_n, "gp": ref_n + ref_p,
           "R": g("R_series"), "Gsh": g("G_shunt"), "vol": 0.5 * L[:, 0] ** 2 / (vt * MU0),
           "jn": -g("left_elec") * Q * MU0 * vt * N0 / L[:, 0],
           "floor": g("s", "n_floor")[:, 0] / N0,
           "jscale": g("J_scale") * L[:, 0] / (Q * MU0 * vt * N0)}  # fmt: skip
    return seg, lev, dev, {"h": g("h"), "G": g("G") / N0}


def compact(b: dict, tangents: list[dict] = ()) -> dict:
    """`prepare`'s batch as the kernel's arrays: the material and its trap levels by runs of equal
    points, the interval and the generation by point. `tangents`: for each parameter a batch of
    derivatives (`jax.jvp` of what makes the batch; a leaf it lacks does not move)."""
    if extra := set(b["s"]) - KNOWN - {"tq", "tcwe"}:
        raise ValueError(f"not in the prototype: {sorted(extra)}")
    totals = (b["ion"]["a_totals"], b["ion"]["c_totals"], b["free"])
    if any(np.any(np.asarray(v, dtype=float) > 0) for v in totals):
        raise ValueError("not in the prototype: mobile ions, free ends")
    fseg, flev, fdev, points = _fields(b)
    n, P = fseg["on"].shape
    seg, lev = np.zeros((n, P), SEG), np.zeros(flev["nt"].shape, LEVEL)
    for k, v in fseg.items():
        seg[k] = v
    for k, v in flev.items():
        lev[k] = v
    lev[~(flev["nt"] > 0)] = np.zeros((), LEVEL)
    used = (lev["nt"] > 0).any((0, 1))  # a level no device has takes no time
    lev = np.ascontiguousarray(lev[:, :, used])
    raw = np.concatenate([seg.view("u1").reshape(n, P, SEG.itemsize),
                          lev.view("u1").reshape(n, P, -1)], axis=2)  # fmt: skip
    new = np.any(raw[:, 1:] != raw[:, :-1], axis=2)  # a run ends before each change
    runs = new.sum(1).max() + 1
    out, lout = np.zeros((n, runs), SEG), np.zeros((n, runs, lev.shape[2]), LEVEL)
    out["end"] = P
    last = np.full((n, runs), P - 1)  # each run's last point
    for d in range(n):
        ends = np.append(np.flatnonzero(new[d]), P - 1)
        last[d, : len(ends)] = ends
        out[d, : len(ends)], lout[d, : len(ends)] = seg[d, ends], lev[d, ends]
        out["end"][d, : len(ends)] = ends
    dev = np.zeros(n, DEV)
    for k, v in fdev.items():
        dev[k] = v
    c = {"seg": out, "lev": lout, "dev": dev, "h": points["h"].astype("f4"),
         "G": points["G"].astype("f4")}  # fmt: skip
    if len(tangents):
        c.update(_tangents(b, tangents, used, last, c))
    return c


def _tangents(b: dict, tangents: list[dict], used, last, c: dict) -> dict:
    """The derivatives of `compact`'s arrays, devices x parameters x ..., by a central difference
    of `_fields` in FP64 (to about 1e-10)."""

    def moved(b, d, h):
        return {k: moved(v, d[k], h) if isinstance(v, dict) and k in d
                else np.asarray(v, dtype=float) + h * np.asarray(d[k], dtype=float) if k in d
                else v for k, v in b.items()}  # fmt: skip

    (n, runs), m = last.shape, len(tangents)
    rows = np.arange(n)[:, None]
    dseg, ddev = np.zeros((n, m, runs), DSEG), np.zeros((n, m), DDEV)
    dlev = np.zeros((n, m, runs, used.sum()), DLEVEL)
    dG = np.zeros((n, m, c["G"].shape[1]), "f4")
    h = 1e-5
    for a, d in enumerate(tangents):
        up, down = _fields(moved(b, d, h)), _fields(moved(b, d, -h))
        fs, fl, fd, fp = ({k: (u[k] - v[k]) / (2 * h) for k in u}
                          for u, v in zip(up, down, strict=True))  # fmt: skip
        if np.any(fp["h"]) or np.any(fl["charged"]) or np.any(fd["dv"]):
            raise ValueError("not in the prototype: a derivative that moves the grid's intervals, "
                             "the temperature or a trap's kind")  # fmt: skip
        mid = {k: 0.5 * (up[0][k] + down[0][k]) for k in ("mun", "mup", "eps")}
        for k in DSEG.names:
            v = fs[k[:-2]] / mid[k[:-2]] if k.endswith("_r") else fs[k]
            dseg[k][:, a] = v[rows, last]
            which = (np.arange(v.shape[1]) > last[:, :, None]).sum(1)  # each point's run
            if np.any(np.abs(v - v[rows, last][rows, which]) > 1e-6 * np.abs(v).max()):
                raise ValueError(f"not in the prototype: {k} changing unevenly in a layer")
        for k in DLEVEL.names:
            dlev[k][:, a] = np.where(c["lev"]["nt"] > 0, fl[k][:, :, used][rows, last], 0)
        for k in DDEV.names:
            ddev[k][:, a] = fd[k[:-2]] / c["dev"][k[:-2]] if k.endswith("_r") else fd[k]
        dG[:, a] = fp["G"]
    return {"dseg": dseg, "dlev": dlev, "ddev": ddev, "dG": dG}


def take(c: dict, idx) -> dict:
    return {k: v[idx] for k, v in c.items()}


def program(t, V, oc, G, relative) -> np.ndarray:
    """The steps (devices x steps) for the kernel: those at t = 0 are steady states, as many as one
    wants (a J-V curve), then come the times. A step is a jump where the light, the circuit or the
    voltage's slope in time is not the step's before: nothing is extrapolated into it."""
    s = np.zeros(t.shape, STEP)
    s["t"], s["V"], s["G"] = t, np.where(oc, 0.0, V), G
    dt, steady = np.diff(t, axis=1), t[:, 1:] == 0
    if np.any(t[:, 0] != 0) or np.any((dt <= 0) & ~steady):
        raise ValueError("not in the prototype: steps that do not start at 0 and rise")
    jump = np.zeros(t.shape, bool)
    jump[:, 1:] = t[:, :-1] == 0  # the first time after the steady state
    slope = np.diff(s["V"], axis=1) / np.where(steady, 1, dt)
    size = np.abs(np.where(steady, 0, slope)).max(1, keepdims=True)
    jump[:, 2:] |= np.abs(np.diff(slope, axis=1)) > 1e-6 * size
    # between steady states in the voltage: not where it is unknown or one of the last three
    known = np.ones(t.shape, bool)
    for back in (1, 2, 3):
        known[:, back:] &= s["V"][:, back:] != s["V"][:, :-back]
    jump[:, 1:] = np.where(steady, oc[:, 1:] | ~known[:, 1:], jump[:, 1:])
    for v in (oc, G, relative):
        jump[:, 1:] |= v[:, 1:] != v[:, :-1]
    s["flags"] = OC * oc + RELATIVE * relative + JUMP * jump
    return s


def solve(c: dict, steps, gpu: Gpu, again=True, **options):
    """`(V_ext, J_ext, Newton steps, info)`, devices x steps: in FP32 (`one_pass`), and with `again`
    the devices with a step not converged, or whose current differs along the device, once more in
    FP64. `info`: the time, and with derivatives `dV` and `dJ`, devices x steps x parameters."""
    V, J, its, info = one_pass(c, steps, gpu, **options)
    left = np.flatnonzero((its == 0).any(1))
    info["again"] = len(left)
    if again and len(left):
        V[left], J[left], its[left], more = one_pass(
            take(c, left), steps[left], gpu, **{**options, "real": "double", "iters": 2}
        )
        info["seconds"] += more["seconds"]
        for k in info.keys() & {"dV", "dJ"}:
            info[k][left] = more[k]
    return V, J, its, info


def _moves(c: dict) -> dict:
    """What each parameter moves in any device, a bit per parameter, for the compilation."""
    if "ddev" not in c:
        return {"NPAR": 0}

    def bits(array, *fields):
        hit = np.zeros(array.shape[:2], bool)
        for k in fields:
            hit |= array[k].reshape(*array.shape[:2], -1).any(2)
        return sum(1 << int(a) for a in np.flatnonzero(hit.any(0)))

    seg, lev, dev = c["dseg"], c["dlev"], c["ddev"]
    p = {"P_BAND": bits(seg, "on", "op"), "P_EPS": bits(seg, "eps_r"),
         "P_KD": bits(seg, "kd", "ni2"), "P_DOP": bits(seg, "dop"),
         "P_RATE": bits(lev, "cn", "cp", "cn0", "cp0"), "P_NT": bits(lev, "nt"),
         "P_VOL": bits(dev, "vol_r"),
         "P_GEN": sum(1 << int(a) for a in np.flatnonzero(c["dG"].any((0, 2))))}  # fmt: skip
    p["P_FLUX"] = p["P_BAND"] | bits(seg, "mun_r", "mup_r")
    return {"NPAR": seg.shape[1], "NGEN": bin(p["P_GEN"]).count("1"),
            **{k: f"{v}u" for k, v in p.items()}}  # fmt: skip


def one_pass(c: dict, steps, gpu: Gpu, lanes=None, iters=None, maxit=100, block=128, real="float",
             pack=False, stop="((size) < 1e-4)", spread=1e-4, poisson_tol="1e-2",
             regs=0, near=3e-4, wait=1):  # fmt: skip
    """`solve` in one precision: a step not converged, and each one after it, has 0 Newton steps.
    With the derivatives (`compact`'s `tangents`): below the step size `near` the next Newton step
    takes them along, for a warp's lanes together: when 1 in `wait` of them is ready."""
    (n, count), P, NLEV = steps.shape, c["h"].shape[1], c["lev"].shape[2]
    pack, moves = pack and real == "float", _moves(c)
    m = moves["NPAR"]
    # The registers do not hold the tangents: what spills of 128 threads (192 without the traps'
    # memory) is what the L1 cache holds
    steady = not steps["t"].any()
    lanes, iters = lanes or ((192 if steady else 128) if m else 256), iters or (4 if m else 8)
    cubin = compile_cubin([
        f"-arch={gpu.arch}", "-use_fast_math", f"-DNP={P - 2}", f"-DNSEG={c['seg'].shape[1]}",
        f"-DNLEV={NLEV}", f"-DREAL={real}", f"-DPOISSON_TOL={poisson_tol}", f"-DPACK={int(pack)}",
        f"-DSPREAD={spread}", f"-DSTEADY={int(steady)}", f"-DNEAR={near}", f"-DWAIT={wait}",
        *(f"-D{k}={v}" for k, v in moves.items()), *([f"-maxrregcount={regs}"] if regs else []),
        f"-DSTOP(size,s1,s2,it)=({stop} || {_ROUND_OFF})"], "transient.cu")  # fmt: skip
    mod, fn = C.c_void_p(), C.c_void_p()
    gpu("cuModuleLoadData", C.byref(mod), cubin)
    gpu("cuModuleGetFunction", C.byref(fn), mod, b"transients")
    size = 4 if real == "float" else 8
    three = 8 if pack else 3 * size
    point = 32 * (24 + 3 * size + 8 + 5 * three + NLEV * size
                  + (m > 0) * size * (9 * m + NLEV * (2 + m)))  # fmt: skip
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
        if m:
            gen = c["dG"].any((0, 2))
            p.update({k: gpu.put(c[k]) for k in ("ddev", "dseg", "dlev")})
            p.update(dG=gpu.put(c["dG"][:, gen] if gen.any() else np.zeros(1, "f4")),
                     dlane=gpu.alloc(lanes * 2 * m * 8),
                     dV=gpu.put(np.zeros((n, count, m), "f4")),
                     dJ=gpu.put(np.zeros((n, count, m), "f4")))  # fmt: skip
        args = Args(**{k: v.value for k, v in p.items()}, ndev=n, iters=iters, maxit=maxit)
        info = drain(gpu, fn, args, p["steps"], lanes, block, iters,
                     (1 + (m > 0)) * maxit * count * (n // lanes + 2))  # fmt: skip
        out = (gpu.get(p["V"], (n, count), "f8"), gpu.get(p["J"], (n, count), "f4"),
               gpu.get(p["its"], (n, count), "u1"))  # fmt: skip
        if m:
            info["dV"], info["dJ"] = (gpu.get(p[k], (n, count, m), "f4") for k in ("dV", "dJ"))
    finally:
        for v in p.values():
            gpu("cuMemFree", v)
        gpu("cuModuleUnload", mod)
    return *out, info
