"""Transients of `jaxdd.batch.prepare`'s devices by the CUDA kernel `transient.cu` (prototype):
devices without mobile ions through `simss_input.TVG`'s steps, as `jaxdd.solve_transient` takes
them, at a given voltage, with a series resistance and at the open circuit."""

from __future__ import annotations

import ctypes as C
from typing import NamedTuple

import numpy as np
from kernel import _ROUND_OFF, KNOWN, MU0, N0, Gpu, Q, drain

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


class Layout(NamedTuple):
    """What the devices of one structure share: the last point of each run of equal material, the
    trap levels that hold traps, and what each parameter moves (`_moves`)."""

    last: np.ndarray
    used: np.ndarray
    moves: dict


def _fields(b: dict, xp=np) -> tuple[dict, dict, dict, dict]:
    """`prepare`'s batch in the kernel's units, FP64: by point (devices x points), by level
    (devices x points x levels), by device, by interval and point. `xp`: NumPy or `jax.numpy`."""

    def g(*keys):
        v = b
        for k in keys:
            v = v[k]
        return xp.asarray(v, dtype=float)

    n, P = g("x").shape
    vt = g("Vt")
    Vt, L = vt[:, None], g("L")[:, None]

    def ends(v):  # an interior point's array on every point
        return xp.pad(v, ((0, 0), (1, 1), *[(0, 0)] * (v.ndim - 2)), mode="edge")

    seg = {"on": g("offset_n") / Vt - np.log(N0), "op": g("offset_p") / Vt + np.log(N0),
           "mun": g("mu_n") / MU0, "mup": g("mu_p") / MU0,
           "eps": 2 * g("eps") * Vt / (Q * N0 * L**2), "kd": g("rec", "kd") * N0,
           "ni2": g("rec", "ni2") / N0**2,
           "dop": ends(g("s", "dop") + g("s", "a_fix") - g("s", "c_fix")) / N0}  # fmt: skip
    Nt = g("s", "Nt")
    several = Nt.shape[2] if Nt.ndim == 3 else 1

    def levels(v):  # points x levels, whatever the leaf carries
        v = xp.asarray(v, dtype=float)
        v = v if v.ndim == 3 else v[..., None]
        return ends(xp.broadcast_to(v, (n, P - 2, several)))

    Cn, Cp = levels(b["s"]["Cn"]), levels(b["s"]["Cp"])
    lev = {"cn": Cn * N0, "cp": Cp * N0, "cn0": Cn * levels(b["s"]["nt0"]),
           "cp0": Cp * levels(b["s"]["pt0"]), "nt": levels(Nt) / N0,
           "charged": xp.zeros((n, P, several))}  # fmt: skip
    if "tq" in b["s"]:
        lev["charged"] = xp.where(levels(b["s"]["tq"]) > 0,
                                  xp.where(levels(b["s"]["tcwe"]) > 0, 1.0, -1.0), 0.0)  # fmt: skip
    ln_n = xp.log(g("N_c")[:, 0]) + g("E_c")[:, 0] / vt  # `solver._initial`, as in kernel.py
    ref_n = ln_n - g("offset_n")[:, 0] / vt
    ref_p = 2 * xp.log(g("ni")[:, 0]) - ln_n + g("offset_p")[:, 0] / vt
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
    derivatives (`jax.jvp` of what makes the batch; a leaf it lacks does not move). In NumPy, for
    any devices; `in_jax` is the fast way for many of one structure."""
    return _compact(b, tangents)[0]


def layout(b: dict, tangents: list[dict] = ()) -> Layout:
    """The layout for `in_jax`, from some devices of the structure (`compact`'s arguments), whose
    runs of equal material must be the same."""
    c, last, used = _compact(b, tangents)
    if np.any(last != last[0]):
        raise ValueError("devices of several structures: their layers end at different points")
    return Layout(last[0], used, _moves(c))


def _compact(b: dict, tangents) -> tuple[dict, np.ndarray, np.ndarray]:
    if extra := set(b["s"]) - KNOWN - {"tq", "tcwe"}:
        raise ValueError(f"not in the prototype: {sorted(extra)}")
    totals = (b["ion"]["a_totals"], b["ion"]["c_totals"], b["free"])
    if any(np.any(np.asarray(v, dtype=float) > 0) for v in totals):
        raise ValueError("not in the prototype: mobile ions, free ends")
    fseg, flev, fdev, points = _fields(b)
    n, P = fseg["on"].shape
    used = (flev["nt"] > 0).any((0, 1))  # a level no device has takes no time
    every = [v.astype(SEG[k]) for k, v in fseg.items()]
    every += [v[:, :, k].astype("f4") for v in flev.values() for k in np.flatnonzero(used)]
    new = np.any([v[:, 1:] != v[:, :-1] for v in every], axis=0)  # a run ends before each change
    last = np.full((n, new.sum(1).max() + 1), P - 1)  # each run's last point
    for d in range(n):
        ends = np.flatnonzero(new[d])
        last[d, : len(ends)] = ends
    rows = np.arange(n)[:, None]
    seg = {k: v[rows, last] for k, v in fseg.items()}
    lev = {k: v[rows, last][:, :, used] for k, v in flev.items()}
    c = _packed(seg, lev, fdev, points, last)
    if len(tangents):
        c.update(_tangents(b, tangents, used, last, c))
    return c, last, used


def _packed(seg: dict, lev: dict, dev: dict, points: dict, last) -> dict:
    """`_fields`' values at each run's last point as the kernel's records."""
    n, runs = seg["on"].shape
    c = {"seg": np.zeros((n, runs), SEG), "lev": np.zeros(lev["nt"].shape, LEVEL),
         "dev": np.zeros(n, DEV), "h": np.asarray(points["h"], "f4"),
         "G": np.asarray(points["G"], "f4")}  # fmt: skip
    for name, values in (("seg", seg), ("lev", lev), ("dev", dev)):
        for k, v in values.items():
            c[name][k] = v
    c["seg"]["end"] = last
    c["lev"][~(lev["nt"] > 0)] = np.zeros((), LEVEL)
    return c


def _packed_tangents(seg: dict, lev: dict, dev: dict, dG, gen, c: dict) -> dict:
    """The derivatives of `_packed`'s values, devices x parameters x ..., as the kernel's records.
    `dG`: the generation's, in the parameters alone that `gen` marks, those that move it."""
    (n, m), runs = dev["v0"].shape, c["seg"].shape[1]
    out = {"dseg": np.zeros((n, m, runs), DSEG), "ddev": np.zeros((n, m), DDEV),
           "dlev": np.zeros((n, m, *c["lev"].shape[1:]), DLEVEL),
           "dG": np.ascontiguousarray(dG, "f4"), "gen": np.repeat(gen[None], n, 0)}  # fmt: skip
    for name, values in (("seg", seg), ("dev", dev)):
        for k in out[f"d{name}"].dtype.names:  # `_r`: relative to the field itself
            v, own = (a[k.removesuffix("_r")] for a in (values, c[name]))
            out[f"d{name}"][k] = v / own[:, None] if k.endswith("_r") else v
    for k in DLEVEL.names:
        out["dlev"][k] = np.where(c["lev"]["nt"][:, None] > 0, lev[k], 0)
    return out


def _tangents(b: dict, tangents: list[dict], used, last, c: dict) -> dict:
    """The derivatives of `compact`'s arrays by a central difference of `_fields` in FP64 (to about
    1e-10)."""

    def moved(b, d, h):
        return {k: moved(v, d[k], h) if isinstance(v, dict) and k in d
                else np.asarray(v, dtype=float) + h * np.asarray(d[k], dtype=float) if k in d
                else v for k, v in b.items()}  # fmt: skip

    rows, h, all_of = np.arange(len(last))[:, None], 1e-5, []
    for d in tangents:
        up, down = _fields(moved(b, d, h)), _fields(moved(b, d, -h))
        seg, lev, dev, points = ({k: (u[k] - v[k]) / (2 * h) for k in u}
                                 for u, v in zip(up, down, strict=True))  # fmt: skip
        if np.any(points["h"]) or np.any(lev["charged"]) or np.any(dev["dv"]):
            raise ValueError("not in the prototype: a derivative that moves the grid's intervals, "
                             "the temperature or a trap's kind")  # fmt: skip
        for k, v in seg.items():
            which = (np.arange(v.shape[1]) > last[:, :, None]).sum(1)  # each point's run
            if np.any(np.abs(v - v[rows, last][rows, which]) > 1e-6 * np.abs(v).max()):
                raise ValueError(f"not in the prototype: {k} changing unevenly in a layer")
        all_of.append(({k: v[rows, last] for k, v in seg.items()},
                       {k: v[rows, last][:, :, used] for k, v in lev.items()},
                       dev, {"G": points["G"]}))  # fmt: skip
    seg, lev, dev, points = ({k: np.stack([a[i][k] for a in all_of], 1) for k in all_of[0][i]}
                             for i in range(4))  # fmt: skip
    gen = points["G"].any((0, 2))
    return _packed_tangents(seg, lev, dev, points["G"][:, gen], gen, c)


def in_jax(b: dict, shape: Layout) -> tuple[dict, dict, dict, dict]:
    """`compact`'s numbers for a batch of `shape`'s structure in JAX, to be compiled and
    differentiated (`jax.jvp`); `from_jax` makes the kernel's arrays of them."""
    import jax.numpy as jnp

    seg, lev, dev, points = _fields(b, jnp)
    used = np.flatnonzero(shape.used)
    return ({k: v[:, shape.last] for k, v in seg.items()},
            {k: v[:, shape.last][:, :, used] for k, v in lev.items()}, dev, points)  # fmt: skip


def from_jax(values, shape: Layout, derivatives=None) -> dict:
    """The kernel's arrays from `in_jax`'s values and, with the parameters as the second axis of
    each leaf, their derivatives. A parameter that moves what the kernel cannot differentiate is
    refused by `layout`, which has to be given the tangents."""

    def host(tree):
        return {k: np.asarray(v) for k, v in tree.items()}

    c = _packed(*(host(v) for v in values), shape.last)
    if derivatives is not None:
        m = shape.moves["NPAR"]
        gen = np.array([shape.moves["P_GEN"] >> a & 1 for a in range(m)], bool)
        dG = np.asarray(derivatives[3]["G"][:, np.flatnonzero(gen)])
        c.update(_packed_tangents(*(host(v) for v in derivatives[:3]), dG, gen, c))
    return c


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


def solve(c: dict, steps, gpu: Gpu, again=True, count=None, **options):
    """`(V_ext, J_ext, Newton steps, info)`, devices x steps: in FP32 (`one_pass`), and with `again`
    the devices with a step not converged, or whose current differs along the device, once more in
    FP64. `info`: the time, and with derivatives `dV` and `dJ`, devices x steps x parameters.
    `count`: the steps of each device, where they differ; `steps` and the results are then in one
    axis, one device after the other."""
    V, J, its, info = one_pass(c, steps, gpu, count=count, **options)
    if count is None:
        left = rows = np.flatnonzero((its == 0).any(1))
        some = None
    else:
        device = np.repeat(np.arange(len(count)), count)
        left = np.unique(device[its == 0])
        rows, some = np.flatnonzero(np.isin(device, left)), np.asarray(count)[left]
    info["again"] = len(left)
    if again and len(left):
        V[rows], J[rows], its[rows], more = one_pass(
            take(c, left), steps[rows], gpu, count=some,
            **{**options, "real": "double", "iters": 2}
        )  # fmt: skip
        info["seconds"] += more["seconds"]
        for k in info.keys() & {"dV", "dJ"}:
            info[k][rows] = more[k]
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

    seg, lev, dev, gen = c["dseg"], c["dlev"], c["ddev"], c["gen"].any(0)
    p = {"P_BAND": bits(seg, "on", "op"), "P_EPS": bits(seg, "eps_r"),
         "P_KD": bits(seg, "kd", "ni2"), "P_DOP": bits(seg, "dop"),
         "P_RATE": bits(lev, "cn", "cp", "cn0", "cp0"), "P_NT": bits(lev, "nt"),
         "P_VOL": bits(dev, "vol_r"),
         "P_GEN": sum(1 << int(a) for a in np.flatnonzero(gen))}  # fmt: skip
    p["P_FLUX"] = p["P_BAND"] | bits(seg, "mun_r", "mup_r")
    return {"NPAR": seg.shape[1], **p}


def one_pass(c: dict, steps, gpu: Gpu, lanes=None, iters=None, maxit=100, block=128, real="float",
             pack=False, stop="((size) < 1e-4)", spread=1e-4, poisson_tol="1e-2",
             regs=0, near=3e-4, wait=1, count=None, moves=None):  # fmt: skip
    """`solve` in one precision: a step not converged, and each one after it, has 0 Newton steps.
    With the derivatives (`compact`'s `tangents`): below the step size `near` the next Newton step
    takes them along, for a warp's lanes together: when 1 in `wait` of them is ready. `moves`:
    those of a `Layout`, so that all batches of the structure share one compilation."""
    n, P, NLEV, shape = len(c["dev"]), c["h"].shape[1], c["lev"].shape[2], steps.shape
    pack, own = pack and real == "float", _moves(c)
    m = own["NPAR"]
    if m:
        own |= {k: own[k] | v for k, v in (moves or {}).items() if k not in ("NPAR", "P_GEN")}
        own["NGEN"] = c["dG"].shape[1]
    count = np.full(n, shape[1]) if count is None else np.asarray(count)
    steps, first = steps.ravel(), np.cumsum(count) - count
    if count.sum() != len(steps):
        raise ValueError(f"{len(steps)} steps for devices that take {count.sum()}")
    # The registers do not hold the tangents: what spills of 128 threads (192 without the traps'
    # memory) is what the L1 cache holds
    steady = not steps["t"].any()
    lanes, iters = lanes or ((192 if steady else 128) if m else 256), iters or (4 if m else 8)
    fn = gpu.function("transients", (
        f"-arch={gpu.arch}", "-use_fast_math", f"-DNP={P - 2}", f"-DNSEG={c['seg'].shape[1]}",
        f"-DNLEV={NLEV}", f"-DREAL={real}", f"-DPOISSON_TOL={poisson_tol}", f"-DPACK={int(pack)}",
        f"-DSPREAD={spread}", f"-DSTEADY={int(steady)}", f"-DNEAR={near}", f"-DWAIT={wait}",
        *(f"-D{k}={v}" + "u" * k.startswith("P_") for k, v in own.items()),
        *([f"-maxrregcount={regs}"] if regs else []),
        f"-DSTOP(size,s1,s2,it)=({stop} || {_ROUND_OFF})"), "transient.cu")  # fmt: skip
    size = 4 if real == "float" else 8
    three = 8 if pack else 3 * size
    point = 32 * (24 + 3 * size + 8 + 5 * three + NLEV * size
                  + (m > 0) * size * (9 * m + NLEV * (2 + m)))  # fmt: skip
    lanes = min(lanes * gpu.sms, -(-n // block) * block)
    lane = np.zeros(lanes, [("d", "f8", 6), ("f", f"f{size}", 6), ("i", "i4", 6)])
    lane["i"][:, 0] = -1
    dev = c["dev"].copy()
    dev["first"], dev["count"] = first, count
    p = {}
    try:
        p.update({k: gpu.put(c[k]) for k in ("seg", "h", "G")})
        p["lev"] = gpu.put(c["lev"] if NLEV else np.zeros(1, LEVEL))
        p.update(dev=gpu.put(dev), step=gpu.put(steps), lanes=gpu.put(lane),
                 pts=gpu.alloc(lanes // 32 * (P - 1) * point), V=gpu.put(np.zeros(len(steps))),
                 J=gpu.put(np.zeros(len(steps), "f4")), its=gpu.put(np.zeros(len(steps), "u1")),
                 queue=gpu.put(np.zeros(1, "u4")), steps=gpu.put(np.zeros(2, "u4")))  # fmt: skip
        if m:
            p.update({k: gpu.put(c[k]) for k in ("ddev", "dseg", "dlev")})
            p.update(dG=gpu.put(c["dG"] if c["dG"].size else np.zeros(1, "f4")),
                     dlane=gpu.alloc(lanes * 2 * m * 8),
                     dV=gpu.put(np.zeros((len(steps), m), "f4")),
                     dJ=gpu.put(np.zeros((len(steps), m), "f4")))  # fmt: skip
        args = Args(**{k: v.value for k, v in p.items()}, ndev=n, iters=iters, maxit=maxit)
        info = drain(gpu, fn, args, p["steps"], lanes, block, iters,
                     (1 + (m > 0)) * maxit * int(count.max()) * (n // lanes + 2))  # fmt: skip
        out = (gpu.get(p["V"], shape, "f8"), gpu.get(p["J"], shape, "f4"),
               gpu.get(p["its"], shape, "u1"))  # fmt: skip
        if m:
            info["dV"], info["dJ"] = (gpu.get(p[k], (*shape, m), "f4") for k in ("dV", "dJ"))
    finally:
        for v in p.values():
            gpu("cuMemFree", v)
    return *out, info
