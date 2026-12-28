"""Transients of `jaxdd.batch.prepare`'s devices by the CUDA kernel `transient.cu` (prototype):
devices with or without mobile ions through `simss_input.TVG`'s steps, as `jaxdd.solve_transient`
takes them, at a given voltage, with a series resistance and at the open circuit."""

from __future__ import annotations

import ctypes as C
import time
from typing import NamedTuple

import numpy as np
from kernel import _ROUND_OFF, KNOWN, MU0, N0, Cards, Gpu, Q, drain, together

SEG = np.dtype([("on", "f8"), ("op", "f8")]
               + [(k, "f4") for k in ("mun", "mup", "eps", "kd", "ni2", "dop")]
               + [("end", "i4"), ("ion", "i4")])  # fmt: skip
SEG_IONS = np.dtype([*((k, SEG[k]) for k in SEG.names), ("mu0", "f4"), ("mu1", "f4"),
                     ("ks0", "f4"), ("ks1", "f4")])  # fmt: skip
#: `Seg` with ions, and with another statistics than Boltzmann's (`STAT` in the kernel)
STATISTICS = ("boltzmann", "blakemore", "fermi-dirac")
#: The rates that follow the field, and Auger's (`More` in the kernel), `x_` before the names among
#: `_fields`' values by point; what of them a parameter moves
MORE = np.dtype([*((k, "f4") for k in ("gn", "gp", "an", "ap", "kln", "klp", "before", "P0",
                                       "lb", "cb", "cE", "on")),
                 ("tab", "i4"), ("pad", "i4")])  # fmt: skip
DMORE = np.dtype([(k, "f4") for k in ("gn", "gp", "an", "ap", "kln", "klp", "P0", "lb", "cb",
                                      "cE")])  # fmt: skip
FIELD_KEYS = {"fn_m", "fn_p", "fp_m", "fp_p", "kln", "klp", "klb", "an", "ap", *(
    f"br_{k}" for k in ("on", "P0", "kind", "lpre", "cE", "bq", "cF", "lkf"))}  # fmt: skip
FREE_KEYS = {"fs_n", "fs_p", "fs_k", "fs_ni", "gauge", "gauge_on", "gauge_col", "free"}
#: A region of mobile ions of one species (`Reg` in the kernel)
REGION = np.dtype([("lc", "f8")] + [(k, "f4") for k in ("cref", "tot", "wl", "wr", "rate")]
                  + [(k, "i4") for k in ("first", "last", "contact")])  # fmt: skip
#: The start's first pseudo-time steps are as long as the ions take across their region, over REST.
REST = 1.0
#: A trap level at an interface, with the densities of both its points (`ILevel` in the kernel)
ILEVEL = np.dtype([("cn", "f4"), ("cp", "f4"), ("e", "f4", 2), ("c", "f4", 2), ("nt", "f4"),
                   ("charged", "f4")])  # fmt: skip
LEVEL = np.dtype([(k, "f4") for k in ("cn", "cp", "cn0", "cp0", "nt", "charged")])
DEV = np.dtype([(k, "f8") for k in ("v0", "vL", "dv", "lnL", "lpL", "lnR", "lpR", "wl", "wr", "gp",
                                    "R", "Gsh")]
               + [(k, "f4") for k in ("vol", "jn", "floor", "jscale")]
               + [("S", "f4", 4), ("both", "f4"), ("gauge", "f4"), ("per", "f4"), ("pad", "f4")]
               + [("first", "i4"), ("count", "i4")])  # fmt: skip
#: The derivatives in one parameter; `_r`: relative to the field itself
DSEG = np.dtype([(k, "f4") for k in ("on", "op", "mun_r", "mup_r", "eps_r", "kd", "ni2", "dop")])
DSEG_IONS = np.dtype([(k, "f4") for k in (*DSEG.names, "mu0_r", "mu1_r", "ks0_r", "ks1_r")])
DLEVEL = np.dtype([(k, "f4") for k in ("cn", "cp", "cn0", "cp0", "nt")])
DREG = np.dtype([(k, "f4") for k in ("cref_r", "tot_r", "wl", "wr")])
DDEV = np.dtype([(k, "f4") for k in ("v0", "vL", "dv", "lnL", "lpL", "lnR", "lpR", "R", "Gsh",
                                     "vol_r", "jn_r")] + [("S_r", "f4", 4)])  # fmt: skip
DILEVEL = np.dtype([(k, ILEVEL[k]) for k in ("cn", "cp", "e", "c", "nt")])
STEP = np.dtype([("t", "f8"), ("V", "f8"), ("G", "f4"), ("flags", "i4")])
#: ... with a factor for a second generation profile
STEP2 = np.dtype([*((k, STEP[k]) for k in STEP.names), ("G2", "f4"), ("none", "f4")])
OC, RELATIVE, JUMP, FROZEN = 1, 2, 4, 8
#: What `one_pass` gives with `emission`
EMISSION = ("emission", "implied_voc", "demission", "dimplied_voc")


class Args(C.Structure):
    _fields_ = [(k, C.c_uint64) for k in ("pts", "lanes", "dev", "seg", "lev", "h", "G", "step",
                                          "V", "J", "its", "queue", "steps", "reg", "dreg", "ilev",
                                          "ipt", "dilev", "more", "dmore", "tab", "ddev", "dseg",
                                          "dlev", "dG", "dh", "dlane", "dV", "dJ", "state", "E",
                                          "dE", "recycle", "start", "last")] + [
        (k, C.c_int) for k in ("ndev", "iters", "maxit", "own")]  # fmt: skip


class SpectrumArgs(C.Structure):
    _fields_ = [(k, C.c_uint64) for k in ("state", "its", "device", "laps", "dev", "seg", "lev",
                                          "h", "G", "step", "reg", "ilev", "more", "tab", "Y")] + [
        ("dt", C.c_double), ("start", C.c_uint32), ("count", C.c_uint32), ("nf", C.c_int),
        ("pad", C.c_int)]  # fmt: skip


class Layout(NamedTuple):
    """What the devices of one structure share: the last point of each run of equal material, the
    trap levels that hold traps, and what each parameter moves (`_moves`)."""

    last: np.ndarray
    used: np.ndarray
    moves: dict
    ions: tuple = ()  # `_regions` at each run's last point, the regions, their ends
    edges: np.ndarray = np.zeros(0, int)  # `_interfaces`
    stat: int = 0  # `_statistics`
    free: int = 0  # `_free`


def _fields(b: dict, xp=np, regions=(), edges=None, free=0) -> tuple[dict, dict, dict, dict]:
    """`prepare`'s batch in the kernel's units, FP64: by point (devices x points), by level
    (devices x points x levels), by device, by interval and point. `xp`: NumPy or `jax.numpy`.
    `edges`: `_interfaces`, devices x interfaces; `free`: `_free`."""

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
    if "stat" in b["s"]:  # another statistics (`_excess`)
        ((kind, inverse),) = b["s"]["stat"].items()
        seg["lnc"] = -xp.log(xp.asarray(inverse, dtype=float) * N0)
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
    if FIELD_KEYS & set(b["s"]):
        seg |= _more_fields(b, xp, ends)
    ln_n = xp.log(g("N_c")[:, 0]) + g("E_c")[:, 0] / vt  # `solver._initial`, as in kernel.py
    ref_n = ln_n - g("offset_n")[:, 0] / vt
    ref_p = 2 * xp.log(g("ni")[:, 0]) - ln_n + g("offset_p")[:, 0] / vt
    dev = {"v0": g("V0") / vt, "vL": g("VL") / vt, "dv": 0.5 * g("left_elec") / vt,
           "lnL": g("ln_n_left") - np.log(N0), "lpL": g("ln_p_left") - np.log(N0),
           "lnR": g("ln_n_right") - np.log(N0), "lpR": g("ln_p_right") - np.log(N0),
           "wl": g("W_L") / vt - ref_n, "wr": g("W_R") / vt - ref_n, "gp": ref_n + ref_p,
           "R": g("R_series"), "Gsh": g("G_shunt"), "vol": 0.5 * L[:, 0] ** 2 / (vt * MU0),
           "jn": -g("left_elec") * Q * MU0 * vt * N0 / L[:, 0],
           "floor": g("s", "n_floor")[:, 0] / N0, "per": 1 / g("h")[:, : P - 1].sum(1),
           "jscale": g("J_scale") * L[:, 0] / (Q * MU0 * vt * N0)}  # fmt: skip
    if "lnc" in seg:  # f and g are the quasi-Fermi logarithms
        for end, i in (("L", 0), ("R", -1)):
            for carrier in "np":
                k = f"l{carrier}{end}"
                dev[k] = dev[k] + _excess(dev[k] - seg["lnc"][:, i], kind, xp)
    dev["S"], dev["both"] = -xp.ones((n, 4)), xp.zeros(n)
    if "ct" in b["s"]:  # finite surface recombination
        S = g("s", "ct", "S")
        dev["S"] = xp.where(S >= 0, S * L / (Vt * MU0), -1.0)
        dev["both"] = xp.where(g("s", "ct", "both") > 0, 1.0, 0.0)
    if free:
        dev |= _free_fields(b, dev, xp, free)
    if edges is not None and edges.shape[1]:
        dev |= _interface_fields(b, xp, edges)
    if len(regions):
        dev |= _region_fields(b, xp, regions, free)
        for place, kind in enumerate(sorted({kind for kind, _ in regions})):
            seg[f"mu{place}"] = g(("mu_a", "mu_c")[kind]) / MU0
            sites = "ac"[kind] + "_inv"  # 1/N_max
            seg[f"ks{place}"] = g("ion", sites) * N0 if sites in b["ion"] else xp.zeros((n, P))
    G = [g("G")]
    if "G2" in b["s"]:  # a second profile, after the first
        none = xp.zeros((n, 1))
        G.append(xp.concatenate([none, g("s", "G2"), none], 1))
    return seg, lev, dev, {"h": g("h"), "G": xp.concatenate(G, 1) / N0}


def _free(b: dict) -> int:
    """Which ends are free surfaces: 1 the left one, 2 the right one; all devices' alike."""
    on = np.asarray(b["free"], dtype=float) > 0
    if np.any(on != on[0]):
        raise ValueError("devices with a free end beside devices with a contact there: a call each")
    return int(on[0] @ (1, 2))


def _free_fields(b: dict, dev: dict, xp, free) -> dict:
    """A device with a free end: its surfaces' velocities, and the start's Fermi levels, the
    electrons' `wl` and the holes' `wr`, split as `_splitting` has it: the majority's at the one
    contact is the contact's, with none both are about the middle of the gap."""
    unit = xp.asarray(b["L"], dtype=float) / (xp.asarray(b["Vt"], dtype=float) * MU0)
    out, S = {}, []
    for end, place in enumerate((0, -1)):
        for k, carrier in enumerate("np"):
            v = xp.asarray(b["s"][f"fs_{carrier}"], dtype=float)[:, place] * unit
            S.append(v if free >> end & 1 else dev["S"][:, 2 * end + k])
    out["S"] = xp.stack(S, 1)
    split = _splitting(b, xp)
    if free < 3:
        side, v, level = ("R", "vL", dev["wr"]) if free == 1 else ("L", "v0", dev["wl"])
        electrons = dev["ln" + side] > dev["lp" + side]
        out |= {"v0": dev[v], "vL": dev[v], "wl": xp.where(electrons, level, level - split),
                "wr": xp.where(electrons, level + split, level)}  # fmt: skip
    else:
        middle = -0.5 * dev["gp"]
        out |= {"v0": 0 * dev["v0"], "vL": 0 * dev["v0"]}
        out |= {"wl": middle - 0.5 * split, "wr": middle + 0.5 * split}
        out["gauge"] = xp.asarray(b["s"]["gauge_col"], dtype=float)
    return out


def _splitting(b: dict, xp):
    """The splitting of the Fermi levels (V_T) at which each device, neutral everywhere, recombines
    what the light generates (jaxdd's own start between two free ends)."""
    import jax
    import jax.numpy as jnp

    from jaxdd.solver import _balanced_logs, _volumes

    def one(d):
        s, ni = d["s"], d["ni"][1:-1]
        lit = d["G"][1:-1] + s.get("G2", 0.0)
        n, p = _balanced_logs(s["dop"], ni, d["N_c"][1:-1], d["Vt"], lit, s, _volumes(s, d["L"]))
        return n[0] + p[0] - 2 * jnp.log(ni[0])

    keys = ("s", "ni", "N_c", "Vt", "G", "L")
    return xp.asarray(jax.vmap(one)({k: b[k] for k in keys}))


def _excess(ln_u, kind: str, xp):
    """`jaxdd.statistics.excess`, the excess potential at `ln(n/N_c)`, in NumPy or JAX."""
    from jaxdd.statistics import excess

    return xp.asarray(excess(ln_u, kind))


def _more_fields(b: dict, xp, ends) -> dict:
    """The rates that follow the field and Auger's by point, `x_` before the names of `MORE`."""
    s = {k: xp.asarray(b["s"][k], dtype=float) for k in FIELD_KEYS & set(b["s"])}
    h = xp.asarray(b["h"], dtype=float)
    vt = xp.asarray(b["Vt"], dtype=float)[:, None]
    n, P = h.shape
    zero = xp.zeros((n, P))
    out = {f"x_{k}": zero for k in MORE.names if k not in ("tab", "pad")} | {"x_kind": zero}
    if "fn_m" in s:  # on each point's interval after it
        for name, m, p in (("gn", "fn_m", "fn_p"), ("gp", "fp_m", "fp_p")):
            k = xp.concatenate([s[m][:, :1], s[p], s[p][:, -1:]], 1)
            out[f"x_{name}"] = k * xp.sqrt(h * vt)
    for name, k, unit in (("an", "an", N0**2), ("ap", "ap", N0**2), ("kln", "kln", N0),
                          ("klp", "klp", N0), ("before", "klb", 1.0)):  # fmt: skip
        if k in s:
            out[f"x_{name}"] = ends(s[k]) * unit
    if "br_on" in s:
        on = s["br_on"] > 0
        both = h[:, :-2] + h[:, 1:-1]
        for name, v in (("P0", s["br_P0"]), ("lb", s["br_lpre"] - s["br_lkf"] - np.log(N0)),
                        ("cb", s["br_bq"] * s["br_cF"] * both * vt), ("cE", s["br_cE"]),
                        ("on", 1.0), ("kind", s["br_kind"])):  # fmt: skip
            out[f"x_{name}"] = ends(xp.where(on, v, 0.0))
    return out


def _braun_tables(cE, kind) -> np.ndarray:
    """Braun's dissociation probability P, averaged over the pairs' distances, for each binding
    energy `cE` (in k_B T at the mean distance) and distribution `kind`: ln(P/(1 - P)) - t at
    t = -80, -79.75, ... 40, the logarithm of k_d/k_f less `cE`, with its derivatives in t and `cE`
    (tables x 481 x 4)."""
    from jaxdd.solver import _BRAUN_U, _BRAUN_W, _distributions

    t, ln_u = np.linspace(-80, 40, 481), np.log(_BRAUN_U)
    share = np.asarray(_distributions(_BRAUN_U)) * _BRAUN_W
    out = np.zeros((len(cE), len(t), 4), "f4")
    for d in range(2, 6):
        for lo in range(0, (rows := np.flatnonzero(kind == d)).size, 64):
            row = rows[lo : lo + 64]
            arg = t[:, None] - 3 * ln_u + cE[row, None, None] * (1 - 1 / _BRAUN_U)
            P = 1 / (1 + np.exp(-np.clip(arg, -700, 700)))
            slope, w = P * (1 / (1 + np.exp(np.clip(arg, -700, 700)))), share[d - 2]
            # the integral ends short of all pairs: those beyond its limits stay bound
            free = P @ w
            kept = 1 - free
            whole = free * kept
            out[row, :, 0] = np.log(free / kept) - t
            out[row, :, 1] = slope @ w / whole - 1
            out[row, :, 2] = slope @ (w * (1 - 1 / _BRAUN_U)) / whole
    return out


def _interface_fields(b: dict, xp, edges) -> dict:
    """The interfaces' levels (devices x interfaces x levels), `int_` before `ILEVEL`'s names."""
    ti = {k: xp.asarray(v, dtype=float) for k, v in b["s"]["ti"].items()
          if k != "stat"}  # fmt: skip
    levels = ti["Nt"].shape[2] if ti["Nt"].ndim == 3 else 1

    def at(k):
        v = ti[k] if ti[k].ndim == 3 else ti[k][..., None]
        v = xp.take_along_axis(v, xp.maximum(xp.asarray(edges), 0)[..., None], 1)
        return xp.broadcast_to(v, (*edges.shape, levels))

    Cn, Cp = at("Cn"), at("Cp")
    return {"int_cn": Cn * N0, "int_cp": Cp * N0,
            "int_e": xp.stack([Cn * at("nt0_lo"), Cn * at("nt0_hi")], -1),
            "int_c": xp.stack([Cp * at("pt0_lo"), Cp * at("pt0_hi")], -1),
            "int_nt": xp.where(xp.asarray(edges)[..., None] >= 0, at("Nt") * at("iw"), 0.0) / N0,
            "int_charged": xp.where(at("charge") > 0, xp.where(at("cwe") > 0, 1.0, -1.0), 0.0),
            }  # fmt: skip


def _interfaces(b: dict) -> np.ndarray:
    """The intervals (by their left point) of each device's interfaces with traps, -1 where it has
    fewer than another (devices x interfaces)."""
    n = len(np.asarray(b["x"]))
    if "ti" not in b["s"]:
        return np.zeros((n, 0), int)
    on = np.asarray(b["s"]["ti"]["Nt"], dtype=float).reshape(n, np.shape(b["x"])[1] - 1, -1)
    on = (on > 0).any(2)
    out = np.full((n, on.sum(1).max()), -1)
    for d in range(n):
        here = np.flatnonzero(on[d])
        out[d, : len(here)] = here
    return out


def _region_fields(b: dict, xp, regions, free=0) -> dict:
    """Each region's numbers (devices x regions), `reg_` before the names of `REGION`."""
    out = {f"reg_{k}": [] for k in ("lc", "cref", "tot", "wl", "wr", "rate")}
    h, L = xp.asarray(b["h"], dtype=float), xp.asarray(b["L"], dtype=float)
    for kind, k in regions:
        m = xp.asarray(b["ion"][f"{'ac'[kind]}_slots"], dtype=float)[:, k]
        tot = xp.asarray(b["ion"][f"{'ac'[kind]}_totals"], dtype=float)[:, k] / (L * N0)
        width = xp.sum(m[:, :-1] * m[:, 1:] * h[:, :-1], 1)
        here = tot > 0
        cref = xp.where(here, tot / xp.where(here, width, 1.0), 1e-30)
        # An end's point has a volume that reaches half an interval out of the region; at a
        # contact the region has half an interval more than its points' volumes
        inner = m[:, 1:-1]
        wl = xp.sum(inner * (1 - m[:, :-2]) * h[:, :-2], 1) - m[:, 0] * h[:, 0]
        wr = xp.sum(inner * (1 - m[:, 2:]) * h[:, 1:-1], 1) - m[:, -1] * h[:, -2]
        if free:  # the number is that of the points' volumes
            volume = 0.5 * (h[:, :-2] + h[:, 1:-1])
            ends = [0.5 * h[:, k] * (free >> e & 1) for e, k in enumerate((0, -2))]
            width = xp.sum(inner * volume, 1) + inner[:, 0] * ends[0] + inner[:, -1] * ends[1]
            cref, wl, wr = xp.where(here, tot / xp.where(here, width, 1.0), 1e-30), 0 * wl, 0 * wr
        for name, v in {"lc": xp.log(cref), "cref": cref, "tot": xp.where(here, tot, 1.0),
                        "wl": wl / 2, "wr": wr / 2,
                        "rate": REST / xp.where(here, width, 1.0) ** 2}.items():  # fmt: skip
            out[f"reg_{name}"].append(v)
    return {k: xp.stack(v, 1) for k, v in out.items()}


def compact(b: dict, tangents: list[dict] = ()) -> dict:
    """`prepare`'s batch as the kernel's arrays: the material and its trap levels by runs of equal
    points, the interval and the generation by point. `tangents`: for each parameter a batch of
    derivatives (`jax.jvp` of what makes the batch; a leaf it lacks does not move). In NumPy, for
    any devices; `in_jax` is the fast way for many of one structure."""
    return _compact(b, tangents)[0]


def layout(b: dict, tangents: list[dict] = ()) -> Layout:
    """The layout for `in_jax`, from some devices of the structure (`compact`'s arguments), whose
    runs of equal material must be the same."""
    c, last, used, ions, edges = _compact(b, tangents)
    if np.any(last != last[0]):
        raise ValueError("devices of several structures: their layers end at different points")
    if ions and any(np.any(v != v[0]) for v in (ions[0], ions[2])):
        raise ValueError("devices of several structures: their ions differ in their regions")
    if np.any(edges != edges[0]):
        raise ValueError("devices of several structures: their interfaces differ")
    return Layout(last[0], used, _moves(c), ions, edges[0], _statistics(b), _free(b))


def _compact(b: dict, tangents) -> tuple[dict, np.ndarray, np.ndarray, tuple, np.ndarray]:
    here = {"tq", "tcwe", "ti", "ct", "stat", "a_inv", "c_inv"}
    if extra := set(b["s"]) - KNOWN - {"G2"} - here - FIELD_KEYS - FREE_KEYS:
        raise ValueError(f"not in the prototype: {sorted(extra)}")
    free = _free(b)
    where, regions, ends = _regions(b)
    edges = _interfaces(b)
    fseg, flev, fdev, points = _fields(b, np, regions, edges, free)
    n, P = fseg["on"].shape
    if len(regions):
        fseg["ion"] = where
    used = (flev["nt"] > 0).any((0, 1))  # a level no device has takes no time
    every = [
        v.astype("f8" if k in ("on", "op", "lnc") else "f4")
        for k, v in fseg.items()
        if not k.startswith("x_")
    ]
    every += [v[:, :, k].astype("f4") for v in flev.values() for k in np.flatnonzero(used)]
    more = [v for k, v in fseg.items() if k.startswith("x_")]  # to the round-off of the spacing
    new = np.any(
        [v[:, 1:] != v[:, :-1] for v in every]
        + [np.abs(np.diff(v)) > 1e-9 * np.abs(v[:, 1:]) for v in more],
        axis=0,
    )  # a run ends before each change
    for column in edges.T:  # ... and at an interface with traps
        here = np.flatnonzero(column >= 0)
        new[here, column[here]] = True
    last = np.full((n, new.sum(1).max() + 1), P - 1)  # each run's last point
    for d in range(n):
        stop = np.flatnonzero(new[d])
        last[d, : len(stop)] = stop
    rows = np.arange(n)[:, None]
    seg = {k: v[rows, last] for k, v in fseg.items()}
    lev = {k: v[rows, last][:, :, used] for k, v in flev.items()}
    ions = (seg.pop("ion"), regions, ends) if len(regions) else ()
    c = _packed(seg, lev, fdev, points, last, ions, edges, _statistics(b), free)
    if len(tangents):
        c.update(_tangents(b, tangents, used, last, c, edges))
    return c, last, used, ions, edges


def _statistics(b: dict) -> int:
    """The carriers' statistics, by its place in `STATISTICS`."""
    return STATISTICS.index(next(iter(b["s"].get("stat", STATISTICS[:1]))))


def _regions(b: dict) -> tuple[np.ndarray, list, np.ndarray]:
    """Where the ions move: by point the kernel's bits (`IN`, `ON`, `REGION`), and the regions,
    each a species (0 anions, 1 cations) and its slot in `prepare`'s batch. A species that no
    device has takes no place."""
    free = _free(b)
    ion = {k: np.asarray(v, dtype=float) for k, v in b["ion"].items() if k != "free"}
    n, P = np.asarray(b["x"]).shape
    where, regions, place = np.zeros((n, P), "i4"), [], 0
    for kind, sp in enumerate("ac"):
        used = np.flatnonzero((ion[f"{sp}_totals"] > 0).any(0))
        for k in used:
            on = (ion[f"{sp}_slots"][:, k] > 0) & (ion[f"{sp}_totals"][:, k, None] > 0)
            flows = on[:, :-1] & on[:, 1:]
            flows[:, [0, -1]] = False  # not over a contact's interval
            bits = 1 | len(regions) << 2
            where[:, 1:-1] |= np.where(on[:, 1:-1], bits, 0) << 8 * place
            where[:, :-1] |= np.where(flows, 2, 0) << 8 * place
            regions.append((kind, k))
        place += len(used) > 0
    ends = np.zeros((n, len(regions), 3), "i4")  # each region's first and last point, contacts
    for r, (kind, k) in enumerate(regions):
        on = (ion[f"{'ac'[kind]}_slots"][:, k] > 0) & (ion[f"{'ac'[kind]}_totals"][:, k, None] > 0)
        inner = on[:, 1:-1]
        ends[:, r, 0] = 1 + inner.argmax(1)
        ends[:, r, 1] = P - 2 - inner[:, ::-1].argmax(1)
        ends[:, r, 2] = on[:, 0] + 2 * on[:, -1] if not free else 0
        ends[~on.any(1), r] = -1, -1, 0
    return where, regions, ends


def _packed(seg: dict, lev: dict, dev: dict, points: dict, last, ions=(), edges=None,
            stat=0, free=0) -> dict:  # fmt: skip
    """`_fields`' values at each run's last point as the kernel's records."""
    n, runs = seg["on"].shape
    of_seg = SEG_IONS if ions else SEG
    if stat:
        of_seg = np.dtype([*((k, of_seg[k]) for k in of_seg.names), ("lnc", "f8")])
    c = {"seg": np.zeros((n, runs), of_seg), "stat": np.repeat(stat, n), "free": np.repeat(free, n),
         "lev": np.zeros(lev["nt"].shape, LEVEL),
         "dev": np.zeros(n, DEV), "h": np.asarray(points["h"], "f4"),
         "G": np.asarray(points["G"], "f4")}  # fmt: skip
    of_regions, of_levels = ({k[4:]: v for k, v in dev.items() if k.startswith(start)}
                             for start in ("reg_", "int_"))  # fmt: skip
    dev = {k: v for k, v in dev.items() if not k.startswith(("reg_", "int_"))}
    more = {k[2:]: v for k, v in seg.items() if k.startswith("x_")}
    seg = {k: v for k, v in seg.items() if not k.startswith("x_")}
    if more:
        c["more"] = np.zeros((n, runs), MORE)
        kind = more.pop("kind")
        if more["on"].any():
            c["tab"], c["more"]["tab"] = _tables_of(more["on"], more["cE"], kind)
    if ions:
        c["seg"]["ion"], regions, ends = ions
        c["reg"] = np.zeros((n, len(regions)), REGION)
        c["kinds"] = np.repeat(sum({1 << kind for kind, _ in regions}), n)
        for j, k in enumerate(("first", "last", "contact")):
            c["reg"][k] = ends[..., j]
    if of_levels:
        c["ilev"] = np.zeros(of_levels["nt"].shape, ILEVEL)
        for k, column in enumerate(np.broadcast_to(edges, (n, np.shape(edges)[-1])).T):
            here = (column[:, None] == np.broadcast_to(last, (n, runs))) & (column[:, None] >= 0)
            c["seg"]["ion"] |= np.where(here, k + 1 << 16, 0)
    for name, values in (("seg", seg), ("lev", lev), ("dev", dev), ("reg", of_regions),
                         ("ilev", of_levels), ("more", more)):  # fmt: skip
        for k, v in values.items():
            c[name][k] = v
    c["seg"]["end"] = last
    c["lev"][~(lev["nt"] > 0)] = np.zeros((), LEVEL)
    if of_levels:
        c["ilev"][~(of_levels["nt"] > 0)] = np.zeros((), ILEVEL)
    return c


def _tables_of(on, cE, kind) -> tuple[np.ndarray, np.ndarray]:
    """Braun's tables of each device's layers (devices x layers x 481 x 4), and each run's among
    them."""
    n, runs = on.shape
    place, values = np.zeros((n, runs), "i4"), []
    for d in range(n):
        mine = []
        for r in np.flatnonzero(on[d] > 0):
            key = (cE[d, r], kind[d, r])
            if key not in mine:
                mine.append(key)
            place[d, r] = mine.index(key)
        values.append(mine)
    most = max(map(len, values))
    all_of = np.array([v + [(1.0, 1)] * (most - len(v)) for v in values]).reshape(-1, 2)
    alike, where = np.unique(all_of, axis=0, return_inverse=True)
    tables = _braun_tables(alike[:, 0], alike[:, 1].round().astype(int))
    return tables[where.ravel()].reshape(n, most, 481, 4), place


def _packed_tangents(seg: dict, lev: dict, dev: dict, points: dict, gen, span, c: dict) -> dict:
    """The derivatives of `_packed`'s values, devices x parameters x ..., as the kernel's records.
    The generation's and the intervals' (relative to them) in the parameters alone that `gen` and
    `span` mark, those that move them."""
    (n, m), runs = dev["v0"].shape, c["seg"].shape[1]
    of_seg = DSEG_IONS if "reg" in c else DSEG
    if c["stat"][0]:
        of_seg = [(k, "f4") for k in (*DSEG.names, "lnc", *of_seg.names[len(DSEG) :])]
    out = {"dseg": np.zeros((n, m, runs), of_seg),
           "ddev": np.zeros((n, m), DDEV),
           "dlev": np.zeros((n, m, *c["lev"].shape[1:]), DLEVEL),
           "dG": np.ascontiguousarray(points["G"][:, np.flatnonzero(gen)], "f4"),
           "dh": np.ascontiguousarray(points["h"][:, np.flatnonzero(span)] / c["h"][:, None], "f4"),
           "gen": np.repeat(gen[None], n, 0), "span": np.repeat(span[None], n, 0)}  # fmt: skip
    for name, values in (("seg", seg), ("dev", dev)):
        for k in out[f"d{name}"].dtype.names:  # `_r`: relative to the field itself
            v, own = (a[k.removesuffix("_r")] for a in (values, c[name]))
            if k.endswith("_r"):  # 0 where there is nothing to move
                v = np.divide(v, own[:, None], out=np.zeros(v.shape), where=own[:, None] != 0)
            out[f"d{name}"][k] = v
    if "more" in c:
        out["dmore"] = np.zeros((n, m, runs), DMORE)
        for k in DMORE.names:
            out["dmore"][k] = seg[f"x_{k}"]
    if "ilev" in c:
        on = c["ilev"]["nt"][:, None] > 0
        out["dilev"] = np.zeros((n, m, *c["ilev"].shape[1:]), DILEVEL)
        for k in DILEVEL.names:
            v = dev[f"int_{k}"]
            out["dilev"][k] = np.where(on.reshape(*on.shape, *[1] * (v.ndim - on.ndim)), v, 0)
    if "reg" in c:
        out["dreg"] = np.zeros((n, m, *c["reg"].shape[1:]), DREG)
        for k in DREG.names:
            v = dev[f"reg_{k.removesuffix('_r')}"]
            out["dreg"][k] = v / c["reg"][k[:-2]][:, None] if k.endswith("_r") else v
    for k in DLEVEL.names:
        out["dlev"][k] = np.where(c["lev"]["nt"][:, None] > 0, lev[k], 0)
    return out


def _tangents(b: dict, tangents: list[dict], used, last, c: dict, edges) -> dict:
    """The derivatives of `compact`'s arrays by a central difference of `_fields` in FP64 (to about
    1e-10)."""

    def moved(b, d, h):
        return {k: moved(v, d[k], h) if isinstance(v, dict) and k in d
                else np.asarray(v, dtype=float) + h * np.asarray(d[k], dtype=float) if k in d
                else v for k, v in b.items()}  # fmt: skip

    rows, h, all_of = np.arange(len(last))[:, None], 1e-5, []
    for d in tangents:
        up, down = (_fields(moved(b, d, s), np, _regions(b)[1], edges, _free(b))
                    for s in (h, -h))  # fmt: skip
        seg, lev, dev, points = ({k: (u[k] - v[k]) / (2 * h) for k in u}
                                 for u, v in zip(up, down, strict=True))  # fmt: skip
        if np.any(lev["charged"]):
            raise ValueError("a derivative that moves a trap's kind")
        for k, v in seg.items():
            which = (np.arange(v.shape[1]) > last[:, :, None]).sum(1)  # each point's run
            if np.any(np.abs(v - v[rows, last][rows, which]) > 1e-6 * np.abs(v).max()):
                raise ValueError(f"not in the prototype: {k} changing unevenly in a layer")
        all_of.append(({k: v[rows, last] for k, v in seg.items()},
                       {k: v[rows, last][:, :, used] for k, v in lev.items()},
                       dev, points))  # fmt: skip
    seg, lev, dev, points = ({k: np.stack([a[i][k] for a in all_of], 1) for k in all_of[0][i]}
                             for i in range(4))  # fmt: skip
    span = (np.abs(points["h"]) > 1e-9 * c["h"][:, None]).any((0, 2))
    return _packed_tangents(seg, lev, dev, points, points["G"].any((0, 2)), span, c)


def in_jax(b: dict, shape: Layout) -> tuple[dict, dict, dict, dict]:
    """`compact`'s numbers for a batch of `shape`'s structure in JAX, to be compiled and
    differentiated (`jax.jvp`); `from_jax` makes the kernel's arrays of them."""
    import jax.numpy as jnp

    edges = np.broadcast_to(shape.edges, (np.shape(b["x"])[0], len(shape.edges)))
    seg, lev, dev, points = _fields(b, jnp, shape.ions[1] if shape.ions else (), edges, shape.free)
    used = np.flatnonzero(shape.used)
    return ({k: v[:, shape.last] for k, v in seg.items()},
            {k: v[:, shape.last][:, :, used] for k, v in lev.items()}, dev, points)  # fmt: skip


def from_jax(values, shape: Layout, derivatives=None) -> dict:
    """The kernel's arrays from `in_jax`'s values and, with the parameters as the second axis of
    each leaf, their derivatives. A parameter that moves what the kernel cannot differentiate is
    refused by `layout`, which has to be given the tangents."""

    def host(tree):
        return {k: np.asarray(v) for k, v in tree.items()}

    c = _packed(*(host(v) for v in values), shape.last,
                shape.ions and (shape.ions[0][0], shape.ions[1], shape.ions[2][0]),
                shape.edges, shape.stat, shape.free)  # fmt: skip
    if derivatives is not None:
        m = shape.moves["NPAR"]
        gen, span = ([shape.moves[k] >> a & 1 for a in range(m)] for k in ("P_GEN", "P_H"))
        c.update(_packed_tangents(*(host(v) for v in derivatives[:3]), derivatives[3],
                                  np.array(gen, bool), np.array(span, bool), c))  # fmt: skip
    return c


def take(c: dict, idx) -> dict:
    return {k: v[idx] for k, v in c.items()}


def program(t, V, oc, G, relative, frozen=False, G2=None, after=False) -> np.ndarray:
    """The steps (devices x steps) for the kernel: those at t = 0 are steady states, as many as one
    wants (a J-V curve), then come the times. A step is a jump where the light, the circuit or the
    voltage's slope in time is not the step's before: nothing is extrapolated into it. `G` and `G2`:
    the factors of the generation profile and of the second one (`genProfile2`). `after`: the times
    are those after a state from which the steps go on (`one_pass`'s `initial`)."""
    s = np.zeros(t.shape, STEP if G2 is None else STEP2)
    s["t"], s["V"], s["G"] = t, np.where(oc, 0.0, V), G
    dt, steady = np.diff(t, axis=1), t[:, 1:] == 0
    if np.any(t[:, 0] < 0 if after else t[:, 0] != 0) or np.any((dt <= 0) & ~steady):
        raise ValueError("not in the prototype: times that do not start at 0 (or `after`) and rise")
    jump = np.zeros(t.shape, bool)
    jump[:, 1:] = t[:, :-1] == 0  # the first time after the steady state
    slope = np.diff(s["V"], axis=1) / np.where(steady, 1, dt)
    size = np.abs(np.where(steady, 0, slope)).max(1, keepdims=True, initial=0)
    jump[:, 2:] |= np.abs(np.diff(slope, axis=1)) > 1e-6 * size
    # between steady states in the voltage: not where it is unknown or one of the last three
    known = np.ones(t.shape, bool)
    for back in (1, 2, 3):
        known[:, back:] &= s["V"][:, back:] != s["V"][:, :-back]
    jump[:, 1:] = np.where(steady, oc[:, 1:] | ~known[:, 1:], jump[:, 1:])
    if G2 is not None:
        s["G2"] = G2
    for v in (oc, G, relative, *([] if G2 is None else [s["G2"]])):
        jump[:, 1:] |= v[:, 1:] != v[:, :-1]
    s["flags"] = OC * oc + RELATIVE * relative + JUMP * jump + FROZEN * np.asarray(frozen)
    return s


def _numbers(P, species, regions, NLEV, interfaces, ilevels, m) -> int:
    """How many numbers a device carries from step to step (`carry` in the kernel)."""
    point = 3 + species + NLEV + m * (3 * (3 + species) + NLEV) + (m > 0) * 2 * NLEV
    level = 1 + (m > 0) * (4 + m)
    return 3 + (species > 0) * regions + 2 * m + (P - 1) * point + interfaces * ilevels * level


def state_of(b: dict, c: dict, state) -> np.ndarray:
    """`one_pass`'s `initial` from a `jaxdd.TransientState` of the batch `b` (`c`: its `compact`).
    Its derivatives are 0."""
    n, P = np.shape(b["x"])
    N, m = c["lev"].shape[2], _moves(c)["NPAR"]
    vt, V_int = (np.asarray(v, dtype=float).reshape(n) for v in (b["Vt"], state.V_int))
    run = (np.arange(P) > c["seg"]["end"][:, :, None]).sum(1)[:, : P - 1]  # each point's
    of = {k: np.take_along_axis(c["seg"][k], run, 1) for k in c["seg"].dtype.names if k != "ion"
          and c["seg"][k].ndim == 2}  # fmt: skip
    V, dn, dp = (np.asarray(v, dtype=float)[:, : P - 1] for v in (state.V, state.n, state.p))
    v = V - 0.5 * np.asarray(b["left_elec"], dtype=float).reshape(n, 1) * V_int[:, None]
    v = v / vt[:, None]
    ln = [np.log(np.maximum(d, 1e-300) / N0) for d in (dn, dp)]
    if c["stat"][0]:
        ln = [u + _excess(u - of["lnc"], STATISTICS[c["stat"][0]], np) for u in ln]
    rows = [v, ln[0] - v - of["on"], ln[1] + v + of["op"]]
    kinds = int(c["kinds"][0]) if "kinds" in c else 0
    where = np.take_along_axis(c["seg"]["ion"], run, 1) if kinds else None
    for place, kind in enumerate(k for k in range(2) if kinds >> k & 1):
        d = np.asarray((state.anion, state.cation)[kind], dtype=float)[:, : P - 1] / N0
        on, z = (where >> 8 * place & 1) > 0, 1 - 2 * kind
        u = np.where(on, d, 1.0)
        rows.append(np.where(on, np.log(u) - np.log1p(-u * of[f"ks{place}"]) - z * v, 0.0))

    def signed(f):  # an occupation near 1 by what lacks
        return np.where(f > 0.5, f - 1, f)

    Nt = np.asarray(b["s"]["Nt"], dtype=float).reshape(n, P - 2, -1)
    used = np.flatnonzero((Nt > 0).any((0, 1)))
    f = np.asarray(state.f_bulk, dtype=float).reshape(n, P - 2, -1)[:, :, used]
    rows += [np.pad(signed(f[:, :, k]), ((0, 0), (1, 0))) for k in range(N)]
    kinds = kinds.bit_count()
    each = 3 + kinds + N + m * (3 * (3 + kinds) + N) + (m > 0) * 2 * N
    points = np.zeros((n, P - 1, each))
    points[:, :, : len(rows)] = np.stack(rows, 2)
    regions = c["reg"].shape[1] if kinds else 0
    head = np.zeros((n, 3 + regions + 2 * m))
    Jx = np.asarray(state.J_ext, dtype=float).reshape(n)
    head[:, 0], head[:, 1] = V_int, V_int + Jx * np.asarray(b["R_series"], dtype=float).reshape(n)
    head[:, 2] = 1e30  # no time since: the occupations are the step's end's
    out = [head, points.reshape(n, -1)]
    if "ilev" in c:
        edges, (K, N) = _interfaces(b), c["ilev"].shape[1:]
        f = np.asarray(state.f_interface, dtype=float).reshape(n, P - 1, -1)
        at = np.take_along_axis(f, np.maximum(edges, 0)[:, :, None], 1)
        levels = np.zeros((n, K, N, 1 + (m > 0) * (4 + m)))
        levels[..., 0] = signed(at)
        out.append(levels.reshape(n, -1))
    return np.concatenate(out, 1)


def solve(c: dict, steps, gpu: Gpu | Cards, again=True, count=None, **options):
    """`(V_ext, J_ext, Newton steps, info)`, devices x steps: in FP32 (`one_pass`), and with `again`
    the devices with a step not converged, or whose current differs along the device, once more in
    FP64. `info`: the time, and with derivatives `dV` and `dJ`, devices x steps x parameters.
    `count`: the steps of each device, where they differ; `steps` and the results are then in one
    axis, one device after the other. `gpu`: one, or `Cards`."""
    if isinstance(gpu, Cards):
        return _on_cards(c, steps, gpu, again, count, options)
    V, J, its, info = one_pass(c, steps, gpu, count=count, **options)
    if count is None:
        left = np.flatnonzero((its == 0).any(1))
    else:
        left = np.unique(np.repeat(np.arange(len(count)), count)[its == 0])
    info["again"] = len(left)
    if again and len(left):
        rows, some, own = _of(left, count, options)
        *more, fine = one_pass(take(c, left), steps[rows], gpu, count=some,
                               **{**own, "real": "double", "iters": 2})  # fmt: skip
        info["seconds"] += fine["seconds"]
        _filled((V, J, its), info, left, rows, more, fine)
    return V, J, its, info


def _of(devices, count, options: dict) -> tuple:
    """Of some devices: their rows of the steps, their `count` and their options."""
    own = dict(options)
    if np.ndim(own.get("recycle")) == 3:
        own["recycle"] = own["recycle"][devices]
    if own.get("initial") is not None:
        own["initial"] = own["initial"][devices]
    if count is None:
        return devices, None, own
    mine = np.zeros(len(count), bool)
    mine[devices] = True
    return np.flatnonzero(np.repeat(mine, count)), np.asarray(count)[devices], own


def _filled(out: tuple, info: dict, devices, rows, some: tuple, own: dict) -> None:
    """Some devices' results in their places among all."""
    for a, b in zip(out, some, strict=True):
        a[rows] = b
    for k in info.keys() & {"dV", "dJ", "Y", *EMISSION}:
        info[k][rows] = own[k]
    if "final" in info:
        info["final"][devices] = own["final"]


def _on_cards(c: dict, steps, cards: Cards, again, count, options: dict):
    """`solve` on several cards, all with the same kernels."""
    n = len(c["dev"])
    if "ddev" in c:
        options = {**options, "moves": options.get("moves") or _moves(c)}

    def one(gpu, idx):
        rows, some, own = _of(idx, count, options)
        return rows, solve(take(c, idx), steps[rows], gpu, again, some, **own)

    parts = cards.run(n, one)
    _, (*first, info) = parts[0][1]
    out = tuple(np.zeros((len(steps), *a.shape[1:]), a.dtype) for a in first)
    total = together([done[-1] for _, (_, done) in parts])
    for k in info.keys() & {"dV", "dJ", "Y", "final", *EMISSION}:
        size = n if k == "final" else len(steps)
        total[k] = np.zeros((size, *info[k].shape[1:]), info[k].dtype)
    for idx, (rows, (*some, own)) in parts:
        _filled(out, total, idx, rows, some, own)
    return *out, total


def _emitted(c: dict, E, dE, device) -> dict:
    """`EMISSION` from the kernel's sums, steps x (at the state, at n p = n_i²), and with their
    logarithms' derivatives; `device` the steps' device."""
    dev = c["dev"]
    L = 2 * np.abs(dev["jn"].astype(float)) * dev["vol"] / (Q * N0)  # `_fields`' units solved for
    Vt = np.abs(dev["jn"]) * L / (Q * MU0 * N0)
    ok = E[..., 0] > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(ok, np.log(E[..., 0] / E[..., 1]), 0)
    out = {"emission": 0.5 * N0 * L[device] * E[..., 0], "implied_voc": Vt[device] * ratio}
    if dE is not None:
        dL = c["ddev"]["jn_r"].astype(float) + c["ddev"]["vol_r"]
        dVt = c["ddev"]["jn_r"] + dL
        out["demission"] = out["emission"][..., None] * (dE[..., 0] + dL[device])
        out["dimplied_voc"] = (Vt[device][..., None] * (dE[..., 0] - dE[..., 1])
                               + out["implied_voc"][..., None] * dVt[device])  # fmt: skip
    return out


def _spectra(gpu: Gpu, p: dict, laps, dt, shapes, shape, info, real="float", block=128, lanes=256):
    """`impedance.cu` at the steady states `one_pass` left on the card: their `dJ/dV` (S/m²), steps
    by frequencies; 0 where a step did not converge."""
    fn = gpu.function("admittance", (*shapes, f"-DREAL={real}", "-DPACK=0"), "impedance.cu")
    laps = np.asarray(laps, complex).ravel()
    total = int(np.prod(shape)) * len(laps)
    p["laps"], p["Y"] = gpu.put(laps), gpu.put(np.zeros((total, 2), "f4"))
    args = SpectrumArgs(**{k: p[k].value for k, _ in SpectrumArgs._fields_[:15] if k in p},
                        dt=dt, nf=len(laps))  # fmt: skip
    start, each = time.perf_counter(), 4 * lanes * gpu.sms  # a launch of some milliseconds
    for first in range(0, total, each):
        args.start, args.count = first, min(each, total - first)
        gpu.launch(fn, args, -(-args.count // block), block)
    Y = gpu.get(p["Y"], (*shape, len(laps)), "c8")  # waits for the launches
    info["spectra"] = time.perf_counter() - start
    return Y


def impedance(c: dict, frequencies, voltages, gpu: Gpu | Cards, dt=None, G=1.0, **options):
    """`(Z, Y, J, converged, info)` of `compact`'s devices, as `jaxdd.solve_impedance` gives them:
    at the internal voltages `voltages` (V; one for all, or devices x voltages) and `frequencies`
    (Hz), in the light `G`; `Z` and `Y` devices x voltages x frequencies. `dt`: what steps of `dt`
    (s) in time would show. The steady states go along the voltages, extrapolated from the last
    ones; the traps' occupations and the ions follow at their own rates."""
    n = len(c["dev"])
    volts = np.atleast_1d(np.asarray(voltages, float))
    volts = np.broadcast_to(volts, (n, volts.shape[-1]))
    omega = 2j * np.pi * np.atleast_1d(np.asarray(frequencies, float))
    laps = omega if dt is None else -np.expm1(-omega * dt) / dt
    bare = c["dev"].copy()
    bare["R"] = bare["Gsh"] = 0
    dark = np.zeros(volts.shape, bool)
    steps = program(np.zeros(volts.shape), volts, dark, np.full(volts.shape, float(G)), dark)
    _, J, its, info = solve({**c, "dev": bare}, steps, gpu, laps=laps, over=dt or 0.0, **options)
    Y = info.pop("Y").astype(complex)
    ok = its > 0
    Y[~ok] = np.nan
    R, shunt = (c["dev"][k][:, None, None] for k in ("R", "Gsh"))
    return 1 / (Y + shunt) + R, Y, J, ok, info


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
    gen, span = (sum(1 << int(a) for a in np.flatnonzero(c[k].any(0))) for k in ("gen", "span"))
    p = {"P_BAND": bits(seg, "on", "op"), "P_EPS": bits(seg, "eps_r"),
         "P_KD": bits(seg, "kd", "ni2"), "P_DOP": bits(seg, "dop"),
         "P_RATE": bits(lev, "cn", "cp", "cn0", "cp0"), "P_NT": bits(lev, "nt"),
         "P_VOL": bits(dev, "vol_r"), "P_GEN": gen, "P_H": span}  # fmt: skip
    if "dreg" in c:
        p["P_ION"] = bits(c["dreg"], *DREG.names)
        p["P_MUI"] = bits(seg, "mu0_r", "mu1_r")
        p["P_SITE"] = bits(seg, "ks0_r", "ks1_r")
    if "dmore" in c:
        p["P_MORE"] = bits(c["dmore"], *DMORE.names)
    if "dilev" in c:
        p["P_INT"] = bits(c["dilev"], *DILEVEL.names)
    p["P_LNC"] = bits(seg, "lnc") if "lnc" in seg.dtype.names else 0
    p["P_FLUX"] = p["P_BAND"] | bits(seg, "mun_r", "mup_r")
    return {"NPAR": seg.shape[1], **p}


def one_pass(c: dict, steps, gpu: Gpu, lanes=None, iters=None, maxit=100, block=128, real="float",
             pack=False, stop="((size) < 1e-4)", spread=1e-4, settle=1e-6, poisson_tol="1e-2",
             regs=0, ease=4, easy=5, direct=30, hold=1e9, near=3e-4, wait=1, count=None,
             moves=None, debug=None, laps=None, over=0.0,
             fine=True, ion_flux="electrochemical", emission=False, recycle=None,
             initial=None, final=False):  # fmt: skip
    """`solve` in one precision: a step not converged, and each one after it, has 0 Newton steps.
    With the derivatives (`compact`'s `tangents`): below the step size `near` the next Newton step
    takes them along, for a warp's lanes together: when 1 in `wait` of them is ready. `moves`:
    those of a `Layout`, so that all batches of the structure share one compilation. `laps`: also
    `info["Y"]`, each steady state's `dJ/dV` at these `iω` (`impedance`; `over`: its `dt`), in FP64
    with `fine`: in FP32 its real part is off by up to 3 %. `ion_flux`: that of ions bounded by
    their sites, `jaxdd.solve_transient`'s. `emission`: also each step's direct recombination,
    `info["emission"]` = the integral of k n p (1/(m² s)), and the voltage it implies,
    `info["implied_voc"]` (`jaxdd.solve_states`), 0 where a step did not converge; with
    derivatives `info["demission"]` and `info["dimplied_voc"]`. `recycle`: photon recycling as
    `jaxdd.solve_transient` has it, a matrix over the interior points for all or one per device; it
    does not move with the parameters. `final`: also `info["final"]`, each device's state after its
    last step with its derivatives (NaN where a step did not converge), from which `initial` goes
    on, the times of `steps` counted from it (`program(..., after=True)`); `state_of` makes one of
    a `jaxdd.TransientState`."""
    if ion_flux not in ("electrochemical", "modified-drift"):
        raise ValueError(f"ion_flux {ion_flux!r}")
    sites = "reg" in c and bool(c["seg"]["ks0"].any() or c["seg"]["ks1"].any())
    n, P, NLEV, shape = len(c["dev"]), c["h"].shape[1], c["lev"].shape[2], steps.shape
    pack, own = pack and real == "float", _moves(c)
    m = own["NPAR"]
    if m:
        here = ("NPAR", "P_GEN", "P_H")
        own |= {k: own[k] | v for k, v in (moves or {}).items() if k not in here}
        own["NGEN"], own["NSPAN"] = c["dG"].shape[1], c["dh"].shape[1]
    count = np.full(n, shape[1]) if count is None else np.asarray(count)
    steps, first = steps.ravel(), np.cumsum(count) - count
    if count.sum() != len(steps):
        raise ValueError(f"{len(steps)} steps for devices that take {count.sum()}")
    # The registers do not hold the tangents: what spills of 128 threads (192 without the traps'
    # memory) is what the L1 cache holds
    if recycle is not None:
        recycle = np.ascontiguousarray(recycle, "f4")
        if recycle.shape not in ((P - 2, P - 2), (n, P - 2, P - 2)):
            raise ValueError(f"recycle: {P - 2} x {P - 2} points, for all or for each device")
    steady, lights = not steps["t"].any(), c["G"].shape[1] // P
    if "G2" in steps.dtype.names and lights == 1:
        raise ValueError("G2: the devices have no second generation profile")
    if lights > 1 and "G2" not in steps.dtype.names:
        one, steps = steps, np.zeros(len(steps), STEP2)
        for k in STEP.names:
            steps[k] = one[k]
    kinds, regions = (int(c["kinds"][0]), c["reg"].shape[1]) if "reg" in c else (0, 0)
    species = kinds.bit_count()
    interfaces, ilevels = c["ilev"].shape[1:] if "ilev" in c else (0, 0)
    lanes, iters = lanes or ((192 if steady else 128) if m else 256), iters or (4 if m else 8)
    free = int(c["free"][0])
    held = [k for k in range(4) if not free >> k // 2 & 1]  # the contacts' velocities
    if laps is not None and free:
        raise ValueError("a device with a free end has no admittance")
    if laps is not None and not steady:
        raise ValueError("the admittance is that of steady states")
    shapes = (
        f"-arch={gpu.arch}", "-use_fast_math", f"-DNP={P - 2}", f"-DNSEG={c['seg'].shape[1]}",
        f"-DSTAT={c['stat'][0]}", f"-DSITES={int(sites)}",
        f"-DDRIFT={int(sites and ion_flux == 'modified-drift')}",
        f"-DNLEV={NLEV}", f"-DION_A={kinds & 1}", f"-DION_C={kinds >> 1}", f"-DNREG={regions}",
        f"-DNIF={interfaces}", f"-DNILEV={ilevels}", f"-DFREE={free}",
        f"-DLIGHTS={lights}", f"-DRECYCLE={int(recycle is not None)}",
        f"-DSURF={int((c['dev']['S'][:, held] >= 0).any())}",
        f"-DFIELD={int('more' in c)}", f"-DNTAB={c['tab'].shape[1] if 'tab' in c else 0}",
    )  # fmt: skip
    size = 4 if real == "float" else 8
    three = 8 if pack else 3 * size
    of_ion = 8 + size * (2 + 7 + species)
    point = 32 * (24 + 3 * size + 4 + 4 * lights + 5 * three + NLEV * size
                  + (recycle is not None) * size + species * of_ion
                  + (species > 0) * regions * (3 + species) * size
                  + (m > 0) * size * ((9 + 3 * species) * m + NLEV * (2 + m)))  # fmt: skip
    numbers = _numbers(P, species, regions, NLEV, interfaces, ilevels, m)
    if initial is not None and np.shape(initial) != (n, numbers):
        raise ValueError(f"initial: {numbers} numbers for each of {n} devices, as `final`'s")
    if initial is None and np.any(steps["t"][first] != 0):
        raise ValueError("steps that do not start at 0 without a state to start from")
    fn = gpu.function("transients", (
        *shapes, f"-DPOINT={point}", f"-DSTATE={numbers}", f"-DREAL={real}", f"-DPACK={int(pack)}",
        f"-DPOISSON_TOL={poisson_tol}", f"-DSETTLE={settle}",
        f"-DSPREAD={spread}", f"-DSTEADY={int(steady)}", f"-DRAD={int(emission)}",
        f"-DEASE={ease}", f"-DEASY={easy}",
        f"-DDIRECT={direct}", f"-DHOLD={hold}", f"-DNEAR={near}", f"-DWAIT={wait}",
        *(f"-D{k}={v}" + "u" * k.startswith("P_") for k, v in own.items()),
        *([f"-maxrregcount={regs}"] if regs else []),
        *([f"-DDEBUG={debug}"] if debug is not None else []),
        f"-DSTOP(size,s1,s2,it)=({stop} || {_ROUND_OFF})"), "transient.cu")  # fmt: skip
    lanes = min(lanes * gpu.sms, -(-n // block) * block)
    lane = np.zeros(lanes, np.dtype([
        ("d", "f8", 6), ("f", f"f{size}", 6), ("i", "i4", 8), ("j", f"f{size}", 2),
        ("hold", f"f{size}"),
        ("dil", f"f{size}", regions)], align=True))  # fmt: skip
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
        if species:
            p["reg"] = gpu.put(c["reg"])
        p.update({k: gpu.put(c[k]) for k in ("more", "tab") if k in c})
        if interfaces:
            p["ilev"] = gpu.put(c["ilev"])
            p["ipt"] = gpu.alloc(lanes * interfaces * size * ilevels * (1 + (m > 0) * (4 + m)))
        if m:
            p.update({k: gpu.put(c[k]) for k in ("ddev", "dseg", "dlev", "dreg", "dilev", "dmore")
                      if k in c and c[k].size})  # fmt: skip
            p.update({k: gpu.put(c[k]) for k in ("dG", "dh") if c[k].size})
            p.update(dlane=gpu.alloc(lanes * 2 * m * 8),
                     dV=gpu.put(np.zeros((len(steps), m), "f4")),
                     dJ=gpu.put(np.zeros((len(steps), m), "f4")))  # fmt: skip
        if emission:
            p["E"] = gpu.put(np.zeros((len(steps), 2)))
            if m:
                p["dE"] = gpu.put(np.zeros((len(steps), m, 2), "f4"))
        if initial is not None:
            p["start"] = gpu.put(np.ascontiguousarray(initial, "f8"))
        if final:
            p["last"] = gpu.put(np.full((n, numbers), np.nan))
        if recycle is not None:
            p["recycle"] = gpu.put(recycle)
        if laps is not None:
            p["state"] = gpu.alloc(len(steps) * (P - 1) * (3 + species) * 8)
        args = Args(**{k: v.value for k, v in p.items()}, ndev=n, iters=iters, maxit=maxit,
                    own=int(np.ndim(recycle) == 3))  # fmt: skip
        info = drain(gpu, fn, args, p["steps"], lanes, block, iters,
                     (1 + (m > 0)) * maxit * int(count.max()) * (n // lanes + 2))  # fmt: skip
        out = (gpu.get(p["V"], shape, "f8"), gpu.get(p["J"], shape, "f4"),
               gpu.get(p["its"], shape, "u1"))  # fmt: skip
        if m:
            info["dV"], info["dJ"] = (gpu.get(p[k], (*shape, m), "f4") for k in ("dV", "dJ"))
        if final:
            info["final"] = gpu.get(p["last"], (n, numbers), "f8")
        if emission:
            E = gpu.get(p["E"], (*shape, 2), "f8")
            dE = gpu.get(p["dE"], (*shape, m, 2), "f4").astype(float) if m else None
            info |= _emitted(c, E, dE, np.repeat(np.arange(n), count).reshape(shape))
        if laps is not None:
            rows = np.repeat(np.arange(n, dtype="i4"), count)
            p["device"] = gpu.put(rows)
            info["Y"] = _spectra(gpu, p, laps, over, shapes, shape, info,
                                 "double" if fine else "float")  # fmt: skip
    finally:
        for v in p.values():
            gpu("cuMemFree", v)
    return *out, info
