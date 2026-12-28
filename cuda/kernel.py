"""J-V curves of `jaxdd.batch.prepare`'s devices by the CUDA kernel `curve.cu` (prototype).

The kernel is compiled at run time by NVRTC, which the `jax[cuda12]` wheels bring, and launched
through the driver's own API (`libcuda`), both by ctypes: no compiler, no wheel of its own.
"""

from __future__ import annotations

import ctypes as C
import functools
import glob
import os
import site
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

Q = 1.6022e-19  # jaxdd.constants, SIMsalabim's
N0 = 1e20  # the unit of the densities, m^-3
MU0 = 1e-4  # the unit of the mobilities, m^2/Vs
SEG = np.dtype([("on", "f8"), ("op", "f8"), ("mun", "f4"), ("mup", "f4"), ("eps", "f4"),
                ("kd", "f4"), ("ni2", "f4"), ("S", "f4"), ("Cn", "f4"), ("Cp", "f4"),
                ("nt0", "f4"), ("pt0", "f4"), ("mask", "f4"), ("dop", "f4"),
                ("end", "i4"), ("pad", "i4")])  # fmt: skip
DEV = np.dtype([(k, "f8") for k in ("v0", "vL", "dv", "lnL", "lpL", "lnR", "lpR", "wl", "wr",
                                    "gp", "first", "tot")]
               + [(k, "f4") for k in ("vol", "jn", "hl", "floor", "jscale", "pad")]
               + [("keep", "i4"), ("below", "i4")])  # fmt: skip


def lane_type(r):  # the kernel's `Lane` and the bytes of its `Point`, with FP32 or FP64 matrices
    return np.dtype([("d", "f8", 9), ("f", r, 8), ("dev", "i4"), ("rest", "i4", 7)])


#: The leaves of `prepare`'s `s` that the kernel knows; a device with another is refused.
KNOWN = {"fac_l", "fac_m", "fac_u", "hm", "hp", "fac", "mun_m", "mun_p", "mup_m", "mup_p", "offn",
         "offp", "dop", "kd", "ni2", "Nt", "Cn", "Cp", "nt0", "pt0", "G", "a_mask", "c_mask",
         "a_fix", "c_fix", "n_floor", "mua_m", "mua_p", "muc_m", "muc_p", "sP", "sC"}  # fmt: skip
HERE = Path(__file__).parent


# ---- the devices, as the kernel reads them
def compact(b: dict, voltages) -> dict:
    """`prepare`'s batch as the kernel's arrays: the material by runs of equal points, the
    interval, the generation and the fixed charge by point."""

    def g(*keys):
        v = b
        for k in keys:
            v = v[k]
        return np.asarray(v, dtype=float)

    if extra := set(b["s"]) - KNOWN:
        raise ValueError(f"not in the prototype: {sorted(extra)}")
    slots = g("ion", "a_slots")
    if np.any(g("free")) or g("s", "Nt").ndim > 2 or slots.shape[1] > 1:
        raise ValueError("not in the prototype: free ends, trap levels, several ion regions")
    if not (np.array_equal(slots, g("ion", "c_slots"))
            and np.array_equal(g("ion", "a_totals"), g("ion", "c_totals"))):  # fmt: skip
        raise ValueError("not in the prototype: anions and cations that differ")
    mask = slots[:, 0]
    if np.any(mask[:, [0, -1]]):
        raise ValueError("not in the prototype: mobile ions up to a contact")
    n, P = g("x").shape
    vt = g("Vt")
    Vt, L = vt[:, None], g("L")[:, None]
    r = {k: g("rec", k) for k in ("kd", "ni2", "Nt", "Cn", "Cp", "nt0", "pt0")}
    seg = np.zeros((n, P), SEG)
    for k, v in {"on": g("offset_n") / Vt - np.log(N0), "op": g("offset_p") / Vt + np.log(N0),
                 "mun": g("mu_n") / MU0, "mup": g("mu_p") / MU0,
                 "eps": 2 * g("eps") * Vt / (Q * N0 * L**2), "kd": r["kd"] * N0,
                 "ni2": r["ni2"] / N0**2, "S": r["Nt"] * r["Cn"] * 1e16 * r["Cp"],
                 "Cn": r["Cn"] * 1e16, "Cp": r["Cp"] * 1e16, "nt0": r["nt0"] / N0,
                 "pt0": r["pt0"] / N0, "mask": mask,
                 "dop": np.pad((g("s", "dop") + g("s", "a_fix") - g("s", "c_fix")) / N0,
                               ((0, 0), (1, 1)), mode="edge")}.items():  # fmt: skip
        seg[k] = v
    raw = seg.view("u1").reshape(n, P, SEG.itemsize)
    new = np.any(raw[:, 1:] != raw[:, :-1], axis=2)  # a run ends before each change
    out = np.zeros((n, new.sum(1).max() + 1), SEG)
    out["end"] = P
    for d in range(n):
        last = np.append(np.flatnonzero(new[d]), P - 1)
        out[d, : len(last)] = seg[d, last]
        out["end"][d, : len(last)] = last
    dev = np.zeros(n, DEV)
    first = np.where(g("pre_cond") > 0, g("V_pre"), voltages[0])
    # `solver._initial`: ln n = ln N_c - (E_F - E_c)/V_T, ln p = 2 ln n_i - ln n, E_F linear
    ln_n = np.log(g("N_c")[:, 0]) + g("E_c")[:, 0] / vt  # + (-E_F)/V_T
    ref_n = ln_n - g("offset_n")[:, 0] / vt
    ref_p = 2 * np.log(g("ni")[:, 0]) - ln_n + g("offset_p")[:, 0] / vt
    for k, v in {"v0": g("V0") / vt, "vL": g("VL") / vt, "dv": 0.5 * g("left_elec") / vt,
                 "lnL": g("ln_n_left") - np.log(N0), "lpL": g("ln_p_left") - np.log(N0),
                 "lnR": g("ln_n_right") - np.log(N0), "lpR": g("ln_p_right") - np.log(N0),
                 "wl": g("W_L") / vt - ref_n, "wr": g("W_R") / vt - ref_n, "gp": ref_n + ref_p,
                 "first": first, "tot": g("ion", "a_totals")[:, 0] / N0,
                 "vol": 0.5 * L[:, 0] ** 2 / (vt * MU0),
                 "jn": -g("left_elec") * Q * MU0 * vt * N0 / L[:, 0], "hl": L[:, 0],
                 "floor": g("s", "n_floor")[:, 0] / N0,
                 "jscale": g("J_scale") * L[:, 0] / (Q * MU0 * vt * N0),
                 "keep": np.where((g("pre_cond") > 0) & (g("fix_ions") > 0)
                                  & (g("ion", "a_totals")[:, 0] > 0), 0, -1),
                 "below": np.searchsorted(voltages, first)}.items():  # fmt: skip
        dev[k] = v
    return {"seg": out, "dev": dev, "h": g("h").astype("f4"),
            "G": (g("G") * g("g_frac")[:, None] / N0).astype("f4"),
            "shunt": g("G_shunt"),
            "volt": np.asarray(voltages, dtype=float)}  # fmt: skip


def take(c: dict, idx) -> dict:
    return {k: v if k == "volt" else v[idx] for k, v in c.items()}


# ---- NVRTC and the driver
def _nvrtc():
    for d in site.getsitepackages():
        for p in sorted(glob.glob(f"{d}/nvidia/cuda_nvrtc/lib/libnvrtc.so.1*")):
            return C.CDLL(p)
    return C.CDLL(os.environ.get("NVRTC", "libnvrtc.so"))


_COMPILING = threading.Lock()  # several cards that ask for the same kernel: compiled once


def compile_cubin(options, file: str = "curve.cu") -> bytes:
    with _COMPILING:
        return _compiled(tuple(options), file)


@functools.lru_cache(maxsize=64)
def _compiled(options: tuple, file: str) -> bytes:
    rtc = _nvrtc()
    prog, size = C.c_void_p(), C.c_size_t()
    files = ("common.cu", *(("device.cu",) if file != "curve.cu" else ()), file)
    source = "".join((HERE / f).read_text() for f in files)
    rtc.nvrtcCreateProgram(C.byref(prog), source.encode(), file.encode(), 0, None, None)
    opts = (C.c_char_p * len(options))(*(o.encode() for o in options))
    err = rtc.nvrtcCompileProgram(prog, len(options), opts)
    rtc.nvrtcGetProgramLogSize(prog, C.byref(size))
    log = C.create_string_buffer(size.value)
    rtc.nvrtcGetProgramLog(prog, log)
    if err:
        raise RuntimeError(log.value.decode())
    rtc.nvrtcGetCUBINSize(prog, C.byref(size))
    cubin = C.create_string_buffer(size.value)
    rtc.nvrtcGetCUBIN(prog, cubin)
    return cubin.raw


class Gpu:
    """A GPU by the driver's API, the first one without `ordinal`."""

    _V2 = ("cuMemAlloc", "cuMemFree", "cuMemcpyHtoD", "cuMemcpyDtoH")

    def __init__(self, ordinal=0):
        self.cu = C.CDLL("libcuda.so.1")
        self("cuInit", 0)
        dev, ctx = C.c_int(), C.c_void_p()
        self("cuDeviceGet", C.byref(dev), ordinal)
        self("cuDevicePrimaryCtxRetain", C.byref(ctx), dev)
        self("cuCtxSetCurrent", ctx)
        self.ctx, self.functions = ctx, {}
        name = C.create_string_buffer(99)
        self("cuDeviceGetName", name, 99, dev)
        self.name = name.value.decode()

        def attr(k):
            v = C.c_int()
            self("cuDeviceGetAttribute", C.byref(v), k, dev)
            return v.value

        self.sms, self.arch = attr(16), f"sm_{attr(75)}{attr(76)}"

    def __call__(self, name, *args):
        if e := getattr(self.cu, name + "_v2" * (name in self._V2))(*args):
            text = C.c_char_p()
            self.cu.cuGetErrorString(e, C.byref(text))
            raise RuntimeError(f"{name}: {text.value.decode()}")

    def enter(self):
        """What this thread calls next is for this card."""
        self("cuCtxSetCurrent", self.ctx)

    def function(self, name: str, options: tuple, file: str):
        """The kernel `name` of `file`, compiled once with these options and kept on the card."""
        self.enter()
        if (key := (name, options, file)) not in self.functions:
            mod, fn = C.c_void_p(), C.c_void_p()
            self("cuModuleLoadData", C.byref(mod), compile_cubin(options, file))
            self("cuModuleGetFunction", C.byref(fn), mod, name.encode())
            self.functions[key] = fn
        return self.functions[key]

    def launch(self, fn, args, blocks: int, block: int):
        params = (C.c_void_p * 1)(C.cast(C.pointer(args), C.c_void_p))
        self("cuLaunchKernel", fn, blocks, 1, 1, block, 1, 1, 0, None, params, None)

    def alloc(self, size):
        p = C.c_uint64()
        self("cuMemAlloc", C.byref(p), C.c_size_t(int(size)))
        return p

    def put(self, a):
        a = np.ascontiguousarray(a)
        p = self.alloc(a.nbytes)
        self.write(p, a)
        return p

    def write(self, p, a):
        self("cuMemcpyHtoD", p, a.ctypes.data_as(C.c_void_p), C.c_size_t(a.nbytes))

    def get(self, p, shape, dtype):
        a = np.empty(shape, dtype)
        self("cuMemcpyDtoH", a.ctypes.data_as(C.c_void_p), p, C.c_size_t(a.nbytes))
        return a


class Cards:
    """Several GPUs in place of one, all there are without `gpus`: `run` gives each its share of
    the devices, by its streaming multiprocessors, in a thread of its own."""

    def __init__(self, gpus: list[Gpu] | None = None):
        if gpus is None:
            first, count = Gpu(), C.c_int()
            first("cuDeviceGetCount", C.byref(count))
            gpus = [first, *(Gpu(k) for k in range(1, count.value))]
        self.gpus, self.sms = gpus, sum(g.sms for g in gpus)
        self.name = " + ".join(g.name for g in gpus)

    def shares(self, n: int) -> list[np.ndarray]:
        """The devices of each card, in their order. Those of any stretch are spread over the cards:
        neighbours may be alike, and take alike long."""
        edges = np.cumsum([g.sms for g in self.gpus]) / self.sms
        at = (np.arange(n) + 0.5) * 0.6180339887498949 % 1  # evenly from the first one on
        card = np.minimum(np.searchsorted(edges, at, side="right"), len(edges) - 1)
        return [np.flatnonzero(card == k) for k in range(len(edges))]

    def run(self, n: int, one) -> list[tuple]:
        """`(devices, one(gpu, devices))` of every card with a share of the `n` devices."""
        jobs = [job for job in zip(self.gpus, self.shares(n), strict=True) if len(job[1])]
        with ThreadPoolExecutor(len(jobs)) as pool:
            done = list(pool.map(lambda job: one(*job), jobs))
        return [(idx, out) for (_, idx), out in zip(jobs, done, strict=True)]


def together(infos: list[dict]) -> dict:
    """The numbers of several cards' `info` as one: the longest times, all steps and lanes."""
    how = {"seconds": max, "spectra": max, "longest": max, "bytes": max, "steps": sum,
           "lanes": sum, "again": sum}  # fmt: skip
    out = {k: f([i[k] for i in infos]) for k, f in how.items() if k in infos[0]}
    if "busy" in infos[0]:
        out["busy"] = sum(i["busy"] * i["lanes"] for i in infos) / out["lanes"]
    return out


class Args(C.Structure):
    _fields_ = [(k, C.c_uint64) for k in ("pts", "st", "lanes", "dev", "seg", "h", "G",
                                          "volt", "keep", "J", "its", "queue", "steps")] + [
        (k, C.c_int) for k in ("ndev", "iters", "maxit", "scanit")]  # fmt: skip


def drain(gpu: Gpu, fn, args, steps, lanes: int, block: int, iters: int, most: int) -> dict:
    """The kernel `fn` launched until no lane has a device: `iters` Newton steps per lane and
    launch (short launches, as the card may also draw a desktop). `steps`: its two counters on the
    card, the Newton steps done and the lanes still at work; `most`: Newton steps per lane at
    most."""
    total, launches, longest, start = 0, 0, 0.0, time.perf_counter()
    while True:
        t = time.perf_counter()
        gpu.write(steps, np.zeros(2, "u4"))
        gpu.launch(fn, args, lanes // block, block)
        done, alive = gpu.get(steps, 2, "u4")
        longest = max(longest, time.perf_counter() - t)
        total, launches = total + int(done), launches + 1
        if not alive:
            break
        if launches * iters > most:
            raise RuntimeError("the kernel does not finish")
    return {"seconds": time.perf_counter() - start, "steps": total, "longest": longest,
            "busy": total / (launches * iters * lanes), "lanes": lanes}  # fmt: skip


#: When a voltage is converged. `quadratic`: the step after this one, size^3/s1^2 where Newton
#: converges quadratically, would be below 1e-7. `one`: this step, from the extrapolated start, is
#: small enough that its square is. Either: a small step that no longer falls (FP32's round-off).
STOPS = {
    "quadratic": "((it) > 1 && ((size) < 3e-6 || ((size) < 1e-3 && (size) < 0.1 * (s1)"
    " && (size) * ((size) / (s1)) * ((size) / (s1)) < 1e-7)))",
    "one": "((size) < 1e-3)",
}
_ROUND_OFF = "((it) > 3 && (size) < 1e-4 && (s1) < 1e-4 && (size) > 0.1 * (s1))"


class Kernel:
    """`curve.cu` compiled for one shape of the devices, and run on them."""

    def __init__(self, gpu, NP, runs, nv, ions, frozen, stop="one", order=2, real="float",
                 pack=True, poisson_tol="1e-2", spread=1e-5, regs=0):  # fmt: skip
        self.gpu, self.NP = gpu, NP
        pack = pack and real == "float"
        cubin = compile_cubin([
            f"-arch={gpu.arch}", "-use_fast_math", f"-DNP={NP}", f"-DK={2 * ions}",
            f"-DNSEG={runs}", f"-DNV={nv}", f"-DPOISSON_TOL={poisson_tol}", f"-DREAL={real}",
            f"-DORDER={order}", f"-DPACK={int(pack)}", f"-DFROZEN={int(frozen)}",
            f"-DSPREAD={spread}", *([f"-maxrregcount={regs}"] if regs else []),
            f"-DSTOP(size,s1,s2,it)=({STOPS.get(stop, stop)} || {_ROUND_OFF})"])  # fmt: skip
        self.mod, self.fn = C.c_void_p(), C.c_void_p()
        gpu("cuModuleLoadData", C.byref(self.mod), cubin)
        gpu("cuModuleGetFunction", C.byref(self.fn), self.mod, b"curves")
        size = 4 if real == "float" else 8
        three = 8 if pack else 3 * size
        self.point = 32 * (24 + 8 + 4 * frozen + three * (order + 4 + 2 * ions))
        self.lane = lane_type(f"f{size}")

    def run(
        self, held: dict, n: int, lanes: int, iters: int, maxit: int, scanit: int, block: int
    ) -> dict:
        """The queue of `n` devices to its end, in launches of `iters` Newton steps per lane:
        short ones, as the card may also draw a desktop."""
        gpu = self.gpu
        lanes = min(lanes, -(-n // block) * block)
        size = lanes // 32 * (self.NP + 1)
        lane = np.zeros(lanes, self.lane)
        lane["dev"] = -1
        own = {}
        try:
            own["pts"], own["st"] = gpu.alloc(size * self.point), gpu.alloc(size * 768)
            own["lanes"], own["queue"] = gpu.put(lane), gpu.put(np.zeros(1, "u4"))
            own["steps"] = gpu.put(np.zeros(2, "u4"))
            args = Args(**{a: p.value for a, p in {**held, **own}.items()}, ndev=n, iters=iters,
                        maxit=maxit, scanit=scanit)  # fmt: skip
            info = drain(gpu, self.fn, args, own["steps"], lanes, block, iters,
                         100 * maxit * (n // lanes + 2))  # fmt: skip
        finally:
            for p in own.values():
                gpu("cuMemFree", p)
        return {**info, "bytes": size * (self.point + 768)}


def solve(c: dict, gpu: Gpu | Cards, again=True, **options):
    """`(J, iterations, info)` of `compact`'s devices, iterations 0 where not converged: in FP32
    (`one_pass`), and with `again` the devices with a voltage not converged, or whose current
    differs along the device, once more in FP64. `gpu`: one, or `Cards`."""
    if isinstance(gpu, Cards):
        n = len(c["dev"])
        parts = gpu.run(n, lambda g, idx: solve(take(c, idx), g, again, **options))
        J, its = (np.zeros((n, len(c["volt"])), a.dtype) for a in parts[0][1][:2])
        for idx, (some, steps, _) in parts:
            J[idx], its[idx] = some, steps
        infos = [out[2] for _, out in parts]
        return J, its, {**together(infos), "runs": [r for i in infos for r in i["runs"]]}
    J, its, info = one_pass(c, gpu, **{"scanit": 8, **options})
    left = np.flatnonzero((its == 0).any(1))
    info["again"] = len(left)
    if again and len(left):
        J[left], its[left], more = one_pass(
            take(c, left), gpu, **{**options, "real": "double", "iters": 2, "scanit": 60}
        )
        info["seconds"] += more["seconds"]
        info["runs"] += more["runs"]
    return J, its, info


def one_pass(c: dict, gpu: Gpu, lanes=256, iters=8, maxit=60, scanit=60, block=128, **options):
    """`solve` in one precision, `lanes` per streaming multiprocessor. `options`: `Kernel`'s.
    The seconds are the kernels' and their launches', without the compilation and the copies to
    and from the card."""
    gpu.enter()
    n, P = c["h"].shape
    nv = len(c["volt"])
    # The devices with ions first (those to be frozen for their start only), then the others
    mobile, frozen = c["dev"]["tot"] > 0, c["dev"]["keep"] >= 0
    first, second = np.flatnonzero(mobile), np.flatnonzero(~mobile | frozen)
    first = first[np.argsort(frozen[first], kind="stable")]  # the long ones first: a short tail
    dev = c["dev"].copy()
    dev["keep"][frozen] = np.arange(frozen.sum())
    J, its, runs = np.zeros((n, nv), "f4"), np.zeros((n, nv), "u1"), []
    keep = gpu.alloc(max(int(frozen.sum()), 1) * (P - 1) * 32)
    try:
        for ions, idx in ((True, first), (False, second)):
            if not len(idx):
                continue
            t = time.perf_counter()
            k = Kernel(
                gpu, P - 2, c["seg"].shape[1], nv, ions, not ions and frozen.any(), **options
            )
            t = time.perf_counter() - t
            held = {}
            try:
                held.update({a: gpu.put(c[a][idx]) for a in ("seg", "h", "G")})
                held.update(dev=gpu.put(dev[idx]), volt=gpu.put(c["volt"]),
                            J=gpu.put(np.zeros((len(idx), nv), "f4")),
                            its=gpu.put(np.zeros((len(idx), nv), "u1")))  # fmt: skip
                info = k.run(
                    {**held, "keep": keep}, len(idx), lanes * gpu.sms, iters, maxit, scanit, block
                )
                here = idx if not ions else idx[~frozen[idx]]
                at = slice(None) if not ions else ~frozen[idx]
                J[here] = gpu.get(held["J"], (len(idx), nv), "f4")[at]
                its[here] = gpu.get(held["its"], (len(idx), nv), "u1")[at]
            finally:
                for p in held.values():
                    gpu("cuMemFree", p)
                gpu("cuModuleUnload", k.mod)
            runs.append({**info, "devices": len(idx), "ions": ions, "compile": t})
    finally:
        gpu("cuMemFree", keep)
    total = {"seconds": sum(r["seconds"] for r in runs), "steps": sum(r["steps"] for r in runs),
             "bytes": max(r["bytes"] for r in runs), "longest": max(r["longest"] for r in runs),
             "runs": runs}  # fmt: skip
    return J + c["shunt"][:, None] * c["volt"], its, total
