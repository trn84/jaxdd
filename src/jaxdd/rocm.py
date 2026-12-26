"""AMD GPUs without ROCm's support (the MI50, gfx906): what jaxdd needs there, on `JAXDD_ROCM=1`.

JAX 0.4.31 is the last that compiles for gfx906, and its ROCm image has four faults on that card
(docs/hardware.md, "AMD Instinct MI50"). With `JAXDD_ROCM=1` in the environment before jaxdd is
imported, this module

- initialises HIP before JAX loads ROCm's libraries (`_initialise_hip`): the first library
  without code for gfx906 otherwise stops the others from loading, and their results are wrong;
- turns off XLA's pass `multi_output_fusion` (`_xla_flags`), one of whose kernels reads outside
  its memory in the derivatives of transients;
- gives the solver its own small dense and tridiagonal solves (`solve`, `tridiagonal_solve`) for
  rocBLAS's, which fault, and rocSPARSE's, which take a batch one system at a time;
- runs a batch's block sweep in one HIP kernel (`hip_sweep`), if `rocm/build.sh` has compiled it.

Without the variable nothing here runs, and the solver traces JAX's own functions.
"""

from __future__ import annotations

import ctypes
import functools
import os
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp

__all__ = ["active", "hip_sweep", "kernel_path", "solve", "takes", "tridiagonal_solve"]

#: The kernels `rocm/sweep.hip.cpp` instantiates: b×b blocks with 1 to `MAX_K` right-hand sides.
BLOCKS, MAX_K = (3, 5), 9
_PASS = "multi_output_fusion"


def active() -> bool:
    """Whether the workarounds are on: `JAXDD_ROCM=1`, and JAX not held to the CPU."""
    return _ACTIVE


def _xla_flags(flags: str) -> str:
    """`XLA_FLAGS` with the faulty pass off and without autotuning, the rest as it was. The two
    come first: XLA reads the flags up to the first word without dashes and silently leaves out
    what follows it."""
    words = flags.split()
    off, level = "--xla_disable_hlo_passes=", "--xla_gpu_autotune_level="
    passes = [p for w in words if w.startswith(off) for p in w[len(off) :].split(",") if p]
    passes += [_PASS] * (_PASS not in passes)
    levels = [w for w in words if w.startswith(level)] or [f"{level}0"]
    rest = [w for w in words if not w.startswith((off, level))]
    return " ".join([off + ",".join(passes), levels[-1], *rest])


def _initialise_hip() -> None:
    library = Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / "lib" / "libamdhip64.so"
    try:
        error = ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL).hipInit(0)
    except OSError as e:
        raise RuntimeError(f"JAXDD_ROCM=1, but no HIP runtime at {library} (ROCM_PATH?)") from e
    if error:
        raise RuntimeError(f"JAXDD_ROCM=1: hipInit failed with error {error} (no GPU?)")


def _enable() -> None:
    from jax._src import xla_bridge

    if jax.__version_info__ >= (0, 5):
        raise RuntimeError(
            "JAXDD_ROCM=1 is for JAX 0.4.31, the last for gfx906 (docs/hardware.md); this is "
            f"JAX {jax.__version__}"
        )
    if xla_bridge._backends:  # the libraries are loaded and XLA_FLAGS read
        raise RuntimeError("JAXDD_ROCM=1: import jaxdd before the first use of a JAX device")
    os.environ["XLA_FLAGS"] = _xla_flags(os.environ.get("XLA_FLAGS", ""))
    _initialise_hip()
    if not kernel_path().exists():
        warnings.warn(
            f"no HIP kernel at {kernel_path()}: the block sweep runs as the slower scan "
            "(rocm/build.sh compiles it)",
            stacklevel=2,
        )


def solve(a, b):
    """`jnp.linalg.solve` of one small system, `a` n × n, `b` a vector or a matrix: Gauss–Jordan
    elimination with partial pivoting, written out."""
    n = a.shape[0]
    m = jnp.concatenate([a, b[:, None] if b.ndim == 1 else b], axis=1)
    for k in range(n):
        p = k + jnp.argmax(jnp.abs(m[k:, k]))
        m = m.at[p].set(m[k]).at[k].set(m[p])
        pivot = m[k] / m[k, k]
        m = (m - m[:, k : k + 1] * pivot[None]).at[k].set(pivot)
    return m[:, n] if b.ndim == 1 else m[:, n:]


def tridiagonal_solve(dl, d, du, b):
    """`jax.lax.linalg.tridiagonal_solve` of one system (`b` points × right-hand sides), by the
    Thomas algorithm: without pivoting, which Poisson's diagonally dominant matrix does not need."""

    def forward(carry, row):
        cp, xp = carry
        lo, mid, up, f = row
        w = 1.0 / (mid - lo * cp)
        new = (up * w, (f - lo * xp) * w)
        return new, new

    def back(x, row):
        x = row[1] - row[0] * x
        return x, x

    zero = jnp.zeros((), d.dtype), jnp.zeros_like(b[0])
    _, rows = jax.lax.scan(forward, zero, (dl, d, du, b), unroll=8)
    return jax.lax.scan(back, zero[1], rows, reverse=True, unroll=8)[1]


def kernel_path() -> Path:
    """The compiled kernel: `JAXDD_HIP_KERNEL`, or where `rocm/build.sh` writes it."""
    default = Path(__file__).parents[2] / "rocm" / "libjaxdd_sweep.so"
    return Path(os.environ.get("JAXDD_HIP_KERNEL", default))


def takes(b: int, k: int) -> bool:
    """Whether the kernel is compiled for b×b blocks with k right-hand sides."""
    return b in BLOCKS and 1 <= k <= MAX_K


@functools.cache
def _register(path: str) -> None:
    from jax.extend import ffi

    library = ctypes.CDLL(path)
    ffi.register_ffi_target("jaxdd_sweep", ffi.pycapsule(library.jaxdd_sweep), platform="ROCM")


@jax.custom_batching.custom_vmap
def hip_sweep(A, B, C, d):
    """`solver._block_thomas` for a batch in one HIP kernel (`rocm/sweep.hip.cpp`): `A, B, C`
    (n × NP × b × b), `d` (n × NP × b × k); returns `x` like `d`."""
    from jax.extend import ffi

    _register(str(kernel_path()))
    out = jax.ShapeDtypeStruct(d.shape, d.dtype), jax.ShapeDtypeStruct(B.shape, B.dtype)
    return ffi.ffi_call("jaxdd_sweep", out, A, B, C, d)[0]  # the second: the kernel's scratch


@hip_sweep.def_vmap
def _hip_sweep_vmap(axis_size, in_batched, *args):
    """A batch of batches is one batch to the kernel."""
    args = [a if batched else jnp.broadcast_to(a, (axis_size, *a.shape))
            for a, batched in zip(args, in_batched, strict=True)]  # fmt: skip
    x = hip_sweep(*(a.reshape(-1, *a.shape[2:]) for a in args))
    return x.reshape(args[3].shape), True


_ACTIVE = (
    os.environ.get("JAXDD_ROCM", "0") not in ("", "0") and os.environ.get("JAX_PLATFORMS") != "cpu"
)
if _ACTIVE:
    _enable()
