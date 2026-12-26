"""`jaxdd.rocm`: the AMD GPU's own solves against LAPACK's, on any device; the HIP kernel against
the scan where it runs (an AMD GPU, `JAXDD_ROCM=1`, `rocm/build.sh`)."""

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxdd import rocm, solver
from jaxdd.sweep import kernel_available


@pytest.mark.parametrize("n", [0, 1, 2, 5, 9])
@pytest.mark.parametrize("dtype", [float, complex])
def test_the_small_solve_is_lapacks(n: int, dtype) -> None:
    """A batch of systems, the diagonal's first entry 0 so that it must pivot, for a vector and
    for a matrix on the right."""
    rng = np.random.default_rng(1)
    a = rng.normal(size=(50, n, n)).astype(dtype)
    if dtype is complex:
        a += 1j * rng.normal(size=a.shape)
    if n > 1:
        a[:, 0, 0] = 0.0
    b = rng.normal(size=(50, n, 3)).astype(dtype)
    got = np.asarray(jax.vmap(rocm.solve)(jnp.asarray(a), jnp.asarray(b)))
    assert got.shape == b.shape
    assert np.all(np.abs(a @ got - b) < 1e-9)
    one = np.asarray(jax.vmap(rocm.solve)(jnp.asarray(a), jnp.asarray(b[..., 0])))
    assert np.array_equal(one, got[..., 0]) or np.allclose(one, got[..., 0], rtol=1e-12)


@pytest.mark.parametrize("n", [3, 50, 401])
def test_the_tridiagonal_solve_solves_poissons_kind_of_system(n: int) -> None:
    """Diagonally dominant systems: the residual at round-off of the solution's size."""
    rng = np.random.default_rng(2)
    lo, up = -rng.uniform(0.1, 1, (2, 20, n))
    lo[:, 0] = up[:, -1] = 0.0
    mid = 1e-3 - lo - up
    rhs = rng.normal(size=(20, n, 1))
    args = [jnp.asarray(x) for x in (lo, mid, up, rhs)]
    x = np.asarray(jax.vmap(rocm.tridiagonal_solve)(*args))[..., 0]
    product = mid * x
    product[:, 1:] += lo[:, 1:] * x[:, :-1]
    product[:, :-1] += up[:, :-1] * x[:, 1:]
    assert np.max(np.abs(product - rhs[..., 0])) < 1e-13 * np.max(np.abs(x))


def test_the_faulty_pass_is_added_to_xla_flags() -> None:
    """In front: XLA leaves out, without a word, what follows one without dashes."""
    off, level = "--xla_disable_hlo_passes=", "--xla_gpu_autotune_level="
    assert rocm._xla_flags("") == f"{off}multi_output_fusion {level}0"
    assert rocm._xla_flags("--xla_a=1 threads=1") == (
        f"{off}multi_output_fusion {level}0 --xla_a=1 threads=1"
    )
    kept = rocm._xla_flags(f"--xla_a=1 {off}one,two {level}2")
    assert kept == f"{off}one,two,multi_output_fusion {level}2 --xla_a=1"
    assert rocm._xla_flags(kept) == kept


def test_without_the_variable_the_solver_has_jaxs_own_solves() -> None:
    code = (
        "import os, jax, jax.numpy as jnp\n"
        "from jaxdd import rocm, solver\n"
        "assert not rocm.active() and solver._solve is jnp.linalg.solve\n"
        "assert solver._tridiagonal_solve is jax.lax.linalg.tridiagonal_solve\n"
        "assert 'multi_output_fusion' not in os.environ.get('XLA_FLAGS', '')\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("JAXDD_ROCM", "XLA_FLAGS")}
    subprocess.run([sys.executable, "-c", code], check=True, env=env | {"JAX_PLATFORMS": "cpu"})


@pytest.mark.skipif(not kernel_available("hip"), reason="an AMD GPU, JAXDD_ROCM=1, rocm/build.sh")
@pytest.mark.parametrize("b, k", [(3, 1), (3, 3), (3, 9), (5, 4), (5, 9)])
def test_the_hip_kernel_is_the_scan(b: int, k: int) -> None:
    """A batch that is not a whole number of the kernel's blocks of threads, and a batch of
    batches (one call for all of them)."""
    rng = np.random.default_rng(3)
    n, NP = 130, 40
    A, C = rng.normal(size=(2, n, NP, b, b))
    B = rng.normal(size=(n, NP, b, b)) + 8 * np.eye(b)
    args = [jnp.asarray(x) for x in (A, B, C, rng.normal(size=(n, NP, b, k)))]
    ref = np.asarray(jax.vmap(solver._block_thomas)(*args))
    got = np.asarray(jax.jit(rocm.hip_sweep)(*args))
    assert np.max(np.abs(got - ref)) < 1e-12 * np.max(np.abs(ref))
    two = [a.reshape(2, n // 2, *a.shape[1:]) for a in args]
    assert np.array_equal(np.asarray(jax.vmap(rocm.hip_sweep)(*two)).reshape(ref.shape), got)
