"""A transient's derivatives beyond its device's parameters: through a state it goes on from
(`solve_transient(..., initial=)`: a transient split at a step and continued has the unsplit
one's derivatives), and in its steps' times, voltages and light (`TVG.t`, `Vext`, `G_frac` as
JAX arrays: a pulse's height, a delay, a ramp's slope)."""

import dataclasses
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxdd.batch import device_tree, prepare
from jaxdd.device import build_device, device_parameters
from jaxdd.simss_input import TVG, read_setup, read_tvg, setup_from_texts
from jaxdd.transient import solve_transient

DATA = Path(__file__).parent / "data"

#: Case, the steps taken of it, the step it is split after, the two parameters differentiated
#: in (each the absorber's), and what sets the program: mobile ions, the internal voltage an
#: unknown. Charged bulk traps with the light switched on; mobile ions through a sweep; the
#: photovoltage at the open circuit.
SPLITS = [
    ("zimt_acceptor_photo_light", 24, 11, ("N_t_bulk", "mu_p"), False, False),
    ("zimt_ions_fast_light", 16, 7, ("N_anion", "mu_n"), True, False),
    ("zimt_tpv_light", 40, 19, ("k_direct", "mu_p"), False, True),
]


def _steps(tvg, part):
    keys = ("t", "Vext", "oc", "G_frac", "track", "dti")
    return dataclasses.replace(tvg, **{k: getattr(tvg, k)[part] for k in keys})


def _batch(structure, params, names, a):
    """One device with the absorber's parameters `names` scaled by `exp(a)`."""
    changed = {name: jnp.asarray(params[name]).at[1].mul(jnp.exp(a[j]))
               for j, name in enumerate(names)}  # fmt: skip
    return jax.tree_util.tree_map(lambda v: v[None], device_tree(structure, {**params, **changed}))


def _held(state):
    """A state as data: its values without their derivatives."""
    return dataclasses.replace(state, **{f.name: jax.lax.stop_gradient(getattr(state, f.name))
                                         for f in dataclasses.fields(state)})  # fmt: skip


@pytest.mark.parametrize(("case", "count", "k", "names", "ions", "vint"), SPLITS)
def test_a_split_transients_derivatives_are_the_unsplit_ones(case, count, k, names, ions,
                                                             vint) -> None:  # fmt: skip
    """`jax.jacfwd` of the currents (at the open circuit: the voltages) after step `k` in two
    parameters: from the unsplit transient, and from the transient that goes on from the
    first part's last state, which carries the parameters' derivatives up to there. The same
    to 1e-6 of the largest; with the state held as data the derivatives are others."""
    setup = read_setup(DATA / case / "simulation_setup.txt")
    structure, params = device_parameters(setup)
    tvg = _steps(read_tvg(setup), slice(0, count))
    first, rest = _steps(tvg, slice(0, k + 1)), _steps(tvg, slice(k + 1, None))
    kw = {"ions": ions, "vint": vint, "tol": 1e-12}

    def out(r):
        assert r.converged.shape[1] > 0
        return jnp.where(r.converged[0], r.V_ext[0] if vint else r.J_ext[0], jnp.nan)

    def unsplit(a):
        return out(solve_transient(_batch(structure, params, names, a), tvg, **kw))[k + 1 :]

    def split(a, hold=False):
        batch = _batch(structure, params, names, a)
        state = solve_transient(batch, first, **kw).final
        return out(solve_transient(batch, rest, initial=_held(state) if hold else state, **kw))

    a0 = jnp.zeros(2)
    whole = np.asarray(jax.jacfwd(unsplit)(a0))
    parts = np.asarray(jax.jacfwd(split)(a0))
    assert np.all(np.isfinite(whole)) and whole.shape == (count - k - 1, 2)
    scale = np.max(np.abs(whole), axis=0)
    assert np.all(scale > 0)
    np.testing.assert_allclose(parts / scale, whole / scale, rtol=0, atol=1e-6)
    cut = np.asarray(jax.jacfwd(lambda a: split(a, hold=True))(a0))
    assert np.max(np.abs(cut - whole) / scale) > 1e-2


def test_the_derivatives_go_on_from_a_steps_state_of_the_profiles() -> None:
    """As from `final`, from `state(k)` of a run with its profiles."""
    case, count, k, names, ions, vint = SPLITS[0]
    setup = read_setup(DATA / case / "simulation_setup.txt")
    structure, params = device_parameters(setup)
    tvg = _steps(read_tvg(setup), slice(0, count))
    rest = _steps(tvg, slice(k + 1, None))
    kw = {"ions": ions, "vint": vint, "tol": 1e-12}

    def both(a):
        batch = _batch(structure, params, names, a)
        whole = solve_transient(batch, tvg, profiles=True, **kw)
        on = solve_transient(batch, rest, initial=whole.state(k), **kw)
        return whole.J_ext[0, k + 1 :], on.J_ext[0]

    whole, on = (np.asarray(j) for j in jax.jacfwd(both)(jnp.zeros(2)))
    scale = np.max(np.abs(whole), axis=0)
    np.testing.assert_allclose(on / scale, whole / scale, rtol=0, atol=1e-6)


DELAY = np.geomspace(1e-9, 3e-6, 14)  # s: the light off, the open circuit decaying
RAMP = np.linspace(0.0, 6e-5, 31)[1:]  # s: 2 V towards reverse bias in 60 µs
LAST_OC = len(DELAY)


def _celiv_setup():
    """`zimt_tpv_light` with a series resistance of 6e-4 Ω m² (60 Ω on 0.1 cm²)."""
    texts = {f.name: f.read_text() for f in (DATA / "zimt_tpv_light").iterdir() if f.is_file()}
    name = "simulation_setup.txt"
    texts[name], n = re.subn(r"^R_series\s*=\s*\S+", "R_series = 6e-4", texts[name], flags=re.M)
    assert n == 1
    return setup_from_texts(texts)


def _celiv(stretch=0.0, steeper=0.0, xp=np):
    """Light on at the open circuit, off for a delay, then a ramp relative to the last
    open-circuit voltage; the delay's times scaled by `exp(stretch)`, the ramp's slope by
    `exp(steeper)` (with `xp=jnp` both may be traced)."""
    delay = DELAY * xp.exp(stretch)
    t = xp.concatenate([xp.zeros(1), delay, delay[-1] + RAMP])
    n = len(DELAY) + len(RAMP) + 1
    oc = np.arange(n) <= LAST_OC
    V = xp.concatenate([xp.zeros(LAST_OC + 1), -(2.0 / 6e-5) * xp.exp(steeper) * RAMP])
    return TVG(t=t, Vext=V, oc=oc, G_frac=np.where(np.arange(n) == 0, 1.0, 0.0),
               track=np.zeros(n, int), dti=np.zeros(n), relative=~oc)  # fmt: skip


def test_a_relative_ramp_from_a_state_has_the_unsplit_ones_derivative() -> None:
    """A photo-CELIV split after its delay: the ramp alone, relative, goes on from the state at
    the open circuit, whose external voltage is its reference. The ramp's current
    differentiated in the absorber's trap density is the unsplit protocol's, through the state
    and through the reference voltage."""
    structure, params = device_parameters(_celiv_setup())
    tvg = _celiv()
    first, rest = _steps(tvg, slice(0, LAST_OC + 1)), _steps(tvg, slice(LAST_OC + 1, None))
    first = dataclasses.replace(first, relative=None)
    rest = dataclasses.replace(rest, relative=np.ones(len(RAMP), bool))
    kw = {"ions": False, "vint": True, "tol": 1e-12}

    def both(a):
        batch = _batch(structure, params, ("N_t_bulk",), a[None])
        whole = solve_transient(batch, tvg, **kw).J_ext[0, LAST_OC + 1 :]
        state = solve_transient(batch, first, **kw).final
        return whole, solve_transient(batch, rest, initial=state, **kw).J_ext[0]

    (_, _), (whole, on) = jax.jvp(both, (jnp.asarray(0.0),), (jnp.asarray(1.0),))
    whole, on = np.asarray(whole), np.asarray(on)
    assert np.max(np.abs(whole)) > 0
    np.testing.assert_allclose(on, whole, rtol=0, atol=1e-6 * np.max(np.abs(whole)))


def test_the_gradient_in_a_pulses_height_is_finite_differences() -> None:
    """The photovoltage after a light pulse, its steps' `G_frac` a JAX array: differentiated in
    the pulse's height by `jax.jvp` against central differences. The device is not traced
    (`ions` and `vint` are read from it); a traced `G_frac` gives JAX arrays, and JAX arrays
    that are not traced the transient of the NumPy arrays, to the bit, as NumPy arrays."""
    setup = read_setup(DATA / "zimt_tpv_light" / "simulation_setup.txt")
    tvg = _steps(read_tvg(setup), slice(0, 60))
    batch = prepare([build_device(setup)])
    pulse = tvg.G_frac > 1.0
    assert pulse.any() and not pulse.all()
    w = jnp.asarray(np.random.default_rng(5).normal(size=len(tvg.t)))

    def steps(height):
        return dataclasses.replace(tvg, G_frac=jnp.where(pulse, 1.0 + height, 1.0))

    def loss(height):
        r = solve_transient(batch, steps(height), tol=1e-12)
        assert isinstance(r.V_ext, jax.Array) == isinstance(height, jax.core.Tracer)
        return jnp.sum(w * jnp.where(r.converged[0], r.V_ext[0], 0.0))

    _, by_jvp = jax.jvp(loss, (0.2,), (1.0,))
    h = 1e-3
    fd = (float(loss(0.2 + h)) - float(loss(0.2 - h))) / (2 * h)
    assert abs(fd) > 0 and abs(float(by_jvp) - fd) < 1e-5 * abs(fd)
    plain = solve_transient(batch, tvg)
    as_jax = solve_transient(batch, dataclasses.replace(
        tvg, t=jnp.asarray(tvg.t), G_frac=jnp.asarray(tvg.G_frac)))  # fmt: skip
    assert isinstance(as_jax.V_ext, np.ndarray)
    assert np.array_equal(as_jax.V_ext, plain.V_ext) and np.array_equal(as_jax.J, plain.J)


def test_the_gradient_in_times_and_voltages_is_finite_differences() -> None:
    """A photo-CELIV whose delay and whose ramp's slope are traced (`TVG.t` and `Vext` JAX
    arrays): the ramp's current differentiated in the delay's length and in the slope, by
    `jax.jvp` against central differences."""
    batch = prepare([build_device(_celiv_setup())])
    w = jnp.asarray(np.random.default_rng(6).normal(size=len(RAMP)))

    def loss(stretch, steeper):
        r = solve_transient(batch, _celiv(stretch, steeper, jnp), tol=1e-12)
        return jnp.sum(w * jnp.where(r.converged[0], r.J_ext[0], 0.0)[LAST_OC + 1 :])

    h = 1e-3
    for k in range(2):
        tangent = tuple(float(j == k) for j in range(2))
        _, by_jvp = jax.jvp(loss, (0.0, 0.0), tangent)
        fd = (float(loss(*(h * v for v in tangent)))
              - float(loss(*(-h * v for v in tangent)))) / (2 * h)  # fmt: skip
        assert abs(fd) > 0 and abs(float(by_jvp) - fd) < 1e-4 * abs(fd), k
