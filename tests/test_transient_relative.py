"""A step's voltage relative to the last open-circuit step's (`TVG.relative`, jaxdd's): a ramp
from the voltage the device has reached, as a photo-CELIV's after its delay. The same steps as
with that voltage written out; differentiable in the device's parameters through it; in a batch,
from a state, and in a `tVGFile` (`oc+0.1`, `oc-0.5`)."""

import dataclasses
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxdd.batch import device_tree, prepare
from jaxdd.device import build_device, device_parameters
from jaxdd.simss_input import TVG, read_tvg, setup_from_texts
from jaxdd.transient import solve_transient

DATA = Path(__file__).parent / "data"
CASE = "zimt_tpv_light"
DELAY = np.geomspace(1e-9, 3e-6, 14)  # s: the light off, the open circuit decaying
RAMP = np.linspace(0.0, 6e-5, 31)[1:]  # s: 2 V towards reverse bias in 60 µs
LAST_OC = len(DELAY)  # the last open-circuit step


def setup(**edits):
    """The case with a series resistance of 6e-4 Ω m² (60 Ω on 0.1 cm²), `edits` to its setup."""
    texts = {f.name: f.read_text() for f in (DATA / CASE).iterdir() if f.is_file()}
    for key, v in ({"R_series": "6e-4"} | edits).items():
        name = "simulation_setup.txt"
        texts[name], k = re.subn(rf"^{key}\s*=\s*\S+", f"{key} = {v}", texts[name], flags=re.M)
        assert k == 1, key
    return setup_from_texts(texts)


def celiv(relative=True, reference=0.0, slope=2.0 / 6e-5):
    """Light on at the open circuit, off for the delay, then the ramp: relative to the last
    open-circuit voltage, or from `reference` written out."""
    t = np.concatenate([[0.0], DELAY, DELAY[-1] + RAMP])
    n = len(t)
    oc = np.arange(n) <= LAST_OC
    V = np.full(n, np.nan)
    V[~oc] = (0.0 if relative else reference) - slope * RAMP
    return TVG(t=t, Vext=V, oc=oc, G_frac=np.where(np.arange(n) == 0, 1.0, 0.0),
               track=np.zeros(n, int), dti=np.concatenate([[0.0], 1.0 / np.diff(t)]),
               relative=~oc if relative else None)  # fmt: skip


@pytest.fixture(scope="module")
def batch():
    return prepare([build_device(setup())])


@pytest.fixture(scope="module")
def ramped(batch):
    r = solve_transient(batch, celiv())
    assert r.converged.all()
    return r


def test_a_relative_ramp_starts_from_the_open_circuits_voltage(batch, ramped) -> None:
    """The open circuit decays over the delay; the ramp's external voltages are the last
    open-circuit voltage less the ramp, and the steps those of that voltage written out."""
    V_oc = ramped.V_ext[0, : LAST_OC + 1]
    assert V_oc[0] > 1.0 and V_oc[-1] < V_oc[0] - 0.1  # it has decayed by then
    assert np.max(np.abs(ramped.J_ext[0, : LAST_OC + 1])) < 1e-6
    np.testing.assert_allclose(ramped.V_ext[0, LAST_OC + 1 :], V_oc[-1] - 2.0 * RAMP / 6e-5,
                               rtol=0, atol=1e-9)  # fmt: skip
    written = solve_transient(batch, celiv(relative=False, reference=V_oc[-1]))
    scale = np.max(np.abs(ramped.J_ext))
    assert scale > 1.0  # the ramp's displacement and extraction current, A/m²
    np.testing.assert_allclose(written.J_ext, ramped.J_ext, rtol=0, atol=1e-9 * scale)
    np.testing.assert_allclose(written.V_int, ramped.V_int, rtol=0, atol=1e-9)


def test_no_relative_step_is_the_transient_without(batch) -> None:
    """`relative` all false is `relative` None, to the bit."""
    tvg = celiv(relative=False, reference=0.8)
    a = solve_transient(batch, tvg)
    b = solve_transient(batch, dataclasses.replace(tvg, relative=np.zeros(len(tvg.t), bool)))
    assert np.array_equal(a.J_ext, b.J_ext) and np.array_equal(a.V_int, b.V_int)


def test_the_gradient_reaches_the_ramp_through_the_open_circuits_voltage() -> None:
    """The ramp's current differentiated in the absorber's trap density and hole mobility,
    forward tangents carried from step to step and through the reference voltage, against
    central finite differences of the whole protocol; with the reference written out (held
    while the parameter moves) the derivative is another."""
    structure, params = device_parameters(setup())
    w = jnp.asarray(np.random.default_rng(2).normal(size=len(RAMP)))

    def loss(a, tvg, name):
        value = jnp.asarray(params[name]).at[1].mul(jnp.exp(a))
        tree = device_tree(structure, dict(params, **{name: value}))
        batch = jax.tree_util.tree_map(lambda v: v[None], tree)
        r = solve_transient(batch, tvg, ions=False, vint=True, tol=1e-12)
        J = jnp.where(r.converged[0], r.J_ext[0], 0.0)
        return jnp.sum(w * J[LAST_OC + 1 :]), r.V_ext[0, LAST_OC]

    for name in ("N_t_bulk", "mu_p"):
        (_, V_oc), (by_jvp, dV_oc) = jax.jvp(lambda a, name=name: loss(a, celiv(), name),
                                             (0.0,), (1.0,))  # fmt: skip
        h = 1e-3
        fd = (float(loss(h, celiv(), name)[0]) - float(loss(-h, celiv(), name)[0])) / (2 * h)
        assert abs(fd) > 0 and abs(float(by_jvp) - fd) < 1e-4 * abs(fd), name
        held = celiv(relative=False, reference=float(V_oc))
        _, (by_held, _) = jax.jvp(lambda a, name=name, held=held: loss(a, held, name),
                                  (0.0,), (1.0,))  # fmt: skip
        if name == "N_t_bulk":  # it moves the open-circuit voltage, and so the ramp
            assert abs(float(dV_oc)) > 1e-4
            assert abs(float(by_held) - float(by_jvp)) > 1e-2 * abs(float(by_jvp))


def test_a_batch_takes_relative_and_written_steps(batch, ramped) -> None:
    """Two devices with steps of their own, one's ramp relative and the other's written out
    from another voltage: each as alone."""
    other = celiv(relative=False, reference=0.5)
    alone = solve_transient(batch, other)
    two = solve_transient(prepare([build_device(setup())] * 2), [celiv(), other])
    scale = np.max(np.abs(ramped.J_ext))
    np.testing.assert_allclose(two.J_ext[0], ramped.J_ext[0], rtol=0, atol=1e-9 * scale)
    np.testing.assert_allclose(two.J_ext[1], alone.J_ext[0], rtol=0, atol=1e-9 * scale)
    np.testing.assert_allclose(two.V_ext[0, LAST_OC + 1 :], ramped.V_ext[0, LAST_OC + 1 :],
                               rtol=0, atol=1e-9)  # fmt: skip


def test_from_a_state_the_reference_is_the_states_voltage(batch, ramped) -> None:
    """The protocol split after the delay: the ramp alone, relative, goes on from the state at
    the open circuit as the unsplit one's does."""
    whole = celiv()

    def part(sl, relative):
        fields = {k: getattr(whole, k)[sl] for k in ("t", "Vext", "oc", "G_frac", "track", "dti")}
        return dataclasses.replace(whole, **fields, relative=relative)

    first = solve_transient(batch, part(slice(0, LAST_OC + 1), None))
    rest = solve_transient(batch, part(slice(LAST_OC + 1, None), np.ones(len(RAMP), bool)),
                           initial=first.final)  # fmt: skip
    scale = np.max(np.abs(ramped.J_ext))
    np.testing.assert_allclose(rest.J_ext[0], ramped.J_ext[0, LAST_OC + 1 :], rtol=0,
                               atol=1e-8 * scale)  # fmt: skip
    np.testing.assert_allclose(rest.V_ext[0], ramped.V_ext[0, LAST_OC + 1 :], rtol=0, atol=1e-9)


def test_a_tvg_file_writes_a_relative_voltage_after_oc() -> None:
    """`oc-0.5`, `oc+0` in a `tVGFile`'s voltage column: that many volts from the last
    open-circuit step's; `oc` alone the open circuit as before; refused before any."""
    lines = ["t Vext G_frac Track", "0 oc 1 0", "1e-7 oc 0 0", "2e-7 oc+0 0 0", "3e-7 OC-0.5 0 0",
             "4e-7 0.2 0 0"]  # fmt: skip

    def tvg(rows):
        files = {f.name: f.read_text() for f in (DATA / CASE).iterdir() if f.is_file()}
        return read_tvg(setup_from_texts(files | {"tVG.txt": "\n".join(rows) + "\n"}))

    t = tvg(lines)
    assert t.oc.tolist() == [True, True, False, False, False]
    assert t.relative.tolist() == [False, False, True, True, False]
    np.testing.assert_array_equal(t.Vext[2:], [0.0, -0.5, 0.2])
    assert tvg(lines[:3]).relative is None  # none relative: ZimT's file as before
    with pytest.raises(ValueError, match="needs an open-circuit step before it"):
        tvg([lines[0], "0 0.5 1 0", "1e-7 oc-0.1 1 0"])
    with pytest.raises(ValueError, match="offending line"):
        tvg([lines[0], "0 oc 1 0", "1e-7 oc0.1 1 0"])


def test_relative_steps_are_checked(batch) -> None:
    """Refused before any solve: a step both at the open circuit and relative, and a relative
    step with neither an open-circuit step nor a state before it."""
    tvg = celiv()
    with pytest.raises(ValueError, match="not both"):
        solve_transient(batch, dataclasses.replace(tvg, relative=np.ones(len(tvg.t), bool)))
    closed = dataclasses.replace(tvg, oc=np.zeros(len(tvg.t), bool),
                                 Vext=np.nan_to_num(tvg.Vext))  # fmt: skip
    with pytest.raises(ValueError, match="needs an open-circuit step"):
        solve_transient(batch, closed)
