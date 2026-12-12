"""Trap levels with their own types (`device.TRAP_FILE_TYPE`: a trap file's optional last column
`type`, jaxdd's): the layer's where the file does not give them, to the bit; a level's own where
it does, a charged level beside a neutral one in the same layer, in the steady state, the batch,
in time and in the impedance."""

import dataclasses
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxdd.batch import device_tree, prepare, solve_batch
from jaxdd.constants import EPS_0, K_B, Q
from jaxdd.device import build_device, device_parameters
from jaxdd.impedance import solve_impedance
from jaxdd.simss_input import read_tvg, setup_from_texts
from jaxdd.solver import solve_jv, solve_state
from jaxdd.transient import solve_transient

DATA = Path(__file__).parent / "data"
V = np.array([0.0, 0.4, 0.8, 1.0])
BULK = ((4.5, "1e21"), (4.8, "2e21"), (5.1, "1e21"))  # trapfiles_light's, the layer a donor
INT = ((4.6, "1.5e14"), (5.0, "1.5e14"))  # its first interface's, an acceptor
C_BULK = "5.2070311e-14"
#: A donor, an acceptor and a neutral level in one layer: energy (eV), density (m⁻³), `C_n`,
#: `C_p` (m³/s), type.
MIXED = ((4.6, 3e21, 2e-14, 5e-14, 1), (5.0, 2e21, 5e-14, 1e-14, -1), (4.8, 4e21, 5e-14, 5e-14, 0))


def texts(case, **files):
    """The case's files as texts, `files` replacing some (by name) or editing a layer file
    (`L2_parameters__txt={"key": value}`)."""
    out = {f.name: f.read_text() for f in (DATA / case).iterdir() if f.is_file()}
    for name, new in files.items():
        name = name.replace("__", ".")
        if isinstance(new, dict):
            for key, v in new.items():
                out[name], k = re.subn(rf"^{key}\s*=\s*\S+", f"{key} = {v}", out[name], flags=re.M)
                assert k == 1, key
        else:
            out[name] = new
    return out


def typed(levels, kinds):
    """A trap file with each level's own type (`kinds` one for all, or one per level)."""
    kinds = [kinds] * len(levels) if isinstance(kinds, int) else kinds
    return "E Ntrap type\n" + "".join(
        f"{E} {N} {k}\n" for (E, N), k in zip(levels, kinds, strict=True)
    )


def mixed_file(levels=MIXED):
    return "E Ntrap C_n C_p type\n" + "".join(" ".join(map(str, lv)) + "\n" for lv in levels)


def setup(case="trapfiles_light", **files):
    return setup_from_texts(texts(case, **files))


def device(case="trapfiles_light", **files):
    return build_device(setup(case, **files), grid="simss")


def mixed_setup(levels=MIXED):
    """`bulk_acceptor_light` (no interface traps, no ions) with the absorber's traps from a file
    of levels with their own types."""
    return setup(
        "bulk_acceptor_light",
        L2_parameters__txt={"bulkTrapFile": "bulk_traps.txt", "bulkTrapType": 0},
        bulk_traps__txt=mixed_file(levels),
    )


def test_the_layers_type_written_per_level_is_the_same_device() -> None:
    """A bulk trap file whose levels repeat their layer's type: the same arrays and the same
    curve to the bit. Both files so, the interface's charge now over edges and levels: the same
    curve to round-off; and with the levels' coefficients written before the type."""
    plain = device()
    bulk = device(bulk_traps__txt=typed(BULK, 1))
    assert np.array_equal(bulk.trap_charge, plain.trap_charge)
    assert np.array_equal(bulk.trap_cwe, plain.trap_cwe)
    a, b = solve_jv(plain, V), solve_jv(bulk, V)
    assert a.converged.all() and np.array_equal(b.J, a.J)
    both = device(bulk_traps__txt=typed(BULK, 1), int_traps__txt=typed(INT, -1))
    assert both.interface["charge"].shape == (len(plain.x) - 1, 2)
    assert np.ndim(plain.interface["charge"]) == 1
    np.testing.assert_allclose(solve_jv(both, V).J, a.J, rtol=1e-12, atol=0)
    with_C = "E Ntrap C_n C_p type\n" + "".join(f"{E} {N} {C_BULK} {C_BULK} 1\n" for E, N in BULK)
    np.testing.assert_allclose(solve_jv(device(bulk_traps__txt=with_C), V).J, a.J, rtol=1e-11)


def test_a_levels_type_is_its_own_beside_another() -> None:
    """A donor level beside a neutral one of negligible density is the donor layer's device, a
    neutral level beside a negligible donor the neutral layer's, whatever the layer's own type
    says; half the density a donor and half neutral lies between the two."""
    one = "E Ntrap\n4.8 2e21\n"

    def curve(layer_type, file):
        r = solve_jv(device(L2_parameters__txt={"bulkTrapType": layer_type}, bulk_traps__txt=file),
                     V)  # fmt: skip
        assert r.converged.all()
        return r.J

    donor, neutral = curve(1, one), curve(0, one)
    scale = np.max(np.abs(donor))
    assert np.max(np.abs(donor - neutral)) > 1e-2 * scale  # the charge matters here
    np.testing.assert_allclose(curve(0, "E Ntrap type\n4.8 2e21 1\n4.5 1 0\n"), donor,
                               rtol=0, atol=1e-11 * scale)  # fmt: skip
    np.testing.assert_allclose(curve(1, "E Ntrap type\n4.8 2e21 0\n4.5 1 1\n"), neutral,
                               rtol=0, atol=1e-11 * scale)  # fmt: skip
    half = curve(0, "E Ntrap type\n4.8 1e21 1\n4.8 1e21 0\n")
    lo, hi = np.minimum(donor, neutral), np.maximum(donor, neutral)
    assert np.all((half > lo) & (half < hi))


@pytest.mark.parametrize("Vint", [0.0, 0.9])
def test_the_levels_charge_is_poissons(Vint: float) -> None:
    """A donor, an acceptor and a neutral level in the absorber: from the solved profiles, the
    potential's second difference inside the layer is the charge of the carriers and of each
    level by its own type, `|type|·(cwe − f)·N_t` with the level's occupancy computed here."""
    dev = build_device(mixed_setup(), grid="simss")
    r = solve_state(dev, Vint)
    assert r.converged
    E_c, E_v, N_c, eps, Vt = 4.0, 5.6, 2.2237571e24, 24.1 * EPS_0, K_B * 298.15 / Q
    i = np.flatnonzero((dev.E_c == E_c) & (dev.E_v == E_v))[2:-2]  # clear of the interfaces
    hl, hr = r.x[i] - r.x[i - 1], r.x[i + 1] - r.x[i]
    lap = eps * ((r.V[i + 1] - r.V[i]) / hr - (r.V[i] - r.V[i - 1]) / hl) / (0.5 * (hl + hr))
    n, p = r.n[i], r.p[i]
    trapped = np.zeros_like(n)
    for E, N, C_n, C_p, kind in MIXED:
        nt0, pt0 = N_c * np.exp((E_c - E) / Vt), N_c * np.exp((E - E_v) / Vt)
        f = (C_n * n + C_p * pt0) / (C_n * (n + nt0) + C_p * (p + pt0))
        trapped += abs(kind) * ((kind == 1) - f) * N
    assert np.max(np.abs(trapped)) > 1e21  # most of the layer's charge
    assert np.max(np.abs(lap / Q - (n - p - trapped))) < 1e-7 * np.max(np.abs(trapped))


def test_the_jacobian_with_the_levels_types_is_autodiff() -> None:
    """`_assemble`'s blocks with a charged level beside a neutral one, in the bulk and at an
    interface, are `jax.jacfwd` of its residual, at a perturbed state."""
    from jaxdd import solver as S
    from jaxdd.solver import _assemble, _ion_setup, _stencils, bernoulli

    dev = device(bulk_traps__txt=typed(BULK, [1, 0, -1]), int_traps__txt=typed(INT, [-1, 0]))
    assert np.ndim(dev.interface["cwe"]) == 2
    s = jax.tree_util.tree_map(jnp.asarray, _stencils(dev))
    y0 = S._initial(dev, 0.6)
    NP = len(dev.x) - 2
    noise = np.zeros_like(y0)
    noise[1:-1] = np.random.default_rng(4).normal(0, 1, (NP, 3)) * np.array([dev.Vt, 1.0, 1.0])
    full = jnp.asarray(y0 + noise)
    ion = jax.tree_util.tree_map(jnp.asarray, _ion_setup(dev))
    la, lc = S._point_logs(S._ion_logs(full[:, 0], ion), ion)

    def residual(y):
        return _assemble(full.at[1:-1].set(y), s, dev.Vt, dev.G_frac, la, lc, bernoulli)[0]

    dense = np.asarray(jax.jacfwd(residual)(full[1:-1]))  # NP × 3 × NP × 3
    _, A, B, C, _ = (np.asarray(a) for a in _assemble(full, s, dev.Vt, dev.G_frac, la, lc,
                                                      bernoulli))  # fmt: skip
    i = np.arange(NP)
    rows = np.max(np.abs(dense), axis=(2, 3))[:, :, None]
    for block, shift in ((B, 0), (A[1:], -1), (C[:-1], 1)):
        k = i[max(0, -shift) : NP - max(0, shift)]
        assert np.max(np.abs(block - dense[k, :, k + shift, :]) / rows[k]) < 1e-11


def test_a_batch_takes_devices_with_and_without_their_levels_types() -> None:
    """One batch: levels with their own types in the bulk (with their coefficients), at an
    interface, in both, a trap file without types, and a device without trap files; each
    device's curve as `solve_jv` has it."""
    none = build_device(setup_from_texts(texts("none_light")), grid="simss")
    devices = [
        device(bulk_traps__txt=mixed_file(((4.8, 2e21, 5e-14, 1e-16, 1),
                                           (4.5, 1e21, 5e-14, 5e-14, 0)))),
        device(int_traps__txt=typed(INT, [-1, 0])),
        device(bulk_traps__txt=typed(BULK, [1, 0, -1]), int_traps__txt=typed(INT, [0, 1])),
        device(),
        none,
    ]  # fmt: skip
    J, ok, _ = solve_batch(prepare(devices), V)
    assert np.asarray(ok).all()
    for k, d in enumerate(devices):
        ref = solve_jv(d, V)
        scale = np.max(np.abs(ref.J))
        np.testing.assert_allclose(np.asarray(J[k]), ref.J, rtol=0, atol=1e-7 * scale)


def test_the_gradient_in_a_charged_levels_density_is_finite_differences() -> None:
    """The curve's derivative in the densities of a donor and of a neutral level of one layer,
    through `device_tree` (the device built in JAX as `build_device` builds it) and the
    converged solution, against central finite differences."""
    structure, params = device_parameters(mixed_setup())
    assert structure.bulk_trap_types.tolist()[1] == [1, -1, 0]
    built = prepare([build_device(mixed_setup())])
    tree = jax.tree_util.tree_map(lambda v: v[None], device_tree(structure, params))
    np.testing.assert_array_equal(np.asarray(tree["s"]["tq"]), np.asarray(built["s"]["tq"]))
    np.testing.assert_array_equal(np.asarray(tree["s"]["tcwe"]), np.asarray(built["s"]["tcwe"]))
    voltages = np.round(np.arange(0.0, 1.0 + 1e-9, 0.1), 6)
    w = jnp.asarray(np.random.default_rng(0).normal(size=len(voltages)))
    direction = jnp.array([1.0, 0.0, -0.7])  # the donor up, the neutral level down

    def loss(a):
        N = jnp.asarray(params["bulk_trap_N"]) * jnp.exp(a * direction)
        tree = device_tree(structure, dict(params, bulk_trap_N=N))
        batch = jax.tree_util.tree_map(lambda v: v[None], tree)
        J, ok, _ = solve_batch(batch, voltages)
        return jnp.sum(w * jnp.where(ok[0], J[0], 0.0))

    _, by_jvp = jax.jvp(loss, (0.0,), (1.0,))
    h = 1e-5
    fd = (float(loss(h)) - float(loss(-h))) / (2 * h)
    assert abs(fd) > 0 and abs(float(by_jvp) - fd) < 1e-6 * abs(fd)


def _steps(tvg, count):
    return dataclasses.replace(
        tvg, **{k: getattr(tvg, k)[:count] for k in ("t", "Vext", "oc", "G_frac", "track", "dti")}
    )


def test_in_time_the_layers_type_per_level_is_the_same() -> None:
    """ZimT's trap-file transient with each level's type the layer's: the same steps; and with
    one level of the layer neutral, other ones."""
    case = "zimt_trapfiles_photo_light"
    tvg = _steps(read_tvg(setup_from_texts(texts(case))), 40)
    plain, same, other = (
        device(case),
        device(case, bulk_traps__txt=typed(BULK, 1), int_traps__txt=typed(INT, -1)),
        device(case, bulk_traps__txt=typed(BULK, [1, 0, 1])),
    )
    a, b, c = (solve_transient(prepare([d]), tvg) for d in (plain, same, other))
    assert a.converged.all() and b.converged.all() and c.converged.all()
    scale = np.max(np.abs(a.J))
    np.testing.assert_allclose(b.J, a.J, rtol=0, atol=1e-9 * scale)
    assert np.max(np.abs(c.J - a.J)) > 1e-6 * scale


def test_the_gradient_through_time_in_a_charged_levels_density_is_finite_differences() -> None:
    """A transient's derivative in the density of a donor level beside a neutral and an acceptor
    one, forward tangents carried from step to step, against central finite differences. Their
    step is 1e-3: below it the differences' noise (the steps' round-off, summed with weights of
    both signs) exceeds their truncation, on the layer's own type as with the levels'."""
    case = "zimt_trapfiles_photo_light"
    s = setup(case, bulk_traps__txt=typed(BULK, [1, 0, -1]))
    tvg = _steps(read_tvg(s), 12)
    structure, params = device_parameters(s)
    w = jnp.asarray(np.random.default_rng(1).normal(size=len(tvg.t)))
    direction = jnp.zeros_like(jnp.asarray(params["bulk_trap_N"])).at[1, 0].set(1.0)

    def loss(a):
        N = jnp.asarray(params["bulk_trap_N"]) * jnp.exp(a * direction)
        tree = device_tree(structure, dict(params, bulk_trap_N=N))
        batch = jax.tree_util.tree_map(lambda v: v[None], tree)
        r = solve_transient(batch, tvg, ions=False, vint=False)
        return jnp.sum(w * jnp.where(r.converged[0], r.J[0], 0.0))

    _, by_jvp = jax.jvp(loss, (0.0,), (1.0,))
    h = 1e-3
    fd = (float(loss(h)) - float(loss(-h))) / (2 * h)
    assert abs(fd) > 0 and abs(float(by_jvp) - fd) < 1e-4 * abs(fd)


def test_the_impedance_with_the_layers_type_per_level_is_the_same() -> None:
    """The impedance takes each level's charge by its type: the layer's written per level gives
    the same admittance, one level neutral another."""
    f = [1e2, 1e5, 1e8]
    plain, same, other = (
        solve_impedance(prepare([d]), f, voltage=0.6)
        for d in (device(), device(bulk_traps__txt=typed(BULK, 1), int_traps__txt=typed(INT, -1)),
                  device(bulk_traps__txt=typed(BULK, [1, 0, 1])))
    )  # fmt: skip
    np.testing.assert_allclose(same.Y, plain.Y, rtol=1e-9)
    assert np.max(np.abs(other.Y - plain.Y) / np.abs(plain.Y)) > 1e-4


@pytest.mark.parametrize(("text", "what"), [
    ("E Ntrap type\n4.8 2e21\n", "do not give it"),
    ("E Ntrap type\n4.8 2e21 2\n", "-1 .acceptor., 0 .neutral. or 1 .donor."),
    ("E Ntrap type\n4.8 2e21 0.5\n", "-1 .acceptor., 0 .neutral. or 1 .donor."),
    ("E Ntrap C_n C_p type\n4.8 2e21 1e-14 1e-14\n", "do not give it"),
    ("E Ntrap type C_n C_p\n4.8 2e21 1 1e-14 1e-14\n", "has C_n, C_p out of place"),
    ("E Ntrap C_n type C_p\n4.8 2e21 1e-14 1 1e-14\n", "has C_n, type, C_p out of place"),
    ("E Ntrap type type\n4.8 2e21 1 1\n", "has type out of place"),
])  # fmt: skip
def test_a_trap_files_types_are_checked(text, what) -> None:
    with pytest.raises(ValueError, match=what):
        device(bulk_traps__txt=text)


def test_a_file_without_types_keeps_its_layers() -> None:
    """Without the column the structure holds no types per level, and the layer's type acts on
    every level, as SIMsalabim's."""
    structure, _ = device_parameters(setup())
    assert structure.bulk_trap_types is None and structure.int_trap_types is None
    structure, _ = device_parameters(setup(bulk_traps__txt=typed(BULK, [1, 0, -1])))
    assert structure.bulk_trap_types[1].tolist() == [1, 0, -1]
    assert structure.int_trap_types is None
