"""A second generation profile in time (jaxdd's): the setup's `genProfile2` (a file, or `calc`
with `spectrum2`) is another light's profile on the device (`Device.G2`), and a transient's
steps scale it by their own factor (`TVG.G2_frac`), added to the first profile at `G_frac`: a
pulse of another wavelength on a bias light."""

import dataclasses
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxdd.batch import device_tree, prepare
from jaxdd.device import build_device, device_parameters
from jaxdd.simss_input import read_tvg, setup_from_texts
from jaxdd.transient import solve_transient

DATA = Path(__file__).parent / "data"


def texts(case: str, setup: dict | None = None, layer: dict | None = None, **files) -> dict:
    """The case's files as texts: `setup` keys set in (or added to) its setup file, `layer`
    keys set in its absorber's file, `files` added (their names with `__` for the dot)."""
    out = {f.name: f.read_text() for f in (DATA / case).iterdir() if f.is_file()}
    for name, values in (("simulation_setup.txt", setup), ("L2_parameters.txt", layer)):
        for key, v in (values or {}).items():
            out[name], n = re.subn(rf"^{key}\s*=\s*\S+", f"{key} = {v}", out[name], flags=re.M)
            if n == 0:
                out[name] += f"{key} = {v}\n"
    out.update({name.replace("__", "."): text for name, text in files.items()})
    return out


def steps(tvg, part, **fields):
    keys = ("t", "Vext", "oc", "G_frac", "track", "dti")
    return dataclasses.replace(tvg, **{k: getattr(tvg, k)[part] for k in keys}, **fields)


def other_profile(case: str) -> str:
    """The case's profile mirrored and halved: most light at the back."""
    table = np.loadtxt(DATA / case / "generation_profile.txt", skiprows=1)
    rows = (f"{x:.9e} {g:.9e}" for x, g in zip(table[:, 0], 0.5 * table[::-1, 1], strict=True))
    return "x G_ehp\n" + "\n".join(rows) + "\n"


def test_without_a_second_profile_there_is_none() -> None:
    """SIMsalabim's input: no second profile on the device or in the batch, no factor in the
    steps; a factor given for such a batch is refused."""
    setup = setup_from_texts(texts("zimt_tpv_light"))
    dev, tvg = build_device(setup), read_tvg(setup)
    batch = prepare([dev])
    assert dev.G2 is None and "G2" not in batch["s"] and tvg.G2_frac is None
    assert device_parameters(setup)[0].gen2_mode == "none"
    with pytest.raises(ValueError, match="no second generation profile"):
        solve_transient(batch, dataclasses.replace(tvg, G2_frac=np.zeros(len(tvg.t))))


#: Case, edits to the absorber's file, and how the steps' `G_frac` is shared between the two
#: profiles (the first's share constant or proportional): the light switched on at short
#: circuit; a pulse on a bias light at the open circuit; and the light switched on with
#: field-dependent generation (Braun's dissociation acts on both profiles).
SHARED = [
    ("zimt_photo_light", {}, lambda g: (0.3 * g, 0.7 * g)),
    ("zimt_tpv_light", {}, lambda g: (np.ones_like(g), g - 1.0)),
    ("zimt_photo_light", {"fieldDepG": 1, "P0": 0.3}, lambda g: (0.3 * g, 0.7 * g)),
]


@pytest.mark.parametrize(("case", "layer", "share"), SHARED)
def test_the_same_profile_twice_is_its_factors_sum(case, layer, share) -> None:
    """With the device's own profile as its second one, steps that share `G_frac` between the
    two factors give the transient of the one profile at `G_frac`: currents and voltages to
    1e-9 of their scale, in the residual and in the terminal current alike."""
    one = setup_from_texts(texts(case, layer=layer))
    two = setup_from_texts(texts(case, {"genProfile2": "generation_profile.txt"}, layer))
    tvg = steps(read_tvg(one), slice(0, 60))
    first, second = share(tvg.G_frac)
    assert np.any(second != 0)
    dev = build_device(two)
    assert np.array_equal(dev.G2, dev.G) and np.array_equal(dev.G, build_device(one).G)
    ref = solve_transient(prepare([build_device(one)]), tvg, tol=1e-12)
    got = solve_transient(prepare([dev]), dataclasses.replace(tvg, G_frac=first, G2_frac=second),
                          tol=1e-12)  # fmt: skip
    assert ref.converged.all() and got.converged.all()
    # A/m²; at the open circuit there is no current, and the pulse shows in the voltage
    scale = max(np.max(np.abs(ref.J_ext)) + np.max(np.abs(ref.J)), 1.0)
    assert np.ptp(ref.V_int) > 1e-4 if tvg.oc.any() else scale > 2.0
    np.testing.assert_allclose(got.J_ext, ref.J_ext, rtol=0, atol=1e-9 * scale)
    np.testing.assert_allclose(got.J, ref.J, rtol=0, atol=1e-9 * scale)
    np.testing.assert_allclose(got.V_int, ref.V_int, rtol=0, atol=1e-9)
    for name in ("Jphoto", "Jdir"):
        columns = {k: v for k, v in ref.columns.items() if k.startswith(name)}
        for k, v in columns.items():
            np.testing.assert_allclose(got.columns[k], v, rtol=0, atol=1e-9 * scale, err_msg=k)


def test_the_second_profile_alone_is_a_device_of_that_profile() -> None:
    """Another profile as the second (mirrored and halved): with the first one dark and the
    second switched on, the transient is that of a device whose own profile it is; with both
    on, another."""
    case = "zimt_photo_light"
    mirrored = other_profile(case)
    two = setup_from_texts(texts(case, {"genProfile2": "second.txt"}, second__txt=mirrored))
    own = setup_from_texts(texts(case, {"genProfile": "second.txt"}, second__txt=mirrored))
    tvg = steps(read_tvg(two), slice(0, 60))
    dev, ref_dev = build_device(two), build_device(own)
    assert np.array_equal(dev.G2, ref_dev.G) and not np.array_equal(dev.G2, dev.G)
    ref = solve_transient(prepare([ref_dev]), tvg, tol=1e-12)
    dark = np.zeros(len(tvg.t))
    second_alone = dataclasses.replace(tvg, G_frac=dark, G2_frac=tvg.G_frac)
    got = solve_transient(prepare([dev]), second_alone, tol=1e-12)
    scale = np.max(np.abs(ref.J_ext))
    assert scale > 1.0 and ref.converged.all() and got.converged.all()
    np.testing.assert_allclose(got.J_ext, ref.J_ext, rtol=0, atol=1e-9 * scale)
    both = solve_transient(prepare([dev]), dataclasses.replace(tvg, G2_frac=tvg.G_frac))
    assert np.max(np.abs(both.J_ext - ref.J_ext)) > 0.5 * scale


def _led(centre: float = 5.32e-7, width: float = 1.0e-8) -> str:
    lam = np.arange(3.0e-7, 9.0e-7 + 1e-12, 1e-9)
    rows = (f"{x:.6e} {2e9 * np.exp(-0.5 * ((x - centre) / width) ** 2):.9e}" for x in lam)
    return "lambda I\n" + "\n".join(rows) + "\n"


def test_a_computed_second_profile_is_the_stacks_under_the_second_spectrum() -> None:
    """`genProfile2 = calc` with `spectrum2`: the transfer-matrix profile of the same stack
    under the second light, as a device whose own spectrum it is has it; `spectrum2` is a
    parameter, and the profile built in JAX is the same. Without the stack or the spectrum it
    is refused."""
    case = "pin_calc_light"
    two = setup_from_texts(texts(case, {"genProfile2": "calc", "spectrum2": "led.txt"},
                                 led__txt=_led()))  # fmt: skip
    own = setup_from_texts(texts(case, {"spectrum": "led.txt"}, led__txt=_led()))
    dev, ref = build_device(two), build_device(own)
    assert np.max(ref.G) > 0 and np.array_equal(dev.G2, ref.G)
    assert np.array_equal(dev.G, build_device(setup_from_texts(texts(case))).G)
    structure, params = device_parameters(two)
    assert structure.gen2_mode == "calc"
    assert params["spectrum2"].shape == structure.optics["lambdas"].shape
    tree = device_tree(structure, params)
    np.testing.assert_allclose(np.asarray(tree["s"]["G2"]), ref.G[1:-1], rtol=0,
                               atol=1e-12 * np.max(ref.G))  # fmt: skip
    brighter = device_tree(structure, dict(params, spectrum2=2.0 * params["spectrum2"]))
    np.testing.assert_allclose(np.asarray(brighter["s"]["G2"]), 2.0 * np.asarray(tree["s"]["G2"]),
                               rtol=1e-13)  # fmt: skip
    with pytest.raises(ValueError, match="spectrum2"):
        device_parameters(setup_from_texts(texts(case, {"genProfile2": "calc"})))
    with pytest.raises(ValueError, match="genProfile = calc"):
        keys = {"genProfile2": "calc", "spectrum2": "led.txt"}
        device_parameters(setup_from_texts(texts("zimt_photo_light", keys, led__txt=_led())))


def test_the_current_scale_takes_both_profiles() -> None:
    """The device's current scale is the generation current of both profiles at factor 1:
    with its own profile as the second, twice the one profile's."""
    case = "zimt_photo_light"
    one = prepare([build_device(setup_from_texts(texts(case)))])
    two = prepare([build_device(setup_from_texts(
        texts(case, {"genProfile2": "generation_profile.txt"})))])  # fmt: skip
    assert float(one["J_scale"][0]) > 100.0
    np.testing.assert_allclose(np.asarray(two["J_scale"]), 2.0 * np.asarray(one["J_scale"]),
                               rtol=1e-13)  # fmt: skip


def test_a_batch_takes_devices_with_and_without_a_second_profile() -> None:
    """One batch, each device with its own steps: one with a second profile and its factor, one
    without either. Each as alone."""
    case = "zimt_tpv_light"
    two = build_device(setup_from_texts(
        texts(case, {"genProfile2": "second.txt"}, second__txt=other_profile(case))))  # fmt: skip
    plain = build_device(setup_from_texts(texts(case)))
    tvg = steps(read_tvg(setup_from_texts(texts(case))), slice(0, 50))
    pulsed = dataclasses.replace(tvg, G_frac=np.ones(len(tvg.t)), G2_frac=tvg.G_frac - 1.0)
    alone = [solve_transient(prepare([two]), pulsed), solve_transient(prepare([plain]), tvg)]
    batch = prepare([two, plain])
    assert not np.any(np.asarray(batch["s"]["G2"][1]))
    both = solve_transient(batch, [pulsed, tvg])
    for k, r in enumerate(alone):
        np.testing.assert_allclose(both.V_ext[k], r.V_ext[0], rtol=0, atol=1e-9)
    assert np.max(np.abs(alone[0].V_ext - alone[1].V_ext)) > 1e-5  # the pulses differ


def test_the_gradients_in_the_second_profile_are_finite_differences() -> None:
    """A pulse of the second light on a bias light at the open circuit: the photovoltage
    differentiated in the pulse's height (`G2_frac` a JAX array, the device not traced) and in
    the second profile's strength (its file's values, through `device_tree`), by `jax.jvp`
    against central differences."""
    case = "zimt_tpv_light"
    setup = setup_from_texts(texts(case, {"genProfile2": "second.txt"},
                                   second__txt=other_profile(case)))  # fmt: skip
    tvg = steps(read_tvg(setup), slice(0, 60))
    pulse = tvg.G_frac > 1.0
    bias = dataclasses.replace(tvg, G_frac=np.ones(len(tvg.t)))
    w = jnp.asarray(np.random.default_rng(7).normal(size=len(tvg.t)))
    batch = prepare([build_device(setup)])
    structure, params = device_parameters(setup)

    def by_height(height):
        r = solve_transient(batch, dataclasses.replace(
            bias, G2_frac=jnp.where(pulse, height, 0.0)), tol=1e-12)  # fmt: skip
        return jnp.sum(w * jnp.where(r.converged[0], r.V_ext[0], 0.0))

    def by_strength(a):
        tree = device_tree(structure, dict(params, gen2_G=params["gen2_G"] * jnp.exp(a)))
        traced = jax.tree_util.tree_map(lambda v: v[None], tree)
        r = solve_transient(traced, dataclasses.replace(bias, G2_frac=np.where(pulse, 0.4, 0.0)),
                            ions=False, vint=True, tol=1e-12)  # fmt: skip
        return jnp.sum(w * jnp.where(r.converged[0], r.V_ext[0], 0.0))

    h = 1e-3
    for f, x0 in ((by_height, 0.4), (by_strength, 0.0)):
        _, by_jvp = jax.jvp(f, (x0,), (1.0,))
        fd = (float(f(x0 + h)) - float(f(x0 - h))) / (2 * h)
        assert abs(fd) > 0 and abs(float(by_jvp) - fd) < 1e-5 * abs(fd), f.__name__


def test_a_tvg_file_names_the_second_factor_in_its_header() -> None:
    """A fifth column is the second profile's factor where the header names it `G2_frac`;
    without the word it is ignored as before, and a step without its value is refused."""
    rows = ["0 0 1 0 0", "1e-9 0 1 0 0.5", "2e-9 0 1 0 0.25"]

    def tvg(header, lines):
        files = texts("zimt_photo_light")
        return read_tvg(setup_from_texts(files | {"tVG.txt": "\n".join([header, *lines]) + "\n"}))

    named = tvg("t Vext G_frac Track G2_frac", rows)
    assert named.G2_frac.tolist() == [0.0, 0.5, 0.25] and named.G_frac.tolist() == [1.0] * 3
    assert tvg("t Vext G_frac Track", rows).G2_frac is None
    assert tvg("t Vext G_frac Track comment", rows).G2_frac is None
    with pytest.raises(ValueError, match="offending line"):
        tvg("t Vext G_frac Track G2_frac", [rows[0], "1e-9 0 1 0"])
