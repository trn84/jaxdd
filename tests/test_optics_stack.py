"""The optical stack beyond SIMsalabim's (jaxdd's, `genProfile = calc`): layers that are in the
stack and not in the device (`nkFront`, `L_front`, `nkBack`, `L_back`), the spectrum as a
parameter (`spectrum`), what each layer absorbs per wavelength (`optics.absorptance`) and a
factor on a layer's `k` (`k_scale`)."""

import functools
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxdd import optics
from jaxdd.batch import device_tree, solve_batch
from jaxdd.device import build_device, device_arrays, device_parameters
from jaxdd.simss_input import setup_from_texts

DATA = Path(__file__).parent / "data"
CASE = "pin_calc_light"  # glass | 150 nm ITO | 20 nm C60 | 500 nm perovskite | 10 nm TaTm | Ag
L_C60, L_ABS, L_TATM = 2e-8, 5e-7, 1e-8


def texts(case: str = CASE, **setup_keys) -> dict:
    """The case's files as texts, `setup_keys` added to its setup file."""
    out = {f.name: f.read_text() for f in (DATA / case).iterdir() if f.is_file()}
    out["simulation_setup.txt"] += "".join(f"{k} = {v}\n" for k, v in setup_keys.items())
    return out


def one_layer(front="nk_C60_1.txt", L_front=L_C60, back="nk_TaTm.txt", L_back=L_TATM) -> dict:
    """The case with the perovskite as its only layer, the C60 and the TaTm (neither generates,
    `layerGen = 0`) as optical-only layers before and after it."""
    out = texts(nkFront=front, L_front=L_front, nkBack=back, L_back=L_back)
    setup = re.sub(r"^l1\s*=\s*\S+", "l1 = L2_parameters.txt", out["simulation_setup.txt"],
                   flags=re.M)  # fmt: skip
    out["simulation_setup.txt"] = re.sub(r"^l[23]\s*=.*\n", "", setup, flags=re.M)
    return out


def parts(files: dict):
    return device_parameters(setup_from_texts(files))


def total(st, p):
    return jnp.sum(device_tree(st, p)["G"])


def central(f, x0, h):
    return (float(f(x0 + h)) - float(f(x0 - h))) / (2 * h)


# Optical-only layers


def test_without_optical_only_layers_the_dict_has_none() -> None:
    """SIMsalabim's input: no optical-only layers in the structure, no thicknesses of theirs in
    the dict, and the device's first layer behind the TCO."""
    st, p = parts(texts())
    assert st.optics["first"] == 1 and "L_front" not in p and "L_back" not in p
    assert len(st.optics["L_front"]) == 0 and len(st.optics["L_back"]) == 0
    st, p = parts(texts(nkFront="none", nkBack="none"))
    assert "L_front" not in p and st.optics["n"].shape[0] == 5  # TCO, three layers, electrode


def test_an_optical_only_layer_is_the_layer_that_does_not_generate() -> None:
    """The perovskite alone with the C60 and the TaTm as optical-only layers has, at the same
    places in it, the profile of the three-layer device whose C60 and TaTm are layers with
    `layerGen = 0` (SIMsalabim's way, validated against SimSS): the same media and thicknesses
    in the same order. In NumPy on the three-layer device's points, and the one-layer device
    built in NumPy and in JAX; it solves."""
    three = build_device(setup_from_texts(texts()))
    st3, _ = parts(texts())
    st, p = parts(one_layer())
    assert st.optics["first"] == 2 and p["L_front"].tolist() == [L_C60]
    assert p["L_back"].tolist() == [L_TATM]
    i = np.arange(st3.i0[1], st3.i1[1] + 1)  # the perovskite's points
    G = optics.generation(st.optics, three.x[i] - L_C60, np.zeros(len(i), int), [L_ABS], [True])
    peak = np.max(three.G)
    assert peak > 1e27
    np.testing.assert_allclose(G, three.G[i], rtol=0, atol=1e-13 * peak)
    one = build_device(setup_from_texts(one_layer()))
    assert np.max(one.G) > 0.9 * peak
    np.testing.assert_allclose(np.asarray(device_tree(st, p)["G"]), one.G, rtol=0,
                               atol=1e-12 * peak)  # fmt: skip
    batch = jax.tree_util.tree_map(lambda v: v[None], device_tree(st, p))
    J, ok, _ = solve_batch(batch, jnp.array([0.0, 0.5]))
    assert np.asarray(ok).all() and float(J[0, 0]) < -100.0  # A/m², the photocurrent


def test_an_optical_only_layer_of_no_thickness_changes_nothing() -> None:
    """A second front layer and a second back layer of thickness 0, of other materials: the
    profile of the stack without them, to round-off; and with the thicknesses from the dict."""
    ref = build_device(setup_from_texts(one_layer())).G
    more = one_layer(front="nk_C60_1.txt nk_TaTm.txt", L_front="2e-8 0",
                     back="nk_ITO.txt, nk_TaTm.txt", L_back="0, 1e-8")  # fmt: skip
    got = build_device(setup_from_texts(more)).G
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12 * np.max(ref))
    st, p = parts(more)
    assert st.optics["first"] == 3 and p["L_back"].tolist() == [0.0, 1e-8]
    thick = device_arrays(st, dict(p, L_front=np.array([2e-8, 3e-8]))).G
    assert np.max(np.abs(thick - ref)) > 1e-2 * np.max(ref)  # 30 nm of it does change it


def test_the_gradient_in_an_optical_only_thickness_is_finite_differences() -> None:
    """The generated total differentiated in the front's and in the back's thickness, which
    move the optics and not the grid, by `jax.jvp` against central differences (0.01 nm)."""
    st, p = parts(one_layer())
    for name in ("L_front", "L_back"):
        x0 = float(p[name][0])

        def f(v, name=name):
            return total(st, dict(p, **{name: jnp.array([v])}))

        _, by_jvp = jax.jvp(f, (x0,), (1.0,))
        fd = central(f, x0, 1e-11)
        assert abs(fd) > 0 and abs(float(by_jvp) - fd) < 1e-6 * abs(fd), name


@pytest.mark.parametrize(("keys", "what"), [
    ({"nkFront": "nk_C60_1.txt"}, "nkFront names 1 n,k files, L_front gives 0"),
    ({"nkBack": "nk_TaTm.txt", "L_back": "1e-8 2e-8"}, "nkBack names 1 n,k files"),
    ({"nkFront": "nk_C60_1.txt", "L_front": "-1e-9"}, "L_front must not be negative"),
])  # fmt: skip
def test_optical_only_layers_are_checked(keys, what) -> None:
    with pytest.raises(ValueError, match=what):
        parts(texts(**keys))


# The spectrum as a parameter


def test_the_setups_spectrum_as_a_parameter_is_the_same_device() -> None:
    """The dict carries the setup's spectrum on the structure's wavelengths; with it or
    without the key the device is the same to the bit: in NumPy, in JAX eagerly, and with the
    spectrum traced under `jit` and under `vmap` (the stored weights are taken where a traced
    spectrum is the setup's)."""
    st, p = parts(texts())
    assert np.array_equal(p["spectrum"], st.optics["AM"])
    assert p["spectrum"].shape == st.optics["lambdas"].shape
    without = {k: v for k, v in p.items() if k != "spectrum"}
    assert np.array_equal(device_arrays(st, p).G, device_arrays(st, without).G)
    for q in (p, dict(p, spectrum=jnp.asarray(p["spectrum"]))):
        assert np.array_equal(np.asarray(device_tree(st, q)["G"]),
                              np.asarray(device_tree(st, without)["G"]))  # fmt: skip
    L, AM = jnp.asarray(p["L"]), jnp.asarray(p["spectrum"])
    traced = jax.jit(lambda L, am: device_tree(st, dict(p, L=L, spectrum=am))["G"])(L, AM)
    ref = jax.jit(lambda L: device_tree(st, dict(without, L=L))["G"])(L)
    assert np.array_equal(np.asarray(traced), np.asarray(ref))

    def stack(q):
        return jax.tree_util.tree_map(lambda v: jnp.stack([jnp.asarray(v)] * 2), q)

    batched = jax.jit(jax.vmap(functools.partial(device_tree, st)))
    assert np.array_equal(np.asarray(batched(stack(p))["G"]),
                          np.asarray(batched(stack(without))["G"]))  # fmt: skip


def test_devices_under_different_spectra_share_a_structure() -> None:
    """`vmap` over the spectrum alone: the setup's, half of it, its part below 600 nm and a
    single wavelength (an EQE's light). Each profile is that of the device built alone in
    NumPy; half the light gives half the profile, and the two parts of the spectrum add up."""
    st, p = parts(texts())
    AM, lam = p["spectrum"], st.optics["lambdas"]
    blue = np.where(lam < 6e-7, AM, 0.0)
    line = np.where(np.arange(len(lam)) == np.argmin(np.abs(lam - 5.5e-7)), AM, 0.0)
    spectra = np.stack([AM, 0.5 * AM, blue, AM - blue, line])
    G = np.asarray(jax.jit(jax.vmap(lambda am: device_tree(st, dict(p, spectrum=am))["G"]))(
        jnp.asarray(spectra)))  # fmt: skip
    peak = np.max(G[0])
    for k, am in enumerate(spectra):
        alone = device_arrays(st, dict(p, spectrum=am)).G
        np.testing.assert_allclose(G[k], alone, rtol=0, atol=1e-12 * peak)
    np.testing.assert_allclose(G[1], 0.5 * G[0], rtol=1e-14, atol=0)
    np.testing.assert_allclose(G[2] + G[3], G[0], rtol=0, atol=1e-13 * peak)
    assert 0 < np.max(G[4]) < 1e-2 * peak


def test_the_gradient_in_the_spectrum_is_the_profile_of_its_change() -> None:
    """The profile is linear in the spectrum: its derivative along a change of the spectrum is
    the profile of that change, with `dE_nk` and `k_scale` traced too (at their neutral values
    and away from them)."""
    st, p = parts(texts())
    AM = jnp.asarray(p["spectrum"])
    dAM = jnp.asarray(np.random.default_rng(3).uniform(0.0, 1.0, AM.shape)) * AM

    for shift, scale in ((0.0, 1.0), (0.02, 1.1)):
        q = dict(p, dE_nk=jnp.array([0.0, shift, 0.0]), k_scale=jnp.array([1.0, scale, 1.0]))

        def profile(am, dE, q=q):
            return device_tree(st, dict(q, spectrum=am, dE_nk=dE))["G"]

        _, by_jvp = jax.jvp(profile, (AM, q["dE_nk"]), (dAM, jnp.zeros(3)))
        of_change = profile(dAM, q["dE_nk"])
        np.testing.assert_allclose(np.asarray(by_jvp), np.asarray(of_change), rtol=0,
                                   atol=1e-12 * float(jnp.max(of_change)))  # fmt: skip


# What each layer absorbs


@pytest.mark.parametrize("files", [texts("calc_light"), texts(), one_layer(),
                                   texts("pin_anode_left_light")])  # fmt: skip
def test_reflection_absorption_and_the_back_electrode_sum_to_one(files) -> None:
    """Per wavelength: what the stack reflects, what each of its layers absorbs and what
    enters the back electrode are all the photons (the substrates here do not absorb), each
    between 0 and 1; in NumPy and in JAX."""
    st, p = parts(files)
    assert not np.any(st.optics["n_sub"].imag)
    kw = {"front": p.get("L_front"), "back": p.get("L_back")}
    a = optics.absorptance(st.optics, p["L"], **kw)
    count = st.optics["n"].shape[0] - 1
    assert a["A"].shape == (count, len(st.optics["lambdas"]))
    assert a["layers"].shape == (len(p["L"]), len(st.optics["lambdas"]))
    np.testing.assert_allclose(a["R"] + a["A"].sum(axis=0) + a["BE"], 1.0, rtol=0, atol=1e-12)
    for part in (a["R"], a["A"], a["BE"]):
        assert np.all(part >= -1e-14) and np.all(part <= 1.0)
    j = optics.absorptance(st.optics, jnp.asarray(p["L"]), jnp, **kw)
    for key in ("R", "A", "BE", "layers"):
        np.testing.assert_allclose(np.asarray(j[key]), a[key], rtol=0, atol=1e-12)


def test_the_weighted_absorption_is_the_generation_integrated() -> None:
    """The spectrum's photon flux times the perovskite's absorbed fraction, summed over the
    wavelengths, is the integral of `generation` over the layer (trapezoids on 20 001 points),
    with a shift and a factor on its `k` as without; the layers that do not generate absorb
    too (the C60 above a tenth of the light at some wavelength)."""
    st, p = parts(texts())
    lam = st.optics["lambdas"]
    flux = optics.LAMBDA_STEP * p["spectrum"] * lam / (optics.H_PLANCK * optics.C_LIGHT)
    x = L_C60 + np.linspace(0.0, L_ABS, 20001)
    lid = np.ones(len(x), int)
    for dE, k_scale in ((None, None), (np.array([0.0, 0.03, 0.0]), np.array([1.0, 1.2, 1.0]))):
        a = optics.absorptance(st.optics, p["L"], dE=dE, k_scale=k_scale)
        G = optics.generation(st.optics, x, lid, p["L"], [False, True, False], dE=dE,
                              k_scale=k_scale)  # fmt: skip
        integral = np.sum(0.5 * (G[1:] + G[:-1]) * np.diff(x))
        absorbed = np.sum(flux * a["layers"][1])
        assert abs(absorbed - integral) < 1e-6 * integral
    assert np.max(optics.absorptance(st.optics, p["L"])["layers"][0]) > 0.1


def test_the_absorption_is_differentiable_in_the_thicknesses() -> None:
    """The perovskite's absorbed photons differentiated in its thickness and in the front
    layer's, against central differences."""
    st, p = parts(one_layer())
    lam = st.optics["lambdas"]
    flux = jnp.asarray(optics.LAMBDA_STEP * p["spectrum"] * lam
                       / (optics.H_PLANCK * optics.C_LIGHT))  # fmt: skip

    def absorbed(L, front):
        a = optics.absorptance(st.optics, [L], jnp, front=jnp.stack([front]), back=p["L_back"])
        return jnp.sum(flux * a["layers"][0])

    at = (L_ABS, L_C60)
    for k in range(2):
        _, by_jvp = jax.jvp(absorbed, at, tuple(float(j == k) for j in range(2)))
        fd = central(lambda v, k=k: absorbed(*(v if j == k else at[j] for j in range(2))),
                     at[k], 1e-11)  # fmt: skip
        assert abs(fd) > 0 and abs(float(by_jvp) - fd) < 1e-6 * abs(fd), k


# A factor on k


def test_a_factor_on_k_is_the_n_k_file_scaled_beforehand() -> None:
    """The perovskite's `k_scale` 1.2 from its layer file: the profile of an n,k file whose `k`
    column was multiplied by 1.2 beforehand, and another one than without (above 1 % of the
    peak); the other layers keep theirs. In NumPy and in JAX."""
    files = texts()
    data = np.loadtxt(DATA / CASE / "nk_MAPI.txt", skiprows=1)
    data[:, 2] *= 1.2
    pre = dict(files, **{"nk_MAPI.txt": "lambda n k\n" + "\n".join(
        " ".join(f"{v:.17e}" for v in row) for row in data) + "\n"})  # fmt: skip
    named = dict(files, **{"L2_parameters.txt": files["L2_parameters.txt"] + "k_scale = 1.2\n"})
    ref = build_device(setup_from_texts(pre)).G
    plain = build_device(setup_from_texts(files)).G
    peak = np.max(ref)
    assert np.max(np.abs(plain - ref)) > 1e-2 * peak
    st, p = parts(named)
    assert p["k_scale"].tolist() == [1.0, 1.2, 1.0]
    np.testing.assert_allclose(build_device(setup_from_texts(named)).G, ref, rtol=0,
                               atol=1e-12 * peak)  # fmt: skip
    np.testing.assert_allclose(np.asarray(device_tree(st, p)["G"]), ref, rtol=0,
                               atol=1e-12 * peak)  # fmt: skip
    o = st.optics
    n = optics.shifted_indices(o, np.zeros(3), k_scale=p["k_scale"])
    assert np.array_equal(n[[0, 1, 3, 4]], o["n"][[0, 1, 3, 4]])
    assert np.array_equal(n[2].real, o["n"][2].real)
    assert np.array_equal(n[2].imag, 1.2 * o["n"][2].imag)


def test_the_gradient_in_the_factor_on_k_is_finite_differences() -> None:
    """The derivative in the perovskite's `k_scale`, at 1 (where the profile is the stored
    indices') and at 1.15, with a shift and without: of the generated total and of the
    short-circuit current, by `jax.jvp` against central differences."""
    st, p = parts(texts())

    def params(v, shift):
        return dict(p, k_scale=jnp.stack([1.0, v, 1.0]), dE_nk=jnp.array([0.0, shift, 0.0]))

    def jsc(v, shift):
        batch = jax.tree_util.tree_map(lambda a: a[None], device_tree(st, params(v, shift)))
        return solve_batch(batch, jnp.array([0.0]))[0][0, 0]

    for x0, shift in ((1.0, 0.0), (1.15, 0.0), (1.0, 0.0137)):
        for f, tol in ((lambda v, s=shift: total(st, params(v, s)), 1e-7),
                       (lambda v, s=shift: jsc(v, s), 1e-5)):  # fmt: skip
            _, by_jvp = jax.jvp(f, (x0,), (1.0,))
            fd = central(f, x0, 1e-5)
            assert abs(fd) > 0 and abs(float(by_jvp) - fd) < tol * abs(fd), (x0, shift)


def test_devices_of_different_factors_batch() -> None:
    """`vmap` over devices whose `k` is scaled differently, one of them not at all: that one is
    the device of a batch without factors to the bit, each the device built alone."""
    st, p = parts(texts())
    factors = np.array([[1.0, 1.0, 1.0], [1.0, 0.9, 1.0], [1.3, 1.1, 0.5]])
    stacked = jax.tree_util.tree_map(lambda v: jnp.stack([jnp.asarray(v)] * len(factors)), p)
    build = jax.jit(jax.vmap(functools.partial(device_tree, st)))
    plain = np.asarray(build(stacked)["G"])
    G = np.asarray(build(dict(stacked, k_scale=jnp.asarray(factors)))["G"])
    assert np.array_equal(G[0], plain[0])
    for k, f in enumerate(factors):
        alone = device_arrays(st, dict(p, k_scale=f)).G
        np.testing.assert_allclose(G[k], alone, rtol=0, atol=1e-12 * np.max(plain))
    assert np.max(np.abs(G[1] - G[0])) > 1e-3 * np.max(plain)


def test_a_negative_factor_on_k_is_refused() -> None:
    files = texts()
    files["L2_parameters.txt"] += "k_scale = -0.1\n"
    with pytest.raises(ValueError, match="k_scale"):
        parts(files)
