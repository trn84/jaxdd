"""The CUDA kernels (`cuda/`) against the JAX solver: few devices of every kind, their currents,
voltages, emission, impedance and derivatives. Skipped without an NVIDIA GPU. The JAX solver may
run on the CPU meanwhile (`JAX_PLATFORMS=cpu`): the kernels go through the driver themselves.

The kernels take the current from the fluxes, so the reference does as well (`currDiffInt = 1`):
the integral form differs by the grid's error. The tolerances are a few times what FP32 leaves."""

import dataclasses
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxdd.batch import prepare, solve_batch, solve_states
from jaxdd.device import build_device
from jaxdd.impedance import solve_impedance
from jaxdd.recycling import device_kernel
from jaxdd.simss_input import TVG, Layer, Setup, read_setup, read_tvg
from jaxdd.transient import solve_transient
from test_free_surface import ETL, HTL, stack_setup

ROOT = Path(__file__).parents[1]
DATA = ROOT / "tests" / "data"
sys.path += [str(ROOT / "cuda"), str(ROOT / "validation")]

import kernel  # noqa: E402  (cuda/)
import transient as T  # noqa: E402  (cuda/)
from bench_transients import with_tangents  # noqa: E402  (cuda/)
from hard import hard_setups  # noqa: E402  (validation/)

V = np.round(np.arange(-0.2, 1.2 + 1e-9, 0.1), 6)
OHMIC = (-1, -1, -1, -1)
IONS = {"ionsMayEnter": 1, "N_anion": "1e23", "N_cation": "1e23", "mu_anion": "1e-12",
        "mu_cation": "1e-13"}  # fmt: skip
FIELD = {"mobnDep": 1, "mobpDep": 1, "gamma_n": "3e-4", "gamma_p": "2e-4", "useLangevin": 1,
         "preLangevin": "1e-2", "fieldDepG": 1, "P0": "0.3", "a": "1.5e-9", "k_f": "1e7",
         "thermLengDist": 3}  # fmt: skip


@pytest.fixture(scope="module")
def gpu():
    """The first NVIDIA GPU, with a compiler for it."""
    try:
        kernel._nvrtc()
        return kernel.Gpu()
    except (OSError, RuntimeError) as why:
        pytest.skip(f"no NVIDIA GPU for the CUDA kernel: {why}")


# ---- the devices, their steps, and both solvers on them
def cells(absorber=None, S=OHMIC, NP=100, **setup) -> list[Setup]:
    """A cell between two contacts, the absorber with the given changes, of three mobilities."""
    return [stack_setup([HTL, {"mu_n": mu, **(absorber or {})}, ETL], 5.35, 3.95, S, NP, **setup)
            for mu in ("1e-5", "1e-4", "1e-3")]  # fmt: skip


def case(name: str, n=3, **absorber) -> list[Setup]:
    """A committed input with `n` densities of its transport layers' dopants."""
    base = read_setup(DATA / name / "simulation_setup.txt")
    setups = []
    for k in range(n):
        layers = [dict(layer.raw) for layer in base.layers]
        layers[1].update(absorber)
        layers[0]["N_D"], layers[2]["N_A"] = f"{10.0 ** (20 + k):g}", f"{10.0 ** (22 - k):g}"
        setups.append(Setup(dict(base.raw), tuple(Layer(r) for r in layers), base.directory))
    return setups


def batch_of(setups, **options) -> dict:
    b = prepare([build_device(s, **options) for s in setups])
    b["curr_diff"] = np.ones(len(setups))
    return b


def steps_of(times, G=0.0, Vext=0.0, oc=False) -> TVG:
    """The steady state at one sun, then `times` in the light `G`."""
    t = np.r_[0.0, times]
    full = np.ones(len(t))
    return TVG(t=t, Vext=Vext * full, oc=full * oc > 0, G_frac=np.r_[1.0, full[1:] * G],
               track=np.zeros(len(t), int), dti=np.r_[0.0, 1 / np.diff(t)])  # fmt: skip


def cut(tvg: TVG, n: int) -> TVG:
    """The first `n` steps, every one as ZimT's input has it, tracked or not."""
    keys = ("t", "Vext", "oc", "G_frac", "track", "dti")
    some = {k: getattr(tvg, k)[:n] for k in keys}
    return dataclasses.replace(tvg, **{**some, "track": np.zeros(n, int)})


def program(n: int, tvg: TVG, **more) -> np.ndarray:
    rows = [np.broadcast_to(v, (n, len(tvg.t))) for v in (
        tvg.t, tvg.Vext, tvg.oc, tvg.G_frac, np.zeros(len(tvg.t), bool))]  # fmt: skip
    return T.program(*rows, **{k: np.broadcast_to(v, rows[0].shape) for k, v in more.items()})


def curve(n: int, volts=V) -> np.ndarray:
    """A J-V curve at one sun: steps at t = 0."""
    zero = np.zeros((n, len(volts)))
    return T.program(zero, zero + volts, zero > 0, zero + 1, zero > 0)


def emission_of(b: dict, profiles: dict) -> np.ndarray:
    """The direct recombination over the device at every step, from the JAX solver's profiles."""
    h, L, free = (np.asarray(b[k], float) for k in ("h", "L", "free"))
    volume = 0.5 * L[:, None] * (h[:, :-2] + h[:, 1:-1])
    volume[:, 0] += free[:, 0] * 0.5 * L * h[:, 0]
    volume[:, -1] += free[:, 1] * 0.5 * L * h[:, -2]
    n, p = (profiles[k][:, :, 1:-1] for k in "np")
    return np.sum((volume * np.asarray(b["rec"]["kd"])[:, 1:-1])[:, None] * n * p, axis=2)


def close(mine, reference, within: float, what: str) -> None:
    """Every value within `within` times the reference's largest."""
    reference = np.asarray(reference)
    scale = np.abs(reference).max()
    worst = np.abs(np.asarray(mine) - reference).max() / scale
    print(f"{what}: off by {worst:.1e} of {scale:.3g}")
    assert worst < within, f"{what}: off by {worst:.1e} of {scale:.3g}"


def compared(b: dict, tvg: TVG, gpu, within=1e-6, volts=1e-6, reference=None, more=None,
             **options):  # fmt: skip
    """Both solvers through `tvg`: all steps converged, currents within `within` of the largest one
    and voltages within `volts` (V). Gives the kernel's `info` and the JAX solver's result."""
    n = len(b["Vt"])
    Vx, J, its, info = T.solve(T.compact(b), program(n, tvg, **(more or {})), gpu, **options)
    r = solve_transient(b, tvg, profiles=True, **(reference or {}))
    assert r.converged.all() and (its > 0).all()
    print(f"V: off by {np.abs(Vx - r.V_ext).max():.1e} V")
    assert np.abs(Vx - r.V_ext).max() < volts
    if not tvg.oc.all() and np.abs(r.J_ext).max() > 1e-6:
        close(J, r.J_ext, within, "J")
    return info, r


# ---- curve.cu: J-V curves
@pytest.mark.parametrize("real", ["float", "double"])
def test_jv_curves(gpu, real) -> None:
    """`validation/hard.py`'s devices: ions frozen after a pre-bias, light and dark. The JAX
    solver's strictly converged currents, on the scale of each one."""
    b = prepare([build_device(s) for s in hard_setups(32)])
    ref, ok, _ = (np.asarray(x) for x in solve_batch(b, V, strict=True))
    J, its, _ = kernel.solve(kernel.compact(b, V), gpu, real=real)
    assert ok.all() and (its > 0).all()
    off = np.abs(J - ref) / (np.asarray(b["J_scale"])[:, None] + np.abs(ref))
    print(real, np.median(off), off.max())
    assert np.median(off) < 1e-7 and off.max() < (1e-4 if real == "float" else 1e-6)


def test_jv_curves_with_moving_ions_and_with_none(gpu) -> None:
    """Both kinds in one call, more devices than one block of lanes, in any order."""
    setups = case("steady_1e17_thin_light") + case("none_light")
    b = prepare([build_device(s) for s in setups])
    ref, ok, _ = (np.asarray(x) for x in solve_batch(b, V, strict=True))
    many = np.random.default_rng(1).integers(0, len(setups), 500)
    J, its, _ = kernel.solve(kernel.take(kernel.compact(b, V), many), gpu)
    assert ok.all() and (its > 0).all()
    off = np.abs(J - ref[many]) / (np.asarray(b["J_scale"])[many, None] + np.abs(ref[many]))
    print(off.max())
    assert off.max() < 1e-5


# ---- transient.cu
TRANSIENTS = {
    "photovoltage": ("zimt_tpv_light", 151),
    "charged levels": ("zimt_trapfiles_photo_light", 121),
    "finite surface recombination": ("zimt_photo_surface_light", 121),
    "ions": ("zimt_ions_fast_light", 41),
    "ions in two regions": ("zimt_regions2_light", 41),
    "series resistance": ("zimt_rseries_sweep_light", 121),
}


@pytest.mark.parametrize("name", TRANSIENTS)
def test_transients_of_zimts_inputs(gpu, name) -> None:
    folder, n = TRANSIENTS[name]
    setups = case(folder)
    compared(batch_of(setups), cut(read_tvg(setups[0]), n), gpu, within=5e-6)


DEVICES = {
    "blakemore": ({}, {"statistics": "blakemore"}),
    "fermi-dirac": ({}, {"statistics": "fermi-dirac"}),
    "rates in the field": (FIELD, {}),
    "auger": ({"C_n_Auger": "1e-39", "C_p_Auger": "2e-39"}, {}),
    "sites": ({**IONS, "N_max_anion": "4e23", "N_max_cation": "4e23"}, {}),
    "acceptor traps": ({"N_t_bulk": "3e21", "bulkTrapType": -1}, {}),
}


@pytest.mark.parametrize("name", DEVICES)
def test_a_jv_curve_and_a_decay(gpu, name) -> None:
    """Steady states along the voltage, then the light off at 0.6 V."""
    absorber, options = DEVICES[name]
    b = batch_of(cells(absorber), **options)
    J, its = T.solve(T.compact(b), curve(3), gpu)[1:3]
    ref, ok, _ = (np.asarray(x) for x in solve_batch(b, V))
    assert ok.all() and (its > 0).all()
    close(J, ref, 1e-6, "the J-V curve")
    compared(b, steps_of(np.geomspace(1e-10, 1e-5, 30), Vext=0.6), gpu)


FREE = {
    "both ends": ([HTL, {}, ETL], "free", "free", (10, 10, 10, 10)),
    "right end": ([HTL, {}], 5.0, "free", (-1, -1, 100, 100)),
    "left end": ([{}, ETL], "free", 4.0, (100, 20, -1, -1)),
}


@pytest.mark.parametrize("name", FREE)
def test_the_emission_of_a_stack_with_free_ends(gpu, name) -> None:
    b = batch_of([stack_setup(*FREE[name], 100)])
    info, r = compared(b, steps_of(np.geomspace(1e-10, 1e-6, 25)), gpu, emission=True)
    ref = emission_of(b, r.profiles)
    off = np.abs(np.log(info["emission"] / ref)).max()
    voc = np.asarray(solve_states(b, 0.0)["implied_voc"])[:, 0]
    print(off, np.abs(info["implied_voc"][:, 0] - voc).max())
    assert off < 1e-4 and np.abs(info["implied_voc"][:, 0] - voc).max() < 1e-5


def test_recycled_photons(gpu) -> None:
    setups = [stack_setup([HTL, {"k_direct": "3e-16", "N_t_bulk": "1e20"}, ETL], S=(10,) * 4,
                          NP=100)]  # fmt: skip
    b, K = batch_of(setups), device_kernel(build_device(setups[0]), n_mu=24)[0]
    tvg = steps_of(np.geomspace(1e-10, 1e-6, 25))
    info, r = compared(b, tvg, gpu, reference={"recycle": K}, emission=True, recycle=K)
    ref = emission_of(b, r.profiles)
    without = emission_of(b, solve_transient(b, tvg, profiles=True).profiles)
    print(np.abs(np.log(info["emission"] / ref)).max(), (ref / without).max())
    assert np.abs(np.log(info["emission"] / ref)).max() < 1e-4 and (ref / without).max() > 1.1


def test_a_second_generation_profile(gpu) -> None:
    """A pulse of it on a bias light."""
    devices = []
    for setup in cells():
        d = build_device(setup)
        G = np.asarray(d.G)
        devices.append(dataclasses.replace(d, G2=G * np.exp(-3 * np.linspace(0, 1, len(G)))))
    b = prepare(devices)
    b["curr_diff"] = np.ones(3)
    rise = np.geomspace(1e-10, 1e-6, 15)
    tvg = steps_of(np.r_[rise, 1e-6 + rise], G=0.3, Vext=0.5)
    second = np.r_[0.0, np.ones(15), np.zeros(15)]
    compared(b, dataclasses.replace(tvg, G2_frac=second), gpu, more={"G2": second})


def test_a_transient_goes_on_from_a_state(gpu) -> None:
    """In two calls the same as in one, from the kernel's state and from the JAX solver's."""
    b = batch_of(case("zimt_trapfiles_photo_light"))
    c, tvg = T.compact(b), cut(read_tvg(case("zimt_trapfiles_photo_light")[0]), 81)
    steps, k = program(3, tvg), 50
    whole = T.solve(c, steps, gpu, real="double")[1]
    info = T.solve(c, steps[:, : k + 1], gpu, real="double", final=True)[3]
    rest = [np.broadcast_to(v[k + 1 :], (3, 80 - k)) for v in (
        tvg.t - tvg.t[k], tvg.Vext, tvg.oc, tvg.G_frac, np.zeros(81, bool))]  # fmt: skip
    rest = T.program(*rest, after=True)
    jaxdds = solve_transient(b, cut(tvg, k + 1)).final
    for name, state in (("its own", info["final"]), ("jaxdd's", T.state_of(b, c, jaxdds))):
        J, its = T.solve(c, rest, gpu, real="double", initial=state)[1:3]
        assert (its > 0).all()
        close(J, whole[:, k + 1 :], 1e-5, name)


def test_devices_with_their_own_numbers_of_steps(gpu) -> None:
    b = batch_of(cells())
    c, steps = T.compact(b), curve(3)
    count = np.array([15, 9, 4])
    J = T.solve(c, steps, gpu)[1]
    own = T.solve(c, np.concatenate([s[:k] for s, k in zip(steps, count, strict=True)]), gpu,
                  count=count)[1]  # fmt: skip
    close(own, np.concatenate([j[:k] for j, k in zip(J, count, strict=True)]), 1e-6, "J")


# ---- impedance.cu
@pytest.mark.parametrize("name", ["ions", "charged levels", "neutral traps, fermi-dirac"])
def test_impedance(gpu, name) -> None:
    if name in TRANSIENTS:
        b = batch_of(case(TRANSIENTS[name][0]))
    else:
        b = batch_of(cells(), statistics="fermi-dirac")
    f, volts = np.logspace(-2, 8, 11), (0.0, 0.8)
    Z, Y, _, ok, _ = T.impedance(T.compact(b), f, volts, gpu)
    for k, v in enumerate(volts):
        r = solve_impedance(b, f, v, max_iter=100)
        assert ok[:, k].all() and r.converged.all()
        print(np.abs(Y[:, k] / r.Y - 1).max(), np.abs(Z[:, k] / r.Z - 1).max())
        assert np.abs(Y[:, k] / r.Y - 1).max() < 5e-6 and np.abs(Z[:, k] / r.Z - 1).max() < 5e-6


# ---- the derivatives
PARAMETERS = (("k_direct", 1, 0), ("mu_n", 1, 0), ("eps_r", 1, 0), ("E_c", 1, 0.1),
              ("N_c", None, 0), ("N_D", 2, 0), ("N_t_bulk", 1, 0), ("E_t_bulk", 1, 0.1),
              ("W_L", None, 0.1), ("L", 1, 0), ("T", None, 1.0), ("G_ehp", 1, 0),
              ("R_series", None, 1e-3))  # fmt: skip


@pytest.mark.parametrize("ions", [False, True])
def test_derivatives(gpu, ions) -> None:
    """Of a J-V curve with charged traps and a series resistance, then of a decay (with the ions'
    parameters where they move), against `jax.jvp` through the JAX solver."""
    absorber = {"N_t_bulk": "3e21", "bulkTrapType": -1, **(IONS if ions else {})}
    setups = cells(absorber, R_series="2e-4")
    parameters = PARAMETERS + ((("N_anion", 1, 0), ("mu_anion", 1, 0)) if ions else ())
    b, tangents = with_tangents(setups, parameters)
    n = len(setups)
    b["curr_diff"] = jnp.ones(n)
    for d in tangents:
        d["curr_diff"] = jnp.zeros(n)

    def real(tree):  # without the leaves that no derivative reaches (JAX's float0)
        return {k: real(v) if isinstance(v, dict) else np.asarray(v) for k, v in tree.items()
                if isinstance(v, dict) or v.dtype != jax.dtypes.float0}  # fmt: skip

    c = T.compact(jax.tree.map(np.asarray, b), [real(d) for d in tangents])
    zero = np.zeros(8)
    volts = np.linspace(0, 1.0, 8)
    jv = TVG(t=zero, Vext=volts, oc=zero > 0, G_frac=zero + 1, track=np.zeros(8, int), dti=zero)
    decay = steps_of(np.geomspace(1e-9, 1e-5, 15), Vext=0.6)
    for name, tvg in (("J-V", jv), ("decay", decay)):
        out = {}
        for kind in ("float", "double"):
            its, info = T.solve(c, program(n, tvg), gpu, real=kind)[2:]
            assert (its > 0).all()
            out[kind] = info["dJ"]
        ref = jax.jit(
            lambda d, tvg=tvg: jax.jvp(
                lambda b: solve_transient(b, tvg, ions=ions, vint=True).J_ext, (b,), (d,)
            )[1]
        )
        for a, (d, p) in enumerate(zip(tangents, parameters, strict=True)):
            dJ = np.asarray(ref(d))
            if name == "J-V" and p[0] == "mu_anion":  # no steady state depends on it
                assert np.abs(dJ).max() < 1e-12
                assert max(np.abs(v[..., a]).max() for v in out.values()) < 1e-12
                continue
            close(out["float"][..., a], dJ, 3e-2, f"{name}, d/d{p[0]} in FP32")
            close(out["double"][..., a], dJ, 1e-4, f"{name}, d/d{p[0]} in FP64")


# ---- what the kernels do not know they refuse
def test_what_the_kernels_refuse() -> None:
    """Without a GPU too: the arrays are made on the CPU."""
    with pytest.raises(ValueError, match="not in the prototype"):
        kernel.compact(prepare([build_device(stack_setup([{}], NP=50))]), V)
    with pytest.raises(ValueError, match="not in the prototype"):
        T.program(np.array([[0.0, 2.0, 1.0]]), *np.zeros((4, 1, 3)))
