"""Steady state of one device by a coupled Newton method, and its J-V curve.

The discrete equations are SIMsalabim 5.36's (`Units/DDRoutines.pas`), so that a converged
solution is SIMsalabim's to its tolerance:

* Poisson (`Solve_Poisson`): `fac_l·V[i−1] + fac_m·V[i] + fac_u·V[i+1] = q·(n − p + N_A − N_D)`,
  with SIMsalabim's coefficients for a permittivity that jumps between layers.
* Continuity (`Cont_Eq_Elec`, `Cont_Eq_Holes`): Scharfetter–Gummel in the generalised
  potentials `Vgn = V + E_c − E_c[0] + V_T·ln(N_c/N_c[0])` (and `Vgp`), which carry the band
  offsets; at an interface the mobility of the interval across it is `L·h·ν_int/V_T`
  (`Calc_Elec_Mob`), so the transfer is thermionic at the effective velocity
  `ν_int·|x|/(1 − e^(−|x|))` (docs/model.md, "Interfaces"). Where it depends on the field
  (`mobnDep`, `mobpDep` = 1), each interval's mobility is `μ·exp(γ·√|F|)` in its own field.
* Recombination: direct `k_direct·(n·p − n_i²)` and bulk SRH through one neutral level.
* Current (`Calc_Curr_Int`, `currDiffInt = 2`): the integral form of De Mari, averaged over
  the device (`Calc_All_Currents`); with `currDiffInt = 1` each interval's Scharfetter–Gummel
  flux instead (`Calc_Curr_Diff`), averaged alike.

What differs is only how they are solved: SIMsalabim iterates Poisson and the two continuity
equations in turn (Gummel); here all three are solved at once, Newton's method on the
unknowns `(V, ln n, ln p)` at every interior point. The Jacobian is block-tridiagonal with
3×3 blocks, assembled from each interval's fluxes and their derivatives (`_assemble`; `_row`
and `jax.jacfwd` of it are the reference it is tested against, docs/solver.md), and the
system is solved by a block Thomas sweep.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from jaxdd import rocm
from jaxdd import statistics as carrier_statistics
from jaxdd.constants import Q
from jaxdd.device import Device

jax.config.update("jax_enable_x64", True)

__all__ = ["JVResult", "StateResult", "bernoulli", "solve_jv", "solve_state"]

#: A Newton step below this (V_T, relative densities) that no longer falls is round-off: the
#: solution, three orders below SIMsalabim's own `tolDens` of 1e-5.
ROUND_OFF_FLOOR = 1e-6
STALL_STEPS = 3
#: Where the problem's own round-off floor lies above `ROUND_OFF_FLOOR` (`_noise_step`: an
#: accumulation layer at a blocking contact, its flux far above the bulk's conductance), steps
#: below that floor are the solution too, up to this (`batch.CURRENT_STEP_CAP`'s 1e-3).
NOISE_FLOOR_CAP = 1e-3

#: Densities below this share of the largest `N_c` do not count for convergence (m⁻³ there).
DENSITY_FLOOR = 1e-12

#: The largest change of an unknown in one Newton step, per point: the potential in V_T (as
#: SIMsalabim's `maxDelV`), `ln n` and `ln p` (a factor e^5). The batched scan's extrapolated
#: start is held to the same caps (`batch._solve_one`, docs/solver.md).
STEP_CAPS = (10.0, 5.0, 5.0)
#: The same for the ions' normalisation logarithms.
ION_LOG_CAP = 5.0


def step_caps(Vt):
    """`STEP_CAPS` in the unknowns' units: `(V, ln n, ln p)`."""
    return jnp.array(STEP_CAPS) * jnp.array([Vt, 1.0, 1.0])


#: The largest fall of a density below `n_floor` in one Newton step, in its logarithm: a
#: factor e^-50 (`density_steps`).
FLOOR_DROP_CAP = 50.0


def density_steps(y, delta, step, n_floor):
    """Newton's step `step` (`delta` clipped to the caps) with each carrier density below
    `n_floor` stepped in the density instead of its logarithm: `n·(1 + δ)`, `δ` the step in
    `ln n` (`delta[:, 1:3]`). The two are the same linear solve (the Jacobian in `ln n` is the
    one in `n` times `n`); in `ln n`, a density far above the solution of its (nearly linear)
    continuity equation falls by about 1 per step, in `n` it lands on it. Such a density moves
    no current and does not count for convergence, so without this the iterations stop with it
    anywhere: its logarithm, the QFLS's, undetermined (docs/solver.md). A `δ` ≤ −1, a negative
    density, takes the ordinary cap."""
    d = delta[:, 1:3]
    below = y[:, 1:3] < jnp.log(n_floor)[:, None]  # in the logarithm: no exp per step
    positive = d > -1
    in_n = jnp.where(positive, jnp.log1p(jnp.where(positive & below, d, 0.0)), -STEP_CAPS[1])
    in_n = jnp.clip(in_n, -FLOOR_DROP_CAP, STEP_CAPS[1])
    return jnp.concatenate([step[:, :1], jnp.where(below, in_n, step[:, 1:3]), step[:, 3:]], -1)


def density_weights(y, delta, new, n_floor):
    """What each density's step counts in Newton's step size, per point: `n/(n + n_floor)` of
    the density after the step (`new`), so that one far below any that matters does not count
    (its logarithm is round-off at the end); and 1 where a carrier's density below `n_floor`
    is on its way above it, by Newton's own step `δ` before its cap (`delta`, the relative step
    in `n`: `n·(1 + δ)` above `n_floor`). Such a density is not what the floor leaves out. Left
    far below its solution by iterations that went astray, it climbs by the cap, e^5 per step;
    the rest hardly feels one point's density and converges around it, and without this the
    iterations stop with it anywhere, the state a solution but for that point
    (docs/solver.md, "Densities below the floor")."""
    dens = jnp.exp(new[:, 1:])
    weight = dens / (dens + n_floor[:, None])
    ln_floor = jnp.log(n_floor)[:, None]
    d = delta[:, 1:3]
    up = d > 0
    rising = (y[:, 1:3] < ln_floor) & up & (y[:, 1:3] + jnp.log1p(jnp.where(up, d, 0.0)) > ln_floor)
    return jnp.concatenate([jnp.where(rising, 1.0, weight[:, :2]), weight[:, 2:]], -1)


#: Below |x| < this, `B(x)` by its series: the full expression is 0/0 at 0.
_SERIES_BELOW = 1e-2


def bernoulli(x):
    """`B(x) = x/(eˣ − 1)`, finite with finite derivatives everywhere.

    The "double where": the full expression is evaluated at a safe argument where the series
    is used, so neither the value nor its derivative sees 0/0.
    """
    small = jnp.abs(x) < _SERIES_BELOW
    safe = jnp.where(small, 1.0, x)
    full = safe / jnp.expm1(safe)
    series = 1.0 - x / 2.0 + x * x / 12.0 - x**4 / 720.0
    return jnp.where(small, series, full)


def bernoulli_simss(x):
    """SIMsalabim 5.36's `B` (`Units/DDRoutines.pas`): Taylor of order 1 below |x| 0.05, 2 below
    0.45, 4 below 1.5, the full expression above. Its error reaches 2e-4 relative at the
    first switch and 8e-4 at the last; used to reproduce SIMsalabim's numbers, not as the
    better function."""
    ax = jnp.abs(x)
    safe = jnp.where(ax < 1.5, 2.0, x)
    full = safe / jnp.expm1(safe)
    order1 = 1.0 - 0.5 * x
    order2 = 1.0 - x * (0.5 - x / 12.0)
    order4 = 1.0 + x * (-0.5 + x * (1.0 / 12.0 - x * x / 720.0))
    return jnp.where(
        ax < 0.05, order1, jnp.where(ax < 0.45, order2, jnp.where(ax < 1.5, order4, full))
    )


#: `sqrt_abs`'s derivative is taken at |x| ≥ this (V): finite at 0, where √|x| has none.
_SQRT_FLOOR = 1e-12


@jax.custom_jvp
def sqrt_abs(x):
    """`√|x|`, with a finite derivative: at |x| below `_SQRT_FLOOR` that of √`_SQRT_FLOOR`
    (0 at 0). Only the Jacobian sees the floor; the residual, and so the solution, is exact."""
    return jnp.sqrt(jnp.abs(x))


@sqrt_abs.defjvp
def _sqrt_abs_jvp(primals, tangents):
    (x,), (t,) = primals, tangents
    return sqrt_abs(x), jnp.sign(x) * t * 0.5 / jnp.sqrt(jnp.maximum(jnp.abs(x), _SQRT_FLOOR))


def _field_factors(V, s):
    """Each interval's mobility over its value at zero field, `exp(k·√|ΔV|)` for electrons and
    holes (`Device.mob_field`), from `V` on all NP + 2 points; None without a field-dependent
    mobility."""
    if "fn_m" not in s:
        return None
    dV = sqrt_abs(jnp.diff(V))
    return tuple(jnp.exp(k * dV) for k in _edge_k(s))


def _edge_k(s):
    """`Device.mob_field`'s `k` for electrons and holes on the NP + 1 intervals, from the
    stencils' (each interior point's two)."""
    return (jnp.concatenate([s["fn_m"], s["fn_p"][-1:]]),
            jnp.concatenate([s["fp_m"], s["fp_p"][-1:]]))  # fmt: skip


def _field_mobilities(mu_n, mu_p, V, s):
    """The interleaved mobilities (NP + 2) at `V`: `_field_factors` on the NP + 1 intervals."""
    f = _field_factors(V, s)
    if f is None:
        return mu_n, mu_p
    return mu_n.at[:-1].multiply(f[0]), mu_p.at[:-1].multiply(f[1])


#: Which Bernoulli function the discretisation uses: `"exact"`, or `"simss"` to reproduce
#: SIMsalabim's approximation (its numbers to round-off rather than to 1e-4).
BERNOULLI = {"exact": bernoulli, "simss": bernoulli_simss}


@dataclass(frozen=True)
class JVResult:
    V: np.ndarray  # the internal voltage
    J: np.ndarray  # A/m², SIMsalabim's sign: photocurrent negative; with the shunt's current
    converged: np.ndarray
    iterations: np.ndarray
    V_ext: np.ndarray | None = None  # V + J·R_series


@dataclass(frozen=True)
class StateResult:
    """One steady state (`solve_state`) on the device's `NP + 2` points, and what
    photoluminescence measures of it."""

    x: np.ndarray  # m
    V: np.ndarray  # the potential, V (in its gauge: only differences mean something)
    n: np.ndarray  # m⁻³
    p: np.ndarray  # m⁻³
    qfls: np.ndarray  # eV, the quasi-Fermi level splitting `V_T·ln(n·p/n_i²)` at each point
    #: V, `V_T·ln(∫k·n·p / ∫k·n_i²)` with `k` the direct (radiative) rate: the splitting that
    #: direct recombination's emission sees, which photoluminescence measures.
    implied_voc: float
    #: The share of the generated pairs that recombine directly, `∫k·(n·p − n_i²) / ∫G`: the
    #: photoluminescence quantum yield if all direct recombination is radiative and every
    #: photon leaves (no reabsorption, no outcoupling loss); NaN in the dark.
    plqy: float
    J: float  # A/m², as `solve_jv`; 0 with a free end
    #: m⁻³, the ions at each point, mobile and fixed (the boundary points their neighbours')
    anion: np.ndarray
    cation: np.ndarray
    converged: bool
    iterations: int


def _or_zero(a, n, xp=np):
    """`a`, or zeros of length `n` where a device has none."""
    return xp.zeros(n) if a is None else a


def _stencils(dev: Device, xp=np) -> dict[str, jnp.ndarray]:
    """Every static quantity row i (1..NP) needs, as arrays over the interior points; in NumPy,
    or in `jax.numpy` for a device built there (`device.device_arrays`)."""
    NP = len(dev.x) - 2
    i = np.arange(1, NP + 1)
    h, L = dev.h, dev.L
    eps = dev.eps
    fac_m = (eps[i] - eps[i - 1]) / (h[i - 1] ** 2 * L**2) - 2 * eps[i] * (
        1 / (h[i] * (h[i] + h[i - 1]) * L**2) + 1 / (h[i - 1] * (h[i] + h[i - 1]) * L**2)
    )
    fac_l = 2 * eps[i] / (h[i - 1] * (h[i] + h[i - 1]) * L**2) - (eps[i] - eps[i - 1]) / (
        h[i - 1] ** 2 * L**2
    )
    fac_u = 2 * eps[i] / (h[i] * (h[i] + h[i - 1]) * L**2)
    mu_a, mu_c = _or_zero(dev.mu_anion, NP + 2, xp), _or_zero(dev.mu_cation, NP + 2, xp)
    out = {
        "fac_l": fac_l, "fac_m": fac_m, "fac_u": fac_u,
        "hm": h[i - 1], "hp": h[i],
        "fac": 0.5 * L**2 * h[i] * h[i - 1] * (h[i] + h[i - 1]),
        "mun_m": dev.mu_n[i - 1], "mun_p": dev.mu_n[i],
        "mup_m": dev.mu_p[i - 1], "mup_p": dev.mu_p[i],
        "offn": xp.stack([dev.offset_n[i - 1], dev.offset_n[i], dev.offset_n[i + 1]], -1),
        "offp": xp.stack([dev.offset_p[i - 1], dev.offset_p[i], dev.offset_p[i + 1]], -1),
        "dop": dev.N_A[i] - dev.N_D[i],
        "kd": dev.k_direct[i], "ni2": dev.ni[i] ** 2,
        "Nt": dev.srh_Nt[i], "Cn": dev.srh_Cn[i], "Cp": dev.srh_Cp[i],
        "nt0": dev.srh_nt0[i], "pt0": dev.srh_pt0[i],
        "G": dev.G[i],
        # Ions: a mobile region's mask (Boltzmann in V with a normalisation solved for) and
        # fixed densities (immobile, or frozen after a pre-bias).
        "a_mask": dev.anion_mask[i].astype(float), "c_mask": dev.cation_mask[i].astype(float),
        "a_fix": dev.anion_fixed[i], "c_fix": dev.cation_fixed[i],
        "n_floor": xp.full(NP, DENSITY_FLOOR * xp.max(dev.N_c)),
        # The ions' mobility on each point's intervals (the left point's, as SIMsalabim's
        # `Solve_Neg_Ions`): what their fluxes take in time (`_assemble_ions`).
        "mua_m": mu_a[i - 1], "mua_p": mu_a[i], "muc_m": mu_c[i - 1], "muc_p": mu_c[i],
        # Row scales: each equation over the size of its terms, for a well-conditioned solve.
        "sP": 1.0 / (Q * dev.N_c[i]),
        "sC": 1.0 / (xp.maximum(dev.mu_n[i], dev.mu_p[i]) * dev.Vt * dev.N_c[i] * h[i]),
    }  # fmt: skip
    if dev.statistics != "boltzmann":  # the carriers' statistics (`_stat`): 1/N_c on every point
        out["stat"] = {dev.statistics: 1.0 / dev.N_c}
    if _has_sites(dev):  # ions bounded by their sites: 1/N_max (`occupancy`), 0 unbounded
        out["a_inv"] = _inverse_sites(dev.anion_max, NP + 2, xp)[i]
        out["c_inv"] = _inverse_sites(dev.cation_max, NP + 2, xp)[i]
    if dev.auger_n is not None:  # Auger recombination (jaxdd's), only where a layer has it
        out["an"], out["ap"] = dev.auger_n[i], dev.auger_p[i]
    if dev.trap_charge is not None:  # charged bulk traps, only where there are any
        out["tq"], out["tcwe"] = dev.trap_charge[i], dev.trap_cwe[i]
    if dev.G2 is not None:  # a second generation profile, which a transient's steps scale
        out["G2"] = dev.G2[i]
    if dev.interface is not None:  # on the edges (`Device.interface`), only where there are any
        out["ti"] = dict(dev.interface)
        if dev.statistics != "boltzmann":  # each edge's two points' 1/N_c (`_interface_edges`)
            inv = 1.0 / dev.N_c
            out["ti"]["stat"] = {dev.statistics: (inv[:-1], inv[1:])}
    if dev.surface is not None:  # finite surface recombination at a contact (`Device.surface`)
        out["ct"] = dict(dev.surface)
    if any(dev.free):  # an end without an electrode (`Device.free`)
        out.update(_free_stencils(dev, out, xp))
    if dev.mob_field is not None:  # the field-dependent mobility's `k` on each point's intervals
        kn, kp = dev.mob_field
        out.update(fn_m=kn[i - 1], fn_p=kn[i], fp_m=kp[i - 1], fp_p=kp[i])
    if dev.langevin_field is not None:  # Langevin in the field (`Device.langevin_field`)
        lf = dev.langevin_field
        out.update(kln=lf["n"][i], klp=lf["p"][i], klb=lf["before"][i])
    if dev.braun is not None:  # field-dependent generation (`Device.braun`)
        out.update({f"br_{k}": v[i] for k, v in dev.braun.items() if k != "romberg"})
        if dev.braun["romberg"]:  # SimSS's integration: the key's presence is the switch
            out["br_romberg"] = xp.zeros(NP)
    return out


def _free_stencils(dev: Device, s: dict, xp=np) -> dict:
    """The stencils changed at a free end (docs/model.md, "Free surfaces"): nothing flows over
    the end's interval (its mobilities 0, Poisson without the boundary's potential), the end
    point's control volume reaches to the surface, `h_0 + h_1/2` instead of `(h_0 + h_1)/2`,
    and its surface recombines by SRH (`_recombination`'s `fs_*`); with both ends free the
    gauge (`gauge_on` 1, `_gauged`). Poisson's equation in flux form everywhere, each interval's
    `ε` its left point's: conservative, so the film's charge is exactly that of its ends'
    fields (SIMsalabim's form is not at a jump of `ε`; a free device has no SimSS to match).
    In NumPy or `jax.numpy` (`xp`, as `_stencils`)."""
    h, L, eps = dev.h, dev.L, dev.eps
    NP = len(dev.x) - 2
    out = {k: s[k] for k in ("fac", "mun_m", "mun_p", "mup_m", "mup_p")}
    i = np.arange(1, NP + 1)
    width = h[i] + h[i - 1]
    out["fac_l"] = 2 * eps[i - 1] / (h[i - 1] * width * L**2)
    out["fac_u"] = 2 * eps[i] / (h[i] * width * L**2)
    out["fac_m"] = -(out["fac_l"] + out["fac_u"])
    S = dev.free_S
    zero = xp.zeros(NP)
    fs_n, fs_p, fs_k = zero, zero, zero
    ends = ((dev.free[0], 0, 1, h[0], h[1], 0), (dev.free[1], NP - 1, NP - 1, h[NP], h[NP - 1], 2))
    for on, row, nb, h_end, h_in, k in ends:
        if not on:
            continue
        # Point 1 ([x_0, x_1 + h_1/2]) or NP ([x_NP − h_{NP−1}/2, x_{NP+1}]): the flux to its
        # inner neighbour over the interval between them (`eps[nb]`, the interval's).
        vol = L * (h_end + 0.5 * h_in)
        c = eps[nb] / (h_in * L * vol)
        inner, outer = ("fac_u", "fac_l") if row == 0 else ("fac_l", "fac_u")
        out[inner] = _put(xp, out[inner], row, c)
        out[outer] = _put(xp, out[outer], row, 0.0)
        out["fac_m"] = _put(xp, out["fac_m"], row, -c)
        out["fac"] = _put(xp, out["fac"], row, L * h_end * h_in * vol)
        for m in ("mun_m", "mup_m") if row == 0 else ("mun_p", "mup_p"):
            out[m] = _put(xp, out[m], row, 0.0)
        fs_n, fs_p = _put(xp, fs_n, row, S[k]), _put(xp, fs_p, row, S[k + 1])
        fs_k = _put(xp, fs_k, row, 1.0 / vol)
    out.update(fs_n=fs_n, fs_p=fs_p, fs_k=fs_k, fs_ni=dev.ni[1:-1],
               gauge=xp.zeros(()), gauge_on=xp.asarray(float(all(dev.free))),
               gauge_col=xp.where(dev.N_D[NP] > dev.N_A[NP], 1.0, 2.0),
               free=xp.asarray([float(f) for f in dev.free]))  # fmt: skip
    return out


def _put(xp, a, idx, value):
    """`a` with `a[idx] = value`, in NumPy (a copy) or JAX."""
    if xp is np:
        a = np.array(a, dtype=float)
        a[idx] = value
        return a
    return a.at[idx].set(value)


#: Braun's distance distributions (`thermLengDist` 2–5) in `u = r/a`, each normalised on
#: (0, ∞): Gaussian, exponential, r²·exponential, r⁴·Gaussian (`Diss_Prob_Gauss`, …).
def _distributions(u):
    return jnp.stack([
        4 / jnp.sqrt(jnp.pi) * u**2 * jnp.exp(-(u**2)),
        jnp.exp(-u),
        u**2 * jnp.exp(-u) / 2,
        8 * u**4 * jnp.exp(-(u**2)) / (3 * jnp.sqrt(jnp.pi)),
    ])  # fmt: skip


#: SIMsalabim's limits of the integral over the distance, in `a` (`LowerLimBraun`,
#: `UpperLimBraun`), and its Romberg integration's relative tolerance and most iterations
#: (`TolRomb`, `MaxRombIt`).
BRAUN_LIMITS = (0.01, 20.0)
ROMBERG_TOL, ROMBERG_MAX_IT = 0.01, 15


def _gauss_in_log(panels=16, nodes=32):
    """Gauss–Legendre in `ln u` over `BRAUN_LIMITS`, `panels` equal panels of `nodes` each: the
    nodes `u` and the weights of `du`. To 1e-14 against an adaptive quadrature up to 1e8 V/m
    over ε_r 3.5–24, a 0.3–3 nm, k_f/k 1e18–1e27 (docs/model.md)."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    edges = np.linspace(*np.log(BRAUN_LIMITS), panels + 1)
    t = (0.5 * np.diff(edges)[:, None] * x + 0.5 * (edges[1:] + edges[:-1])[:, None]).ravel()
    wt = np.repeat(0.5 * np.diff(edges), nodes) * np.tile(w, panels)
    return np.exp(t), wt * np.exp(t)


_BRAUN_U, _BRAUN_W = _gauss_in_log()


def _log_bessel(b, simss):
    """ln of Braun's `J₁(2√(−2b))/√(−2b) = 2·I₁(z)/z`, `z = √(8b)`; or of SimSS's series of it
    to x¹¹ (`NumericalUtils.Bessel`)."""
    if simss:
        r = 1.0 + b / 66
        for c in (55, 45, 36, 28, 21, 15, 10, 6, 3):
            r = 1.0 + b / c * r
        return jnp.log(1.0 + b * r)
    small = b < 1e-6
    z = jnp.sqrt(8 * jnp.where(small, 1.0, b))
    full = jnp.log(2 * jax.scipy.special.i1e(z) / z) + z
    return jnp.where(small, b - b * b / 6, full)  # ln(1 + b + b²/3 + …)


def _dissociation(dV, kd, s):
    """Braun's dissociation probability at the interior points (`Calc_Dissociation`), from the
    potential difference over the point's two neighbours `dV` and the recombination strength
    `kd` (its `k_direct`, Langevin's or not): `k_d/(k_d + k_f)` with
    `k_d = 3·kd/(4π·r³)·exp(−E_B/V_T)·J(b)`, `E_B = q/(4π·ε·r)`, averaged over the distance
    distribution (`kind` 2–5) or at `r = a` (1). In logarithms: `exp(−E_B/V_T)` underflows
    where SimSS's 10-byte reals do not."""
    simss = "br_romberg" in s
    b = s["br_bq"] * jnp.abs(dV * s["br_cF"])
    pos = kd > 0
    base = (jnp.log(jnp.where(pos, kd, 1.0)) + s["br_lpre"] + _log_bessel(b, simss)
            - s["br_lkf"])  # fmt: skip

    def prob(u):  # points × len(u)
        return jax.nn.sigmoid(base[:, None] - 3 * jnp.log(u) - s["br_cE"][:, None] / u)

    one_hot = (s["br_kind"][:, None] == jnp.arange(2, 6)) & (s["br_on"][:, None] > 0)
    if simss:
        avg = _romberg(lambda u: prob(u) * (one_hot @ _distributions(u)), BRAUN_LIMITS)
    else:
        avg = prob(jnp.asarray(_BRAUN_U)) @ (_distributions(jnp.asarray(_BRAUN_U))
                                            * jnp.asarray(_BRAUN_W)).T  # fmt: skip
        avg = jnp.sum(avg * one_hot, axis=-1)
    delta = prob(jnp.ones(1))[:, 0]
    return jnp.where(pos, jnp.where(s["br_kind"] == 1, delta, avg), 0.0)


def _romberg(f, limits):
    """SIMsalabim's `RombergIntegrationValues` of `f` (points × nodes) over `limits`, for every
    point at once and each stopped as it stops: at the first iteration whose estimate and the
    one before each differ from their predecessor by at most `ROMBERG_TOL` (relative), or at
    `ROMBERG_MAX_IT`. A level is computed only while some point still needs it."""
    lo, hi = limits
    H = hi - lo
    T = 0.5 * H * jnp.sum(f(jnp.array([lo, hi])), axis=-1)
    row = [T]
    out, done, d_old = T, jnp.zeros(T.shape, bool), jnp.ones_like(T)
    for i in range(2, ROMBERG_MAX_IT + 1):
        h = H / 2 ** (i - 2)
        u = lo + (np.arange(1, 2 ** (i - 2) + 1) - 0.5) * h

        def level(T=T, row=row, u=u, h=h, i=i):
            T_new = 0.5 * (T + h * jnp.sum(f(jnp.asarray(u)), axis=-1))
            new = [T_new]
            for j in range(2, i + 1):
                new.append(new[-1] + (new[-1] - row[j - 2]) / (4 ** (j - 1) - 1))
            return new

        new = jax.lax.cond(jnp.all(done), lambda row=row, i=i: row + [row[-1]] * (i - len(row)),
                           level)  # fmt: skip
        # relative, absolute where the estimate is 0 (as SIMsalabim)
        d_new = jnp.abs(new[-1] - row[-1]) / jnp.where(new[-1] == 0, 1.0, jnp.abs(new[-1]))
        stop = ~done & (d_new <= ROMBERG_TOL) & (d_old <= ROMBERG_TOL)
        out = jnp.where(done, out, new[-1])
        done = done | stop
        d_old = d_new
        T, row = new[0], new
    return out


def _point_rates(Vl, Vm, Vr, s):
    """`k_direct` and the generation's factor at interior points from their own and their
    neighbours' potentials: `_direct_rate`, and with Braun's field-dependent generation
    (`fieldDepG`) `k_direct·(1 − P)` and `P0 + (1 − P0)·P`, `P` the dissociation probability
    (SIMsalabim's `Calc_Recombination_n`, `Calc_Dissociation`); else 1."""
    kd = _direct_rate(Vl, Vm, Vr, s)
    if "br_on" not in s:
        return kd, jnp.ones_like(Vm)
    P = s["br_on"] * _dissociation(Vr - Vl, kd, s)
    return kd * (1 - P), 1 + s["br_on"] * (s["br_P0"] - 1) + (1 - s["br_P0"]) * P


def _direct_rate(Vl, Vm, Vr, s):
    """`k_direct` at interior points from their own and their neighbours' potentials: the
    stencils' where it is constant, plus Langevin's in the field of the point's interval where
    it follows the field (`Device.langevin_field`)."""
    if "kln" not in s:
        return s["kd"]
    before, after = sqrt_abs(Vm - Vl), sqrt_abs(Vr - Vm)
    fn = jnp.where(s["klb"] > 0, jnp.exp(s["fn_m"] * before), jnp.exp(s["fn_p"] * after))
    fp = jnp.where(s["klb"] > 0, jnp.exp(s["fp_m"] * before), jnp.exp(s["fp_p"] * after))
    return s["kd"] + s["kln"] * fn + s["klp"] * fp


#: A contact's branch (extraction or injection, `_contact_ends`) is changed during Newton only once
#: the step is below this, or converged: changed at every step, Newton cycles between the two
#: (docs/solver.md, "Contacts with finite surface recombination").
BRANCH_FLIP_SIZE = 1e-3
#: Where a contact's two branches differ by no more than this (`ln n`), they give the same
#: density to it: the branch held stays, and a first choice takes equilibrium. Decided by the
#: sign of a difference at round-off, the branch flips at every check near the solution (each
#: flip starts Newton's convergence anew), and where it then takes the condition at `S` = 0 the
#: carrier floats (behind a barrier, its density fixed only by recombination) and Newton leaves
#: the solution.
BRANCH_TIE = 1e-13


#: Newton's steps on a contact's density where the carriers' statistics is not Boltzmann's
#: (`_robin`): from Boltzmann's density, quadratic.
CONTACT_NEWTON_STEPS = 12
#: The largest step of that Newton in `ln n` (a density step of e^5, as the device's `STEP_CAPS`).
CONTACT_STEP_CAP = 5.0


def _robin(first, last, z0, zN, s, Vt, B):
    """Each contact's `ln n`, `ln p` where finite surface recombination holds (`_contact_ends`),
    in `S` order (electrons left, holes left, electrons right, holes right), and its
    equilibrium value, from the first and last interior point's states and the contacts'
    equilibrium states `z0`, `zN` (the bounds)."""
    ct = s["ct"]
    S, a = ct["S"], ct["a"]
    if "fn_m" in s:  # the contacts' intervals in their own field
        dL, dR = sqrt_abs(first[0] - z0[0]), sqrt_abs(zN[0] - last[0])
        a = a * jnp.exp(jnp.stack([s["fn_m"][0] * dL, s["fp_m"][0] * dL,
                                   s["fn_p"][-1] * dR, s["fp_p"][-1] * dR]))  # fmt: skip
    x_nL = (first[0] + s["offn"][0, 1] - z0[0] - s["offn"][0, 0]) / Vt
    x_pL = (first[0] + s["offp"][0, 1] - z0[0] - s["offp"][0, 0]) / Vt
    x_nR = (zN[0] + s["offn"][-1, 2] - last[0] - s["offn"][-1, 1]) / Vt
    x_pR = (zN[0] + s["offp"][-1, 2] - last[0] - s["offp"][-1, 1]) / Vt
    B_in = jnp.stack([B(x_nL), B(-x_pL), B(-x_nR), B(x_pR)])
    B_out = jnp.stack([B(-x_nL), B(x_pL), B(x_nR), B(-x_pR)])
    inner = jnp.stack([first[1], first[2], last[1], last[2]])
    eq = jnp.stack([z0[1], z0[2], zN[1], zN[2]])
    S_ = jnp.where(S >= 0, S, 0.0)
    dens = (a * B_in * jnp.exp(inner) + S_ * jnp.exp(eq)) / (a * B_out + S_)
    kind, inv = _stat(s)
    if kind is None:
        return jnp.log(dens), eq
    # Another statistics: each interval's `x` has the excess potentials' difference beside the
    # potential's (`_assemble`), the contact's own among them, so the condition is no longer
    # linear in its density: Newton on `ln n` from Boltzmann's density.
    ln_inv = jnp.log(jnp.stack([inv[0], inv[0], inv[-1], inv[-1]]))
    x = jnp.stack([x_nL, x_pL, x_nR, x_pR])
    sign = jnp.array([1.0, -1.0, -1.0, 1.0])  # the contact's excess in each x
    turn = jnp.array([1.0, -1.0, -1.0, 1.0])  # B_in = B(turn·x)
    w_in = carrier_statistics.excess(inner + ln_inv, kind)

    def residual(ln_c):
        xe = x + sign * (carrier_statistics.excess(ln_c + ln_inv, kind) - w_in)
        return a * B(turn * xe) * jnp.exp(inner) + S_ * jnp.exp(eq) - (
            a * B(-turn * xe) + S_) * jnp.exp(ln_c)  # fmt: skip

    def step(_, ln_c):
        r, dr = jax.jvp(residual, (ln_c,), (jnp.ones_like(ln_c),))
        # held where it is not finite (a slope of 0 far from any solution), at most e^5 a step
        delta = r / jnp.where(dr != 0, dr, 1.0)
        delta = jnp.where(jnp.isfinite(delta) & (dr != 0), delta, 0.0)
        return ln_c - jnp.clip(delta, -CONTACT_STEP_CAP, CONTACT_STEP_CAP)

    # A loop, its body traced once (unrolled, each step's F_{1/2}⁻¹ cost its Newton steps to
    # compile, in every one of the contacts' derivatives too); its derivatives are the
    # iteration's, consistent with the density it gives where it has not converged.
    return jax.lax.fori_loop(0, CONTACT_NEWTON_STEPS, step, jnp.log(dens)), eq


def _contact_branch(full, s, Vt, B, held=None):
    """1 for each contact whose carrier is extracted at `full` (the condition's density above
    equilibrium by more than `BRANCH_TIE`), else 0: the branch `_contact_ends` takes there.
    Within `BRANCH_TIE` of equilibrium the branch `held`, or without one equilibrium. A carrier
    without the choice (infinite recombination, or the condition in both directions) has 0: its
    density does not depend on the branch, and where no current flows the sign of `robin - eq`
    there is round-off, whose changes would start Newton's convergence anew."""
    robin, eq = _robin(full[1], full[-2], full[0], full[-1], s, Vt, B)
    gap = robin - eq
    new = (gap > BRANCH_TIE).astype(robin.dtype)
    if held is not None:
        new = jnp.where(jnp.abs(gap) <= BRANCH_TIE, held, new)
    ct = s["ct"]
    return jnp.where((ct["S"] >= 0) & (ct["both"] <= 0), new, 0.0)


def _contact_ends(first, last, z0, zN, s, Vt, B):
    """The contacts' states `(V, ln n, ln p)` with finite surface recombination, from the first
    and last interior point's and the contacts' equilibrium states `z0`, `zN` (the bounds).

    The flux over the contact's interval (Scharfetter–Gummel) equals `S·(n − n_eq)` towards
    the contact, `J·n̂ = q·S·(n − n_eq)` for holes and `−q·S·(n − n_eq)` for electrons, `n̂` the
    outward normal; solved for the contact's density, which then depends on its neighbour's
    unknowns alone, so the system stays block tridiagonal (`_assemble` adds the chain rule).
    With `both` 0 (SimSS's manual) the condition holds only while the carrier is extracted
    there, `n > n_eq`; injected, the density is `n_eq`: the larger of the two, or, during
    Newton, the branch held in `ct["branch"]` (1 extraction). `S` < 0: infinite, `n_eq`."""
    ct = s["ct"]
    robin, eq = _robin(first, last, z0, zN, s, Vt, B)
    held = ct.get("branch")
    one_way = jnp.maximum(robin, eq) if held is None else jnp.where(held > 0, robin, eq)
    ln = jnp.where(ct["S"] >= 0, jnp.where(ct["both"] > 0, robin, one_way), eq)
    return (jnp.stack([z0[0], ln[0], ln[1]]), jnp.stack([zN[0], ln[2], ln[3]]))


def _with_contacts(full, s, Vt, B=bernoulli):
    """`full` (contacts included) with the contacts' densities of finite surface recombination
    (`_contact_ends`), where there is any."""
    if "ct" not in s:
        return full
    left, right = _contact_ends(full[1, :3], full[-2, :3], full[0, :3], full[-1, :3], s, Vt, B)
    return full.at[0, :3].set(left).at[-1, :3].set(right)


def _time_terms(s: dict, full_prev, dti, f_bulk=None, f_iface=None) -> dict:
    """The stencils for one time step of length `1/dti` from the state `full_prev` (NP + 2 × 3,
    contacts included) before it: `s["tr"]`, each interior point's `dti` and its densities
    before the step, so that the continuity equations get `−fac·dti·(n − n_prev)` (ZimT's
    `Cont_Eq_Elec/Holes`, implicit Euler, Selberherr 6-4.32). `dti = 0` is the steady state.
    With the traps' occupations before the step, `f_bulk` (like `s["Nt"]`) and `f_iface` (like
    the interface traps' `Nt`, on the edges), the traps follow the step too (`_trap_step`)."""
    NP = full_prev.shape[0] - 2
    tr = {"dti": jnp.broadcast_to(dti, (NP,)), "n": jnp.exp(full_prev[1:-1, 1]),
          "p": jnp.exp(full_prev[1:-1, 2])}  # fmt: skip
    if f_bulk is not None:
        tr["fb"] = f_bulk
    if full_prev.shape[-1] == 5:  # mobile ions in time (`_assemble_ions`)
        tr["ions"] = {"a": jnp.exp(full_prev[1:-1, 3]) * s["a_mask"],
                      "c": jnp.exp(full_prev[1:-1, 4]) * s["c_mask"]}  # fmt: skip
    s = dict(s, tr=tr)
    if f_iface is not None and "ti" in s:
        s["ti"] = dict(s["ti"], f_old=f_iface, dti=jnp.broadcast_to(dti, (NP + 1,)))
    return s


def _trap_step(Cn, Cp, nt0, pt0, n, p, f_old, dti, empty=False):
    """A trap level's occupation over a time step (ZimT's `Calc_f_tb`): `df/dt = b − a·f` with
    `a = C_n·(n + n_t0) + C_p·(p + p_t0)`, `b = C_n·n + C_p·p_t0` from the densities at the step's
    end, solved exactly from `f_old`. `(f̄, f)`: its mean over the step, which the capture rates
    take (ZimT's `Calc_Recombination_n/p`, the ODE's integral over the step), and its value at
    the end, which the charge takes. With `dti = 0` (the steady state) both are `b/a`. With
    `empty`, also the mean of the empty share `1 − f`, from the steady state's own
    `(C_n·n_t0 + C_p·p)/a` and `1 − f_old`: `1 − f̄` taken as it is loses every digit of a
    level nearly full, whose capture `n·(1 − f̄) − n_t0·f̄` is then round-off times `n`."""
    a = Cn * (n + nt0) + Cp * (p + pt0)
    a = jnp.where(a > 0, a, 1.0)
    steady = (Cn * n + Cp * pt0) / a
    moving = dti > 0
    x = a / jnp.where(moving, dti, 1.0)  # a·Δt
    end = jnp.where(moving, jnp.exp(-x), 0.0)
    mean = jnp.where(moving, -jnp.expm1(-x) / x, 0.0)
    out = steady + (f_old - steady) * mean, steady + (f_old - steady) * end
    if empty:
        vacant = (Cn * nt0 + Cp * p) / a
        out = (*out, vacant + ((1.0 - f_old) - vacant) * mean)
    return out


def _stat(s):
    """The carriers' statistics of `s` (`s["stat"]`, `{kind: 1/N_c}` on every point): `(kind,
    1/N_c)`, or `(None, None)` for Boltzmann's."""
    if "stat" not in s:
        return None, None
    return next(iter(s["stat"].items()))


@jax.custom_jvp
def _cached(ln_x, w, dw):
    """The excess potential as a function of `ln_x` at the one state where it was computed
    (`_assemble`'s `stat_cache`): its value `w` and its derivative `dw` there. The tangent is
    `dw` times `ln_x`'s alone: where `w` itself follows the same state (an outer derivative of
    the assembly), its own tangent is that one again."""
    del ln_x, dw
    return w


@_cached.defjvp
def _cached_jvp(primals, tangents):
    _, w, dw = primals
    return w, dw * tangents[0]


def _carrier_excess(ln_n, ln_p, s):
    """The carriers' excess chemical potentials `(w_n, w_p)` at `ln n`, `ln p`
    (`statistics.excess`), on all `NP + 2` points or the interior ones as the densities are;
    None for Boltzmann's."""
    kind, inv = _stat(s)
    if kind is None:
        return None
    cache = s.get("stat_cache")
    if cache is not None and cache[0].shape == ln_n.shape:  # the assembly's state (`_assemble`)
        wn, wp, dwn, dwp = cache
        return _cached(ln_n, wn, dwn), _cached(ln_p, wp, dwp)
    if inv.shape[-1] != ln_n.shape[-1]:
        inv = inv[..., 1:-1]
    ln_inv = jnp.log(inv)
    return (carrier_statistics.excess(ln_n + ln_inv, kind),
            carrier_statistics.excess(ln_p + ln_inv, kind))  # fmt: skip


def _degenerate(s, n, p):
    """`s` with the equilibrium densities the recombination compares with at the point's own
    carriers' statistics: `n_i²·e^(−w_n − w_p)`, `n_t0·e^(−w_n)`, `p_t0·e^(−w_p)` (each
    carrier's in equilibrium with the traps at its own quasi-Fermi level, so that the rates
    vanish at a flat Fermi level; Boltzmann's `w` = 0), from `n`, `p` themselves so that a
    derivative in them sees it; without `stat`, so that it is applied once."""
    w = _carrier_excess(jnp.log(n), jnp.log(p), s)
    if w is None:
        return s
    gn, gp = jnp.exp(-w[0]), jnp.exp(-w[1])

    def levels(a, g):  # a trap file's levels on a trailing axis
        return a * (g[..., None] if jnp.ndim(a) > jnp.ndim(g) else g)

    out = {k: v for k, v in s.items() if k != "stat"}
    out.update(ni2=s["ni2"] * gn * gp, nt0=levels(s["nt0"], gn), pt0=levels(s["pt0"], gp))
    if "fs_ni" in s:  # a free surface's mid-gap level (`_surface_srh`)
        out.update(fs_n1=s["fs_ni"] * gn, fs_p1=s["fs_ni"] * gp, fs_ni2=s["fs_ni"] ** 2 * gn * gp)
    return out


def _bulk_rates(n, p, s):
    """Each carrier's recombination `(R_n, R_p)`: direct and through the bulk traps. In the
    steady state both `_recombination`; over a time step (`s["tr"]` with the traps'
    occupations `fb`) each carrier's capture by the occupation's mean over the step
    (`_trap_step`), so that the two differ while the traps fill or empty."""
    s = _degenerate(s, n, p)
    tr = s.get("tr")
    if tr is None or "fb" not in tr:
        R = _recombination(n, p, s)
        return R, R
    nl, pl, Cn, Cp, dti = _per_level(s["Nt"], n, p, s["Cn"], s["Cp"], tr["dti"])
    mean, _, vacant = _trap_step(Cn, Cp, s["nt0"], s["pt0"], nl, pl, tr["fb"], dti, empty=True)
    traps = s["Nt"] > 0
    Rn = jnp.where(traps, s["Nt"] * Cn * (nl * vacant - s["nt0"] * mean), 0.0)
    Rp = jnp.where(traps, s["Nt"] * Cp * (pl * mean - s["pt0"] * vacant), 0.0)
    direct = s["kd"] * (n * p - s["ni2"])
    if "an" in s:  # Auger (jaxdd's): band to band, the same for both carriers
        direct = direct + _auger(n, p, s)
    if "fs_k" in s:  # a free end's surface: its states follow at once, the same for both
        direct = direct + _surface_srh(n, p, s)
    return direct + _summed(s["Nt"], Rn, n), direct + _summed(s["Nt"], Rp, n)


def _auger(n, p, s):
    """Auger recombination (jaxdd's; m⁻³ s⁻¹), `(C_n·n + C_p·p)·(n·p − n_i²)`: the electrons'
    process (eeh) and the holes' (ehh), each balanced by its impact ionisation so that it
    vanishes at a flat Fermi level (`n_i²` the equilibrium's at the point's own quasi-Fermi
    levels with another statistics, `_degenerate`, as the direct rate's)."""
    return (s["an"] * n + s["ap"] * p) * (n * p - s["ni2"])


def _bulk_occupation(n, p, s):
    """The bulk traps' occupation at the end of a time step (`_trap_step`), like `s["Nt"]`."""
    s = _degenerate(s, n, p)
    tr = s["tr"]
    nl, pl, Cn, Cp, dti = _per_level(s["Nt"], n, p, s["Cn"], s["Cp"], tr["dti"])
    return _trap_step(Cn, Cp, s["nt0"], s["pt0"], nl, pl, tr["fb"], dti)[1]


def _per_level(levels, *values):
    """`values` with a trailing axis where the trap arrays carry levels (`levels` has more axes
    than `values[0]`): a trap file's several levels, summed by the caller. A value that carries
    them already (the levels' own capture coefficients) stays as it is."""
    if jnp.ndim(levels) > jnp.ndim(values[0]):
        nd = jnp.ndim(levels)
        return tuple(jnp.asarray(v) if jnp.ndim(v) == nd else jnp.asarray(v)[..., None]
                     for v in values)  # fmt: skip
    return values


def _summed(levels, value, like):
    return jnp.sum(value, -1) if jnp.ndim(levels) > jnp.ndim(like) else value


def _recombination(n, p, s):
    """Direct recombination and SRH through the bulk traps, summed over their levels."""
    s = _degenerate(s, n, p)
    nl, pl, Cn, Cp = _per_level(s["Nt"], n, p, s["Cn"], s["Cp"])
    srh = s["Nt"] * Cn * Cp * (nl * pl - s["nt0"] * s["pt0"])
    srh = srh / jnp.where(s["Nt"] > 0, Cn * (nl + s["nt0"]) + Cp * (pl + s["pt0"]), 1.0)
    R = s["kd"] * (n * p - s["ni2"]) + _summed(s["Nt"], jnp.where(s["Nt"] > 0, srh, 0.0), n)
    if "an" in s:  # Auger (jaxdd's)
        R = R + _auger(n, p, s)
    if "fs_k" in s:  # a free end's surface: SRH per area over the end point's volume
        R = R + _surface_srh(n, p, s)
    return R


def _surface_srh(n, p, s):
    """A free surface's SRH recombination (m⁻³ s⁻¹ over the end point's control volume),
    `S_n·S_p·(n·p − n_i²) / (S_n·(n + n_i) + S_p·(p + n_i))` per area, a mid-gap level; 0 at
    every other point and where both velocities are 0."""
    Sn, Sp, ni = s["fs_n"], s["fs_p"], s["fs_ni"]
    num = Sn * Sp
    if "fs_n1" in s:  # another statistics (`_degenerate`): the level's and the gap's equilibrium
        # at the point's own quasi-Fermi levels
        den = Sn * (n + s["fs_n1"]) + Sp * (p + s["fs_p1"])
        return s["fs_k"] * num * (n * p - s["fs_ni2"]) / jnp.where(num > 0, den, 1.0)
    den = Sn * (n + ni) + Sp * (p + ni)
    return s["fs_k"] * num * (n * p - ni**2) / jnp.where(num > 0, den, 1.0)


def _trap_charge(n, p, s):
    """The charged bulk traps' charge density (m⁻³, positive): `Σ |type|·(cwe − f)·N_t` over the
    levels, `f = (C_n·n + C_p·p_t0)/(C_n·(n + n_t0) + C_p·(p + p_t0))` each level's occupancy
    (SIMsalabim's `Calc_f_tb`, steady state)."""
    s = _degenerate(s, n, p)
    nl, pl, Cn, Cp = _per_level(s["tq"], n, p, s["Cn"], s["Cp"])
    q = s["tq"] > 0
    f = (Cn * nl + Cp * s["pt0"]) / jnp.where(q, Cn * (nl + s["nt0"]) + Cp * (pl + s["pt0"]), 1.0)
    if "tr" in s and "fb" in s["tr"]:  # at the end of a time step (`_trap_step`)
        f = _bulk_occupation(n, p, s)
    return _summed(s["tq"], jnp.where(q, s["tq"] * (s["tcwe"] - f), 0.0), n)


def _interface_factors(dens, ti):
    """Each point's `e^(−w)` at the density `dens` (on the full grid) under the interface traps'
    statistics (`ti["stat"]`), and its derivative in `ln dens`: one evaluation per point, which
    `_interface_terms` passes to every edge's derivative."""
    ((kind, (inv_lo, inv_hi)),) = ti["stat"].items()
    ln_inv = jnp.log(jnp.concatenate([inv_lo, inv_hi[-1:]]))

    def g(ln_d):
        return jnp.exp(-carrier_statistics.excess(ln_d + ln_inv, kind))

    ln_d = jnp.log(dens)
    return jax.jvp(g, (ln_d,), (jnp.ones_like(ln_d),))


def _interface_degenerate(ti, nL, nR, pL, pR, factors=None):
    """`ti` with each point's equilibrium densities at its own quasi-Fermi level under another
    statistics (`ti["stat"]`, as `_degenerate` the bulk traps'): `n_t0·e^(−w_n)` and
    `p_t0·e^(−w_p)` of the edge's left point (`_lo`) and right one (`_hi`), from the densities
    themselves so that a derivative in them sees it, or from `factors` (`e^(−w)` of `nL`, `nR`,
    `pL`, `pR`, which then carry the derivative); without `stat`."""
    if "stat" not in ti:
        return ti
    ((kind, (inv_lo, inv_hi)),) = ti["stat"].items()

    def g(dens, inv):  # e^(−w)
        return jnp.exp(-carrier_statistics.excess(jnp.log(dens) + jnp.log(inv), kind))

    if factors is None:
        factors = (g(nL, inv_lo), g(nR, inv_hi), g(pL, inv_lo), g(pR, inv_hi))

    def levels(a, f):
        return a * (f[..., None] if jnp.ndim(a) > jnp.ndim(f) else f)

    out = {k: v for k, v in ti.items() if k != "stat"}
    for key, factor in zip(("nt0_lo", "nt0_hi", "pt0_lo", "pt0_hi"), factors, strict=True):
        out[key] = levels(ti[key], factor)
    return out


def _interface_edges(nL, nR, pL, pR, ti, factors=None):
    """Interface traps on each edge (`Device.interface`) from the densities at its left (`L`) and
    right (`R`) point: `(Rn_L, Rn_R, Rp_L, Rp_R, Q)`, each carrier's net capture at either point
    (m⁻³ s⁻¹) and the traps' charge density at both (m⁻³, positive). SIMsalabim's
    `Calc_Recombination_n/p` and `Calc_Trap_Filling_Charge`, steady state: the traps' occupancy
    from both points' densities, each point capturing from its own; zero where there are none.
    Another statistics: each point's equilibrium at its own quasi-Fermi level
    (`_interface_degenerate`; `factors` its `e^(−w)`)."""
    ti = _interface_degenerate(ti, nL, nR, pL, pR, factors)
    Nt = ti["Nt"]
    like = nL
    nL, nR, pL, pR, Cn, Cp, iw, charge, cwe = _per_level(
        Nt, nL, nR, pL, pR, ti["Cn"], ti["Cp"], ti["iw"], ti["charge"], ti["cwe"])  # fmt: skip
    an, bp = Cn * Nt, Cp * Nt
    traps = Nt > 0
    if "f_old" in ti:  # over a time step (`_trap_step`): captured by the mean, charged by the end
        dti = _per_level(Nt, ti["dti"])[0]
        full, end, empty = _trap_step(Cn, Cp, ti["nt0_lo"] + ti["nt0_hi"],
                                      ti["pt0_lo"] + ti["pt0_hi"], nL + nR, pL + pR, ti["f_old"],
                                      dti, empty=True)  # fmt: skip
        full, end = jnp.where(traps, full, 0.0), jnp.where(traps, end, 0.0)
        empty = jnp.where(traps, empty, 0.0)
    else:
        a = an * (nL + nR)
        b = bp * (pL + pR)
        c = an * (ti["nt0_lo"] + ti["nt0_hi"])
        d = bp * (ti["pt0_lo"] + ti["pt0_hi"])
        inv = jnp.where(traps, 1.0 / jnp.where(traps, a + b + c + d, 1.0), 0.0)
        full = end = (a + d) * inv  # the occupied share
        empty = (b + c) * inv
    return tuple(_summed(Nt, v, like) for v in (
        iw * an * (nL * empty - ti["nt0_lo"] * full),
        iw * an * (nR * empty - ti["nt0_hi"] * full),
        iw * bp * (pL * full - ti["pt0_lo"] * empty),
        iw * bp * (pR * full - ti["pt0_hi"] * empty),
        charge * (cwe - end) * 0.5 * Nt * iw,
    ))  # fmt: skip


def _interface_occupation(n, p, ti):
    """The interface traps' occupation at the end of a time step (`_trap_step`), on the edges of
    the full grid (`n`, `p` there), like `ti["Nt"]`."""
    ti = _interface_degenerate(ti, n[:-1], n[1:], p[:-1], p[1:])
    Nt = ti["Nt"]
    nL, nR, pL, pR, Cn, Cp, dti = _per_level(Nt, n[:-1], n[1:], p[:-1], p[1:], ti["Cn"],
                                             ti["Cp"], ti["dti"])  # fmt: skip
    end = _trap_step(Cn, Cp, ti["nt0_lo"] + ti["nt0_hi"], ti["pt0_lo"] + ti["pt0_hi"], nL + nR,
                     pL + pR, ti["f_old"], dti)[1]  # fmt: skip
    return jnp.where(Nt > 0, end, 0.0)


def _interface_points(n, p, ti):
    """`_interface_edges` on the points of the full grid (`NP + 2`): `(Rn, Rp, Q)`, each point the
    sum of its two edges'."""
    Rn_L, Rn_R, Rp_L, Rp_R, Q = _interface_edges(n[:-1], n[1:], p[:-1], p[1:], ti)

    def points(lo, hi):  # point k is the right point of edge k − 1 and the left one of edge k
        return jnp.concatenate([lo[:1], hi[:-1] + lo[1:], hi[-1:]])

    return points(Rn_L, Rn_R), points(Rp_L, Rp_R), points(Q, Q)


def _interface_terms(n, p, ti):
    """The interface traps' `(Q, Rn, Rp)` on the interior points (3 × NP) and their derivatives
    in `(ln n, ln p)` (3 × NP × 2) of the point itself, the next and the one before."""
    args = (n[:-1], n[1:], p[:-1], p[1:])
    z = jnp.zeros_like(args[0])
    if "stat" in ti:  # another statistics: each point's `e^(−w)` once, its derivative with it
        (gn, dgn), (gp, dgp) = _interface_factors(n, ti), _interface_factors(p, ti)
        factors = (gn[:-1], gn[1:], gp[:-1], gp[1:])
        dfactors = (dgn[:-1], dgn[1:], dgp[:-1], dgp[1:])

        def f(*a):
            return jnp.stack(_interface_edges(*a[:4], ti, a[4:]))

        args = args + factors
        tangent = [
            tuple(a if k == j else z for k, a in enumerate(args[:4]))
            + tuple(dfactors[j] if k == j else z for k in range(4))
            for j in range(4)
        ]
    else:

        def f(*a):
            return jnp.stack(_interface_edges(*a, ti))

        tangent = [tuple(a if k == j else z for k, a in enumerate(args)) for j in range(4)]
    value = f(*args)
    d_nL, d_nR, d_pL, d_pR = (jax.jvp(f, args, t)[1] for t in tangent)
    lo, hi = (
        np.array([4, 0, 2]),
        np.array([4, 1, 3]),
    )  # (Q, Rn, Rp) of an edge's left point, of its right point

    def at_points(m):
        return m[hi][:, :-1] + m[lo][:, 1:]

    own = jnp.stack([d_nR[hi][:, :-1] + d_nL[lo][:, 1:], d_pR[hi][:, :-1] + d_pL[lo][:, 1:]], -1)
    up = jnp.stack([d_nR[lo][:, 1:], d_pR[lo][:, 1:]], -1)
    down = jnp.stack([d_nL[hi][:, :-1], d_pL[hi][:, :-1]], -1)
    return at_points(value), own, up, down


def _occupancy(z, inv):
    on = inv > 0
    safe = jnp.where(on, inv, 1.0)
    u = jnp.where(on, z + jnp.log(safe), 0.0)
    sat = jax.nn.sigmoid(u) / safe
    boltz = jnp.exp(jnp.where(on, 0.0, z))
    return jnp.where(on, sat, boltz), jnp.where(on, sat * jax.nn.sigmoid(-u), boltz)


@jax.custom_jvp
def _bounded(z, inv):
    return _occupancy(z, inv)[0]


@_bounded.defjvp
def _bounded_jvp(primals, tangents):
    """`n·(1 − n·inv)` in `z` as `σ(u)·σ(−u)/inv`, without autodiff's `σ·(1 − σ)`, which loses
    the digits where the ions fill their sites; `−n²` in `inv` where it is positive (0 where
    it is 0: there `inv = 1/N_max` has no derivative in an infinite `N_max`, and Boltzmann's
    `n²` may overflow)."""
    z, inv = primals
    dz, dinv = tangents
    n, dn = _occupancy(z, inv)
    return n, dn * dz + jnp.where(inv > 0, -n * n, 0.0) * dinv


def occupancy(z, inv):
    """A mobile ion's density at `z = ln C ± V/V_T` and its derivative in `z`: Boltzmann's
    `exp(z)` where `inv` (1/N_max) is 0, else bounded by its sites, `exp(z)/(1 + exp(z)/N_max)`
    (the Fermi–Dirac integral of order −1, Bikerman's steric limit; docs/model.md), by the
    logistic function so that neither branch overflows."""
    return _bounded(z, inv), _occupancy(z, inv)[1]


def _ion_densities(V, la, lc, s, Vt):
    """Anions and cations at a point: fixed, plus Boltzmann in V where they are mobile (the
    zero-current profile of SIMsalabim's `Calc_Ion_Distribution_Steady_State`), bounded by
    their sites where `N_max` is finite (`occupancy`)."""
    if "a_inv" not in s:
        anion = s["a_fix"] + s["a_mask"] * jnp.exp(la + V / Vt)
        cation = s["c_fix"] + s["c_mask"] * jnp.exp(lc - V / Vt)
        return anion, cation
    anion = s["a_fix"] + s["a_mask"] * occupancy(la + V / Vt, s["a_inv"])[0]
    cation = s["c_fix"] + s["c_mask"] * occupancy(lc - V / Vt, s["c_inv"])[0]
    return anion, cation


def _row(left, mid, right, s, Vt, g_frac, la, lc, B=bernoulli):
    """The three residuals of one interior point from `(V, ln n, ln p)` at it and its two
    neighbours, and the ions' normalisations `la`, `lc`."""
    V = jnp.stack([left[0], mid[0], right[0]])
    n = jnp.exp(jnp.stack([left[1], mid[1], right[1]]))
    p = jnp.exp(jnp.stack([left[2], mid[2], right[2]]))
    anion, cation = _ion_densities(V[1], la, lc, s, Vt)
    poisson = (
        s["fac_l"] * V[0]
        + s["fac_m"] * V[1]
        + s["fac_u"] * V[2]
        - Q * (n[1] - p[1] + s["dop"] + anion - cation)
    )
    if "tq" in s:
        poisson = poisson + Q * _trap_charge(n[1], p[1], s)
    gn = (V + s["offn"]) / Vt
    gp = (V + s["offp"]) / Vt
    mun_m, mun_p, mup_m, mup_p = s["mun_m"], s["mun_p"], s["mup_m"], s["mup_p"]
    if "fn_m" in s:  # each interval's mobility in its own field
        dm, dp = sqrt_abs(V[1] - V[0]), sqrt_abs(V[2] - V[1])
        mun_m, mun_p = mun_m * jnp.exp(s["fn_m"] * dm), mun_p * jnp.exp(s["fn_p"] * dp)
        mup_m, mup_p = mup_m * jnp.exp(s["fp_m"] * dm), mup_p * jnp.exp(s["fp_p"] * dp)
    lo_n = s["hp"] * mun_m * Vt * B(gn[0] - gn[1])
    up_n = s["hm"] * mun_p * Vt * B(gn[2] - gn[1])
    m_n = -(s["hm"] * mun_p * Vt * B(gn[1] - gn[2]) + s["hp"] * mun_m * Vt * B(gn[1] - gn[0]))
    lo_p = s["hp"] * mup_m * Vt * B(gp[1] - gp[0])
    up_p = s["hm"] * mup_p * Vt * B(gp[1] - gp[2])
    m_p = -(s["hm"] * mup_p * Vt * B(gp[2] - gp[1]) + s["hp"] * mup_m * Vt * B(gp[0] - gp[1]))
    g_fac = 1.0
    if "kln" in s or "br_on" in s:  # the rates in the field
        one = {k: v[None] for k, v in s.items()}  # the point as an array of one
        kd, g_fac = (r[0] for r in _point_rates(V[None, 0], V[None, 1], V[None, 2], one))
        s = dict(s, kd=kd)
    Rn, Rp = _bulk_rates(n[1], p[1], s)
    gen = s["G"] * g_frac * g_fac
    if "G_add" in s:  # a second profile at its own factor (`transient`), dissociating alike
        gen = gen + s["G_add"] * g_fac
    if "G_rec" in s:  # recycled photons (`transient`, from the state before the step)
        gen = gen + s["G_rec"]
    elec = lo_n * n[0] + m_n * n[1] + up_n * n[2] + s["fac"] * (gen - Rn)
    hole = lo_p * p[0] + m_p * p[1] + up_p * p[2] + s["fac"] * (gen - Rp)
    if "tr" in s:  # a time step (`_time_terms`)
        elec = elec - s["fac"] * s["tr"]["dti"] * (n[1] - s["tr"]["n"])
        hole = hole - s["fac"] * s["tr"]["dti"] * (p[1] - s["tr"]["p"])
    return jnp.stack([poisson * s["sP"], elec * s["sC"], hole * s["sC"]])


def _kernels(B):
    """The batched residual, its Jacobian blocks and its derivative in the ions'
    normalisations, of `_row` with Bernoulli function `B`."""
    row = functools.partial(_row, B=B)
    axes = (0, 0, 0, 0, None, None, 0, 0)
    return (
        jax.vmap(row, in_axes=axes),
        jax.vmap(jax.jacfwd(row, argnums=(0, 1, 2)), in_axes=axes),
        jax.vmap(jax.jacfwd(row, argnums=(6, 7)), in_axes=axes),
    )


def _assemble(full, s, Vt, g_frac, la, lc, B=bernoulli):
    """`_row`'s residual (NP × 3), Jacobian blocks `A, B, C` (NP × 3 × 3, in the left, own and
    right point's unknowns) and ion columns (NP × 3 × 2) for every interior point at once,
    from `full` (NP + 2 × 3, contacts included).

    By edges: each interval's Scharfetter–Gummel fluxes and their derivatives are computed
    once, `B` and `B'` in one forward pass, and each row takes its two intervals' (autodiff of
    each row in its three neighbours evaluated every flux twice, and the residual a third
    time; docs/solver.md). Equal to `_kernels` to round-off (tests).
    """
    if "ct" in s:  # finite surface recombination: the contacts follow their neighbours

        def ends(first, last):
            return _contact_ends(first, last, full[0], full[-1], s, Vt, B)

        J_left = jax.jacfwd(lambda y: ends(y, full[-2])[0])(full[1])
        J_right = jax.jacfwd(lambda y: ends(full[1], y)[1])(full[-2])
        full = _with_contacts(full, s, Vt, B)
    if "free" in s:  # a free end's boundary point is its neighbour (`_free_ends`)
        full = _free_ends(full, s)
    V, ln_n, ln_p = full[:, 0], full[:, 1], full[:, 2]
    n, p = jnp.exp(ln_n), jnp.exp(ln_p)
    # Per edge e = 0 … NP, between points e and e + 1.
    offn = jnp.concatenate([s["offn"][:, 0], s["offn"][-1, 1:]])
    offp = jnp.concatenate([s["offp"][:, 0], s["offp"][-1, 1:]])
    cn = Vt * jnp.concatenate([s["mun_m"], s["mun_p"][-1:]])
    cp = Vt * jnp.concatenate([s["mup_m"], s["mup_p"][-1:]])
    xn = jnp.diff(V + offn) / Vt
    xp = jnp.diff(V + offp) / Vt
    stat = "stat" in s
    if stat:  # another statistics: each carrier's excess chemical potential beside the potential
        # (`statistics.excess`), and its derivative in the carrier's logarithm
        (wn, wp), (dwn, dwp) = jax.jvp(lambda a, b: _carrier_excess(a, b, s), (ln_n, ln_p),
                                       (jnp.ones_like(ln_n), jnp.ones_like(ln_p)))  # fmt: skip
        xn = xn - jnp.diff(wn)
        xp = xp + jnp.diff(wp)
        # every rate at the interior points the same state's: its excess potentials once
        # (`_carrier_excess`; each evaluation of F_{1/2}⁻¹ costs its Newton steps to compile)
        s = dict(s, stat_cache=(wn[1:-1], wp[1:-1], dwn[1:-1], dwp[1:-1]))
    dlog_n = dlog_p = 0.0
    if "fn_m" in s:  # each interval's mobility in its own field, and its derivative in ΔV
        kn, kp = _edge_k(s)
        dV = jnp.diff(V)
        (fn, fp), (dfn, dfp) = jax.jvp(
            lambda d: (jnp.exp(kn * sqrt_abs(d)), jnp.exp(kp * sqrt_abs(d))),
            (dV,), (jnp.ones_like(dV),))  # fmt: skip
        cn, cp = cn * fn, cp * fp
        dlog_n, dlog_p = dfn / fn, dfp / fp
    args = jnp.concatenate([xn, -xn, xp, -xp])
    Bv, dB = jax.jvp(B, (args,), (jnp.ones_like(args),))
    Bn_f, Bn_b, Bp_f, Bp_b = jnp.split(Bv, 4)
    dBn_f, dBn_b, dBp_f, dBp_b = jnp.split(dB, 4)
    n0, n1, p0, p1 = n[:-1], n[1:], p[:-1], p[1:]
    zero = jnp.zeros_like(xn)
    # Electrons: Fn = cn·(B(x)·n₁ − B(−x)·n₀); holes: Fp = cp·(B(x)·p₀ − B(−x)·p₁).
    Fn = cn * (Bn_f * n1 - Bn_b * n0)
    gn = cn * (dBn_f * n1 + dBn_b * n0) / Vt + Fn * dlog_n
    dFn0 = jnp.stack([-gn, -cn * Bn_b * n0, zero], -1)
    dFn1 = jnp.stack([gn, cn * Bn_f * n1, zero], -1)
    Fp = cp * (Bp_f * p0 - Bp_b * p1)
    gp = cp * (dBp_f * p0 + dBp_b * p1) / Vt + Fp * dlog_p
    dFp0 = jnp.stack([-gp, zero, cp * Bp_f * p0], -1)
    dFp1 = jnp.stack([gp, zero, -cp * Bp_b * p1], -1)
    if stat:  # the excess potentials' part of each density's derivative, through x
        hn, hp_ = cn * (dBn_f * n1 + dBn_b * n0), cp * (dBp_f * p0 + dBp_b * p1)
        dFn0 = dFn0.at[:, 1].add(hn * dwn[:-1])
        dFn1 = dFn1.at[:, 1].add(-hn * dwn[1:])
        dFp0 = dFp0.at[:, 2].add(-hp_ * dwp[:-1])
        dFp1 = dFp1.at[:, 2].add(hp_ * dwp[1:])

    # Per interior point i = 1 … NP: its left edge i − 1 ([:-1]) and right edge i ([1:]).
    Vm, nm, pm = V[1:-1], n[1:-1], p[1:-1]
    hm, hp, fac = s["hm"][:, None], s["hp"][:, None], s["fac"]
    zm = jnp.zeros_like(Vm)
    dnet_V, g_fac = None, 1.0
    if "kln" in s or "br_on" in s:  # the rates in the field, and their derivatives in the
        # three potentials (one forward pass each)
        Vl, Vr, one = V[:-2], V[2:], jnp.ones_like(Vm)
        rates, tangents = zip(*(jax.jvp(lambda *a: _point_rates(*a, s), (Vl, Vm, Vr), t)
                                for t in ((one, zm, zm), (zm, one, zm), (zm, zm, one))),
                              strict=True)  # fmt: skip
        kd, g_fac = rates[0]
        s = dict(s, kd=kd)
        # R is linear in k_direct, the generation in its factor.
        ni2 = _degenerate(s, nm, pm)["ni2"]
        made = s["G"] * g_frac + s["G_add"] if "G_add" in s else s["G"] * g_frac
        dnet_V = tuple(made * dg - (nm * pm - ni2) * dk for dk, dg in tangents)
    # Each carrier's rate (`_bulk_rates`; equal in the steady state) and its derivatives in
    # (ln n, ln p).
    (Rn, Rp), (dRn_n, dRp_n) = jax.jvp(lambda a: _bulk_rates(a, pm, s), (nm,), (nm,))
    _, (dRn_p, dRp_p) = jax.jvp(lambda b: _bulk_rates(nm, b, s), (pm,), (pm,))
    gen = s["G"] * g_frac * g_fac
    if "G_add" in s:  # a second profile at its own factor (`transient`), dissociating alike
        gen = gen + s["G_add"] * g_fac
    if "G_rec" in s:  # recycled photons (`transient`, from the state before the step)
        gen = gen + s["G_rec"]
    dV_mid = zm if dnet_V is None else dnet_V[1]
    dnet_n = jnp.stack([dV_mid, -dRn_n, -dRn_p], -1)
    dnet_p = jnp.stack([dV_mid, -dRp_n, -dRp_p], -1)
    elec = hm[:, 0] * Fn[1:] - hp[:, 0] * Fn[:-1] + fac * (gen - Rn)
    hole = hp[:, 0] * Fp[:-1] - hm[:, 0] * Fp[1:] + fac * (gen - Rp)
    if "a_inv" in s:  # bounded by their sites: the density and its derivative differ
        anion, d_anion = occupancy(la + Vm / Vt, s["a_inv"])
        cation, d_cation = occupancy(lc - Vm / Vt, s["c_inv"])
        anion, d_anion = s["a_mask"] * anion, s["a_mask"] * d_anion
        cation, d_cation = s["c_mask"] * cation, s["c_mask"] * d_cation
    else:
        anion = d_anion = s["a_mask"] * jnp.exp(la + Vm / Vt)
        cation = d_cation = s["c_mask"] * jnp.exp(lc - Vm / Vt)
    poisson = (
        s["fac_l"] * V[:-2]
        + s["fac_m"] * Vm
        + s["fac_u"] * V[2:]
        - Q * (nm - pm + s["dop"] + s["a_fix"] + anion - s["c_fix"] - cation)
    )

    P_A = jnp.stack([s["fac_l"], zm, zm], -1)
    P_C = jnp.stack([s["fac_u"], zm, zm], -1)
    P_B = jnp.stack([s["fac_m"] - Q * (d_anion + d_cation) / Vt, -Q * nm, Q * pm], -1)
    if "tq" in s:  # charged bulk traps: their charge in Poisson, from the point's own densities
        Qt, dQ_n = jax.jvp(lambda a: _trap_charge(a, pm, s), (nm,), (nm,))
        _, dQ_p = jax.jvp(lambda b: _trap_charge(nm, b, s), (pm,), (pm,))
        poisson = poisson + Q * Qt
        P_B = P_B + Q * jnp.stack([zm, dQ_n, dQ_p], -1)
    sP, sC = s["sP"][:, None], s["sC"][:, None]
    A = jnp.stack([P_A * sP, -hp * dFn0[:-1] * sC, hp * dFp0[:-1] * sC], -2)
    Bb = jnp.stack([
        P_B * sP,
        (-hp * dFn1[:-1] + hm * dFn0[1:] + fac[:, None] * dnet_n) * sC,
        (hp * dFp1[:-1] - hm * dFp0[1:] + fac[:, None] * dnet_p) * sC,
    ], -2)  # fmt: skip
    C = jnp.stack([P_C * sP, hm * dFn1[1:] * sC, -hm * dFp1[1:] * sC], -2)
    if dnet_V is not None:  # the neighbours' potentials in the rates: the V columns of A and C

        def column(d):  # rows (Poisson, electrons, holes): fac·∂(G − R)/∂V, scaled
            return jnp.stack([zm, fac * d * s["sC"], fac * d * s["sC"]], -1)

        A, C = A.at[:, :, 0].add(column(dnet_V[0])), C.at[:, :, 0].add(column(dnet_V[2]))
    if "ti" in s:  # interface traps: their charge in Poisson, their capture in continuity
        X, own, up, down = _interface_terms(n, p, s["ti"])
        scale = jnp.stack([Q * s["sP"], -fac * s["sC"], -fac * s["sC"]], -1)  # rows (Q, Rn, Rp)
        poisson = poisson + Q * X[0]
        elec = elec - fac * X[1]
        hole = hole - fac * X[2]

        def block(d):  # 3 × NP × 2 → NP × 3 × 3, nothing in the potential's column
            d = jnp.moveaxis(d, 0, 1) * scale[..., None]
            return jnp.concatenate([jnp.zeros_like(d[..., :1]), d], -1)

        A, Bb, C = A + block(down), Bb + block(own), C + block(up)
    if "ct" in s:  # the contacts' dependence on the first and last point (`_contact_ends`)
        Bb = Bb.at[0].add(_mm(A[0], J_left)).at[-1].add(_mm(C[-1], J_right))
    if "tr" in s:  # a time step (`_time_terms`): implicit Euler in each control volume
        tr = s["tr"]
        elec = elec - fac * tr["dti"] * (nm - tr["n"])
        hole = hole - fac * tr["dti"] * (pm - tr["p"])
        Bb = Bb.at[:, 1, 1].add(-fac * tr["dti"] * nm * s["sC"])
        Bb = Bb.at[:, 2, 2].add(-fac * tr["dti"] * pm * s["sC"])
    F = jnp.stack([poisson * s["sP"], elec * s["sC"], hole * s["sC"]], -1)
    U = jnp.stack([
        jnp.stack([-Q * d_anion * s["sP"], zm, zm], -1),
        jnp.stack([Q * d_cation * s["sP"], zm, zm], -1),
    ], -1)  # fmt: skip
    if "free" in s:  # the boundary point its neighbour: its columns are the neighbour's
        fl, fr = s["free"][0] > 0, s["free"][1] > 0
        Bb = Bb.at[0].add(jnp.where(fl, A[0], 0.0)).at[-1].add(jnp.where(fr, C[-1], 0.0))
        A, C = A.at[0].set(jnp.where(fl, 0.0, A[0])), C.at[-1].set(jnp.where(fr, 0.0, C[-1]))
    if "gauge_on" in s:  # both ends free: the gauge in place of the last hole row (`_gauged`)
        F, A, Bb, C, U = _gauged(full[1:-1], s, Vt, F, A, Bb, C, U)
    return F, A, Bb, C, U


def _slots(ion):
    """The ions' normalisations one by one: each mobile region of each species a slot, the
    anions' first (`ion["a_slots"]`, at least one, an empty one with no ions) and then the
    cations': masks (K × NP + 2), totals (K) and signs (K: +1 anions, −1 cations). With one
    region per species `K` = 2, `logs` = `(ln C_anion, ln C_cation)`."""
    masks = jnp.concatenate([ion["a_slots"], ion["c_slots"]])
    totals = jnp.concatenate([ion["a_totals"], ion["c_totals"]])
    ka, kc = ion["a_slots"].shape[0], ion["c_slots"].shape[0]
    return masks, totals, jnp.concatenate([jnp.ones(ka), -jnp.ones(kc)])


def _point_logs(logs, ion):
    """Each interior point's anion and cation normalisation (NP each): its region's `logs`."""
    ka = ion["a_slots"].shape[0]
    return logs[:ka] @ ion["a_slots"][:, 1:-1], logs[ka:] @ ion["c_slots"][:, 1:-1]


def _slot_columns(U, ion):
    """`_assemble`'s ion columns (NP × 3 × 2, in the points' anion and cation normalisation)
    as columns in the slots' (NP × 3 × K): each point's in its own region's."""
    a = U[..., :1] * ion["a_slots"][:, 1:-1].T[:, None, :]
    c = U[..., 1:] * ion["c_slots"][:, 1:-1].T[:, None, :]
    return jnp.concatenate([a, c], -1)


def _slot_inv(ion):
    """Each slot's 1/N_max over the full grid (K × NP + 2, `occupancy`): its species'; None
    without sites."""
    if "a_inv" not in ion:
        return None
    ka, kc = ion["a_slots"].shape[0], ion["c_slots"].shape[0]
    n = ion["a_slots"].shape[1]
    return jnp.concatenate([jnp.broadcast_to(ion["a_inv"], (ka, n)),
                            jnp.broadcast_to(ion["c_inv"], (kc, n))])  # fmt: skip


def _held(ion):
    """1 for a slot without ions, whose normalisation is held (an identity row), else 0."""
    return jnp.where(_slots(ion)[1] > 0, 0.0, 1.0)


def _free_potential(V_full, ion):
    """`V_full` with a free end's boundary point at its neighbour's potential: nothing flows over
    the end's interval, so the solution is flat across it, and so are the ions in it (the
    bound's own value is only a placeholder there, `solver._free_stencils`)."""
    if "free" not in ion:
        return V_full
    V_full = V_full.at[0].set(jnp.where(ion["free"][0] > 0, V_full[1], V_full[0]))
    return V_full.at[-1].set(jnp.where(ion["free"][1] > 0, V_full[-2], V_full[-1]))


def _ion_number(dens, masks, ion):
    """Each slot's number of ions (per area) from its densities `dens` on all points (K × NP + 2):
    trapezoidal over its region's intervals, as SIMsalabim's `Rescale_Ion_Density`; with a free
    end (`ion["by_volume"]` 1) over its points' control volumes (`ion["vol"]`), as Poisson's
    equation counts their charge. A film with no contact must keep its charge, and a time step
    moves ions between the points' volumes, so over a step it keeps theirs, not the
    trapezoid's (docs/solver.md, "Free surfaces")."""
    pair = masks[:, 1:] * masks[:, :-1]
    trapezoid = jnp.sum(0.5 * (dens[:, 1:] + dens[:, :-1]) * pair * ion["hL"], axis=1)
    if "vol" not in ion:
        return trapezoid
    return jnp.where(ion["by_volume"] > 0, jnp.sum(dens * masks * ion["vol"], axis=1), trapezoid)


def _ion_constraints(V_full, logs, ion):
    """Each slot's number of ions over its total, less 1 (trapezoidal over its region, as
    SIMsalabim's `Rescale_Ion_Density`); 0 for a slot without ions. A free end's interval at its
    neighbour's potential (`_free_potential`)."""
    V_full = _free_potential(V_full, ion)
    masks, totals, sign = _slots(ion)
    z = logs[:, None] + sign[:, None] * V_full / ion["Vt"]
    inv = _slot_inv(ion)
    dens = masks * (jnp.exp(z) if inv is None else occupancy(z, inv)[0])
    number = _ion_number(dens, masks, ion)
    return jnp.where(totals > 0, number / jnp.where(totals > 0, totals, 1.0) - 1.0, 0.0)


def _ion_membership(ion):
    """Each species' mobile regions on the full grid (NP + 2): the union of its slots."""
    return jnp.sum(ion["a_slots"], 0), jnp.sum(ion["c_slots"], 0)


#: The largest share of its sites a density takes in `_excess`: a Newton step past them would
#: leave the logarithm undefined.
EXCESS_SHARE_CAP = 1.0 - 1e-12


def _excess(ln_n, inv):
    """The excess chemical potential of ions bounded by their sites, `w = −ln(1 − n/N_max)`
    (in V_T; 0 where `inv` = 1/N_max is 0): the electrochemical potential of the Fermi–Dirac
    integral of order −1 is `ln n + w ± V/V_T`, Boltzmann's with `w` beside the potential. Its
    flux at a constant mobility is the Scharfetter–Gummel flux with `w`'s difference added to the
    potential's (nonlinear diffusion; ChargeTransport.jl's excess chemical potential scheme)."""
    return -jnp.log1p(-jnp.minimum(jnp.exp(ln_n) * inv, EXCESS_SHARE_CAP))


#: Below this difference of `ln n` over an interval the modified drift's factor (`_drift_factor`)
#: is its value at the interval's middle: the difference quotient loses `eps·|w|/Δ` there, the
#: middle's value `Δ²·η‴/24`, both near 1e-11 here.
DRIFT_TIE = 1e-5


def _drift_factor(ln_l, ln_r, inv_l, inv_r):
    """The modified drift's factor on an interval between two points of ions bounded by their
    sites, `g = Δη/Δln n` with `η = ln n + w` (`_excess`; Bessemoulin-Chatard's scheme): the
    Scharfetter–Gummel flux at a constant mobility with the potential's argument over `g`,
    `c·(B(x/g)·n₁ − B(−x/g)·n₀)`, is in the continuum `−D·(∇n ± n·(1 − n/N_max)·∇V/V_T)`, the
    drift modified at a constant diffusivity (ChargeTransport.jl's
    `DiffusionEnhancedModifiedDrift`). With no flux `Δη = ±x`, the electrochemical potential's
    steady state. At `Δln n` below `DRIFT_TIE` the value at the middle, `exp(w)` =
    `1/(1 − n/N_max)`; 1 without sites."""
    wl, wr = _excess(ln_l, inv_l), _excess(ln_r, inv_r)
    d = ln_r - ln_l
    tied = jnp.abs(d) < DRIFT_TIE
    middle = jnp.exp(_excess(0.5 * (ln_l + ln_r), 0.5 * (inv_l + inv_r)))
    return jnp.where(tied, middle, 1.0 + (wr - wl) / jnp.where(tied, 1.0, d))


#: The mobile ions' fluxes in time (`solve_transient`'s `ion_flux`): down their electrochemical
#: potential at a constant mobility, or with the drift modified at a constant diffusivity
#: (`_drift_factor`); without sites both are Scharfetter–Gummel's.
ION_FLUXES = ("electrochemical", "modified-drift")


def _ion_full(full, ion, Vt, B, dti):
    """`full` (NP + 2 × 5: `V, ln n, ln p, ln a, ln c`) with each contact's ion densities where a
    region reaches it, from its neighbour: no flux through the contact's interval (ZimT's
    `Solve_Neg_Ions`, `Solve_Pos_Ions`, `B`'s ratio), Boltzmann's in the steady state; 0 (a
    density of 1, masked) elsewhere."""
    ma, mc = _ion_membership(ion)
    V = _free_potential(full[:, 0], ion)  # a free end: its neighbour's ions
    x0, xN = (V[1] - V[0]) / Vt, (V[-1] - V[-2]) / Vt

    def ratio(x):  # ln(B(x)/B(−x)), −x for the exact B
        return jnp.where(dti > 0, jnp.log(B(x)) - jnp.log(B(-x)), -x)

    left = jnp.stack([full[1, 3] + ratio(x0), full[1, 4] - ratio(x0)])
    right = jnp.stack([full[-2, 3] - ratio(xN), full[-2, 4] + ratio(xN)])
    if "a_inv" in ion:  # bounded by their sites: the same step in `ln n + w` (`_excess`), the
        # contact's density from it, `n = 1/(exp(−η) + 1/N_max)` (exact for the exact B)
        def bounded(eta, inv):
            safe = jnp.where(inv > 0, inv, 1.0)
            return jnp.where(inv > 0, -jnp.logaddexp(-eta, jnp.log(safe)), eta)

        for k, at, nb, step in ((0, 0, 1, (ratio(x0), -ratio(x0))),
                                (-1, -1, -2, (-ratio(xN), ratio(xN)))):  # fmt: skip
            invs = jnp.stack([ion["a_inv"][at], ion["c_inv"][at]])
            inv_nb = jnp.stack([ion["a_inv"][nb], ion["c_inv"][nb]])
            eta = full[nb, 3:] + _excess(full[nb, 3:], inv_nb) + jnp.stack(step)
            value = bounded(eta, invs)
            if k == 0:
                left = value
            else:
                right = value
    full = full.at[0, 3:].set(jnp.where(jnp.stack([ma[0], mc[0]]) > 0, left, 0.0))
    return full.at[-1, 3:].set(jnp.where(jnp.stack([ma[-1], mc[-1]]) > 0, right, 0.0))


def _ion_constraints_time(full, logs, ion):
    """Each slot's number of ions over its total, less 1, from the ions' own densities (`full`'s
    columns 3 and 4, the contacts' filled by `_ion_full`), trapezoidal over its region (ZimT's
    `Rescale_Ion_Density`); 0 for a slot without ions. `logs` (the slots' scales) do not enter."""
    masks, totals, _ = _slots(ion)
    ka = ion["a_slots"].shape[0]
    kc = masks.shape[0] - ka
    n = full.shape[0]
    dens = masks * jnp.concatenate([jnp.broadcast_to(jnp.exp(full[:, 3]), (ka, n)),
                                    jnp.broadcast_to(jnp.exp(full[:, 4]), (kc, n))])  # fmt: skip
    number = _ion_number(dens, masks, ion)
    del logs
    return jnp.where(totals > 0, number / jnp.where(totals > 0, totals, 1.0) - 1.0, 0.0)


def _assemble_ions(full, s, Vt, g_frac, logs, ion, B=bernoulli, mass=False):
    """A time step with mobile ions as unknowns (`jaxdd.transient`): the residual (NP × 5), its
    blocks `A, B, C` (NP × 5 × 5) and its columns in the slots (NP × 5 × K), from `full` (NP + 2 ×
    5: `V, ln n, ln p, ln a, ln c`).

    The carriers' rows are `_assemble`'s, the ions in Poisson's at their own densities. Each
    ion's row, in its regions, is ZimT's (`Solve_Neg_Ions`, `Solve_Pos_Ions`): Scharfetter–Gummel
    fluxes over the region's intervals (none through its ends or the contacts) and implicit
    Euler with the density before the step scaled by its slot's `exp(logs)`, the factor ZimT's
    `Rescale_Ion_Density` applies after each solve (`_ion_constraints_time` its constraint).
    With `dti = 0` (the steady state) the row is Boltzmann's, `logs` its normalisations, as
    `_assemble`'s. Outside its regions the unknown is held at 0. With `mass` also each row's
    time term on its own unknown per unit of `dti` (NP × 5, the rows' scales included; 0 in
    Poisson's and outside the ions' regions): the step's Jacobian is the flux's plus `dti` times
    it (`jaxdd.impedance`)."""
    tr = s["tr"]
    dti = tr["dti"][0]
    full = _ion_full(full, ion, Vt, B, dti)
    V, Vm = full[:, 0], full[1:-1, 0]
    a_m, c_m = s["a_mask"] * jnp.exp(full[1:-1, 3]), s["c_mask"] * jnp.exp(full[1:-1, 4])
    # The carriers' rows, the ions' densities as Boltzmann's of the normalisations that give them
    # (with sites too: the densities are the unknowns, the sites enter the ions' own rows).
    la, lc = full[1:-1, 3] - Vm / Vt, full[1:-1, 4] + Vm / Vt
    s_carriers, _ = _unbounded(s, {}) if "a_inv" in s else (s, None)
    F3, A3, B3, C3, U3 = _assemble(full[:, :3], s_carriers, Vt, g_frac, la, lc, B)
    sites = "a_inv" in ion
    drift = "drift" in ion  # the modified drift (`_drift_factor`), else the electrochemical flux
    NP = Vm.shape[0]

    def grow(m):
        return jnp.zeros((NP, 5, 5)).at[:, :3, :3].set(m)

    A5, B5, C5 = grow(A3), grow(B3), grow(C3)
    # Poisson's: the ions' densities do not follow V here, they are unknowns of their own.
    B5 = B5.at[:, 0, 0].add(Q * (a_m + c_m) / Vt * s["sP"])
    if "gauge_on" in s:  # Poisson's last row the gauge (`_gauged`): as `_assemble` left it
        gauged = (s["gauge_on"] > 0) & (_gauge_row(s) == 0)
        B5 = B5.at[-1, 0, 0].set(jnp.where(gauged, B3[-1, 0, 0], B5[-1, 0, 0]))
    B5 = B5.at[:, 0, 3].set(U3[:, 0, 0]).at[:, 0, 4].set(U3[:, 0, 1])
    F5 = jnp.concatenate([F3, jnp.zeros((NP, 2))], -1)
    K = logs.shape[0]
    ka = ion["a_slots"].shape[0]
    U5 = jnp.zeros((NP, 5, K))
    la_pt, lc_pt = _point_logs(logs, ion)
    ma, mc = _ion_membership(ion)
    hm, hp, fac = s["hm"], s["hp"], s["fac"]
    one = jnp.ones(NP)

    def species(sn, col, mfull, mu_m, mu_p, before, lslot, inv):
        m_i = mfull[1:-1]
        el = (mfull[:-2] * m_i).at[0].set(0.0)  # the left interval inside a region, not a contact's
        er = (m_i * mfull[2:]).at[-1].set(0.0)
        cl, cr = Vt * mu_m, Vt * mu_p
        prev = jnp.where(before > 0, before, 1.0)
        scale = 1.0 / (prev * (fac * dti + hm * cr + hp * cl))

        def r(Vl, Vc, Vr, ll, lc_, lr, ls):
            xl, xr = (Vc - Vl) / Vt, (Vr - Vc) / Vt
            wc = 0.0
            if inv is not None:  # bounded by their sites: the flux of the electrochemical
                # potential, its excess part `w` beside the potential (`_excess`)
                wl, wc, wr = (_excess(ll, inv[:-2]), _excess(lc_, inv[1:-1]),
                              _excess(lr, inv[2:]))  # fmt: skip
                if drift:  # or the modified drift: the potential's argument over `g`
                    xl = xl / _drift_factor(ll, lc_, inv[:-2], inv[1:-1])
                    xr = xr / _drift_factor(lc_, lr, inv[1:-1], inv[2:])
                else:
                    xl, xr = xl + sn * (wc - wl), xr + sn * (wr - wc)
            nl, nc, nr = jnp.exp(ll), jnp.exp(lc_), jnp.exp(lr)
            if sn < 0:  # anions, as electrons: F = c·(B(x)·n₁ − B(−x)·n₀)
                Fl, Fr = cl * (B(xl) * nc - B(-xl) * nl), cr * (B(xr) * nr - B(-xr) * nc)
                flux = er * hm * Fr - el * hp * Fl
            else:  # cations, as holes: F = c·(B(x)·n₀ − B(−x)·n₁)
                Fl, Fr = cl * (B(xl) * nl - B(-xl) * nc), cr * (B(xr) * nc - B(-xr) * nr)
                flux = el * hp * Fl - er * hm * Fr
            moving = (flux + fac * dti * (jnp.exp(ls) * before - nc)) * scale
            # with sites `occupancy`'s profile: ln n + w is Boltzmann's
            steady = (lc_ if inv is None else lc_ + wc) - ls + sn * Vc / Vt
            return jnp.where(m_i > 0, jnp.where(dti > 0, moving, steady), lc_)

        args = (V[:-2], Vm, V[2:], full[:-2, col], full[1:-1, col], full[2:, col], lslot)
        value = r(*args)
        z = jnp.zeros(NP)
        d = [jax.jvp(r, args, tuple(one if j == k else z for j in range(7)))[1] for k in range(7)]
        # the time term's derivative in the ion's own logarithm, per unit of `dti`
        m = jnp.where(m_i > 0, -fac * jnp.exp(full[1:-1, col]) * scale, 0.0)
        return value, d, m

    out, masses = [], []
    for sn, col, mfull, mu_m, mu_p, before, lslot, inv in (
        (-1.0, 3, ma, s["mua_m"], s["mua_p"], tr["ions"]["a"], la_pt,
         ion["a_inv"] if sites else None),
        (1.0, 4, mc, s["muc_m"], s["muc_p"], tr["ions"]["c"], lc_pt,
         ion["c_inv"] if sites else None),
    ):  # fmt: skip
        value, d, m = species(sn, col, mfull, mu_m, mu_p, before, lslot, inv)
        masses.append(m)
        F5 = F5.at[:, col].set(value)
        A5 = A5.at[:, col, 0].set(d[0]).at[:, col, col].set(d[3])
        B5 = B5.at[:, col, 0].set(d[1]).at[:, col, col].set(d[4])
        C5 = C5.at[:, col, 0].set(d[2]).at[:, col, col].set(d[5])
        out.append(d[6])
    U5 = U5.at[:, 3, :ka].set(out[0][:, None] * ion["a_slots"][:, 1:-1].T)
    U5 = U5.at[:, 4, ka:].set(out[1][:, None] * ion["c_slots"][:, 1:-1].T)
    if mass:  # the carriers' time terms as `_assemble` adds them, the ions' (`species`)
        sC = s["sC"]
        M5 = jnp.stack([jnp.zeros(NP), -fac * jnp.exp(full[1:-1, 1]) * sC,
                        -fac * jnp.exp(full[1:-1, 2]) * sC, *masses], -1)  # fmt: skip
        return F5, A5, B5, C5, U5, M5
    return F5, A5, B5, C5, U5


#: Grid points per kernel in the block Thomas sweep: unrolling lets XLA fuse several of the
#: sweep's sequential steps into one kernel, which on a GPU is what the sweep costs.
SWEEP_UNROLL = 8


def _inverse3(m):
    """The inverse of 3×3 matrices (`... × 3 × 3`) by the adjugate: elementwise arithmetic only,
    so that XLA fuses it instead of calling a batched LU per grid point. The rows are
    scaled to their terms' size (`_stencils`), which keeps the determinant well away from
    round-off."""
    a, b, c = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    d, e, f = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    g, h, i = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    co = jnp.stack([
        jnp.stack([e * i - f * h, c * h - b * i, b * f - c * e], -1),
        jnp.stack([f * g - d * i, a * i - c * g, c * d - a * f], -1),
        jnp.stack([d * h - e * g, b * g - a * h, a * e - b * d], -1),
    ], -2)  # fmt: skip
    det = a * co[..., 0, 0] + b * co[..., 1, 0] + c * co[..., 2, 0]
    return co / det[..., None, None]


def _inverse2(m):
    """The inverse of 2×2 matrices by the adjugate."""
    a, b, c, d = m[..., 0, 0], m[..., 0, 1], m[..., 1, 0], m[..., 1, 1]
    inv = 1.0 / (a * d - b * c)
    return jnp.stack([jnp.stack([d, -b], -1), jnp.stack([-c, a], -1)], -2) * inv[..., None, None]


def _inverse5(m):
    """The inverse of the 5×5 blocks of mobile ions in time (`V, ln n, ln p | ln a, ln c`) by
    their partition, elementwise as `_inverse3`: the carriers' 3×3 block `P` (the steady state's,
    well scaled) by its adjugate, then the ions' 2×2 Schur complement `S − R·P⁻¹·Q` by its own
    (an identity where a species is held). The sweep kernel (`jaxdd.sweep`) inverts by the same
    steps, so that it and the scan agree to round-off."""
    P, Q, R, S = m[..., :3, :3], m[..., :3, 3:], m[..., 3:, :3], m[..., 3:, 3:]
    Pi = _inverse3(P)
    PiQ, RPi = _mm(Pi, Q), _mm(R, Pi)
    Si = _inverse2(S - _mm(R, PiQ))
    top = jnp.concatenate([Pi + _mm(PiQ, _mm(Si, RPi)), -_mm(PiQ, Si)], -1)
    bottom = jnp.concatenate([-_mm(Si, RPi), Si], -1)
    return jnp.concatenate([top, bottom], -2)


def _inverse(m):
    """The inverse of square blocks: `_inverse3` for 3×3 (the steady state), `_inverse5` for the
    5×5 blocks of mobile ions in time."""
    return _inverse3(m) if m.shape[-1] == 3 else _inverse5(m)


def _mm(a, b):
    """`a @ b` for small blocks (`... × r × m` times `... × m × k`), written as multiply and sum
    so that XLA fuses it with the arithmetic around it. `@` on such small matrices becomes a
    batched GEMM of its own on a GPU: a kernel per product, launched in every step of a sweep
    and every level of the reduction."""
    return jnp.sum(a[..., :, :, None] * b[..., None, :, :], axis=-2)


#: A small dense system's solve, and one tridiagonal system's: JAX's, or `jaxdd.rocm`'s own.
_solve = rocm.solve if rocm.active() else jnp.linalg.solve
_tridiagonal_solve = rocm.tridiagonal_solve if rocm.active() else jax.lax.linalg.tridiagonal_solve


def _block_thomas(A, B, C, d):
    """Solve the block-tridiagonal system `A[i]·x[i−1] + B[i]·x[i] + C[i]·x[i+1] = d[i]`.

    Parallel cyclic reduction and a hybrid of it with this sweep were built and measured (in
    commits 13a1f61, 9fda49c) and taken out again: slower everywhere — on an A100 at batch 16384
    the sweep 1198 devices/s, the hybrid 824, PCR about a third of the sweep, its log₂ N passes
    over every block bandwidth-bound. docs/solver.md."""

    def forward(carry, blocks):
        c_prev, d_prev = carry
        a, b, c, r = blocks
        m_inv = _inverse(b - _mm(a, c_prev))  # one block
        c_new = _mm(m_inv, c)
        d_new = _mm(m_inv, r - _mm(a, d_prev))
        return (c_new, d_new), (c_new, d_new)

    zero_c = jnp.zeros_like(C[0])
    zero_d = jnp.zeros_like(d[0])
    _, (cp, dp) = jax.lax.scan(forward, (zero_c, zero_d), (A, B, C, d), unroll=SWEEP_UNROLL)

    def backward(x_next, blocks):
        c, r = blocks
        x = r - _mm(c, x_next)
        return x, x

    _, x = jax.lax.scan(backward, zero_d, (cp, dp), reverse=True, unroll=SWEEP_UNROLL)
    return x


@functools.partial(jax.jit, static_argnames="bernoulli_name")
def _newton_step(y, logs, bounds, s, ion, Vt, g_frac, bernoulli_name="exact"):
    """One damped Newton step on the interior unknowns `y` (NP × 3) and the ions'
    normalisations `logs` (`_slots`: `(ln C_anion, ln C_cation)` with one region each).

    Free ions make the system block-tridiagonal bordered by K rows and columns (each
    normalisation enters every Poisson row of its region, its constraint every potential):
    solved by the block Thomas sweep on 1 + K right-hand sides and a K×K Schur complement
    (Sherman–Morrison–Woodbury, docs/solver.md).
    """
    la, lc = _point_logs(logs, ion)
    full = jnp.concatenate([bounds[0][None], y, bounds[1][None]])
    F, A, B, C, U = _assemble(full, s, Vt, g_frac, la, lc, BERNOULLI[bernoulli_name])
    U = _slot_columns(U, ion)

    def constraints(V_interior, logs_):
        V_full = jnp.concatenate([bounds[0][:1], V_interior, bounds[1][:1]])
        return _ion_constraints(V_full, logs_, ion)

    g = constraints(full[1:-1, 0], logs)
    # K outputs of NP + K inputs: reverse mode, K passes (forward mode took NP).
    dg_dV, D = jax.jacrev(constraints, argnums=(0, 1))(full[1:-1, 0], logs)  # K × NP, K × K
    # A slot without ions: its normalisation is held (an identity row).
    D = D + jnp.diag(_held(ion))
    W = jnp.zeros((y.shape[0], 3, logs.shape[0])).at[:, 0, :].set(dg_dV.T)

    X = _block_thomas(A, B, C, jnp.concatenate([-F[..., None], U], axis=-1))
    XF, XU = X[..., 0], X[..., 1:]
    schur = D - jnp.einsum("irk,irl->kl", W, XU)
    d_logs = _solve(schur, -g - jnp.einsum("irk,ir->k", W, XF))
    delta = XF - XU @ d_logs
    # Damping per point, as SIMsalabim limits its potential update (maxDelV): no potential
    # step past 10 V_T and no density step past a factor e^5 (`STEP_CAPS`).
    caps = step_caps(Vt)
    step = density_steps(y, delta, jnp.clip(delta, -caps, caps), s["n_floor"])
    d_logs = jnp.clip(d_logs, -ION_LOG_CAP, ION_LOG_CAP)
    new = y + step
    # Converged by the potential in V_T and the densities relatively — a density far below any
    # that matters (n_floor) is weighted out: its logarithm is round-off at the end.
    weight = density_weights(y, delta, new, s["n_floor"])
    size = jnp.maximum(
        jnp.maximum(jnp.max(jnp.abs(step[:, 0])) / Vt, jnp.max(jnp.abs(step[:, 1:]) * weight)),
        jnp.max(jnp.abs(d_logs)),
    )
    return new, logs + d_logs, size


def _free_ends(full, s):
    """`full` (NP + 2 × 3) with a free end's boundary point at its neighbour's state (`s["free"]`,
    left and right): nothing flows over the end's interval, so the solution is flat across it.
    The rates in the field (Braun's generation, Langevin's in a field-dependent mobility) then see
    no field over that interval, as there is none beyond the surface; nothing else reads the
    boundary point at a free end (`_free_stencils`)."""
    full = full.at[0].set(jnp.where(s["free"][0] > 0, full[1], full[0]))
    return full.at[-1].set(jnp.where(s["free"][1] > 0, full[-2], full[-1]))


def _gauge_row(s):
    """Which of the last point's rows `_gauged` trades for the gauge: in the steady state the
    continuity row of the majority carrier there (`s["gauge_col"]`, 1 electrons, 2 holes), over
    a time step Poisson's (0)."""
    if "tr" not in s:
        return s["gauge_col"]
    return jnp.where(s["tr"]["dti"][-1] > 0, 0.0, s["gauge_col"])


def _gauged(y, s, Vt, F, A, B, C, U):
    """Both ends free: the potential is fixed nowhere, so `V + c` solves the equations wherever
    `V` does, and the Jacobian is singular. Its rows are dependent in one way, and one row of the
    last point is traded for the gauge `V[NP] = s["gauge"]` (`_gauge_row`), a row of that point
    alone, so the system stays block tridiagonal (docs/solver.md, "Free surfaces").

    In the steady state, with no flux over either end, the electrons' rows summed (each over its
    weight `L·h_{i−1}·h_i`) are the holes' (each carrier recombines at the same rate): a
    continuity row follows from the others, that of the majority carrier, whose density its
    neighbour's flux determines well. Over a time step the two sums differ by the change of the
    film's charge, which Poisson's rows (in flux form) hold at 0: Poisson's last row follows from
    the others, the field at the far end 0 from the charge kept. Traded there, a continuity
    row would take Poisson's round-off (its terms reach 1e7 on the graded grid's small
    intervals) times the weight `Δt` gives it, and its density would never settle.
    Where `s["gauge_on"]` is 0 (a batch's device with a contact) the system as it is."""
    row = jnp.zeros(3).at[0].set(1.0 / Vt)
    traded = _gauge_row(s)
    for c in (0, 1, 2):
        on = (s["gauge_on"] > 0) & (traded == c)
        F = F.at[-1, c].set(jnp.where(on, (y[-1, 0] - s["gauge"]) / Vt, F[-1, c]))
        A = A.at[-1, c].set(jnp.where(on, 0.0, A[-1, c]))
        B = B.at[-1, c].set(jnp.where(on, row, B[-1, c]))
        C = C.at[-1, c].set(jnp.where(on, 0.0, C[-1, c]))
        U = U.at[-1, c].set(jnp.where(on, 0.0, U[-1, c]))
    return F, A, B, C, U


def _poisson_row(left, mid, right, s, Vt, ref_left, ref_mid, ref_right, la, lc):
    """Poisson's residual with the quasi-Fermi levels held: `n ∝ exp(V/V_T)`, `p ∝ exp(−V/V_T)`
    from the reference state, as SIMsalabim's `Solve_Poisson` moves them."""
    shift = jnp.stack([left - ref_left[0], mid - ref_mid[0], right - ref_right[0]]) / Vt
    ln_n = jnp.stack([ref_left[1], ref_mid[1], ref_right[1]]) + shift
    ln_p = jnp.stack([ref_left[2], ref_mid[2], ref_right[2]]) - shift
    V = jnp.stack([left, mid, right])
    n, p = jnp.exp(ln_n[1]), jnp.exp(ln_p[1])
    anion, cation = _ion_densities(V[1], la, lc, s, Vt)
    poisson = (
        s["fac_l"] * V[0]
        + s["fac_m"] * V[1]
        + s["fac_u"] * V[2]
        - Q * (n - p + s["dop"] + anion - cation)
    )
    if "tq" in s:
        poisson = poisson + Q * _trap_charge(n, p, s)
    return poisson * s["sP"]


def _on_points(s):
    """The stencils on the interior points: without the interface traps' edges, the
    contacts' surface recombination, the gauge of two free ends and the carriers' statistics
    (a Poisson's start moves the densities as Boltzmann's)."""
    return {k: v for k, v in s.items()
            if k not in ("ti", "ct", "gauge", "gauge_on", "gauge_col", "free", "stat")}  # fmt: skip


_P_AXES = (0, 0, 0, 0, None, 0, 0, 0, 0, 0)
_poisson_jac = jax.vmap(jax.jacfwd(_poisson_row, argnums=(0, 1, 2)), in_axes=_P_AXES)
_poisson_val = jax.vmap(_poisson_row, in_axes=_P_AXES)


#: Newton steps of `_ion_logs` for ions bounded by their sites, and the largest of them.
ION_LOG_STEPS = 40
ION_LOG_START_CAP = 20.0


def _ion_logs(V_full, ion):
    """The normalisations that put each slot's total into its region at `V` (`_slots`):
    Boltzmann's in closed form; for ions bounded by their sites (`occupancy`) from there by
    Newton on the logarithm of their number, which rises with the normalisation (Boltzmann's
    puts fewer bounded ions into the region than it should, so it starts below)."""
    V_full = _free_potential(V_full, ion)
    masks, totals, sign = _slots(ion)

    def number(dens):
        return _ion_number(dens, masks, ion)

    has = totals > 0
    total = jnp.where(has, totals, 1.0)
    shift = sign[:, None] * V_full / ion["Vt"]
    boltz = jnp.where(has, jnp.log(total / jnp.where(has, number(masks * jnp.exp(shift)), 1.0)),
                      0.0)  # fmt: skip
    inv = _slot_inv(ion)
    if inv is None:
        return boltz
    bounded = has & jnp.any(masks * inv > 0, axis=1)

    def step(_, logs):
        occ, d_occ = occupancy(logs[:, None] + shift, inv)
        num, d_num = number(masks * occ), number(masks * d_occ)
        ok = bounded & (num > 0) & (d_num > 0)
        num, d_num = jnp.where(ok, num, 1.0), jnp.where(ok, d_num, 1.0)
        d = jnp.where(ok, -jnp.log(num / total) * num / d_num, 0.0)
        return logs + jnp.clip(d, -ION_LOG_START_CAP, ION_LOG_START_CAP)

    refined = jax.lax.fori_loop(0, ION_LOG_STEPS, step, boltz)
    return jnp.where(bounded, refined, boltz)


@functools.partial(jax.jit, static_argnames="bernoulli_name")
def _noise_step(y, logs, bounds, s, ion, Vt, g_frac, bernoulli_name="exact"):
    """The Newton step that the residual's round-off alone gives at `y`, measured as
    `_newton_step` measures its step: each row's round-off taken as `ε·Σ|∂F/∂y|·|y|` over its
    three points (a term's derivative in `ln n` is the term itself, `ln n` known to `ε·|ln n|`),
    with one sign throughout, which reaches the smooth modes, and solved without the ions'
    border. Pessimistic, by two orders where measured (docs/solver.md, "Convergence").

    Where a carrier accumulates at a blocking contact (`e^(V/V_T)` above equilibrium) the
    fluxes over the layer's small intervals are far larger than the conductance that ties its
    quasi-Fermi level to the other contact, and the step's round-off reaches 1e-4 and more."""
    la, lc = _point_logs(logs, ion)
    full = jnp.concatenate([bounds[0][None], y, bounds[1][None]])
    _, A, B, C, _ = _assemble(full, s, Vt, g_frac, la, lc, BERNOULLI[bernoulli_name])
    a = jnp.abs(full)
    noise = jnp.finfo(full.dtype).eps * (
        jnp.einsum("irc,ic->ir", jnp.abs(A), a[:-2])
        + jnp.einsum("irc,ic->ir", jnp.abs(B), a[1:-1])
        + jnp.einsum("irc,ic->ir", jnp.abs(C), a[2:])
    )
    X = _block_thomas(A, B, C, noise[..., None])[..., 0]
    dens = jnp.exp(y[:, 1:])
    weight = dens / (dens + s["n_floor"][:, None])
    return jnp.maximum(jnp.max(jnp.abs(X[:, 0])) / Vt, jnp.max(jnp.abs(X[:, 1:]) * weight))


_poisson_ion_jac = jax.vmap(jax.jacfwd(_poisson_row, argnums=(8, 9)), in_axes=_P_AXES)


def _twice(args):
    return [jnp.concatenate([a, a]) for a in args]


@jax.custom_batching.custom_vmap
def _tridiagonal(lo, mid, up, rhs):
    """JAX's tridiagonal solve (`rhs` points × 1), a system alone solved as a batch of two: on
    an NVIDIA GPU its solve of a single system loses its digits at some sizes, that of a batch
    does not (docs/solver.md, "Why a Poisson-only start")."""
    two = _twice([a[None] for a in (lo, mid, up, rhs)])
    return jax.vmap(_tridiagonal_solve)(*two)[0]


@_tridiagonal.def_vmap
def _tridiagonal_vmap(axis_size, in_batched, *args):
    args = [a if batched else jnp.broadcast_to(a, (axis_size, *a.shape))
            for a, batched in zip(args, in_batched, strict=True)]  # fmt: skip
    solve = jax.vmap(_tridiagonal_solve)
    if axis_size == 1:  # a batch of one is a single system to JAX
        return solve(*_twice(args))[:1], True
    return solve(*args), True


def _poisson_delta(full, s, ion, Vt, coupled=True):
    """Newton's step in the potential of Poisson's equation alone at `full` (NP + 2 × 3): the
    densities follow the potential, the mobile ions' normalisations are re-fitted to it
    (`_ion_logs`). Without mobile ions each point's step held to 10 V_T, as SimSS's `maxDelV`.

    With mobile ions the step has the normalisations' change with the potential: each moves
    every point of its region, so the tridiagonal Jacobian is bordered by the slots and solved
    as Newton's (Sherman–Morrison–Woodbury, docs/solver.md). Held in the Jacobian, the ions
    would screen every change of the potential that their re-fit undoes, and Poisson would
    crawl. Such a step moves the potential of a region as a whole, so it is damped as a whole,
    its direction kept: scaled so that its largest entry `m` becomes `V_T·ln(1 + m/V_T)` (at
    most 10 V_T), as far as the charge, exponential in the potential, follows its
    linearisation. Clipped point by point it breaks the ions' number, which the next re-fit
    undoes, and Poisson walks at the cap (docs/solver.md, "Why a Poisson-only start").
    `coupled` False: a device known to have no mobile ions, the tridiagonal step alone."""
    V = full[:, 0]
    logs = _ion_logs(V, ion)
    args = (_on_points(s), Vt, full[:-2], full[1:-1], full[2:], *_point_logs(logs, ion))
    F = _poisson_val(V[:-2], V[1:-1], V[2:], *args)
    lo, mid, up = _poisson_jac(V[:-2], V[1:-1], V[2:], *args)
    lo, up = lo.at[0].set(0.0), up.at[-1].set(0.0)
    dV = _tridiagonal(lo, mid, up, -F[:, None])[:, 0]
    cap = STEP_CAPS[0] * Vt
    if not coupled:
        return jnp.clip(dV, -cap, cap)

    def constraints(V_interior, logs_):
        return _ion_constraints(jnp.concatenate([V[:1], V_interior, V[-1:]]), logs_, ion)

    U = _slot_columns(jnp.stack(_poisson_ion_jac(V[:-2], V[1:-1], V[2:], *args), -1)[:, None],
                      ion)[:, 0]  # fmt: skip
    W, D = jax.jacrev(constraints, argnums=(0, 1))(V[1:-1], logs)  # K × NP, K × K
    # One column at a time: on a GPU a batched solve of several right-hand sides at once takes
    # 150 times one of a single one (JAX 0.12, cuSPARSE; docs/solver.md).
    XU = jnp.concatenate(
        [_tridiagonal(lo, mid, up, U[:, k, None]) for k in range(U.shape[1])],
        axis=-1,
    )
    z = _solve(D + jnp.diag(_held(ion)) - W @ XU, -constraints(V[1:-1], logs) - W @ dV)
    step = dV - XU @ z
    m = jnp.max(jnp.abs(step)) / Vt
    safe = jnp.where(m > 0, m, 1.0)
    step = step * jnp.where(m > 0, jnp.minimum(jnp.log1p(safe), STEP_CAPS[0]) / safe, 1.0)
    return jnp.where(jnp.any(_slots(ion)[1] > 0), step, jnp.clip(dV, -cap, cap))


@functools.partial(jax.jit, static_argnames="coupled")
def _poisson_step(y, bounds, s, ion, Vt, coupled=True):
    """One Newton step of Poisson's equation alone (`_poisson_delta`)."""
    full = jnp.concatenate([bounds[0][None], y, bounds[1][None]])
    dV = _poisson_delta(full, s, ion, Vt, coupled)
    shift = dV / Vt
    new = y + jnp.stack([dV, shift, -shift], axis=-1)
    return new, jnp.max(jnp.abs(shift))


def _current(dev: Device, V, n, p, g_frac, B=bernoulli) -> float:
    """SIMsalabim's `Calc_Curr_Int` for both carriers, or `Calc_Curr_Diff` with
    `dev.curr_diff` (Bernoulli function `B`), averaged as `Calc_All_Currents`. With a free end
    0: in the steady state the current is the same everywhere, and nothing flows over that end."""
    if any(dev.free):
        return 0.0
    Vt, x, h, L = dev.Vt, dev.x, dev.h, dev.L
    NP = len(x) - 2
    s_all = {key: np.zeros(NP + 2) for key in ("kd", "ni2", "Nt", "Cn", "Cp", "nt0", "pt0")}
    kd = np.asarray(dev.k_direct, dtype=float).copy()
    G = np.asarray(dev.G, dtype=float).copy()
    if dev.langevin_field is not None or dev.braun is not None:  # the rates in the field
        rates = _point_rates(V[:-2], V[1:-1], V[2:], _stencils(dev))
        kd[1:-1] = np.asarray(rates[0])
        G[1:-1] *= np.asarray(rates[1])
    s_all.update(kd=kd, ni2=dev.ni**2, Nt=dev.srh_Nt, Cn=dev.srh_Cn,
                 Cp=dev.srh_Cp, nt0=dev.srh_nt0, pt0=dev.srh_pt0)  # fmt: skip
    if dev.statistics != "boltzmann":
        s_all["stat"] = {dev.statistics: 1.0 / np.asarray(dev.N_c)}
    if dev.auger_n is not None:  # Auger (jaxdd's)
        s_all.update(an=dev.auger_n, ap=dev.auger_p)
    R = np.asarray(_recombination(n, p, s_all))
    R_int = (np.zeros(NP + 2), np.zeros(NP + 2))
    if dev.interface is not None:
        R_int = tuple(np.asarray(r) for r in _interface_points(n, p, dev.interface)[:2])

    def carrier(sn, Vg, dens, mu, R_i):
        U = R + R_i - G * g_frac
        U[0] = U[-1] = 0.0
        dx = np.diff(x[: NP + 1])
        ev = np.exp(sn * Vg[: NP + 1] / Vt)
        int_u = np.concatenate([[0.0], np.cumsum(0.5 * dx * (U[:NP] + U[1 : NP + 1]))])
        single = np.sum(0.5 * dx * (ev[:-1] / mu[:NP] + ev[1:] / mu[1 : NP + 1]))
        double = np.sum(
            0.5 * dx * (ev[:-1] * int_u[:-1] / mu[:NP] + ev[1:] * int_u[1:] / mu[1 : NP + 1])
        )
        K = (Vt * (sn * dens[NP + 1] * np.exp(sn * Vg[NP + 1] / Vt)
                   - sn * dens[0] * np.exp(sn * Vg[0] / Vt)) - sn * double) / single  # fmt: skip
        J = np.zeros(NP + 1)
        J[0] = Q * K
        J[1:] = Q * K + np.cumsum(sn * Q * L * h[1 : NP + 1] * U[1 : NP + 1])
        if dev.curr_diff:  # each interval's Scharfetter–Gummel flux (`Calc_Curr_Diff`)
            dV = sn * np.diff(Vg) / Vt
            B_minus, B_plus = np.asarray(B(-dV)), np.asarray(B(dV))
            J = sn * Q * mu[: NP + 1] * Vt * (dens[1:] * B_minus - dens[:-1] * B_plus)
            J = J / (L * h[: NP + 1])
        # SIMsalabim then sets the current across each interface to the one before it plus the
        # current through the interface traps; the points after keep their values.
        for i in dev.i1[:-1]:
            J[i] = J[i - 1] + sn * 0.5 * Q * L * h[i] * (R_i[i] + R_i[i + 1])
        return J

    mu_n, mu_p = dev.mu_n, dev.mu_p
    if dev.mob_field is not None:  # each interval's mobility in its own field
        dV = np.sqrt(np.abs(np.diff(V)))
        mu_n = np.concatenate([mu_n[:-1] * np.exp(dev.mob_field[0][:-1] * dV), mu_n[-1:]])
        mu_p = np.concatenate([mu_p[:-1] * np.exp(dev.mob_field[1][:-1] * dV), mu_p[-1:]])
    Vgn, Vgp = V + dev.offset_n, V + dev.offset_p
    w = _carrier_excess(jnp.log(jnp.asarray(n)), jnp.log(jnp.asarray(p)), s_all)
    if w is not None:  # another statistics: the excess potentials beside the potential, as the
        # flux has them (`_assemble`), in both the integral and the differential form
        Vgn, Vgp = Vgn - Vt * np.asarray(w[0]), Vgp + Vt * np.asarray(w[1])
    Jn = carrier(-1, Vgn, n, mu_n, R_int[0])
    Jp = carrier(1, Vgp, p, mu_p, R_int[1])
    total = Jn + Jp
    # With the anode on the left SIMsalabim turns every current's sign.
    return -dev.left_elec * float(np.sum(h[: NP + 1] * total) / np.sum(h[: NP + 1]))


def _initial(dev: Device, Vint: float, g_frac: float | None = None):
    """SIMsalabim's `Init_Pot_Dens_Ions_Traps`: linear potential, linear Fermi level. With a
    free end (`_initial_free`) a flat potential instead."""
    if any(dev.free):
        return _initial_free(dev, Vint, dev.G_frac if g_frac is None else g_frac)
    x, L = dev.x, dev.L
    e = dev.left_elec  # −1: the left electrode the cathode, 1 the anode
    V = dev.V0 + 0.5 * e * Vint + x * (dev.VL - dev.V0 - e * Vint) / L
    EF = dev.W_L - x * (dev.W_L - dev.W_R) / L
    n = dev.N_c * np.exp(-(EF - dev.E_c) / dev.Vt)
    p = dev.ni**2 / n
    return np.stack([V, np.log(n), np.log(p)], -1)


def _initial_free(dev: Device, Vint: float, g_frac: float):
    """The start with a free end: with one contact its potential and Fermi level everywhere
    (equilibrium with it, but for the charge); with none (`_balanced`) the potential 0, the
    gauge (`_gauged`), and each point neutral at one quasi-Fermi level splitting, the one at
    which the device recombines what it generates. That start matters: without a contact only
    recombination fixes how many carriers there are, so far from it Newton's system is
    conditioned beyond what the block sweep resolves (docs/solver.md, "Free surfaces")."""
    e = dev.left_elec
    if all(dev.free):
        s = _stencils(dev)
        ln_n, ln_p = (np.asarray(a) for a in _balanced_logs(
            s["dop"], dev.ni[1:-1], dev.N_c[1:-1], dev.Vt, g_frac * dev.G[1:-1], s,
            _volumes(s, dev.L)))  # fmt: skip
        ln_n, ln_p = np.pad(ln_n, 1, mode="edge"), np.pad(ln_p, 1, mode="edge")
        return np.stack([np.zeros_like(dev.x), ln_n, ln_p], -1)
    else:
        V_c, W = ((dev.VL - 0.5 * e * Vint, dev.W_R) if dev.free[0]
                  else (dev.V0 + 0.5 * e * Vint, dev.W_L))  # fmt: skip
        V = np.full_like(dev.x, V_c)
        n = dev.N_c * np.exp(-(W - dev.E_c) / dev.Vt)
    p = dev.ni**2 / n
    return np.stack([V, np.log(n), np.log(p)], -1)


def _balanced_logs(dop, ni, N_c, Vt, gen, s, vol):
    """`ln n`, `ln p` at the interior points, each neutral by its doping (`dop = N_A − N_D`) at
    one splitting `mu`, `n·p = n_i²·e^(mu/V_T)`, the one at which the device's recombination
    (bulk and surfaces, `_recombination` over the control volumes `vol`) equals its generation
    `gen` (the rate at each point): by bisection between 0 and the widest gap; equilibrium in
    the dark. In JAX (`batch._initial` too)."""
    D = -dop
    ln_ni2 = 2 * jnp.log(ni)

    def logs(mu):
        # The majority from the quadratic, the minority from the product (no cancellation).
        root = jnp.sqrt(D**2 + 4 * jnp.exp(ln_ni2 + mu / Vt))
        ln_big = jnp.log(0.5 * (jnp.abs(D) + root))
        ln_small = ln_ni2 + mu / Vt - ln_big
        return jnp.where(D >= 0, ln_big, ln_small), jnp.where(D >= 0, ln_small, ln_big)

    def excess(mu):
        ln_n, ln_p = logs(mu)
        return jnp.sum(vol * (_recombination(jnp.exp(ln_n), jnp.exp(ln_p), s) - gen))

    def halve(_, bounds):
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        low = excess(mid) < 0
        return jnp.where(low, mid, lo), jnp.where(low, hi, mid)

    hi = jnp.max(2 * jnp.log(N_c) - ln_ni2) * Vt  # the widest gap: no splitting beyond it
    lo, hi = jax.lax.fori_loop(0, 60, halve, (jnp.zeros(()), hi))
    lit = jnp.sum(vol * gen) > 0
    return logs(jnp.where(lit, 0.5 * (lo + hi), 0.0))


def _volumes(s, L):
    """Each interior point's control volume (m), a free end's reaching to its surface."""
    return s["fac"] / (L * s["hm"] * s["hp"])


def _mirrored(dev: Device, full):
    """`full` (NP + 2 × 3) with each free end's boundary point its neighbour's state: nothing
    flows over the end's interval, so the solution is flat across it."""
    full = np.array(full)
    if dev.free[0]:
        full[0] = full[1]
    if dev.free[1]:
        full[-1] = full[-2]
    return full


def _ion_setup(dev: Device) -> dict:
    """What the ions' constraints need, over the full grid: each species' mobile regions
    (`_slots`), one slot each, or its one region's mask and total."""
    xp = jnp if isinstance(dev.anion_total, jax.Array) else np

    def slots(mask, total, masks, totals):
        if masks is None:
            return mask[None].astype(float), xp.reshape(xp.asarray(total, dtype=float), (1,))
        return masks.astype(float), totals

    a_slots, a_totals = slots(dev.anion_mask, dev.anion_total, dev.anion_slots, dev.anion_totals)
    c_slots, c_totals = slots(dev.cation_mask, dev.cation_total, dev.cation_slots,
                              dev.cation_totals)  # fmt: skip
    out = {"Vt": dev.Vt, "hL": dev.h[:-1] * dev.L, "a_slots": a_slots, "a_totals": a_totals,
           "c_slots": c_slots, "c_totals": c_totals,
           "free": np.array([float(f) for f in dev.free])}  # fmt: skip
    if any(dev.free):  # the ions counted over the control volumes (`_ion_number`)
        s = _stencils(dev, xp)
        out["vol"] = xp.concatenate([xp.zeros(1), _volumes(s, dev.L), xp.zeros(1)])
        out["by_volume"] = xp.asarray(1.0)
    if _has_sites(dev):
        out["a_inv"] = _inverse_sites(dev.anion_max, len(dev.x), xp)
        out["c_inv"] = _inverse_sites(dev.cation_max, len(dev.x), xp)
    return out


def _has_sites(dev: Device) -> bool:
    """Whether the device's ions are bounded by their sites (`Device.anion_max`)."""
    return dev.anion_max is not None or dev.cation_max is not None


def _inverse_sites(n_max, size, xp=np):
    """1/N_max at each point (`occupancy`), 0 where it is infinite or not given."""
    if n_max is None:
        return xp.zeros(size)
    return 1.0 / n_max


#: The ions' density in the stages of a start that does not converge at once (`_scan`,
#: `batch._start`), each a share of the device's, its mobile and immobile ions alike: from a
#: start far off Newton can cycle on a device with many ions (docs/solver.md, "Many ions").
ION_DENSITY_STAGES = (1 / 64, 1 / 16, 1 / 4, 1.0)


def _scaled_ions(s: dict, ion: dict, share) -> tuple[dict, dict]:
    """`s` and `ion` with every ion's density, mobile and fixed, `share` of its own."""
    s = dict(s, a_fix=s["a_fix"] * share, c_fix=s["c_fix"] * share)
    return s, dict(ion, a_totals=ion["a_totals"] * share, c_totals=ion["c_totals"] * share)


def _unbounded(s: dict, ion: dict) -> tuple[dict, dict]:
    """`s` and `ion` with the ions' sites removed: Boltzmann's ions, the start of a solve with
    bounded ones (`solve_jv`, `batch._solve_one`)."""
    return ({k: v for k, v in s.items() if k not in ("a_inv", "c_inv")},
            {k: v for k, v in ion.items() if k not in ("a_inv", "c_inv")})  # fmt: skip


def _freeze(s: dict, ion: dict, y, logs, bounds, Vt) -> tuple[dict, dict]:
    """The mobile ions of the solution `y` as fixed densities, no longer solved for (SimSS's
    `fixIons` with `simss/fixed_ions.patch`: frozen after the pre-bias, in Poisson's equation
    too)."""
    V = y[:, 0]
    la, lc = _point_logs(logs, ion)
    s = dict(s)
    s["a_fix"], s["c_fix"] = _ion_densities(V, la, lc, s, Vt)
    s["a_mask"] = jnp.zeros_like(s["a_mask"])
    s["c_mask"] = jnp.zeros_like(s["c_mask"])
    ion = dict(ion)
    for k in ("a_slots", "a_totals", "c_slots", "c_totals"):
        ion[k] = ion[k] * 0
    return s, ion


def solve_jv(dev: Device, voltages: np.ndarray, g_frac: float | None = None,
             tol: float = 1e-10, max_iter: int = 200,
             bernoulli_name: str = "exact") -> JVResult:  # fmt: skip
    """The J-V curve at `voltages` (internal = external here), each solved from the last.

    With `preCond`, the device is first solved at `Vpre` with its ions free; with `fixIons`
    they are then held for the scan (SIMsalabim's sequence, `fixIons` as patched in `simss/`).
    """
    g_frac = dev.G_frac if g_frac is None else g_frac
    J, conv, its = [], [], []
    for Vint, full, ok, it, _ in _scan(dev, voltages, g_frac, tol, max_iter, bernoulli_name):
        V_, n_, p_ = full[:, 0], np.exp(full[:, 1]), np.exp(full[:, 2])
        J.append(
            _current(dev, V_, n_, p_, g_frac, BERNOULLI[bernoulli_name])
            + (float(Vint) / dev.R_shunt if dev.R_shunt > 0 else 0.0)
        )
        conv.append(ok)
        its.append(it)
    V, J = np.asarray(voltages, dtype=float), np.array(J)
    return JVResult(V, J, np.array(conv), np.array(its), V + J * dev.R_series)


def solve_state(dev: Device, Vint: float = 0.0, g_frac: float | None = None,
                tol: float = 1e-10, max_iter: int = 200,
                bernoulli_name: str = "exact") -> StateResult:  # fmt: skip
    """The steady state at the internal voltage `Vint`: its profiles, the quasi-Fermi level
    splitting and what photoluminescence measures (`StateResult`). With one free end `Vint`
    only moves the potential's gauge, with two it is not used (docs/model.md, "Free surfaces").
    """
    g_frac = dev.G_frac if g_frac is None else g_frac
    (_, full, ok, it, ions), = _scan(dev, np.array([Vint], dtype=float), g_frac, tol, max_iter,
                              bernoulli_name)  # fmt: skip
    V, n, p = full[:, 0], np.exp(full[:, 1]), np.exp(full[:, 2])
    ni2 = dev.ni**2
    s = _stencils(dev)
    w = _carrier_excess(jnp.asarray(full[:, 1]), jnp.asarray(full[:, 2]), s)
    excess_sum = 0.0 if w is None else np.asarray(w[0] + w[1])  # the QFLS's own part
    i = slice(1, -1)
    vol = _volumes(s, dev.L)
    k = np.asarray(dev.k_direct)[i]
    if dev.langevin_field is not None or dev.braun is not None:  # the rate in the field
        k = np.asarray(_point_rates(V[:-2], V[1:-1], V[2:], s)[0])
    rad = np.sum(vol * k * n[i] * p[i])
    rad0 = np.sum(vol * k * ni2[i])
    gen = g_frac * np.sum(vol * np.asarray(dev.G)[i])
    return StateResult(
        x=np.asarray(dev.x), V=V, n=n, p=p, qfls=dev.Vt * (np.log(n * p / ni2) + excess_sum),
        implied_voc=float(dev.Vt * np.log(rad / rad0)) if rad0 > 0 else float("nan"),
        plqy=float((rad - rad0) / gen) if gen > 0 else float("nan"),
        J=_current(dev, V, n, p, g_frac, BERNOULLI[bernoulli_name]), converged=bool(ok),
        anion=np.asarray(ions[0]), cation=np.asarray(ions[1]),
        iterations=int(it),
    )  # fmt: skip


def _ions_on_grid(y, logs, s, ion, Vt):
    """The ions (anions, cations; m⁻³) of the interior solution `y` with `logs`, mobile and
    fixed (`s` after any freezing), on all `NP + 2` points, the boundary points their
    neighbours'."""
    la, lc = _point_logs(logs, ion)
    anion, cation = _ion_densities(y[:, 0], la, lc, s, Vt)
    return jnp.pad(anion, 1, mode="edge"), jnp.pad(cation, 1, mode="edge")


def _scan(dev: Device, voltages, g_frac, tol, max_iter, bernoulli_name):
    """`solve_jv`'s sequence of solves: yields each voltage's `(Vint, full, converged,
    iterations, ions)`, `full` the solution on all `NP + 2` points (`_with_contacts`,
    `_mirrored`), `ions` `_ions_on_grid`'s."""
    s = jax.tree_util.tree_map(jnp.asarray, _stencils(dev))
    ion = {k: jnp.asarray(v) if isinstance(v, np.ndarray) else v
           for k, v in _ion_setup(dev).items()}  # fmt: skip
    first = dev.V_pre if dev.pre_cond else float(voltages[0])
    y_full = _initial(dev, first, g_frac)
    y = jnp.asarray(y_full[1:-1])
    logs = _ion_logs(jnp.asarray(y_full[:, 0]), ion)

    def bounds_at(Vint):
        return jnp.array([
            [dev.V0 + 0.5 * dev.left_elec * Vint, np.log(dev.n_left), np.log(dev.p_left)],
            [dev.VL - 0.5 * dev.left_elec * Vint, np.log(dev.n_right), np.log(dev.p_right)],
        ])  # fmt: skip

    def solution_branch(y, s, Vint):
        """Each contact's branch at the solution `y` of `Vint`, with that voltage's contacts:
        the start of the next voltage's (`settle`)."""
        if "ct" not in s:
            return None
        b = bounds_at(Vint)
        full = jnp.concatenate([b[0][None], y, b[1][None]])
        return _contact_branch(full, s, dev.Vt, BERNOULLI[bernoulli_name])

    def settle(y, logs, s, ion, Vint, held=None):
        """Newton to `tol`, or to the round-off floor: a step below `ROUND_OFF_FLOOR` that has
        stopped falling for `STALL_STEPS` iterations. With finite surface recombination, each
        contact's branch held from the start (`held`, else decided at `y`) and changed only
        near convergence (`BRANCH_FLIP_SIZE`); converged only where it holds at the solution."""
        bounds = bounds_at(Vint)
        B = BERNOULLI[bernoulli_name]
        contacts = "ct" in s

        def branch(y, held=None):
            full = jnp.concatenate([bounds[0][None], y, bounds[1][None]])
            return _contact_branch(full, s, dev.Vt, B, held)

        if contacts and held is None:
            held = branch(y)
        sizes: list[float] = []
        floor = None  # the problem's round-off floor (`_noise_step`), once steps stall above 1e-6
        steps = 0
        while steps < max_iter:
            s_now = dict(s, ct=dict(s["ct"], branch=held)) if contacts else s
            y, logs, size = _newton_step(y, logs, bounds, s_now, ion, dev.Vt, g_frac,
                                         bernoulli_name)  # fmt: skip
            steps += 1
            sizes.append(float(size))
            if np.isnan(sizes[-1]):  # no later step is a number either: the iterate is lost
                return y, logs, False, steps
            recent = sizes[-STALL_STEPS - 1 :]
            done = sizes[-1] < tol or (
                len(recent) > STALL_STEPS and max(recent) < ROUND_OFF_FLOOR
                and min(recent[1:]) >= 0.1 * recent[0])  # fmt: skip
            if not done and len(recent) > STALL_STEPS and max(recent) < NOISE_FLOOR_CAP:
                if floor is None:
                    floor = float(_noise_step(y, logs, bounds, s_now, ion, dev.Vt, g_frac,
                                              bernoulli_name=bernoulli_name))  # fmt: skip
                done = max(recent) < floor
            if contacts and (done or sizes[-1] < BRANCH_FLIP_SIZE):
                now = branch(y, held)
                if bool(jnp.any(now != held)):
                    held, sizes, done, floor = now, [], False, None
            if done:
                return y, logs, True, steps
        return y, logs, False, steps

    mobile = bool(
        np.any(np.asarray(ion["a_totals"]) > 0) or np.any(np.asarray(ion["c_totals"]) > 0)
    )

    def poisson_start(y, s_, ion_):
        for _ in range(max_iter):
            y, size = _poisson_step(y, bounds_at(first), s_, ion_, dev.Vt, coupled=mobile)
            if float(size) < 1e-8:
                break
        b = bounds_at(first)
        return y, _ion_logs(jnp.concatenate([b[0][:1], y[:, 0], b[1][:1]]), ion_)

    # Ions bounded by their sites: from the solution with Boltzmann's ions, else (where that
    # does not converge bounded) from Poisson's with the bounded ions (docs/solver.md).
    s_free, ion_free = _unbounded(s, ion) if "a_inv" in s else (s, ion)
    y0 = y
    y, logs = poisson_start(y0, s_free, ion_free)
    if "tq" in s:
        # Charged bulk traps: from the start Newton finds no way to the solution (each density
        # step moves the traps' charge and so the potential, every step at its cap); from the
        # solution with the traps neutral it does, in a few steps (docs/solver.md).
        neutral = dict(s_free, tq=jnp.zeros_like(s["tq"]))
        y_n, logs_n, ok, _ = settle(y, logs, neutral, ion_free, first)
        if ok:
            y, logs = y_n, logs_n
    if mobile or "a_inv" in s:
        # Boltzmann's ions at once, else through a share of them (`ION_DENSITY_STAGES`: from a
        # start far off Newton can cycle on a device with many ions, docs/solver.md, "Many ions").
        y_f, logs_f, ok, _ = settle(y, logs, s_free, ion_free, first)
        if not ok and mobile:
            y_c, logs_c, before = y, logs, 1.0
            for share in ION_DENSITY_STAGES:
                s_k, ion_k = _scaled_ions(s_free, ion_free, share)
                logs_c = logs_c + np.log(share / before)
                y_c, logs_c, ok, _ = settle(y_c, logs_c, s_k, ion_k, first)
                before = share
                if not ok:
                    break
            if ok:
                y_f, logs_f = y_c, logs_c
        if "a_inv" in s:
            if ok:
                y_f, logs_f, ok, _ = settle(y_f, logs_f, s, ion, first)
            y, logs = (y_f, logs_f) if ok else poisson_start(y0, s, ion)
        elif ok:
            y, logs = y_f, logs_f
    # Each voltage's contacts start in the branches of the last converged solution, not in those
    # its start shows: that is the last solution with the new voltage's contacts, the change of
    # voltage across the contact's interval alone, which can show a carrier extracted that is
    # not (docs/solver.md, "Contacts with finite surface recombination").
    held = None
    if dev.pre_cond:
        y, logs, ok, _ = settle(y, logs, s, ion, dev.V_pre)
        if not ok:
            raise RuntimeError(f"no convergence at the pre-bias {dev.V_pre} V")
        held = solution_branch(y, s, dev.V_pre)
        if dev.fix_ions:
            s, ion = _freeze(s, ion, y, logs, None, dev.Vt)

    for Vint in voltages:
        y_new, logs_new, ok, it = settle(y, logs, s, ion, float(Vint), held)
        bounds = bounds_at(float(Vint))
        full = _mirrored(dev, _with_contacts(
            jnp.concatenate([bounds[0][None], jnp.asarray(y_new), bounds[1][None]]), s, dev.Vt,
            BERNOULLI[bernoulli_name]))  # fmt: skip
        # Each voltage starts from the last converged solution: a failed one costs that
        # voltage, not the rest of the scan.
        if ok and np.isfinite(full).all() and np.isfinite(np.asarray(logs_new)).all():
            y, logs = y_new, logs_new
            held = solution_branch(y, s, float(Vint))
        yield Vint, full, ok, it, _ions_on_grid(y_new, logs_new, s, ion, dev.Vt)
