"""A SIMsalabim device on its grid, jaxdd's graded one or SIMsalabim's: the static arrays the
solver reads.

Follows SIMsalabim 5.36 (`Units/DDRoutines.pas`: `Make_Grid`, `Define_Layers`,
`Update_Gen_Pot`, `Init_Generation_Profile`, `Init_Trapping`, `Calc_Elec_Mob`), so that both
solve the same discrete equations.

A device is split in two (`device_parameters`): its **structure** — the grid's points per layer,
which layers generate light, hold traps or mobile ions, the pre-bias sequence — and its
**parameters**, the numbers (thicknesses, energies, densities, mobilities, …). One set of
formulas (`device_arrays`) makes the arrays from both, in NumPy (`build_device`: once per device,
then handed to JAX) or in `jax.numpy` (`batch.device_tree`: differentiable in the parameters).
"""

from __future__ import annotations

import dataclasses
import io
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from jaxdd import statistics as carrier_statistics
from jaxdd.constants import EPS_0, K_B, Q
from jaxdd.optics import HC_Q, optical_data, spectrum_on
from jaxdd.optics import generation as optics_generation
from jaxdd.simss_input import Layer, Setup, check_supported, ion_regions

__all__ = [
    "GRIDS",
    "GRID_SPLITS",
    "LANGEVIN_MOBILITIES",
    "SURFACE_MODELS",
    "Device",
    "Structure",
    "build_device",
    "device_arrays",
    "device_parameters",
    "layer_points",
    "make_grid",
]

#: SIMsalabim's `MinGridPointsPerLayer`.
MIN_GRID_POINTS_PER_LAYER = 5

#: How `layer_points` evaluates `Make_Grid`'s share of the points (docs/differences.md §5):
#: "exact" in rational arithmetic from the input's decimal values, "simss" as SimSS 5.36's
#: 10-byte reals round it.
GRID_SPLITS = ("exact", "simss")

#: The significand of SimSS's `myReal`, the x87 80-bit extended type.
_EXTENDED_BITS = 64


def _extended(q: Fraction) -> Fraction:
    """`q` rounded to the nearest 80-bit extended value, ties to even (x87's default)."""
    if q == 0:
        return q
    sign, q = (-1, -q) if q < 0 else (1, q)
    e = q.numerator.bit_length() - q.denominator.bit_length()
    if q < Fraction(2) ** e:
        e -= 1
    scaled = q / Fraction(2) ** (e - _EXTENDED_BITS + 1)  # in [2^63, 2^64)
    whole = scaled.numerator // scaled.denominator
    rest = scaled - whole
    if rest > Fraction(1, 2) or (rest == Fraction(1, 2) and whole % 2):
        whole += 1
    return sign * whole * Fraction(2) ** (e - _EXTENDED_BITS + 1)


def layer_points(thicknesses: Sequence[str | float], NP: int, split: str = "exact") -> list[int]:
    """The points `Make_Grid` gives each layer beyond its first:
    `max(MinGridPointsPerLayer, FLOOR((NP − n_thin·MinGridPointsPerLayer)·L/(Ltot − L_thin)))`,
    a layer being thin where `NP·L/Ltot` is below `MinGridPointsPerLayer`.

    Where the share is a whole number in exact arithmetic (every layer but one thin, or
    thicknesses in simple ratios), `FLOOR` decides by the last bit: SimSS's 10-byte reals land
    below it on some stacks, float64 on others. `split` "exact" takes the share in rational
    arithmetic from the decimal values (a float is read as its shortest decimal, `repr`);
    "simss" repeats SimSS's operations in its order, each rounded to an 80-bit extended
    value, the input read as its nearest one.
    """
    if split not in GRID_SPLITS:
        raise ValueError(f"split {split!r}: one of {GRID_SPLITS}")
    exact = [Fraction(L if isinstance(L, str) else repr(float(L))) for L in thicknesses]
    r = (lambda q: q) if split == "exact" else _extended
    values = [r(L) for L in exact]
    total = Fraction(0)
    for L in values:
        total = r(total + L)
    thin = [L for L in values if r(r(NP * L) / total) < MIN_GRID_POINTS_PER_LAYER]
    thin_total = Fraction(0)
    for L in thin:
        thin_total = r(thin_total + L)
    free = NP - len(thin) * MIN_GRID_POINTS_PER_LAYER
    rest = r(total - thin_total)
    shares = [r(free * r(L / rest)) for L in values]
    return [max(MIN_GRID_POINTS_PER_LAYER, s.numerator // s.denominator) for s in shares]


def _sub_grid(m: int, grad: float) -> np.ndarray:
    """SIMsalabim's `Make_Sub_Grid` before its scaling: an exponential grid of `m + 1` points,
    symmetric in the layer."""
    h = np.ones(m + 1)
    ending = round(0.5 * m)
    for i in range(ending + 1):
        h[i] = np.exp(grad * (1.0 / ending - 1.0 / (i + 1)))
        h[m - i] = h[i]
    return h


def _layout(thicknesses: Sequence[str | float], NP: int, grad: float, split: str):
    """What `make_grid` takes from the thicknesses that is not smooth in them: the points per
    layer, `i0`, `i1`, `lid`, and each point's unscaled spacing with its layer's sum."""
    counts = layer_points(thicknesses, NP, split)
    n_layers = len(counts)
    raw = np.zeros(NP + 2)
    norm = np.zeros(n_layers)
    lid = np.zeros(NP + 2, dtype=int)
    i0, i1 = [], []
    istart = 0
    for k in range(n_layers):
        ifinish = istart + counts[k]
        i0.append(istart)
        i1.append(ifinish)
        if k == n_layers - 1:
            ifinish = NP + 1
        raw[istart : ifinish + 1] = _sub_grid(ifinish - istart, grad)
        norm[k] = raw[istart : ifinish + 1].sum()
        lid[istart : ifinish + 1] = k
        istart = ifinish + 1
    i1[-1] = NP + 1
    return i0, i1, lid, raw, norm


#: The grids `build_device` takes (`grid`): jaxdd's, graded geometrically towards every layer's
#: ends (`_graded_layout`, the default), or SIMsalabim's `Make_Grid` (SimSS's own).
GRIDS = ("simss", "graded")
#: The graded grid's points per e-fold of the distance to a layer's end, and the distance at
#: which the grading starts (m): `V_T/E` at the fields of ions accumulated at an interface
#: (1e9 V/m) is 3e-11 m, where the densities change by e at every step.
GRADED_POINTS_PER_EFOLD = 6.0
GRADED_SMALLEST = 3e-12


def _contact_d0(layer, T: float) -> float:
    """The graded grid's `d0` at a contact under another statistics than Boltzmann's: the
    contact layer's Debye length at its band's density of states, `√(ε·V_T/(q·N_c))` (from the
    input's values; the grid stays what they make it), and not below `GRADED_SMALLEST`. There a
    carrier's accumulation is bounded by `N_c`, and that is the shortest length it varies on;
    finer intervals only multiply the step's round-off at a blocking contact
    (`ε·|ln p|·(p_layer/p_bulk)·(L/h)`, docs/solver.md "A floor above 1e-6")."""
    eps = EPS_0 * float(layer.raw["eps_r"])
    debye = np.sqrt(eps * K_B * T / Q / (Q * float(layer.raw["N_c"])))
    return max(GRADED_SMALLEST, float(debye))


def _graded_layout(thicknesses: Sequence[str | float], NP: int,
                   beta: float = GRADED_POINTS_PER_EFOLD, d0: float = GRADED_SMALLEST,
                   contact_d0: tuple[float, float] | None = None):  # fmt: skip
    """`_layout` for a grid graded geometrically towards the ends of every layer: the points'
    density `1/H + β/(d + d0)` from each end (`d` the distance to it, `H` the total thickness
    over `NP`), so that each layer has its uniform share and about `β` points per e-fold of the
    distance to each of its ends, from `d0` on, whatever its thickness. A layer's points beyond
    its first are its share of the density's integral, `L/H + 2β·ln(1 + L/d0)` (at least
    `MIN_GRID_POINTS_PER_LAYER`, where SIMsalabim gives a thin layer that and no more at any
    `NP`); within it the points equidistribute the integral. `contact_d0`: the left and right
    contact's own `d0`, the device's two outer ends (the interfaces keep `d0`)."""
    L = np.array([float(x) for x in thicknesses])
    H = L.sum() / NP
    n_layers = len(L)
    starts, ends_ = np.full(n_layers, d0), np.full(n_layers, d0)  # each layer's two ends' d0
    if contact_d0 is not None:
        starts[0], ends_[-1] = contact_d0

    def integral(x, Lk, a, b):  # the density's integral from the layer's start
        ends = np.log1p(x / a) + np.log1p(Lk / b) - np.log1p((Lk - x) / b)
        return x / H + beta * ends

    weight = np.array([integral(Lk, Lk, a, b) for Lk, a, b in zip(L, starts, ends_, strict=True)])
    # Each layer holds its count and one point more; the last ends at the grid's last point.
    shares = (NP + 2 - n_layers) * weight / weight.sum()
    counts = np.maximum(MIN_GRID_POINTS_PER_LAYER, np.floor(shares).astype(int))
    excess = int(counts.sum()) + n_layers - (NP + 2)  # where the minimum raised a layer
    if excess > 0:
        counts[np.argmax(counts)] -= excess
    raw = np.zeros(NP + 2)
    norm = np.zeros(n_layers)
    lid = np.zeros(NP + 2, dtype=int)
    i0, i1 = [], []
    istart = 0
    for k in range(n_layers):
        ifinish = istart + counts[k]
        i0.append(istart)
        i1.append(ifinish)
        if k == n_layers - 1:
            ifinish = NP + 1
        m = ifinish - istart + 1  # the spacings this layer holds (`_sub_grid`'s)
        target = np.arange(m + 1) * weight[k] / m
        lo, hi = np.zeros(m + 1), np.full(m + 1, L[k])
        for _ in range(100):  # bisection: the integral increases
            mid = 0.5 * (lo + hi)
            below = integral(mid, L[k], starts[k], ends_[k]) < target
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        u = 0.5 * (lo + hi)
        u[0], u[-1] = 0.0, L[k]
        raw[istart : ifinish + 1] = np.diff(u)
        norm[k] = raw[istart : ifinish + 1].sum()
        lid[istart : ifinish + 1] = k
        istart = ifinish + 1
    i1[-1] = NP + 1
    return i0, i1, lid, raw, norm


def _set(xp, a, idx, value):
    """`a` with `a[idx] = value`, in NumPy (a copy) or JAX."""
    if xp is np:
        a = a.copy()
        a[idx] = value
        return a
    return a.at[idx].set(value)


def _spacing(L, total, i0, lid, raw, norm, xp=np):
    """`(x, h)` on a layout (`_layout`) for the thicknesses `L` (per layer) and their sum: each
    layer's spacing scaled to its thickness, equalised across each interface (smooth in `L`)."""
    h = raw * (L[lid] / (total * norm[lid]))
    for j in i0[1:]:
        h = _set(xp, h, slice(j - 2, j + 1), (h[j] + h[j - 1] + h[j - 2]) / 3.0)
    x = xp.concatenate([xp.zeros(1), xp.cumsum(total * h[:-1])])
    return x, h


def make_grid(thicknesses: Sequence[str | float], NP: int, grad: float, split: str = "exact"):
    """`(x, h, i0, i1, lid)` as SIMsalabim's `Make_Grid`: `x` has `NP + 2` points, `h` is the
    spacing over the total length `L` (`h[i] = (x[i+1] − x[i])/L`), `i0`/`i1` each layer's first
    and last point, `lid` the layer of each point (0-based). The thicknesses in metres, as
    numbers or as the input's decimal strings; `split` as in `layer_points`.

    `L` is the sum of the layers, and `x[NP+1]` is not quite it: equalising the spacing
    across each interface leaves `Σh` slightly off 1 (0.006 % on a 1/500/1 nm stack).
    SIMsalabim uses `L` wherever it scales, so does this."""
    i0, i1, lid, raw, norm = _layout(thicknesses, NP, grad, split)
    L = np.array([float(L) for L in thicknesses])
    x, h = _spacing(L, _sum(L), i0, lid, raw, norm)
    return x, h, i0, i1, lid


@dataclass(frozen=True)
class Device:
    """Every static array of one device, on its `NP + 2` grid points (SI units)."""

    x: np.ndarray
    h: np.ndarray
    L: float
    T: float
    Vt: float
    eps: np.ndarray
    E_c: np.ndarray
    E_v: np.ndarray
    N_c: np.ndarray
    ni: np.ndarray
    N_D: np.ndarray
    N_A: np.ndarray
    mu_n: np.ndarray  # on the interleaved mesh: mu_n[i] between x[i] and x[i+1]
    mu_p: np.ndarray
    k_direct: np.ndarray  # 0 on the electrodes
    # Bulk traps (SRH), 0 outside layers with traps and on the electrodes. One level: `srh_Nt`,
    # `srh_nt0`, `srh_pt0` over the points; several (a trap file): points × levels, a level of
    # density 0 none.
    srh_Nt: np.ndarray
    srh_Cn: np.ndarray
    srh_Cp: np.ndarray
    srh_nt0: np.ndarray
    srh_pt0: np.ndarray
    G: np.ndarray  # generation at G_frac = 1, 0 on the electrodes
    offset_n: np.ndarray  # Vgn − V
    offset_p: np.ndarray  # Vgp − V
    V0: float
    VL: float
    n_left: float
    n_right: float
    p_left: float
    p_right: float
    W_L: float
    W_R: float
    G_frac: float
    i0: tuple[int, ...]
    i1: tuple[int, ...]
    # Ions (SIMsalabim's `Init_Ionic_Region`, mobile regions of one layer or several): per
    # species, the mobile regions' mask and the number of ions per area they hold (N·L summed
    # over their layers; each region's in `anion_slots`, below, if there are several), or a fixed
    # density where they cannot move.
    anion_mask: np.ndarray
    cation_mask: np.ndarray
    anion_total: float
    cation_total: float
    anion_fixed: np.ndarray
    cation_fixed: np.ndarray
    # SIMsalabim's pre-bias: solve at `V_pre` with the ions free first (`preCond`), then hold
    # them for the scan (`fixIons`).
    pre_cond: bool
    V_pre: float
    fix_ions: bool
    # Interface traps (SIMsalabim's `N_t_int` of a layer: at its interface to the next), one
    # level each (or several from a trap file: `Nt` and the SRH densities edges × levels), on
    # the `NP + 1` edges: edge `e` lies between points `e` and `e + 1`, and an
    # interface between the last point of a layer and the first of the next. None without any.
    # `Nt` m⁻², `Cn`, `Cp` m³/s, `nt0_lo`/`pt0_lo` (`nt0_hi`/`pt0_hi`) SRH's densities of the
    # layer on the edge's left (right), `iw` the inverse of the interface's width, `charge`
    # 1 for a charged type (donor or acceptor), `cwe` its charge when empty (1 a donor); both
    # per edge, or edges × levels where a trap file gives its levels their own types.
    interface: dict | None = None
    # The external circuit (SimSS's: `J_ext = J + V_int/R_shunt`, `V_ext = V_int + J_ext·R_series`),
    # Ω m²; `R_shunt` ≤ 0 none.
    R_series: float = 0.0
    R_shunt: float = -1.0
    left_elec: int = -1  # SIMsalabim's `leftElec`: −1 the left electrode the cathode, 1 the anode
    # Charged bulk traps (`bulkTrapType` ±1, or a trap file's levels with their own types),
    # shaped as `srh_Nt`: each level's density where it is charged (else 0), and its charge
    # when empty (1 a donor, 0 an acceptor). None without.
    trap_charge: np.ndarray | None = None
    trap_cwe: np.ndarray | None = None
    # A second generation profile (jaxdd's, `genProfile2`), at `G2_frac` = 1 and 0 on the
    # electrodes: another light's, which a transient scales by its own factor in time
    # (`TVG.G2_frac`). None without; the steady-state solvers do not take it.
    G2: np.ndarray | None = None
    # The field-dependent mobility (SIMsalabim's `mobnDep`, `mobpDep` = 1, Poole–Frenkel):
    # μ = μ₀·exp(γ·√|F|) on each interval, `F` its field; here `(k_n, k_p)` on the interleaved
    # mesh, `k = γ/√(L·h)` (so `γ·√|F| = k·√|ΔV|`), 0 at the interfaces (their transfer mobility)
    # and in layers with a constant mobility. None without any.
    mob_field: tuple[np.ndarray, np.ndarray] | None = None
    # Langevin in a layer with a field-dependent mobility: the rate follows the field,
    # `k_direct = n·f_n + p·f_p` at each point (`k_direct` 0 there), `n`, `p` the rate's
    # electron and hole part at zero field (`preLangevin·q·μ/ε`), `f` the factor of
    # `mob_field` on the interval after the point, or before it where `before` is 1 (the
    # layer's own interval at its last point, `langevin="layer"`). None without.
    langevin_field: dict | None = None
    # Field-dependent generation (SIMsalabim's `fieldDepG`, Braun's dissociation), per point:
    # `on` 1 in its layers (not on the electrodes), `P0`, the distribution `kind`
    # (`thermLengDist` 1–5), and for `solver._dissociation` `lpre = ln(3/(4π·a³))`,
    # `cE = q/(4π·ε·a·V_T)` (the binding energy over `V_T` at `r = a`), `bq = q/(8π·ε·V_T²)`
    # (Braun's `b` per V/m), `cF = 1/(x[i+1] − x[i−1])` (the field's central difference) and
    # `lkf = ln k_f`; `romberg` 1 for SimSS's integration and Bessel series (`BRAUN_RULES`).
    # None without.
    braun: dict | None = None
    # Finite surface recombination at the contacts (SIMsalabim's `S_n_L`, `S_p_L`, `S_n_R`,
    # `S_p_R`, m/s, negative for infinite): `S` the four, `a` the first and last interval's
    # `V_T·μ/(L·h)` for electrons and holes in the same order, `both` 1 where the condition holds
    # in both directions (`surface = "robin"`), 0 only for extraction (SimSS's manual). None
    # where every one is infinite.
    surface: dict | None = None
    # SIMsalabim's `currDiffInt = 1`: the current from each interval's Scharfetter–Gummel flux
    # (`Calc_Curr_Diff`) instead of the integral form (`Calc_Curr_Int`, 2), averaged alike.
    curr_diff: bool = False
    # Each species' mobile regions one by one (regions × NP + 2 masks, and each region's ions
    # per area): each has its own normalisation. `anion_mask` and `anion_total` are their union
    # and sum. None: the one region of `anion_mask`, or none.
    anion_slots: np.ndarray | None = None
    anion_totals: np.ndarray | None = None
    cation_slots: np.ndarray | None = None
    cation_totals: np.ndarray | None = None
    # The ions' mobilities at each point (m²/Vs, the layer's `mu_anion`, `mu_cation`): what the
    # ions' fluxes take in time (`jaxdd.transient`); the steady state needs none.
    mu_anion: np.ndarray | None = None
    mu_cation: np.ndarray | None = None
    # The ions' sites at each point (m⁻³, the layer's `N_max_anion`, `N_max_cation`; jaxdd's,
    # not SIMsalabim's): a mobile ion's density is bounded by them (`solver.occupancy`, Bikerman's
    # steric limit), infinite (or None) for SIMsalabim's Boltzmann.
    anion_max: np.ndarray | None = None
    cation_max: np.ndarray | None = None
    # Free ends (`W_L`, `W_R` = 'free'; jaxdd's, not SIMsalabim's): (left, right), True where the
    # device ends without an electrode, at a surface (docs/model.md, "Free surfaces"). Its
    # `V0` or `VL`, `n_left`, … then only fill the boundary point; nothing flows over the end's
    # interval. `free_S` (m/s, ≥ 0) the surfaces' SRH recombination velocities in `S` order
    # (`SURFACE_PARAMETERS`), 0 at a contact. None without a free end.
    free: tuple[bool, bool] = (False, False)
    free_S: np.ndarray | None = None
    #: The carriers' statistics (`statistics.STATISTICS`): Boltzmann's, SIMsalabim's, or
    #: Blakemore's or Fermi–Dirac's `F_{1/2}` (docs/model.md, "The carriers' statistics").
    statistics: str = "boltzmann"
    # Auger recombination at each point (m⁶/s, the layer's `C_n_Auger`, `C_p_Auger`; jaxdd's,
    # not SIMsalabim's): `(C_n·n + C_p·p)·(n·p − n_i²)`, 0 on the electrodes. None where no layer
    # has any, so that the rest of the solver is SIMsalabim's to the bit.
    auger_n: np.ndarray | None = None
    auger_p: np.ndarray | None = None


@dataclass(frozen=True)
class Structure:
    """What a device's parameters do not change: the grid's layout (`_layout`: points per layer,
    each point's layer and unscaled spacing), which layers generate light, hold traps, or hold
    mobile or fixed ions, and the pre-bias sequence. Devices of one structure batch by `vmap`
    over their parameters (`batch.device_tree`)."""

    NP: int
    i0: tuple[int, ...]
    i1: tuple[int, ...]
    lid: np.ndarray
    raw: np.ndarray
    norm: np.ndarray
    layer_gen: np.ndarray  # per layer
    traps: np.ndarray  # per layer: bulk traps
    anion_mobile: np.ndarray  # per layer: in the mobile region (`simss_input.ion_regions`)
    anion_fixed: np.ndarray  # per layer: N > 0 and μ = 0, or held from the start
    cation_mobile: np.ndarray
    cation_fixed: np.ndarray
    pre_cond: bool
    fix_ions: bool
    int_traps: np.ndarray = None  # per layer: traps at its interface to the next (not the last)
    int_trap_type: np.ndarray = None  # per layer: -1 acceptor, 0 neutral, 1 donor
    bulk_trap_type: np.ndarray = None  # per layer: -1 acceptor, 0 neutral, 1 donor
    bulk_trap_file: np.ndarray = None  # per layer: the levels from `bulkTrapFile`
    int_trap_file: np.ndarray = None  # per layer: the levels from `intTrapFile` (not the last)
    #: Each level's own type (layers × levels: -1 acceptor, 0 neutral, 1 donor) where a trap
    #: file gives its levels theirs (`TRAP_FILE_TYPE`, jaxdd's), every other level its layer's
    #: `bulk_trap_type` (`int_trap_type`); None where no file does, the layers' types alone.
    bulk_trap_types: np.ndarray | None = None
    int_trap_types: np.ndarray | None = None
    #: The contacts with finite surface recombination: None (all infinite), "extraction" or
    #: "robin" (`SURFACE_MODELS`).
    surface: str | None = None
    sfb: tuple[bool, bool] = (False, False)  # `W_L`, `W_R` = 'sfb': from the adjacent layer
    free: tuple[bool, bool] = (False, False)  # `W_L`, `W_R` = 'free': no electrode (`Device.free`)
    langevin: np.ndarray = None  # per layer: `useLangevin`, `k_direct` from the mobilities
    langevin_mobility: str = "layer"  # `LANGEVIN_MOBILITIES`
    mob_dep: np.ndarray = None  # per layer × (electrons, holes): `mobnDep`, `mobpDep` = 1
    field_dep_g: np.ndarray = None  # per layer: `fieldDepG` = 1
    therm_leng_dist: np.ndarray = None  # per layer: `thermLengDist`, 1–5
    braun_rule: str = "exact"  # `BRAUN_RULES`
    #: The generation: "file" (a profile, `gen_x`, `gen_G`), "none" (uniform, each layer's
    #: `G_ehp`) or "calc" (the transfer-matrix method, `optics.optical_data`).
    gen_mode: str = "file"
    optics: dict | None = None
    #: The second generation profile (jaxdd's `genProfile2`): "none", "file" or "calc".
    gen2_mode: str = "none"
    left_elec: int = -1
    curr_diff: bool = False  # `currDiffInt = 1` (`Device.curr_diff`)
    #: Whether any layer bounds its ions by their sites (a finite `N_max_anion` or
    #: `N_max_cation`): the device then carries them (`Device.anion_max`); without, a site
    #: density set in the parameters does nothing.
    ion_sites: bool = False
    #: Whether any layer has Auger recombination (a nonzero `C_n_Auger` or `C_p_Auger`): the
    #: device then carries it (`Device.auger_n`); without, a coefficient set in the parameters
    #: does nothing.
    auger: bool = False
    statistics: str = "boltzmann"  # `statistics.STATISTICS`
    anion_region: np.ndarray = None  # per layer: its mobile region's index, −1 none
    cation_region: np.ndarray = None


#: How finite surface recombination at a contact (`S_n_L`, …, ≥ 0) acts: "extraction" as
#: SIMsalabim's manual states it, `J·n̂ = q·S·(n − n_eq)` while the carrier is extracted there
#: and the density `n_eq` while it is injected; "robin" the same condition in both directions
#: (thermionic emission at a Schottky contact). Both with the physical sign at all four ends,
#: which SimSS 5.36 has at two of them (docs/differences.md).
SURFACE_MODELS = ("extraction", "robin")

#: The mobilities in the Langevin rate `preLangevin·q·(μ_n + μ_p)/ε` at a point: "layer" its
#: layer's; "simss" those of the interval after it, as SimSS 5.36 takes them, which at the last
#: point of each layer but the last is the interface's transfer mobility `L·h·ν_int/V_T`
#: (docs/differences.md §8).
LANGEVIN_MOBILITIES = ("layer", "simss")

#: How Braun's dissociation probability is averaged over the distance distribution: "exact"
#: (Gauss–Legendre in ln r, 512 nodes, to round-off) or "simss" (SimSS 5.36's Romberg
#: integration to 1 % and its Bessel series to x¹¹, to reproduce its numbers;
#: docs/differences.md §9).
BRAUN_RULES = ("exact", "simss")

#: The surface recombination velocities, in `S` order (`Device.surface`).
SURFACE_PARAMETERS = ("S_n_L", "S_p_L", "S_n_R", "S_p_R")

#: A device's parameters per layer (`device_parameters`), as SIMsalabim names them.
LAYER_PARAMETERS = (
    "L", "eps_r", "E_c", "E_v", "N_c", "N_D", "N_A", "mu_n", "mu_p", "nu_int_n", "nu_int_p",
    "gamma_n", "gamma_p", "k_direct", "preLangevin", "N_t_bulk", "C_n_bulk", "C_p_bulk",
    "E_t_bulk", "N_anion", "N_cation", "mu_anion", "mu_cation", "N_t_int", "E_t_int", "C_n_int",
    "C_p_int", "G_ehp", "P0", "a", "k_f",
)  # fmt: skip

#: jaxdd's own per-layer parameters, not SIMsalabim's: each ion species' density of sites
#: (m⁻³), a mobile ion's density bounded by it (`solver.occupancy`); infinite, Boltzmann's
#: unbounded density, where a layer file does not name it.
ION_SITE_PARAMETERS = ("N_max_anion", "N_max_cation")

#: jaxdd's own per-layer parameters, not SIMsalabim's: the Auger coefficients (m⁶/s) of the
#: rate `(C_n·n + C_p·p)·(n·p − n_i²)`, the electrons' (eeh) and the holes' (ehh) process; 0,
#: none, where a layer file does not name them.
AUGER_PARAMETERS = ("C_n_Auger", "C_p_Auger")

#: jaxdd's own per-layer parameters, not SIMsalabim's: a shift of the layer's n,k data in photon
#: energy (eV), positive towards higher energy, a wider gap, and a factor on its `k`
#: (`optics.shifted_indices`); used with `genProfile = calc` only.
OPTICS_PARAMETERS = ("dE_nk", "k_scale")
#: Their values where a layer's file does not name them: no shift, `k` as the data have it.
OPTICS_DEFAULTS = {"dE_nk": 0.0, "k_scale": 1.0}


def _named(layer: Layer, name: str) -> bool:
    """Whether a layer's file parameter (`bulkTrapFile`, `intTrapFile`) names a file."""
    return layer.raw.get(name, "none").strip().lower() != "none"


#: The header of a trap file's optional columns (jaxdd's, not SIMsalabim's): each level's own
#: capture coefficients (m³/s), in place of its layer's `C_n_*`, `C_p_*` (`_trap_levels`).
TRAP_FILE_CAPTURE = ("C_n", "C_p")

#: The header of a trap file's optional last column (jaxdd's, not SIMsalabim's): each level's
#: own type, -1 an acceptor, 0 neutral, 1 a donor, in place of its layer's `bulkTrapType` or
#: `intTrapType` (`_trap_levels`); after `E Ntrap`, or after the capture coefficients.
TRAP_FILE_TYPE = "type"


def _trap_levels(text: str, what: str):
    """A trap file's levels (SIMsalabim's `Init_Traps_From_File`): a header (`E Ntrap`), then
    each level's energy (eV) and density (m⁻³ in the bulk, m⁻² at an interface), absolute.
    With `E Ntrap C_n C_p` in the header (jaxdd's) each level's capture coefficients follow
    (m³/s), and with `type` as the header's last column (jaxdd's, with or without the
    coefficients) each level's type, -1, 0 or 1: `(E, N, C, types)`, `C` levels × 2 or None,
    `types` integers or None. A header that names one of jaxdd's columns elsewhere (`type`
    before the coefficients, one coefficient alone) is refused: its column would be skipped."""
    header = text.lstrip().splitlines()[0].split() if text.strip() else []
    table = np.atleast_2d(np.loadtxt(io.StringIO(text), skiprows=1))
    if table.size == 0:
        raise ValueError(f"{what}: no trap levels")
    E, N = table[:, 0].copy(), table[:, 1].copy()
    if (N == 0).any():
        raise ValueError(f"{what}: a trap level of zero density (level {np.argmin(N != 0) + 1})")
    own = tuple(h.lower() for h in header[2:4]) == tuple(c.lower() for c in TRAP_FILE_CAPTURE)
    C, at = None, 2
    if own:
        if table.shape[1] < 4:
            raise ValueError(f"{what}: the header names C_n and C_p, the levels do not give them")
        C, at = table[:, 2:4].copy(), 4
        if (C < 0).any():
            raise ValueError(f"{what}: a negative capture coefficient")
    types = None
    if len(header) > at and header[at].lower() == TRAP_FILE_TYPE:
        if table.shape[1] <= at:
            raise ValueError(f"{what}: the header names type, the levels do not give it")
        if not np.isin(table[:, at], (-1, 0, 1)).all():
            raise ValueError(f"{what}: a level's type must be -1 (acceptor), 0 (neutral) or 1 "
                             f"(donor), got {table[:, at].tolist()}")  # fmt: skip
        types = table[:, at].astype(int)
        at += 1
    known = {c.lower() for c in (*TRAP_FILE_CAPTURE, TRAP_FILE_TYPE)}
    stray = [h for h in header[at:] if h.lower() in known]
    if stray:
        raise ValueError(f"{what}: the header '{' '.join(header)}' has {', '.join(stray)} out of "
                         "place; the columns are E Ntrap, then C_n C_p if given, then type if "
                         "given")  # fmt: skip
    return E, N, C, types


def _level_table(layers, files, single_E, read, kind, single_C, single_type):
    """Each layer's trap levels from its file, padded to the most any file has: `(E, N, C,
    types)`, layers × levels, a padded level of density 0 at the file's first energy; zero rows
    for the layers without a file (their one level is the parameter file's, `device_arrays`).
    `C` (layers × levels × 2, the capture coefficients of electrons and holes) where any file
    gives its levels their own (`TRAP_FILE_CAPTURE`), each other level its layer's (`single_C`,
    layers × 2); else None. `types` (integers) where any file gives its levels their own
    (`TRAP_FILE_TYPE`), each other level its layer's (`single_type`, per layer), a padded level
    0; else None."""
    levels = {k: _trap_levels(read(layers[k], k), f"layer {k + 1}: {kind}")
              for k in np.flatnonzero(files)}  # fmt: skip
    K = max(len(E) for E, *_ in levels.values())
    E_tab = np.repeat(np.asarray(single_E, dtype=float)[:, None], K, axis=1)
    N_tab = np.zeros((len(layers), K))
    own = any(C is not None for _, _, C, _ in levels.values())
    C_tab = np.repeat(np.asarray(single_C, dtype=float)[:, None, :], K, axis=1) if own else None
    typed = any(types is not None for *_, types in levels.values())
    T_tab = np.repeat(np.asarray(single_type, dtype=int)[:, None], K, axis=1) if typed else None
    for k, (E, N, C, types) in levels.items():
        E_tab[k] = E[0]
        E_tab[k, : len(E)], N_tab[k, : len(N)] = E, N
        if C is not None:
            C_tab[k, : len(C)] = C
        if types is not None:
            T_tab[k] = 0
            T_tab[k, : len(types)] = types
    return E_tab, N_tab, C_tab, T_tab


def _free_ends(setup: Setup) -> tuple[bool, bool]:
    """(left, right): True where the work function is 'free', an end without an electrode."""
    return tuple(setup.raw[k].strip().lower() == "free" for k in ("W_L", "W_R"))


def _at_free(free: tuple[bool, bool]) -> tuple[bool, bool, bool, bool]:
    """For each of `SURFACE_PARAMETERS` (electrons and holes left, then right) whether its end is a
    free surface."""
    left, right = free
    return left, left, right, right


def _check_free(setup: Setup, st: Structure) -> None:
    """A free end's surface recombination velocities are its surface's SRH, ≥ 0: SIMsalabim's
    negative 'infinite' means nothing there (`ValueError`)."""
    if not any(st.free):
        return
    problems = []
    for side, on in zip(("L", "R"), st.free, strict=True):
        for k in (f"S_n_{side}", f"S_p_{side}"):
            if on and float(setup.raw.get(k, "-1")) < 0:
                problems.append(f"{k} < 0 at a free end: its surface's recombination velocity "
                                "(m/s, ≥ 0) is needed")  # fmt: skip
    if problems:
        raise ValueError("; ".join(problems))


def _sfb(N_A, N_D, E_c, E_v, N_c, Vt, xp=np, statistics="boltzmann"):
    """SIMsalabim's `ObtainWorkFunction` for 'sfb' (semi-flat band): the adjacent layer's
    equilibrium Fermi level from its net doping, mid-gap where there is none; with another
    statistics the level at which the majority band holds the doping, `F⁻¹(|net|/N_c)`."""
    net = N_A - N_D
    safe = xp.where(net == 0, 1.0, xp.abs(net))
    if statistics == "boltzmann":  # SIMsalabim's, to the bit
        n_type = xp.where(net < 0, E_c + Vt * xp.log(N_c / safe), 0.5 * (E_c + E_v))
        return xp.where(net > 0, E_v - Vt * xp.log(N_c / safe), n_type)
    eta = carrier_statistics.ln_inverse(xp.log(safe / N_c), statistics, xp)
    n_type = xp.where(net < 0, E_c - Vt * eta, 0.5 * (E_c + E_v))
    return xp.where(net > 0, E_v + Vt * eta, n_type)


def device_parameters(
    setup: Setup,
    grid_split: str = "exact",
    surface: str = "extraction",
    langevin: str = "layer",
    braun: str = "exact",
    grid: str = "graded",
    statistics: str = "boltzmann",
) -> tuple[Structure, dict]:
    """A SIMsalabim input (checked by `check_supported`) as its `Structure` and its
    parameters: a dict of `LAYER_PARAMETERS`, `ION_SITE_PARAMETERS`, `AUGER_PARAMETERS` and
    `OPTICS_PARAMETERS`, each an array over the layers, and `T`, `W_L`,
    `W_R`, `G_frac`, `V_pre`, the generation profile's file (`gen_x`, `gen_G`) and the external
    circuit's `R_series` and `R_shunt` (Ω m², `R_shunt` ≤ 0 none). Trap files add their levels,
    layers × levels: `bulk_trap_E`, `bulk_trap_N` (eV, m⁻³) and `int_trap_E`, `int_trap_N`
    (m⁻²), used on the layers whose file names them; a computed generation (`genProfile =
    calc`) adds jaxdd's `spectrum` (the spectral irradiance on the structure's wavelengths,
    `structure.optics["lambdas"]`, the setup's file interpolated) and, where the setup has
    optical-only layers (`nkFront`, `nkBack`), their thicknesses `L_front`, `L_back` (m, each
    over its layers); a second generation profile (`genProfile2`, jaxdd's) its file's `gen2_x`,
    `gen2_G` or its spectrum `spectrum2`; the surface recombination velocities
    `S_n_L`, `S_p_L`, `S_n_R`, `S_p_R` (m/s, negative infinite), acting as `surface` says
    (`SURFACE_MODELS`); `langevin` which mobilities the Langevin rate takes
    (`LANGEVIN_MOBILITIES`); `braun` how the field-dependent generation's dissociation
    probability is integrated (`BRAUN_RULES`). `grid_split` and `grid`
    as in `build_device`. Changing a parameter keeps the structure: a trap density set on a
    layer without traps, or an ion density outside an ionic region, does nothing; the points
    per layer stay those of the input's thicknesses."""
    check_supported(setup)
    layers = setup.layers
    if surface not in SURFACE_MODELS:
        raise ValueError(f"surface {surface!r}: one of {SURFACE_MODELS}")
    if langevin not in LANGEVIN_MOBILITIES:
        raise ValueError(f"langevin {langevin!r}: one of {LANGEVIN_MOBILITIES}")
    if braun not in BRAUN_RULES:
        raise ValueError(f"braun {braun!r}: one of {BRAUN_RULES}")
    if statistics not in carrier_statistics.STATISTICS:
        raise ValueError(f"statistics {statistics!r}: one of {carrier_statistics.STATISTICS}")
    if setup.i("leftElec") not in (-1, 1):
        raise ValueError("leftElec must be -1 (the left electrode the cathode) or 1 (the anode)")
    NP, grad = setup.i("NP"), setup.f("grad")
    if grid not in GRIDS:
        raise ValueError(f"grid {grid!r}: one of {GRIDS}")
    if grid == "graded":
        contact_d0 = None
        if statistics != "boltzmann":  # the accumulation at a contact bounded by N_c
            contact_d0 = tuple(_contact_d0(layers[k], setup.f("T")) for k in (0, -1))
        i0, i1, lid, raw, norm = _graded_layout([ly.raw["L"] for ly in layers], NP,
                                                contact_d0=contact_d0)  # fmt: skip
    else:
        i0, i1, lid, raw, norm = _layout([ly.raw["L"] for ly in layers], NP, grad, grid_split)

    def flags(test):
        return np.array([bool(test(ly)) for ly in layers])

    # `fixIons` without `preCond`: SIMsalabim holds the ions from the start where
    # `Init_Pot_Dens_Ions_Traps` puts them, each layer's own density at each of its points, so
    # the mobile ones are fixed ions as the immobile are (SimSS with `simss/fixed_ions.patch`).
    held = bool(setup.i("fixIons", 0)) and not bool(setup.i("preCond", 0))

    def region(species):  # per layer: its mobile region's index (`ion_regions`), −1 none
        index = -np.ones(len(layers), dtype=int)
        mobile = [(a, b) for a, b, moves in ion_regions(setup, species) if moves and not held]
        for k, (first, last) in enumerate(mobile):
            index[first : last + 1] = k
        return index

    free = _free_ends(setup)
    bulk_file = flags(lambda ly: _named(ly, "bulkTrapFile"))
    int_file = np.array([_named(ly, "intTrapFile") for ly in layers[:-1]] + [False])

    structure = Structure(
        NP=NP, i0=tuple(i0), i1=tuple(i1), lid=lid, raw=raw, norm=norm, statistics=statistics,
        layer_gen=flags(lambda ly: ly.i("layerGen")),
        traps=flags(lambda ly: ly.f("N_t_bulk") != 0) | bulk_file,
        anion_mobile=region("anion") >= 0, anion_region=region("anion"),
        anion_fixed=flags(lambda ly: ly.f("N_anion") != 0 and (ly.f("mu_anion") == 0 or held)),
        cation_mobile=region("cation") >= 0, cation_region=region("cation"),
        cation_fixed=flags(lambda ly: ly.f("N_cation") != 0 and (ly.f("mu_cation") == 0 or held)),
        pre_cond=bool(setup.i("preCond", 0)), fix_ions=bool(setup.i("fixIons", 0)),
        int_traps=np.array([float(ly.raw.get("N_t_int", "0")) != 0 for ly in layers[:-1]]
                           + [False]) | int_file,
        int_trap_type=np.array([int(float(ly.raw.get("intTrapType", "0"))) for ly in layers]),
        bulk_trap_type=np.array([int(float(ly.raw.get("bulkTrapType", "0"))) for ly in layers]),
        bulk_trap_file=bulk_file, int_trap_file=int_file,
        surface=surface if any(float(setup.raw.get(k, "-1")) >= 0
                               for k, f in zip(SURFACE_PARAMETERS, _at_free(free), strict=True)
                               if not f) else None,
        # A free end's work function only sets the potential's gauge: the adjacent layer's
        # Fermi level, as 'sfb'.
        sfb=tuple(setup.raw[k].strip().lower() in ("sfb", "free") for k in ("W_L", "W_R")),
        free=free,
        langevin=flags(lambda ly: int(float(ly.raw.get("useLangevin", "0"))) == 1),
        langevin_mobility=langevin,
        mob_dep=np.array([[int(float(ly.raw.get(k, "0"))) for k in ("mobnDep", "mobpDep")]
                          for ly in layers]),
        field_dep_g=flags(lambda ly: int(float(ly.raw.get("fieldDepG", "0"))) == 1),
        therm_leng_dist=np.array([int(float(ly.raw.get("thermLengDist", "1"))) for ly in layers]),
        braun_rule=braun,
        left_elec=setup.i("leftElec"),
        curr_diff=int(float(setup.raw.get("currDiffInt", "2"))) == 1,
    )  # fmt: skip
    _check_free(setup, structure)
    # SIMsalabim's checks: each work function within its layer's gap.
    for k, ly, sfb in (("W_L", layers[0], structure.sfb[0]), ("W_R", layers[-1], structure.sfb[1])):
        if not sfb and not ly.f("E_c") <= setup.f(k) <= ly.f("E_v"):
            raise ValueError(f"{k} = {setup.f(k)} eV: outside the gap of its layer "
                             f"({ly.f('E_c')} to {ly.f('E_v')} eV)")  # fmt: skip
    # SIMsalabim's: `mobnDep`, `mobpDep` 0 or 1; for the generation, `0 ≤ P0 < 1` (0 without
    # `fieldDepG`), `thermLengDist` 1–5 and `k_f > 0`, here also `a > 0`, where it is used.
    if not np.isin(structure.mob_dep, (0, 1)).all():
        raise ValueError(f"mobnDep, mobpDep: 0 or 1, got {structure.mob_dep.tolist()}")
    for k, ly in enumerate(layers, start=1):
        P0, on = float(ly.raw.get("P0", "0")), structure.field_dep_g[k - 1]
        if not 0 <= P0 < 1 or (P0 != 0 and not on):
            raise ValueError(f"layer {k}: P0 = {P0} (0 ≤ P0 < 1, and 0 without fieldDepG)")
        if structure.therm_leng_dist[k - 1] not in (1, 2, 3, 4, 5):
            raise ValueError(f"layer {k}: thermLengDist {structure.therm_leng_dist[k - 1]}")
        if on and not (ly.f("k_f") > 0 and ly.f("a") > 0):
            raise ValueError(f"layer {k}: fieldDepG needs k_f > 0 and a > 0")
    extra = {}

    def capture(kind):  # each layer's capture coefficients (electrons, holes), layers × 2
        return [[float(ly.raw.get(f"C_{c}_{kind}", "0")) for c in "np"] for ly in layers]

    for kind, file, name in (("bulk", bulk_file, "bulkTrapFile"), ("int", int_file, "intTrapFile")):
        if not file.any():
            continue

        def read(ly, k, name=name):
            return setup.read(ly.raw[name].strip(), name)

        energies = [float(ly.raw.get(f"E_t_{kind}", "0")) for ly in layers]
        layer_types = getattr(structure, f"{kind}_trap_type")
        E_tab, N_tab, C_tab, T_tab = _level_table(layers, file, energies, read, name,
                                                  capture(kind), layer_types)  # fmt: skip
        extra[f"{kind}_trap_E"], extra[f"{kind}_trap_N"] = E_tab, N_tab
        if C_tab is not None:  # the levels' own capture coefficients (`TRAP_FILE_CAPTURE`)
            extra[f"{kind}_trap_Cn"], extra[f"{kind}_trap_Cp"] = C_tab[..., 0], C_tab[..., 1]
        if T_tab is not None:  # the levels' own types (`TRAP_FILE_TYPE`): the structure's
            structure = dataclasses.replace(structure, **{f"{kind}_trap_types": T_tab})

    def levels(k, file, kind):  # a layer's levels (energies of non-zero density) and their name
        if file[k]:
            E, N = extra[f"{kind}_trap_E"][k], extra[f"{kind}_trap_N"][k]
            return E[N != 0]
        return np.array([float(layers[k].raw.get(f"E_t_{kind}", "0"))])

    # SIMsalabim's checks (`Init_Trapping`): every level within its layer's gap, an interface's
    # within both layers' gaps (strictly).
    for j in np.flatnonzero(structure.traps):
        ly = layers[j]
        e_t = levels(j, bulk_file, "bulk")
        if not ((e_t > ly.f("E_c")) & (e_t < ly.f("E_v"))).all():
            raise ValueError(f"layer {j + 1}: a bulk trap level outside the gap ({e_t} eV)")
        if structure.bulk_trap_type[j] not in (-1, 0, 1):
            raise ValueError(f"layer {j + 1}: bulkTrapType {structure.bulk_trap_type[j]}")
    for j in np.flatnonzero(structure.int_traps):
        lo, hi = layers[j], layers[j + 1]
        e_t = levels(j, int_file, "int")
        gap = max(lo.f("E_c"), hi.f("E_c")), min(lo.f("E_v"), hi.f("E_v"))
        if not ((e_t > gap[0]) & (e_t < gap[1])).all():
            raise ValueError(f"interface trap between layers {j + 1} and {j + 2} at {e_t} eV: "
                             "not within the gaps of both")  # fmt: skip
        if structure.int_trap_type[j] not in (-1, 0, 1):
            raise ValueError(f"layer {j + 1}: intTrapType {structure.int_trap_type[j]}")
    mode = {"none": "none", "calc": "calc"}.get(setup.raw.get("genProfile", "none").lower(), "file")
    structure = dataclasses.replace(
        structure, gen_mode=mode, optics=optical_data(setup, layers) if mode == "calc" else None
    )
    table = (np.loadtxt(io.StringIO(setup.text("genProfile")), skiprows=1) if mode == "file"
             else np.zeros((2, 2)))  # fmt: skip
    # Needed only on some layers: the interface velocities (not on the last), the trap's.
    optional = {
        "nu_int_n",
        "nu_int_p",
        "gamma_n",
        "gamma_p",
        "P0",
        "a",
        "k_f",
        "C_n_bulk",
        "C_p_bulk",
        "E_t_bulk",
        "N_t_int",
        "E_t_int",
        "C_n_int",
        "C_p_int",
        "G_ehp",
    }

    def value(ly: Layer, name: str) -> float:
        if name == "preLangevin":
            return float(ly.raw.get(name, "1"))
        return float(ly.raw.get(name, "0")) if name in optional else ly.f(name)

    params = {name: np.array([value(ly, name) for ly in layers]) for name in LAYER_PARAMETERS}
    for name in ION_SITE_PARAMETERS:
        params[name] = np.array([float(ly.raw.get(name, "inf")) for ly in layers])
    for name in AUGER_PARAMETERS:
        params[name] = np.array([float(ly.raw.get(name, "0")) for ly in layers])
        if not np.all(params[name] >= 0):
            raise ValueError(f"{name} must be zero or positive, got {params[name]}")
    for name in OPTICS_PARAMETERS:
        params[name] = np.array([float(ly.raw.get(name, OPTICS_DEFAULTS[name])) for ly in layers])
    if not np.all(params["k_scale"] >= 0):
        raise ValueError(f"k_scale must be zero or positive, got {params['k_scale']}")
    if mode == "calc":  # λ' finite and positive on every wavelength (`optics.shifted_wavelengths`)
        top = HC_Q / structure.optics["lambdas"][-1]
        if not np.all(params["dE_nk"] < top):
            raise ValueError(f"dE_nk must be below the photon energy of lambda_max, {top:.4g} eV, "
                             f"got {params['dE_nk']}")  # fmt: skip
        # jaxdd's: the spectrum on the wavelengths, and the optical-only layers' thicknesses
        # where the setup has such layers (`optics.optical_data`).
        extra["spectrum"] = structure.optics["AM"].copy()
        for name in ("L_front", "L_back"):
            if len(structure.optics[name]):
                extra[name] = structure.optics[name].copy()
    # jaxdd's second generation profile, another light's (a pulse of another wavelength on a
    # bias light), which a transient scales by its own factor (`TVG.G2_frac`): from a file as
    # `genProfile`'s, or the stack's with another spectrum (`spectrum2`).
    second = setup.raw.get("genProfile2", "none")
    mode2 = {"none": "none", "calc": "calc"}.get(second.lower(), "file")
    if mode2 == "calc":
        if mode != "calc" or "spectrum2" not in setup.raw:
            raise ValueError("genProfile2 = calc takes the stack of genProfile = calc and the "
                             "second light's spectrum, spectrum2")  # fmt: skip
        extra["spectrum2"] = spectrum_on(setup.read(setup.raw["spectrum2"], "spectrum2"),
                                         structure.optics["lambdas"], "spectrum2")  # fmt: skip
    elif mode2 == "file":
        table2 = np.loadtxt(io.StringIO(setup.text("genProfile2")), skiprows=1)
        extra["gen2_x"], extra["gen2_G"] = table2[:, 0].copy(), table2[:, 1].copy()
    structure = dataclasses.replace(structure, gen2_mode=mode2)
    structure = dataclasses.replace(structure, ion_sites=bool(any(
        np.isfinite(params[name]).any() for name in ION_SITE_PARAMETERS)), auger=bool(any(
        (params[name] > 0).any() for name in AUGER_PARAMETERS)))  # fmt: skip
    for k, ly in enumerate(layers, start=1):  # the ions must fit into their sites
        for species in ("anion", "cation"):
            N, N_max = ly.f(f"N_{species}"), params[f"N_max_{species}"][k - 1]
            if not N_max > 0:
                raise ValueError(f"layer {k}: N_max_{species} = {N_max} must be positive")
            if N_max <= N and ly.f(f"mu_{species}") != 0:
                raise ValueError(f"layer {k}: N_{species} = {N:g} must be below its sites, "
                                 f"N_max_{species} = {N_max:g}")  # fmt: skip
    params.update(
        T=setup.f("T"), G_frac=setup.f("G_frac", 1.0),
        # 'sfb' (`Structure.sfb`) is computed in `device_arrays`; the value here is unused.
        W_L=0.0 if structure.sfb[0] else setup.f("W_L"),
        W_R=0.0 if structure.sfb[1] else setup.f("W_R"),
        **{k: float(setup.raw.get(k, "-1")) for k in SURFACE_PARAMETERS},
        V_pre=setup.f("Vpre", 0.0), gen_x=table[:, 0].copy(), gen_G=table[:, 1].copy(),
        R_series=float(setup.raw.get("R_series", "0")),
        R_shunt=float(setup.raw.get("R_shunt", "-1")),
        **extra,
    )  # fmt: skip
    return structure, params


def _generation(gen_x, gen_G, x, lid, layer_gen, total, xp=np):
    """SIMsalabim's `Init_Generation_Profile`, `Use_gen_profile` 2: the file's profile, its
    x-axis stretched to the device, interpolated linearly; zero where a layer does not
    generate and on any point the interpolation loop does not reach (at or beyond the
    stretched axis's end; the electrodes are zeroed in `device_arrays`). Each point takes the
    first interval whose end lies beyond it, as the loop does."""
    a = gen_x * (total / gen_x[-1])
    j = xp.searchsorted(a[1:], x, side="right")
    jj = xp.minimum(j, len(a) - 2)
    g = gen_G[jj] + (x - a[jj]) * (gen_G[jj + 1] - gen_G[jj]) / (a[jj + 1] - a[jj])
    return xp.where((j < len(a) - 1) & layer_gen[lid], g, 0.0)


def _sum(values, xp=np):
    """`sum(values)` as Python (3.12 and later) sums floats, compensated (Neumaier), so that the
    total thickness is the one `make_grid` takes, to the bit; in JAX too."""
    total, comp = 0.0, 0.0
    for v in values:
        s = total + v
        comp = comp + xp.where(abs(total) >= abs(v), (total - s) + v, (v - s) + total)
        total = s
    return total + comp


def _interface(st: Structure, p: dict, h, total, Vt, xp=np) -> dict:
    """`Device.interface` (SIMsalabim's `Init_Trapping` and `Calc_Trap_Filling_Charge`): each
    layer's interface traps on the edge after its last point."""
    j = np.flatnonzero(st.int_traps)  # layers with traps at their right interface
    e = np.array(st.i1)[j]  # their edges
    E_t, N_t = p["E_t_int"][j], p["N_t_int"][j]
    levels = st.int_trap_file is not None and st.int_trap_file.any()
    if levels:  # interfaces × levels, from a trap file
        E_t, N_t = _levels(
            st.int_trap_file[j], p["int_trap_E"][j], p["int_trap_N"][j], E_t, N_t, xp
        )

    def col(v):  # per interface, or a column against the levels
        return v[:, None] if levels else v

    def nt0(k):
        return col(p["N_c"][k]) * xp.exp((col(p["E_c"][k]) - E_t) / Vt)

    def pt0(k):
        return col(p["N_c"][k]) * xp.exp((E_t - col(p["E_v"][k])) / Vt)

    width = 0.5 * total * (0.5 * h[e + 1] + h[e] + 0.5 * h[e - 1])
    # Each interface's type, or with the levels' own (`TRAP_FILE_TYPE`) interfaces × levels.
    kind = st.int_trap_type[j] if st.int_trap_types is None else st.int_trap_types[j]

    def on_edges(values):
        return _set(xp, xp.zeros((st.NP + 1, *values.shape[1:])), e, values)

    own = levels and "int_trap_Cn" in p  # each level its own (`TRAP_FILE_CAPTURE`)
    Cn, Cp = (p["int_trap_Cn"], p["int_trap_Cp"]) if own else (p["C_n_int"], p["C_p_int"])
    return {
        "Nt": on_edges(N_t), "Cn": on_edges(Cn[j]),
        "Cp": on_edges(Cp[j]),
        "nt0_lo": on_edges(nt0(j)), "pt0_lo": on_edges(pt0(j)),
        "nt0_hi": on_edges(nt0(j + 1)), "pt0_hi": on_edges(pt0(j + 1)),
        "iw": on_edges(1.0 / width),
        "charge": on_edges(np.abs(kind).astype(float)),
        "cwe": on_edges((kind == 1).astype(float)),
    }  # fmt: skip


def _levels(from_file, E_file, N_file, E_one, N_one, xp=np):
    """Trap levels, rows × levels: a trap file's where `from_file`, else the one level of the
    parameter file (`E_one`, `N_one`) in the first column, the others of density 0 at its energy."""
    first = np.arange(E_file.shape[1]) == 0
    E = xp.where(from_file[:, None], E_file, E_one[:, None] + 0.0 * E_file)
    N = xp.where(from_file[:, None], N_file, xp.where(first, N_one[:, None], 0.0))
    return E, N


def device_arrays(structure: Structure, p: dict, xp=np) -> Device:
    """Every array of a device from its structure and parameters (`device_parameters`), in
    NumPy (`xp=np`) or `jax.numpy`, by the same formulas: in JAX differentiable in `p`."""
    st = structure
    NP, lid, i0, i1 = st.NP, st.lid, st.i0, st.i1
    total = _sum(p["L"], xp)
    x, h = _spacing(p["L"], total, i0, lid, st.raw, st.norm, xp)
    T = p["T"]
    Vt = K_B * T / Q
    interior = np.zeros(NP + 2, dtype=bool)
    interior[1:-1] = True

    E_c, E_v, N_c = p["E_c"][lid], p["E_v"][lid], p["N_c"][lid]
    ni = N_c * xp.exp(-0.5 * (E_v - E_c) / Vt)

    # Interface mobilities: on the last point of each layer but the last, the interval to the
    # next layer, `L·h·ν_int/V_T`.
    iface = np.zeros(NP + 2, dtype=bool)
    iface[list(i1[:-1])] = True

    def interleaved(name: str, nu_name: str):
        return xp.where(iface, (total * h) * p[nu_name][lid] / Vt, p[name][lid])

    # Direct recombination: `k_direct`, or in layers with `useLangevin` the Langevin rate
    # (`Calc_Langevin_Factor`); none on the electrodes.
    k_direct = p["k_direct"][lid]
    langevin_field = None
    if st.langevin is not None and st.langevin.any():
        if st.langevin_mobility == "simss":
            mob_n, mob_p = interleaved("mu_n", "nu_int_n"), interleaved("mu_p", "nu_int_p")
        else:
            mob_n, mob_p = p["mu_n"][lid], p["mu_p"][lid]
        per_mob = p.get("preLangevin", xp.ones_like(p["k_direct"]))[lid] * Q / (
            p["eps_r"][lid] * EPS_0)  # fmt: skip
        k_direct = xp.where(st.langevin[lid], per_mob * (mob_n + mob_p), k_direct)
        dep = st.mob_dep if st.mob_dep is not None else np.zeros((len(st.langevin), 2), int)
        field = interior & (st.langevin & dep.any(axis=1))[lid]
        if field.any():  # the rate in the field of its interval (SIMsalabim's `mun[i]`)
            langevin_field = {
                "n": xp.where(field, per_mob * mob_n, 0.0),
                "p": xp.where(field, per_mob * mob_p, 0.0),
                "before": (field & iface & (st.langevin_mobility == "layer")).astype(float),
            }
            k_direct = xp.where(field, 0.0, k_direct)
    k_direct = xp.where(interior, k_direct, 0.0)

    trap = interior & st.traps[lid]
    E_t, N_t, on = p["E_t_bulk"], p["N_t_bulk"], trap
    levels = st.bulk_trap_file is not None and st.bulk_trap_file.any()
    if levels:  # layers × levels, from a trap file
        E_t, N_t = _levels(st.bulk_trap_file, p["bulk_trap_E"], p["bulk_trap_N"], E_t, N_t, xp)
        on = trap[:, None]

    def col(v):  # per layer or point, or a column against the levels
        return v[:, None] if levels else v

    nt0 = col(p["N_c"]) * xp.exp((col(p["E_c"]) - E_t) / Vt)
    pt0 = col(p["N_c"]) * xp.exp((E_t - col(p["E_v"])) / Vt)
    # Each level its own capture coefficients where a trap file gives them, else its layer's.
    own = levels and "bulk_trap_Cn" in p
    Cn, Cp, on_c = ((p["bulk_trap_Cn"], p["bulk_trap_Cp"], on) if own
                    else (p["C_n_bulk"], p["C_p_bulk"], trap))  # fmt: skip
    srh = {key: xp.where(where, v[lid], 0.0) for key, v, where in (
        ("Nt", N_t, on), ("Cn", Cn, on_c), ("Cp", Cp, on_c),
        ("nt0", nt0, on), ("pt0", pt0, on))}  # fmt: skip
    trap_charge = trap_cwe = None
    kind = st.bulk_trap_type if st.bulk_trap_type is not None else np.zeros(len(st.traps), int)
    if st.bulk_trap_types is not None:  # each level its own type (`TRAP_FILE_TYPE`)
        kind = np.where(st.traps[:, None], st.bulk_trap_types, 0)
        charged, donor = on & (kind[lid] != 0), kind[lid] == 1
    else:
        charged, donor = on & col((st.traps & (kind != 0))[lid]), col(kind[lid] == 1)
    if charged.any():  # SIMsalabim's `Calc_Trap_Filling_Charge`: |type|·(cwe − f)·N_t per level
        trap_charge = xp.where(charged, srh["Nt"], 0.0)
        trap_cwe = xp.where(charged & donor, 1.0, 0.0) + 0.0 * srh["Nt"]

    if st.gen_mode == "calc":
        G = optics_generation(st.optics, x, lid, [p["L"][k] for k in range(len(st.layer_gen))],
                              st.layer_gen, xp, p.get("dE_nk"), front=p.get("L_front"),
                              back=p.get("L_back"), spectrum=p.get("spectrum"),
                              k_scale=p.get("k_scale"))  # fmt: skip
    elif st.gen_mode == "none":
        G = p["G_ehp"][lid]  # SIMsalabim's: each layer's own, whatever its `layerGen`
    else:
        G = _generation(p["gen_x"], p["gen_G"], x, lid, st.layer_gen, total, xp)
    G = xp.where(interior, G, 0.0)
    G2 = None  # the second profile (`genProfile2`, jaxdd's)
    if st.gen2_mode == "calc":
        G2 = optics_generation(st.optics, x, lid, [p["L"][k] for k in range(len(st.layer_gen))],
                               st.layer_gen, xp, p.get("dE_nk"), front=p.get("L_front"),
                               back=p.get("L_back"), spectrum=p["spectrum2"],
                               k_scale=p.get("k_scale"))  # fmt: skip
    elif st.gen2_mode == "file":
        G2 = _generation(p["gen2_x"], p["gen2_G"], x, lid, st.layer_gen, total, xp)
    if G2 is not None:
        G2 = xp.where(interior, G2, 0.0)

    ions = {}
    for species in ("anion", "cation"):
        conc = p[f"N_{species}"]
        mobile, fixed = getattr(st, f"{species}_mobile"), getattr(st, f"{species}_fixed")
        index = getattr(st, f"{species}_region")
        if index is None:
            index = np.where(mobile, 0, -1)
        regions = range(int(index.max()) + 1)
        ions[species] = (
            mobile[lid],
            xp.sum(xp.where(mobile, p["L"] * conc, 0.0)),
            xp.where(fixed[lid], conc[lid], 0.0),
            np.stack([index[lid] == k for k in regions]) if len(regions) > 1 else None,
            xp.stack([xp.sum(xp.where(index == k, p["L"] * conc, 0.0)) for k in regions])
            if len(regions) > 1 else None,
        )  # fmt: skip

    dos = Vt * xp.log(N_c / N_c[0])

    def F(eta):  # a band's density over its N_c (`statistics.density`)
        return carrier_statistics.density(eta, st.statistics, xp)

    W_L, W_R = p["W_L"], p["W_R"]
    for side, k in ((0, 0), (1, -1)):
        if st.sfb[side]:
            W = _sfb(p["N_A"][k], p["N_D"][k], p["E_c"][k], p["E_v"][k], p["N_c"][k], Vt, xp,
                     st.statistics)  # fmt: skip
            W_L, W_R = (W, W_R) if side == 0 else (W_L, W)
    surface = None
    if st.surface is not None:
        mu_n, mu_p = interleaved("mu_n", "nu_int_n"), interleaved("mu_p", "nu_int_p")
        a_L, a_R = Vt / (total * h[0]), Vt / (total * h[NP])
        surface = {
            # A free end's velocities are its surface's (`Device.free_S`), not a contact's.
            "S": xp.stack(
                [
                    xp.asarray(-1.0 if f else p.get(k, -1.0), dtype=float)
                    for k, f in zip(SURFACE_PARAMETERS, _at_free(st.free), strict=True)
                ]
            ),
            "a": xp.stack([a_L * mu_n[0], a_L * mu_p[0], a_R * mu_n[NP], a_R * mu_p[NP]]),
            "both": xp.asarray(1.0 if st.surface == "robin" else 0.0),
        }
    braun = None
    if st.field_dep_g is not None and st.field_dep_g.any():  # SIMsalabim's `Calc_Dissociation`
        on = interior & st.field_dep_g[lid]
        eps = p["eps_r"][lid] * EPS_0
        a = xp.where(on, p["a"][lid], 1e-9)  # a safe value where unused, for the gradients
        # x[i+1] − x[i−1], from the spacing (the difference of x loses digits)
        dx = xp.concatenate([xp.ones(1), total * (h[:-2] + h[1:-1]), xp.ones(1)])
        braun = {
            "on": on.astype(float), "P0": xp.where(on, p["P0"][lid], 0.0),
            "kind": xp.asarray(st.therm_leng_dist[lid], dtype=float),
            "lpre": xp.log(3 / (4 * np.pi * a**3)), "cE": Q / (4 * np.pi * eps * a * Vt),
            "bq": Q / (8 * np.pi * eps * Vt**2), "cF": 1 / dx,
            "lkf": xp.log(xp.where(on, p["k_f"][lid], 1.0)),
            "romberg": float(st.braun_rule == "simss"),
        }  # fmt: skip
    mob_field = None
    if st.mob_dep is not None and st.mob_dep.any():  # SIMsalabim's `Calc_Elec_Mob`, `Calc_Hole_Mob`
        dep = xp.asarray(st.mob_dep[lid]) & ~iface[:, None]
        mob_field = tuple(xp.where(dep[:, c], p[g][lid] / xp.sqrt(total * h), 0.0)
                          for c, g in enumerate(("gamma_n", "gamma_p")))  # fmt: skip
    interface = None
    if st.int_traps is not None and st.int_traps.any():
        interface = _interface(st, p, h, total, Vt, xp)
    return Device(
        x=x, h=h, L=total, T=T, Vt=Vt,
        eps=p["eps_r"][lid] * EPS_0, E_c=E_c, E_v=E_v, N_c=N_c, ni=ni,
        N_D=p["N_D"][lid], N_A=p["N_A"][lid],
        mu_n=interleaved("mu_n", "nu_int_n"), mu_p=interleaved("mu_p", "nu_int_p"),
        k_direct=k_direct,
        srh_Nt=srh["Nt"], srh_Cn=srh["Cn"], srh_Cp=srh["Cp"],
        srh_nt0=srh["nt0"], srh_pt0=srh["pt0"],
        G=G, G2=G2,
        offset_n=E_c - E_c[0] + dos, offset_p=E_v - E_v[0] - dos,
        V0=0.5 * (-W_L + W_R), VL=0.5 * (W_L - W_R),
        # the bands' densities at the contacts' Fermi level (`statistics.density`)
        n_left=N_c[0] * F(-(W_L - E_c[0]) / Vt),
        n_right=N_c[-1] * F(-(W_R - E_c[-1]) / Vt),
        p_left=N_c[0] * F((W_L - E_v[0]) / Vt),
        p_right=N_c[-1] * F(-(E_v[-1] - W_R) / Vt),
        W_L=W_L, W_R=W_R, G_frac=p["G_frac"],
        i0=tuple(i0), i1=tuple(i1),
        anion_mask=ions["anion"][0], cation_mask=ions["cation"][0],
        anion_total=ions["anion"][1], cation_total=ions["cation"][1],
        anion_fixed=ions["anion"][2], cation_fixed=ions["cation"][2],
        pre_cond=st.pre_cond, V_pre=p["V_pre"], fix_ions=st.fix_ions, interface=interface,
        R_series=p.get("R_series", 0.0), R_shunt=p.get("R_shunt", -1.0), left_elec=st.left_elec,
        trap_charge=trap_charge, trap_cwe=trap_cwe, surface=surface,
        mob_field=mob_field, langevin_field=langevin_field, braun=braun,
        curr_diff=st.curr_diff,
        anion_slots=ions["anion"][3], anion_totals=ions["anion"][4],
        cation_slots=ions["cation"][3], cation_totals=ions["cation"][4],
        mu_anion=p["mu_anion"][lid], mu_cation=p["mu_cation"][lid],
        anion_max=p["N_max_anion"][lid] if st.ion_sites else None,
        cation_max=p["N_max_cation"][lid] if st.ion_sites else None,
        free=st.free,
        free_S=xp.stack([xp.where(f, xp.asarray(p[k], dtype=float), 0.0)
                         for k, f in zip(SURFACE_PARAMETERS, _at_free(st.free), strict=True)])
        if any(st.free) else None,
        statistics=st.statistics,
        auger_n=xp.where(interior, p["C_n_Auger"][lid], 0.0) if st.auger else None,
        auger_p=xp.where(interior, p["C_p_Auger"][lid], 0.0) if st.auger else None,
    )  # fmt: skip


def build_device(setup: Setup, grid_split: str = "exact", surface: str = "extraction",
                 langevin: str = "layer", braun: str = "exact",
                 grid: str = "graded", statistics: str = "boltzmann") -> Device:  # fmt: skip
    """The device of a SIMsalabim input (checked by `check_supported`), in NumPy. `grid_split`
    "simss" shares the grid points among the layers as SimSS's 10-byte reals do
    (`layer_points`; docs/differences.md §5), for a comparison point by point; `surface` how
    finite surface recombination at the contacts acts (`SURFACE_MODELS`); `langevin` which
    mobilities the Langevin rate takes (`LANGEVIN_MOBILITIES`); `braun` how Braun's dissociation
    probability is integrated (`BRAUN_RULES`); `grid` jaxdd's grid, graded geometrically towards
    every layer's ends (`"graded"`, `_graded_layout`, the default), or SIMsalabim's (`"simss"`,
    `Make_Grid`: SimSS's own, for a comparison with it point by point; docs/differences.md §12);
    `statistics` the carriers' (`statistics.STATISTICS`; docs/model.md)."""
    return device_arrays(*device_parameters(setup, grid_split, surface, langevin, braun, grid,
                                            statistics))  # fmt: skip
