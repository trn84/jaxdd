# Where jaxdd differs from SIMsalabim, and why

jaxdd solves SIMsalabim 5.36's discrete equations (on SIMsalabim's grid with `grid="simss"`,
§12; the same Scharfetter–Gummel discretisation, the same current in either form). Where
SIMsalabim's result is not the solution of those equations, or it approximates what jaxdd can
compute exactly, jaxdd takes the physically correct answer by default, listed here, each with a
way to reproduce SIMsalabim's number (§7 says why two have none, §10 why jaxdd refuses those
inputs).

## 1 Convergence: SimSS stops early, jaxdd does not

**What.** SimSS iterates Poisson and the two continuity equations in turn (Gummel) with
successive under-relaxation, and stops when the relative change of the densities falls below
`tolDens` (1e-5 by default, `convVar = 1`). A damped iteration that changes slowly passes that
test before it has converged. The sign is SimSS's own `errJ`: the spread of the current across
the device, which a converged steady state has at zero.

**How large.** On 1000 devices without ions drawn from a parameter table of perovskite cells
(`validation/table_gate.py`), 76 differ from SimSS by more than 1e-3 in the
collection `η = (J_dark − J_light)/J_gen` up to 1.0 V:

- 52 only at the first voltage of the scan (−0.2 V), where SimSS starts from its crude initial
  guess. The worst: a device at `L_diff/d` 0.1 with a 300 nm ETL at 1e18 cm⁻³, where SimSS
  reports **+136 A/m² in the dark at −0.2 V** (± 0.40) — a current a dark diode in reverse
  cannot carry; jaxdd gives −2e-5 A/m². One voltage later SimSS agrees with jaxdd.
- 18 more within three times SimSS's own `errJ` at the voltage in question.
- The remaining 6 (gaps of 1.7–2.8e-3 near 1 V): SimSS rerun with `tolDens` and `tolPois`
  1e-9 lands on jaxdd to 3e-9 and 1e-8. The default-tolerance curve is SimSS's error.

All 76 are at `L_diff/d` ≤ 2, most with a transport layer doped at 1e17–1e18 cm⁻³.

**jaxdd.** Newton's method on all unknowns at once, to a step of 1e-10 (potential in `V_T`,
densities relatively) or to the round-off floor (a step below 1e-6 that has stopped falling).
There is no switch to stop early; to compare with SimSS, run SimSS tighter
(`tolDens = tolPois = 1e-9`), or discard the voltages where SimSS's `errJ` is large.

## 1b Frozen ions: SimSS freezes an unconverged pre-bias, off its ion number

**What.** With `preCond` and `fixIons`, SimSS solves the pre-bias with the ions free, then holds
them for the scan. If the pre-bias does not converge within `maxItSS` (its log: "No
convergence for Vint=" at `Vpre`, the first solve), SimSS goes on and freezes the ions of its
last iteration. Those are off their number: each iteration of `Main_Solver` sets the profile
from the potential and rescales it to `N·L` (`Calc_Ion_Distribution_Steady_State`,
`Rescale_Ion_Density`), then `Solve_Poisson` multiplies the mobile ions by `exp(±ΔV/V_T)` and
does not rescale; only at a fixed point is that factor 1. Nothing in `JV.dat` shows it: `errJ`
is the scan's, and the scan solves the frozen ions cleanly. A tighter `tolDens` does not help.

**How large.** On 48 random points of a parameter grid of perovskite cells with ions, at three
SimSS's frozen anions and cations were off `N·L` by 0.8–6.5e-4, opposite for the two species — at 1e18 cm⁻³ up to 1e-4 C/m² of net ionic charge,
about 0.25 V across a 500 nm absorber — and `η` off by 4e-3 to 3.7e-2 (`J_SC` 6 % at
`L_diff/d` 0.2). Given SimSS's frozen ion numbers (the device's `anion_total`, `cation_total`),
jaxdd reproduces SimSS's curves to 9e-5 of `η`: the whole gap is the ions' number.

On the hard set of `validation/tiers.py`, 134 devices still differ by more than 1e-3 of the
generation current with SimSS at tolerances of 1e-9, all with a pre-bias that did not converge.
With SimSS's frozen ion numbers (and its split of the grid points, `grid_split="simss"`) jaxdd
comes to within 2.0e-5 of all of them, with its frozen profile to within 2.6e-7.

**jaxdd.** The pre-bias by Newton with the ions' number as a constraint, held to round-off
(1e-15 of `N·L`); a pre-bias that does not converge is flagged (`converged` false at every
voltage of the scan), never frozen silently. To reproduce SimSS's number, set the device's ion
totals to SimSS's frozen ones.

## 2 The Bernoulli function

**What.** SimSS evaluates `B(x) = x/(eˣ − 1)` by Taylor series of order 1 below |x| = 0.05,
2 below 0.45 and 4 below 1.5 (`Units/DDRoutines.pas`, `B`). The error reaches 2e-4 relative
at the first switch and 8e-4 at the last, and it enters every Scharfetter–Gummel flux.

**How large.** Up to 3e-4 of the current scale at high forward bias on perovskite cells
(`validation/compare_simss.py` with and without `--bernoulli=simss`).

**jaxdd.** The exact function by default (`bernoulli`: the full expression, its series only
below |x| = 1e-2 to second order, with finite derivatives everywhere). `bernoulli_name="simss"`
reproduces SimSS's approximation; with it, jaxdd and SimSS agree to 1–2e-6 of the scale.

## 3 The ions' steady profile

**What.** SimSS builds the zero-current ion profile point by point as a product of Bernoulli
ratios `B(±Δ)/B(∓Δ)` (`Calc_Ion_Distribution_Steady_State`), which is `exp(Δ/V_T)` exactly only
with the exact `B`.

**jaxdd.** The Boltzmann profile `exp(±V/V_T)`, normalised to the layer's number of ions with
SimSS's trapezoidal rule. With SimSS's approximate `B`, the two differ by `O(Δ³)` per step; the
largest effect seen is 1.9e-4 of the current scale (1e18 cm⁻³ free ions, doped layers).

## 4 The start of each voltage

**What.** SIMsalabim starts each voltage of a scan from the last two solutions extrapolated
linearly in the voltage (`Extrapolate_Solution`).

**jaxdd.** The batched solver does the same, but holds the extrapolated change of each unknown
at each point to one Newton step's caps (10 `V_T` in the potential, 5 in `ln n`, `ln p` and the
ion logarithms), and extrapolates only from voltages that converged. A density far below
anything that matters (in the dark, over much of a thick device with a thick doped transport
layer) has an undetermined logarithm, and extrapolating it unclipped put the start e^100 off
and lost every voltage after short circuit ([solver.md](solver.md), "Why the extrapolated
change is clipped"). Where the change is within
the caps, which is everywhere on the benchmark devices and on 1000 devices of a perovskite
parameter table, the start is SIMsalabim's and the curves are bit for bit the same. The
one-device `solve_jv` starts from the last converged solution. This is a difference in the
path, not in the result: a converged voltage is the solution of the same equations either way.

## 5 The grid's share of points: SimSS's rounding on a whole number

**What.** `Make_Grid` gives each layer `FLOOR((NP − n_thin·5)·L/(Ltot − L_thin))` points
beyond its first, at least five. Where that share is a whole number in exact arithmetic — every
layer but one thin, so that `L/(Ltot − L_thin)` is 1, or thicknesses in simple ratios
(100/500/200 nm, 30/240/30 nm) — `FLOOR` is decided by the last bit of the arithmetic. SimSS's
10-byte reals land just below the whole number on some of those stacks and give the layer one
point less: 0.7/350/0.7 nm with `NP` 400 gets 389 absorber points instead of 390, the last
layer one more. float64 lands below it on other stacks. The grid is then one node off at an
interface: the absorber's last node is the next layer's first.

**How large.** Where ions pile up at that interface (frozen at accumulation), the node moves
the peak: on a parameter grid of perovskite cells with ions, four of 284 sampled
curves that missed SimSS by more than 1e-3 in `η` were this, 1.3–1.9e-3 up to 1.0 V, all on
stacks with both transport layers thin (0.7 and 1.4 nm). With SimSS's split jaxdd met SimSS
there to 4–6e-5. It is a discretisation error of the grid, not of either solver.

**jaxdd.** The share in exact rational arithmetic from the input's decimal strings
(`device.layer_points`, `split="exact"`, the default): the number of points SIMsalabim's
formula means, on every platform. `build_device(setup, grid_split="simss")` repeats SimSS's
operations in its order, each rounded to an 80-bit extended value (independent of the
platform's `long double`); it gave SimSS's points on all eight stacks checked against SimSS's
`Var.dat` (its `lid` column), among them SIMsalabim's own `Tests/test_13`, and agrees with x87
arithmetic on 24 000 random stacks.

## 6 Interpolating n,k data and the spectrum

SIMsalabim's linear interpolation of n,k data and of the spectrum onto the wavelengths
(`InterExtraPolation`, order 1) takes the two data points to the left of the interval that holds
the wavelength, so a wavelength strictly between two data points is extrapolated from the
interval before. On data at whole nanometres, which every file SIMsalabim ships is, each
wavelength hits a data point and the result is exact either way. jaxdd interpolates within the
bracketing interval (and extrapolates linearly beyond either end, as SimSS does); on data off the
1 nm grid the two differ.

## 7 Surface recombination at the contacts

**What.** With a finite surface recombination velocity at a contact, SimSS 5.36's condition for
the density there (`Cont_Eq_Elec`, `Cont_Eq_Holes`) is, with `F` the Scharfetter–Gummel flux of
the contact's interval in `+x` (electron current or hole current over `q`):

| | SimSS 5.36 | physical (`J·n̂ = ∓q·S·(n − n_eq)`) |
|---|---|---|
| electrons, left | `F = S·(n − n_eq)` | the same |
| holes, right | `F = S·(p − p_eq)` | the same |
| electrons, right | `F = S·(n − n_eq)` | `F = −S·(n − n_eq)` |
| holes, left | `F = S·(p − p_eq)` | `F = −S·(p − p_eq)` |

At the last two ends `S` has the wrong sign: there the condition is a source of carriers, not
a sink. These are the minority carriers at the contacts in the usual orientation (the
electrons at the anode, the holes at the cathode), where a finite `S` is usually set. Its
switch "finite only while extracted, else `n_eq`" tests the same sign of the previous voltage's
current (`Jn[0] > 0`, `Jn[NP] > 0`) at both ends, so at those two ends it holds the condition
while the carrier is injected.

**How large.** The 1 nm stack without band offsets (all three layers `E_c` 4, `E_v` 5.6 eV),
`S_n_R = S_p_L`, SimSS 5.36: at 1e4, 1e2 and 1 m/s it stops with a floating-point
exception (invalid operation, underflow, division by zero) during the scan; before it, at 1e2 m/s
and 1.0 V, it reports a photocurrent of −1339 A/m² from a generation of 254 A/m². At 1e-2 and
0 m/s it gives the blocking contact's curve (`V_oc` 0.998 V), as both conditions do at `S` = 0.
jaxdd on that stack lit uniformly (`none_light` without offsets): the current at 1 V rises
monotonically from 44 A/m² at an infinite `S` to 877 at 0, and the device turned around
(`leftElec = 1`, the carriers then at the ends SimSS has right) gives the same curve to 1e-11
(`tests`).

**The switch, at the ends SimSS has right.** SimSS takes each contact's branch from the sign of
`Jn[0]` (`Jp[NP]`) of the voltage before, held through all iterations of a voltage. At the
first voltage past a change of direction it solves with the old branch, whose condition does not
hold at its solution: on `tests/data/surface_light` (20 and 50 m/s for the majority carriers)
SimSS reports 43.6 A/m² at 1.05 V, which jaxdd reproduces to 2e-9 with that branch held, and
110.0 A/m² with the branch that holds. One voltage later both agree again; the gap depends on
the voltage step.

**In time (ZimT).** The same switch, from the step before, makes a blocking contact (`S` = 0)
leak after a laser pulse: where it takes the injected branch the contact's density is `n_eq`,
an ohmic contact. A uniform film between two such contacts at 'sfb', radiative recombination
alone, 0 V (`validation/trpl_zimt.py`): no field, no current, so each implicit-Euler
step is known in closed form. jaxdd is within 1.2e-5 of it; ZimT 5.36 reports every step
converged, lets up to 5.6e5 A/m² through its blocking contacts and is 30 % low at 7 ns, 80 % at
73 ns, all but empty at 10 µs. With electrodes chosen to mimic a half-stack without them
(`trpl_halfstacks.py`'s best case) it stops at the first step of glass/SnO2/FAPbI3 ("EInvalidOp:
Invalid floating point operation") and on glass/FAPbI3/Spiro lets up to 6.8e6 A/m² through and
reaches 12 ns in 30 min ([validation.md](validation.md#trpl-without-electrodes)).

**jaxdd.** The physical condition at all four ends, finite while the carrier is extracted
(SimSS's manual) or in both directions (`surface="robin"`); during Newton each contact's branch
is held and changed near convergence until it holds at the solution ([solver.md](solver.md)).
There is no switch to SimSS's numbers: at the two ends with the wrong sign they are not a
solution of any steady state (currents above the generation, SimSS's own crashes), and the
lagged branch is a property of SimSS's iteration, one voltage per change of direction. A
comparison with SimSS sets `S` only at the electrons' left and the holes' right end and leaves
out the voltage after a change of direction.

## 8 The Langevin rate at the last point of a layer

**What.** SIMsalabim's `Calc_Langevin_Factor` takes, at each point `x_i`, the mobilities `mu[i]`
of the interleaved mesh, "the mobility at x = x_i as well; this avoids averaging over grid points
in adjacent layers". At the last point of each layer but the last, `mu[i]` is the interval across
the interface, whose mobility `Calc_Elec_Mob` has set to the transfer `L·h·ν_int/V_T`: the
Langevin rate there is that of the interface's thermionic transfer, not of the layer.

**How large.** `tests/data/langevin_light` (Langevin in all three layers of the 1 nm stack,
`preLangevin` 1e-2 in the absorber): the rate at those two points is 20 and 3 times below the
layer's, and the curve 3.7e-5 of its scale off the one with the layer's mobilities; Langevin
recombination itself moves it by 2 %.

With field-dependent mobilities as well (`langevin_field_light`) the same points differ, 6.2e-5.

**jaxdd.** Each point's layer's mobilities (`langevin="layer"`, the default; with a
field-dependent mobility the layer's last interval, in its field, at its last point); SimSS's
with `langevin="simss"`, within 1.4e-10 and 1.5e-10 of SimSS on the two devices.

## 9 Braun's dissociation probability: Romberg to 1 % and a cut Bessel series

**What.** SIMsalabim's `Calc_Dissociation` averages Braun's probability over the distance
distribution by `RombergIntegrationValues` with a relative tolerance of 1 % (`TolRomb`), its
stopping rule comparing two successive estimates only. It starts from the two ends of the
interval, 0.01 to 20 times `a`, where the Gaussian distribution has almost no weight: early
estimates agree with each other before the grid resolves the distribution. Its `Bessel` is
the series of `J(b) = 2·I₁(√(8b))/√(8b)` cut after `b¹¹`.

**How large.** On the probability itself (`a` 0.3–1.5 nm, `ε_r` 3.5–24, fields up to 1e8 V/m):
the integral up to 4.6e-3 relative off (Gaussian, `ε_r` 24, `a` 1 nm, `k_f` 1e6), the series up
to 2 % at `b` = 32 (`ε_r` 3.5 and 1e8 V/m). On `tests/data/braun_light` with `a` 1 nm and `k_f`
1e6: J_sc 8.6e-4 off, the curve 2.6e-5 of its scale. On `braun_light` as it is (`a` 0.5 nm,
`k_f` 1e9) the two agree to 6e-9.

**jaxdd.** Gauss–Legendre in `ln r`, 512 nodes, to 1e-14, and the exact `J` (`braun="exact"`,
the default); SimSS's Romberg integration, stopped point by point as SimSS stops it, and its
series with `braun="simss"`, within 2.1e-10 of SimSS on `braun_light`.

## 10 Ionic regions of several layers: two cases SimSS solves against the input

**What.** SIMsalabim's `Init_Ionic_Region` builds each species' regions from runs of layers
that let it enter (`ionsMayEnter`). Two cases come out against what the input says:

- **A region found does not reset its start.** The next region of the same species, if it
  follows directly, begins where the one before began. Immobile anions (3e21 m⁻³) in the ETL of
  `tests/data/pin_iface_light`, before the absorber's mobile ones: SimSS solves one mobile
  region over both, the absorber's anions spread into the ETL, which may not take them, up to
  4e23 m⁻³, and the ETL's own fixed anions are gone.
- **A region is mobile if its last layer's mobility is.** A layer that lets the ions enter but
  gives them `mu = 0`, after the layer with mobile ions: the region of both is immobile, and
  SimSS holds all its ions at their starting density (the absorber's 1.5e21 anions uniform).

**jaxdd.** Both are refused by name (`ion_region_problems`): the input says something SimSS
does not do, and neither reading is clearly the one meant. Close the layer between the two
regions (`ionsMayEnter = 0`), or give the ions a mobility in the layer they enter.

## 11 The ions' current with several regions of one species (ZimT)

**What.** ZimT 5.36's `Calc_All_Currents` computes each mobile region's ion current into one
array per species, each region by `Calc_Curr_Int` (or `Calc_Curr_Diff`), which first sets the
current outside the region to zero: the regions before it among it. Of several regions of one
species only the last one's current is left, in the ions' columns of the `tJFile` (`Jnion`,
`Jpion`), in `Jint` and so in `Jext`, and in the open circuit and series resistance, whose
`Vint` is found from them. With anions and cations in both transport layers
(`tests/data/zimt_regions2_light`, mobilities 1e-12 m²/Vs) ZimT's `Jnion` is 1/60 and its
`Jpion` 1/14 of both regions' (2.5e-7 of the scale in `Jext` here; more with faster ions).

**jaxdd.** Every region's current, by default; ZimT's with
`solve_transient(..., zimt_ion_currents=True)`, to 1e-8 of the scale.

## 12 The grid: jaxdd's own by default

**What.** SIMsalabim's `Make_Grid` gives each layer points in proportion to its thickness and
at least five, and grades them within it by `grad`. A layer whose share is below five keeps
five at any `NP`, so a 1 nm transport layer stays at five points however many the device has,
and on devices with ions accumulated at interfaces, thin doped layers or 1 nm layers the grid
converges slowly, not always monotonically, or not at all: on 4096 hard devices at its default
400 points 27 % meet the validation criteria, at 3200 points 95 % (docs/validation.md). This is
no error in SIMsalabim's equations; it is how far its grid's curves are from the equations'
solution in space.

**jaxdd.** Its own grid by default (`build_device(setup, grid="graded")`, docs/model.md): every
layer graded geometrically towards its ends, its points by need. At 400 points it meets the
criteria on 99.6 % of the same devices, all at 800; both grids converge to the same curves.
SIMsalabim's grid with `grid="simss"` (also `device_parameters`), for a comparison with SimSS
point by point; the curves then differ from the graded grid's by SimSS's grid error.

## 13 The integral current in time (ZimT)

**What.** ZimT's integral form of the current (`Calc_Curr_Int`, `currDiffInt = 2`, its default)
builds each carrier's current along the device from `U = R − G + dti·(n − n_prev)` as
`J[i] = J[i−1] ± q·L·h[i]·U[i]`: each point's `U` over the interval after it. The point's
continuity equation, and Poisson's, hold in its control volume, `(h[i−1] + h[i])/2`. In the
steady state this makes no difference: both carriers' `U` are the same and their sums cancel
in the total. In time they differ by the charge's change, which Poisson's equation makes the
displacement current's change from one interval to the next, in the control volume; summed
over `h[i]` instead, the total current is not the same on every interval, and its average is
off by about `½·q·L·Σ (h[i] − h[i−1])·dti·Δ(p − n)[i]`: an error of first order in the grid
wherever its spacing changes, largest where charge builds up in time, near the interfaces
and contacts. (`Calc_Curr_Int`'s comment relies on a uniform spacing near the interfaces;
SIMsalabim's grid is uniform there over three intervals.) ZimT's sum for the constant `K`
also starts with the left contact's own change in half an interval, a density no equation
stores; it moves with finite surface recombination. The solution is not affected (but at the
open circuit and behind a series resistance, where the current sets `Vint`), only the current
read from it; the differential form (`currDiffInt = 1`) of the same solution has no such sum.

Against the differential form on the graded grid at 6400 points, in units of the current's
scale, at 400 / 1600 / 6400 points (`tests/data/zimt_*`):

| | ZimT's sum, SIMsalabim's grid | the equations' current, SIMsalabim's grid | ZimT's sum, graded grid | the equations' current, graded grid |
|---|---|---|---|---|
| light on and off (`zimt_photo_light`) | 2.8e-3 / 1.5e-3 / 3.6e-4 | 8.3e-4 / 9.4e-4 / 1.9e-4 | 2.0e-3 / 6.0e-4 / 1.9e-4 | 5.4e-5 / 1.9e-6 / – |
| with finite surface recombination (`zimt_photo_surface_light`) | 2.7e-2 / 7.6e-3 / 2.2e-3 | 8.5e-4 / 9.6e-4 / 1.9e-4 | 3.0e-2 / 7.8e-3 / 2.1e-3 | 4.0e-5 / 2.4e-6 / – |
| a sweep in 2 × 100 ns (`zimt_sweep_light`) | 2.9e-3 / 5.9e-4 / 1.6e-4 | 2.5e-4 / 1.9e-4 / 3.2e-5 | 3.9e-3 / 7.9e-4 / 1.9e-4 | 9.2e-6 / 5.7e-7 / – |

With traps the same as without (2.0e-3 / 6.0e-4 / 1.9e-4 against 5.2e-5 / 1.8e-6 on the graded
grid); the photovoltage at the open circuit (`zimt_tpv_light`), of its excursion of 8.5 mV:
2.0e-3 / 3.5e-4 / 7.9e-5 against 2.3e-4 / 1.1e-5. "The equations' current" is the differential
form's and jaxdd's integral form's alike: the two agree to 5e-11 of the scale at every size.

**jaxdd.** By default the integral form in time sums each point's `U` over its control volume
and leaves the contact's change out (`batch._sum_widths`, docs/model.md "Transients"): the
current the equations balance, the same on every interval, without reading it off single
fluxes. ZimT's sums with `solve_transient(..., zimt_current=True)`, to 1e-9 of ZimT's scale on
SIMsalabim's grid. The steady state is SIMsalabim's as it is.

## 14 Ions bounded by their sites (jaxdd's, off by default)

**What.** SIMsalabim distributes free ions by Boltzmann's statistics, which let them stack
without limit: frozen at full accumulation, 1e18 cm⁻³ of them reach 1.5e21 cm⁻³ at the
interfaces, close to the halide sites' 1.2e22 cm⁻³. That is SIMsalabim's model, not an error in
its equations.

**jaxdd.** SIMsalabim's by default. A layer's `N_max_anion`, `N_max_cation` bound each mobile
species by its sites (docs/model.md, "Ions bounded by their sites"); they change what an ion
density means at the high end, so curves with and without them are not to be mixed. SimSS does
not read these parameters.

## Not differences

Reproduced on purpose, because they are part of the discrete equations SimSS defines:

- **The total length** is the sum of the layers, not the last grid point: SimSS equalises the
  spacing across each interface after building the grid, and `Σh` is then slightly off 1. The
  generation profile is stretched to the layers' sum, and every scale uses it.
- **The current across an interface** is set to the one before it plus the current through the
  interface traps, and the points after it keep their values ([model.md](model.md)).
- **Interface-trap capture** differs between the two carriers point by point: each point of an
  interface captures from its own densities into traps whose occupancy both points set.
- SimSS's constants (`q`, `k`, `ε₀` in five digits), not CODATA's.
