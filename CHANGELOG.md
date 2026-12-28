# Changelog

What changes from one release of jaxdd to the next. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), the versions
[semantic versioning](https://semver.org/): before 1.0 a minor version (0.2, 0.3, …) may change
the API, and says so here.

## [Unreleased]

## [0.9.0] – 2026-12-28

A CUDA kernel beside the package, a prototype for NVIDIA GPUs, and a fix for devices with one free
end. The API is that of 0.8.0.

### Added

- **A CUDA kernel for J-V curves, transients and impedances** (`cuda/`, a prototype beside the
  package, for NVIDIA GPUs): one device per thread, so that no device waits for the slowest of its
  batch, with the state in FP64 and the matrix in FP32, and with derivatives in named parameters of
  the device. In the README's benchmark it solves 41 165 J-V curves/s on an RTX 4070 Ti SUPER and
  77 900 on an A100. The current is off from the JAX solver's by some 1e-8 of its scale in the
  median, by up to a few 1e-4 in single hard devices. It is compiled at run time, without a
  compiler on the machine. jaxdd itself does not use it: the JAX solver stays the default and the
  reference (docs/hardware.md, "The CUDA kernel, and when the JAX solver is the better choice").
  `tests/test_cuda_kernel.py` compares both; it is skipped without an NVIDIA GPU.

### Fixed

- **One free end beside a contact** (`W_L` or `W_R` = `free`, not both): the velocities were taken
  for the wrong ends. The free surface did not recombine at all, whatever its `S_n` and `S_p`, and
  the contact lost one of its own two, which then counted as infinite. Films with both ends free
  and devices between two contacts are as before.

## [0.8.0] – 2026-12-26

Faster J-V curves on a GPU, AMD's MI50, and a fix of the convergence at a blocking contact beside
an ohmic one. The API is that of 0.7.3.

### Added

- **AMD MI50 (gfx906)**: `JAXDD_ROCM=1` works around the faults of JAX 0.4.31's ROCm image on
  that card, which gave wrong numbers or stopped with a memory fault (`jaxdd.rocm`,
  docs/hardware.md, "AMD Instinct MI50"), and a batch's block sweep runs there in one HIP kernel,
  once `rocm/build.sh` has compiled it (`JAXDD_SWEEP=hip`). One card capped at 100 W runs 647
  J-V curves/s, 526 without the kernel. Without the variable nothing changes, on any device.
- **Two versions side by side**: `validation/ab.py` times another version's `src` against this one
  on one GPU, in turns, and compares their currents; `STEPS=ab benchmarks/apptainer.sh` runs it on
  a cluster.

### Changed

- **Faster on a GPU**: the two small products of the bordered system (`Wᵀ·X_U`, `Wᵀ·X_F`) are
  sums there, not batched matrix products of the GPU's BLAS (`batch._border_product`,
  docs/solver.md, "The bordered system"). On an RTX 4070 Ti SUPER `validation/bench.py`'s J-V
  curves run 11 % faster, `validation/transient_bench.py`'s transients 1 to 6 %. On an A100 SXM4
  (40 GB), 0.7.3 against this version (`validation/ab.py`): J-V curves 5 % faster at batch 16 384
  (2895 against 2754 per second) and 3 % at 4096, transients 1 %. The results agree to round-off
  (1e-9 of the current scale). On a CPU nothing changes, to the bit.

### Fixed

- **A blocking contact beside an ohmic one**: a carrier with infinite surface recombination has no
  choice between extraction and injection, but the check for it ran there too, on round-off where
  no current flows, and each change started the test for convergence anew. In
  `tests/test_free_surface.py`'s stack in the dark `solve_jv` took 7 to 130 Newton steps per
  voltage, a different number on every machine, and on an AMD GPU one voltage did not converge in
  200; it takes 6 to 16 now, the same on a CPU and a GPU (`solver._contact_branch`, docs/solver.md,
  "Contacts with finite surface recombination"). A batch without a finite `S` is unchanged, to the
  bit.

## [0.7.3] – 2026-12-24

The solver is 0.7.2's: `src/` is unchanged. One test of 0.7.2 failed on another CPU.

### Fixed

- **`test_the_open_circuit_is_found_from_the_short_circuit`** asked for the current at the open
  circuit it finds to be 0 within 1e-9 of its scale. The differential current of
  `tests/data/zimt_sweep_diff_light` at ten times its light has a round-off of that size, 9e-10
  on one CPU and 2e-9 on GitHub's, where the test of 0.7.2 failed. The bound is now 1e-8; the
  integral current's round-off is 1e-13.

## [0.7.2] – 2026-12-24

Two faults of Newton far from the solution, found on transients at the open circuit. The J-V
curves of `tests/data` are those of 0.7.1 to the bit, in the same Newton steps.

### Fixed

- **`solve_transient`: a steady state at the open circuit** (`oc` at `t = 0`) is found from the
  short circuit. The J-V curve is flat there, so Newton's step in the internal voltage is tens
  of volts (123 V for `tests/data/thin_l1_light`), and each unknown of that step was clipped on
  its own, which left a state that solves the equations of no voltage. The iterations wandered
  from it, to the open circuit after up to 71 Newton steps or not within 200 (`converged`
  False, the transient after it from a wrong state); which, round-off decided: 28 of the 230
  open circuits of `tests/data` at 1e-3 to 10 times each case's light. Now the voltage's step
  is held to 5 `V_T` (`batch.VINT_STEP_CAP`) and the other unknowns take the step that belongs
  to the held one (`batch._bordered_solve`'s `hold`); where the current's slope in the voltage
  is round-off (`batch.FLAT_ROW`), the held step takes the direction the current's sign
  gives. All 230 are found, in 4 to 22 steps. A batch takes as many steps as its slowest
  device: a batch with one such device took 200 where it now takes 20. A step within the cap
  is the step it was; converged voltages are those of 0.7.1 within 1e-9 V
  ([docs/solver.md](docs/solver.md), "Damping").
- **Newton no longer stops with a density left below the floor.** A density below 1e-12 of the
  largest `N_c` does not count for convergence. One left tens of orders below its solution by
  iterations that went astray climbs back by e^5 per step, and Newton stopped while it was on
  its way: `converged` True, the state a solution but for that point. Seen after open-circuit
  solves that had wandered, the voltage up to 0.16 mV off. A density now counts where
  Newton's own step takes it above the floor (`solver.density_weights`), in both solvers
  ([docs/solver.md](docs/solver.md), "Densities below the floor").

## [0.7.1] – 2026-12-23

The solver is 0.7.0's but for the fix below: every input of `tests/data` gives the same device to
the bit, and its steady-state cases the same curves to the bit.

### Added

- **A warning for unknown parameter names**: `check_supported` warns (`UserWarning`) of names in
  the setup or a layer file that neither SIMsalabim 5.36 nor jaxdd has (`unknown_parameters`): a
  misspelt name, one of another version of SIMsalabim, one in the wrong file. Before, they were
  ignored without a word. The device is the one without them.

### Changed

- **`build_device` and `device_parameters` check their input** (`check_supported`): `R_series` < 0,
  `R_shunt` = 0 and a `currDiffInt` other than 1 or 2 raise `NotImplementedError` naming the
  parameter. Before, only a caller of `check_supported` saw this; `currDiffInt = 3` was solved as 2.

### Fixed

- **`solve_batch`, `solve_states`: a voltage one digit of round-off beside the pre-bias** (0.525 V
  of `np.linspace` beside `Vpre = 0.525`) no longer spoils the start of the next voltage. The scan
  extrapolated from two solutions 1e-16 V apart; the current was right, but the voltage took up to
  39 Newton steps, and the whole batch with it. Two voltages closer than 1e-9 V are now one
  (`batch.SAME_VOLTAGE`).

## [0.7.0] – 2026-12-12

What a joint fit of several measurements of one device needs: trap levels of mixed types, a
ramp from the device's own voltage, the optical stack beyond SIMsalabim's, derivatives through
a transient's state and in its steps, and a second light. An input without the new keys
solves as before, to the bit (the committed cases of `tests/data`), and the benchmarks run as
fast as 0.6.1's (within 0.3 % on an RTX 4070 Ti SUPER). One change in behaviour: a state a
transient goes on from hands its derivatives on (below, "Changed"); and a trap file's header
with jaxdd's columns out of order is refused where it was read wrongly.

### Added

What a joint fit of an organic cell's J-V curves and transients (TPV, charge extraction,
photo-CELIV, OCVD) needs beyond SIMsalabim's model:

- **Each trap level's own type** (jaxdd's): a trap file whose header ends in `type`, after
  `E Ntrap` or `E Ntrap C_n C_p`, gives each level −1 (acceptor), 0 (neutral) or 1 (donor) in
  place of its layer's `bulkTrapType` (`intTrapType`), so that a charged tail sits beside a
  neutral deep level in one layer. In the steady state, in time, in the impedance and in
  batches with devices that have none; the type is the structure's (`Structure.bulk_trap_types`,
  `int_trap_types`). A file without the column gives the device as before, to the bit; SimSS
  cannot read one with it. A header that names `C_n`, `C_p` or `type` out of this order
  (`E Ntrap type C_n C_p`, one coefficient alone) is refused by name; before, such a column
  was skipped without a word.
- **A voltage relative to the open circuit's** (jaxdd's): a step with `TVG.relative` set (in
  a `tVGFile` `oc-0.5`, `oc+0`) takes its voltage from the external voltage of the last
  open-circuit step kept before it, so that a ramp starts from the voltage the device has
  reached (a photo-CELIV after its delay), as one transient and differentiable in the device's
  parameters through that voltage. From a state (`initial=`) the reference is the state's
  external voltage. Without a relative step a transient is the same to the bit.

The optical stack of a computed generation profile (`genProfile = calc`), for devices whose
electrical model has fewer layers than their optics and for a comparison with a measured EQE
(all jaxdd's; without them every profile is the same to the bit):

- **Optical-only layers**: the setup's `nkFront` with `L_front` (between the TCO and the first
  layer) and `nkBack` with `L_back` (between the last layer and the back electrode), one n,k
  file and thickness each or several, are layers of the transfer-matrix stack and not of the
  device. Their thicknesses are parameters (`L_front`, `L_back` in the dict) and
  differentiable; a thickness of 0 changes nothing. Such a layer gives the device's layers
  the profile it gives as a layer with `layerGen = 0`.
- **The spectrum as a parameter**: `spectrum` in the dict of a device with a computed
  profile, the spectral irradiance on `structure.optics["lambdas"]`, so that devices under
  different light (several LEDs, an EQE's wavelengths) share one structure and batch by
  `vmap`. `optics.generation` takes `spectrum`, `front`, `back` and `k_scale`.
- **`optics.absorptance`**: per wavelength the fraction of the incident photons reflected,
  absorbed in each layer of the stack and entering the back electrode; they sum to 1, and
  a device layer's, weighted with the spectrum's photon flux, is the integral of its
  generation profile. In NumPy or `jax.numpy`, differentiable.
- **A factor on `k`**: a layer's `k_scale` (1 by default; `device.OPTICS_PARAMETERS`,
  `OPTICS_DEFAULTS`) multiplies the `k` of its n,k data; differentiable, and 1 gives the
  profile without it to the bit.

A transient's derivatives beyond its device's parameters:

- **In the steps**: a `TVG`'s `t`, `Vext` and `G_frac` may be JAX arrays, and
  `solve_transient` is differentiable in them in forward mode (a light pulse's height, a
  delay, a ramp's slope), with a device that is traced or not. `oc`, `relative` and `track`
  stay concrete. NumPy arrays, and JAX arrays that are not traced, give the same transient to
  the bit.

A second light in a transient:

- **A second generation profile with its own factor in time** (jaxdd's): the setup's
  `genProfile2` (a file as `genProfile`'s, or `calc` with `spectrum2`: the stack under another
  spectrum) is another light's profile on the device (`Device.G2`, `Structure.gen2_mode`;
  parameters `gen2_x`, `gen2_G` or `spectrum2`), and `TVG.G2_frac` (in a `tVGFile` a fifth
  column named `G2_frac` in the header) scales it step by step, added to the first profile at
  `G_frac`: a pulse of another wavelength on a bias light. In the continuity equations, the
  terminal current, ZimT's columns and the field-dependent generation; the current scale is
  both profiles'. In `solve_transient` alone; the steady-state solvers take the first profile.
  Differentiable in the factor and in the second profile's parameters. Without `genProfile2`
  every result is the same to the bit. `optics.spectrum_on` reads a spectrum file onto the
  wavelengths.

### Changed

- **A state hands its derivatives on**: `solve_transient(..., initial=state)` no longer cuts
  the derivatives of a state that carries them, so a transient split at a step and continued
  has the unsplit one's derivatives (0.5.0 to 0.6.1 took a state as data; its values are
  unchanged). A caller that relied on the cut applies `jax.lax.stop_gradient` to the state's
  arrays.

## [0.6.1] – 2026-12-05

The solver is 0.6.0's, unchanged: what is new are the scripts and the measurements a
comparison with SimSS on sets of devices of graded difficulty needs, and a test run.

### Added

A benchmark in tiers. `validation/tiers.py` defines three sets of devices by difficulty: easy
(`bench.py`'s), medium and hard (`hard.py`'s, the medium one with ions up to 1e17 cm⁻³ and
transport layers from 10 nm; `hard_setups` takes the ranges) and prints per set the curves per
second in two passes and in one and the Newton steps needed and paid. `validation/tiers_simss.py`
runs SimSS and jaxdd on the same devices of each set (rate, convergence, the gap per device, the
devices beyond 1e-3 once more with SimSS at tolerances of 1e-9), `validation/tiers_cpu.py` jaxdd
on every core. `benchmarks/apptainer.sh` and `benchmarks/runpod.sh` have the step `tiers`,
`runpod.sh` also `run1` (`run.py` on the first GPU alone of a pod with several).
`tiers_simss.py` solves the devices still beyond 1e-3 at SimSS's tight tolerances, their pre-bias
converged, once more with SimSS's split of the grid points (`--recheck`: that step alone, from an
earlier run's files); `validation/shortcuts.py --tier TIER [N]` takes a set of `tiers.py`.
A test run with its expected output: `validation/compare_simss.py --expect=FILE` compares the
lines it prints with `validation/testrun_expected.txt` (three devices of `tests/data` against
SimSS's stored curves; the same lines on a CPU and on an NVIDIA GPU).
The README's benchmark on an A100-SXM4-80GB and on two (a rented pod): 3289 and 6496 curves/s;
its table and figure hold the machines measured with this code (the results of the
A100-SXM4-40GB and of the H100, measured with earlier code, are no longer in
`benchmarks/results`, nor their benchmark rates in the handbook: docs/hardware.md,
docs/overview.md and docs/batching.md quote the A100-SXM4-80GB's).

### Changed

`benchmarks/run.py` times SimSS and jaxdd on the CPU over ten seconds or more: 32 SimSS runs per
process by default (4 before: with 128 runs in 3.9 s, the Docker start of about a second was a
quarter of SimSS's time) and 160 repeats of jaxdd's batch per process (16 before, under two
seconds). The README's desktop is measured so: SimSS 45.6 curves/s (32.7 before), jaxdd on its
cores 669; the factors over SimSS are 15 on those cores (20 before) and 60 on an A100 (84).

## [0.6.0] – 2026-11-29

### Added

Devices at several temperatures (PLAN.md §1 of 0.5.0):

- **Temperature laws** (`jaxdd.temperature`, jaxdd's): `at_temperature(params, T, laws, gap)`
  maps `device_parameters`' dict from its own `T` to another in front of `device_tree`, pure
  and differentiable in `T` and the laws' coefficients, batched by `vmap`. A `Law(m, E)` scales
  a density of states, mobility or rate parameter by `(T/T0)^m·exp(−(E/k)(1/T − 1/T0))`, or the
  caller's own function does; `textbook_laws` gives `N_c` `m = 3/2`, `ν_int` `1/2` and the ions'
  mobilities `−1` (an Arrhenius `D`). A `Gap(slope, share)` moves `E_c` and `E_v`; trap levels
  and fixed work functions stay or follow a band or the mid-gap (`traps`, `contacts`), and
  `edge=True` moves the absorption edge with it. `check_gaps` checks a mapped dict's levels and
  work functions against its gaps. At the reference temperature every device is the unmapped
  one to the bit.
- **An absorption edge that follows the band gap** (jaxdd's): a per-layer `dE_nk` (eV, 0 by
  default, `device.OPTICS_PARAMETERS`) shifts the layer's n,k in photon energy under
  `genProfile = calc`, traced and differentiable, so devices at several temperatures share a
  `Structure` and a batch. A zero shift gives the device as before, to the bit, and its
  derivatives in the thicknesses too where the shift is known to be zero (to round-off where it
  is traced).

- **A pass through voltages between** (`solve_batch`, `solve_states`: `between=k`, off by
  default): the devices with a voltage that did not converge are solved once more with `k`
  voltages put between each two neighbouring ones and take from it the voltages that failed
  and converge so. A voltage far from the last converged one can be out of Newton's reach (0.9 V
  from 0 V with 4e24 m⁻³ of ions on 6e24 sites) where smaller steps are not; the other devices
  of the batch are not touched (docs/batching.md).

### Fixed

- **Poisson's start of one device alone on an NVIDIA GPU**: JAX's tridiagonal solve of a single
  system (a batch of one too) loses its digits there at some sizes (a barely diagonally
  dominant system of 1800 or 2001 points), and the start then converged only linearly (118
  steps on a 2000-point cell, 13 now, as on the CPU). A system alone is solved as a batch of
  two; batches of two and more are solved as before.
- **The start of a device with many mobile ions no longer depends on round-off or on
  `max_iter`.** Poisson's start held the ions' normalisations in its Jacobian, so with many ions
  (4e24 m⁻³ and more) it crawled, never reached its stop and was whichever iterate `max_iter`
  selected; coupled Newton from there walked at its step caps, and the last bit decided whether
  it converged (`tests/test_chargetransport.py`'s cell with 4e24 ions on 2e25 sites: 9 of 12
  runs with the generation moved by 1e-13 on JAX 0.12.1, 12 of 12 now, on JAX 0.4.31, 0.12.0.1
  and 0.12.1). Poisson's step now has the normalisations' change with the potential (a bordered
  tridiagonal system) and is damped as a whole; it converges in 12–15 steps there, and Newton
  from it in 12. A Newton loop ends at a step that is not a number, and no stage of the start
  begins from such an iterate. Devices without mobile ions start as before; the benchmarks'
  throughput is unchanged (docs/solver.md, "Why a Poisson-only start", "Many ions").
- **docs/model.md, "Interfaces"**: the Scharfetter–Gummel flux across an interface is thermionic
  emission at the effective velocity `ν_int·|x|/(1 − e^(−|x|))`, about `ν_int·ΔE/kT` at a large
  offset, not at `ν_int`; the model was and is SIMsalabim's.

## [0.5.0] – 2026-11-26

### Added

What a caller that ages devices step by step needs (PLAN.md §3.1 of 0.4.0):

- **A transient that goes on from a state**: `solve_transient(..., initial=state)` starts every
  device from a `TransientState` (the potential, densities and ions on every point, the traps'
  occupations, the internal voltage, the time) instead of a steady state.
  `TransientResult.final` is the last state kept, `TransientResult.state(k)` any step's (with
  `profiles=True`), and `TransientResult.t` the steps' times. A transient split at any step and
  continued so gives the unsplit one's currents to 1e-11 of their scale
  (`tests/test_transient_state.py`, four ZimT cases: mobile ions, charged bulk traps, interface
  traps, surface recombination).
- **The ions and the traps' occupations in a transient's profiles**: `profiles` holds `anion`,
  `cation` (0 outside their regions), `f_bulk`, `f_interface` and each step's `dti` beside `V`,
  `n`, `p`; the ions count each region's total at every step.
- **Auger recombination** (jaxdd's): per layer `C_n_Auger`, `C_p_Auger` (m⁶/s), the rate
  `(C_n·n + C_p·p)·(n·p − n_i²)` in the steady state and in time, differentiable; a transient's
  `JAuger` column per layer. 0 where a layer file does not name them, and a device without any
  has no Auger term at all, so SimSS's inputs solve to the bit as before.
- **Bit-identity on the CPU, tested**: `solve_batch`, `solve_states` and `solve_transient` give
  the same bits in two new processes, on one XLA thread and on XLA's default threads
  (`tests/test_reproducible.py`).

### Changed

- **The TRPL posterior with the SnO2 decays' background taken off**: `validation/trpl_sample.py
  --outcoupling --neutral --background` (chains `trpl_bg_chain_s<seed>.npz`); where its best fit
  is missing it is refitted first from the fit without the background, and
  `benchmarks/apptainer.sh`'s trpl step does so once before its chains (`--fit-only`) and
  uploads the TRPL fits and summaries with the chains.
- **The TRPL fit's bounds widened** where that posterior ran against them or was cut by them, in
  `validation/trpl_joint.py` for every model that has the parameter: the SnO2 interface's SRV to
  1e5 m/s, Spiro's E_v from 4.8 eV, the boost to 1000 (sampled boost × reach to their bounds'
  product, not 1e-5 m), the interface states' level from 4.35 eV (with them SnO2's E_c at most
  4.3 eV). The absorbed shares stay at most 1 (opened, one refit traded them against `k_rad`) and
  SnO2's doping at most 10^25.5 m⁻³ (Boltzmann's statistics; docs/validation.md).
  `trpl_sample.py --neutral` takes SnO2's E_c from 3.9 eV; with `--background` its fit, chains
  and summaries are now named `ec3.9` (`trpl_bg_ec3.9_chain_s<seed>.npz`). The chains save their
  bounds, and `--resume` refuses a chain with others or none.
- `trpl_sample.py`'s refit takes up to 200 evaluations (60 did not converge), refuses a saved fit
  outside the bounds, and its batches are padded to multiples of 8 parameter sets, so that the
  solver compiles for at most 16 batch sizes in the half-steps instead of 128.

- `docs/validation.md`'s TRPL section describes the current model, its bounds and the posterior
  of the full model within them (two chains of 256 walkers, 1000 steps from a converged chain
  within the narrower bounds, steps 750–1000 kept): mobility 39.5 (37–43) cm²/Vs, `k_rad` 1.30
  (1.22–1.42)·10⁻¹⁰ cm³/s, the SnO2 interface's SRV off its bound at 1.1·10⁵ cm/s, the boost
  bounded only from below. The posteriors of the simpler models and the history of the bounds are
  gone.
- The handbook (`docs/`) describes the current state only: dates, "Stage" labels and accounts of
  what was tried before are gone or stated as the reasons for what is there, and the pages are
  shorter (about 170 lines fewer) with the same results. `docs/tutorial.md` no longer calls ions
  bounded by their sites a plan (they are `N_max_anion`, `N_max_cation`).

### Fixed

- `docs/validation.md` gave the TRPL posterior without the SnO2 decays' background about 2200
  independent samples: the autocorrelation time estimated from its chains grows with the window,
  so no such number holds.
- `docs/validation.md` gave the TRPL posterior with the saturable states (in 0.4.0) 4200
  independent samples: the steps kept hold about 2500, and roughly so (five autocorrelation
  times).
- The SnO2 decays' background in `docs/validation.md` and `trpl_common.sno2_data`: 1.19e-4,
  2.42e-4 and 1.73e-3 of the peak over 15–20 µs, which is what is subtracted (the values given
  were 8–20 µs's); the second decay is flat only from about 12 µs, and the count rate alone does
  not explain the third's level. The fits are unaffected.
- `trpl_sample.py` started walkers whose boost was outside its bounds (inside those of boost ×
  reach and reach), at a log-probability of -inf; with the residuals stubbed some stayed into the
  samples (`sample_measured.start(..., allowed=)`).
- `docs/validation.md` said the bounds no longer carry the TRPL posterior without the
  background; they cut five of its 26 parameters.
- `trpl_sample.py --outcoupling` without `--neutral` wrote `trpl_chain.npz` and
  `trpl_sample.json`, so two seeds side by side overwrote each other's chain; again
  `trpl_out_chain_s<seed>.npz` and `trpl_sample_out_s<seed>.json`.

## [0.4.0] – 2026-11-21

Impedance in the frequency domain, the carriers' statistics beyond Boltzmann's (Blakemore's,
Fermi–Dirac's), mobile ions bounded by their sites in time with two flux schemes, adaptive sparse
grids for tables, and ChargeTransport.jl as a second reference. Nothing of 0.3.0's API is removed;
with Boltzmann's statistics and ions without sites every result is the same, except where the
fixes below let a solve converge that failed before.

### Added

- **Ions bounded by their sites in time.** `solve_transient` takes mobile ions with
  `N_max_anion`, `N_max_cation` (it refused them): they flow down their electrochemical
  potential at a constant mobility, the Scharfetter–Gummel flux with the excess chemical
  potential `−ln(1 − n/N_max)` beside the potential's (ChargeTransport.jl's scheme;
  docs/model.md). Without sites every transient is the same to the bit.
- **Sparse grids.** `jaxdd.sparse.refine_sparse(evaluate, ranges, tol)`: a spatially adaptive
  sparse grid (piecewise multilinear hierarchical basis, children where a surplus exceeds
  `tol`, each round in one call) and `interpolate_sparse`. On a perovskite cell's table over
  four axes within 5e-2 with 10 858 points where `jaxdd.axes.refine_axes` took 50 274
  (docs/validation.md).
- **Impedance in the frequency domain.** `jaxdd.solve_impedance(batch, frequencies, voltage)`:
  one complex linear solve per frequency at the steady state, with mobile ions (each region's
  number kept), the bulk traps' occupations at their own rates, a series resistance and a
  shunt (`ImpedanceResult`: `Z`, `Y`, `capacitance`). With `dt=` it is what `solve_transient`
  sees through implicit Euler at that step: against its response to a small sine to 1e-7
  (docs/model.md, docs/validation.md), with interface traps too. A free end is refused.
- **The ions' other dynamics.** `solve_transient(..., ion_flux="modified-drift")`: ions bounded
  by their sites flow with the drift modified by the free sites' share at a constant
  diffusivity, Bessemoulin-Chatard's scheme as ChargeTransport.jl's
  `DiffusionEnhancedModifiedDrift`; the same steady states, other transients. Against
  ChargeTransport.jl's voltage steps to 1e-2 in the current (docs/validation.md).
- **ChargeTransport.jl as a reference** (`validation/chargetransport/psc_ions.jl`,
  `tests/test_chargetransport.py`): its Ex103 perovskite cell with vacancies bounded by their
  sites, in equilibrium, dark and lit steady states and a voltage's step in time; jaxdd agrees to
  the grids' difference (docs/validation.md).
- **The carriers' statistics**: `build_device(..., statistics=)` takes
  Blakemore's (`"blakemore"`) or Fermi–Dirac's `F_{1/2}` (`"fermi-dirac"`, TeSCA's
  approximation) beside Boltzmann's, the default and SIMsalabim's (`jaxdd.statistics`): the fluxes
  follow the electrochemical potential with the excess chemical potential beside the potential,
  the contacts' densities and `sfb` follow the statistics, and the recombination and the traps
  compare with the equilibrium at the point's own quasi-Fermi levels (docs/model.md). Against
  ChargeTransport.jl with degenerate transport layers to 2 % in the densities, 0.5 mV and 1.3e-3
  in the current, and in time (`solve_transient`) after a voltage's step to 4.5e-3 in the
  current. Interface traps and free surfaces compare with each point's own equilibrium, so a
  degenerate layer's recombine nothing at a flat Fermi level. A steady state with `F_{1/2}`
  compiles in a sixth of the time it took (a contact's Newton on its density as a loop, the
  assembly's excess potentials once). On the graded grid the contacts' spacing then starts from
  the contact layer's Debye length at `N_c` (it was 1 pm): a blocking contact's accumulation
  converges to −0.5 V where it stalled beyond −0.2 V. Boltzmann's grid is unchanged.

### Fixed

- **Blocking contacts under bias.** Each voltage of a scan starts in the contacts' branches of
  the last converged solution, not in those its start shows (with `S` = 0 the start could block
  a carrier at both ends and Newton left the solution); `solve_jv` and `solve_state` accept a
  step at the problem's own round-off floor where an accumulation layer puts it above 1e-6
  (docs/solver.md, "A floor above 1e-6").
- **A batch without a pre-bias** no longer fails its whole curve where the first solve, at the
  lowest voltage, fails: only frozen ions make that solve the scan's.
- **The start of a solve with ions bounded by their sites** (`solve_states`, `solve_batch`,
  `solve_transient`'s first step, now one code, `batch._start`) takes a bounded solution that
  converges from Boltzmann's iterate whether or not Boltzmann's converged, else solves again from
  Poisson's with the bounded ions.
- **Many ions.** Where the mobile ions far outnumber the doping Newton cycled from Poisson's
  start (ChargeTransport.jl's Ex103 cell, 1.6e25 m⁻³ of vacancies: no steady state even in
  equilibrium; with 4e24 a cold start below −0.2 V, and on a GPU the start in about one run of
  two). A start that does not converge at once now goes through a share of the ions, 1/64, 1/16,
  1/4 and all of them (`ION_DENSITY_STAGES`); the others skip the stages, and a batch that needs
  none pays what it paid before (docs/solver.md, "Many ions"). Ex103's cell agrees with
  ChargeTransport.jl in equilibrium, dark, lit and in time.

### Changed

- The tests take on a GPU at most a worker per 2 GB of its memory (`tests/conftest.py`).

## [0.3.0] – 2026-11-19

Films and half-stacks without electrodes (free surfaces), in the steady state and in time, each
trap level's own capture coefficients, photon recycling and each step's profiles in time. Nothing
of 0.2.0's API is removed. Results change only where a contact with finite surface recombination
sat at its branches' tie (such states now converge) and where a trap level is nearly full over a
time step (now to its tolerance).

### Added

- **Free surfaces** (jaxdd's; SIMsalabim fixes the potential at both ends). `W_L = free` or
  `W_R = free` ends the device without an electrode: no current and no field beyond it, the
  surface recombining by SRH at that end's `S_n`, `S_p`. One end free (a film on a contact) or
  both (a film on glass, neutral as a whole). `solve_state` gives one steady state with its
  quasi-Fermi level splitting, the implied `V_oc` and the PLQY of direct recombination;
  `batch.solve_states` the same for a batch, free ends beside contacted devices, differentiable
  in `device_tree`'s parameters; both with mobile ions and their profiles (`anion`,
  `cation`), and with the rates in the field (Braun's generation, Langevin's in a
  field-dependent mobility), and in time (`solve_transient`, e.g. a photoluminescence decay).
  A device with a free end discretises Poisson's equation in flux form and counts its mobile
  ions over the control volumes, so that it keeps its charge exactly ([docs/model.md](docs/model.md#free-surfaces-jaxdds-w_l-or-w_r--free)).
- **Profiles in time.** `solve_transient(..., profiles=True)` returns each step's potential and
  densities on every point (`TransientResult.profiles`), the core of ZimT's `varFile`, for band
  diagrams through a transient. Without it a transient is the same to the bit.
- **Photon recycling in time** (jaxdd's; SIMsalabim counts direct recombination as lost).
  `jaxdd.recycling.slab_kernel` gives, for an absorbing slab between two media, the share of
  each point's emitted photons absorbed in each control volume and the shares leaving at
  either face (Fresnel, total reflection beyond the escape cones, van Roosbroeck–Shockley's
  spectrum from an absorption edge, e.g. `urbach_alpha`); `device_kernel` the matrix on a
  device's grid. `solve_transient(..., recycle=K)` adds the reabsorbed photons to each step's
  generation, from the state before the step. Without it a transient is the same to the bit
  ([docs/model.md](docs/model.md#photon-recycling-jaxdds-in-time)).
- **Each trap level's own capture coefficients** (jaxdd's). A trap file whose header reads
  `E Ntrap C_n C_p` gives each level its own; SIMsalabim's levels share their layer's, so a
  shallow electron trap (`C_p` = 0) could not sit beside a deep recombination level. Without the
  columns a device is the same to the bit. In the steady state, the batch and in time
  ([docs/model.md](docs/model.md#bulk-traps-init_trapping-calc_trap_filling_charge)).

### Fixed

- **A contact's branch at a tie.** With finite surface recombination a contact's branch
  (extraction or injection) was decided by the sign of a difference that is round-off where
  the two coincide, at equilibrium: it flipped at every check, and Newton never converged (a
  blocking contact, `S` = 0, not even in the dark at 0 V). Within round-off (1e-13) the branch held
  now stays (`solve_jv`, `solve_state`, the batch).
- **Traps nearly full, in time.** Over a time step a level's empty share was `1 − f̄`, which
  loses every digit of a level nearly full: its capture `n·(1 − f̄) − n_t0·f̄` became round-off
  times `n`, and a step's Newton (the transient's first, a steady state, too) could stall
  short of its tolerance, e.g. at a heavily doped transport layer's interface traps
  (1e25 m⁻³). The empty share is now its own, as the steady state has it, bulk and interface.

## [0.2.0] – 2026-11-15

Tables with refined axes, ions bounded by their sites, the current in time as the equations
balance it, and the QFLS below Newton's floor. Nothing of 0.1.0's API is removed; transients
with the integral current change by its grid error (below).

### Added

- **Tables with refined axes** (`jaxdd.axes`). `refine_axes` chooses the points of a
  tensor-product table's axes by the multilinear interpolation's error, estimated in each cell
  from the table's own second differences, and solves only the table's points; `tabulate`,
  `interpolate` and `in_chunks` build and read such tables. On a perovskite cell's table over
  four axes it meets a tolerance of 5e-2 in `η` with 50 274 points where evenly spaced axes need
  83 521; where a feature moves across the axes with the voltage it saves no more than that
  ([docs/validation.md](docs/validation.md#a-table-with-refined-axes),
  [docs/tutorial.md](docs/tutorial.md#a-table-over-parameters)).
- **Ions bounded by their sites** (jaxdd's, off by default). A layer's `N_max_anion` and
  `N_max_cation` (m⁻³) bound each mobile ion species by its density of lattice sites, the
  occupancy of a site in place of Boltzmann's unbounded density (Bikerman's modified
  Poisson–Boltzmann), in the free steady state and so in the frozen profile; differentiable in
  them. Without them the curves are Boltzmann's to the bit. Transients with bounded mobile ions
  are refused ([docs/model.md](docs/model.md#ions-bounded-by-their-sites-jaxdds-off-by-default),
  [docs/differences.md](docs/differences.md) §14).

### Changed

- **The current in time.** With the integral form of the current (`currDiffInt = 2`, ZimT's
  default) `solve_transient` sums each density's change over its point's control volume, where
  0.1.0 summed as ZimT 5.36 does (over the interval after each point, the left contact's
  change among them). ZimT's sums converge at first order in the grid: on ZimT's cases at 400
  points the current was 2e-3 to 3e-2 of its scale off, on either grid; it is now the current
  the equations balance, the differential form's to 5e-11, 4e-5 to 9e-4 off at 400 points
  (the grid's own error). Transients with `currDiffInt = 2` change by that much, the open
  circuit's and a series resistance's voltages with them; the steady state and
  `currDiffInt = 1` do not. ZimT's sums with the new `solve_transient(..., zimt_current=True)`
  ([docs/differences.md](docs/differences.md) §13).

### Fixed

- **The QFLS in the dark and in transport layers.** A density below Newton's floor of
  convergence (the minority carriers in the dark, in a transport layer) was left wherever
  Newton stopped, and the QFLS, which takes its logarithm, was up to 5e-3 V off in the dark
  after the light. Such densities are now stepped in the density instead of its logarithm and
  converge with the rest at no more Newton steps; the QFLS is ZimT's to 3.5e-6 V in the dark
  after the light and 5e-11 V under light. The currents do not change; steady-state curves
  within the settled-current stop (docs/solver.md, "Densities below the floor").

## [0.1.0] – 2026-11-15

The first release: SimSS 5.36's steady state and ZimT 5.36's transients, batched over thousands
of devices on CPUs and NVIDIA GPUs, differentiable in the input's parameters.

### The steady state (SimSS 5.36)

- SIMsalabim's input files, from a directory (`read_setup`) or from texts
  (`setup_from_texts`); `check_supported` refuses by name whatever jaxdd does not solve.
- SimSS's physics with all of its modules: any number of layers; band offsets and thermionic
  interfaces; bulk and interface traps, neutral or charged, one level or several from a trap
  file; direct, Langevin and SRH recombination; field-dependent mobilities; contacts anywhere in
  the gap, finite surface recombination, either electrode the cathode; series and shunt
  resistance; generation from a file, uniform, or by the transfer-matrix method, with Braun's
  field-dependent dissociation; mobile ions free at every voltage, frozen after a pre-bias, or
  held from the start; SimSS's voltages (`simss_voltages`).
- `solve_jv` for one device; `prepare` and `solve_batch` for a batch.
- Against SimSS 5.36 on SimSS's grid, to 1e-6 of the current scale with SimSS's approximation of
  the Bernoulli function (`bernoulli_name="simss"`). Where jaxdd's answer differs on purpose
  (SimSS stopping early, its Bernoulli series, an unconverged pre-bias, …) it takes the correct
  one and a switch reproduces SimSS's: [docs/differences.md](docs/differences.md).

### Transients (ZimT 5.36)

- `solve_transient` through ZimT's time steps (`read_tvg`): electrons, holes, traps and mobile
  ions in time by implicit Euler, the voltage given, at the open circuit or behind a series
  resistance; ZimT's automatic stop (`Track`) and `failureMode`; every column of its `tJFile`
  (`tj_columns`). Against ZimT 5.36 to 1e-9 of the current's scale on the committed cases.

### The grid

- jaxdd's own grid by default, graded towards every layer's ends: at SimSS's 400 points it meets
  the validation criteria on 99.6 % of 4096 hard devices, where SimSS's grid meets them on
  27 %. SIMsalabim's grid is `build_device(setup, grid="simss")`, for comparisons with SimSS
  point by point ([docs/model.md](docs/model.md#the-grid), [docs/validation.md](docs/validation.md)).

### Speed

- A batch is one compiled program: Newton steps of every device at once, a second pass for the
  devices a first one leaves, the block sweep in one Pallas kernel (Triton or Mosaic GPU) on
  NVIDIA GPUs, several GPUs of one process sharing a batch.
- About 2800 J-V curves per second on one A100, 730 on a 16-core desktop CPU: 60× and 16× SimSS
  on all cores of that CPU ([docs/hardware.md](docs/hardware.md)).

### Derivatives and fits

- The curves and the transients are differentiable, by implicit differentiation of the
  converged solution: the steady state in forward and reverse mode, the transients in forward
  mode. `device_parameters` and `device_tree` build a batch in JAX from the input's parameters
  (thicknesses, mobilities, energies, densities, …), so that gradients reach them.
- `least_squares_many`: least squares from many starts at once, their evaluations one batch
  (needs SciPy: the `fit` extra).

### The package

- `import jaxdd` gives the API above at the top level, and `jaxdd.__version__`. Importing it
  switches JAX to 64-bit floats.
- Python 3.11 to 3.13; JAX 0.4.31 or newer with NumPy 1.26 or newer, both ends tested in CI.
  Extras: `cuda12` (the CUDA jaxlib), `fit` (SciPy), `dev` (tests, lint), `bench` (the figure).

### Known limits

- One grid size `NP` per batch, the grid set from the layers' thicknesses before the solve.
- Transients: the quasi-Fermi level splitting where a carrier lies below Newton's floor of
  convergence is up to 5e-3 V off ZimT's in the dark and up to 3 V in an ionic region's
  depletion zones; ZimT's `varFile` is not written. A transient is not split across several GPUs.
- AMD GPUs: prepared for the MI50 (gfx906, JAX 0.4.31 in a ROCm image), not yet measured.

[Unreleased]: https://github.com/trn84/jaxdd/compare/v0.9.0...HEAD
[0.9.0]: https://github.com/trn84/jaxdd/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/trn84/jaxdd/compare/v0.7.3...v0.8.0
[0.7.3]: https://github.com/trn84/jaxdd/compare/v0.7.2...v0.7.3
[0.7.2]: https://github.com/trn84/jaxdd/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/trn84/jaxdd/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/trn84/jaxdd/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/trn84/jaxdd/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/trn84/jaxdd/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/trn84/jaxdd/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/trn84/jaxdd/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/trn84/jaxdd/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/trn84/jaxdd/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/trn84/jaxdd/releases/tag/v0.1.0
