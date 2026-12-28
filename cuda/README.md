# J-V curves, transients and impedances in CUDA kernels (prototype)

`curve.cu` solves whole J-V curves on an NVIDIA GPU, outside JAX: Poisson's start, the pre-bias,
every voltage. `transient.cu` takes devices through the steps of a transient, or along a J-V curve
with charged traps and a series resistance; mobile ions move with the time or stay at a pre-bias.
`impedance.cu` takes the steady states `transient.cu` finds to their response at each frequency.
jaxdd does not use them, and the JAX solver is their reference; when to use which is in
[docs/hardware.md](../docs/hardware.md#the-cuda-kernel-and-when-the-jax-solver-is-the-better-choice).

```bash
python cuda/bench.py                  # 98304 curves of 2048 devices, and the comparison with JAX
python cuda/bench.py 49152 1024 --hard   # the devices of validation/hard.py
python cuda/bench.py 4096 --double    # FP64 throughout, for comparison
python cuda/bench.py 393216 --lanes 384 --regs 168 --iters 32   # the settings for an A100
python cuda/bench_transients.py       # three ZimT transients and a J-V curve, 16384 each
python cuda/bench_transients.py 8192 16 --derivatives   # with the derivatives in 16 parameters
python cuda/bench_transients.py 4096 32 --impedance     # impedances at 21 frequencies
```

It needs no compiler and no wheel: NVRTC, which `jax[cuda12]` installs, compiles the kernel at run
time (about 0.5 s), and `kernel.py` launches it through the driver's library by ctypes.

## Results

400 points, 61 voltages, FP32 with an FP64 state. The A100s are of the type SXM4, with the settings
above (FP64: `--double --lanes 512 --iters 8`):

| Devices | A100 80 GB, curves/s | A100 40 GB | RTX 4070 Ti SUPER | Error of the current: median, most |
|---|---|---|---|---|
| `validation/bench.py` | 98 000 | 83 000 | 44 000 | 2e-8, 6e-6 |
| the same on two cards | 196 000 | | | |
| those of them without ions | 117 000 | 111 000 | 60 000 | 2e-8, 5e-7 |
| `validation/hard.py` | 65 000 | 59 000 | 17 000 | 1e-8, 4e-4 |
| `validation/bench.py`, FP64 throughout | | 29 000 | 1700 | 8e-9, 1e-7 |
| the JAX solver, `validation/bench.py` | 3300 | 2800 | 1020 | |
| the JAX solver, `validation/hard.py`, batch 1024 | 880 | 810 | 440 | |

The JAX solver's rates on the first set are at a large batch (16384 on the A100, 8192 on the RTX);
at batch 1024 they are 1770, 1650 and 830. The error is against its strict solution, over the current's
scale (`J_scale + |J|`). Every voltage converges. Of 1024 hard devices, 23 are solved again in FP64
and 9 have a voltage with an error above 1e-4, those looked at all above 1 V. In FP64 throughout
the hard devices' errors are at most 4e-7, at 900 curves/s on the RTX.

The rates are the kernels' and their launches'. With the compilation and the copies to and from
the card it is 82 000 curves/s on the 80 GB card (393 216 curves), 143 000 on two of them, and 27 000
on the RTX (98 304). Building
the devices in Python (4 to 9 ms each) is in neither, and is far slower than solving them.

What limits the rate differs. A grid point takes about 200 bytes per Newton step. On the RTX that
is some 500 GB/s of the card's 672, and its memory is the limit. On the A100 it is about half of
its 1.55 TB/s, and the threads that fit into the registers are the limit: 256 per streaming
multiprocessor as compiled, 384 with at most 168 registers each (`--regs`), which is 9 % faster.
Still more threads with fewer registers are slower there, and on the RTX no such limit helps.

## Why it is fast

- **No lockstep.** A thread solves one device and takes the next from a queue. All do a Newton step
  per pass, each at its own voltage and iteration, so none waits for the batch's slowest device.
- **FP32 without its cancellations**, on a card whose FP64 runs at 1/64 of the rate:
  - The state is the potential and the quasi-Fermi logarithms in FP64. A flux is
    `c·B(−x)·n₀·expm1(Δf)`, only `Δf` a difference of FP64 numbers.
  - The elimination carries `I − P` instead of `P` (`x[i−1] = P·x[i] + s`), the conductance to the
    contact, which FP32 loses as a difference from 1 at high injection. With `P`, 7 % of the
    voltages do not converge.
  - Each interval's flux is formed once for both of its points. Rounded for each point's row
    anew, it is not conserved, and the current's median error is ten times as large.
- **Less memory traffic.** The ions' border is eliminated in the same two sweeps; the elimination
  is kept at 21 bits per number; the material is read once per layer, not per point.
- **1.7 Newton steps per voltage** instead of 2.8: the start is extrapolated quadratically from the
  last three voltages, and a first step below 1e-3 is the last (its error is about its square).
- **The current from the linearised flux** over one interval, equal to the integral form (to 2e-8 on
  the first set).

## What FP32 may miss

The current is the same everywhere in a device. The kernel compares it at three intervals; a
device where it differs by more than 1e-5 of its scale, or that takes more than 8 steps at a
voltage, is solved again in FP64. This does not catch every error (the 9 devices above).

## Transients, and J-V curves with charged traps

`transient.py` solves `jaxdd.solve_transient`'s steps: at a given voltage, with a series resistance
and a shunt, and at the open circuit; any number of trap levels in the bulk and at the interfaces,
neutral or charged, whose occupation follows in time; contacts with a finite surface recombination,
for extraction alone or in both directions; Blakemore's and Fermi and Dirac's statistics; Auger
recombination, field-dependent mobilities, Langevin's rate in the field, Braun's dissociation; mobile
anions, cations or both, alike or not, in one region or several, also up to a contact, bounded by
their sites or not. 400 points, on the RTX 4070 Ti SUPER:

| Input, 256 variants | Steps | Kernel, devices/s | JAX solver, batch 256 | Error at most |
|---|---|---|---|---|
| `zimt_tpv_light`, a photovoltage | 151 | 21 500 | 159 | 6e-7 V |
| `zimt_trapfiles_photo_light`, 3 charged levels, 2 at each interface, a photocurrent | 241 | 12 300 | 77 | 3e-5 of 250 A/m² |
| `zimt_ions_fast_light`, anions and cations, a photocurrent | 241 | 4500 | 5 (batch 32) | 6e-5 of 260 A/m² |
| the devices with charged levels, their J-V curve, series resistance | 29 | 56 500 | 329 | 8e-5 of 510 A/m² |

On an A100 80 GB, 32 variants (`bench_transients.py 65536 32`), with the settings the kernel takes by
itself, and with the fastest ones found (8 variants):

| Input | One A100 | Two | Fastest settings, one | FP64 throughout, one |
|---|---|---|---|---|
| `zimt_tpv_light` | 30 700 | 61 000 | 40 400 (`lanes=256, regs=200, iters=32`) | 17 800 |
| `zimt_trapfiles_photo_light` | 15 300 | 30 900 | 19 700 (`lanes=512, iters=32`) | 6500 |
| `zimt_ions_fast_light` | 5700 | 11 400 | 7200 (`lanes=256, iters=32`) | 2400 |
| the J-V curve | 90 400 | 180 000 | 112 000 (`lanes=512, iters=32`) | 38 100 |

`iters=32` makes each launch four times as long as `iters=8`, which a card that also draws a desktop
shows. FP64 costs 55 to 67 % of the rate there, on the RTX some 85 %.

The interfaces' levels cost nothing that one could measure. The error is against jaxdd with the current taken
from the fluxes (`currDiffInt = 1`), which is what the kernel does. The integral form differs from
that by the grid's error. All devices converge in FP32.

- The right contact carries the whole voltage. The current of the last interval gives the internal
  voltage before the way back, so the open circuit needs no border and no second right-hand side.
- Poisson's equation over a step, and the carriers' time terms, are those of the changes. With
  differences of whole densities the displacement current at 1 ns would be off by 0.1 A/m².
- A trap's occupation is kept as the smaller of the full and the empty share, and a short step adds
  its change to it.
- The start of a step is extrapolated in time from the last three, unless light or voltage jump.
- Steps at t = 0 are steady states, as many as wanted: a J-V curve at external voltages, its starts
  extrapolated in the voltage. In light the first one starts from the open circuit; from the
  steady state with neutral traps at the voltage itself, 1 in 200 curves with dense charged traps
  fails.
- A start that takes more than 30 Newton steps, besides those that its voltage needs at 5 V_T each, or
  loses its numbers begins anew with a pseudo time.
  Of 2048 devices drawn far apart (mobilities over four decades, transport layers over five, ions
  and traps over four) none fails, in FP32; without it 1 in 6 did.
- What neutral traps take is in the Newton step of the voltage. Taken from the last iterate, 1 in 12
  of those devices does not converge at the open circuit.
- An ion's row is the sum of the rows from its region's start, in FP64: what all points up to there
  have gained is the flux beyond, and the last row holds the number. `program(..., frozen=...)`
  marks steps that hold the ions where they are (`fixIons`), after one at the pre-bias.
- Ions bounded by their sites (`N_max_anion`, `N_max_cation`) have their quasi-Fermi logarithm as the
  unknown, as the carriers of another statistics do, and either flux of `solve_transient`
  (`ion_flux`). Transients and J-V curves are as close to the JAX solver's as without sites, the
  impedance to 4e-7. With `ion_flux="modified-drift"` and less than half as many free sites as ions
  some steps have no solution: the old densities, scaled to keep the ions' number, leave no room. With
  the electrochemical flux none fails, even with one site in fifty free.
- Devices with a second generation profile (`genProfile2`) take each step's factor of it from
  `program(..., G2=...)`, as `TVG.G2_frac`: a pulse of another light on a bias light, with derivatives,
  in steady states too.
- `solve(..., recycle=K)` is photon recycling as `solve_transient` has it: `K` for all devices or one
  matrix each (`jaxdd.recycling.device_kernel`), its product with the emission of the state before the
  step taken once a step. In a film where it makes the light last 1.4 times as long the emission is
  within 1e-7 of the JAX solver's, its derivatives within 2e-6. It costs: 2600 decays/s with 6
  derivatives instead of 10 300. Where the photons fall on layers with hardly a minority, a step is
  done only when those densities are at their place too.
- `solve(..., final=True)` also gives each device's state after its last step, with its derivatives, in
  `info["final"]`. A call with that array as `initial` goes on from it, its steps made by
  `program(..., after=True)` with the times since that state: a long programme in pieces, or many
  programmes from one state. `state_of` makes such an array of a `jaxdd.TransientState`, without
  derivatives. In FP64 a transient cut in two has the same currents as the whole one, in FP32 the same to
  5e-5 of 250 A/m² and derivatives as close to FP64's as the whole one's.
- A free end (`W_L` or `W_R` = `free`) has no contact: its last point's volume reaches to the surface,
  and that point recombines there by the surface's velocities. All devices of a call have the same
  ends free. No current flows, at any voltage, and there is no admittance. With both ends free nothing
  fixes the potential, and the balance of one point follows from all others': that row holds the last
  point's potential instead. With one free end the sum of all balances, no current through the contact,
  stands for the majority's beside it: a contact that hardly recombines would be lost in FP32. The start
  is neutral at every point, its Fermi levels split as far as the device needs to recombine what the
  light generates; from a dark start 1 in 4 stacks with both ends free fails.
- Of 2560 such stacks drawn far apart (mobilities over four decades, surface velocities over six, trap
  densities and doping over three, with ions or without, of all three statistics; both ends free, or one
  beside a contact with infinite or finite velocities) one fails, in time, where the contact's velocities
  hold for extraction alone (below); the JAX solver fails there for 1 in 3.
- `solve(..., emission=True)` gives, at every step, the direct recombination over the whole device,
  the integral of `k n p` that a photoluminescence transient follows, and the voltage it implies; for
  devices with contacts too. With free ends the implied voltages agree with the JAX solver's to 4e-6 V
  and the decays to 2e-4 of themselves (1e-7 at the median).
- An interface's levels couple its two points: the rows of these two points alone have full blocks.
  Of 512 devices with 1e12 to 1e17 such traps per m² of any kind none fails.
- A finite surface recombination is a factor on the contact's flux, `S/(g·B + S)`: no new unknown, and
  no difference of nearly equal currents. The JAX solver loses 5e-3 A/m² there in FP64, at a contact
  that blocks (`S` = 3e-4 m/s, 2e24 electrons per m³ in front of it).
- With `S` for extraction alone (the default) which way a contact acts is chosen near the solution, as
  in the JAX solver. At the kink between the two a step can be without a solution that agrees with its
  choice: where both give the same current to 1e-4 of its scale, either is taken. Where the choices go
  in circles all combinations of the contacts are tried. Of 512 photovoltages with four such velocities
  drawn between 1e-4 and 1e5 m/s none fails (the JAX solver does not converge for 1 in 5). Of 512 J-V
  curves up to 1.2 V 32 end at a voltage from 0.95 V on where no combination agrees with its solution.
- With another statistics the unknowns are the quasi-Fermi logarithms themselves, and the density
  follows from them, `N_c F(eta)`: no inverse function, the same number of Newton steps, and curves at
  93 % of the rate (transients 82 to 90 %). For layers with 1e24 dopants and 8e23 states per m³ a J-V
  curve is within 3e-5 of 250 A/m² of the JAX solver's, where Boltzmann's statistics is off by 2.4.
  At a contact with a finite surface recombination the contact's density takes a few scalar Newton steps.
- Braun's probability, an integral over the pairs' distances, is a table in the logarithm of its rates
  for each layer, made with the arrays (error below 1e-6). SIMsalabim's coarser integration
  (`braun="simss"`) is refused.
- Where the current still differs by more than 1e-6 of its scale along the device, a converged step takes
  another Newton step: at reverse bias at the end of a voltage ramp FP32 leaves an error of up to 1e-3
  of the current otherwise. It is needed so rarely that it costs nothing.
- A device is solved again in FP64 where a step does not converge or the current differs by more
  than 1e-4 of its scale along the device.

### Impedance

`transient.py`'s `impedance` gives what `jaxdd.solve_impedance` does, for devices with everything
above: `Y = dJ/dV` and `Z` at any voltages and frequencies, or what steps of `dt` in time would show.
The steady states come from `transient.cu`, the response from `impedance.cu`. At 0 and 0.8 V, 21
frequencies from 0.01 Hz to 100 MHz, on the RTX 4070 Ti SUPER (`bench_transients.py 4096 32
--impedance`):

| Input | Spectra/s, with the steady states | without | JAX solver, batch 32 | Error of Y: median, most |
|---|---|---|---|---|
| `zimt_tpv_light` | 35 000 | 45 000 | 485 | 4e-8, 3e-7 |
| `zimt_trapfiles_photo_light`, charged levels, also at the interfaces | 29 000 | 37 000 | 348 | 7e-8, 2e-7 |
| `zimt_ions_fast_light`, anions and cations | 8600 | 11 000 | 380 | 4e-8, 4e-7 |

On an A100 80 GB it is 217 000, 176 000 and 38 000 spectra/s with the steady states, for the sweep is in
FP64.

- The voltage drives the right contact alone and no row between has a right-hand side. The current at
  the last interval is known once the elimination reaches it: one complex sweep per frequency, no
  way back, nothing kept per point.
- The sweep is in FP64, at 1/64 of the card's FP32 rate and still about as fast as the steady states.
  In FP32 (`fine=False`) it is some 20 times faster, but the real part, a small conductance between
  large ones, is off by up to 3 %. The steady states themselves may be in FP32.
- At a contact that blocks, where the real part is 1e-5 S/m² and below, it differs from the JAX
  solver's by up to 4e-8 S/m². There the kernel's grows with the frequency's square, as it has to,
  and the JAX solver's does not.
- In a dense layer without depletion (1e24 per m³) the real parts differ by up to 3e-4 of their value.
  The JAX solver's own moves by 3e-5 there when its state changes by round-off.
- There are no derivatives of the impedance in the parameters.

### Derivatives

`compact(batch, tangents)` takes the derivatives of the batch in any number of parameters (`jax.jvp`
of what makes the batch) and `solve` then gives `dV` and `dJ`, the derivatives of every step's
voltage and current. In the 16 parameters of `bench_transients.py` (rates, mobilities, permittivity,
bands, traps, work functions, thickness, light, series resistance):

| Input | Kernel, devices/s | Error of a curve over its largest value: median | at most |
|---|---|---|---|
| `zimt_tpv_light` | 2500 | 4e-6 | 2e-2 (the thickness) |
| `zimt_trapfiles_photo_light` | 1300 | 6e-6 | 6e-2 (`N_c`, 6e-3 of 250 A/m²) |
| its J-V curve | 13 000 | 7e-6 | 8e-4 (the traps' depth) |

With mobile ions 440 transients/s take the derivatives in 20 parameters, theirs too
(`zimt_ions_fast_light`: 4e-6 at the median, 2e-3 at most).
In FP64 throughout no error of the two transients is above 2e-3. The JAX solver with `jax.jvp` makes
10, 5 and 30 devices/s at the reference's batch of 16, and gains by larger ones. With 9 trap levels,
200 points and 13 parameters it levels off at 46/s for a photovoltage of 137 steps, where the kernel
makes 3200/s, and at 158 J-V curves/s, where the kernel makes 24 000/s.

An A100 80 GB gains little here: with `lanes=192` it makes 3400, 1440 and 14 200 devices/s, 710 with
mobile ions (2700, 1100, 12 200 and 450 with the benchmark's variants and the kernel's own setting,
twice that on two cards). In FP64 throughout it still makes 1490, 560 and 6560, where the RTX falls much
further.

- The Newton matrix is the residual's derivative in the state. The derivative in a parameter is the
  solution for one more right-hand side, which goes along in the two sweeps of a step's last
  Newton step. From step to step the derivatives of the state and of every trap's occupation are
  carried on.
- In FP32 what is solved for is their change over the step, and their differences between
  neighbouring points are kept beside them. Without the first the error is 1e-2 at the median,
  without the second up to 0.2 of the signal in weak light.
- Where a dense layer (1e24 per m³) lies at a contact without depletion, what FP32 leaves of the first
  derivatives decays with the layer's dielectric relaxation: 0.8 of 250 A/m² in the first picoseconds,
  2e-4 after 0.3 ns. `real="double"` has none of it.
- The threads of a warp wait for each other before such a step. It costs about eight others, and
  128 threads per multiprocessor (192 for J-V curves) are the fastest: more spill beyond the L1
  cache.
- `compact` differentiates in NumPy: with 13 parameters it takes 2 ms per device, many times the
  kernel's time. The rates here are without it. For many devices of one structure, `layout` finds
  once what they share, `in_jax` gives the kernel's numbers of a batch inside a compiled and
  differentiated JAX function, and `from_jax` packs them: a few percent of the kernel's time.
- `solve(..., count=...)` takes devices with different numbers of steps in one call. The longest
  should come first: they would otherwise run on alone at the end.
- One layer's thickness moves the grid's intervals, each by its own share: they count in the
  conductances, the volumes, Poisson's equation and the place at which the current's average takes a
  point. The temperature moves `V_T` and with it every potential. In FP64 both agree with `jax.jvp` to
  1e-6, in FP32 to 4e-4 of a photocurrent for a thickness and to 1e-5 A/m² per kelvin (1e-2 of a
  photovoltage for a thickness).
- What moves the contacts' densities loses more in FP32 under a forward voltage: at 0.6 V and 240 A/m²
  the current's derivative in the temperature is off by 8e-3 of 0.2 A/m² per kelvin, that in `N_c` by
  2e-2 of 0.6 A/m². `real="double"` has both to 1e-6 of the current.
- For ions bounded by their sites, with the electrochemical flux in time, `jax.jvp` through the JAX
  solver differs by up to 1e-3 from the kernel's derivatives; finite differences of the JAX solver
  agree with the kernel's.
- The emission's derivatives are within 2e-5 of `jax.jvp`'s in FP32 (2e-3 for the thickness beside one
  free end), relative to the emission, and hold until it has fallen to about 1e-8 of its start: the
  changes of the densities over a step are then smaller than what FP32 resolves of them.
  `real="double"` has them to the end.
- Not possible are derivatives in the light of single steps or in their voltages.

## Several GPUs

`Cards()` (`kernel.py`) in place of `Gpu()` is all GPUs of the machine as one, for `solve` of both
modules and `impedance`: each card gets devices in proportion to its streaming multiprocessors, those of
any stretch spread over all cards, and a thread that solves them there, those left for FP64 too. The
benchmarks take `--cards`. A kernel is compiled once for all. On two A100s the results are the same bit
by bit as on one, and the rate is twice that of one in the kernel, 1.75 times with the copies to and
from the cards.

## What it does not do

`curve.cu`, the faster one for J-V curves with alike anions and cations, has no other statistics than
Boltzmann's, ions bounded by their sites, charged traps, trap levels, interface traps, finite surface
recombination, free ends, rates in the field, Auger recombination, several ion regions, ions up to a
contact, series resistance (`external_voltages` gives its curves' from the currents) or derivatives:
`transient.cu` has.
