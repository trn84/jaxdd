# J-V curves and transients in one CUDA kernel (prototype)

`curve.cu` solves whole J-V curves on an NVIDIA GPU, outside JAX: Poisson's start, the pre-bias,
every voltage. `transient.cu` takes devices without mobile ions through the steps of a transient.
They answer one question: how many devices per second a card can do. jaxdd does not use them, and
the JAX solver is their reference.

```bash
python cuda/bench.py                  # 98304 curves of 2048 devices, and the comparison with JAX
python cuda/bench.py 49152 1024 --hard   # the devices of validation/hard.py
python cuda/bench.py 4096 --double    # FP64 throughout, for comparison
python cuda/bench.py 393216 --lanes 384 --regs 168 --iters 32   # the settings for an A100
python cuda/bench_transients.py       # 16384 transients each of two ZimT inputs
```

It needs no compiler and no wheel: NVRTC, which `jax[cuda12]` installs, compiles the kernel at run
time (about 0.5 s), and `kernel.py` launches it through the driver's library by ctypes.

## Results

400 points, 61 voltages, FP32 with an FP64 state. The A100 is the 40 GB version (SXM4), with the
settings above (FP64: `--double --lanes 512 --iters 8`):

| Devices | A100, curves/s | RTX 4070 Ti SUPER, curves/s | Error of the current: median, most |
|---|---|---|---|
| `validation/bench.py` | 83 000 | 44 000 | 2e-8, 6e-6 |
| those of them without ions | 111 000 | 60 000 | 2e-8, 5e-7 |
| `validation/hard.py` | 59 000 | 17 000 | 1e-8, 4e-4 |
| `validation/bench.py`, FP64 throughout | 29 000 | 1700 | 8e-9, 1e-7 |
| the JAX solver, `validation/bench.py` | 2800 | 1020 | |
| the JAX solver, `validation/hard.py`, batch 1024 | 810 | 440 | |

The JAX solver's rates on the first set are at a large batch (16384 on the A100, 8192 on the RTX);
at batch 1024 they are 1650 and 830. The error is against its strict solution, over the current's
scale (`J_scale + |J|`). Every voltage converges. Of 1024 hard devices, 23 are solved again in FP64
and 9 have a voltage with an error above 1e-4, those looked at all above 1 V. In FP64 throughout
the hard devices' errors are at most 4e-7, at 900 curves/s on the RTX.

The rates are the kernels' and their launches'. With the compilation and the copies to and from
the card it is 61 000 curves/s on the A100 (393 216 curves) and 27 000 on the RTX (98 304). Building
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

## Transients

`transient.py` solves `jaxdd.solve_transient`'s steps for devices without mobile ions: at a given
voltage, with a series resistance and a shunt, and at the open circuit; any number of trap levels
in the bulk, neutral or charged, whose occupation follows in time. 400 points, on the RTX 4070 Ti
SUPER:

| Input, 256 variants | Steps | Kernel, transients/s | JAX solver, batch 256 | Error at most |
|---|---|---|---|---|
| `zimt_tpv_light`, a photovoltage | 151 | 19 400 | 159 | 6e-7 V |
| `zimt_trapfiles_photo_light`, 3 charged levels, a photocurrent | 241 | 11 500 | 77 | 3e-5 of 250 A/m² |

The second input is without its interface traps. The error is against jaxdd with the current taken
from the fluxes (`currDiffInt = 1`), which is what the kernel does. The integral form differs from
that by the grid's error. All devices converge in FP32.

- The right contact carries the whole voltage. The current of the last interval gives the internal
  voltage before the way back, so the open circuit needs no border and no second right-hand side.
- Poisson's equation over a step, and the carriers' time terms, are those of the changes. With
  differences of whole densities the displacement current at 1 ns would be off by 0.1 A/m².
- A trap's occupation is kept as the smaller of the full and the empty share, and a short step adds
  its change to it.
- The start of a step is extrapolated in time from the last three, unless light or voltage jump.
- A device is solved again in FP64 where a step does not converge or the current differs by more
  than 1e-4 of its scale along the device.

## What it does not do

Refused with an error by `curve.cu`: other statistics than Boltzmann's, interface traps, charged traps and trap
levels, finite surface recombination, free surfaces, field-dependent mobility and generation,
Auger, ions bounded by their sites, several ion regions, ions up to a contact, anions and cations
that differ. It has no external voltage with a series resistance either (`external_voltages` gives
it from the currents). `transient.cu` has the trap levels and the resistance, but no mobile ions at
all, and refuses the rest of the list. Neither has derivatives, several GPUs or the start's
fallback stages.
