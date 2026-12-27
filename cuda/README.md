# J-V curves in one CUDA kernel (prototype)

`curve.cu` solves whole J-V curves on an NVIDIA GPU, outside JAX: Poisson's start, the pre-bias,
every voltage. It answers one question: how many curves per second a card can do. jaxdd does not
use it, and the JAX solver is its reference.

```bash
python cuda/bench.py                  # 98304 curves of 2048 devices, and the comparison with JAX
python cuda/bench.py 49152 1024 --hard   # the devices of validation/hard.py
python cuda/bench.py 4096 --double    # FP64 throughout, for comparison
```

It needs no compiler and no wheel: NVRTC, which `jax[cuda12]` installs, compiles the kernel at run
time (about 0.5 s), and `kernel.py` launches it through the driver's library by ctypes.

## Results

RTX 4070 Ti SUPER, 400 points, 61 voltages, FP32 with an FP64 state:

| Devices | Kernel, curves/s | JAX solver at batch 1024, curves/s | Error of the current: median, most |
|---|---|---|---|
| `validation/bench.py` | 44 000 | 830 | 2e-8, 6e-6 |
| those of them without ions | 60 000 | | 2e-8, 5e-7 |
| `validation/hard.py` | 17 000 | 440 | 1e-8, 4e-4 |

The JAX solver reaches about 1020 on the first set at batch 8192. The error is against its strict
solution, over the current's scale (`J_scale + |J|`). Every voltage converges. Of 1024 hard
devices, 23 are solved again in FP64 and 9 have a voltage with an error above 1e-4, those looked
at all above 1 V. In FP64 throughout the errors are at most 4e-7 on both sets, at 1700 and 900
curves/s.

The rates are the kernels' and their launches'. With the compilation and the copies to and from
the card it is 27 000 curves/s for 98 304 curves. Building the devices in Python (4 to 9 ms each)
is in neither, and is far slower than solving them.

The card's memory is the limit: a grid point takes about 200 bytes per Newton step, some 500 GB/s
of the card's 672. **Not measured:** an A100 has three times that bandwidth (2 TB/s), which would
give about 130 000 curves/s if it is the limit there too.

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

## What it does not do

Refused with an error: other statistics than Boltzmann's, interface traps, charged traps and trap
levels, finite surface recombination, free surfaces, field-dependent mobility and generation,
Auger, ions bounded by their sites, several ion regions, ions up to a contact, anions and cations
that differ. Not there at all: transients, derivatives, several GPUs, the fallback stages of the
start, and the external voltage with a series resistance (`external_voltages` gives it from the
currents).
