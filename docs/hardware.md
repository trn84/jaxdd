# Running on CPUs and GPUs

The same code runs on a CPU, an NVIDIA GPU and (with an older JAX) an AMD MI50. Numbers are J-V
curves of 61 voltages per second on the benchmark devices of `validation/bench.py`; the README's
figure has the machines measured with the current code.

| Machine | jaxdd | SimSS 5.36 on all cores of the same machine |
|---|---|---|
| 2× A100-SXM4-80GB, batch 16384 per GPU | ~6500 | — |
| A100-SXM4-80GB, batch 16384 | ~3300 | — |
| RTX 4070 Ti SUPER, batch 16384 | ~1020 | — |
| MI50 capped at 100 W, batch 8192 | ~650 | — |
| Ryzen 9 5950X (16 cores), CPU | ~670 | ~46 |
| Ryzen 9 5950X, one process alone on one core | ~60 | ~2.9 |

A desktop's rates depend on its state as much as on the code, and a short measurement on what
else runs in that moment: the same 5950X, a browser open, has run jaxdd's 1024 curves in 1.6 to
2.0 s (640 to 520 curves/s) within minutes. `benchmarks/run.py` therefore times both programs
over ten seconds or more (jaxdd on the CPU 160 times its batch per process, SimSS 32 runs per
process: its Docker start, about a second, counts in its time). The README's factors are one
day's measurement of each. The row of one core is of the easy set (`validation/tiers_cpu.py` and
`validation/tiers_simss.py` with `--procs 1`, 2026-12-04); SimSS's 32 runs took 11 s, the
container's start among them.

## CPU: one small process per core

XLA's threads do not help this solver: its work is many tiny 3×3 operations in a sequential
sweep, and threads cost more in synchronisation than they gain. The fastest use of a CPU is
**one single-threaded process per core, each with a small batch**:

```bash
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 \
       XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
taskset -c 0 python my_sweep.py --part 0 &      # one per core, each pinned
```

- **Pin each process to its core.** The flags alone leave a process on about three cores;
  `taskset` (or `os.sched_setaffinity` before JAX is imported, as `benchmarks/run.py` does) holds
  it to one.
- **Keep the batch per process small (1–4 devices).** With every core busy a process's working
  set must fit its share of the cache. Measured on the 5950X in November 2026 with an earlier,
  slower version (the table above has today's rates): 16 processes gave 43 curves/s in total at
  batch 32, 147 at 8, 313 at 4, 349 at 2 and 375 at 1; one process alone gave 20–27 whatever its
  batch.
- **Physical cores, not threads.** 32 processes on the 16-core 5950X are no faster than 16.

## NVIDIA GPUs

Install the CUDA jaxlib (`pip install "jax[cuda12]"`); JAX then uses the GPU by default. Use large
batches: the sweep along the grid is sequential, so a GPU is busy only when each step covers
thousands of devices. On an A100-SXM4-80GB batch 16384 gives about 3300 curves/s, 4096 about 2500.

**Several GPUs in one process.** `solve_batch` splits a batch along its devices across every GPU
the process sees (`shard_map`; the GPUs do not talk), padded to a whole number per GPU; the
results come back through the host onto one device, so that nothing after a pass is an operation
across the GPUs (a scatter across them, by XLA's collectives, hangs both GPUs of a host with an
old driver). `CUDA_VISIBLE_DEVICES` or `solve_batch(..., devices=[...])` choose them. The batch is
the whole: 32768 on two GPUs is 16384 on each. Not split where the batch or the voltages are
traced (inside `jax.jit`, `jax.jvp`, `jax.vmap`), nor in `jaxdd.transient`. On two
A100-SXM4-80GB (`STEPS="run run1" benchmarks/runpod.sh`) the benchmark runs at 6496 curves/s with
16384 devices per GPU, 1.98× one GPU's 3289, and at 4978 with 4096 per GPU (1.98× of 2512); the
three sets of `validation/tiers.py` gain 1.96 to 1.99×. The grid study's small batches gain less
(1.24× at 1024 devices per GPU and 800 points, 1.45× at 512 and 1600).

**Transients** (`validation/transient_bench.py 16384 4096`, `STEPS=transient
benchmarks/apptainer.sh`) on one A100-SXM4-40GB (`solve_transient` does not split a batch across
GPUs): 16384 ZimT runs in batches of 4096 on the graded grid, trap, ion and doping densities
drawn at random:

| Workload | Transients/s | Time steps/s | Newton steps per time step: device, batch | One Newton step per device |
|---|---|---|---|---|
| traps, light on and off (241 steps, 3×3) | 576 | 139 000 | 2.32, 2.40 | 3.00 µs |
| mobile ions, a sweep and back (241 steps, 5×5) | 183 | 44 100 | 2.32, 3.14 | 7.22 µs |
| the photovoltage at the open circuit (151 steps) | 975 | 147 000 | 1.88, 2.06 | 3.29 µs |

A time step without ions costs about what a voltage of a J-V curve does at the same batch (131 000
voltages/s at 4096). With ions a Newton step costs 2.4× a 3×3 one, near their blocks' 25 entries
against 9: the 5×5 blocks are inverted elementwise (`solver._inverse5`) and go through the sweep
kernels (LAPACK's inverse per point in the scan: 13.75 µs; the elementwise one in the scan,
`JAXDD_SWEEP=scan`: 10.31). What each Newton step forms that does not change over a device's
steps (the integral current's widths, the floor's test) is formed once per device, the current's
form chosen when tracing; formed every step it cost 12 % more. The lockstep adds 35 % (3.14 steps
paid where 2.32 are needed). The internal voltage's border at the open circuit costs 10 % per
Newton step. On the RTX 4070 Ti SUPER a step with ions is 44 µs at batch 256 (85 in the scan),
its FP64 rate the limit.

**Time a solver from its third call on, or check that nothing compiles.** A benchmark that
excludes the first call excludes one compilation. `jaxdd.batch._solve_batch._cache_size()` counts
the compiled programs: it must not grow between the timed calls.

**Data-centre cards, for speed.** jaxdd needs FP64: the A100 and H100 run it at half their FP32
rate, consumer cards at 1/64. An A100-SXM4-80GB runs at 3290 curves/s at batch 16384 and 2510 at
4096. An RTX 4070 Ti SUPER reaches about 1020, one and a half times a 16-core CPU, and less than
that CPU on hard devices (`validation/tiers.py`): fine for development and for checking that
everything runs on a GPU.

### A cloud A100

On a GPU pod (RunPod or alike: any image with an NVIDIA driver, `git` and `curl`)
`benchmarks/runpod.sh` installs uv if missing, makes `.venv` with Python 3.12 and current
`jax[cuda12]` on the first start, and runs the tests, `breakdown.py`, `bench.py` (with the Pallas
sweep and with the scan), `hard.py` and `benchmarks/run.py` in the background, logging to
`benchmarks/runpod.log`:

```bash
cd /workspace && git clone https://github.com/trn84/jaxdd.git && cd jaxdd   # /workspace survives a stop
benchmarks/runpod.sh                     # about 25 min on an A100; STEPS="bench scan" for a part
tail -F benchmarks/runpod.log            # to follow it again after Ctrl+C or a new terminal
```

A closed web terminal does not stop it. The CPU part of `run.py` gets the cores the pod's cgroup
grants (`CPU_PROCS` to override). Two steps are not in the default ones: `tiers`
(`validation/tiers.py`: the three sets of devices by difficulty, on the first GPU and, on a pod
with several, on all of them) and `run1` (`run.py` on the first GPU alone, its file beside the
one of all GPUs); `STEPS="info run run1 tiers"` measures a pod of two GPUs as one and as two. The `run` step prints its `benchmarks/results/<label>.json`
into the log, so the log alone carries the result off the pod.

By hand, in any CUDA 12 image with Python ≥ 3.11:

```bash
python3 -m venv .venv && .venv/bin/pip install -q -e ".[dev,bench]" "jax[cuda12]"
.venv/bin/python -c "import jax; print(jax.__version__, jax.devices())"   # a CudaDevice
.venv/bin/python validation/bench.py 65536 16384
```

`bench.py N batch` solves `N` variants of the committed test devices and prints curves per second
after compilation. Those devices are easy; `validation/hard.py N batch` is a hard workload (frozen
ions from 1e15 to 4e18 cm⁻³ at every accumulation, absorbers and transport layers over wide
ranges, light and dark) and prints the Newton steps a batch pays besides the rate (5.4 per voltage
in one pass on 4096 of them). `breakdown.py batch` times each part of one Newton step (residual,
Jacobian blocks, ion columns and constraints, sweep, current).

### A host with an old glibc or driver: Apptainer

A host with glibc 2.17 takes no current JAX wheel; on NVIDIA driver 530 (CUDA 12.1) the newest
JAX that installs (0.5.3) grows to tens of GB of host memory on its first solve and is killed, and
JAX 0.4.31 with the CUDA 12.1 tools runs at a sixth of the speed. Current JAX runs there inside an
Apptainer container with a current Ubuntu, on the host's driver, as long as the image's CUDA
compat libraries stay out (they need driver 535: `cuInit 803`). `benchmarks/apptainer.sh` pulls
the image, makes the container's venv on the first start, and runs the tests, `breakdown.py`,
`bench.py` and `benchmarks/run.py` in the background, logging to `benchmarks/apptainer.log`:

```bash
git clone https://github.com/trn84/jaxdd.git ~/jaxdd && cd ~/jaxdd
benchmarks/apptainer.sh                          # STEPS="breakdown bench" for a part
STEPS=all benchmarks/apptainer.sh                # every step of a full measurement, ~40 min
```

`STEPS=all` adds the bounded ions on the hard workload (`steric`: `hard.py` with 1.21e28, 2e27
and 1e26 m⁻³ of sites, `STERIC_ARGS`) and the transients (`transient`). `STEPS=ab` times this
version against another one (`AB_BASE`, `AB_ARGS`; about 20 min on an A100). `STEPS=sample` runs
`validation/sample_measured.py` on the three measured samples (`SAMPLES`, `SAMPLE_ARGS`; 4.2 h on
an A100-SXM4-40GB at the default 128 walkers × 3000 steps), `STEPS=trpl` the TRPL posterior
(`TRPL_ARGS`, `TRPL_SEEDS`), each chain saved to `benchmarks/samples/` as it goes and resumed by
the next start. With `UPLOAD=https://HOST/s/TOKEN`, a Nextcloud or ownCloud public folder link
with upload rights, the log and the chains are uploaded there every ten minutes and at the end,
so a session that ends keeps what is done.

In the container all tests pass on an A100-SXM4-40GB; a Newton step of 16384 devices is 20 ms
there, 9 of it the assembly and 7 the block sweep's kernel.

### The CUDA kernel, and when the JAX solver is the better choice

[`cuda/`](../cuda/README.md) holds a second solver, a prototype beside the package: J-V curves,
transients and impedances in CUDA kernels of its own, one device per thread, with the derivatives in the
device's parameters. It has the device physics of the JAX solver and is ten to a hundred times and more
as fast, on a consumer card most of all: its matrix is in FP32, its state in FP64. It is meant for fits
and parameter studies of thousands of devices and more on NVIDIA GPUs. The JAX solver stays the default
and the reference:

| | JAX solver | CUDA kernel |
|---|---|---|
| Hardware | CPUs, NVIDIA GPUs, AMD MI50 | NVIDIA GPUs alone |
| Checked against | SIMsalabim (SimSS, ZimT) and textbook laws, by the test suite | the JAX solver, by its benchmarks and by `tests/test_cuda_kernel.py`, which is skipped without an NVIDIA GPU and so in the CI |
| Precision | FP64 | FP32 with an FP64 state. The current of a J-V curve is off by some 1e-8 of its scale in the median and by at most about 1e-5 in ordinary devices. In hard ones (those of `validation/hard.py`) it is off by up to 1e-4 below 1 V and by a few 1e-4 above, which the kernel's own check does not always catch. Single derivatives are off by up to a few percent (`cuda/README.md` names them), and a fit cannot converge as finely. In FP64 throughout (`real="double"`) it has neither limit, at a third to a half of the rate on an A100 and a small part of it on a consumer card |
| Derivatives | through any computation around the solver, in the light and the voltage of single steps too | in parameters of the device that are named beforehand |
| Output | also the profiles at every step, and ZimT's columns | voltage, current, emission, impedance, and the state after the last step |
| SimSS to the letter | its Bernoulli series, its integration of Braun's rate, its grid points | none of these; its own Bernoulli function, Braun's integral exact |
| A few devices | as convenient as any Python function | gains little: a card is full from some ten thousand devices on |

So: the JAX solver for single devices, for comparisons with SIMsalabim, for profiles, for derivatives
through a larger computation, and wherever a result of the kernel is to be checked; the kernel where the
number of devices decides. What the kernel costs is the second implementation: new physics has to be
written twice, in Python and in about 3400 lines of CUDA, and compared.

## AMD Instinct MI50 (gfx906)

gfx906 left ROCm's supported list with ROCm 6.3, and from JAX 0.5 on XLA compiles through Triton,
which refuses gfx906. What runs is JAX 0.4.31 in the image
`rocm/jax-community:rocm6.0.3-jax0.4.31-py3.11.10`, with `ROCM_PATH=/opt/rocm`. This is why jaxdd
supports JAX ≥ 0.4.31: the CI runs the tests on JAX 0.4.31 with NumPy 1.26 and Python 3.11 beside
the newest JAX, and the curves agree with the current JAX's to 9e-7 of the current scale.

```bash
git clone https://github.com/trn84/jaxdd.git && cd jaxdd
rocm/mi50.sh                                  # IMAGE=... rocm/mi50.sh for another ROCm image
```

`rocm/mi50.sh` starts the container and runs `rocm/probe.sh` in it (versions, the cards, the HIP
kernel's compilation, a jitted float64 batch, the tests on the GPU, every card alone, the batch
sizes 16 GB hold, the benchmark), logged to `rocm/mi50_probe.log`. Fallback images with the same
JAX: `rocm6.1.3-jax0.4.31-py3.11.10`, `rocm6.2.3-jax0.4.31-py3.11.10`. Several cards are several
processes, one per card (`HIP_VISIBLE_DEVICES`). `HSA_OVERRIDE_GFX_VERSION` does not help: gfx906
already is 9.0.6, and another architecture's claim runs code compiled for a different instruction
set.

**`JAXDD_ROCM=1`** in the environment turns on what jaxdd needs there (`src/jaxdd/rocm.py`);
`rocm/mi50.sh` sets it. Without it the image's JAX gives wrong numbers or stops with a memory
fault on this card, and with it jaxdd must be imported before the first use of a JAX device:

| Fault of the image on gfx906 | What `JAXDD_ROCM=1` does |
|---|---|
| hipBLASLt has no code for gfx906; HIP stops there and never loads the other libraries' code, so rocBLAS and rocSOLVER print an error and return wrong numbers | initialises HIP before JAX loads the libraries |
| rocBLAS's batched triangular solve (`jnp.linalg.solve`) faults | the small systems are eliminated in JAX (`rocm.solve`) |
| jaxlib gives rocSPARSE a batch of tridiagonal systems one by one | the Thomas algorithm as a scan over the points (`rocm.tridiagonal_solve`) |
| XLA's pass `multi_output_fusion` makes faulty kernels: a memory fault in the derivatives of transients, wrong digits elsewhere (5e-8 of the current scale with bounded ions) | turns the pass off, in front of what `XLA_FLAGS` already has: XLA silently ignores the flags after a word without dashes; it costs 6 % |

**The HIP kernel** (`rocm/sweep.hip.cpp`) runs a batch's block sweep in one kernel, as the Pallas
kernels do on an NVIDIA GPU ([solver.md](solver.md)). `rocm/build.sh` compiles it in the container
to `rocm/libjaxdd_sweep.so` (`JAXDD_HIP_KERNEL` names another place), JAX calls it through its FFI,
and jaxdd takes it where it exists; `JAXDD_SWEEP=scan` keeps the scan. It agrees with the scan to
round-off, and derivatives go through it as through the other kernels. Only the sweep is written a
second time, not the solver.

One MI50 capped at 100 W runs `validation/bench.py`'s devices at 647 curves/s at batch 8192 (526
with the scan), four cards at 2630 together, each its own process; the curves agree with a CPU's
to 2e-11 of the current scale, and the tests pass on the card.

The cards have no fan of their own. In a case whose fans do not follow the cards' temperature,
cap their power (`rocm-smi --setpoweroverdrive`) and watch the junction's under load: at 100 W four
neighbouring cards settled at 72 °C.

## Measuring a machine

`benchmarks/run.py` measures on the same devices jaxdd on the GPU (if JAX has one), jaxdd on
every CPU core (one pinned process each) and SimSS on every core (native binaries or a Docker
image), and compares jaxdd's curves with SimSS's:

```bash
.venv/bin/pip install -e ".[dev,bench]"
docker build -t jaxdd/simss:5.36 simss         # SimSS with both binaries (simss/README.md)
.venv/bin/python benchmarks/run.py --label "my machine" --simss-docker jaxdd/simss:5.36
.venv/bin/python benchmarks/run.py --label "my laptop" --simss simss --simss-fixed simss_fixed_ions
.venv/bin/python benchmarks/plot.py           # the README's figure and table
```

SimSS needs the release's `simss` and, for frozen ions, the patched `simss_fixed_ions`
([`simss/`](../simss/README.md) builds an image with both). SimSS runs 32 times per process
by default (`--simss-runs`), jaxdd on the CPU 160 times its batch (`--cpu-repeats`). Each run
writes `benchmarks/results/<label>.json`; commit it to add the machine to the figure.
