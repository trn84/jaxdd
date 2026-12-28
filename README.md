<h1 align="center"><img src="assets/logo/jaxdd-logo-1-bands.svg" alt="JAXDD" width="440"></h1>

<p align="center"><a href="https://doi.org/10.5281/zenodo.24871591"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24871591.svg" alt="DOI: 10.5281/zenodo.24871591"></a></p>

A one-dimensional drift-diffusion solver for perovskite solar cells, written in JAX to solve
tens of thousands of devices at once on a data-centre GPU (A100/H100). It is based on
[SIMsalabim](https://github.com/kostergroup/SIMsalabim) and its device model and is validated
against its output: anyone who sweeps SimSS over a parameter grid can run the same input files
in batches.

It reads SIMsalabim's input files and solves one device or a batch of thousands: the J-V curves
of SimSS 5.36's steady state, with ions free or frozen after a pre-bias, and the transients of
ZimT 5.36, on CPU and GPU, differentiable in the input's parameters. On SIMsalabim's
grid and with SimSS's own Bernoulli approximation it agrees with SimSS 5.36 to a median of 1.4e-6 to
6.4e-6 of the generation current on three sets of 1024 devices (`validation/tiers_simss.py`). Of the
157 devices that differ by more than 1e-3, 20 are traced to SimSS's stopping criterion and 3 to the
rounding of its grid points; the other 134 come from the ions that SimSS froze after a pre-bias
that had not converged: with SimSS's frozen ion profile jaxdd reproduces all of them.
[`docs/differences.md`](docs/differences.md) describes these and the other differences.
On one A100 (80 GB) about 3300 J-V curves per second, on two 6500 (a batch is split across
every GPU the process sees), on a 16-core desktop CPU about 670: 72×, 142× and 15× SimSS on all
cores of that desktop.

**How it works and how to use it:** the handbook in [`docs/`](docs/README.md) (overview,
tutorial, model, solver with flowcharts, batching, hardware, validation).
**What changed:** [`CHANGELOG.md`](CHANGELOG.md). **What is planned:** [`PLAN.md`](PLAN.md).

## Install

Python 3.11 or newer. The release, from GitHub:

```bash
pip install "jaxdd @ git+https://github.com/trn84/jaxdd@v0.9.0"            # CPU
pip install "jaxdd[cuda12] @ git+https://github.com/trn84/jaxdd@v0.9.0"    # an NVIDIA GPU
```

or the wheel attached to the [release](https://github.com/trn84/jaxdd/releases/tag/v0.9.0)
(`pip install jaxdd-0.9.0-py3-none-any.whl`, with `"jax[cuda12]"` on an NVIDIA GPU). jaxdd is
pure Python on JAX ≥ 0.4.31 and NumPy ≥ 1.26; the extra `fit` adds SciPy for `jaxdd.fit`.
With a CUDA jaxlib, JAX uses the GPU by default; `JAX_PLATFORMS=cpu` forces the CPU.

For the tests, the validation scripts and the benchmarks, from a clone:

```bash
git clone https://github.com/trn84/jaxdd.git && cd jaxdd
python -m venv .venv && .venv/bin/pip install -e ".[dev]"     # ".[dev,cuda12]" on an NVIDIA GPU
.venv/bin/python -m pytest -q                                   # against SimSS's and ZimT's curves
.venv/bin/python validation/bench.py 64 64                      # J-V curves per second
```

A test run of a few seconds, three devices against SimSS's stored curves, its output compared
with [`validation/testrun_expected.txt`](validation/testrun_expected.txt):

```bash
.venv/bin/python validation/compare_simss.py --bernoulli=simss \
    --expect=validation/testrun_expected.txt tests/data/thin_l1_light \
    tests/data/frozen_1e17_x1_thin_light tests/data/steady_1e17_thin_light
```

## Use

```python
import numpy as np
import jaxdd

setup = jaxdd.read_setup("tests/data/thin_l1_light/simulation_setup.txt")   # SIMsalabim's files
V = np.linspace(-0.2, 1.3, 61)

res = jaxdd.solve_jv(jaxdd.build_device(setup), V)       # one device: res.J, res.converged

cases = ["thin_l1_light", "frozen_1e17_x1_thin_light", "steady_1e17_thin_light"]
devices = [jaxdd.build_device(jaxdd.read_setup(f"tests/data/{c}/simulation_setup.txt"))
           for c in cases]                               # many: one grid size NP for all
J, converged, iterations = jaxdd.solve_batch(jaxdd.prepare(devices), V)   # devices × voltages
```

`build_device` raises `NotImplementedError` naming anything jaxdd does not solve, and warns of
parameter names it does not know. The [tutorial](docs/tutorial.md) goes through it: the options, gradients and fits, transients,
building devices in code, comparing with SimSS.

## Speed

<!-- benchmark:begin -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/speedup-dark.svg?v=27954e9c98">
  <img src="benchmarks/speedup-light.svg?v=638fca521b" alt="J-V curves per second: SimSS and jaxdd on CPU cores, jaxdd and its CUDA kernel on GPUs">
</picture>

The same devices for every solver (`benchmarks/run.py`: the three committed SimSS cases, traps, ions and doping drawn at random), each measured with the current code. jaxdd computes in FP64: a data-centre GPU runs it at half its FP32 rate, a consumer card at 1/64, which is why a gaming GPU is barely faster than a desktop CPU here. The CUDA kernel (a prototype for NVIDIA GPUs, [`cuda/`](cuda/README.md)) computes in FP32 with its state in FP64; its rate has the copies to and from the card in it, and its currents are within 2.2e-06 of the current scale of jaxdd's on 2048 of the devices. jaxdd's curves agree with SimSS's to 1.5e-05 of the current scale on 48 of the devices. How to get the most out of each: [`docs/hardware.md`](docs/hardware.md).

| Solver | Hardware | Curves per second | × SimSS |
|---|---|---|---|
| SimSS 5.36 | AMD Ryzen 9 5950X 16-Core Processor, 32 processes | 45.6 | 1 |
| jaxdd | AMD Ryzen 9 5950X 16-Core Processor, 32 processes | 669 | 15 |
| jaxdd | GeForce RTX 4070 Ti SUPER, batch 16384, FP64 at 1/64 of FP32 | 1,024 | 22 |
| jaxdd | A100-SXM4-80GB, batch 16384, FP64 at 1/2 of FP32 | 3,289 | 72 |
| jaxdd | 2× A100-SXM4-80GB, batch 16384 per GPU, FP64 at 1/2 of FP32 | 6,496 | 142 |
| jaxdd's CUDA kernel | GeForce RTX 4070 Ti SUPER, batch 98304, FP32 with an FP64 state | 41,165 | 902 |
| jaxdd's CUDA kernel | A100-SXM4-80GB, batch 393216, FP32 with an FP64 state | 77,900 | 1,707 |
| jaxdd's CUDA kernel | 2× A100-SXM4-80GB, batch 393216 per GPU, FP32 with an FP64 state | 136,055 | 2,980 |
<!-- benchmark:end -->

**Measure a machine** (each part runs where the machine has it, the same devices for every
solver; `--help` lists the sizes):

```bash
.venv/bin/pip install -e ".[dev,bench]"                     # "jax[cuda12]" too on an NVIDIA GPU
.venv/bin/python benchmarks/run.py --label "A100 pod"                       # jaxdd: GPU and CPU
docker build -t jaxdd/simss:5.36 simss                                      # SimSS, see simss/
.venv/bin/python benchmarks/run.py --label "my server" --simss-docker jaxdd/simss:5.36
.venv/bin/python benchmarks/run.py --label "laptop" --simss simss --simss-fixed simss_fixed_ions
.venv/bin/python benchmarks/plot.py                                         # figure and table
```

SimSS needs the release's `simss` and, for the frozen-ion case, the patched `simss_fixed_ions`;
[`simss/`](simss/README.md) builds an image with both. On a CPU jaxdd runs one single-threaded
process per core, its fastest use of a CPU ([`docs/hardware.md`](docs/hardware.md)). Each run
writes `benchmarks/results/<label>.json`; commit it to add the machine.

## Files

| Path | What |
|---|---|
| `src/jaxdd/` | the program, a Python package; its modules one by one: [`docs/overview.md`](docs/overview.md#the-repository) |
| `docs/` | the handbook |
| `tests/` | the test suite (pytest); `tests/data/` holds input files and the curves and transients of SimSS and ZimT as reference |
| `validation/` | the comparisons with SimSS, the test run above with its expected output, and timings |
| `benchmarks/` | curves per second of jaxdd and SimSS per machine, results and figure |
| `simss/` | a container image with SimSS 5.36 and the patch for frozen ions |
| `cuda/` | the CUDA kernel, a prototype beside the package, and its timings: [`cuda/README.md`](cuda/README.md) |
| `rocm/` | scripts and the HIP kernel for the AMD MI50 |
| `assets/` | the logo |
| `pyproject.toml` | the package's metadata and dependencies |
| `CHANGELOG.md`, `PLAN.md` | what changed; what is planned |
| `COPYING.LESSER`, `COPYING`, `NOTICE` | the licence; SIMsalabim, its authors and licence |

## Licence

GNU LGPL version 3 ([`COPYING.LESSER`](COPYING.LESSER), supplementing the GNU GPL version 3 in
[`COPYING`](COPYING)), as SIMsalabim, on which it is based ([`NOTICE`](NOTICE)).

## Citing

If you use jaxdd, cite its preprint:

> B. Turan, *jaxdd: a batched, differentiable open source drift-diffusion solver for perovskite
> solar cells on CPUs and GPUs*, Zenodo (2026),
> doi:[10.5281/zenodo.24871591](https://doi.org/10.5281/zenodo.24871591)

and SIMsalabim, whose model it implements:

> M. Koopmans, V. M. Le Corre, L. J. A. Koster, *SIMsalabim: An open-source drift-diffusion
> simulator for semiconductor devices*, J. Open Source Softw. 7, 3727 (2022),
> doi:[10.21105/joss.03727](https://doi.org/10.21105/joss.03727)
