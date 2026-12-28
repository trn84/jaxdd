# Plan

What is planned for jaxdd and what may come. What exists and how it works is in the handbook,
[docs/](docs/README.md). Each item says what is to be done, why, and when it is done; finished
work leaves this file, and what it taught goes into the handbook. Measurements belong in the
handbook or the commit message, not here.

## 1 Next

Nothing is next until one of the items below is taken up.

## 2 Waiting

### 2.1 M8: the MI50 cards

jaxdd runs on them, its block sweep in a HIP kernel ([docs/hardware.md](docs/hardware.md),
"AMD Instinct MI50"). Not the focus: jaxdd is made as fast as it can be on NVIDIA first. Open:

1. `benchmarks/run.py` on one card, once the cards are cooled well enough to run without a power
   cap; its result in `benchmarks/results/`.
2. One large sweep split across the four cards, each its own process.

**Done when** the benchmark's results are reproduced on the cards within the validation
criteria.

## 3 Later

### 3.1 Ageing simulators: what may still be needed

The four items an ageing caller needed (a transient from a given state, the ions in the
profiles, Auger, bit-identity on the CPU) are done (CHANGELOG.md). Not taken up until a caller
shows it needs them:

- **A temperature changing in time within a transient** (a scan that warms the device; jaxdd's
  `T` is one per device and call). A caller can split the transient at temperature nodes and go
  on from each segment's state with the next temperature's device (`jaxdd.temperature`,
  docs/model.md, "Temperature laws").
- **Two ion species of one sign** (jaxdd has one anion and one cation species), e.g. a second,
  slow species beside a fast one.

### 3.2 Tunnelling at contacts and interfaces

Thermionic transfer alone (jaxdd's and SIMsalabim's) may give a contact behind a thin barrier,
such as a self-assembled monolayer, too strong a temperature dependence: through a barrier 1-2 nm
thick and half an eV or more high, tunnelling can carry more current than emission over it. Not
taken up until a temperature series shows that the interfaces with the temperature laws do not
describe it. In order of effort:

- **Two channels through a barrier that is not on the grid** (a monolayer or dipole as a property
  of the contact or interface, not a layer): $S$ or $\nu_\mathrm{int}$ as
  $v_\mathrm{TE}(T)\,e^{-\Phi/kT} + v_\mathrm{tun}$, a law of `jaxdd.temperature`, no solver
  change. The grid's own offset keeps its Boltzmann factor. At a contact it needs a finite `S`
  in the input and, to act in both directions, `surface="robin"` (`"extraction"` limits
  extraction only).
  **Done when** its limits ($v_\mathrm{tun} = 0$; $\Phi \to \infty$) are the single channels and
  docs/model.md says when it applies.
- **Thermionic-field emission through a barrier on the grid** (Yang, East, Haddad, Solid-State
  Electron. 36, 321 (1993)): $\nu_\mathrm{int}(1 + \delta)$, $\delta$ a WKB integral over the
  neighbouring layer's band, which depends on the solution at many points and so is coupled into
  Newton. To decide first: $\delta$ on jaxdd's interface flux or Yang's jump condition in its
  place (they differ by about $\Delta E/kT$ at large offsets). **Done when** $\delta = 0$ passes
  the SimSS interface cases unchanged, the Jacobian matches autodiff, Yang's heterojunction is
  reproduced from its published parameters, and the structure of Verschraegen and Burgelman (Thin
  Solid Films 515, 6276 (2007)) within the difference their refinement makes.

### 3.3 Faster fits: how much would a warm start and sorting bring?

A fit solves nearly the same devices again and again, and a batch of many fits holds devices of
very different difficulty. Both cost Newton steps that may be saved, in every fit, posterior or
series of ageing states. scipy is not the limit: with 1024 fits at a time its own part is about
1.3 ms per fit and evaluation, against 26 ms for six J-V curves of an organic cell with traps on
an RTX 4070 Ti SUPER, before their derivatives. Measure first, change the solver only if it pays.

1. **Warm start across evaluations.** Every evaluation of a fit starts each curve afresh, though
   the parameters have changed little. Count the Newton steps per voltage now, and when started from
   the converged state at parameters 0.01, 0.1 and 0.5 decades away (mobility, recombination,
   trap density), for `solve_batch` and for the steady steps of `solve_transient`. The gain is
   bounded: within a curve each voltage already starts from the one before. A large step must fall
   back to the cold start, and the converged result must stay the same within the tolerance.
   `solve_transient(initial=...)` is no such start: it continues in time from a state.
2. **Sorting by difficulty.** The handbook recommends it ([docs/batching.md](docs/batching.md),
   "The lockstep") from quantities known before solving. In a fit the step counts of the last
   evaluation are known too. Compare the steps paid and needed for random cells with traps, in
   the order drawn, sorted by such a count, and in smaller batches.
3. **Two passes for steady steps in `solve_transient`.** `solve_batch` solves its stragglers in a
   second pass; `solve_transient`, which takes curves at given external voltages with a series
   resistance, does not, nor does anything inside `jax.jit`. Count what one pass pays there.

The case to measure on: jaxdd-multifit's model `charged` with parameters drawn at random over its
bounds (`drawn` in its `scripts/twins.py`), 227 curves/s in batches of 128 on that card, against
about 1020 for the benchmark devices at 16 384. How much of that is the traps, the batch size or
the lockstep is not known.

Done when: a table of the possible gain of each on this case and on the benchmark devices, and a
decision which to build.

### 3.4 The CUDA kernel from prototype to solver

`cuda/` ([docs/hardware.md](docs/hardware.md#the-cuda-kernel-and-when-the-jax-solver-is-the-better-choice)) has no tests in the suite and is not part of the
package. First the tests: every kind of device, statistics, contact and derivative against the JAX
solver, few devices each, skipped without an NVIDIA GPU. Then its place in the package. **Done when**
the tests pass, a change that breaks the kernel fails one of them, and a solver is chosen by a
keyword.

## 4 Not planned

- **Two dimensions**: a project of its own ([docs/overview.md](docs/overview.md#what-the-speed-is-for)).
