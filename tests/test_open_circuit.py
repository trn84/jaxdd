"""Newton far from the solution.

A step in the internal voltage beyond its cap is held there, and the other unknowns take the
step that belongs to the held one (`batch._bordered_solve`'s `hold`; docs/solver.md,
"Damping"): the open circuit is found from the short circuit. And a density below the floor
counts for convergence where it is on its way above it (`solver.density_weights`;
docs/solver.md, "Densities below the floor"): Newton does not stop with one left behind."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxdd.batch import (
    FLAT_ROW,
    _apply,
    _bordered_solve,
    _bounds,
    _newton_solve,
    _start,
    prepare,
    solve_batch,
)
from jaxdd.device import build_device
from jaxdd.simss_input import TVG, read_setup
from jaxdd.solver import BERNOULLI, STEP_CAPS, _newton_step, density_weights
from jaxdd.transient import solve_transient

DATA = Path(__file__).parent / "data"


def _system(seed=0, points=7, width=3, border=3):
    """A bordered block-tridiagonal system, diagonally dominant, and a right-hand side."""
    rng = np.random.default_rng(seed)
    A, C = (0.3 * rng.standard_normal((points, width, width)) for _ in range(2))
    Bb = 4 * np.eye(width) + 0.3 * rng.standard_normal((points, width, width))
    U, W = (rng.standard_normal((points, width, border)) for _ in range(2))
    D = 4 * np.eye(border) + rng.standard_normal((border, border))
    blocks = tuple(jnp.asarray(a) for a in (A, Bb, C, U, W, D))
    r, rg = rng.standard_normal((points, width)), rng.standard_normal(border)
    return blocks, jnp.asarray(r), jnp.asarray(rg)


def test_a_held_voltage_step_takes_the_other_unknowns_with_it() -> None:
    """The last border unknown beyond `hold`: it is at the cap, and every row but its own is
    solved with it there. The full step with only that unknown clipped leaves them unsolved."""
    blocks, r, rg = _system()
    x, z = _bordered_solve(blocks, r, rg)
    hold = 0.25 * abs(float(z[-1]))
    x_held, z_held = _bordered_solve(blocks, r, rg, hold=hold)
    assert float(z_held[-1]) == np.sign(float(z[-1])) * hold
    rows, border = _apply(blocks, x_held, z_held)
    assert np.max(np.abs(rows - r)) < 1e-12
    assert np.max(np.abs(border[:-1] - rg[:-1])) < 1e-12
    assert abs(float(border[-1] - rg[-1])) > 1e-2  # its own row waits for the next step
    rows, border = _apply(blocks, x, z.at[-1].set(z_held[-1]))
    assert np.max(np.abs(rows - r)) > 1e-2 and np.max(np.abs(border[:-1] - rg[:-1])) > 1e-2


def test_a_step_within_the_cap_is_the_full_step() -> None:
    """No cap reached: the step without `hold`, to the bit."""
    blocks, r, rg = _system(1)
    x, z = _bordered_solve(blocks, r, rg)
    for hold in (abs(float(z[-1])), 10.0):
        x_held, z_held = _bordered_solve(blocks, r, rg, hold=hold)
        assert np.array_equal(x, x_held) and np.array_equal(z, z_held)


def test_a_held_step_on_a_flat_row_takes_the_residuals_direction() -> None:
    """A last row that hardly depends on its unknown (a slope of 1e-11, round-off's size, of
    either sign): the solution is the residual over that slope, 1e9 or more and of the slope's
    sign; the held step has the sign of the row's right-hand side."""
    blocks, r, rg = _system()
    A, Bb, C, U, W, D = blocks
    for slope in (1e-11, -1e-11):
        flat = (A, Bb, C, U, jnp.zeros_like(W).at[..., :-1].set(W[..., :-1]),
                D.at[-1].set(0.0).at[-1, -1].set(slope))  # fmt: skip
        _, z = _bordered_solve(flat, r, rg)
        assert abs(float(rg[-1])) < FLAT_ROW * abs(float(z[-1]))
        assert np.sign(float(z[-1])) == np.sign(slope * float(rg[-1]))
        x_held, z_held = _bordered_solve(flat, r, rg, hold=0.1)
        assert float(z_held[-1]) == np.sign(float(rg[-1])) * 0.1
        rows, border = _apply(flat, x_held, z_held)
        assert np.max(np.abs(rows - r)) < 1e-12 and np.max(np.abs(border[:-1] - rg[:-1])) < 1e-12


#: Light levels, as factors of the case's own.
LEVELS = np.array([1e-3, 1e-2, 0.1, 1.0, 10.0])


@pytest.mark.parametrize("case", [
    "fieldmob_light",  # jaxdd 0.7.1: four of the five levels not within 200 steps
    "steady_1e17_thin_light",  # mobile ions: the highest level needs the voltage's own cap
    "zimt_sweep_diff_light",  # the differential current: at low light its slope is round-off
])  # fmt: skip
def test_the_open_circuit_is_found_from_the_short_circuit(case) -> None:
    """A steady state at the open circuit (`oc` at `t = 0`) starts from the short circuit,
    where the J-V curve is flat and Newton's step in the voltage is volts to millions of
    volts. At five light levels over four decades: found within 30 Newton steps (jaxdd 0.7.1
    wandered for up to 200 and gave up on 28 of the 230 of all of `tests/data`), the current
    0 to 1e-8 of its scale, and at the case's own light the voltage between two of the J-V
    curve from 0 V, 2 mV apart, with currents of either sign."""
    dev = build_device(read_setup(DATA / case / "simulation_setup.txt"))
    batch = prepare([dev] * len(LEVELS))
    tvgs = [TVG(t=np.zeros(1), Vext=np.full(1, np.nan), oc=np.ones(1, bool),
                G_frac=np.array([level * dev.G_frac]), track=np.zeros(1, int), dti=np.zeros(1))
            for level in LEVELS]  # fmt: skip
    r = solve_transient(batch, tvgs)
    assert r.converged.all(), r.iterations[:, 0]
    assert r.iterations.max() <= 30, r.iterations[:, 0]
    # The differential current's round-off: 9e-10 of the scale at ten times the light on one
    # CPU, 2e-9 on another; the integral current's is 1e-13.
    assert np.max(np.abs(r.J_ext[:, 0]) / np.asarray(batch["J_scale"])) < 1e-8
    assert np.all(np.diff(r.V_int[:, 0]) > 0.02)  # more light, more voltage
    voc = r.V_int[3, 0]
    voltages = np.concatenate([np.arange(0.0, voc - 0.02, 0.1), [voc - 1e-3, voc + 1e-3]])
    J, ok = solve_batch(prepare([dev]), voltages)[:2]
    assert ok.all() and J[0, -2] < 0 < J[0, -1]


def test_a_density_on_its_way_above_the_floor_counts() -> None:
    """A density's step counts by its share above the floor after the step, and in full where
    Newton's own step, before its cap, takes a density from below the floor to above it."""
    floor = jnp.full(4, 1e14)  # its logarithm: 32.2
    y = jnp.array([[0.0, 16.0, 40.0], [0.0, 16.0, 40.0], [0.0, 40.0, 16.0], [0.0, 40.0, 40.0]])
    # the relative step in n of the densities below the floor: to far above it, to still below
    # it, falling; and steps of the logarithm above the floor
    delta = jnp.array([[0.0, 1e12, 0.1], [0.0, 1e3, 0.1], [0.0, 0.1, -0.5], [0.0, 0.1, 0.1]])
    new = y + jnp.array([[0.0, 5.0, 0.1], [0.0, 5.0, 0.1], [0.0, 0.1, -0.7], [0.0, 0.1, 0.1]])
    weight = np.asarray(density_weights(y, delta, new, floor))
    assert weight[0, 0] == 1.0
    assert weight[1, 0] < 1e-4 and weight[2, 1] < 1e-7
    np.testing.assert_allclose(weight[[0, 1, 2, 3, 3], [1, 1, 0, 0, 1]], 1.0, rtol=1e-3)


def test_newton_does_not_stop_with_a_density_left_below_the_floor() -> None:
    """A converged state with one density set far below the floor, where it is the largest of
    the device: its step back is held to the cap, e^5 per step, and the rest hardly moves.
    Newton's step size counts it (the one-device solver's step, `solver._newton_step`), and
    the batched solver goes on to the solution (jaxdd 0.7.1 said converged after one step,
    the density at e^-15 m⁻³, 60 in the logarithm from its solution)."""
    dev = build_device(read_setup(DATA / "thin_l1_light" / "simulation_setup.txt"), grid="simss")
    d = jax.tree_util.tree_map(lambda a: jnp.asarray(a[0]), prepare([dev]))
    s, ion, g, B = d["s"], d["ion"], d["g_frac"], BERNOULLI["exact"]
    y, logs, _ = _start(d, s, ion, 0.0, g, B, 1e-10, 200)
    y, logs, J, ok, _ = _newton_solve(y, logs, d, s, ion, 0.0, g, B, 1e-10, 200)
    assert ok
    for column in (1, 2):
        k = int(jnp.argmax(y[:, column]))
        assert y[k, column] > jnp.log(s["n_floor"][k]) + 10
        left = y.at[k, column].set(-20.0)
        _, _, size = _newton_step(left, logs, _bounds(d, 0.0), s, ion, d["Vt"], g)
        assert float(size) == STEP_CAPS[1]
        y_back, _, J_back, ok, steps = _newton_solve(left, logs, d, s, ion, 0.0, g, B, 1e-10, 200)
        assert ok and int(steps) > 10
        assert float(jnp.max(jnp.abs(y_back - y))) < 1e-8
        assert abs(float(J_back - J)) < 1e-12 * float(d["J_scale"])
