"""`validation/sensitivity.py`: the design, the estimators, the targets, the devices, a run."""

import sys
from pathlib import Path

import jax
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))

import sensitivity as sa

DENSITY = 1e23


def _case(kind: str, suns: float = 1.0) -> dict:
    return {"name": kind, "kind": kind, "density": 0.0 if kind == "none" else DENSITY,
            "suns": suns}  # fmt: skip


def test_the_devices_of_a_block_are_saltellis_matrices() -> None:
    """Per point of the sequence: A, B, A with one column of B, B with one column of A."""
    A, B = sa.unit_sample(8)
    d = sa.D
    x = sa.rows(A, B, np.arange(8 * (2 * d + 2)), True).reshape(8, 2 * d + 2, d)
    assert np.array_equal(x[:, 0], A) and np.array_equal(x[:, 1], B)
    for i in range(d):
        for m, own, other in ((2 + i, A, B), (2 + d + i, B, A)):
            assert np.array_equal(np.delete(x[:, m], i, axis=1), np.delete(own, i, axis=1))
            assert np.array_equal(x[:, m, i], other[:, i])
    short = sa.rows(A, B, np.arange(8 * (d + 2)), False).reshape(8, d + 2, d)
    assert np.array_equal(short, x[:, : d + 2])
    first, _ = sa.unit_sample(4)  # the sample grows by points, those before stay
    assert np.array_equal(first, A[:4])
    lo, hi = sa.physical(np.zeros((1, d)))[0], sa.physical(np.ones((1, d)))[0]
    assert np.allclose(lo, [p[2] for p in sa.PARAMETERS])
    assert np.allclose(hi, [p[3] for p in sa.PARAMETERS])


def test_the_indices_of_a_function_whose_indices_are_known() -> None:
    """Ishigami's function (a = 7, b = 0.1): first order, total and second order in closed form,
    each estimate within four of its bootstrap errors and those small; a parameter without
    influence has a total index of exactly zero."""
    d, n = 4, 2**13
    A, B = sa.unit_sample(n, seed=1, d=d)
    x = 2 * np.pi * sa.rows(A, B, np.arange(n * (2 * d + 2)), True) - np.pi
    f = np.sin(x[:, 0]) + 7 * np.sin(x[:, 1]) ** 2 + 0.1 * x[:, 2] ** 4 * np.sin(x[:, 0])
    got = sa.indices(f.reshape(n, -1), True, resamples=200)
    v1, v2, v13 = 0.5 * (1 + 0.1 * np.pi**4 / 5) ** 2, 49 / 8, 0.01 * np.pi**8 * 8 / 225
    v = v1 + v2 + v13
    for name, exact in (("S1", [v1, v2, 0, 0]), ("ST", [v1 + v13, v2, v13, 0])):
        off = np.abs(got[name] - np.array(exact) / v)
        assert (off <= 4 * got[f"{name}_se"] + 1e-12).all() and off.max() < 0.02, name
    pairs = np.triu_indices(d, 1)
    exact = np.zeros((d, d))
    exact[0, 2] = v13 / v
    assert np.abs(got["S2"] - exact)[pairs].max() < 0.05
    assert got["ST"][3] == 0
    assert got["variance"] == pytest.approx(v, rel=0.02)


def test_the_targets_of_a_diode() -> None:
    """Curves `J = J_0·(exp(V/(m·V_T)) − 1) − J_gen` sampled at the study's 25 mV, against their
    `V_oc` in closed form and their maximum power on a fine grid; a voltage beyond the `V_oc` may
    be unconverged, one before it may not; without a `V_oc` there are no targets."""
    m, V_T, J_gen = np.array([1.0, 1.0, 1.5, 2.0]), 0.025693, np.full(4, 250.0)
    J_0 = np.array([1e-20, 1e-15, 1e-10, 1e-7])
    with np.errstate(over="ignore"):
        J = J_0[:, None] * np.expm1(sa.V / (m[:, None] * V_T)) - J_gen[:, None]
    ok = np.ones_like(J, dtype=bool)
    got, good, has = sa.targets(sa.V, J, ok, J_gen)
    assert good.all() and has.all()
    V_oc = m * V_T * np.log1p(J_gen / J_0)
    fine = np.linspace(0, 1.5, 300001)
    P = np.array([np.max(-fine * (j * np.expm1(np.minimum(fine / (k * V_T), 60)) - 250.0) / 250.0)
                  for j, k in zip(J_0, m, strict=True)])  # fmt: skip
    assert np.abs(got[:, 0] - V_oc).max() < 1e-4
    assert np.abs(got[:, 3] - P).max() < 2e-4
    assert np.allclose(got[:, 2], 1.0) and np.allclose(got[:, 1], P / V_oc, atol=3e-4)

    beyond, before = ok.copy(), ok.copy()
    beyond[0, -1], before[0, 5] = False, False
    assert sa.targets(sa.V, J, beyond, J_gen)[1].all()
    values, good, _ = sa.targets(sa.V, J, before, J_gen)
    assert good.tolist() == [False, True, True, True] and np.isnan(values[0]).all()
    values, good, has = sa.targets(sa.V, np.full_like(J, -250.0), ok, J_gen)
    assert good.all() and not has.any() and np.isnan(values).all()


def test_the_generation_current_does_not_depend_on_the_grid() -> None:
    """At 400 points it is that of 3200 points within 5e-5, and no device collects more."""
    from jaxdd.batch import solve_batch

    x = sa.physical(np.random.default_rng(4).random((4, sa.D)))
    batch = sa.host_batch(x, _case("none"))
    J_gen = sa.generation_current(batch)
    fine = sa.generation_current(sa.host_batch(x, _case("none"), 3200))
    assert np.allclose(J_gen, fine, rtol=5e-5, atol=0)
    J, ok, _ = solve_batch(batch, sa.V[:2])
    assert np.asarray(ok).all() and (-np.asarray(J)[:, 0] <= J_gen * (1 + 1e-9)).all()


@pytest.mark.parametrize("kind", ["none", "frozen", "free"])
def test_the_devices_built_under_vmap_are_build_devices(kind: str) -> None:
    """At the thicknesses that set the points per layer, both builders give the same arrays, the
    other parameters at random: every one of them reaches the device the same way."""
    x = sa.physical(np.random.default_rng(3).random((3, sa.D)))
    for name, nm in zip(("L_etl", "L_abs", "L_htl"), sa.REFERENCE_NM, strict=True):
        x[:, sa.NAMES.index(name)] = nm * 1e-9
    host, traced = sa.host_batch(x, _case(kind, 0.1)), sa.vmap_batch(x, _case(kind, 0.1))
    a, b = jax.tree_util.tree_flatten_with_path(host)[0], jax.tree_util.tree_leaves(traced)
    assert len(a) == len(b)
    for (path, u), v in zip(a, b, strict=True):
        u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        assert np.allclose(u, v, rtol=1e-9, atol=0), jax.tree_util.keystr(path)


def test_a_run_resumes_and_its_analysis_finds_no_influence_of_the_pre_bias(tmp_path) -> None:
    """Two points of stage 1, the whole way: the large batches, then one chunk again on the
    processes of a CPU, which solves that chunk alone; a directory of another study is refused.
    `x_ion` changes nothing without ions and with free ones."""
    config = sa.config_of(1, 2, 34)
    sa.run(config, tmp_path, True, 1, 34, 0)
    paths = sorted(tmp_path.glob("*/*.npz"))
    assert len(paths) == 6 and not list(tmp_path.glob("*/*.part"))
    first = {p: dict(np.load(p)) for p in paths}
    gone = next(p for p in paths if "frozen" in p.name or "frozen" in p.parent.name)
    gone.unlink()
    session = sa.run(config, tmp_path, False, 1, 2, 0)
    assert session["chunks"] == 1 and session["curves"] == 34 and session["finished"]
    assert len(list(tmp_path.glob("session_*.json"))) == 2 and not list(tmp_path.glob("*.part"))
    again = dict(np.load(gone))
    assert np.array_equal(again["converged"], first[gone]["converged"])
    # another grid (each device's own), so close and not equal
    close = np.abs(again["targets"] - first[gone]["targets"])
    assert np.nanmax(close) < 5e-3
    with pytest.raises(SystemExit, match="another study"):
        sa.run(sa.config_of(1, 4, 34), tmp_path, True, 1, 34, 0)

    report = sa.analyse(tmp_path, 100)
    assert {row["kind"] for row in report["cases"].values()} == {"none", "frozen", "free"}
    for name, by_target in report["control_ST_of_x_ion"].items():
        assert "frozen" not in name
        for index, _ in by_target.values():
            assert index < 1e-8


def test_a_session_cut_short_leaves_its_commit_and_seconds(tmp_path, monkeypatch) -> None:
    """The commit is the one at the start, also where the checkout changes during the run, and a
    run that ends in an error has written its session, not finished."""
    commits = iter(["at the start", "later"])
    monkeypatch.setattr(sa, "machine", lambda gpu: {"commit": next(commits)})

    def fails(*args) -> dict:
        raise RuntimeError("out of memory")

    monkeypatch.setattr(sa, "solve_chunk", fails)
    with pytest.raises(RuntimeError, match="out of memory"):
        sa.run(sa.config_of(1, 2, 34), tmp_path, True, 1, 34, 0)
    (file,) = tmp_path.glob("session_*.json")
    session = sa.json.loads(file.read_text())
    assert session["commit"] == "at the start"
    assert not session["finished"] and session["chunks"] == 0


def test_the_shares_of_a_run_are_every_chunk_once(tmp_path) -> None:
    """Also where the first share has begun before the second looks what there is to do."""
    config = sa.config_of(1, 8, 34)
    names = [(c["name"], k) for c, k in sa.chunks(config, tmp_path)[0]]
    first = [(c["name"], k) for c, k in sa.chunks(config, tmp_path, (0, 2))[0]]
    done = tmp_path / first[0][0] / f"{first[0][1]:05d}.npz"
    done.parent.mkdir()
    done.touch()
    second = [(c["name"], k) for c, k in sa.chunks(config, tmp_path, (1, 2))[0]]
    assert len(names) == 24 and sorted(first + second) == sorted(names)
    assert len(sa.chunks(config, tmp_path, (0, 2))[0]) == len(first) - 1


def test_stage_3_covers_the_densities_where_the_indices_change() -> None:
    """Twelve densities over stage 2's range, nine of them up to 2.5e23 m⁻³; 50 cases."""
    densities = np.array(sa.STAGES[3]["densities"])
    assert densities.size == 12 and (np.diff(densities) > 0).all()
    assert (densities[0], densities[-1]) == (sa.DENSITIES_10[0], sa.DENSITIES_10[-1])
    assert (densities <= 2.5e23).sum() == 9
    assert len(sa.cases(sa.STAGES[3])) == 50
