"""Two versions of jaxdd against each other on one GPU: speed, and whether the results agree.

    git archive --prefix=base/ v0.7.3 src | tar -x -C /tmp      # the base version's src
    python validation/ab.py /tmp/base/src [ROUNDS] [BATCHES] [SECONDS]
    python validation/ab.py /tmp/base/src 2 16384,4096 10       # the defaults, an A100

Every measurement is a process of its own that imports one version (`base`, or `new`, this
repository's `src`), in the order base new new base of each round, so that a drift of the machine
falls on both. Measured: J-V curves of `validation/bench.py`'s devices at each batch size, and
the transients `traps` of `validation/transient_bench.py` at the smallest one. Each is timed from
the third call on (docs/hardware.md), over SECONDS or more. On the first GPU only.

Printed: every measurement; per workload the medians, new against base with its range over the
rounds' pairs, and the largest difference of the currents (each curve's of its largest current).
"""

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
#: Different devices of a batch; a larger one repeats them.
UNIQUE = 1024


def timed(call, seconds: float) -> tuple[float, object]:
    """Calls per second from the third call on, over `seconds` or more, and the last result."""
    for _ in range(2):
        out = call()
    calls, start = 0, time.perf_counter()
    while (spent := time.perf_counter() - start) < seconds or calls < 2:
        out = call()
        calls += 1
    return calls / spent, out


def one(src: str, batches: list[int], seconds: float, out: str) -> None:
    """One version's measurements, in this process: rates and currents to the file `out`."""
    sys.path[:0] = [src, str(ROOT / "validation")]
    import jax

    import jaxdd

    assert Path(jaxdd.__file__).is_relative_to(src), jaxdd.__file__
    from bench import V, variants
    from transient_bench import DATA, WORKLOADS, variant_setups

    from jaxdd.batch import prepare, solve_batch
    from jaxdd.device import build_device
    from jaxdd.simss_input import read_setup, read_tvg
    from jaxdd.transient import solve_transient

    def batch_of(devices, n):
        return prepare([devices[k % len(devices)] for k in range(n)])

    gpu = jax.devices()[0]
    print(f"  JAX {jax.__version__} on {gpu.device_kind}", flush=True)
    save = {}

    def measure(name, n, call):
        rate, (J, ok) = timed(call, seconds)
        save[f"rate {name}"], save[f"J {name}"] = rate * n, J[:UNIQUE]
        print(f"  {name}: {rate * n:.1f} /s, converged {ok.mean():.6f}", flush=True)

    devices = variants(min(UNIQUE, max(batches)))
    for n in batches:
        batch = batch_of(devices, n)

        def curves(batch=batch):
            J, ok, _ = solve_batch(batch, V)
            return np.asarray(J), np.asarray(ok)

        measure(f"J-V curves, batch {n}", n, curves)
    n = min(batches)
    case = WORKLOADS["traps"]
    batch = batch_of([build_device(s) for s in variant_setups(case, min(UNIQUE, n))], n)
    tvg = read_tvg(read_setup(DATA / case / "simulation_setup.txt"))

    def transients():
        r = solve_transient(batch, tvg, bernoulli_name="simss")
        return np.asarray(r.J_ext), np.asarray(r.converged)

    measure(f"transients, batch {n}", n, transients)
    np.savez(out, **save)


def main(base: str, rounds: int = 2, batches: str = "16384,4096", seconds: float = 10.0) -> int:
    sources = {"base": str(Path(base).resolve()), "new": str(ROOT / "src")}
    for name, src in sources.items():
        if not (Path(src) / "jaxdd").is_dir():
            print(f"{name}: no jaxdd in {src}")
            return 1
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    runs = {"base": [], "new": []}
    with tempfile.TemporaryDirectory() as tmp:
        # Compiled once per version: the later processes load it.
        env["JAX_COMPILATION_CACHE_DIR"] = str(Path(tmp) / "cache")
        order = ["base", "new", "new", "base"] * rounds
        for k, name in enumerate(order):
            print(f"{k + 1}/{len(order)} {name}", flush=True)
            out = str(Path(tmp) / f"{k}.npz")
            args = [sys.executable, __file__, "--one", sources[name], batches, str(seconds), out]
            if subprocess.run(args, env=env).returncode:
                print(f"!! {name} failed")
                return 1
            runs[name].append(dict(np.load(out)))
    print("\nworkload: base, new (medians), new / base [range over the pairs], largest dJ / max J")
    for key in runs["base"][0]:
        if not key.startswith("rate "):
            continue
        a, b = (np.array([float(r[key]) for r in runs[name]]) for name in ("base", "new"))
        Ja, Jb = (runs[name][0]["J " + key[5:]] for name in ("base", "new"))
        gap = np.abs(Ja - Jb) / np.max(np.abs(Ja), axis=1, keepdims=True)
        ratio = b / a
        change = f"{np.median(b) / np.median(a) - 1:+.1%}"
        span = f"[{ratio.min() - 1:+.1%}, {ratio.max() - 1:+.1%}]"
        print(f"{key[5:]}: {np.median(a):.1f}, {np.median(b):.1f}, {change} {span}, "
              f"{np.nanmax(gap):.1e}")  # fmt: skip
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--one"]:
        src, batches, seconds, out = sys.argv[2:]
        one(src, [int(b) for b in batches.split(",")], float(seconds), out)
    elif len(sys.argv) < 2:
        sys.exit(__doc__)
    else:
        a = sys.argv[1:]
        sys.exit(main(a[0], *(f(x) for f, x in zip((int, str, float), a[1:], strict=False))))
