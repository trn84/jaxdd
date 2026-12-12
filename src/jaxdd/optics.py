"""The generation profile by the transfer-matrix method: SIMsalabim 5.36's `TransferMatrix` unit
(`genProfile = calc`), after Pettersson, Roman and Inganäs (J. Appl. Phys. 86, 487 (1999)).

Light enters from a substrate (glass, semi-infinite on its far side, its own front reflection
`R_glass` counted incoherently), passes a transparent electrode (`L_TCO`, may be 0), the device's
layers and a back electrode (`L_BE`). For each wavelength on a 1 nm grid the optical field at every
grid point of the device follows from 2×2 interface and layer matrices; the generation is

    G(x) = Σ_λ Δλ · α(x, λ) · n(x, λ) · AM(λ) · |E(x, λ)|² · λ / (h·c),    α = 4π·k/λ.

The refractive indices and the spectrum are read once and interpolated onto the wavelengths
(`optical_data`, NumPy); the profile on the grid (`generation`) runs in NumPy or `jax.numpy`, and in
JAX it is differentiable in the layers' thicknesses, which move both the grid and the optics.

jaxdd's own: each device layer's n,k may be shifted in photon energy by its `dE_nk` (eV; positive
moves the absorption edge to higher energy), `n(λ) = n_data(λ')` with `λ'` the wavelength of the
photon energy `h·c/λ − dE_nk`. The layers' tables are kept for it (`optical_data`) and
interpolated at `λ'` in NumPy or `jax.numpy` (`shifted_indices`), so that in JAX the profile is
differentiable in the shifts too. A zero shift gives `λ' = λ` exactly, and the stored n,k to the
bit.

Also jaxdd's own: layers that are in the optical stack and not in the device, between the TCO
and the first layer (`nkFront`, `L_front`) and between the last layer and the back electrode
(`nkBack`, `L_back`), their thicknesses differentiable as the layers' are; the spectrum on the
wavelengths as an argument (`generation`'s `spectrum`), so that devices under different light
share their structure; a factor on each device layer's `k` (`k_scale`); and what each layer of
the stack absorbs per wavelength, with the reflection (`absorptance`).

SIMsalabim evaluates the field on its own grid extended by uniform 1 nm grids in the two
electrodes; the field at a point depends on that point alone, so only the device's points are
computed here. Its linear interpolation takes the two data points left of the bracketing interval
(docs/differences.md); on data at whole nanometres, as all of SIMsalabim's files are, that is the
plain interpolation used here.
"""

from __future__ import annotations

import io

import numpy as np

from jaxdd.constants import Q

__all__ = ["LAMBDA_STEP", "absorptance", "generation", "optical_data", "shifted_indices",
           "shifted_wavelengths", "spectrum_on"]  # fmt: skip

#: SIMsalabim's `lambdaStep` and `minDeltaLambda` (m), and its `h` and `c`.
LAMBDA_STEP = 1e-9
MIN_DELTA_LAMBDA = 0.5e-9
H_PLANCK = 6.62606957e-34
C_LIGHT = 2.99792458e8
#: `h·c/q` (eV m): a photon's energy in eV is `HC_Q/λ`.
HC_Q = H_PLANCK * C_LIGHT / Q


def _table(text: str, columns: int) -> np.ndarray:
    """A whitespace table with one header line."""
    data = np.loadtxt(io.StringIO(text), skiprows=1, ndmin=2)
    if data.shape[1] < columns:
        raise ValueError(f"expected {columns} columns, got {data.shape[1]}")
    return data[:, :columns]


def _interpolate(x0: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Linear, extrapolated linearly beyond either end (SIMsalabim's `InterExtraPolation` with
    full extrapolation, on data whose points the wavelengths hit)."""
    inside = np.interp(x0, x, y)
    lo, hi = x0 < x[0], x0 > x[-1]
    inside[lo] = y[0] + (y[1] - y[0]) / (x[1] - x[0]) * (x0[lo] - x[0])
    inside[hi] = y[-1] + (y[-1] - y[-2]) / (x[-1] - x[-2]) * (x0[hi] - x[-1])
    return inside


def _interpolate_xp(x0, x: np.ndarray, y: np.ndarray, xp=np):
    """`_interpolate` in NumPy or `jax.numpy`, at wavelengths `x0` that may be traced: in the
    interval `x[j] ≤ x0 < x[j+1]`, beyond either end along the first or the last interval, as
    `slope·(x0 − x[j]) + y[j]`, NumPy's own expression, so that on a data point it gives the
    point's value to the bit; differentiable in `x0` between the points."""
    slope = (y[1:] - y[:-1]) / (x[1:] - x[:-1])
    j = xp.clip(xp.searchsorted(x, x0, side="right") - 1, 0, len(x) - 1)
    return xp.take(slope, xp.minimum(j, len(x) - 2)) * (x0 - xp.take(x, j)) + xp.take(y, j)


def _wavelengths(lambda_min: float, lambda_max: float) -> np.ndarray:
    """SIMsalabim's: `lambda_min + k·Δλ`, each rounded to 7 significant digits (`%.6e`)."""
    if lambda_min == lambda_max:
        return np.array([lambda_min])
    count = round((lambda_max - lambda_min) / LAMBDA_STEP) + 1
    return np.array([float(f"{lambda_min + k * LAMBDA_STEP:.6e}") for k in range(count)])


def _nk_table(text: str, name: str) -> np.ndarray:
    """An n,k file's table: wavelength (m), n, k."""
    data = _table(text, 3)
    if np.any(np.diff(data[:, 0]) < 0.999 * MIN_DELTA_LAMBDA):
        raise ValueError(f"{name}: wavelengths closer than {MIN_DELTA_LAMBDA} m")
    return data


def _nk(data: np.ndarray, lambdas: np.ndarray) -> np.ndarray:
    return _interpolate(lambdas, data[:, 0], data[:, 1]) + 1j * _interpolate(
        lambdas, data[:, 0], data[:, 2]
    )


def spectrum_on(text: str, lambdas: np.ndarray, name: str = "spectrum") -> np.ndarray:
    """A spectrum file's irradiance (a header, then wavelength in m and W m⁻² per m of
    wavelength) on the wavelengths `lambdas`, interpolated as SIMsalabim's."""
    spectrum = _table(text, 2)
    if np.any(np.diff(spectrum[:, 0]) < 0.999 * MIN_DELTA_LAMBDA):
        raise ValueError(f"{name}: wavelengths closer than {MIN_DELTA_LAMBDA} m")
    return _interpolate(lambdas, spectrum[:, 0], spectrum[:, 1])


def shifted_wavelengths(lambdas, dE):
    """The wavelengths `λ'` whose photon energy is that of `lambdas` less `dE` (eV),
    `λ' = λ/(1 − dE·λ/(h·c/q))`: `λ` itself for `dE = 0`. Finite and positive for `dE` below
    the photon energy of the longest wavelength."""
    return lambdas / (1 - dE * lambdas / HC_Q)


def shifted_indices(optics: dict, dE, xp=np, k_scale=None):
    """The stack's complex refractive index (`optical_data`'s `n`) with each device layer's n,k
    shifted in photon energy by its `dE` (eV, over the layers): `n(λ) = n_data(λ')`
    (`shifted_wavelengths`), the layer's table interpolated linearly at `λ'` and beyond either
    end extrapolated along its first or last interval, as on the wavelengths; and, with
    `k_scale` (over the layers), its `k` multiplied by the layer's factor. The TCO, the
    optical-only layers and the back electrode keep theirs. Differentiable in `dE` in JAX, on a
    data point (with data on the wavelengths, every `λ'` at a zero shift) for an increasing
    shift, and in `k_scale`; a zero shift without a factor gives `optics["n"]` to the bit."""
    lambdas, n = optics["lambdas"], optics["n"]
    first = optics["first"]
    rows = [n[j] for j in range(first)]
    for k, data in enumerate(optics["nk"]):
        lam = shifted_wavelengths(lambdas, dE[k])
        kappa = _interpolate_xp(lam, data[:, 0], data[:, 2], xp)
        if k_scale is not None:
            kappa = k_scale[k] * kappa
        rows.append(_interpolate_xp(lam, data[:, 0], data[:, 1], xp) + 1j * kappa)
    rows += [n[j] for j in range(first + len(optics["nk"]), len(n))]
    return xp.stack(rows)


def _optical_layers(setup, files: str, thicknesses: str) -> tuple[list[str], np.ndarray]:
    """jaxdd's layers of the optical stack that are not layers of the device: the n,k files
    `files` names (one or several, separated by blanks or commas; `none` or absent for none)
    and as many `thicknesses` (m, zero or more)."""

    def items(name):
        found = setup.raw.get(name, "").replace(",", " ").split()
        return [] if [v.lower() for v in found] == ["none"] else found

    names, L = items(files), [float(v) for v in items(thicknesses)]
    if len(names) != len(L):
        raise ValueError(f"{files} names {len(names)} n,k files, {thicknesses} gives {len(L)} "
                         "thicknesses")  # fmt: skip
    if any(v < 0 for v in L):
        raise ValueError(f"{thicknesses} must not be negative, got {L}")
    return names, np.array(L)


def optical_data(setup, layers) -> dict:
    """What the profile needs that the thicknesses do not change: the wavelengths, the complex
    refractive index of the substrate, the TCO (if `L_TCO` > 0), every layer and the back electrode
    on them, the spectrum, the substrate's reflection, and the electrodes' thicknesses; and each
    device layer's n,k table as read (`nk`: wavelength, n, k), for a shift in photon energy
    (`shifted_indices`). `setup` a `simss_input.Setup`, its files read with `Setup.read`.

    jaxdd's optical-only layers (`nkFront` with `L_front` between the TCO and the first layer,
    `nkBack` with `L_back` between the last layer and the back electrode, each in the stack's
    order) are rows of `n` before and after the device's layers; `first` is the row of the
    device's first layer, `L_front` and `L_back` the setup's thicknesses (empty without)."""
    f = setup.f
    if f("L_TCO") < 0 or f("L_BE") <= 0:
        raise ValueError("L_TCO must not be negative and L_BE must be positive")
    if f("lambda_min") <= 0 or f("lambda_min") > f("lambda_max"):
        raise ValueError("0 < lambda_min <= lambda_max is required")
    lambdas = _wavelengths(f("lambda_min"), f("lambda_max"))

    def table(file: str) -> np.ndarray:
        return _nk_table(setup.read(file), file)

    def nk(file: str) -> np.ndarray:
        return _nk(table(file), lambdas)

    n_sub = nk(setup.raw["nkSubstrate"])
    tables = tuple(table(ly.raw["nkLayer"]) for ly in layers)
    stack = [_nk(data, lambdas) for data in tables]
    tco = f("L_TCO") > 0
    front, L_front = _optical_layers(setup, "nkFront", "L_front")
    back, L_back = _optical_layers(setup, "nkBack", "L_back")
    n = np.stack(([nk(setup.raw["nkTCO"])] if tco else []) + [nk(file) for file in front] + stack
                 + [nk(file) for file in back] + [nk(setup.raw["nkBE"])])  # fmt: skip
    AM = spectrum_on(setup.read(setup.raw["spectrum"]), lambdas)
    # The glass's front reflection; SIMsalabim sets it to 0 for n = 1 exactly.
    R_glass = np.where(n_sub == 1.0, 0.0, np.abs(((1 - n_sub) / (1 + n_sub)) ** 2))
    return {"lambdas": lambdas, "n_sub": n_sub, "n": n, "AM": AM, "R_glass": R_glass,
            "L_TCO": f("L_TCO") if tco else None, "L_BE": f("L_BE"), "nk": tables,
            "first": (1 if tco else 0) + len(front), "L_front": L_front,
            "L_back": L_back}  # fmt: skip


def _interface(n1, n2):
    """`I` of an interface from medium 1 to 2 (… × K), as `(a, b, c, d)` of [[a, b], [c, d]]."""
    t = 2 * n1 / (n1 + n2)
    r = (n1 - n2) / (n1 + n2)
    return 1 / t, r / t, r / t, 1 / t


def _layer(xi, d, xp):
    phase = xi * d
    zero = xp.zeros_like(phase)
    return xp.exp(-1j * phase), zero, zero, xp.exp(1j * phase)


def _product(m1, m2):
    a, b, c, d = m1
    e, f, g, h = m2
    return a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h


def _eye(like, xp):
    one, zero = xp.ones_like(like), xp.zeros_like(like)
    return one, zero, zero, one


def _media(n_sub, n, lambdas, AM, xp):
    """What the profile takes of the stack's indices `n`: the interfaces from the substrate on
    (`_interface`; `[j + 1]` from medium j to j + 1), each medium's `ξ = 2π·n/λ`, and its
    generation's weight per wavelength, `Δλ·α·n·AM·λ/(h·c)`."""
    alpha = 4 * np.pi * xp.imag(n) / lambdas
    weight = LAMBDA_STEP * alpha * xp.real(n) * AM * lambdas / (H_PLANCK * C_LIGHT)
    return ([_interface(n_sub, n[0])] + [_interface(n[j], n[j + 1]) for j in range(len(n) - 1)],
            [2 * np.pi * n[j] / lambdas for j in range(len(n))], weight)  # fmt: skip


def _each(values) -> list:
    return [values[k] for k in range(len(values))]


def _stack(optics: dict, n, thicknesses, xp, front=None, back=None, spectrum=None):
    """The whole stack for the indices `n` (substrate | TCO | optical-only layers | the device's
    layers | optical-only layers | back electrode): the media's interfaces, `ξ` and weights
    (`_media`, with `spectrum` or the stored one), their thicknesses `d`, the stack's
    matrix `S`, its reflection `R` seen from the substrate, and the amplitude `T` that enters
    it, the substrate's front reflection counted incoherently. `front` and `back`: the
    optical-only layers' thicknesses, the setup's without."""
    own = np if isinstance(n, np.ndarray) else xp
    faces, xis, weight = _media(optics["n_sub"], n, optics["lambdas"], optics["AM"], own)
    if spectrum is not None:
        given = _media(optics["n_sub"], n, optics["lambdas"], spectrum, own)[2]
        if xp is np:
            weight = given
        else:  # the setup's spectrum, traced: the stored weights, and the derivatives in it
            import jax

            weight = xp.where(xp.all(spectrum == optics["AM"]),
                              weight + (given - jax.lax.stop_gradient(given)), given)  # fmt: skip
    tco = optics["L_TCO"] is not None
    d = (([optics["L_TCO"]] if tco else [])
         + _each(optics["L_front"] if front is None else front) + list(thicknesses)
         + _each(optics["L_back"] if back is None else back) + [optics["L_BE"]])  # fmt: skip
    count = len(d)
    if count != len(xis):
        raise ValueError(f"the optical stack has {len(xis)} media, the thicknesses give {count}")

    S = faces[0]
    for j in range(count - 1):
        S = _product(S, _product(_layer(xis[j], d[j], xp), faces[j + 1]))
    R = xp.abs(S[2] / S[0]) ** 2
    T = xp.abs(2 / (1 + optics["n_sub"])) / xp.real(xp.sqrt(1 - optics["R_glass"] * R))
    return faces, xis, weight, d, S, R, T


def _coefficients(optics: dict, faces, xis, d, T, m: int, xp):
    """The field in the stack's medium `m` (`Calc_E`): its `ξ`, its thickness and the forward
    and the backward wave's amplitude at its right side, from `S'` up to its left side and
    `S''` from its right side on."""
    count = len(d)
    Sp = faces[0]
    for j in range(1, m + 1):
        Sp = _product(Sp, _product(_layer(xis[j - 1], d[j - 1], xp), faces[j]))
    Spp = _eye(optics["n"][0], xp)
    for j in range(m, count - 1):
        Spp = _product(Spp, _product(faces[j + 1], _layer(xis[j + 1], d[j + 1], xp)))
    xi = xis[m]
    dm = d[m]
    denom = Sp[0] * Spp[0] * xp.exp(-1j * xi * dm) + Sp[1] * Spp[2] * xp.exp(1j * xi * dm)
    return xi, dm, T * Spp[0] / denom, T * Spp[2] / denom


def _rows(optics: dict, n, thicknesses, xp, front=None, back=None, spectrum=None):
    """For each device layer, the field's coefficients over the wavelengths (`Calc_E`): its
    start, `ξ`, thickness, the forward and the backward wave's amplitude and its index in the
    stack; and the media's weights (`_media`), for the stack's indices `n`."""
    faces, xis, weight, d, _, _, T = _stack(optics, n, thicknesses, xp, front, back, spectrum)
    rows = []
    start = 0.0
    for k in range(len(thicknesses)):
        m = optics["first"] + k
        rows.append((start, *_coefficients(optics, faces, xis, d, T, m, xp), m))
        start = start + thicknesses[k]
    return rows, weight


def _known(value, neutral, xp) -> bool:
    """Whether an argument is known to hold its neutral value: not given, or (not traced)
    equal to it everywhere."""
    if value is None:
        return True
    if xp is not np:
        import jax

        if isinstance(value, jax.core.Tracer):
            return False
    return bool(np.all(np.asarray(value) == neutral))


def generation(optics: dict, x, lid, thicknesses, layer_gen, xp=np, dE=None, front=None,
               back=None, spectrum=None, k_scale=None):  # fmt: skip
    """The generation profile (m⁻³ s⁻¹) at the device's grid points `x` (layer `lid` of each),
    for the layers' `thicknesses`: SIMsalabim's `Calc_E` and `Calc_Generation_Rate`; zero in a
    layer with `layerGen = 0`. With `dE` (eV, over the layers) each layer's n,k shifted in
    photon energy by it, with `k_scale` (over the layers) its `k` multiplied by it
    (`shifted_indices`). Where every shift is zero and every factor 1 the profile is that of
    the stored indices: shifts and factors known to be so are not used (and the derivatives in
    the thicknesses are the stored ones' to the bit); traced ones (in JAX) give the field's
    coefficients from both indices and the stored ones' taken (`jax.numpy`'s complex division
    may differ from NumPy's in the last bit), with the derivatives in the shifts and factors of
    the changed ones, whose thicknesses and spectrum are then held constant (the derivatives in
    the thicknesses the stored ones' to round-off: another graph, which XLA may fuse otherwise).

    `front`, `back`: the thicknesses of the optical-only layers (`optical_data`), the setup's
    without; differentiable as the layers' are. `spectrum`: the spectral irradiance on
    `optics["lambdas"]` (W m⁻² per m of wavelength) in place of the setup's (`optics["AM"]`);
    the profile is linear in it. The setup's own gives the stored weights' profile to the bit,
    traced or not (a traced one equal to it takes their values and its own derivatives)."""
    dE = None if _known(dE, 0, xp) else dE
    k_scale = None if _known(k_scale, 1, xp) else k_scale
    if spectrum is not None and _known(spectrum, optics["AM"], xp):
        spectrum = None  # the setup's own: the stored weights
    rows, weight = _rows(optics, optics["n"], thicknesses, xp, front, back, spectrum)
    changed = dE is not None or k_scale is not None
    shift = np.zeros(len(optics["nk"])) if dE is None else dE
    if changed and xp is np:
        rows, weight = _rows(optics, shifted_indices(optics, shift, np, k_scale), thicknesses, np,
                             front, back, spectrum)  # fmt: skip
    elif changed:
        import jax

        zero = xp.asarray(True)
        if dE is not None:
            zero = zero & xp.all(dE == 0)
        if k_scale is not None:
            zero = zero & xp.all(k_scale == 1)
        sg = jax.lax.stop_gradient

        def pick(s, t):  # at zero shift the stored value and its derivatives, plus t's in dE
            return xp.where(zero, s + (t - sg(t)), t)

        def hold(v):  # at zero shift t's derivatives in dE and k_scale only
            return None if v is None else xp.where(zero, sg(xp.asarray(v)), v)

        held = [xp.where(zero, sg(d), d) for d in thicknesses]
        moved, moved_weight = _rows(optics, shifted_indices(optics, shift, xp, k_scale), held, xp,
                                    hold(front), hold(back), hold(spectrum))  # fmt: skip
        weight = pick(weight, moved_weight)
        rows = [
            (s, pick(xi, xi_t), dm, pick(a, a_t), pick(b, b_t), m)
            for (s, xi, dm, a, b, m), (_, xi_t, _, a_t, b_t, _) in zip(rows, moved, strict=True)
        ]

    # E at each point from its own layer's row.
    def field(row, xs):
        s, xi, dm, a, b, _ = row
        rel = (xs - s)[:, None]
        return a * xp.exp(-1j * xi * (dm - rel)) + b * xp.exp(1j * xi * (dm - rel))

    G = xp.zeros_like(x)
    for k, row in enumerate(rows):
        E2 = xp.abs(field(row, x)) ** 2
        Gk = xp.sum(weight[row[5]] * E2, axis=1)
        G = xp.where((lid == k) & bool(layer_gen[k]), Gk, G)
    return G


def absorptance(optics: dict, thicknesses, xp=np, dE=None, front=None, back=None, k_scale=None):
    """What the stack does with the photons that fall on the substrate, per wavelength
    (`optics["lambdas"]`), as fractions of them: `R` reflected (the substrate's front and the
    stack behind it, the substrate's two sides incoherent), `A` absorbed in each layer of the
    stack before the back electrode (layers × wavelengths, in the stack's order: the TCO if
    there is one, the front's optical-only layers, the device's layers, the back's), `layers`
    the device's layers' rows of it, and `BE` what enters the back electrode. They sum to 1
    where the substrate does not absorb (`k = 0`, as a semi-infinite one must).

    A layer's absorbed fraction is the integral over it of `α·n·|E|²`, taken in closed form
    from the two waves' amplitudes, so the spectrum's photon flux times a device layer's
    fraction, summed over the wavelengths, is the integral of `generation` over that layer
    (with `layerGen = 1`). `thicknesses`, `dE`, `front`, `back`, `k_scale` as `generation`'s;
    differentiable in them in JAX (`xp=jax.numpy`)."""
    n = optics["n"]
    if not (_known(dE, 0, xp) and _known(k_scale, 1, xp)):
        shift = np.zeros(len(optics["nk"])) if dE is None else dE
        n = shifted_indices(optics, shift, xp, k_scale)
    faces, xis, _, d, S, R, T = _stack(optics, n, thicknesses, xp, front, back)
    absorbed = []
    for m in range(len(d) - 1):
        xi, dm, a, b = _coefficients(optics, faces, xis, d, T, m, xp)
        beta, kappa = xp.real(xi), xp.imag(xi)
        # α·∫|E|² over the layer, E = a·e^(−iξu) + b·e^(iξu) at the distance u from its right
        # side, α = 2κ: the two waves and their interference.
        waves = xp.abs(a) ** 2 * xp.expm1(2 * kappa * dm) - xp.abs(b) ** 2 * xp.expm1(
            -2 * kappa * dm)  # fmt: skip
        cross = 2 * kappa * xp.real(a * xp.conj(b) * (1 - xp.exp(-2j * beta * dm)) / (1j * beta))
        absorbed.append(xp.real(n[m]) * (waves + cross))
    A = xp.stack(absorbed)
    Rg = optics["R_glass"]
    first = optics["first"]
    return {"R": (Rg + R - 2 * Rg * R) / (1 - Rg * R), "A": A,
            "layers": A[first : first + len(optics["nk"])],
            "BE": xp.real(n[-1]) * T**2 / xp.abs(S[0]) ** 2}  # fmt: skip
