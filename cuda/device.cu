// A device's numbers as `transient.py` packs them, for the kernels of transients and of impedances, and
// what both take from them: the ions' regions, an elimination by blocks, rates in the field, contacts.
#define NI (ION_A + ION_C)              // the mobile species: anions and then cations, where there are any
#define NU (3 + NI)
#define M_(r_, c_) M[(r_) * NU + (c_)]
#if NI
#define Z(s_) (ION_A && (s_) == 0 ? 1 : -1)   // ln(density) = h + Z v: an anion as an electron, a cation as a hole
#define SPECIES _Pragma("unroll") for (int s_ = 0; s_ < NI; ++s_)
#define IN(ion_, s_) ((ion_) >> 8 * (s_) & 1)      // the point is in a region of the species,
#define ON(ion_, s_) ((ion_) >> 8 * (s_) & 2)      // so is the next one: ions flow between them
#define REGION(ion_, s_) ((ion_) >> (8 * (s_) + 2) & 63)
#endif
struct Seg {           // a run of points with one material; point i's own values and its right edge's
  double on, op;       // offset_n/V_T - ln N0, offset_p/V_T + ln N0
  float mun, mup;      // mobilities of the edge i -> i+1, in the unit of the rows
  float eps;           // 2 eps V_T / (q N0 L^2)
  float kd, ni2, dop;  // direct recombination, the fixed charge (acceptors positive)
  int end, ion;        // the last point of the run; its regions of mobile ions, and from bit 16 on
                       // the interface with traps after it, counted from 1
#if NI
  float mui[2], ks[2];                 // ks: N0 over the density of the ions' sites, 0 without a bound
#endif
#if STAT
  double lnc;          // ln(N_c/N0)
#endif
};
struct More {          // the same run's rates that follow the field, and Auger's (FIELD)
  float gn, gp;        // ln(mobility) by the root of the potential's step over the interval
  float an, ap;        // Auger's coefficients
  float kln, klp;      // Langevin's rate, each carrier's part at zero field; its field: of the interval
  float before;        // after the point, or before it (1)
  float P0, lb, cb, cE, on;            // Braun: the share free at once, ln(k_d/k_f) over ln k_direct,
                       // b by the potential's step over both intervals, the binding energy, 1 where he holds
  int tab, pad;        // his table
};
struct DMore { float gn, gp, an, ap, kln, klp, P0, lb, cb, cE; };
struct Reg {           // a region of one species: a density alike in it with its number, and the logarithm
  double lc;
  float cref, tot;     // the number in N0 L
  float wl, wr;        // what the points' volumes count more at its ends than the number does
  float rate;          // 1/dt of the start's first steps: the ions cross the region in about that time
  int first, last, contact;            // points; 1: up to the left contact, 2: to the right one
};
struct Level { float cn, cp, cn0, cp0, nt, charged; };  // C_n N0, C_p N0, C_n n_t0, C_p p_t0; 1: a donor or acceptor, +-1
// A level at an interface: with the densities of both its points, k = 0 the left one's and 1 the right
// one's. e = C_n n_t0, c = C_p p_t0; nt per volume of each point
struct ILevel { float cn, cp, e[2], c[2], nt, charged; };
struct Dev {
  double v0, vL, dv;   // contacts at 0 V, in V_T; half the voltage's sign over V_T
  double lnL, lpL, lnR, lpR;          // ln n, ln p at the contacts, in N0
  double wl, wr, gp;   // the start's linear Fermi level: f = -w - v, g = w + gp + v
  double R, Gsh;       // series resistance, shunt's conductance
  float vol;           // L^2/2 in the unit of the rows
  float jn;            // the unit of the current, signed
  float floor;         // n_floor over N0
  float jscale;        // the current's scale (batch's J_scale) in its unit
  float S[4], both;    // the contacts' recombination velocities (electrons, holes; left, right) in the
  float gauge;         // unit of a mobility over an interval, < 0 infinite; 0: extraction alone has them. At a free
                       // end the surface's. `gauge`: which carrier is the majority at the last point, 1 electrons, 2 holes
  float per, pad;      // 1 over the sum of the intervals, which the grid leaves slightly off 1
  int first, count;    // its steps
};
// The derivatives in one parameter: of the fields above, _r relative to the field itself
struct DSeg {
  float on, op, mun_r, mup_r, eps_r, kd, ni2, dop;                 // with ions also mui_r[2]
#if STAT
  float lnc;
#endif
};
struct DLevel { float cn, cp, cn0, cp0, nt; };
struct DDev { float v0, vL, dv, lnL, lpL, lnR, lpR, R, Gsh, vol_r, jn_r, S_r[4]; };
struct DReg { float cref_r, tot_r, wl, wr; };
struct DILevel { float cn, cp, e[2], c[2], nt; };
#if NI
struct DSegIon : DSeg { float mui_r[2], ks_r[2]; };
#define DSeg DSegIon
#endif
// Free ends (FREE: 1 the left, 2 the right one): nothing flows over the end's interval, the end point's volume
// reaches to the surface, whose states recombine. Poisson's equation is then in flux form everywhere.
#define DEAD(i_) (((FREE & 1) && (i_) == 0) || ((FREE & 2) && (i_) == NP))
#define LEFT(i_) ((FREE & 1) && (i_) == 1 ? real(2) : real(1))     // what a point has of the interval before it, in halves
#define RIGHT(i_) ((FREE & 2) && (i_) == NP ? real(2) : real(1))   // and of the one after it
#define SURFACE(k_) ((FREE >> ((k_) >> 1)) & 1)                    // S[k_] is a free surface's
#ifndef LIGHTS
#define LIGHTS 1                        // the generation profiles, each with its own factor by step
#endif
#if LIGHTS > 1
struct Step { double t, V; float G; int flags; float G2, none; };
#define LIT(at_) ((at_).G + (at_).G2)
INL real made_by(const float* G, const Step& at) { return G[0] * at.G + G[NP + 2] * at.G2; }
#else
struct Step { double t, V; float G; int flags; };
#define LIT(at_) (at_).G
INL real made_by(const float* G, const Step& at) { return G[0] * at.G; }
#endif
// flags: OC, RELATIVE to the last open circuit's voltage, JUMP
enum { OC = 1, RELATIVE = 2, JUMP = 4, FROZEN = 8 };                 // JUMP: light or voltage not as the step before goes on
// m X = z, m eliminated from the unknowns f, g, the ions, v in this order
template <class T> INL void factor(T m[NU][NU], T low[NU][NU], T* inv) {
#pragma unroll
  for (int a = 0; a < NU; ++a) {
    const int k = (a + 1) % NU;
    inv[k] = real(1) / m[k][k];
#pragma unroll
    for (int b = a + 1; b < NU; ++b) {
      const int r = (b + 1) % NU;
      low[r][k] = m[r][k] * inv[k];
#pragma unroll
      for (int c = a + 1; c < NU; ++c) m[r][(c + 1) % NU] -= low[r][k] * m[k][(c + 1) % NU];
    }
  }
}
template <class T> INL void apply(T m[NU][NU], T low[NU][NU], T* inv, T* z) {  // z becomes X
#pragma unroll
  for (int a = 0; a < NU; ++a)
#pragma unroll
    for (int b = 0; b < a; ++b) z[(a + 1) % NU] -= low[(a + 1) % NU][(b + 1) % NU] * z[(b + 1) % NU];
#pragma unroll
  for (int a = NU - 1; a >= 0; --a) {
    const int k = (a + 1) % NU;
#pragma unroll
    for (int b = a + 1; b < NU; ++b) z[k] -= m[k][(b + 1) % NU] * z[(b + 1) % NU];
    z[k] *= inv[k];
  }
}

// Another statistics than Boltzmann's, n = N_c F(eta) (STAT 1: Blakemore's, 2: Fermi and Dirac's of order
// 1/2, TeSCA's formula). f and g are then the quasi-Fermi logarithms themselves, ln n + w - v - o with
// the excess potential w = eta - ln F(eta): the density follows from them, never they from a density.
// A flux has the step of w beside the potential's, and the densities at which a rate vanishes e^-w.
// s = d ln n/d eta, u = 1 - s
struct Band { real w, g, s, u; };
#if STAT
#define SUM(X_) (X_).S
INL real fermi(real eta, real& s) {    // F(eta) e^(-eta or 0 above the pieces' limit)
  if (eta < real(1.6107)) {
    const real E = exp(eta), z = log1p(E), k = 1 + real(0.16) * z;
    s = (1 + real(0.32) * z) * E / ((1 + E) * k * z);
    return k * z / E;
  }
  const real a = exp(real(0.75) * log(eta)), z = a + log1p(exp(-a)), F = real(0.3258) - (real(0.0321) - real(0.7523) * z) * z;
  s = (real(1.5046) * z - real(0.0321)) * real(0.75) * a / (eta * (1 + exp(-a)) * F);
  return F;
}
INL Band band(double eta_) {
  const real eta = (real)fmin(fmax(eta_, -80.0), 80.0);
  Band b;
#if STAT == 1
  const real k = real(0.27) * exp(eta);
  b.s = b.g = 1 / (1 + k); b.u = k * b.g; b.w = log1p(k);
#else
  const real F = fermi(eta, b.s);
  b.w = eta < real(1.6107) ? -log(F) : eta - log(F);
  b.g = eta < real(1.6107) ? F : exp(-b.w); b.u = 1 - b.s;
#endif
  return b;
}
// 1 - n_old/n where eta was d less
INL real gone(double eta_, const Band& b, real d) {
#if STAT == 1
  const real e = expm1(clamp(d, 80));
  return b.s * e / (b.u + b.s * (e + 1));
#else
  const real eta = (real)fmin(fmax(eta_, -80.0), 80.0), old = eta - d;
  if (eta < real(1.6107) && old < real(1.6107)) {
    const real E = exp(eta), z = log1p(E), dz = log1p(E / (1 + E) * expm1(-d));
    return -dz * (1 + real(0.16) * (2 * z + dz)) / ((1 + real(0.16) * z) * z);
  }
  real s;
  const real F = fermi(eta, s) * (eta < real(1.6107) ? exp(eta) : real(1));
  if (eta < real(1.6107) || old < real(1.6107)) return 1 - fermi(old, s) * (old < real(1.6107) ? exp(old) : real(1)) / F;
  const real a = exp(real(0.75) * log(eta)), z = a + log1p(exp(-a)), da = a * expm1(real(0.75) * log1p(-d / eta));
  const real dz = log1p(expm1(da) / (1 + exp(-a)));
  return -dz * (real(0.7523) * (2 * z + dz) - real(0.0321)) / F;
#endif
}
// s less what it was where eta was d less
INL real bend(double eta_, const Band& b, real d) {
#if STAT == 1
  return -b.u * gone(eta_, b, d);
#else
  const real eta = (real)fmin(fmax(eta_, -80.0), 80.0);
  if (fabs(d) > real(0.03)) return b.s - band(eta_ - (double)d).s;
  const real at = eta - real(0.5) * d;                         // by the slope halfway
  if (at < real(1.6107)) {
    const real E = exp(at), z = log1p(E), p = E / (1 + E), l = 1 + real(0.32) * z, S = l * p / ((1 + real(0.16) * z) * z);
    return d * (E < real(0.01) ? E * (real(0.46213) * E - real(0.34)) : S * (real(0.32) * p / l + 1 - p - S));
  }
  const real a = exp(real(0.75) * log(at)), q = exp(-a), z = a + log1p(q), a1 = real(0.75) * a / at, z1 = a1 / (1 + q);
  const real l = real(1.5046) * z - real(0.0321), S = l * z1 / (real(0.3258) - (real(0.0321) - real(0.7523) * z) * z);
  return d * S * (real(1.5046) * z1 / l - real(0.25) / at + q * z1 - S);
#endif
}
#endif
#if STAT || SITES
// The sides of an interval, whose flux has the steps of eta in x: from the ends' own derivatives
INL void degenerate(const Band& l, const Band& r, Side& L, Side& R) {
  L.S = L.F * l.s + L.e * (r.s - l.s); L.o += l.u * (L.F - L.e); L.c -= L.e * r.u; L.e *= r.s;
  R.S = R.F * r.s + R.e * (r.s - l.s); R.c -= R.e * l.u; R.e *= l.s;
}
#endif
#if !STAT
#define SUM(X_) (X_).F
#endif

#if NI
// Mobile ions. With SITES (Fermi's integral of order -1) a density is e^eta/(1 + k e^eta), h the
// quasi-Fermi logarithm as the carriers' with another statistics: `Band` is the same, s = g the free
// sites' share. `gained`: 1 - n_old/n where eta was d less, `kept` the rest, `slope` what s was then
#if SITES
#define SUMQ(X_) (X_).S
INL Band filled(double eta, real ks) {
  const real k = ks * expd(eta);
  Band b;
  b.g = b.s = 1 / (1 + k); b.u = k * b.g; b.w = log1p(k);
  return b;
}
INL real kept(const Band& b, real d) { return 1 / (b.u + b.g * exp(clamp(d, 80))); }
INL real gained(const Band& b, real d) { return b.g * expm1(clamp(d, 80)) * kept(b, d); }
INL real slope(const Band& b, real d) { return b.g / (b.g + b.u * exp(clamp(-d, 80))); }
#else
#define SUMQ(X_) (X_).F
INL constexpr Band filled(double, real) { return {0, 1, 1, 0}; }
INL real kept(const Band&, real d) { return exp(-d); }
INL real gained(const Band&, real d) { return -expm1(-d); }
INL real slope(const Band&, real) { return 1; }
#endif
// The flux over an interval, over the density at its left end, x the potential's step for the ion and d
// that of h; `by`: the derivatives in ln ks at either end. DRIFT: the drift modified at a constant
// diffusivity, Boltzmann's flux of x/y and d/y with y = (step of eta)/(step of ln n), where `drift`
INL void flow(real x, real d, real g, const Band& l, const Band& r, bool alike, bool drift, Side& L, real* by) {
  Side R;
  by[0] = by[1] = 0;
#if !SITES
  edge(x, d, g, L, R);
#else
  const real t = clamp(x + d, 80), em = expm1(t);
  if (!DRIFT || !drift) {
    edge(x - (alike && fabs(t) < 1 ? log1p(l.u * em) : r.w - l.w), d, g, L, R);
    by[0] = l.u * (L.e - L.F); by[1] = -L.e * r.u;
    degenerate(l, r, L, R);
    return;
  }
#if DRIFT
  real iy, g0, g1, ln;                                         // 1/y and its logarithm's slopes in eta, less
  // n_r/n_l - 1: with hardly a site free the step of ln n is far below eta's, whose difference has none of it
  const real rise = l.g * em / (l.g + l.u * (em + 1));
  if (alike && fabs(t) < real(0.05)) {
    const real f = exp(real(0.5) * t), s = l.g / (l.g + l.u * f), u = 1 - s, k = u * (1 - 2 * u) * t * real(1.0 / 12);
    ln = log1p(rise);
    iy = fabs(t) < real(1e-4) ? s : ln / t; g1 = real(0.5) * u + k; g0 = k - real(0.5) * u;
    by[0] = -u;
  } else {
    ln = alike && rise > real(-0.5) ? log1p(rise) : x + d - (r.w - l.w);
    if (!alike && fabs(ln) < real(1e-5)) { iy = sqrt(l.g * r.g); g1 = real(0.25) * (l.u + r.u); g0 = -g1; by[0] = 2 * g0; }
    else { iy = ln / t; g1 = (iy - r.s) / ln; g0 = (iy - l.s) / ln; by[0] = l.u / ln; by[1] = -r.u / ln; }
  }
  edge(x * iy, d * iy, g, L, R);
  const real K = (L.c * d + L.e * x) * iy;
  by[0] = by[0] * K - L.F * l.u; by[1] *= K;
  L.S = L.F * l.s - K * (g1 - g0); L.o = L.o * iy + g0 * (L.F * ln - K); L.c = L.c * iy - K * g1; L.e = L.e * iy - K * g1;
#endif
#endif
}
#endif

#if FIELD
// ln(mobility) by the potential's step y over an interval, g sqrt(|y|/h), and its derivative in y, which
// as in the JAX solver ends at |y| = 4e-11
INL real rise_of(real g, real y, real ih, real& slope) {
  const real a = fabs(y), k = g * sqrt(ih);
  slope = (y > 0 ? real(0.5) : y < 0 ? real(-0.5) : real(0)) * k / sqrt(fmax(a, real(4e-11)));
  return k * sqrt(a);
}
#endif
#if NTAB
#define TAB 481                        // t = -80 ... 40 in steps of 1/4
// ln of Braun's Bessel factor, 1 + b + b^2/3 + ... = 2 I1(z)/z at z = sqrt(8 b), and its derivative
INL real bessel(real b, real& slope) {
  const real x = 2 * b;
  if (x < 20) {
    real f = 1, c = 1;
#pragma unroll
    for (int k = 1; k < 24; ++k) { c *= x / (k * (k + 1)); f += c; }
    // d/dx of the sum of x^k/(k! (k+1)!) is the sum of x^k/(k! (k+2)!)
    real g = real(0.5), e = real(0.5);
#pragma unroll
    for (int k = 1; k < 24; ++k) { e *= x / (k * (k + 2)); g += e; }
    slope = 2 * g / f;
    return log(f);
  }
  const real z = 2 * sqrt(x), u = 1 / z;
  const real a = 1 - u * (real(0.375) + u * (real(0.1171875) + u * (real(0.1025390625) + u * real(0.144195556640625))));
  const real da = u * u * (real(0.375) + u * (real(0.234375) + u * (real(0.3076171875) + u * real(0.5767822265625))));
  slope = (1 + da / a - real(1.5) * u) * 4 * u;                // dz/db = 4/z
  return z + log(a * real(0.7978845608028654) * u * sqrt(u));  // 2 I1/z
}
// ln(P/(1 - P)) - t of Braun's P averaged over the pairs' distances, t = ln(k_d/k_f) - E_B/kT; and its
// derivatives in t and, at a fixed t, in E_B/kT
INL real braun(const float* tab, real t, real& by_t, real& by_E) {
  const real at = fmin(fmax((t + 80) * 4, real(0)), real(TAB - 1));
  const int k = min((int)at, TAB - 2);
  const real x = at - k, a = tab[4 * k], c = tab[4 * k + 4], da = tab[4 * k + 1] * real(0.25), dc = tab[4 * k + 5] * real(0.25);
  const real d = c - a, u = 1 - x;
  by_t = 4 * (6 * x * u * d + u * (1 - 3 * x) * da + x * (3 * x - 2) * dc);
  by_E = tab[4 * k + 2] * u + tab[4 * k + 6] * x;
  return a + x * x * (3 - 2 * x) * d + x * u * (u * da - x * dc) + by_t * (t + 80 - at * real(0.25));
}
#endif

#if SURF && !STAT
// A contact with a finite recombination velocity S: the flux S (n_c - n_eq) in the contact's own density
// n_c, that eliminated, is the ideal contact's flux times S/(g B + S), g B the conductance off the
// contact
INL real contact(real S, real g, real x, bool right, Side& L, Side& R) {
  real B, Bm, dB, dBm;
  bern(x, B, Bm, dB, dBm);
  const real out = g * (right ? B : Bm), th = S / (out + S), dth = -th * g * (right ? dB : -dBm) / (out + S);
  L.e = L.e * th + L.F * dth; R.e = R.e * th + R.F * dth;
  L.F *= th; L.c *= th; L.o *= th; R.F *= th; R.c *= th; R.o *= th;
  return th;
}
#endif

#if SURF && STAT
// With another statistics the excess potential of n_c is in the flux too: n_c by Newton's steps, kept
// between the contact's own density and the one without a flux. Then the contact is an ideal one with
// that density, and what follows from the state is `th` of the derivatives at a fixed n_c.
struct Surface {
  real th, out, more;                  // ...; the flux to the contact over n_c; what the contact's own eta moves
  bool on;
  Surface() = default;
  // y: the potential's step to the contact, d: the quasi-Fermi logarithm's; c the contact, whose eta it moves by the result
  INL double solve(real S, real g, real y, real d, double eta, const Band& in, Band& c) {
    const Band eq = c;
    real lo = fmin(d, real(0)), hi = fmax(d, real(0)), B, Bm, dB, dBm;
    d = clamp(d, 60);
    bern(y + in.w - c.w, B, Bm, dB, dBm);
    real z = log1p(g * B * expm1(d) / (g * B + S)), by = -1, flux = 0, lost = 0;   // Boltzmann's
    for (int k = 0; k < 40; ++k) {
      c = band(eta + (double)z);
      bern(y + in.w - c.w, B, Bm, dB, dBm);
      const real e = expm1(d - z);
      flux = g * B * e; lost = gone(eta + (double)z, c, z);
      by = -g * (dB * c.u * e + B * (e + 1)) - S * (1 - lost) * c.s;
      const real h = flux - S * lost, step = -h / by;
      if (fabs(step) < real(1e-4)) break;
      if (h > 0) lo = z; else hi = z;
      z = z + step >= lo && z + step <= hi ? z + step : real(0.5) * (lo + hi);
    }
    th = S * c.s / -by; out = th * flux + (1 - th) * S * lost;   // to second order in what z is off
    more = (1 - th) * S * (bend(eta + (double)z, c, z) + eq.s * lost);
    on = true;
    return (double)z;
  }
  INL void flux(bool right, Side& L, Side& R) const {           // before `degenerate`
    if (!on) return;
    if (right) { R.F = -out; L.F = -out * L.c / R.o; } else { L.F = out; R.F = out * R.o / L.c; }
  }
  INL void follow(Side& L, Side& R) const {                     // after it
    if (!on) return;
    L.c *= th; L.e *= th; L.o *= th; L.S *= th; R.c *= th; R.e *= th; R.o *= th; R.S *= th;
  }
};
// both carriers' at interval I_ (0 or NP), BRANCH_ the bits of those that S holds; before the sides
#define SURFACES(BRANCH_, I_)                                                                               \
  Surface atn, atp;                                                                                           \
  atn.on = atp.on = false; atn.th = atp.th = 1; atn.more = atp.more = 0;                                          \
  if (I_ == 0 || I_ == NP) {                                                                                \
    const int k = I_ ? 2 : 0;                                                                               \
    const real xn = dv + (real)(on1 - S.on), xp = -dv - (real)(op1 - S.op);                                 \
    if (BRANCH_ >> k & 1) {                                                                                 \
      if (I_) f1 += atn.solve(D.S[k], cn_, xn, (real)(f0 - f1), f1 + v1 + on1 - lnc1, an0, an1);             \
      else f0 += atn.solve(D.S[k], cn_, -xn, (real)(f1 - f0), f0 + v0 + S.on - S.lnc, an1, an0);             \
    }                                                                                                       \
    if (BRANCH_ >> k & 2) {                                                                                 \
      if (I_) g1 += atp.solve(D.S[k + 1], cp_, xp, (real)(g0 - g1), g1 - v1 - op1 - lnc1, ap0, ap1);         \
      else g0 += atp.solve(D.S[k + 1], cp_, -xp, (real)(g1 - g0), g0 - v0 - S.op - S.lnc, ap1, ap0);         \
    }                                                                                                       \
  }
#endif

