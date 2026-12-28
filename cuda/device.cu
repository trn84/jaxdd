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
  float mui[2], pad[2];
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
  float pad;           // unit of a mobility over an interval, < 0 infinite; 0: extraction alone has them
  int first, count;    // its steps
};
// The derivatives in one parameter: of the fields above, _r relative to the field itself
struct DSeg { float on, op, mun_r, mup_r, eps_r, kd, ni2, dop; };   // with ions also mui_r[2]
struct DLevel { float cn, cp, cn0, cp0, nt; };
struct DDev { float v0, vL, lnL, lpL, lnR, lpR, R, Gsh, vol_r, jn_r, S_r[4]; };
struct DILevel { float cn, cp, e[2], c[2], nt; };
#if NI
struct DSegIon : DSeg { float mui_r[2]; };
#define DSeg DSegIon
#endif
struct Step { double t, V; float G; int flags; };       // flags: OC, RELATIVE to the last open circuit's voltage, JUMP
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

#if SURF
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

