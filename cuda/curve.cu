// J-V curves of a queue of devices in one CUDA kernel: a thread is a lane, a lane solves one
// device at a time (Poisson's start, the pre-bias, every voltage) and takes the next one from the
// queue when it is done. Each pass of the outer loop is one Newton step of every lane, whatever
// voltage and iteration the lane is at, so no lane waits for another.
//
// Two choices let `real` be FP32 (docs of the prototype: README.md):
// - The state kept, in FP64, is v = V/V_T and the quasi-Fermi logarithms f = ln n - v - o_n,
//   g = ln p + v + o_p. A Scharfetter-Gummel flux is then c B(-x) n0 expm1(f1 - f0): only the
//   difference is taken in FP64, and everything after it keeps its relative accuracy.
// - Newton's unknowns are the steps of (v, f, g), and the block elimination carries
//   M = I - P of x(i-1) = P x(i) + s instead of P: M is the conductance to the contact over the
//   interval's, which P holds only as a difference from 1, lost in FP32 at high injection.
//   With A, C the off-diagonal blocks and R = A + B + C the row sums, known without
//   cancellation: N = R - A M, m = N - C, M' = m^-1 N.
// - Each interval's fluxes are formed once and taken by both of its points' rows. Rounded for each
//   row anew, what leaves one point and what reaches the next differ by 1e-7 of the flux, with
//   one sign over hundreds of intervals.
//
// Devices whose ions freeze after the pre-bias take two kernels: K = 2 solves their start and leaves
// it in `keep`, K = 0 goes on from there, without the ions' border.
//
// Compiled at run time by NVRTC (kernel.py) with NP, K (0: no mobile ions, 2: one normalisation
// per species), NSEG, NV, REAL, POISSON_TOL, STOP, ORDER (of the extrapolation in the voltage),
// FROZEN (K = 0: some device has frozen ions), SPREAD (the most the current may differ along the device, of its scale), PACK (the elimination kept at 21 bits a number: 12 of mantissa, enough for a Newton matrix).
typedef unsigned int u32;
typedef unsigned char u8;
typedef REAL real;

struct Seg {           // a run of points with one material; point i's own values and its right edge's
  double on, op;       // offset_n/V_T - ln N0, offset_p/V_T + ln N0
  float mun, mup;      // mobilities of the edge i -> i+1, in the unit of the rows
  float eps;           // 2 eps V_T / (q N0 L^2)
  float kd, ni2, S, Cn, Cp, nt0, pt0, mask;
  float dop;           // the fixed charge, acceptors positive
  int end, pad;        // the last point of the run
};
struct Dev {
  double v0, vL, dv;   // contacts: v0 + dv Vint, vL - dv Vint (in V_T)
  double lnL, lpL, lnR, lpR;          // ln n, ln p at the contacts, in N0
  double wl, wr, gp;   // the start's linear Fermi level: f = -w - v, g = w + gp + v
  double first;        // the pre-bias, or the lowest voltage
  double tot;          // ions per area over N0 (0: none), both species alike in their region
  float vol;           // L^2/2 in the unit of the rows
  float jn;            // the unit of the current, signed
  float hl;            // L (the ions' trapezoid)
  float floor;         // n_floor over N0
  float jscale, pad;   // the current's scale (batch's J_scale) in its unit
  int keep, below;     // the place in `keep` of a device whose ions freeze, else -1; voltages below `first`
};
struct Lane {
  double la, lc;       // the ions' normalisations
  double sla, slc;     // ... at the start's solution
  double V, Vh[4];     // the voltage, and the last converged ones, nh + 1 of them
  real Ea[3], Ec[3];   // the normalisations' changes, as Point's e
  real s1, s2;         // the last two steps' sizes
  int dev, stage, k, it, fresh, failed, nh, pad;  // stage 0 Poisson, 1 the start's Newton, 2 the scan
};
#define W 32
struct Point {         // a warp's data at one point
  double v[W], f[W], g[W];
#if PACK
#define THREE 2                        // three numbers in 63 bits
  typedef u32 num;
#else
#define THREE 3
  typedef real num;
#endif
  num e[ORDER][THREE][W];              // the changes of (v, f, g) since the last converged voltage,
                                       // from the one before to it, ...
  float h[W], G[W];                    // interval, generation
#if FROZEN
  float q[W];                          // the frozen ions' charge
#endif
  num m[4 + K][THREE][W];              // M's rows, s, u's columns
};
struct Start { double v[W], f[W], g[W]; };

#define INL __device__ __forceinline__
INL real clamp(real x, real c) { return fmin(fmax(x, -c), c); }
INL real expd(double t) {               // exp of an FP64 argument to the last digits of `real`
  t = fmin(fmax(t, -83.0), 80.0);
  const real k = rint((real)t * real(1.4426950408889634));
  return exp((real)(t - (double)k * 0.6931471805599453)) * exp2(k);
}
// e^s - e^t from both exponentials: near each other by expm1 of the FP64 difference, where the
// difference of the two would be their round-off (dense ions, high injection)
INL real expdiff(real es, real et, double s, double t) {
  const real d = (real)(s - t);
  return fabs(d) < 1 ? et * expm1(d) : es - et;
}
// B(x) = x/(e^x - 1), B(-x) = B(x) + x, and both derivatives in the argument
INL void bern(real x, real& B, real& Bm, real& dB, real& dBm) {
  const real a = fabs(x);
  if (a < real(0.3)) {
    const real y = x * x;
    const real e = 1 + y * (real(1.0 / 12) - y * (real(1.0 / 720) - y * real(1.0 / 30240)));
    const real o = x * (real(1.0 / 6) - y * (real(1.0 / 180) - y * real(1.0 / 5040)));
    B = e - real(0.5) * x; Bm = e + real(0.5) * x; dB = o - real(0.5); dBm = -o - real(0.5);
  } else {
    const real lo = a / expm1(a), hi = lo + a, ia = 1 / a;       // B(a), B(-a)
    const real dlo = lo * (1 - hi) * ia, dhi = hi * (lo - 1) * ia;
    const bool pos = x > 0;
    B = pos ? lo : hi; Bm = pos ? hi : lo; dB = pos ? dlo : dhi; dBm = pos ? dhi : dlo;
  }
}
// A carrier's flux over an interval, x the potential's step and d the quasi-Fermi logarithm's,
// and its derivatives in the steps of the logarithm (c) and of the potential (e) at the far and
// near end; over the density at its left end (L, for the row of the left point) and at its
// right end (R). A step common to both ends changes it by the flux itself (the row's sum).
struct Side { real F, c, e; };
INL void edge(real x, real d, real g, Side& L, Side& R) {
  d = clamp(d, 60);
  real B, Bm, dB, dBm;
  bern(x, B, Bm, dB, dBm);
  const real ed = expm1(d), em = expm1(-d);
  L.F = g * Bm * ed;  L.c = g * Bm * (ed + 1);  L.e = -g * dBm * ed;   // the far end: the right point
  R.F = -g * B * em;  R.c = g * B * (em + 1);   R.e = -g * dB * em;    // the far end: the left point
}
// The step in ln n: capped; below the floor in the density itself (solver.density_steps)
INL real dens_step(real d, bool below) {
  if (!below) return clamp(d, 5);
  return d > -1 ? fmin(fmax(log1p(d), real(-50)), real(5)) : real(-5);
}
INL real weight(real ln, real d, real step, real lf, real fl) {  // solver.density_weights
  const real n = exp(clamp(ln + step, 80)), w = n / (n + fl);
  return (ln < lf && d > 0 && ln + log1p(d) > lf) ? real(1) : w;
}

// Three numbers kept and read back
#if PACK
INL u32 cut(float x) { return (__float_as_uint(x) + 0x400u) >> 11; }
#define KEEP(X_, A_, B_, C_)                                                                 \
  { const u32 a_ = cut(A_), b_ = cut(B_), c_ = cut(C_);                                      \
    X_[0][w] = a_ | b_ << 21; X_[1][w] = b_ >> 11 | c_ << 10; }
#define READ(X_, A_, B_, C_)                                                                 \
  real A_, B_, C_;                                                                           \
  { const u32 a_ = X_[0][w], b_ = X_[1][w];                                                  \
    A_ = __uint_as_float(a_ << 11); B_ = __uint_as_float((a_ >> 21 | b_ << 11) << 11); C_ = __uint_as_float(b_ >> 10 << 11); }
#else
#define KEEP(X_, A_, B_, C_) { X_[0][w] = A_; X_[1][w] = B_; X_[2][w] = C_; }
#define READ(X_, A_, B_, C_) const real A_ = X_[0][w], B_ = X_[1][w], C_ = X_[2][w];
#endif
// The history of a value, extrapolated: its change to the new voltage
INL real ahead(const real* e, const real* c) {
  real x = c[0] * e[0];
  for (int o = 1; o < ORDER; ++o) x += c[o] * e[o];
  return x;
}

struct Args {
  Point* pts; Start* st; Lane* lanes;
  const Dev* dev; const Seg* seg; const float *h, *G;
  const double* volt; double* keep; float* J; u8* its; u32* queue; u32* steps;
  int ndev, iters, maxit, scanit;
};

// The state at point I_ at the start of the pass: as stored; the start's (`turn`); or, at a new
// voltage (`fresh`), the last solutions extrapolated, held to the caps
#define LOAD(I_, V_, F_, G_, EV_, EF_, EG_)                                                  \
  double V_, F_, G_; real EV_, EF_, EG_;                                                     \
  if (turn) { V_ = st[I_].v[w]; F_ = st[I_].f[w]; G_ = st[I_].g[w]; EV_ = EF_ = EG_ = 0; }   \
  else {                                                                                     \
    V_ = pt[I_].v[w]; F_ = pt[I_].f[w]; G_ = pt[I_].g[w];                                    \
    READ(pt[I_].e[0], ev_, ef_, eg_)                                                         \
    EV_ = ev_; EF_ = ef_; EG_ = eg_;                                                         \
    if (fresh) {                                                                             \
      EV_ *= co[0]; EF_ *= co[0]; EG_ *= co[0];                                              \
      for (int o_ = 1; o_ < ORDER; ++o_) {                                                   \
        READ(pt[I_].e[o_], eo_, fo_, go_)                                                    \
        EV_ += co[o_] * eo_; EF_ += co[o_] * fo_; EG_ += co[o_] * go_;                       \
      }                                                                                      \
      const real n_ = EF_ + EV_, p_ = EG_ - EV_;                                             \
      EV_ = clamp(EV_, 10);                                                                  \
      EF_ = fabs(n_) > 5 ? clamp(n_, 5) - EV_ : EF_;                                         \
      EG_ = fabs(p_) > 5 ? clamp(p_, 5) + EV_ : EG_;                                         \
      V_ += (double)EV_; F_ += (double)EF_; G_ += (double)EG_;                               \
    }                                                                                        \
  }
// m X = Y, m eliminated in the order f, g, v
#define SOLVE(X0_, X1_, X2_, Y0_, Y1_, Y2_)                                                  \
  { const real y1_ = (Y1_), z2_ = (Y2_) - l2 * y1_, z0_ = ((Y0_) - l0 * y1_ - k0 * z2_) * i0; \
    X2_ = (z2_ - q20 * z0_) * i2; X1_ = (y1_ - m10 * z0_ - m12 * X2_) * i1; X0_ = z0_; }

extern "C" __global__ void curves(Args A) {
  const int id = blockIdx.x * blockDim.x + threadIdx.x, w = id & 31;
  Point* const pt = A.pts + (size_t)(id >> 5) * (NP + 1);      // pt[i]: point i (0: h alone)
  Start* const st = A.st + (size_t)(id >> 5) * (NP + 1);
  Lane L = A.lanes[id];
  Dev D;
  if (L.dev >= 0) D = A.dev[L.dev];
  u32 done_steps = 0;

  for (int iter = 0; iter < A.iters; ++iter) {
    if (L.dev == -1) {                                         // the next device
      const u32 d = atomicAdd(A.queue, 1u);
      if (d >= (u32)A.ndev) L.dev = -2;
      else {
        L.dev = d; D = A.dev[d];
        L.stage = 0; L.it = 0; L.fresh = 0; L.failed = 0; L.k = 0; L.la = L.lc = 0;
        L.nh = 0; L.s1 = L.s2 = real(1e30); L.V = D.first;
        for (int o = 0; o < 3; ++o) L.Ea[o] = L.Ec[o] = 0;
        const Seg* sg = A.seg + (size_t)d * NSEG;
        const float *h = A.h + (size_t)d * (NP + 2), *G = A.G + (size_t)d * (NP + 2);
        const double va = D.v0 + D.dv * D.first, vb = D.vL - D.dv * D.first;
        double x = 0, sa = 0, sc = 0;
        float in = 0;                                          // the left interval, if in the ions' region
        for (int i = 0; i <= NP; ++i) {
          if (i > sg->end) ++sg;
          const float m1 = i == sg->end ? sg[1].mask : sg->mask, hr = sg->mask * m1 > 0 ? h[i] : 0.0f;
          const double v = va + x * (vb - va), ef = D.wl + x * (D.wr - D.wl);
          pt[i].h[w] = h[i]; pt[i].G[w] = G[i];
          pt[i].v[w] = v; pt[i].f[w] = -ef - v; pt[i].g[w] = ef + D.gp + v;
          for (int o = 0; o < ORDER; ++o) KEEP(pt[i].e[o], 0, 0, 0)
#if FROZEN
          pt[i].q[w] = 0;
          if (D.keep >= 0) {                                   // the start is there
            const double* const kp = A.keep + 4 * ((size_t)D.keep * (NP + 1) + i);
            st[i].v[w] = pt[i].v[w] = kp[0]; st[i].f[w] = pt[i].f[w] = kp[1]; st[i].g[w] = pt[i].g[w] = kp[2];
            pt[i].q[w] = kp[3];
            if (i == 0) L.failed = kp[0] != 0;
          }
#endif
          if (K && sg->mask > 0) { sa += 0.5 * (hr + in) * exp(v); sc += 0.5 * (hr + in) * exp(-v); }
          in = hr; x += h[i];
        }
        if (!K && D.keep >= 0) {
          L.stage = 2; L.Vh[0] = D.first; L.fresh = 1; L.V = A.volt[D.below];
          if (D.below == NV) { L.fresh = 2; L.V = A.volt[NV - 1]; }
        }
        if (K && D.tot > 0) { L.la = log(D.tot / (sa * D.hl)); L.lc = log(D.tot / (sc * D.hl)); }
      }
    }
    if (L.dev < 0) continue;
    ++done_steps;

    const Seg* const sg = A.seg + (size_t)L.dev * NSEG;
    const bool turn = L.fresh == 2, fresh = L.fresh == 1, poisson = L.stage == 0;
    real co[3] = {0, 0, 0};
    if (fresh) {                                               // Lagrange's weights, on the changes
      double l[4] = {0, 0, 0, 0};
      const int nh = L.nh < ORDER ? L.nh : ORDER;
      for (int a = 1; a <= nh; ++a) {
        l[a] = 1;
        for (int c = 0; c <= nh; ++c) if (c != a) l[a] *= (L.V - L.Vh[c]) / (L.Vh[a] - L.Vh[c]);
      }
      co[2] = -l[3]; co[1] = co[2] - l[2]; co[0] = co[1] - l[1];
      const real a = clamp(ahead(L.Ea, co), 5), c = clamp(ahead(L.Ec, co), 5);
      for (int o = ORDER - 1; o > 0; --o) { L.Ea[o] = L.Ea[o - 1]; L.Ec[o] = L.Ec[o - 1]; }
      L.Ea[0] = a; L.Ec[0] = c; L.la += a; L.lc += c;
    }
    if (turn) { L.la = L.sla; L.lc = L.slc; L.Ea[0] = L.Ec[0] = 0; }

    // ---- forward: assembly by intervals and the block elimination, the ions' border with it
    Seg S = sg[0];
    int si = 0;
    const double va = D.v0 + D.dv * L.V, vb = D.vL - D.dv * L.V;
    double v0 = va, f0 = D.lnL - va - S.on, g0 = D.lpL + va + S.op;
    real M[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, s[3] = {0, 0, 0};  // the contact does not move
#if K
    real u[6] = {0, 0, 0, 0, 0, 0}, b[6] = {0, 0, 0, 0, 0, 0};
    real ga = -1, gc = -1, S00 = 0, S01 = 0, S10 = 0, S11 = 0, R0 = 0, R1 = 0, in_l = 0;
    const bool ions = D.tot > 0;
    const real iw = ions ? (real)(D.hl / D.tot) : real(0);
#endif
    Side Ln, Lp;
    real hm = 0, epsm = 0, dvm = 0, hi = pt[0].h[w], Dl = 0, Fnl = 0, Fpl = 0;  // the left interval's
    // The current, over three intervals: equal where the steps solve the linear system, and the
    // spread of the three is what FP32 left of that
    real Jm[3][6];
    const int at_j[3] = {NP * 3 / 8, NP / 2, NP * 5 / 8};
    for (int i = 0; i <= NP; ++i) {
      const bool last = i == S.end;
      double on1 = S.on, op1 = S.op;
      if (last) { on1 = sg[si + 1].on; op1 = sg[si + 1].op; }
      double v1, f1, g1;
      if (i < NP) {
        LOAD(i + 1, a, b_, c, ea, eb, ec)
        (void)ea; (void)eb; (void)ec;
        v1 = a; f1 = b_; g1 = c;
      } else { v1 = vb; f1 = D.lnR - vb - on1; g1 = D.lpR + vb + op1; }
      const real dv = (real)(v1 - v0), ih = 1 / hi;
      Side n0, n1, p0, p1;
      edge(dv + (real)(on1 - S.on), (real)(f1 - f0), S.mun * ih, n0, n1);
      edge(-dv - (real)(op1 - S.op), (real)(g1 - g0), S.mup * ih, p0, p1);
      const double tn = f0 + v0 + S.on, tp = g0 - v0 - S.op;
      const real n = expd(tn), p = expd(tp), fu = S.eps * ih, Dr = fu * dv, Fn = n * n0.F, Fp = p * p0.F;
      if (i > 0) {
        // Poisson's row times h(i-1) + h(i); SIMsalabim's coefficient where the permittivity jumps
        const real H = hi + hm, vol = D.vol * H, ihm = 1 / hm;
        const real jump = S.eps == epsm ? real(0) : (S.eps - epsm) * (1 - real(0.5) * H * ihm) * ihm;
        const real fl = epsm * ihm + jump;
        // recombination, and its derivatives in ln n, ln p
        const real np = n * p, den = S.Cn * (n + S.nt0) + S.Cp * (p + S.pt0);
        const real sr = S.S > 0 ? S.S / den : real(0), srh = sr * (np - (real)S.nt0 * S.pt0);
        const real net = pt[i].G[w] - S.kd * (np - S.ni2) - srh;
        const real iden = S.S > 0 ? srh / den : real(0), both = (S.kd + sr) * np;
        const real dRn = both - iden * S.Cn * n, dRp = both - iden * S.Cp * p;
        real an = 0, ca = 0, charge = S.dop;
#if FROZEN
        charge += pt[i].q[w];
#endif
#if K
        if (ions && S.mask > 0) {
          an = expd(L.la + v0); ca = expd(L.lc - v0);
          charge += expdiff(an, ca, L.la + v0, L.lc - v0);
        }
#endif
        // the rows (Poisson, electrons, holes) in the steps of (v, f, g): the off-diagonal
        // blocks a, c, the rows' sums N, and the right-hand sides y
        const real sP = 1 / (fl + fu + (n + p + an + ca) * H), sH = H * sP;
        const real a00 = fl * sP, c00 = fu * sP;
        real N00 = -(n + p + an + ca) * sH, N01 = -n * sH, N02 = p * sH;
        real y0 = -((Dr - Dl - jump * dvm) - (expdiff(n, p, tn, tp) + charge) * H) * sP;
        real a10 = 0, a11 = 0, a20 = 0, a22 = 0, c10 = 0, c11 = 0, c20 = 0, c22 = 0, y1 = 0, y2 = 0;
        real N10 = 0, N11 = -1, N12 = 0, N20 = 0, N21 = 0, N22 = -1;
        if (!poisson) {                                        // else the quasi-Fermi levels are held
          const real in = vol / n, ip = vol / p, 
                     dF = n > real(1e-20) ? (Fn - Fnl) / n : n0.F - Ln.F,
                     dG = p > real(1e-20) ? (Fp - Fpl) / p : p0.F - Lp.F;
          real t = 1 / (n0.c + Ln.c + dRn * in + fabs(dF));
          a10 = Ln.e * t; a11 = Ln.c * t; c10 = n0.e * t; c11 = n0.c * t;
          N10 = (dF - (dRn - dRp) * in) * t; N11 = (dF - dRn * in) * t; N12 = -dRp * in * t;
          y1 = -(dF + net * in) * t;
          t = 1 / (p0.c + Lp.c + dRp * ip + fabs(dG));
          a20 = -Lp.e * t; a22 = Lp.c * t; c20 = -p0.e * t; c22 = p0.c * t;
          N20 = (-dG - (dRn - dRp) * ip) * t; N21 = -dRn * ip * t; N22 = (dG - dRp * ip) * t;
          y2 = -(dG + net * ip) * t;
        }
#if K
        // the border: b_i = W_i + P(i-1)^T b(i-1), then S = D - sum b^T u, R = -c - sum b^T s
        real W0 = 0, W1 = 0;
        if (ions && S.mask > 0) {
          const real m1 = last ? sg[si + 1].mask : S.mask, hr = m1 > 0 ? hi : real(0), wt = real(0.5) * iw * (in_l + hr);
          W0 = wt * an; W1 = -wt * ca; ga += W0; gc -= W1; S00 += W0; S11 -= W1;
          in_l = hr;
        }
        for (int k = 0; k < 2; ++k) {
          real* const q = b + 3 * k;
          const real t0 = M[0] * q[0] + M[3] * q[1] + M[6] * q[2], t1 = M[1] * q[0] + M[4] * q[1] + M[7] * q[2];
          const real t2 = M[2] * q[0] + M[5] * q[1] + M[8] * q[2];
          q[0] += (k ? W1 : W0) - t0; q[1] -= t1; q[2] -= t2;
        }
#endif
        // N = R - A M, m = N - C
        N00 -= a00 * M[0]; N01 -= a00 * M[1]; N02 -= a00 * M[2];
        N10 -= a10 * M[0] + a11 * M[3]; N11 -= a10 * M[1] + a11 * M[4]; N12 -= a10 * M[2] + a11 * M[5];
        N20 -= a20 * M[0] + a22 * M[6]; N21 -= a20 * M[1] + a22 * M[7]; N22 -= a20 * M[2] + a22 * M[8];
        const real m00 = N00 - c00, m10 = N10 - c10, m11 = N11 - c11, m20 = N20 - c20, m22 = N22 - c22;
        const real m12 = N12;
        const real i1 = 1 / m11, l2 = N21 * i1, l0 = N01 * i1;
        const real q20 = m20 - l2 * m10, i2 = 1 / (m22 - l2 * m12);
        const real k0 = (N02 - l0 * m12) * i2, i0 = 1 / (m00 - l0 * m10 - k0 * q20);
        y0 -= a00 * s[0]; y1 -= a10 * s[0] + a11 * s[1]; y2 -= a20 * s[0] + a22 * s[2];
        SOLVE(s[0], s[1], s[2], y0, y1, y2)
#if K
        for (int k = 0; k < 2; ++k) {
          real* const q = u + 3 * k;
          const real t0 = (k ? ca : -an) * sH - a00 * q[0], t1 = -a10 * q[0] - a11 * q[1], t2 = -a20 * q[0] - a22 * q[2];
          SOLVE(q[0], q[1], q[2], t0, t1, t2)
        }
        S00 -= b[0] * u[0] + b[1] * u[1] + b[2] * u[2]; S01 -= b[0] * u[3] + b[1] * u[4] + b[2] * u[5];
        S10 -= b[3] * u[0] + b[4] * u[1] + b[5] * u[2]; S11 -= b[3] * u[3] + b[4] * u[4] + b[5] * u[5];
        R0 -= b[0] * s[0] + b[1] * s[1] + b[2] * s[2]; R1 -= b[3] * s[0] + b[4] * s[1] + b[5] * s[2];
        KEEP(pt[i].m[4], u[0], u[1], u[2])
        KEEP(pt[i].m[5], u[3], u[4], u[5])
#endif
        SOLVE(M[0], M[3], M[6], N00, N10, N20)
        SOLVE(M[1], M[4], M[7], N01, N11, N21)
        SOLVE(M[2], M[5], M[8], N02, N12, N22)
        KEEP(pt[i].m[0], M[0], M[1], M[2])
        KEEP(pt[i].m[1], M[3], M[4], M[5])
        KEEP(pt[i].m[2], M[6], M[7], M[8])
        KEEP(pt[i].m[3], s[0], s[1], s[2])
        for (int k = 0; k < 3; ++k) if (i == at_j[k]) {
          Jm[k][0] = n * n0.F; Jm[k][1] = n * n0.c; Jm[k][2] = n * n0.e;
          Jm[k][3] = p * p0.F; Jm[k][4] = p * p0.c; Jm[k][5] = -p * p0.e;
        }
      }
      Dl = Dr; Fnl = Fn; Fpl = Fp;
      v0 = v1; f0 = f1; g0 = g1; Ln = n1; Lp = p1; hm = hi; dvm = dv; epsm = S.eps;
      if (i < NP) { hi = pt[i + 1].h[w]; if (last) S = sg[++si]; }
    }
    real z0 = 0, z1 = 0, damp = 1;
#if K
    if (ions) {
      R0 -= ga; R1 -= gc;
      const real idet = 1 / (S00 * S11 - S01 * S10);
      z0 = (R0 * S11 - R1 * S01) * idet; z1 = (S00 * R1 - S10 * R0) * idet;
    }
#endif
// x(i+1) - x(i), from x(i) = (I - M) x(i+1) + s
#if K
#define BORDER(I_) { READ(pt[I_].m[4], a0_, a1_, a2_) READ(pt[I_].m[5], c0_, c1_, c2_) \
    d0 += a0_ * z0 + c0_ * z1; d1 += a1_ * z0 + c1_ * z1; d2 += a2_ * z0 + c2_ * z1; }
#else
#define BORDER(I_)
#endif
#define DIFF(I_)                                                                             \
  real d0, d1, d2;                                                                           \
  { READ(pt[I_].m[0], m0_, m1_, m2_) READ(pt[I_].m[1], m3_, m4_, m5_) READ(pt[I_].m[2], m6_, m7_, m8_) READ(pt[I_].m[3], s0_, s1_, s2_) \
    d0 = m0_ * x0 + m1_ * x1 + m2_ * x2 - s0_; d1 = m3_ * x0 + m4_ * x1 + m5_ * x2 - s1_;    \
    d2 = m6_ * x0 + m7_ * x1 + m8_ * x2 - s2_; BORDER(I_) }
#if K
    if (poisson && ions) {                                     // a region's step damped as a whole
      real x0 = 0, x1 = 0, x2 = 0, m = 0;
      for (int i = NP; i >= 1; --i) {
        DIFF(i)
        x0 -= d0; x1 -= d1; x2 -= d2; m = fmax(m, fabs(x0));
      }
      if (m > 0) damp = fmin(log1p(m), real(10)) / m;
    }
#endif
    // ---- back: the solution, the damped step, its size
    real x0 = 0, x1 = 0, x2 = 0, size = 0, js[3];
    const real lfl = log((real)D.floor);
    for (int i = NP; i >= 1; --i) {
      if (si > 0 && i <= sg[si - 1].end) S = sg[--si];
      DIFF(i)
      for (int k = 0; k < 3; ++k) if (i == at_j[k])            // F x(i) + c (x(i+1) - x(i)) + e dv
        js[k] = Jm[k][3] * (1 + x2 - d2 - (x0 - d0)) + Jm[k][4] * d2 + Jm[k][5] * d0
                - (Jm[k][0] * (1 + x1 - d1 + (x0 - d0)) + Jm[k][1] * d1 + Jm[k][2] * d0);
      x0 -= d0; x1 -= d1; x2 -= d2;
      LOAD(i, v, f, g, ev, ef, eg)
      const real sv = clamp(x0 * damp, 10);
      size = fmax(size, fabs(sv));
      if (!poisson) {
        const real ln = (real)(f + v + S.on), lp = (real)(g - v - S.op), dn = x1 + x0, dp = x2 - x0;
        const real sn = dens_step(dn, ln < lfl), sp = dens_step(dp, lp < lfl);
        const real sf = sn == dn && sv == x0 ? x1 : sn - sv, sg_ = sp == dp && sv == x0 ? x2 : sp + sv;
        size = fmax(size, fmax(fabs(sn) * weight(ln, dn, sn, lfl, D.floor), fabs(sp) * weight(lp, dp, sp, lfl, D.floor)));
        pt[i].f[w] = f + (double)sf; pt[i].g[w] = g + (double)sg_;
        if (fresh) for (int o = ORDER - 1; o > 0; --o) for (int k = 0; k < THREE; ++k) pt[i].e[o][k][w] = pt[i].e[o - 1][k][w];
        KEEP(pt[i].e[0], ev + sv, ef + sf, eg + sg_)
      }
      pt[i].v[w] = v + (double)sv;
    }
    if (z0 != 0 || z1 != 0) {
      z0 = clamp(z0 * damp, 5); z1 = clamp(z1 * damp, 5);
      L.la += z0; L.lc += z1; L.Ea[0] += z0; L.Ec[0] += z1;
      size = fmax(size, fmax(fabs(z0), fabs(z1)));
    }
    L.fresh = 0; ++L.it;
    // ---- converged? The next voltage, stage or device
    const bool ok = poisson ? size < POISSON_TOL : STOP(size, L.s1, L.s2, L.it);
    L.s2 = L.s1; L.s1 = size;
    if (!ok && L.it < (L.stage == 2 ? A.scanit : A.maxit)) continue;
    const int it = L.it, up = NV - D.below;
    L.it = 0; L.s1 = L.s2 = real(1e30);
    if (L.stage == 0) { L.stage = 1; continue; }
    if (L.stage == 1) {                                        // the start's solution, kept for the turn
      L.failed = !ok;
      if (L.failed && A.scanit < A.maxit) {
        if (K && D.keep >= 0) A.keep[4 * (size_t)D.keep * (NP + 1)] = 1;
        L.dev = -1; continue;
      }
#if K
      if (D.keep >= 0) {                                       // or for the other kernel, the ions frozen
        double* const kp = A.keep + 4 * (size_t)D.keep * (NP + 1);
        int ti = 0;
        kp[0] = L.failed;
        for (int i = 1; i <= NP; ++i) {
          if (i > sg[ti].end) ++ti;
          const double v = pt[i].v[w];
          kp[4 * i] = v; kp[4 * i + 1] = pt[i].f[w]; kp[4 * i + 2] = pt[i].g[w];
          kp[4 * i + 3] = sg[ti].mask > 0 ? exp(L.la + v) - exp(L.lc - v) : 0;
        }
        L.dev = -1; continue;
      }
#endif
      for (int i = 1; i <= NP; ++i) {
        st[i].v[w] = pt[i].v[w]; st[i].f[w] = pt[i].f[w]; st[i].g[w] = pt[i].g[w];
        KEEP(pt[i].e[0], 0, 0, 0)
      }
      L.sla = L.la; L.slc = L.lc; L.Ea[0] = L.Ec[0] = 0;
      L.nh = 0; L.Vh[0] = D.first; L.stage = 2; L.k = 0; L.fresh = up == 0 ? 2 : 1;
    } else {
      const real j = js[1], spread = fmax(fabs(js[0] - j), fabs(js[2] - j));
      const bool sound = spread < real(SPREAD) * (D.jscale + fabs(j));
      const size_t at = (size_t)L.dev * NV + (L.k < up ? D.below + L.k : NV - 1 - L.k);
      A.J[at] = D.jn * j; A.its[at] = (ok && sound && !L.failed) ? it : 0;
      if (ok) {
        if (fabs(L.V - L.Vh[0]) > 1e-9) {
          for (int o = 3; o > 0; --o) L.Vh[o] = L.Vh[o - 1];
          L.nh = L.nh < 3 ? L.nh + 1 : 3;
        } else L.nh = 0;                                       // the start's own voltage again
        L.Vh[0] = L.V;
      }
      else {                                                   // back to the last converged solution
        for (int i = 1; i <= NP; ++i) {
          READ(pt[i].e[0], ev, ef, eg)
          pt[i].v[w] -= ev; pt[i].f[w] -= ef; pt[i].g[w] -= eg;
        }
        L.la -= L.Ea[0]; L.lc -= L.Ec[0]; L.nh = 0;
      }
      if (A.scanit < A.maxit && !(ok && sound)) { L.dev = -1; continue; }  // solved again in FP64
      ++L.k; L.fresh = 1;
      if (L.k == up) { L.fresh = 2; L.nh = 0; L.Vh[0] = D.first; }
      if (L.k == NV) { L.dev = -1; continue; }
    }
    L.V = A.volt[L.k < up ? D.below + L.k : NV - 1 - L.k];
  }
  A.lanes[id] = L;
  if (done_steps) atomicAdd(A.steps, done_steps);
  if (L.dev != -2) atomicAdd(A.steps + 1, 1u);
}
