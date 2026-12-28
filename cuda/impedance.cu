// The admittance dJ/dV of steady states at angular frequencies: a thread takes one state at one of
// them. The equations are transient.cu's over a step, linear in small changes, with i omega for 1/dt
// (`lap`): the densities' time terms, the displacement current, the ions' gain; a level's occupation
// follows its steady value by a/(i omega + a), a its rate. The voltage drives the right contact alone
// and all the rows between are at rest, so that the current of the last interval is known when the
// elimination reaches it: no way back, and nothing kept per point. As there the matrix is I - P, a
// neutral level's take a row that goes along, an ion's row the sum from its region's start with a
// scale for the region's number. In FP32 what is linear in a small `lap` is so to its last digits:
// imaginary parts are formed from products that each have one such factor, not as differences.
//
// Compiled with NP, NSEG, NLEV, ION_A, ION_C, NREG, NIF, NILEV, SURF, FIELD, NTAB, STAT, SITES, DRIFT and REAL as transient.cu.
template <class T> struct Complex {
  T re, im;
  INL Complex() {}
  INL Complex(T a, T b = 0) : re(a), im(b) {}
  template <class S> INL explicit Complex(const Complex<S>& z) : re((T)z.re), im((T)z.im) {}
  INL Complex operator-() const { return {-re, -im}; }
  INL Complex& operator+=(Complex z) { re += z.re; im += z.im; return *this; }
  INL Complex& operator-=(Complex z) { re -= z.re; im -= z.im; return *this; }
  INL Complex& operator*=(Complex z) { return *this = *this * z; }
  INL friend Complex operator+(Complex a, Complex b) { return {a.re + b.re, a.im + b.im}; }
  INL friend Complex operator-(Complex a, Complex b) { return {a.re - b.re, a.im - b.im}; }
  INL friend Complex operator*(Complex a, Complex b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
  INL friend Complex operator*(T a, Complex b) { return {a * b.re, a * b.im}; }
  INL friend Complex operator*(Complex b, T a) { return {a * b.re, a * b.im}; }
  INL friend Complex operator/(T a, Complex b) {               // scaled: |b|^2 leaves FP32's range
    const T s = 1 / fmax(fabs(b.re), fabs(b.im)), r = b.re * s, i = b.im * s, d = a * s / (r * r + i * i);
    return {r * d, -i * d};
  }
};
typedef Complex<real> cx;
typedef Complex<double> cd;

struct Args {
  const double* state;                 // rows x (NP + 1) x NU: v, f, g, the ions' h; at 0 the voltage, L.branch
  const u8* its;                       // 0: no steady state
  const int* device;                   // of each row
  const double* laps;                  // i omega, or what it is over steps in time: 2 per frequency
  const Dev* dev; const Seg* seg; const Level* lev; const float *h, *G; const Step* step;
  const Reg* reg; const ILevel* ilev; const More* more; const float* tab;
  float* Y;                            // rows x frequencies x 2
  double dt;                           // the steps in time, 0: none
  u32 start, count; int nf, pad;
};

// What a level's occupation follows of its steady change: `rate` in the rates, less 1 `miss`, and
// `store` in its charge. Over steps in time the one is its mean, the other its end
struct Follow {
  cx rate, miss, store;
  INL Follow(real a, cx lap, real dt) {
    if (dt > 0) {
      const real x = a * dt, E = exp(-x), om = -expm1(-x), m = om / x;
      const cx z = dt * lap, d = real(1) / (cx(om) + E * z);
      store = om * d; miss = m * (z * d); rate = (cx(om) + (E - m) * z) * d;
    } else {
      const cx d = real(1) / (cx(a) + lap);
      rate = store = a * d; miss = lap * d;
    }
  }
};

extern "C" __global__ void admittance(Args A) {
  const u32 id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= A.count) return;
  const u32 item = A.start + id, r_ = item / A.nf, f_ = item % A.nf;
  if (!A.its[r_]) return;
  const int dev = A.device[r_];
  const Dev D = A.dev[dev];
  const Seg* const sg = A.seg + (size_t)dev * NSEG;
  const float *const h = A.h + (size_t)dev * (NP + 2), *const Gen = A.G + (size_t)dev * (NP + 2) * LIGHTS;
  const double* const y_ = A.state + (size_t)r_ * (NP + 1) * NU;
  const Step at = A.step[r_];
  const cx lap((real)A.laps[2 * f_], (real)A.laps[2 * f_ + 1]);
  const real dt = (real)A.dt;
  const real wr = (real)(-2 * D.dv);
  const double vb = D.vL - 2 * D.dv * y_[0];
#if SURF
  const int branch = (int)y_[1];
#endif
  Seg S = sg[0];
#if FIELD
  const More* const mo = A.more + (size_t)dev * NSEG;
  More X_ = mo[0];
  real fnl = 1, fpl = 1, snl = 0, spl = 0, dvl = 0;
#endif
  int si = 0;
  double v0 = D.v0, f0 = D.lnL - D.v0 - S.on, g0 = D.lpL + D.v0 + S.op;
  cx M[NU * NU], row[NU];
  for (int r = 0; r < NU; ++r) { row[r] = 0; for (int c = 0; c < NU; ++c) M_(r, c) = real(r == c); }
#if NI
  const Reg* const rg = A.reg + (size_t)dev * NREG;
  const bool frozen = at.flags & FROZEN;                       // the ions stay where they are
  cx qa[NI][NU], late_z[NREG], tz[NREG][NU], tcz[NREG], re[NREG][NU], tez[NREG][NREG];
  cd kz[NREG][NI], per[NREG];
  double hold[NREG], hq0[NI], hq1[NI];
  for (int q = 0; q < NREG; ++q) {
    tcz[q] = late_z[q] = 0; per[q] = 0; hold[q] = 0; SPECIES kz[q][s_] = 0;
    for (int o = 0; o < NU; ++o) tz[q][o] = re[q][o] = 0;
    for (int c = 0; c < NREG; ++c) tez[q][c] = 0;
  }
  SPECIES { hq0[s_] = 0; for (int c = 0; c < NU; ++c) qa[s_][c] = 0; }
#endif
#if STAT
  Band an0 = band(f0 + v0 + S.on - S.lnc), ap0 = band(g0 - v0 - S.op - S.lnc);
#else
  constexpr Band an0 = {0, 1, 1, 0}, ap0 = {0, 1, 1, 0}, an1 = an0, ap1 = ap0;
#endif
  Side Ln, Lp;
  real hm = 0, epsm = 0, hi = h[0], Fnl = 0, Fpl = 0, at_x = 0;
  bool deep_n = false, deep_p = false;                       // the last point below LEAST: this one tells the flux
  real J1 = 0, J3 = 0, J4 = 0, J5 = 0, J0 = 0;                 // the current over the last interval, as Jm
  cx J2 = 0;
#if NIF
  bool reach = false;
  cx ownR[3][2], backR[3][2];
  for (int o = 0; o < 3; ++o) for (int c = 0; c < 2; ++c) ownR[o][c] = backR[o][c] = 0;
#endif
  for (int i = 0; i <= NP; ++i) {
    const bool last = i == S.end;
    double on1 = S.on, op1 = S.op, v1, f1, g1;
    if (last && i < NP) { on1 = sg[si + 1].on; op1 = sg[si + 1].op; }
    if (i < NP) {
      const double* const z = y_ + (size_t)(i + 1) * NU;
      v1 = z[0]; f1 = z[1]; g1 = z[2];
#if NI
      SPECIES hq1[s_] = z[3 + s_];
#endif
    } else {
      v1 = vb; f1 = D.lnR - vb - on1; g1 = D.lpR + vb + op1;
#if NI
      SPECIES hq1[s_] = 0;
#endif
    }
    // ---- the steady state's fluxes and rates, as in transient.cu
#if STAT
    const double lnc1 = last && i < NP ? sg[si + 1].lnc : S.lnc;
    Band an1 = band(f1 + v1 + on1 - lnc1), ap1 = band(g1 - v1 - op1 - lnc1);
#endif
    const real dv = (real)(v1 - v0), ih = 1 / hi;
    Side n0, n1, p0, p1;
    real cn_ = S.mun * ih, cp_ = S.mup * ih;
#if FIELD
    real sn_, sp_;
    const real ln_ = rise_of(X_.gn, dv, ih, sn_), lp_ = rise_of(X_.gp, dv, ih, sp_), fmn = exp(ln_), fmp = exp(lp_);
    cn_ *= fmn; cp_ *= fmp;
#endif
#if SURF && STAT
    SURFACES(branch, i)
#endif
    edge(dv + (real)(on1 - S.on) - (an1.w - an0.w), (real)(f1 - f0), cn_, n0, n1);
    edge(-dv - (real)(op1 - S.op) - (ap1.w - ap0.w), (real)(g1 - g0), cp_, p0, p1);
#if STAT
#if SURF
    atn.flux(i, n0, n1); atp.flux(i, p0, p1);
#endif
    degenerate(an0, an1, n0, n1); degenerate(ap0, ap1, p0, p1);
#endif
#if FIELD
    n0.e += n0.F * sn_; n1.e += n1.F * sn_; p0.e -= p0.F * sp_; p1.e -= p1.F * sp_;
#endif
#if SURF && STAT
    atn.follow(n0, n1); atp.follow(p0, p1);
#elif SURF
    if (i == 0 || i == NP) {
      const int k = i ? 2 : 0;
      if (branch >> k & 1) contact(D.S[k], cn_, dv + (real)(on1 - S.on), i, n0, n1);
      if (branch >> k & 2) contact(D.S[k + 1], cp_, -dv - (real)(op1 - S.op), i, p0, p1);
    }
#endif
    const real n = expd(f0 + v0 + S.on) * an0.g, p = expd(g0 - v0 - S.op) * ap0.g, ni2 = S.ni2 * an0.g * ap0.g, fu = S.eps * ih, Fn = n * n0.F, Fp = p * p0.F;
#if NI
    Side q0[NI];
    Band iq0[NI];
    real den[NI], ds_[NI];
    SPECIES {
      const float ks1 = last && i < NP ? sg[si + 1].ks[s_] : S.ks[s_];
      real by[2];
      iq0[s_] = filled(hq0[s_] + Z(s_) * v0, S.ks[s_]);
      den[s_] = IN(S.ion, s_) && i ? fmax(expd(hq0[s_] + Z(s_) * v0) * iq0[s_].g, real(1e-25)) : real(0);
      ds_[s_] = den[s_] * iq0[s_].s;
      if (ON(S.ion, s_) && !frozen)
        flow(Z(s_) * dv, (real)(hq1[s_] - hq0[s_]), S.mui[s_] * ih, iq0[s_], filled(hq1[s_] + Z(s_) * v1, ks1), ks1 == S.ks[s_], true, q0[s_], by);
      else q0[s_] = Side{};
    }
#endif
    if (i > 0) {
      const real H = hi + hm, vol = D.vol * H, ihm = 1 / hm, np = n * p;
      const real jump = S.eps == epsm ? real(0) : (S.eps - epsm) * (1 - real(0.5) * H * ihm) * ihm;
      const real fl = epsm * ihm + jump;
      real kd = S.kd, aug = 0, by_l = 0, by_r = 0, Rnn_ = 0, Rnp_ = 0;
#if FIELD
      const real W_ = np - ni2, kd0 = S.kd + X_.kln * (X_.before > 0 ? fnl : fmn) + X_.klp * (X_.before > 0 ? fpl : fmp);
      const real k_l = X_.kln * fnl * snl + X_.klp * fpl * spl, k_r = X_.kln * fmn * sn_ + X_.klp * fmp * sp_;
      real by_k = W_;
      kd = kd0;
#if NTAB
      if (X_.on > 0 && kd0 > 0) {
        real slope_t, slope_E, db_;
        const real two = dvl + dv, bb = X_.cb * fabs(two) / (hm + hi);
        const real t = log(kd0) + X_.lb + bessel(bb, db_) - X_.cE;
        const real dL = t + braun(A.tab + ((size_t)dev * NTAB + X_.tab) * TAB * 4, t, slope_t, slope_E);
        const real free_ = 1 / (1 + exp(-dL)), stay = 1 / (1 + exp(dL));
        const real dP = free_ * stay * (1 + slope_t), loss = kd0 * W_ + (1 - X_.P0) * made_by(Gen + i, at);
        kd = kd0 * stay;
        by_k = stay * W_ - dP / kd0 * loss;
        by_l = by_r = -dP * loss * db_ * X_.cb / (hm + hi) * (two > 0 ? 1 : two < 0 ? -1 : 0);
      }
#endif
      if (X_.before > 0) by_l += by_k * k_l; else by_r += by_k * k_r;
      aug = X_.an * n + X_.ap * p;
      Rnn_ = X_.an * n * an0.s * W_; Rnp_ = X_.ap * p * ap0.s * W_;
#endif
      Rnn_ += (kd + aug) * (np * an0.s + ni2 * an0.u); Rnp_ += (kd + aug) * (np * ap0.s + ni2 * ap0.u);
      cx Rnn = Rnn_, Rnp = Rnp_, Rpn = Rnn_, Rpp = Rnp_, qn = 0, qp = 0, wn = 0, wp = 0;
#if NLEV
      const Level* const lv = A.lev + ((size_t)dev * NSEG + si) * NLEV;
      for (int l = 0; l < NLEV; ++l) {
        Level T = lv[l];
        if (!(T.nt > 0)) continue;
        T.cn0 *= an0.g; T.cp0 *= ap0.g;
        const real q = T.cn * n, r = T.cp * p, an = q + T.cn0, ap = r + T.cp0, a = an + ap, ia = 1 / a;
        // by ln n, ln p (eta) at a fixed occupation
        const real by_n = T.nt * (q * an0.s * (r + T.cn0) + T.cn0 * an0.u * (q + T.cp0)) * ia;
        const real by_p = T.nt * (r * ap0.s * (q + T.cp0) + T.cp0 * ap0.u * (r + T.cn0)) * ia;
        const Follow to(a, lap, dt);
        Rnn += by_n * ia * (cx(ap) + an * to.miss); Rnp += by_p * ia * an * to.rate;
        Rpn += by_n * ia * ap * to.rate;            Rpp += by_p * ia * (cx(an) + ap * to.miss);
        const cx cn = by_n * ia * to.store, cp = -(by_p * ia * to.store);
        if (T.charged != 0) { qn += cn; qp += cp; } else { wn -= lap * cn; wp -= lap * cp; }
      }
#endif
#if NIF
      cx far[3][2], back[3][2], late[3];
      for (int o = 0; o < 3; ++o) { late[o] = 0; for (int c = 0; c < 2; ++c) far[o][c] = 0; }
      bool wide = reach;
      reach = false;
      {
        cx own[3][2];
        for (int o = 0; o < 3; ++o) for (int c = 0; c < 2; ++c) { own[o][c] = ownR[o][c]; back[o][c] = backR[o][c]; ownR[o][c] = backR[o][c] = 0; }
        if (last && S.ion >> 16) {
          wide = reach = true;
          const ILevel* const lv = A.ilev + ((size_t)dev * NIF + (S.ion >> 16) - 1) * NILEV;
          const real nn[2] = {n, expd(f1 + v1 + on1) * an1.g}, pp[2] = {p, expd(g1 - v1 - op1) * ap1.g};
          const Band bn[2] = {an0, an1}, bp[2] = {ap0, ap1};
          const real far_x[2] = {at_x * vol, (at_x + hi * D.per) * D.vol * (hi + h[min(i + 1, NP)])};
          cx wt[4] = {cx(0), cx(0), cx(0), cx(0)};
          for (int l = 0; l < NILEV; ++l) {
            ILevel T = lv[l];
            if (!(T.nt > 0)) continue;
            for (int k = 0; k < 2; ++k) { T.e[k] *= bn[k].g; T.c[k] *= bp[k].g; }
            const real q[2] = {T.cn * nn[0], T.cn * nn[1]}, r[2] = {T.cp * pp[0], T.cp * pp[1]};
            const real e = T.e[0] + T.e[1], c = T.c[0] + T.c[1], a = q[0] + q[1] + r[0] + r[1] + e + c, ia = 1 / a;
            const real full = (q[0] + q[1] + c) * ia, empty = (r[0] + r[1] + e) * ia, charged = T.charged != 0 ? real(0.5) : real(0);
            const Follow to(a, lap, dt);
#pragma unroll
            for (int j = 0; j < 4; ++j) {                      // by ln n left, right, ln p left, right
              const int b = j & 1;                               // a fixed occupation's rates
              const real dq = j < 2 ? q[b] * bn[b].s * empty + T.e[b] * bn[b].u * full : real(0);
              const real dr = j < 2 ? real(0) : r[b] * bp[b].s * full + T.c[b] * bp[b].u * empty, df = (dq - dr) * ia;
              const cx ch = charged * T.nt * df * to.store;
#pragma unroll
              for (int k = 0; k < 2; ++k) {
                const bool here = (j & 1) == k;
                const cx Rn = T.nt * (cx(here ? dq : real(0)) - (q[k] + T.e[k]) * df * to.rate);
                const cx Rp = T.nt * (cx(here ? dr : real(0)) + (r[k] + T.c[k]) * df * to.rate);
                cx (*const in)[2] = k ? (here ? ownR : backR) : (here ? own : far);
                in[0][j >> 1] += ch; in[1][j >> 1] += Rn; in[2][j >> 1] += Rp;
                wt[j] -= far_x[k] * (Rp - Rn + lap * ch);
              }
            }
          }
          row[0] += wt[0] - wt[2]; row[1] += wt[0]; row[2] += wt[2];
          late[0] = wt[1] - wt[3]; late[1] = wt[1]; late[2] = wt[3];
        }
        qn += own[0][0]; qp += own[0][1]; Rnn += own[1][0]; Rnp += own[1][1]; Rpn += own[2][0]; Rpp += own[2][1];
      }
#endif
      const real nd = n * an0.s, pd = p * ap0.s;
      Rnn += nd * lap; Rpp += pd * lap;
      real ions = 0;
#if NI
      SPECIES ions += ds_[s_];                                 // by eta
#endif
      // ---- the rows (Poisson, electrons, holes, ions) in (v, f, g, h), and the elimination
      const real sP = 1 / (fl + fu + (nd + pd + ions) * H), sH = H * sP, a00 = fl * sP, c00 = fu * sP;
      const real in = vol * fmin(1 / n, real(1e33)), ip = vol * fmin(1 / p, real(1e33)),
                 dF = n > real(1e-20) && !deep_n ? (Fn - Fnl) / n : n0.F - Ln.F, dG = p > real(1e-20) && !deep_p ? (Fp - Fpl) / p : p0.F - Lp.F;
#if STAT
      const real dS = SUM(n0) - SUM(Ln), dT = SUM(p0) - SUM(Lp);
#else
      const real dS = dF, dT = dG;
#endif
      const real t1 = 1 / (n0.c + Ln.c + fabs(Rnn.re) * in + fabs(Rnn.im) * in + fabs(dF));
      const real t2 = 1 / (p0.c + Lp.c + fabs(Rpp.re) * ip + fabs(Rpp.im) * ip + fabs(dG));
      const real u1 = -in * t1, u2 = -ip * t2;
      const real a10 = Ln.e * t1 - u1 * by_l, a11 = Ln.c * t1, c10 = n0.e * t1 + u1 * by_r;
      const real a20 = -Lp.e * t2 - u2 * by_l, a22 = Lp.c * t2, c20 = -p0.e * t2 + u2 * by_r;
      cx N[NU][NU], m[NU][NU], low[NU][NU], inv[NU];
#pragma unroll
      for (int r = 0; r < NU; ++r)
#pragma unroll
        for (int c = 0; c < NU; ++c) N[r][c] = 0;
      N[0][0] = -sH * (cx(nd + pd + ions) + qn - qp); N[0][1] = -sH * (cx(nd) + qn); N[0][2] = sH * (cx(pd) - qp);
      N[1][0] = cx(dS * t1) + u1 * (Rnn - Rnp); N[1][1] = cx(dS * t1) + u1 * Rnn; N[1][2] = u1 * Rnp;
      N[2][0] = cx(-dT * t2) + u2 * (Rpn - Rpp); N[2][1] = u2 * Rpn; N[2][2] = cx(dT * t2) + u2 * Rpp;
      cx m11 = cx(-(n0.o + SUM(Ln)) * t1) + u1 * Rnn, m22 = cx(-(p0.o + SUM(Lp)) * t2) + u2 * Rpp;   // N11 - c11, N22 - c22
#if NI
      SPECIES N[0][3 + s_] = -Z(s_) * ds_[s_] * sH;
#endif
#if NIF
      cx ba[3][3], fa[3][3];
      {
        const real u[3] = {-sH, u1, u2};
        for (int o = 0; o < 3; ++o) {
          ba[o][0] = u[o] * (back[o][0] - back[o][1]); ba[o][1] = u[o] * back[o][0]; ba[o][2] = u[o] * back[o][1];
          fa[o][0] = u[o] * (far[o][0] - far[o][1]); fa[o][1] = u[o] * far[o][0]; fa[o][2] = u[o] * far[o][1];
        }
        if (wide) for (int o = 0; o < 3; ++o) {
          cx to[NU];
#pragma unroll
          for (int c = 0; c < NU; ++c) to[c] = (c < 3 ? ba[o][c < 3 ? c : 0] : cx(0)) - (ba[o][0] * M_(0, c) + ba[o][1] * M_(1, c) + ba[o][2] * M_(2, c));
          for (int c = 0; c < NU; ++c) N[o][c] += to[c];
          if (o == 1) m11 += to[1];
          if (o == 2) m22 += to[2];
        }
      }
#endif
      const cx x1_ = a10 * M_(0, 1) + a11 * M_(1, 1), x2_ = a20 * M_(0, 2) + a22 * M_(2, 2);
      m11 -= x1_; m22 -= x2_;
#pragma unroll
      for (int c = 0; c < NU; ++c) {
        N[0][c] -= a00 * M_(0, c); N[1][c] -= a10 * M_(0, c) + a11 * M_(1, c); N[2][c] -= a20 * M_(0, c) + a22 * M_(2, c);
      }
#if NI
      cx cq[NI][2], qo[NI][NU], ti[NI];
      SPECIES {
        const int r = 3 + s_;
        ti[s_] = 0;
        if (IN(S.ion, s_)) {
          const Reg& R = rg[REGION(S.ion, s_)];
          const bool open = ON(S.ion, s_) && !frozen;
          if (i == R.first || frozen) for (int c = 0; c < NU; ++c) qa[s_][c] = 0;
          if (i == R.first) for (int q = 0; q < NREG; ++q) kz[q][s_] = 0;
          qa[s_][0] += Z(s_) * H * ds_[s_]; qa[s_][r] += H * ds_[s_];
          const cx k = open ? D.vol * lap : cx(1);
          const real F = den[s_] * SUMQ(q0[s_]), c1 = den[s_] * q0[s_].c, c0 = Z(s_) * den[s_] * q0[s_].e;
          const cx kq = k * qa[s_][r];
          const real t = 1 / (c1 + fabs(kq.re) + fabs(kq.im) + fabs(F));
          cq[s_][0] = c0 * t; cq[s_][1] = -(cx(den[s_] * q0[s_].o) + kq) * t;
#pragma unroll
          for (int c = 0; c < NU; ++c) N[r][c] = (cx(c == 0 ? Z(s_) * F : c == r ? F : real(0)) - k * qa[s_][c]) * t;
          kz[REGION(S.ion, s_)][s_] -= cd((double)(H * den[s_]));
          ti[s_] = k * t;
        } else {
          for (int c = 0; c < NU; ++c) N[r][c] = real(-(c == r));
          cq[s_][0] = 0; cq[s_][1] = real(-1);
        }
        for (int c = 0; c < NU; ++c) qo[s_][c] = IN(S.ion, s_) ? qa[s_][c] : cx(0);
      }
#endif
#pragma unroll
      for (int r = 0; r < NU; ++r)
#pragma unroll
        for (int c = 0; c < NU; ++c) m[r][c] = N[r][c];
      m[0][0] -= cx(c00); m[1][0] -= cx(c10); m[2][0] -= cx(c20); m[1][1] = m11; m[2][2] = m22;
#if NIF
      if (wide) for (int o = 0; o < 3; ++o) for (int c = 0; c < 3; ++c) N[o][c] += fa[o][c];
#endif
#if NI
      SPECIES { m[3 + s_][0] -= cq[s_][0]; m[3 + s_][3 + s_] = cq[s_][1]; }
#endif
      factor(m, low, inv);
#pragma unroll
      for (int c = 0; c < NU; ++c) {
        cx z[NU];
#pragma unroll
        for (int r = 0; r < NU; ++r) z[r] = N[r][c];
        apply(m, low, inv, z);
#pragma unroll
        for (int r = 0; r < NU; ++r) M_(r, c) = z[r];
      }
      const real c_ = -at_x * vol;
      row[0] += c_ * (wn - wp); row[1] += c_ * wn; row[2] += c_ * wp;
#if NI
      SPECIES if (!ON(S.ion, s_) || frozen) for (int r = 0; r < NU; ++r) M_(r, 3 + s_) = real(r == 3 + s_);
      SPECIES {
        cx q[NU];
#pragma unroll
        for (int c = 0; c < NU; ++c) {
          q[c] = qa[s_][c];
#pragma unroll
          for (int r = 0; r < NU; ++r) q[c] -= qa[s_][r] * M_(r, c);
        }
        for (int c = 0; c < NU; ++c) qa[s_][c] = q[c];
      }
      if (!frozen) {
        SPECIES if (IN(S.ion, s_)) {                           // a region's ends, as in transient.cu
          const int g_ = REGION(S.ion, s_);
          const Reg& R = rg[g_];
          const real old = den[s_], fz = at_x * Z(s_) * vol;
          tcz[g_] -= fz * old * lap;
#pragma unroll
          for (int end = 0; end < 2; ++end) if (i == (end ? R.last : R.first)) {
            const bool con = R.contact & (end ? 2 : 1);
            const double eta = hq0[s_] + Z(s_) * (end ? vb : D.v0);
            const Band b_ = con ? filled(eta, S.ks[s_]) : iq0[s_];
            const real c = (end ? R.wr : R.wl) * (con ? expd(eta) * b_.g : den[s_]), cs = c * b_.s;
            hold[g_] += c;
            re[g_][3 + s_] += cx(cs);
            if (!con) re[g_][0] += cx(Z(s_) * cs);
            if (con && end) late_z[g_] = Z(s_) * cs;
          }
        }
#pragma unroll
        for (int q = 0; q < NREG; ++q) {
          cx b[NU];
          b[0] = -(a00 * tz[q][0]); b[1] = -(a10 * tz[q][0] + a11 * tz[q][1]); b[2] = -(a20 * tz[q][0] + a22 * tz[q][2]);
          SPECIES b[3 + s_] = cx(kz[q][s_]) * ti[s_];
#if NIF
          if (wide) for (int o = 0; o < 3; ++o) b[o] -= ba[o][0] * tz[q][0] + ba[o][1] * tz[q][1] + ba[o][2] * tz[q][2];
#endif
          apply(m, low, inv, b);
          SPECIES {
            cx k = 0;
            for (int c = 0; c < NU; ++c) k += qo[s_][c] * b[c];
            kz[q][s_] += cd(k);
          }
          for (int c = 0; c < NU; ++c) { tz[q][c] = b[c]; tcz[q] += row[c] * b[c]; }
        }
#pragma unroll
        for (int g_ = 0; g_ < NREG; ++g_) {
#pragma unroll
          for (int q = 0; q < NREG; ++q) for (int c = 0; c < NU; ++c) tez[g_][q] += re[g_][c] * tz[q][c];
          cx to[NU];
#pragma unroll
          for (int c = 0; c < NU; ++c) {
            to[c] = re[g_][c];
#pragma unroll
            for (int o = 0; o < NU; ++o) to[c] -= re[g_][o] * M_(o, c);
          }
          for (int c = 0; c < NU; ++c) re[g_][c] = to[c];
        }
      }
#endif
      {
        cx to[NU];
#pragma unroll
        for (int c = 0; c < NU; ++c) {
          to[c] = row[c];
#pragma unroll
          for (int o = 0; o < NU; ++o) to[c] -= row[o] * M_(o, c);
        }
#if NIF
        for (int c = 0; c < 3; ++c) to[c] += late[c];
#endif
        for (int c = 0; c < NU; ++c) row[c] = to[c];
      }
      if (i == NP) {
        J0 = n * SUM(n0); J1 = n * n0.c; J2 = cx(n * n0.e) - (D.vol * fu) * lap; J3 = p * SUM(p0); J4 = p * p0.c; J5 = -p * p0.e;
      }
    }
    at_x += hi * D.per;
    Fnl = Fn; Fpl = Fp; deep_n = f0 + v0 + S.on < LEAST; deep_p = g0 - v0 - S.op < LEAST; v0 = v1; f0 = f1; g0 = g1; Ln = n1; Lp = p1; hm = hi; epsm = S.eps;
#if STAT
    an0 = an1; ap0 = ap1;
#endif
#if NI
    SPECIES hq0[s_] = hq1[s_];
#endif
#if FIELD
    fnl = fmn; fpl = fmp; snl = sn_; spl = sp_; dvl = dv;
    if (i < NP && last) X_ = mo[si + 1];
#endif
    if (i < NP) { hi = h[i + 1]; if (last) S = sg[++si]; }
  }
  // ---- the current's change per volt at the right contact, x(NP + 1) = wr (1, -1, 1)
#define CURRENT(D0_, D1_, D2_, LN_, LP_) (J3 * (LP_) + J4 * (D2_) + J5 * (D0_) - (J0 * (LN_) + J1 * (D1_) + J2 * (D0_)))
  const cx h0 = M_(0, 0) - M_(0, 1) + M_(0, 2), h1 = M_(1, 0) - M_(1, 1) + M_(1, 2), h2 = M_(2, 0) - M_(2, 1) + M_(2, 2);
  cx slope = CURRENT(h0, h1, h2, -(h1 + h0), h0 - h2) + row[0] - row[1] + row[2];
#if NI
  if (!frozen) {                                               // the regions' numbers stay
    cd B[NREG][NREG];
    for (int q = 0; q < NREG; ++q) {
      for (int c = 0; c < NREG; ++c) B[q][c] = -cd(tez[q][c]);
      B[q][q] += cd(rg[q].tot + hold[q]);
      per[q] = cd(re[q][0] - re[q][1] + re[q][2] + late_z[q]);
    }
    for (int q = 0; q < NREG; ++q) {
      const cd i_ = 1.0 / B[q][q];
      for (int c = 0; c < NREG; ++c) B[q][c] *= i_;
      per[q] *= i_;
      for (int r = 0; r < NREG; ++r) if (r != q) {
        const cd k = B[r][q];
        for (int c = 0; c < NREG; ++c) B[r][c] -= k * B[q][c];
        per[r] -= k * per[q];
      }
    }
    for (int q = 0; q < NREG; ++q)
      slope += (CURRENT(-tz[q][0], -tz[q][1], -tz[q][2], tz[q][1] + tz[q][0], tz[q][2] - tz[q][0]) + tcz[q]) * cx(per[q]);
  }
#endif
  A.Y[2 * (size_t)item] = (float)(D.jn * wr * slope.re);
  A.Y[2 * (size_t)item + 1] = (float)(D.jn * wr * slope.im);
}
