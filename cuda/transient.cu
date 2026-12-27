// Transients of a queue of devices without mobile ions in one CUDA kernel: a thread is a lane, a lane
// takes one device through its time steps (Poisson's start, a steady state, every step) and
// then the next one from the queue. Each pass of the outer loop is one Newton step of every lane,
// whatever time step it is at. Steps at t = 0 are steady states: a J-V curve is several. The equations are `jaxdd.transient`'s: implicit Euler, the traps'
// occupations solved exactly over a step from the densities at its end, the internal voltage an
// unknown at the open circuit and with a series resistance. State, fluxes and elimination are
// curve.cu's. What time adds, in FP32:
//
// - The potential's gauge is the left contact's: the whole applied voltage is at the right one. A
//   change of it in both contacts moves nothing between two points, so the internal voltage enters
//   by the right boundary alone, x(NP+1) = wr dV. The current of the last interval gives dV before
//   the way back: no border, no second right-hand side.
// - A density's change over the step is -n expm1(-(change of ln n)), from the change that the lane
//   keeps, not a difference of two densities. Poisson's equation over a step is the one of the
//   changes: with the charge's round-off in it, its displacement current at 1 ns would be 0.1 A/m^2.
// - A level's occupation is kept as the smaller of the full (f) and the empty share (-(1 - f)).
//   What a step adds to the steady state's capture is formed from f_old - f_steady alone, and a
//   step shorter than the level's time adds the change to f_old: formed as f_steady plus the rest,
//   an occupation of 1e-5 loses it, and a hundred steps of 1 ps move the current by 0.4 A/m^2.
//
// With NPAR > 0 also the derivatives of V and J in NPAR parameters, forward through the steps. The
// Newton matrix is the residual's derivative in the state, so a step's tangents solve
// dR/dx x' = -(dR/dp + dR/dx_old x_old'): one more right-hand side per parameter in the same two
// sweeps. Solved for is the tangents' change over the step, from the residual's tangent at the old
// ones: with the tangents themselves the traps' charge and the currents that fill them agree to
// round-off only, 1e-2 of dV at 1e25 traps per m^3. Their differences between points are kept as
// such: a current is a large conductance times those. They go along with a step's last Newton step,
// whose matrix is that of the solution to about 1e-5. The lanes of a warp take such a pass together (`tan`), the others wait. Which fields
// a parameter moves is known when compiling (P_*, a bit per parameter); the rest costs nothing.
//
// Compiled with NP, NSEG, NLEV (trap levels), REAL, POISSON_TOL, STOP, SPREAD, PACK, STEADY (1: no
// step has a time); NPAR and, with
// it, P_BAND .. P_VOL, NEAR (the step size below which the next pass takes the tangents) and WAIT
// (that pass comes once 1 in WAIT of a warp's lanes is ready).
struct Seg {           // a run of points with one material; point i's own values and its right edge's
  double on, op;       // offset_n/V_T - ln N0, offset_p/V_T + ln N0
  float mun, mup;      // mobilities of the edge i -> i+1, in the unit of the rows
  float eps;           // 2 eps V_T / (q N0 L^2)
  float kd, ni2, dop;  // direct recombination, the fixed charge (acceptors positive)
  int end, pad;        // the last point of the run
};
struct Level { float cn, cp, cn0, cp0, nt, charged; };  // C_n N0, C_p N0, C_n n_t0, C_p p_t0; 1: a donor or acceptor, +-1
struct Dev {
  double v0, vL, dv;   // contacts at 0 V, in V_T; half the voltage's sign over V_T
  double lnL, lpL, lnR, lpR;          // ln n, ln p at the contacts, in N0
  double wl, wr, gp;   // the start's linear Fermi level: f = -w - v, g = w + gp + v
  double R, Gsh;       // series resistance, shunt's conductance
  float vol;           // L^2/2 in the unit of the rows
  float jn;            // the unit of the current, signed
  float floor;         // n_floor over N0
  float jscale;        // the current's scale (batch's J_scale) in its unit
  int first, count;    // its steps
};
// The derivatives in one parameter: of the fields above, _r relative to the field itself
struct DSeg { float on, op, mun_r, mup_r, eps_r, kd, ni2, dop; };
struct DLevel { float cn, cp, cn0, cp0, nt; };
struct DDev { float v0, vL, lnL, lpL, lnR, lpR, R, Gsh, vol_r, jn_r; };
struct Step { double t, V; float G; int flags; };       // flags: OC, RELATIVE to the last open circuit's voltage, JUMP
enum { OC = 1, RELATIVE = 2, JUMP = 4 };                 // JUMP: light or voltage not as the step before goes on
struct Lane {
  double Vint, Vref, Th[4];           // the internal voltage, the last open circuit's external one; times
  real E[2];                          // the internal voltage's last changes
  real s1, s2, was, tan;              // the last two steps' sizes; the last time step's 1/dt; 1: tangents next
  // stage 0 Poisson and 1 the steady state at 0 V or, in light, the open circuit, the traps
  // neutral; 2 and 3 the same with their charge; 4 the steps
  int dev, stage, k, it, fresh, nh;
};
struct Point {         // a warp's data at one point
  double v[W], f[W], g[W];
  real e[3][W];                        // the changes of (v, f, g) over the present step
  num e1[THREE][W];                    // ... over the step before
  float h[W], G[W];                    // interval, generation
  num m[4][THREE][W];                  // M's rows, s
#if NLEV
  real o[NLEV][W];                     // each level's occupation at the step's start
#endif
#if NPAR
  real x[NPAR][3][W], dx[NPAR][3][W];  // the tangents of (v, f, g), and their differences to the next point
  real sx[NPAR][3][W];                 // their last change, or the elimination's right-hand sides
#if NLEV
  real ko[2][NLEV][W];                 // an occupation's derivatives in ln n, ln p at the step's end
  real xo[NLEV][NPAR][W];              // its tangents at the state's old ones: the last change to be added
#endif
#endif
};
struct LaneTan;
#if NPAR
struct LaneTan { double V[NPAR], ref[NPAR]; };               // of the internal voltage, of Vref
#define HAS(P_, a_) (((P_) >> (a_)) & 1u)
constexpr __device__ int gen_index(int a) { return a == 0 ? 0 : gen_index(a - 1) + (int)HAS(P_GEN, a - 1); }
#define EACH _Pragma("unroll") for (int a = 0; a < NPAR; ++a)
#endif
struct Args {
  Point* pts; Lane* lanes;
  const Dev* dev; const Seg* seg; const Level* lev; const float *h, *G; const Step* step;
  double* V; float* J; u8* its; u32* queue; u32* steps;
  const DDev* ddev; const DSeg* dseg; const DLevel* dlev; const float* dG; LaneTan* dlane; float *dV, *dJ;
  int ndev, iters, maxit, pad;
};

// Point I_ at the start of the pass: as stored, or at a new step the last ones extrapolated
#define LOAD(I_, V_, F_, G_, EV_, EF_, EG_)                                                  \
  double V_ = pt[I_].v[w], F_ = pt[I_].f[w], G_ = pt[I_].g[w];                               \
  real EV_ = pt[I_].e[0][w], EF_ = pt[I_].e[1][w], EG_ = pt[I_].e[2][w];                     \
  if (fresh) {                                                                               \
    READ(pt[I_].e1, eo_, fo_, go_)                                                           \
    EV_ = co[0] * EV_ + co[1] * eo_; EF_ = co[0] * EF_ + co[1] * fo_; EG_ = co[0] * EG_ + co[1] * go_; \
    const real n_ = EF_ + EV_, p_ = EG_ - EV_;                                               \
    EV_ = clamp(EV_, 10);                                                                    \
    EF_ = fabs(n_) > 5 ? clamp(n_, 5) - EV_ : EF_;                                           \
    EG_ = fabs(p_) > 5 ? clamp(p_, 5) + EV_ : EG_;                                           \
    V_ += (double)EV_; F_ += (double)EF_; G_ += (double)EG_;                                 \
  }

extern "C" __global__ void transients(Args A) {
  const int id = blockIdx.x * blockDim.x + threadIdx.x, w = id & 31;
  Point* const pt = A.pts + (size_t)(id >> 5) * (NP + 1);      // pt[i]: point i (0: h alone)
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
        L.stage = L.it = L.fresh = L.k = L.nh = 0;
        L.s1 = L.s2 = real(1e30); L.Vint = L.Vref = 0; L.E[0] = L.E[1] = L.was = L.tan = 0;
#if NPAR
        EACH A.dlane[id].V[a] = A.dlane[id].ref[a] = 0;
#endif
        const float *h = A.h + (size_t)d * (NP + 2), *G = A.G + (size_t)d * (NP + 2);
        double x = 0;
        for (int i = 0; i <= NP; ++i) {
          const double v = D.v0 + x * (D.vL - D.v0), ef = D.wl + x * (D.wr - D.wl);
          pt[i].h[w] = h[i]; pt[i].G[w] = G[i];
          pt[i].v[w] = v; pt[i].f[w] = -ef - v; pt[i].g[w] = ef + D.gp + v;
          for (int o = 0; o < 3; ++o) pt[i].e[o][w] = 0;
          KEEP(pt[i].e1, 0, 0, 0)
          x += h[i];
        }
      }
    }
#if NPAR
    const bool tangents = L.dev >= 0 && L.tan > 0;
    {                                                          // a warp's lanes take tangents together
      const int ready = __popc(__ballot_sync(0xffffffffu, tangents)), all = __popc(__ballot_sync(0xffffffffu, L.dev >= 0));
      if (tangents != (ready * WAIT >= all)) continue;
    }
    const DDev* const dd = A.ddev + (size_t)max(L.dev, 0) * NPAR;
    const DSeg* const ds = A.dseg + (size_t)max(L.dev, 0) * NPAR * NSEG;
    const DLevel* const dl_ = A.dlev + (size_t)max(L.dev, 0) * NPAR * NSEG * NLEV;
    real ts[NPAR][3], tF[NPAR][2], tc[NPAR], row[3] = {0, 0, 0}, at_x = 0;
#endif
#if !NPAR
    const bool tangents = false;
#endif
    if (L.dev < 0) continue;
    ++done_steps;

    const Seg* const sg = A.seg + (size_t)L.dev * NSEG;
    Step at = A.step[D.first + L.k];
    const bool lit_oc = at.G > 0 && at.flags & OC;             // step 0 is what stage 3 would solve
    if (L.stage < 4 && at.G > 0) at.flags = OC;                // the start in light: at the open circuit
    const bool fresh = L.fresh, poisson = L.stage == 0 || L.stage == 2, moving = !STEADY && L.stage == 4 && at.t > 0;
    const real dt = moving ? (real)(at.t - (L.was > 0 ? L.Th[0] : 0.0)) : real(0), dti = moving ? 1 / dt : real(0);
    real co[2] = {0, 0};
    if (fresh) {                                               // Lagrange's weights, on the changes
      if (L.stage == 4 && !(at.flags & JUMP)) {                // in time, between steady states in the voltage
        const double here = moving ? at.t : at.V;
        double l[3] = {0, 0, 0};
        const int nh = L.nh < 2 ? L.nh : 2;
        for (int a = 1; a <= nh; ++a) {
          l[a] = 1;
          for (int c = 0; c <= nh; ++c) if (c != a) l[a] *= (here - L.Th[c]) / (L.Th[a] - L.Th[c]);
        }
        co[1] = -l[2]; co[0] = co[1] - l[1];
      }
      const real most = real(5) / (real)fabs(2 * D.dv);
      const real e = clamp(co[0] * L.E[0] + co[1] * L.E[1], most);
      L.E[1] = L.E[0]; L.E[0] = e; L.Vint += (double)e;
    }

    // ---- forward: assembly by intervals and the block elimination
    Seg S = sg[0];
    int si = 0;
    const real wr = (real)(-2 * D.dv);                         // the right contact's potential per volt
    const double vb = D.vL - 2 * D.dv * L.Vint;
    double v0 = D.v0, f0 = D.lnL - D.v0 - S.on, g0 = D.lpL + D.v0 + S.op;
    real M[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, s[3] = {0, 0, 0};  // the contact does not move
    Side Ln, Lp;
    real hm = 0, epsm = 0, dvm = 0, hi = pt[0].h[w], Dl = 0, Fnl = 0, Fpl = 0;  // the left interval's
    real ev0 = 0, ef0 = 0, eg0 = 0, dem = 0;
    // Neutral levels hold charge that Poisson does not see: the current changes along the device by
    // what they take, `held` up to a point; `mean` its average, as jaxdd averages the current
    real held = 0, mean = 0;
#if NPAR
    if (tangents) EACH {
      const real don = HAS(P_BAND, a) ? ds[a * NSEG].on : 0.f, dop = HAS(P_BAND, a) ? ds[a * NSEG].op : 0.f;
      const real b[3] = {dd[a].v0, dd[a].lnL - dd[a].v0 - don, dd[a].lpL + dd[a].v0 + dop};
      for (int o = 0; o < 3; ++o) { ts[a][o] = moving ? real(0) : b[o]; pt[0].x[a][o][w] = b[o]; }
      tc[a] = 0;
    }
#endif
    // The current over an interval, F (1 + x) + c d + e d0 and the displacement's: three, whose
    // spread is what FP32 left of the balance, and the last one, which gives the voltage
    real Jm[4][8];
    const int at_j[4] = {NP * 3 / 8, NP / 2, NP * 5 / 8, NP};
    for (int i = 0; i <= NP; ++i) {
      const bool last = i == S.end;
      double on1 = S.on, op1 = S.op;
      if (last && i < NP) { on1 = sg[si + 1].on; op1 = sg[si + 1].op; }
      double v1, f1, g1;
      real ev1 = wr * L.E[0], ef1 = -ev1, eg1 = ev1;
      if (i < NP) {
        LOAD(i + 1, a, b, c, ea, eb, ec)
        v1 = a; f1 = b; g1 = c; ev1 = ea; ef1 = eb; eg1 = ec;
      } else { v1 = vb; f1 = D.lnR - vb - on1; g1 = D.lpR + vb + op1; }
      const real dv = (real)(v1 - v0), ih = 1 / hi, de = ev1 - ev0;
      Side n0, n1, p0, p1;
      edge(dv + (real)(on1 - S.on), (real)(f1 - f0), S.mun * ih, n0, n1);
      edge(-dv - (real)(op1 - S.op), (real)(g1 - g0), S.mup * ih, p0, p1);
      const double tn = f0 + v0 + S.on, tp = g0 - v0 - S.op;
      const real n = expd(tn), p = expd(tp), fu = S.eps * ih, Dr = fu * (moving ? de : dv), Fn = n * n0.F, Fp = p * p0.F;
#if NPAR
      const real un_ = moving ? -n * expm1(-(ef0 + ev0)) : real(0), up_ = moving ? -p * expm1(-(eg0 - ev0)) : real(0);
      const real vol_ = i ? D.vol * (hi + hm) : real(0), k_ = S.kd * n * p;
      // The residuals' tangents (charge, electrons, holes) at the step's state and the old tangents: Xn
      // and Xp of ln n and ln p, Yn and Yp their last changes. A point's numbers are read at once and
      // before anything is written: one after the other each would be waited for
      real wn = 0, wp = 0, ty[NPAR][3], Xn[NPAR], Xp[NPAR], Yn[NPAR], Yp[NPAR];
      if (tangents) {
        real g[NPAR][3], gen[NPAR];
        EACH {
          const real x0 = pt[i].x[a][0][w], x1 = pt[i].x[a][1][w], x2 = pt[i].x[a][2][w];
          const real y0 = pt[i].sx[a][0][w], y1 = pt[i].sx[a][1][w], y2 = pt[i].sx[a][2][w];
          for (int o = 0; o < 3; ++o) { const real d = pt[i].dx[a][o][w]; g[a][o] = moving ? d : real(0); }
          Xn[a] = moving ? x1 + x0 : real(0); Xp[a] = moving ? x2 - x0 : real(0); Yn[a] = y1 + y0; Yp[a] = y2 - y0;
          gen[a] = HAS(P_GEN, a) ? A.dG[((size_t)L.dev * NGEN + gen_index(a)) * (NP + 2) + i] * at.G : real(0);
        }
        EACH {
          const DSeg& e = ds[a * NSEG + si];
          real jn = 0, jp = 0;                                 // the bands' steps to the next point
          if (HAS(P_BAND, a)) {
            Xn[a] += e.on; Xp[a] -= e.op;
            if (last && i < NP) { jn = ds[a * NSEG + si + 1].on - e.on; jp = ds[a * NSEG + si + 1].op - e.op; }
          }
          const real fn = Fn * (Xn[a] + (HAS(P_FLUX, a) ? e.mun_r : 0.f)) + n * (n0.c * g[a][1] + n0.e * (g[a][0] + jn));
          const real fp = Fp * (Xp[a] + (HAS(P_FLUX, a) ? e.mup_r : 0.f)) + p * (p0.c * g[a][2] - p0.e * (g[a][0] + jp));
          if (i > 0) {
            const real k = k_ * (Xn[a] + Xp[a]) + (HAS(P_KD, a) ? e.kd * (n * p - S.ni2) - S.kd * e.ni2 : real(0)) - gen[a];
            ty[a][0] = moving ? un_ * Xn[a] - up_ * Xp[a] : n * Xn[a] - p * Xp[a];
            if (HAS(P_DOP, a) && !moving) ty[a][0] += e.dop;
            ty[a][1] = vol_ * (k + dti * un_ * Xn[a]) - (fn - tF[a][0]);
            ty[a][2] = vol_ * (k + dti * up_ * Xp[a]) - (fp - tF[a][1]);
          }
          tF[a][0] = fn; tF[a][1] = fp;
        }
      }
#endif
      if (i > 0) {
        const real H = hi + hm, vol = D.vol * H, ihm = 1 / hm;
        const real jump = S.eps == epsm ? real(0) : (S.eps - epsm) * (1 - real(0.5) * H * ihm) * ihm;
        const real fl = epsm * ihm + jump;
        // the rates of both carriers and their derivatives in ln n, ln p
        const real np = n * p;
        real Rn = S.kd * (np - S.ni2), Rp = Rn, Rnn = S.kd * np, Rnp = Rnn, Rpn = Rnn, Rpp = Rnn;
        real charge = moving ? real(0) : (real)S.dop, qn = 0, qp = 0, source = 0;
        const real dln = ef0 + ev0, dlp = eg0 - ev0;           // the changes of ln n, ln p over the step
#if NLEV
        {
          const Level* const lv = A.lev + ((size_t)L.dev * NSEG + si) * NLEV;
          const bool turn = fresh && moving;
          const real no = turn ? n * exp(-dln) : real(0), po = turn ? p * exp(-dlp) : real(0);
          for (int l = 0; l < NLEV; ++l) {
            const Level T = lv[l];
            if (!(T.nt > 0)) continue;
            real o = moving ? pt[i].o[l][w] : real(0);
            if (turn) {                                        // to the end of the last step, from its solution
              const real q = T.cn * no, r = T.cp * po, a = q + r + T.cn0 + T.cp0, ia = 1 / a;
              const real full = (q + T.cp0) * ia, empty = (r + T.cn0) * ia;
              if (L.was > 0 && a < L.was) {                    // a small change, added to what is small
                o += (o >= 0 ? o - full : empty + o) * expm1(-a / L.was);
                if (fabs(o) > real(0.5)) o += o > 0 ? real(-1) : real(1);
              } else {
                const real left = L.was > 0 ? (o >= 0 ? o - full : empty + o) * exp(-a / L.was) : real(0);
                o = full + left < real(0.5) ? full + left : left - empty;
              }
              pt[i].o[l][w] = o;
            }
            const real q = T.cn * n, r = T.cp * p, a = q + r + T.cn0 + T.cp0, ia = 1 / a;
            const real full = (q + T.cp0) * ia, empty = (r + T.cn0) * ia, srh = (q * r - T.cn0 * T.cp0) * ia;
            const real qa = q * ia, ra = r * ia, sn = qa * (r - srh), sp = ra * (q - srh);
#if NPAR
            if (tangents) {
              // Linear in the tangents of ln n, ln p and of the distance from `full`, gd: the factors
              // are every parameter's. Only what moves the level itself has terms of its own
              const real x = a * dt, E = moving ? exp(-x) : real(0), om = moving ? -expm1(-x) : real(1);
              const real m = moving ? om / x : real(0), gap = !moving ? real(0) : o >= 0 ? o - full : empty + o;
              const real dl = gap * m, an = q + T.cn0, gE = gap * E * dt, gm = gap * (E - m) * ia, nv = T.nt * vol;
              const real fq = qa * empty, fr = -ra * full, share = moving ? -gap * om : T.charged > 0 ? -empty : full;
              const real kn0 = pt[i].ko[0][l][w], kp0 = pt[i].ko[1][l][w], kn = fq * om - q * gE, kp = fr * om - r * gE;
              const real An = nv * (sn - q * dl - an * gm * q), Ap = nv * (sp - an * gm * r), Ag = -nv * an * m;
              const real ndt = vol * dti, far = at_x * vol * dti;
              real od[NPAR];                                   // the occupation's tangent
              EACH od[a] = pt[i].xo[l][a][w];
              if (moving && T.charged == 0) { wn -= T.nt * dti * kn; wp -= T.nt * dti * kp; }
              const real ia_ = ia, aq = q, ar = r;
              const Level* const T_ = &T;
              const DLevel* const e_ = dl_ + si * NLEV + l;
              EACH {
                real fulld = fq * Xn[a] + fr * Xp[a], swing = gE * (aq * Xn[a] + ar * Xp[a]), cv = An * Xn[a] + Ap * Xp[a];
                if (HAS(P_RATE, a)) {
                  const DLevel& e = e_[a * NSEG * NLEV];
                  const real qd = e.cn * n, rd = e.cp * p, and_ = qd + e.cn0, ad = and_ + rd + e.cp0;
                  fulld += (qd + e.cp0 - full * ad) * ia_; swing += gE * ad;
                  cv += nv * (((qd * ar - e.cn0 * T_->cp0) + (aq * rd - T_->cn0 * e.cp0) - srh * ad) * ia_ - and_ * dl - an * gm * ad);
                }
                const real gd = moving ? od[a] + kn0 * Yn[a] + kp0 * Yp[a] - fulld : real(0);
                const real grow = -(gd * om + swing);          // over the step
                real ch = T_->nt * (moving ? grow : fulld);
                cv += Ag * gd;
                if (HAS(P_NT, a)) { const real nt_ = e_[a * NSEG * NLEV].nt; cv += nt_ * vol * (srh - an * dl); ch += nt_ * share; }
                // it takes holes at the rate of the electrons less its charge's: exactly, not to round-off
                ty[a][1] += cv; ty[a][2] += cv - ndt * ch;
                if (T_->charged != 0) ty[a][0] += ch; else tc[a] += far * ch;
                od[a] = fulld + (gd * E - swing);
              }
              EACH pt[i].xo[l][a][w] = od[a];
              pt[i].ko[0][l][w] = kn; pt[i].ko[1][l][w] = kp;
            }
#endif
            if (!moving) {
              Rn += T.nt * srh; Rp += T.nt * srh; Rnn += T.nt * sn; Rpn += T.nt * sn; Rnp += T.nt * sp; Rpp += T.nt * sp;
              if (T.charged != 0 && L.stage >= 2) {
                charge += T.nt * (T.charged > 0 ? -empty : full);
                qn += T.nt * qa * empty; qp -= T.nt * ra * full;
              }
            } else {
              // f relaxes to `full` by e^-x, its mean over the step by m = (1 - e^-x)/x
              const real x = a * dt, E = exp(-x), om = -expm1(-x), m = om / x;
              const real gap = o >= 0 ? o - full : empty + o, dl = gap * m, an = q + T.cn0, ap = r + T.cp0;
              const real dn = qa * (gap * (E - m) - empty * m), dp = ra * (gap * (E - m) + full * m);
              Rn += T.nt * (srh - an * dl); Rp += T.nt * (srh + ap * dl);
              Rnn += T.nt * (sn - q * dl - an * dn); Rnp += T.nt * (sp - an * dp);
              Rpn += T.nt * (sn + ap * dn); Rpp += T.nt * (sp + r * dl + ap * dp);
              if (T.charged != 0) {
                charge -= T.nt * gap * om;
                qn += T.nt * q * (empty * om * ia - gap * E * dt); qp -= T.nt * r * (full * om * ia + gap * E * dt);
              } else source += T.nt * gap * om * dti;
            }
          }
        }
#endif
        real rise = expdiff(n, p, tn, tp);                     // n - p, or its change over the step
        real net_n = pt[i].G[w] * at.G - Rn, net_p = pt[i].G[w] * at.G - Rp;
        if (moving) {
          const real un = -n * expm1(-dln), up = -p * expm1(-dlp);
          rise = un - up; net_n -= dti * un; net_p -= dti * up; Rnn += dti * n; Rpp += dti * p;
          held += vol * source;
        }
        // the rows (Poisson, electrons, holes) in the steps of (v, f, g), as in curve.cu
        const real sum = n + p + qn - qp, sP = 1 / (fl + fu + sum * H), sH = H * sP;
        const real a00 = fl * sP, c00 = fu * sP;
        real N00 = -sum * sH, N01 = -(n + qn) * sH, N02 = (p - qp) * sH;
        real y0 = -((Dr - Dl - jump * (moving ? dem : dvm)) - (rise + charge) * H) * sP;
        real a10 = 0, a11 = 0, a20 = 0, a22 = 0, c10 = 0, c11 = 0, c20 = 0, c22 = 0, y1 = 0, y2 = 0;
        real N10 = 0, N11 = -1, N12 = 0, N20 = 0, N21 = 0, N22 = -1;
#if NPAR
        if (tangents) EACH {
          real Fd = 0;
          if (HAS(P_EPS, a)) {
            const real e_ = ds[a * NSEG + si].eps_r, em_ = si && i - 1 == sg[si - 1].end ? ds[a * NSEG + si - 1].eps_r : e_;
            const real d_ = moving ? de : dv, dm_ = moving ? dem : dvm;
            Fd = e_ * fu * d_ - em_ * epsm * ihm * dm_ - (S.eps * e_ - epsm * em_) * (1 - real(0.5) * H * ihm) * ihm * dm_;
          }
          ty[a][0] = (ty[a][0] * H - Fd) * sP;
          if (HAS(P_VOL, a)) { ty[a][1] -= dd[a].vol_r * vol * net_n; ty[a][2] -= dd[a].vol_r * vol * net_p; }
        }
        real t1 = 0, t2 = 0;
#endif
        if (!poisson) {
          const real in = vol / n, ip = vol / p,
                     dF = n > real(1e-20) ? (Fn - Fnl) / n : n0.F - Ln.F,
                     dG = p > real(1e-20) ? (Fp - Fpl) / p : p0.F - Lp.F;
          real t = 1 / (n0.c + Ln.c + Rnn * in + fabs(dF));
          a10 = Ln.e * t; a11 = Ln.c * t; c10 = n0.e * t; c11 = n0.c * t;
          N10 = (dF - (Rnn - Rnp) * in) * t; N11 = (dF - Rnn * in) * t; N12 = -Rnp * in * t;
          y1 = -(dF + net_n * in) * t;
#if NPAR
          t1 = t / n;
#endif
          t = 1 / (p0.c + Lp.c + Rpp * ip + fabs(dG));
          a20 = -Lp.e * t; a22 = Lp.c * t; c20 = -p0.e * t; c22 = p0.c * t;
          N20 = (-dG - (Rpn - Rpp) * ip) * t; N21 = -Rpn * ip * t; N22 = (dG - Rpp * ip) * t;
          y2 = -(dG + net_p * ip) * t;
#if NPAR
          t2 = t / p;
#endif
        }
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
        SOLVE(M[0], M[3], M[6], N00, N10, N20)
        SOLVE(M[1], M[4], M[7], N01, N11, N21)
        SOLVE(M[2], M[5], M[8], N02, N12, N22)
        KEEP(pt[i].m[0], M[0], M[1], M[2])
        KEEP(pt[i].m[1], M[3], M[4], M[5])
        KEEP(pt[i].m[2], M[6], M[7], M[8])
        KEEP(pt[i].m[3], s[0], s[1], s[2])
#if NPAR
        if (tangents) {
          // `mean - held` at the last interval, minus the sum of x_i times what point i takes: a row
          // on the state, moved along with the elimination
          const real c_ = -at_x * vol;
          row[0] += c_ * (wn - wp); row[1] += c_ * wn; row[2] += c_ * wp;
          EACH {
            const real b0 = ty[a][0] - a00 * ts[a][0], b1 = ty[a][1] * t1 - a10 * ts[a][0] - a11 * ts[a][1],
                       b2 = ty[a][2] * t2 - a20 * ts[a][0] - a22 * ts[a][2];
            SOLVE(ts[a][0], ts[a][1], ts[a][2], b0, b1, b2)
            pt[i].sx[a][0][w] = ts[a][0]; pt[i].sx[a][1][w] = ts[a][1]; pt[i].sx[a][2][w] = ts[a][2];
            tc[a] += row[0] * ts[a][0] + row[1] * ts[a][1] + row[2] * ts[a][2];
          }
          const real r0 = row[0], r1 = row[1], r2 = row[2];
          row[0] -= r0 * M[0] + r1 * M[3] + r2 * M[6]; row[1] -= r0 * M[1] + r1 * M[4] + r2 * M[7];
          row[2] -= r0 * M[2] + r1 * M[5] + r2 * M[8];
        }
#endif
        for (int k = 0; k < 4; ++k) if (i == at_j[k]) {
          const real kd = D.vol * dti * fu;                    // the displacement current's
          Jm[k][0] = Fn; Jm[k][1] = n * n0.c; Jm[k][2] = n * n0.e - kd;
          Jm[k][3] = Fp; Jm[k][4] = p * p0.c; Jm[k][5] = -p * p0.e;
          Jm[k][6] = kd * de; Jm[k][7] = held;
        }
      }
      mean += hi * held;
#if NPAR
      at_x += hi;
#endif
      Dl = Dr; Fnl = Fn; Fpl = Fp;
      v0 = v1; f0 = f1; g0 = g1; Ln = n1; Lp = p1; hm = hi; dvm = dv; dem = de; epsm = S.eps;
      ev0 = ev1; ef0 = ef1; eg0 = eg1;
      if (i < NP) { hi = pt[i + 1].h[w]; if (last) S = sg[++si]; }
    }
// The current over interval K_ of the differences d and the left point's steps of ln n, ln p
#define CURRENT(K_, D0_, D1_, D2_, LN_, LP_)                                                 \
  (Jm[K_][3] * (LP_) + Jm[K_][4] * (D2_) + Jm[K_][5] * (D0_)                                 \
   - (Jm[K_][0] * (LN_) + Jm[K_][1] * (D1_) + Jm[K_][2] * (D0_)))

    // ---- the internal voltage's step, from the current over the last interval
    real step = 0, j3 = 0;
    if (L.stage == 4 || (!poisson && at.G > 0)) {
      // x(NP+1) = wr (1, -1, 1) step: neither ln n nor ln p moves there
      const real h0 = wr * (M[0] - M[1] + M[2]), h1 = wr * (M[3] - M[4] + M[5]), h2 = wr * (M[6] - M[7] + M[8]);
      const real fix = CURRENT(3, -s[0], -s[1], -s[2], 1 + s[1] + s[0], 1 + s[2] - s[0]) + Jm[3][6];
      const real slope = CURRENT(3, h0, h1, h2, -(h1 + h0), -(h2 - h0));
      const real lean = mean - Jm[3][7];
      const double Jx = (double)(D.jn * (fix + lean)) + D.Gsh * L.Vint;
      const double dJ = (double)(D.jn * slope) + D.Gsh;
      const double rest = at.flags & OC ? -Jx : at.V + (at.flags & RELATIVE ? L.Vref : 0.0) - L.Vint - D.R * Jx;
      const double by = at.flags & OC ? dJ : 1 + D.R * dJ;
      const real most = real(5) / fabs(wr);
      step = by > 0 ? (real)fmin(fmax(rest / by, -(double)most), (double)most) : (rest > 0 ? most : -most);
      j3 = fix + slope * step;
#if NPAR
      if (tangents) {
        const double all = (double)(D.jn * (slope + wr * (row[0] - row[1] + row[2]))) + D.Gsh;
        const double J0 = (double)(D.jn * (j3 + lean)), V0 = L.Vint + (double)step, J1 = J0 + D.Gsh * V0;
        EACH {
          const real bn = HAS(P_BAND, a) ? ds[a * NSEG + si].on : 0.f, bp = HAS(P_BAND, a) ? ds[a * NSEG + si].op : 0.f;
          // the contact's own tangents: at the start in the change, later in the old ones already
          const real b0 = moving ? 0.f : dd[a].vL, b1 = moving ? real(0) : dd[a].lnR - b0 - bn, b2 = moving ? real(0) : dd[a].lpR + b0 + bp;
          const double was = moving ? (double)A.dlane[id].V[a] : 0.0;
          const real d0 = M[0] * b0 + M[1] * b1 + M[2] * b2 - ts[a][0], d1 = M[3] * b0 + M[4] * b1 + M[5] * b2 - ts[a][1],
                     d2 = M[6] * b0 + M[7] * b1 + M[8] * b2 - ts[a][2];
          const real x0 = b0 - d0, x1 = b1 - d1, x2 = b2 - d2;
          real jd = CURRENT(3, d0, d1, d2, x1 + x0, x2 - x0) + tF[a][1] - tF[a][0] + tc[a]
                    + row[0] * b0 + row[1] * b1 + row[2] * b2;
          if (HAS(P_EPS, a)) jd += ds[a * NSEG + si].eps_r * Jm[3][6];
          if (HAS(P_VOL, a)) jd += dd[a].vol_r * (Jm[3][6] + lean);
          const double Jp = (double)(D.jn * jd) + dd[a].jn_r * J0 + dd[a].Gsh * V0 + D.Gsh * was;   // the voltage's tangent held
          const double Vp = at.flags & OC ? -Jp / all
                            : ((at.flags & RELATIVE ? (double)A.dlane[id].ref[a] : 0.0) - was - dd[a].R * J1 - D.R * Jp) / (1 + D.R * all);
          const double Je = Jp + all * Vp, Ve = was + Vp + dd[a].R * J1 + D.R * Je;
          A.dlane[id].V[a] = was + Vp;
          if (at.flags & OC) A.dlane[id].ref[a] = Ve;
          A.dV[(size_t)(D.first + L.k) * NPAR + a] = (float)Ve; A.dJ[(size_t)(D.first + L.k) * NPAR + a] = (float)Je;
          ts[a][0] = b0 + wr * (real)Vp; ts[a][1] = b1 - wr * (real)Vp; ts[a][2] = b2 + wr * (real)Vp;
        }
      }
#endif
    }

    // ---- back: the solution, the step, its size
    real x0 = wr * step, x1 = -x0, x2 = x0, size = fabs(x0), js[3];
    const real lfl = log((real)D.floor);
    for (int i = NP; i >= 1; --i) {
      if (si > 0 && i <= sg[si - 1].end) S = sg[--si];
      real d0, d1, d2;
      { READ(pt[i].m[0], m0_, m1_, m2_) READ(pt[i].m[1], m3_, m4_, m5_)
        READ(pt[i].m[2], m6_, m7_, m8_) READ(pt[i].m[3], s0_, s1_, s2_)
        d0 = m0_ * x0 + m1_ * x1 + m2_ * x2 - s0_; d1 = m3_ * x0 + m4_ * x1 + m5_ * x2 - s1_;
        d2 = m6_ * x0 + m7_ * x1 + m8_ * x2 - s2_;
#if NPAR
        real y[NPAR][3], x[NPAR][3], g[NPAR][3];
        if (tangents) EACH for (int o = 0; o < 3; ++o) {
          const real x_ = pt[i].x[a][o][w], g_ = pt[i].dx[a][o][w];
          y[a][o] = pt[i].sx[a][o][w]; x[a][o] = moving ? x_ : real(0); g[a][o] = moving ? g_ : real(0);
        }
        if (tangents) EACH {
          const real a0 = ts[a][0], a1 = ts[a][1], a2 = ts[a][2];
          const real g0_ = m0_ * a0 + m1_ * a1 + m2_ * a2 - y[a][0], g1_ = m3_ * a0 + m4_ * a1 + m5_ * a2 - y[a][1],
                     g2_ = m6_ * a0 + m7_ * a1 + m8_ * a2 - y[a][2];
          ts[a][0] = a0 - g0_; ts[a][1] = a1 - g1_; ts[a][2] = a2 - g2_;
          pt[i].sx[a][0][w] = ts[a][0]; pt[i].sx[a][1][w] = ts[a][1]; pt[i].sx[a][2][w] = ts[a][2];
          pt[i].dx[a][0][w] = g[a][0] + g0_; pt[i].dx[a][1][w] = g[a][1] + g1_; pt[i].dx[a][2][w] = g[a][2] + g2_;
          pt[i].x[a][0][w] = x[a][0] + ts[a][0]; pt[i].x[a][1][w] = x[a][1] + ts[a][1]; pt[i].x[a][2][w] = x[a][2] + ts[a][2];
        }
#endif
      }
      x0 -= d0; x1 -= d1; x2 -= d2;
      for (int k = 0; k < 3; ++k) if (i == at_j[k])
        js[k] = CURRENT(k, d0, d1, d2, 1 + x1 + x0, 1 + x2 - x0) + Jm[k][6] - Jm[k][7];
      LOAD(i, v, f, g, ev, ef, eg)
      const real sv = clamp(x0, 10);
      size = fmax(size, fabs(sv));
      if (!poisson) {
        const real ln = (real)(f + v + S.on), lp = (real)(g - v - S.op), dn = x1 + x0, dp = x2 - x0;
        const real sn = dens_step(dn, ln < lfl), sp = dens_step(dp, lp < lfl);
        const real sf = sn == dn && sv == x0 ? x1 : sn - sv, sg_ = sp == dp && sv == x0 ? x2 : sp + sv;
        size = fmax(size, fmax(fabs(sn) * weight(ln, dn, sn, lfl, D.floor), fabs(sp) * weight(lp, dp, sp, lfl, D.floor)));
        pt[i].f[w] = f + (double)sf; pt[i].g[w] = g + (double)sg_;
        if (fresh) KEEP(pt[i].e1, pt[i].e[0][w], pt[i].e[1][w], pt[i].e[2][w])
        pt[i].e[0][w] = ev + sv; pt[i].e[1][w] = ef + sf; pt[i].e[2][w] = eg + sg_;
      }
      pt[i].v[w] = v + (double)sv;
    }
#if NPAR
    if (tangents) EACH for (int o = 0; o < 3; ++o)             // from the left contact, whose own do not change
      pt[0].dx[a][o][w] = moving ? pt[0].dx[a][o][w] + ts[a][o] : ts[a][o] - pt[0].x[a][o][w];
#endif
    L.Vint += (double)step; L.E[0] += step;
    L.fresh = 0; ++L.it;

    // ---- converged? The next step, stage or device
    bool ok = poisson ? size < POISSON_TOL : STOP(size, L.s1, L.s2, L.it);
#if NPAR
    if (L.stage == 4) {
      if (tangents) ok = size < real(1e-2);  // else in FP64: the old tangents are gone
      else if ((ok || size < real(NEAR)) && L.it < A.maxit) { L.tan = 1; L.s2 = L.s1; L.s1 = size; continue; }
      L.tan = 0;
    }
#endif
    L.s2 = L.s1; L.s1 = size;
    if (!ok && L.it < A.maxit && !tangents) continue;
    const int it = L.it;
    L.it = 0; L.s1 = L.s2 = real(1e30);
    if (L.stage < 4) { L.stage += L.stage == 2 && lit_oc ? 2 : 1; L.fresh = L.stage == 4; continue; }
    const real j = j3 + (mean - Jm[3][7]), base = j3 - Jm[3][7];
    const real spread = fmax(fmax(fabs(js[0] - base), fabs(js[1] - base)), fabs(js[2] - base));
    const double Jx = (double)(D.jn * j) + D.Gsh * L.Vint, Vx = L.Vint + D.R * Jx;
    A.V[D.first + L.k] = Vx; A.J[D.first + L.k] = (float)Jx;
    if (!ok || !(spread < real(SPREAD) * (D.jscale + fabs(j)))) { L.dev = -1; continue; }  // the rest stays at 0: FP64
    A.its[D.first + L.k] = it;
    if (at.flags & OC) L.Vref = Vx;
    if (moving && !(L.was > 0)) L.Th[0] = 0;                   // the steady state is time 0
    for (int o = 3; o > 0; --o) L.Th[o] = L.Th[o - 1];
    L.Th[0] = moving ? at.t : at.V;
    L.nh = L.k == 0 ? 0 : at.flags & JUMP ? 1 : (L.nh < 3 ? L.nh + 1 : 3);
    L.was = dti;
    L.fresh = 1;
    if (++L.k == D.count) L.dev = -1;
  }
  A.lanes[id] = L;
  if (done_steps) atomicAdd(A.steps, done_steps);
  if (L.dev != -2) atomicAdd(A.steps + 1, 1u);
}
