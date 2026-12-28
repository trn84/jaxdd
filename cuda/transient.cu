// Transients of a queue of devices in one CUDA kernel: a thread is a lane, a lane takes one device
// through its time steps (Poisson's start, a steady state, every step) and then the next one from the
// queue. Each pass of the outer loop is one Newton step of every lane, whatever time step it is at.
// Steps at t = 0 are steady states: a J-V curve is several. The equations are `jaxdd.transient`'s:
// implicit Euler, the traps' occupations solved exactly over a step from the densities at its end, the
// internal voltage an unknown at the open circuit and with a series resistance. State, fluxes and
// elimination are curve.cu's. What time adds, in FP32:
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
// - What the neutral levels take makes the current differ along the device. That share of the average
//   is linear in the state too, and a row carried along with the elimination has it in the voltage's
//   step (`row`): taken from the last iterate, dense traps at the open circuit make Newton's steps
//   alternate instead of shrink.
//
// Mobile ions (ION_A, ION_C) are more unknowns of a point, ln c - Z v like the carriers'. Their rows are
// summed from their region's start: the flux over an interval is what all points up to it have gained,
// and the last one says that the number stays. As differences of fluxes the rows leave the number to
// round-off. The sums are in FP64: they are small differences of large ones. A steady state has no flux
// and the number alone. In time a region's old densities are scaled alike, 1 + `dil`, so that the number
// by the trapezoid rule stays that of the control volumes (as jaxdd does): one more unknown per region,
// for which the elimination takes one more right-hand side.
//
// An interface's levels (NIF interfaces, NILEV levels) take from both its points: there alone the rows
// have full blocks. FIELD: the mobilities, Langevin's rate and Braun's dissociation (NTAB tables) in the
// field, and Auger's rate. With SURF contacts have finite recombination velocities, a factor on their fluxes.
//
// With NPAR > 0 also the derivatives of V and J in NPAR parameters, forward through the steps. The
// Newton matrix is the residual's derivative in the state, so a step's tangents solve
// dR/dx x' = -(dR/dp + dR/dx_old x_old'): one more right-hand side per parameter in the same two
// sweeps. Solved for is the tangents' change over the step, from the residual's tangent at the old
// ones: with the tangents themselves the traps' charge and the currents that fill them agree to
// round-off only, 1e-2 of dV at 1e25 traps per m^3. Their differences between points are kept as
// such: a current is a large conductance times those. They go along with a step's last Newton step,
// whose matrix is that of the solution to about 1e-5. The lanes of a warp take such a pass together
// (`tan`), the others wait. Which fields a parameter moves is known when compiling (P_*, a bit per
// parameter); the rest costs nothing.
//
// Compiled with NP, NSEG, NLEV (trap levels), ION_A and ION_C (1: mobile anions, cations), NREG (their
// regions), NIF, NILEV, SURF, FIELD, NTAB, STAT (the statistics, device.cu), SITES (1: ions bounded by
// theirs) and DRIFT (their flux, device.cu), REAL, POISSON_TOL, STOP, SPREAD, SETTLE,
// PACK, STEADY (1: no step has a time); DIRECT and HOLD (the
// steps after which a device's start begins anew, slowly, and its first 1/dt), EASE and EASY (how many
// steps ease the ions' start, and by how much); NPAR and, with it, P_BAND .. P_MUI, NEAR (the step size
// below which the next pass takes the tangents) and WAIT (that pass comes once 1 in WAIT of a warp's
// lanes is ready). DEBUG=d prints the Newton steps of device d.
#define HELD(N_) (real(HOLD) * ((N_) > 2 ? real(1e6) : (N_) > 1 ? real(1e3) : real(1)))  // 1/dt of slow start N_
struct Lane {
  double Vint, Vref, Th[4];           // the internal voltage, the last open circuit's external one; times
  real E[2];                          // the internal voltage's last changes
  real s1, s2, was, tan;              // the last two steps' sizes; the last time step's 1/dt; 1: tangents next
  // stage 0 Poisson and 1 the steady state at 0 V or, in light, the open circuit, the traps
  // neutral; 2 and 3 the same with their charge; 4 the steps
  int dev, stage, k, it, fresh, nh, slow, branch;   // a bit per contact and carrier: S holds
  real jt, jl;                         // the current at the contacts' last change; at the last step
  real hold;                           // a slow start's: 1/dt of the densities' pseudo time
#if NI
  real dil[NREG];                   // what a region's old densities are scaled by, less 1
#endif
};
struct Point {         // a warp's data at one point
  double v[W], f[W], g[W];
  real e[3][W];                        // the changes of (v, f, g) over the present step
  num e1[THREE][W];                    // ... over the step before
  float h[W], G[LIGHTS][W];            // interval, generation
  num m[4][THREE][W];                  // M's rows, s
#if RECYCLE
  real add[W];                         // the generation by the photons of the state before the step
#endif
#if NLEV
  real o[NLEV][W];                     // each level's occupation at the step's start
#endif
#if NI
  double q[NI][W];                     // the ions' h
  real eq[NI][W], eq1[NI][W];          // its changes, as e and e1
  real mq[NI * (NU + 4)][W];           // the ions' columns of M's three rows, their rows, s
  real sz[NREG][NU][W];                // what a change of the regions' `dil` does to the state
#endif
#if NPAR
  real x[NPAR][NU][W], dx[NPAR][NU][W];  // the tangents of the state, and their differences to the next point
  real sx[NPAR][NU][W];                // their last change, or the elimination's right-hand sides
#if NLEV
  real ko[2][NLEV][W];                 // an occupation's derivatives in ln n, ln p at the step's end
  real xo[NLEV][NPAR][W];              // its tangents at the state's old ones: the last change to be added
#endif
#endif
};
#if NIF
struct IPoint {        // a warp's data at one interface
  real o[NILEV][W];                    // the levels' occupations, as Point's
#if NPAR
  real ko[4][NILEV][W], xo[NILEV][NPAR][W];
#endif
};
struct Trap {          // a level that both points fill, over a step or steady
  real a, ia, full, empty, E, om, m, gap, fbar, ebar, dt, q, r, e, c;
  // What the changes of its rates do: to the mean occupation, which the rates take, and to the
  // step's change (in a steady state: to the occupation itself)
  INL void moved(real dq, real dr, real de, real dc, real dold, bool moving, real& dbar, real& ddf) const {
    const real da = dq + dr + de + dc, df = ((dq + dc) * empty - full * (dr + de)) * ia;
    if (!moving) { dbar = ddf = df; return; }
    dbar = df * (1 - m) + dold * m + gap * (E - m) * da * ia;
    ddf = -(dold - df) * om - gap * E * da * dt;
  }
};
#endif
struct LaneTan;
#if !NIF
struct IPoint;
#endif
#if NPAR
struct LaneTan { double V[NPAR], ref[NPAR]; };               // of the internal voltage, of Vref
#define HAS(P_, a_) (((P_) >> (a_)) & 1u)
constexpr __device__ int place(u32 bits, int a) { return a == 0 ? 0 : place(bits, a - 1) + (int)HAS(bits, a - 1); }  // among those with one
#define EACH _Pragma("unroll") for (int a = 0; a < NPAR; ++a)
#if STAT                                // ln N_c's derivative in run s_
#define LNC(a_, s_) (HAS(P_LNC, a_) ? ds[(a_) * NSEG + (s_)].lnc : 0.f)
#else
#define LNC(a_, s_) real(0)
#endif
#endif
static_assert(sizeof(Point) <= POINT, "transient.py reserves less than a point takes");
#if LIGHTS > 1
#define MADE(i_) (pt[i_].G[0][w] * at.G + pt[i_].G[1][w] * at.G2)
#else
#define MADE(i_) (pt[i_].G[0][w] * at.G)
#endif
struct Args {
  Point* pts; Lane* lanes;
  const Dev* dev; const Seg* seg; const Level* lev; const float *h, *G; const Step* step;
  double* V; float* J; u8* its; u32* queue; u32* steps;
  const Reg* reg;
  const DReg* dreg;                    // devices x parameters x regions
  const ILevel* ilev; IPoint* ipt; const DILevel* dilev;
  const More* more; const DMore* dmore; const float* tab;
  const DDev* ddev; const DSeg* dseg; const DLevel* dlev; const float *dG, *dh; LaneTan* dlane; float *dV, *dJ;
  double* state;                       // 0, or room for each step's: impedance.cu's
  double* E; float* dE;                // RAD: what recombines directly, and what would in the dark, by step
  const float* recycle;                // RECYCLE: which share of point j's photons point i takes, i first
  const double* start; double* last;   // 0, or STATE numbers per device: where it starts, where it ends
  int ndev, iters, maxit, own;         // own: a matrix for each device
};

// What a device carries from one step to the next, `STATE` numbers in one order, out of the lane or into
// it; without `z` the lane's become 0
template <class T> INL void pass(double*& z, T& x, bool in) {
  if (!z) { x = 0; return; }
  if (in) x = (T)*z; else *z = x;
  ++z;
}
INL void carry(double* z, bool in, Lane& L, LaneTan* tan, Point* pt, IPoint* it_, int w) {
  pass(z, L.Vint, in); pass(z, L.Vref, in); pass(z, L.was, in);
#if NI
  for (int q = 0; q < NREG; ++q) pass(z, L.dil[q], in);
#endif
#if NPAR
  for (int a = 0; a < NPAR; ++a) { pass(z, tan->V[a], in); pass(z, tan->ref[a], in); }
#endif
  for (int i = 0; i <= NP; ++i) {
    Point& P = pt[i];
    pass(z, P.v[w], in); pass(z, P.f[w], in); pass(z, P.g[w], in);
#if NI
    SPECIES pass(z, P.q[s_][w], in);
#endif
#if NLEV
    for (int l = 0; l < NLEV; ++l) pass(z, P.o[l][w], in);
#endif
#if NPAR
    for (int a = 0; a < NPAR; ++a) for (int o = 0; o < NU; ++o) { pass(z, P.x[a][o][w], in); pass(z, P.dx[a][o][w], in); pass(z, P.sx[a][o][w], in); }
#if NLEV
    for (int l = 0; l < NLEV; ++l) {
      pass(z, P.ko[0][l][w], in); pass(z, P.ko[1][l][w], in);
      for (int a = 0; a < NPAR; ++a) pass(z, P.xo[l][a][w], in);
    }
#endif
#endif
  }
#if NIF
  for (int k = 0; k < NIF; ++k) for (int l = 0; l < NILEV; ++l) {
    pass(z, it_[k].o[l][w], in);
#if NPAR
    for (int j = 0; j < 4; ++j) pass(z, it_[k].ko[j][l][w], in);
    for (int a = 0; a < NPAR; ++a) pass(z, it_[k].xo[l][a][w], in);
#endif
  }
#endif
}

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

#if NI
// The same for the ions, after LOAD
#define LOADQ(I_, H_, E_, EV_)                                                               \
  SPECIES {                                                                                  \
    H_[s_] = pt[I_].q[s_][w]; E_[s_] = pt[I_].eq[s_][w];                                     \
    if (fresh) {                                                                             \
      E_[s_] = co[0] * E_[s_] + co[1] * pt[I_].eq1[s_][w];                                   \
      const real n_ = E_[s_] + Z(s_) * EV_;                                                  \
      if (fabs(n_) > 5) E_[s_] = clamp(n_, 5) - Z(s_) * EV_;                                 \
      H_[s_] += (double)E_[s_];                                                              \
    }                                                                                        \
  }
#endif

#if NPAR
#define TAN_ (A.dlane + id)
#else
#define TAN_ ((LaneTan*)0)
#endif
#if NIF
#define IT_ it_
#else
#define IT_ ((IPoint*)0)
#endif
extern "C" __global__ void transients(Args A) {
  const int id = blockIdx.x * blockDim.x + threadIdx.x, w = id & 31;
  Point* const pt = A.pts + (size_t)(id >> 5) * (NP + 1);      // pt[i]: point i (0: h alone)
  Lane L = A.lanes[id];
#if NIF
  IPoint* const it_ = A.ipt + (size_t)(id >> 5) * NIF;
#endif
  Dev D;
  if (L.dev >= 0) D = A.dev[L.dev];
  u32 done_steps = 0;

  for (int iter = 0; iter < A.iters; ++iter) {
    if (L.dev == -1 || L.slow < 0) {                           // the next device, or this one's slow start
      const u32 d = L.dev == -1 ? atomicAdd(A.queue, 1u) : L.dev;
      L.slow = L.dev == -1 ? 0 : -L.slow;
      if (d >= (u32)A.ndev) L.dev = -2;
      else {
        L.dev = d; D = A.dev[d];
        L.stage = L.it = L.fresh = L.k = L.nh = 0;
        L.hold = L.slow ? HELD(L.slow) : real(0);
        L.branch = 0;
#if SURF
        for (int k = 0; k < 4; ++k) L.branch |= (D.S[k] >= 0 && D.both > 0 && !SURFACE(k)) << k;
#endif
        L.s1 = L.s2 = real(1e30); L.Vint = L.Vref = 0; L.E[0] = L.E[1] = L.was = L.tan = 0;
#if NPAR
        EACH A.dlane[id].V[a] = A.dlane[id].ref[a] = 0;
#endif
        if (A.last) carry(0, true, L, TAN_, pt, IT_, w);       // else levels it lacks keep another's
        const float *h = A.h + (size_t)d * (NP + 2), *G = A.G + (size_t)d * (NP + 2) * LIGHTS;
        double x = 0;
#if FREE                                                       // near the splitting in this light, as n p ~ G,
        const Seg* sg0 = A.seg + (size_t)d * NSEG;             // the majority's level at a contact the contact's
        const real G0 = LIT(A.step[D.first]);
        const double less = fmin(D.wr - D.wl, G0 > 0 ? -log((double)G0) : 1e30);
        const bool electrons = FREE & 1 ? D.lnR > D.lpR : D.lnL > D.lpL;
#endif
        for (int i = 0; i <= NP; ++i) {
          const double v = D.v0 + x * (D.vL - D.v0), ef = D.wl + x * (D.wr - D.wl);
          pt[i].h[w] = h[i]; for (int k = 0; k < LIGHTS; ++k) pt[i].G[k][w] = G[i + k * (NP + 2)];
          pt[i].v[w] = v; pt[i].f[w] = -ef - v; pt[i].g[w] = ef + D.gp + v;
#if FREE
          while (i > sg0->end) ++sg0;                          // at the potential neutral there
          const double f_ = -D.wl - (electrons ? 0 : less), g_ = D.wr + D.gp - (electrons ? less : 0), ln_n = f_ + sg0->on, ln_p = g_ - sg0->op;
          pt[i].f[w] = f_; pt[i].g[w] = g_;
          pt[i].v[w] = 0.5 * (ln_p - ln_n) - asinh(0.5 * sg0->dop * exp(-0.5 * (ln_n + ln_p)));
#endif
          for (int o = 0; o < 3; ++o) pt[i].e[o][w] = 0;
          KEEP(pt[i].e1, 0, 0, 0)
#if NI
          SPECIES pt[i].q[s_][w] = pt[i].eq[s_][w] = pt[i].eq1[s_][w] = 0;
#endif
          x += h[i];
        }
#if NI                                                         // the ions alike in their region
        const Seg* sg = A.seg + (size_t)d * NSEG;
        for (int i = 1, si = 0; i <= NP; ++i) {
          while (i > sg[si].end) ++si;
          SPECIES if (IN(sg[si].ion, s_)) {
            const Reg& R = A.reg[(size_t)d * NREG + REGION(sg[si].ion, s_)];
            pt[i].q[s_][w] = R.lc - log1p(-(double)fmin(R.cref * sg[si].ks[s_], 0.99f)) - Z(s_) * pt[i].v[w];
          }
        }
        for (int r = 0; r < NREG; ++r) L.dil[r] = 0;
#endif
        if (A.start) {                                         // from a state: at once in its first step
          carry((double*)A.start + (size_t)d * STATE, true, L, TAN_, pt, IT_, w);
          L.stage = 4; L.fresh = 1; L.Th[0] = 0;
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
    real ts[NPAR][NU], tF[NPAR][2], tc[NPAR];
#if FREE
    real tc0[NPAR];                                            // of the contact's current
#endif
#if NI
    double qt[NPAR][NI], dz[NPAR][NREG];                       // the tangents of Q, and of `dil`
    real te[NREG][NPAR];                                       // as t0 below
    for (int q = 0; q < NREG; ++q) EACH { te[q][a] = 0; dz[a][q] = 0; }
    EACH SPECIES { qt[a][s_] = 0; ts[a][3 + s_] = 0; }
#endif
#endif
#if !NPAR
    const bool tangents = false;
#endif
#if NPAR || NI || NLEV || NIF
    real at_x = 0;                                             // how far along the device, 1 at its end
#endif
    if (L.dev < 0) continue;
    ++done_steps;

    const Seg* const sg = A.seg + (size_t)L.dev * NSEG;
    Step at = A.step[D.first + L.k];
    const bool lit_oc = LIT(at) > 0 && at.flags & OC;             // step 0 is what stage 3 would solve
    if (L.stage < 4 && LIT(at) > 0 && !L.slow) at.flags = OC;     // the start in light: at the open circuit
#if FREE                                                       // no current, whatever the voltage
    if (at.flags & OC) { at.V = 0; at.flags &= ~OC; }
#endif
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

#if RECYCLE
    // The photons of the direct recombination in the state before the step, where they are absorbed: taken
    // once for the step's iterations, and in the tangents' pass once more with their own tangents
#if NPAR
    real dadd[NP + 1][NPAR];
#endif
    if (moving && (fresh || tangents)) {
      const float* const K = A.recycle + (A.own ? (size_t)L.dev * NP * NP : 0);
      real em[NP + 1];
#if NPAR
      real de[NP + 1][NPAR], wide[NP + 1][NPAR];
#endif
      int from = NP + 1, to = 0;                               // the points that emit
      Seg T = sg[0];
      for (int i = 1, k = 0; i <= NP; ++i) {
        while (i > T.end) T = sg[++k];
        const real H = RIGHT(i) * pt[i].h[w] + LEFT(i) * pt[i - 1].h[w];
        const double back_n = fresh ? 0.0 : (double)pt[i].e[1][w] + (double)pt[i].e[0][w], back_p = fresh ? 0.0 : (double)pt[i].e[2][w] - (double)pt[i].e[0][w];
        const double tn = pt[i].f[w] + pt[i].v[w] + T.on - back_n, tp = pt[i].g[w] - pt[i].v[w] - T.op - back_p;
#if STAT
        const Band bn = band(tn - T.lnc), bp = band(tp - T.lnc);
#else
        constexpr Band bn = {0, 1, 1, 0}, bp = bn;
#endif
        const real np = expd(tn) * bn.g * expd(tp) * bp.g, ni2 = T.ni2 * bn.g * bp.g;
        em[i] = H * T.kd * (np - ni2);
        if (T.kd > 0) { from = min(from, i); to = i; }
#if NPAR
        if (tangents) EACH {
          const DSeg& e = ds[a * NSEG + k];
          const real nc = LNC(a, k), x0 = pt[i].x[a][0][w];
          real dn = pt[i].x[a][1][w] + x0 - nc, dp = pt[i].x[a][2][w] - x0 - nc, l = 0;
          if (HAS(P_BAND, a)) { dn += e.on; dp -= e.op; }
          if (HAS(P_H, a)) {
            const float* const at_ = A.dh + ((size_t)L.dev * NSPAN + place(P_H, a)) * (NP + 2) + i;
            l = (at_[0] * RIGHT(i) * pt[i].h[w] + at_[-1] * LEFT(i) * pt[i - 1].h[w]) / H;
          }
          wide[i][a] = l;
          de[i][a] = em[i] * l + H * ((HAS(P_KD, a) ? e.kd * (np - ni2) - T.kd * e.ni2 * bn.g * bp.g : real(0))
                                      + T.kd * (np * (bn.s * dn + bp.s * dp + 2 * nc) + ni2 * (bn.u * dn + bp.u * dp)));
        }
#endif
      }
      for (int i = 1; i <= NP; ++i) {
        const real H = RIGHT(i) * pt[i].h[w] + LEFT(i) * pt[i - 1].h[w];
        const float* const row_ = K + (size_t)(i - 1) * NP - 1;
        real sum = 0;
#if NPAR
        real ds_[NPAR];
        EACH ds_[a] = 0;
#endif
        for (int j = from; j <= to; ++j) {
          const real k = row_[j];
          sum += k * em[j];
#if NPAR
          if (tangents) EACH ds_[a] += k * de[j][a];
#endif
        }
        sum /= H;
        if (fresh) pt[i].add[w] = sum;
#if NPAR
        if (tangents) EACH dadd[i][a] = ds_[a] / H - sum * wide[i][a];
#endif
      }
    }
#endif

    // ---- forward: assembly by intervals and the block elimination
    Seg S = sg[0];
#if FIELD
    const More* const mo = A.more + (size_t)L.dev * NSEG;
    More X_ = mo[0];
    real fnl = 1, fpl = 1, snl = 0, spl = 0, dvl = 0;          // the last interval's factors on the mobilities, ...
#if NPAR
    const DMore* const dm = A.dmore + (size_t)L.dev * NPAR * NSEG;
    real gl[NPAR], kl[NPAR][2];                                // the tangents of its potential's step and factors
    EACH gl[a] = kl[a][0] = kl[a][1] = 0;
#endif
#endif
    int si = 0;
    const real wr = FREE & 2 ? real(0) : (real)(-2 * D.dv);                         // the right contact's potential per volt
    const double vb = D.vL - 2 * D.dv * L.Vint;
    double v0 = D.v0, f0 = D.lnL - D.v0 - S.on, g0 = D.lpL + D.v0 + S.op;
    real M[NU * NU], s[NU];                                    // the contact does not move
    for (int r = 0; r < NU; ++r) { s[r] = 0; for (int c = 0; c < NU; ++c) M_(r, c) = r == c; }
#if NI
    const Reg* const rg = A.reg + (size_t)L.dev * NREG;
    const bool frozen = at.flags & FROZEN && L.stage == 4;
    // The ions' rows are summed from their region's start: the flow over an interval is what the
    // points up to it gained over dt, Q; in a steady state it is 0, and the last point's row, whose
    // interval none cross, is their number. As the difference of two flows the gain would be round-off.
    // Q's derivatives in the points up to i go along with the elimination, as those in the next one: qa, qk.
    // The start comes to its steady state by steps in time, from ions alike in the region
    const bool easing = L.stage == 0 && L.it < EASE;
    const real slow = easing ? exp2(real(EASY) * (EASE - 1 - L.it)) : real(0);
    real qa[NI][NU];
    // `dil` belongs to the unknowns: tz the elimination's right-hand sides for a change of each, kz
    // theirs of Q and tcz theirs of the current; re each region's change of what its ends' points hold
    // as a row on the state, t0 and tez its part from the points passed, held0 and hold those now and before
    double kz[NREG][NI], dd0[NREG], per[NREG], Bi[NREG][NREG], held0[NREG];
    real late_z[NREG], tz[NREG][NU], tcz[NREG], re[NREG][NU], t0[NREG], tez[NREG][NREG], hold[NREG];
    for (int q = 0; q < NREG; ++q) {
      tcz[q] = hold[q] = late_z[q] = t0[q] = 0; dd0[q] = per[q] = held0[q] = 0; SPECIES kz[q][s_] = 0;
      for (int o = 0; o < NU; ++o) tz[q][o] = re[q][o] = 0;
      for (int c = 0; c < NREG; ++c) { tez[q][c] = 0; Bi[q][c] = q == c; }
    }
    double qk[NI], qv[NI];                                     // sums over the region that all but cancel
    SPECIES { qk[s_] = qv[s_] = 0; for (int c = 0; c < NU; ++c) qa[s_][c] = 0; }
    double hq0[NI], hq1[NI];
    real eq0[NI], Jq[3][NI][4];
        SPECIES { hq0[s_] = 0; eq0[s_] = 0; }
#endif
#if STAT
    Band an0 = band(f0 + v0 + S.on - S.lnc), ap0 = band(g0 - v0 - S.op - S.lnc);
#else
    constexpr Band an0 = {0, 1, 1, 0}, ap0 = {0, 1, 1, 0}, an1 = an0, ap1 = ap0;
#endif
    Side Ln, Lp;
    real fum = 0;                                              // eps/h of the left interval, as fu
    real hm = 0, epsm = 0, dvm = 0, hi = pt[0].h[w], Dl = 0, Fnl = 0, Fpl = 0;  // the left interval's
    bool deep_n = false, deep_p = false;                       // the last point below LEAST: this one tells the flux
    real ev0 = 0, ef0 = 0, eg0 = 0, dem = 0;
    // Neutral levels hold charge that Poisson does not see: the current changes along the device by
    // what they take, `held` up to a point; `mean` its average, as jaxdd averages the current
    real held = 0, mean = 0;
#if NPAR                                                       // of the intervals' logarithms, this one's and the last one's; of at_x
    real lam[NPAR], lamm[NPAR], xl[NPAR];
    EACH lam[a] = lamm[a] = xl[a] = 0;
#endif
#if NPAR || NLEV || NIF
    // the change of `mean - held` at the last interval as a row on the state, and its part from the points passed
    real row[NU], ct = 0;
    for (int o = 0; o < NU; ++o) row[o] = 0;
#endif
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
#if STAT
    real Jc[4];                                                // what of it is not by its rows' sums
#define REST_OF(K_) Jc[K_]
#else
#define REST_OF(K_) real(0)
#endif
    const int at_j[4] = {NP * 3 / 8, NP / 2, NP * 5 / 8, NP};
#if NIF
    // What an interface's levels do at its right point, found at the left one: the rates of the electrons
    // and holes, the charge, what the current loses there (`take`); [charge, electrons, holes] by ln n, ln p
    // of the point itself and of the one before; the tangents
    bool reach = false;                                        // the point after one with an interface
    real iR[4] = {0, 0, 0, 0}, ownR[3][2] = {{0, 0}, {0, 0}, {0, 0}}, backR[3][2] = {{0, 0}, {0, 0}, {0, 0}};
#if NPAR
    real tI[NPAR][3];
    EACH for (int o = 0; o < 3; ++o) tI[a][o] = 0;
#endif
#endif
#if NPAR
    double under_n = 0, under_p = 0;                           // how far the last point's ln n, ln p are below LEAST
#endif
    for (int i = 0; i <= NP; ++i) {
      const bool last = i == S.end;
      double on1 = S.on, op1 = S.op;
      if (last && i < NP) { on1 = sg[si + 1].on; op1 = sg[si + 1].op; }
      double v1, f1, g1;
#if NI
      real eq1[NI];
      SPECIES { hq1[s_] = 0; eq1[s_] = 0; }
#endif
      real ev1 = wr * L.E[0], ef1 = -ev1, eg1 = ev1;
      if (i < NP) {
        LOAD(i + 1, a, b, c, ea, eb, ec)
        v1 = a; f1 = b; g1 = c; ev1 = ea; ef1 = eb; eg1 = ec;
#if NI
        LOADQ(i + 1, hq1, eq1, ev1)
#endif
      } else { v1 = vb; f1 = D.lnR - vb - on1; g1 = D.lpR + vb + op1; }
#if STAT
      const double lnc1 = last && i < NP ? sg[si + 1].lnc : S.lnc;
      Band an1 = band(f1 + v1 + on1 - lnc1), ap1 = band(g1 - v1 - op1 - lnc1);
#endif
      const bool dead = DEAD(i);
      const real dv = dead ? real(0) : (real)(v1 - v0), ih = 1 / hi, de = dead ? real(0) : ev1 - ev0;
      Side n0, n1, p0, p1;
      real cn_ = S.mun * ih, cp_ = S.mup * ih;                 // the conductances per density
#if FIELD
      real sn_, sp_;                                           // the factors on the mobilities, by the potential's step
      const real ln_ = rise_of(X_.gn, dv, ih, sn_), lp_ = rise_of(X_.gp, dv, ih, sp_), fmn = exp(ln_), fmp = exp(lp_);
      cn_ *= fmn; cp_ *= fmp;
#endif
#if SURF && STAT
      SURFACES(L.branch, i)
#endif
      edge(dv + (real)(on1 - S.on) - (an1.w - an0.w), (real)(f1 - f0), cn_, n0, n1);
      edge(-dv - (real)(op1 - S.op) - (ap1.w - ap0.w), (real)(g1 - g0), cp_, p0, p1);
#if STAT
#if SURF
      atn.flux(i, n0, n1); atp.flux(i, p0, p1);
      const real exn = n0.e * atn.th, exp_ = p0.e * atp.th;
#else
      const real exn = n0.e, exp_ = p0.e;                      // the fluxes by x alone
#endif
      degenerate(an0, an1, n0, n1); degenerate(ap0, ap1, p0, p1);
#endif
#if FIELD
      n0.e += n0.F * sn_; n1.e += n1.F * sn_; p0.e -= p0.F * sp_; p1.e -= p1.F * sp_;
#endif
#if SURF && STAT
      const real thn = atn.th, thp = atp.th;
      atn.follow(n0, n1); atp.follow(p0, p1);
#elif SURF
      real thn = 1, thp = 1;
      if (i == 0 || i == NP) {
        const int k = i ? 2 : 0;
        if (L.branch >> k & 1) thn = contact(D.S[k], cn_, dv + (real)(on1 - S.on), i, n0, n1);
        if (L.branch >> k & 2) thp = contact(D.S[k + 1], cp_, -dv - (real)(op1 - S.op), i, p0, p1);
      }
#endif
      if (dead) { n0 = n1 = p0 = p1 = Side{}; }
      const double tn = f0 + v0 + S.on, tp = g0 - v0 - S.op;
      const real n = expd(tn) * an0.g, p = expd(tp) * ap0.g, ni2 = S.ni2 * an0.g * ap0.g, fu = dead ? real(0) : S.eps * ih, Dr = fu * (moving ? de : dv), Fn = n * n0.F, Fp = p * p0.F;
#if RECYCLE
      // Below equilibrium the photons are fewer than there. What that takes from a point fades out where a
      // density is below what counts at all: it could only be met by a negative one
      real add_ = moving && i > 0 ? pt[i].add[w] : real(0), add_n = 0, add_p = 0, left_ = 1;
      if (add_ < 0) {
        const real a_ = n / (n + D.floor), b_ = p / (p + D.floor);
        left_ = a_ * b_; add_ *= left_; add_n = add_ * (a_ - 1); add_p = add_ * (b_ - 1);
      }
#else
      constexpr real add_n = 0, add_p = 0;
#endif
#if NI
      Side q0[NI];
      Band iq0[NI];
      real den[NI], Fq[NI], by_s[NI][2];
      SPECIES {
        const float ks1 = last && i < NP ? sg[si + 1].ks[s_] : S.ks[s_];
        iq0[s_] = filled(hq0[s_] + Z(s_) * v0, S.ks[s_]);
        den[s_] = IN(S.ion, s_) && i ? fmax(expd(hq0[s_] + Z(s_) * v0) * iq0[s_].g, real(1e-25)) : real(0);
        if (ON(S.ion, s_) && !frozen)
          flow(Z(s_) * dv, (real)(hq1[s_] - hq0[s_]), (moving ? S.mui[s_] : 1.f) * ih, iq0[s_], filled(hq1[s_] + Z(s_) * v1, ks1), ks1 == S.ks[s_], moving, q0[s_], by_s[s_]);
        else { q0[s_] = Side{}; by_s[s_][0] = by_s[s_][1] = 0; }
        Fq[s_] = den[s_] * q0[s_].F;
      }
#endif
      // Direct recombination and generation, in the field of the point's intervals; Auger's
      real kd = S.kd, aug = 0, made = 1, by_l = 0, by_r = 0;   // ..., the loss by the steps of the potential before and after
#if FIELD
      const real W_ = n * p - ni2, kd0 = S.kd + X_.kln * (X_.before > 0 ? fnl : fmn) + X_.klp * (X_.before > 0 ? fpl : fmp);
      const real an_ = X_.an * n, ap_ = X_.ap * p;
      real free_ = 0, stay = 1, dL = 0, slope_t = 0, slope_E = 0, bb = 0, db_ = 0;   // Braun's P and 1 - P
      if (i > 0) {
        const real k_l = X_.kln * fnl * snl + X_.klp * fpl * spl, k_r = X_.kln * fmn * sn_ + X_.klp * fmp * sp_;
        real by_k = W_;                                        // the loss by kd0
        kd = kd0;
#if NTAB
        if (X_.on > 0 && kd0 > 0) {
          const real two = dvl + dv;
          bb = X_.cb * fabs(two) / (hm + hi);
          const real t = log(kd0) + X_.lb + bessel(bb, db_) - X_.cE;
          dL = t + braun(A.tab + ((size_t)L.dev * NTAB + X_.tab) * TAB * 4, t, slope_t, slope_E);
          free_ = 1 / (1 + exp(-dL)); stay = 1 / (1 + exp(dL));
          kd = kd0 * stay; made = X_.P0 + (1 - X_.P0) * free_;
          const real dP = free_ * stay * (1 + slope_t), loss = kd0 * W_ + (1 - X_.P0) * MADE(i);
          by_k = stay * W_ - dP / kd0 * loss;
          by_l = by_r = -dP * loss * db_ * X_.cb / (hm + hi) * (two > 0 ? 1 : two < 0 ? -1 : 0);
        } else if (X_.on > 0) made = X_.P0;
#endif
        if (X_.before > 0) by_l += by_k * k_l; else by_r += by_k * k_r;
        aug = an_ + ap_;
      }
#endif
#if NPAR || NLEV || NIF
      real wn = 0, wp = 0;                                     // what a neutral level takes less, by ln n and ln p
#endif
#if NPAR
      const real vol_ = i ? D.vol * (RIGHT(i) * hi + LEFT(i) * hm) : real(0), k_ = (kd + aug) * n * p, nd_ = n * an0.s, pd_ = p * ap0.s;
      // the changes over the step, and how their derivatives in the end's eta and the start's differ
#if STAT
      const real un_ = moving ? n * gone(tn - S.lnc, an0, ef0 + ev0) : real(0), up_ = moving ? p * gone(tp - S.lnc, ap0, eg0 - ev0) : real(0);
      const real bn_ = moving ? bend(tn - S.lnc, an0, ef0 + ev0) : real(0), bp_ = moving ? bend(tp - S.lnc, ap0, eg0 - ev0) : real(0);
      const real und_ = un_ * (an0.s - bn_) + n * bn_, upd_ = up_ * (ap0.s - bp_) + p * bp_;
      const real k2 = (kd + aug) * ni2, kn_e = k_ * an0.s + k2 * an0.u, kp_e = k_ * ap0.s + k2 * ap0.u;
      // Xn and Xp are eta's; c_ of ln N_c, which moves a density at a fixed eta
#if SURF                                                       // the contacts' own eta, where S holds
      const real own_n = i ? -atn.more * expd(f1 + v1 + on1) * an1.g : atn.more * n, own_p = i ? -atp.more * expd(g1 - v1 - op1) * ap1.g : atp.more * p;
#else
      constexpr real own_n = 0, own_p = 0;
#endif
#else
      const real un_ = moving ? -n * expm1(-(ef0 + ev0)) : real(0), up_ = moving ? -p * expm1(-(eg0 - ev0)) : real(0);
      const real und_ = un_, upd_ = up_, kn_e = k_, kp_e = k_;
#endif
      // The residuals' tangents (charge, electrons, holes) at the step's state and the old tangents: Xn
      // and Xp of ln n and ln p, Yn and Yp their last changes. A point's numbers are read at once and
      // before anything is written: one after the other each would be waited for
      real ty[NPAR][NU], Xn[NPAR], Xp[NPAR], Yn[NPAR], Yp[NPAR];
      if (tangents) {
        // Below LEAST two points' densities are the same number and their fluxes no longer each other's:
        // the last one's takes the true ratio, as in the matrix, or a step multiplies the tangents there.
        // `t1` and `t2` take 1/n to 1e33 only, as the volume's part in the matrix; the fluxes' has all of it
        const double un = fmin(tn - LEAST, 0.0), up = fmin(tp - LEAST, 0.0);
        const real to_n = exp((real)fmin(under_n - un, 40.0)), to_p = exp((real)fmin(under_p - up, 40.0));
        const real all_n = fmax(real(1e-33) / n, real(1)), all_p = fmax(real(1e-33) / p, real(1));
        under_n = un; under_p = up;
        real g[NPAR][3], gen[NPAR];
        EACH {
          const real x0 = pt[i].x[a][0][w], x1 = pt[i].x[a][1][w], x2 = pt[i].x[a][2][w];
          const real y0 = pt[i].sx[a][0][w], y1 = pt[i].sx[a][1][w], y2 = pt[i].sx[a][2][w];
          for (int o = 0; o < 3; ++o) { const real d = pt[i].dx[a][o][w]; g[a][o] = moving ? d : real(0); }
          Xn[a] = moving ? x1 + x0 : real(0); Xp[a] = moving ? x2 - x0 : real(0); Yn[a] = y1 + y0; Yp[a] = y2 - y0;
          if (HAS(P_H, a)) lam[a] = A.dh[((size_t)L.dev * NSPAN + place(P_H, a)) * (NP + 2) + i];
          gen[a] = HAS(P_GEN, a) ? made_by(A.dG + ((size_t)L.dev * NGEN + place(P_GEN, a)) * (NP + 2) * LIGHTS + i, at) * made : real(0);
#if RECYCLE
          if (moving && i > 0) gen[a] += dadd[i][a] * left_;
#endif
        }
        EACH {
          const DSeg& e = ds[a * NSEG + si];
          real jn = 0, jp = 0, jc = 0;                         // the bands' steps to the next point, ln N_c's
          const real nc = LNC(a, si);
          if (HAS(P_BAND, a)) {
            Xn[a] += e.on; Xp[a] -= e.op;
            if (last && i < NP) { jn = ds[a * NSEG + si + 1].on - e.on; jp = ds[a * NSEG + si + 1].op - e.op; }
          }
#if STAT
          if (HAS(P_LNC, a)) { Xn[a] -= nc; Xp[a] -= nc; if (last && i < NP) jc = LNC(a, si + 1) - nc; }
#endif
          real mn = (HAS(P_FLUX, a) ? e.mun_r : 0.f) - lam[a], mp = (HAS(P_FLUX, a) ? e.mup_r : 0.f) - lam[a];
#if FIELD
          const DMore none = {}, &x_ = HAS(P_MORE, a) ? dm[a * NSEG + si] : none;
          const real root = sqrt(fabs(dv) * ih), kn_ = x_.gn * root - real(0.5) * lam[a] * ln_, kp_ = x_.gp * root - real(0.5) * lam[a] * lp_;   // of the factors' logarithms
          mn += kn_; mp += kp_;
#endif
#if SURF
          if (i == 0 || i == NP) {
            const float* const S_ = dd[a].S_r + (i ? 2 : 0);
            mn = mn * thn + (1 - thn) * S_[0]; mp = mp * thp + (1 - thp) * S_[1];
          }
#endif
#if STAT
          const real fn = n * SUM(n0) * Xn[a] + Fn * (nc + mn) + n * (n0.c * g[a][1] + n0.e * g[a][0] + exn * (an1.s * jn + an1.u * jc))
                        + own_n * ((i ? dd[a].lnR : dd[a].lnL) - nc);
          const real fp = p * SUM(p0) * Xp[a] + Fp * (nc + mp) + p * (p0.c * g[a][2] - p0.e * g[a][0] - exp_ * (ap1.s * jp - ap1.u * jc))
                        + own_p * ((i ? dd[a].lpR : dd[a].lpL) - nc);
#elif FIELD                                                    // the mobility follows the potential alone
          const real fn = Fn * (Xn[a] + mn - sn_ * jn) + n * (n0.c * g[a][1] + n0.e * (g[a][0] + jn));
          const real fp = Fp * (Xp[a] + mp - sp_ * jp) + p * (p0.c * g[a][2] - p0.e * (g[a][0] + jp));
#else
          const real fn = Fn * (Xn[a] + mn) + n * (n0.c * g[a][1] + n0.e * (g[a][0] + jn));
          const real fp = Fp * (Xp[a] + mp) + p * (p0.c * g[a][2] - p0.e * (g[a][0] + jp));
#endif
          if (i > 0) {
            real k = (kn_e + add_n) * Xn[a] + (kp_e + add_p) * Xp[a] + 2 * k_ * nc - gen[a];
            const real eni2 = e.ni2 * an0.g * ap0.g;
#if !FIELD
            if (HAS(P_KD, a)) k += e.kd * (n * p - ni2) - S.kd * eni2;
#else
            {
              const bool b_ = X_.before > 0;
              const real dkn = b_ ? kl[a][0] : kn_, dkp = b_ ? kl[a][1] : kp_, f_n = b_ ? fnl : fmn, f_p = b_ ? fpl : fmp;
              const real dk = (HAS(P_KD, a) ? e.kd : 0.f) + (x_.kln + X_.kln * dkn) * f_n + (x_.klp + X_.klp * dkp) * f_p;
              real dkE = dk, dmade = 0;
#if NTAB
              if (X_.on > 0 && kd0 > 0) {
                const real dt_ = dk / kd0 + x_.lb - x_.cE + (X_.cb > 0 ? db_ * bb * (x_.cb / X_.cb - (lam[a] * hi + lamm[a] * hm) / (hi + hm)) : real(0));
                const real dP = free_ * stay * ((1 + slope_t) * dt_ + slope_E * x_.cE);
                dkE = dk * stay - kd0 * dP; dmade = x_.P0 * stay + (1 - X_.P0) * dP;
              }
#endif
              k += (dkE + an_ * (an0.s * Xn[a] + nc) + ap_ * (ap0.s * Xp[a] + nc) + x_.an * n + x_.ap * p) * W_ - (HAS(P_KD, a) ? (kd + aug) * eni2 : real(0))
                   - dmade * MADE(i) + by_l * gl[a] + by_r * g[a][0];
            }
#endif
            ty[a][0] = moving ? und_ * Xn[a] - upd_ * Xp[a] + (un_ - up_) * nc : nd_ * Xn[a] - pd_ * Xp[a] + (n - p) * nc;
            if (HAS(P_DOP, a) && !moving) ty[a][0] += e.dop;
            ty[a][1] = vol_ * (k + dti * (und_ * Xn[a] + un_ * nc)) - (fn - tF[a][0] * to_n) * all_n;
            ty[a][2] = vol_ * (k + dti * (upd_ * Xp[a] + up_ * nc)) - (fp - tF[a][1] * to_p) * all_p;
          }
          tF[a][0] = fn; tF[a][1] = fp;
#if FREE == 2
          if (i == 0) tc0[a] = fn - fp;
#endif
#if FIELD
          gl[a] = g[a][0]; kl[a][0] = kn_; kl[a][1] = kp_;
#endif
        }
      }
#endif
      if (i > 0) {
        const real H = RIGHT(i) * hi + LEFT(i) * hm, vol = D.vol * H, ihm = 1 / hm;
#if NPAR
        const real passed = held;
#endif
        const real jump = FREE || S.eps == epsm ? real(0) : (S.eps - epsm) * (1 - real(0.5) * H * ihm) * ihm;
        const real fl = FREE ? fum : epsm * ihm + jump;
        // the rates of both carriers and their derivatives in ln n, ln p
        const real np = n * p;
#if NPAR
        real surf[NPAR];                                       // a free surface's rate does not go with the volume
        EACH surf[a] = 0;
#endif
        real Rn = (kd + aug) * (np - ni2), Rp = Rn;
        real Rnn = (kd + aug) * (np * an0.s + ni2 * an0.u), Rnp = (kd + aug) * (np * ap0.s + ni2 * ap0.u), Rpn = Rnn, Rpp = Rnp;
#if FIELD
        Rnn += an_ * an0.s * W_; Rpn += an_ * an0.s * W_; Rnp += ap_ * ap0.s * W_; Rpp += ap_ * ap0.s * W_;
#endif
#if FREE
        for (int end = 0; end < 2; ++end) if (FREE >> end & 1 && i == (end ? NP : 1)) {
          // a free surface's recombination through a level at mid-gap, over the point's volume
          const real Sn = D.S[2 * end], Sp = D.S[2 * end + 1];
          if (!(Sn > 0 && Sp > 0)) continue;
          const real root = sqrt((real)S.ni2), n1_ = root * an0.g, p1_ = root * ap0.g, iv = 1 / vol;
          const real net = np - ni2, id = 1 / (Sn * (n + n1_) + Sp * (p + p1_)), r = Sn * Sp * net * id;
          const real rn = (Sn * Sp * (np * an0.s + ni2 * an0.u) - r * Sn * (n * an0.s - n1_ * an0.u)) * id;
          const real rp = (Sn * Sp * (np * ap0.s + ni2 * ap0.u) - r * Sp * (p * ap0.s - p1_ * ap0.u)) * id;
          Rn += r * iv; Rp += r * iv; Rnn += rn * iv; Rpn += rn * iv; Rnp += rp * iv; Rpp += rp * iv;
#if NPAR
          if (tangents) EACH {
            const real nc = LNC(a, si), a_ = dd[a].S_r[2 * end], b_ = dd[a].S_r[2 * end + 1], ni_ = HAS(P_KD, a) ? ds[a * NSEG + si].ni2 : 0.f;
            const real ni_r = S.ni2 > 0 ? ni_ / (2 * (real)S.ni2) : real(0), dn1 = n1_ * ni_r, dp1 = p1_ * ni_r;
            const real d_ = rn * Xn[a] + rp * Xp[a] + r * (a_ + b_) + Sn * Sp * (2 * np * nc - ni_ * an0.g * ap0.g) * id
                            - r * id * (Sn * (a_ * (n + n1_) + n * nc + dn1) + Sp * (b_ * (p + p1_) + p * nc + dp1));
            ty[a][1] += d_; ty[a][2] += d_;
            surf[a] = r;
          }
#endif
        }
#endif
        real charge = moving ? real(0) : (real)S.dop, qn = 0, qp = 0, source = 0;
        const real dln = ef0 + ev0, dlp = eg0 - ev0;           // the changes of ln n, ln p (or eta) over the step
#if STAT
        const real gone_n = moving ? gone(tn - S.lnc, an0, dln) : real(0), gone_p = moving ? gone(tp - S.lnc, ap0, dlp) : real(0);
#define WERE(X_, D_) (moving ? band((X_) - S.lnc - (double)(D_)).g : real(1))
#else
        const real gone_n = -expm1(-dln), gone_p = -expm1(-dlp);
#define WERE(X_, D_) real(1)
#endif
#if NLEV
        {
          const Level* const lv = A.lev + ((size_t)L.dev * NSEG + si) * NLEV;
          const bool turn = fresh && moving;
#if STAT
          const real no = n * (1 - gone_n), po = p * (1 - gone_p), wasn = WERE(tn, dln), wasp = WERE(tp, dlp);
#else
          const real no = turn ? n * exp(-dln) : real(0), po = turn ? p * exp(-dlp) : real(0);
          constexpr real wasn = 1, wasp = 1;
#endif
          for (int l = 0; l < NLEV; ++l) {
            Level T = lv[l];
            if (!(T.nt > 0)) continue;
            real o = moving ? pt[i].o[l][w] : real(0);
            if (turn) {                                        // to the end of the last step, from its solution
              const real q = T.cn * no, r = T.cp * po, e = T.cn0 * wasn, c = T.cp0 * wasp, a = q + r + e + c, ia = 1 / a;
              const real full = (q + c) * ia, empty = (r + e) * ia;
              if (L.was > 0 && a < L.was) {                    // a small change, added to what is small
                o += (o >= 0 ? o - full : empty + o) * expm1(-a / L.was);
                if (fabs(o) > real(0.5)) o += o > 0 ? real(-1) : real(1);
              } else {
                const real left = L.was > 0 ? (o >= 0 ? o - full : empty + o) * exp(-a / L.was) : real(0);
                o = full + left < real(0.5) ? full + left : left - empty;
              }
              pt[i].o[l][w] = o;
            }
#if STAT
            T.cn0 *= an0.g; T.cp0 *= ap0.g;
#endif
            const real q = T.cn * n, r = T.cp * p, a = q + r + T.cn0 + T.cp0, ia = 1 / a;
            const real full = (q + T.cp0) * ia, empty = (r + T.cn0) * ia, srh = (q * r - T.cn0 * T.cp0) * ia;
            const real qa = q * ia, ra = r * ia;
            // by ln n and ln p (with another statistics by eta, which moves n_t0 and p_t0 too): the capture, a, `full`
            const real sn = qa * (r - srh) * an0.s + T.cn0 * ia * (T.cp0 + srh) * an0.u, sp = ra * (q - srh) * ap0.s + T.cp0 * ia * (T.cn0 + srh) * ap0.u;
            const real dan = q * an0.s - T.cn0 * an0.u, dap = r * ap0.s - T.cp0 * ap0.u;
            const real dfn = qa * empty * an0.s + full * T.cn0 * ia * an0.u, dfp = -(ra * full * ap0.s + empty * T.cp0 * ia * ap0.u);
#if NPAR
            if (tangents) {
              // Linear in the tangents of ln n, ln p and of the distance from `full`, gd: the factors
              // are every parameter's. Only what moves the level itself has terms of its own
              const real x = a * dt, E = moving ? exp(-x) : real(0), om = moving ? -expm1(-x) : real(1);
              const real m = moving ? om / x : real(0), gap = !moving ? real(0) : o >= 0 ? o - full : empty + o;
              const real dl = gap * m, an = q + T.cn0, gE = gap * E * dt, gm = gap * (E - m) * ia, nv = T.nt * vol;
              const real fq = dfn, fr = dfp, share = moving ? -gap * om : T.charged > 0 ? -empty : full;
              const real kn0 = pt[i].ko[0][l][w], kp0 = pt[i].ko[1][l][w], kn = fq * om - dan * gE, kp = fr * om - dap * gE;
              const real An = nv * (sn - dan * dl - an * gm * dan), Ap = nv * (sp - an * gm * dap), Ag = -nv * an * m;
              const real ndt = vol * dti, far = at_x * vol * dti;
              real od[NPAR];                                   // the occupation's tangent
              EACH od[a] = pt[i].xo[l][a][w];
              const real ia_ = ia, aq = q, ar = r, aqs = dan, ars = dap;
              const Level* const T_ = &T;
              const DLevel* const e_ = dl_ + si * NLEV + l;
              EACH {
                real fulld = fq * Xn[a] + fr * Xp[a], swing = gE * (aqs * Xn[a] + ars * Xp[a]), cv = An * Xn[a] + Ap * Xp[a];
                if (HAS(P_RATE | P_LNC, a)) {
                  DLevel e = e_[a * NSEG * NLEV];
                  e.cn0 *= an0.g; e.cp0 *= ap0.g;
                  const real nc = LNC(a, si), qd = e.cn * n + aq * nc, rd = e.cp * p + ar * nc, and_ = qd + e.cn0, ad = and_ + rd + e.cp0;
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
                qn += T.nt * dfn; qp += T.nt * dfp;
              }
            } else {
              // f relaxes to `full` by e^-x, its mean over the step by m = (1 - e^-x)/x
              const real x = a * dt, E = exp(-x), om = -expm1(-x), m = om / x;
              const real gap = o >= 0 ? o - full : empty + o, dl = gap * m, an = q + T.cn0, ap = r + T.cp0;
              const real dn = gap * (E - m) * ia * dan - dfn * m, dp = gap * (E - m) * ia * dap - dfp * m;
              const real store_n = dfn * om - gap * E * dt * dan, store_p = dfp * om - gap * E * dt * dap;
              Rn += T.nt * (srh - an * dl); Rp += T.nt * (srh + ap * dl);
              Rnn += T.nt * (sn - dan * dl - an * dn); Rnp += T.nt * (sp - an * dp);
              Rpn += T.nt * (sn + ap * dn); Rpp += T.nt * (sp + dap * dl + ap * dp);
              if (T.charged != 0) {
                charge -= T.nt * gap * om;
                qn += T.nt * store_n; qp += T.nt * store_p;
              } else {
                source += T.nt * gap * om * dti;
                wn -= T.nt * dti * store_n; wp -= T.nt * dti * store_p;
              }
            }
          }
        }
#endif
#if NIF
        real far[3][2] = {{0, 0}, {0, 0}, {0, 0}}, back[3][2], late[NU];   // by the next point's ln n, ln p, the last one's
        for (int o = 0; o < NU; ++o) late[o] = 0;
        bool wide = reach;                                     // the rows have such
        reach = false;
        {
          real iL[4], own[3][2];
          for (int o = 0; o < 4; ++o) { iL[o] = iR[o]; iR[o] = 0; }
          for (int o = 0; o < 3; ++o) for (int c = 0; c < 2; ++c) { own[o][c] = ownR[o][c]; back[o][c] = backR[o][c]; ownR[o][c] = backR[o][c] = 0; }
#if NPAR
          if (tangents) EACH { ty[a][1] += vol * tI[a][1]; ty[a][2] += vol * tI[a][2]; ty[a][0] += tI[a][0]; tI[a][0] = tI[a][1] = tI[a][2] = 0; }
#endif
          if (last && S.ion >> 16) {
            wide = reach = true;
            const int place = (S.ion >> 16) - 1;
            const ILevel* const lv = A.ilev + ((size_t)L.dev * NIF + place) * NILEV;
            const real nn[2] = {n, expd(f1 + v1 + on1) * an1.g}, pp[2] = {p, expd(g1 - v1 - op1) * ap1.g};
            const real ss[4] = {an0.s, an1.s, ap0.s, ap1.s}, uu[4] = {an0.u, an1.u, ap0.u, ap1.u}, gg[4] = {an0.g, an1.g, ap0.g, ap1.g};
            const real far_x[2] = {at_x * vol, (at_x + hi * D.per) * D.vol * (hi + pt[min(i + 1, NP)].h[w])};
            const bool turn = fresh && moving;
            real wt[4] = {0, 0, 0, 0};                         // the takes' derivatives, weighted
#if NPAR
            real Xi[NPAR][4], Yi[NPAR][4];                     // the tangents of ln n and ln p at both points, their last changes
            if (tangents) EACH {
              const real nc = LNC(a, si + 1);
              Xi[a][0] = Xn[a]; Xi[a][2] = Xp[a]; Yi[a][0] = Yn[a]; Yi[a][2] = Yp[a];
              const DSeg& e = ds[a * NSEG + si + 1];
              const real x0_ = pt[i + 1].x[a][0][w], y0_ = pt[i + 1].sx[a][0][w], bn = HAS(P_BAND, a) ? e.on : 0.f, bp = HAS(P_BAND, a) ? e.op : 0.f;
              Xi[a][1] = (moving ? pt[i + 1].x[a][1][w] + x0_ : real(0)) + bn - nc; Xi[a][3] = (moving ? pt[i + 1].x[a][2][w] - x0_ : real(0)) - bp - nc;
              Yi[a][1] = pt[i + 1].sx[a][1][w] + y0_; Yi[a][3] = pt[i + 1].sx[a][2][w] - y0_;
            }
#endif
#pragma unroll
            for (int l = 0; l < NILEV; ++l) {
              ILevel T = lv[l];
              if (!(T.nt > 0)) continue;
              const real q[2] = {T.cn * nn[0], T.cn * nn[1]}, h[2] = {T.cp * pp[0], T.cp * pp[1]};
              real o = moving ? it_[place].o[l][w] : real(0);
              if (turn) {                                      // as the bulk's levels
#if STAT
                const real dn1 = ef1 + ev1, dp1 = eg1 - ev1;
                const real qo_ = q[0] * (1 - gone_n) + q[1] * (1 - gone(f1 + v1 + on1 - lnc1, an1, dn1));
                const real ro_ = h[0] * (1 - gone_p) + h[1] * (1 - gone(g1 - v1 - op1 - lnc1, ap1, dp1));
                const real e = T.e[0] * WERE(tn, dln) + T.e[1] * band(f1 + v1 + on1 - lnc1 - (double)dn1).g;
                const real c = T.c[0] * WERE(tp, dlp) + T.c[1] * band(g1 - v1 - op1 - lnc1 - (double)dp1).g, a = qo_ + ro_ + e + c, ia = 1 / a;
#else
                const real qo_ = q[0] * exp(-dln) + q[1] * exp(-(ef1 + ev1)), ro_ = h[0] * exp(-dlp) + h[1] * exp(-(eg1 - ev1));
                const real e = T.e[0] + T.e[1], c = T.c[0] + T.c[1], a = qo_ + ro_ + e + c, ia = 1 / a;
#endif
                const real full = (qo_ + c) * ia, empty = (ro_ + e) * ia;
                if (L.was > 0 && a < L.was) {
                  o += (o >= 0 ? o - full : empty + o) * expm1(-a / L.was);
                  if (fabs(o) > real(0.5)) o += o > 0 ? real(-1) : real(1);
                } else {
                  const real left = L.was > 0 ? (o >= 0 ? o - full : empty + o) * exp(-a / L.was) : real(0);
                  o = full + left < real(0.5) ? full + left : left - empty;
                }
                it_[place].o[l][w] = o;
              }
#if NPAR
              real ko_[4];
              for (int j = 0; j < 4; ++j) ko_[j] = it_[place].ko[j][l][w];
#endif
#if STAT
              for (int k = 0; k < 2; ++k) { T.e[k] *= gg[k]; T.c[k] *= gg[2 + k]; }
#endif
              Trap t;
              t.q = q[0] + q[1]; t.r = h[0] + h[1]; t.e = T.e[0] + T.e[1]; t.c = T.c[0] + T.c[1]; t.dt = dt;
              t.a = t.q + t.r + t.e + t.c; t.ia = 1 / t.a; t.full = (t.q + t.c) * t.ia; t.empty = (t.r + t.e) * t.ia;
              const real x = t.a * dt;
              t.E = moving ? exp(-x) : real(0); t.om = moving ? -expm1(-x) : real(1); t.m = moving ? t.om / x : real(0);
              t.gap = !moving ? real(0) : o >= 0 ? o - t.full : t.empty + o;
              const real dl = t.gap * t.m, charged = T.charged != 0 && L.stage >= 2 ? real(0.5) : real(0);
              t.fbar = t.full + dl; t.ebar = t.empty - dl;
              // what a point takes, q ebar - e fbar, less what the round-off of its two terms leaves: the
              // levels' exchange between the points is the same number in both
              const real xn = q[0] * T.e[1] - T.e[0] * q[1], xp = h[0] * T.c[1] - T.c[0] * h[1];
              const real df = moving ? -t.gap * t.om : T.charged > 0 ? -t.empty : t.full, store = moving ? dti * df : real(0);
#pragma unroll
              for (int k = 0; k < 2; ++k) {
                real* const to = k ? iR : iL;
                const real Rn_ = T.nt * ((q[k] * t.r - T.e[k] * t.c + (k ? -xn : xn)) * t.ia - (q[k] + T.e[k]) * dl);
                const real Rp_ = T.nt * ((h[k] * t.q - T.c[k] * t.e + (k ? -xp : xp)) * t.ia + (h[k] + T.c[k]) * dl);
                to[0] += charged * T.nt * df; to[1] += Rn_; to[2] += Rp_; to[3] += Rp_ - Rn_ + charged * T.nt * store;
              }
#pragma unroll
              for (int j = 0; j < 4; ++j) {                    // by ln n left, right, ln p left, right
                const real dq = j < 2 ? q[j & 1] * ss[j] : real(0), dr = j < 2 ? real(0) : h[j & 1] * ss[j];
                const real de = j < 2 ? -T.e[j & 1] * uu[j] : real(0), dc = j < 2 ? real(0) : -T.c[j & 1] * uu[j];
                real db, dd_;
                t.moved(dq, dr, de, dc, 0, moving, db, dd_);
#if NPAR
                if (tangents) it_[place].ko[j][l][w] = dd_;
#endif
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                  const bool here = (j & 1) == k;
                  const real Rn_ = T.nt * ((here ? dq * t.ebar - de * t.fbar : real(0)) - (q[k] + T.e[k]) * db);
                  const real Rp_ = T.nt * ((here ? dr * t.fbar - dc * t.ebar : real(0)) + (h[k] + T.c[k]) * db), ch = charged * T.nt * dd_;
                  real (*const to)[2] = k ? (here ? ownR : backR) : (here ? own : far);
                  to[0][j >> 1] += ch; to[1][j >> 1] += Rn_; to[2][j >> 1] += Rp_;
                  wt[j] -= far_x[k] * (Rp_ - Rn_ + (moving ? dti * ch : real(0)));
                }
              }
#if NPAR
              if (tangents) {
                const DILevel* const e_ = A.dilev + (size_t)L.dev * NPAR * NIF * NILEV + place * NILEV + l;
                real od[NPAR];
                EACH od[a] = it_[place].xo[l][a][w];
                EACH {
                  real dq[2], dr[2], de[2], dc[2], dnt = 0, old = 0;
                  for (int k = 0; k < 2; ++k) {
                    const real nc = LNC(a, si + k);
                    dq[k] = q[k] * (ss[k] * Xi[a][k] + nc); dr[k] = h[k] * (ss[2 + k] * Xi[a][2 + k] + nc);
                    de[k] = -T.e[k] * uu[k] * Xi[a][k]; dc[k] = -T.c[k] * uu[2 + k] * Xi[a][2 + k];
                  }
                  if (HAS(P_INT, a)) {
                    const DILevel& e = e_[a * NIF * NILEV];
                    for (int k = 0; k < 2; ++k) { dq[k] += e.cn * nn[k]; dr[k] += e.cp * pp[k]; de[k] += e.e[k] * gg[k]; dc[k] += e.c[k] * gg[2 + k]; }
                    dnt = e.nt;
                  }
                  if (moving) { old = od[a]; for (int j = 0; j < 4; ++j) old += ko_[j] * Yi[a][j]; }
                  real db, dd_;
                  t.moved(dq[0] + dq[1], dr[0] + dr[1], de[0] + de[1], dc[0] + dc[1], old, moving, db, dd_);
                  const real ch = charged * (T.nt * dd_ + dnt * df), st = moving ? dti * ch : real(0);
                  for (int k = 0; k < 2; ++k) {
                    const real Rn_ = T.nt * (dq[k] * t.ebar - de[k] * t.fbar - (q[k] + T.e[k]) * db) + dnt * (q[k] * t.ebar - T.e[k] * t.fbar);
                    const real Rp_ = T.nt * (dr[k] * t.fbar - dc[k] * t.ebar + (h[k] + T.c[k]) * db) + dnt * (h[k] * t.fbar - T.c[k] * t.ebar);
                    tc[a] -= far_x[k] * (Rp_ - Rn_ + st);
                    if (k) { tI[a][0] += ch; tI[a][1] += Rn_; tI[a][2] += Rp_; }
                    else { ty[a][0] += ch; ty[a][1] += vol * Rn_; ty[a][2] += vol * Rp_; }
                  }
                  od[a] = old + dd_;
                }
                EACH it_[place].xo[l][a][w] = od[a];
              }
#endif
            }
            row[0] += wt[0] - wt[2]; row[1] += wt[0]; row[2] += wt[2];
            late[0] = wt[1] - wt[3]; late[1] = wt[1]; late[2] = wt[3];
          }
          charge += iL[0]; Rn += iL[1]; Rp += iL[2]; held += vol * iL[3];
          qn += own[0][0]; qp += own[0][1]; Rnn += own[1][0]; Rnp += own[1][1]; Rpn += own[2][0]; Rpp += own[2][1];
        }
#endif
        real rise = expdiff(n, p, tn - an0.w, tp - ap0.w);                     // n - p, or its change over the step
        real net_n = MADE(i) * made - Rn, net_p = MADE(i) * made - Rp;
#if RECYCLE
        net_n += add_; net_p += add_; Rnn += add_n; Rpn += add_n; Rnp += add_p; Rpp += add_p;
#endif
        if (moving) {
          const real un = n * gone_n, up = p * gone_p;
          rise = un - up; net_n -= dti * un; net_p -= dti * up; Rnn += dti * n * an0.s; Rpp += dti * p * ap0.s;
          held += vol * source;
        }
        real ions = 0;                                         // their densities
#if NI
        real gain[NI], old_[NI], ds_[NI];                      // the density's change over the step, what it was, its slope
        SPECIES old_[s_] = ds_[s_] = 0;
        SPECIES if (IN(S.ion, s_)) {
          const real dl = eq0[s_] + Z(s_) * ev0, u = den[s_] * gained(iq0[s_], dl);
          old_[s_] = den[s_] * kept(iq0[s_], dl); ds_[s_] = den[s_] * iq0[s_].s;
          const real D_ = L.dil[REGION(S.ion, s_)] * old_[s_];
          gain[s_] = moving || frozen ? u - D_ : den[s_] - rg[REGION(S.ion, s_)].cref;
          ions += ds_[s_];
          if (moving) { rise += Z(s_) * u; held += Z(s_) * vol * dti * D_; }
        }
        if (!moving) rise += NI == 2 && IN(S.ion, 0) && IN(S.ion, NI - 1)
          ? expdiff(den[0], den[NI - 1], hq0[0] + v0 - iq0[0].w, hq0[NI - 1] - v0 - iq0[NI - 1].w) : Z(0) * den[0] + (NI == 2 ? -den[NI - 1] : real(0));
#endif
        if (L.hold > 0) { Rnn += L.hold * n * an0.s; Rpp += L.hold * p * ap0.s; }   // a step in time from this iterate
        // the rows (Poisson, electrons, holes) in the steps of (v, f, g), as in curve.cu
        const real nd = n * an0.s, pd = p * ap0.s, sum = nd + pd + qn - qp + ions, sP = 1 / (fl + fu + sum * H);
        real sH = H * sP, a00 = fl * sP, c00 = fu * sP;
        real N00 = -sum * sH, N01 = -(nd + qn) * sH, N02 = (pd - qp) * sH;
        real y0 = -((Dr - Dl - jump * (moving ? dem : dvm)) - (rise + charge) * H) * sP;
        real u1 = 0, u2 = 0;                                   // what a rate counts in its row
        real a10 = 0, a11 = 0, a20 = 0, a22 = 0, c10 = 0, c20 = 0, y1 = 0, y2 = 0;
        real N10 = 0, N11 = -1, N12 = 0, N20 = 0, N21 = 0, N22 = -1, m11 = -1, m22 = -1;  // m11 is N11 - c11
#if FREE == 1
        real c12 = 0, c21 = 0;                                 // the contact's holes in the electrons' row, ...
#else
        constexpr real c12 = 0, c21 = 0;
#endif
#if NPAR
        if (tangents) EACH {
          real Fd = 0;
          if (HAS(P_EPS, a)) {
            const real e_ = ds[a * NSEG + si].eps_r, em_ = si && i - 1 == sg[si - 1].end ? ds[a * NSEG + si - 1].eps_r : e_;
            const real d_ = moving ? de : dv, dm_ = moving ? dem : dvm;
            Fd = FREE ? e_ * fu * d_ - em_ * fum * dm_
                      : e_ * fu * d_ - em_ * epsm * ihm * dm_ - (S.eps * e_ - epsm * em_) * (1 - real(0.5) * H * ihm) * ihm * dm_;
          }
          real wider = HAS(P_VOL, a) ? dd[a].vol_r : 0.f;      // the volume's logarithm
          if (HAS(P_H, a)) {
            const real d_ = moving ? de : dv, dm_ = moving ? dem : dvm, dH = lam[a] * RIGHT(i) * hi + lamm[a] * LEFT(i) * hm;
            Fd += lamm[a] * (FREE ? fum : epsm * ihm) * dm_ - lam[a] * fu * d_ - (rise + charge) * dH
                  + (FREE ? real(0) : S.eps - epsm) * real(0.5) * ihm * (lamm[a] + hi * ihm * (lam[a] - 2 * lamm[a])) * dm_;
            wider += dH / H;
          }
          ty[a][0] = (ty[a][0] * H - Fd) * sP;
          if (HAS(P_VOL | P_H, a)) { ty[a][1] -= wider * (vol * net_n + surf[a]); ty[a][2] -= wider * (vol * net_p + surf[a]); }
        }
        real t1 = 0, t2 = 0;
#endif
        if (!poisson) {
          const real in = vol * fmin(1 / n, real(1e33)), ip = vol * fmin(1 / p, real(1e33)),
                     dF = n > real(1e-20) && !deep_n ? (Fn - Fnl) / n : n0.F - Ln.F,
                     dG = p > real(1e-20) && !deep_p ? (Fp - Fpl) / p : p0.F - Lp.F;
#if STAT
          const real dS = SUM(n0) - SUM(Ln), dT = SUM(p0) - SUM(Lp);
#else
          const real dS = dF, dT = dG;
#endif
          real t = 1 / (n0.c + Ln.c + Rnn * in + fabs(dF));
          a10 = Ln.e * t; a11 = Ln.c * t; c10 = n0.e * t;
          m11 = -(n0.o + SUM(Ln) + Rnn * in) * t;
          N10 = (dS - (Rnn - Rnp) * in) * t; N11 = (dS - Rnn * in) * t; N12 = -Rnp * in * t;
          y1 = -(dF + net_n * in) * t; u1 = -in * t;
#if NPAR
          t1 = t * fmin(1 / n, real(1e33));
#endif
          t = 1 / (p0.c + Lp.c + Rpp * ip + fabs(dG));
          a20 = -Lp.e * t; a22 = Lp.c * t; c20 = -p0.e * t;
          m22 = -(p0.o + SUM(Lp) + Rpp * ip) * t;
          N20 = (-dT - (Rpn - Rpp) * ip) * t; N21 = -Rpn * ip * t; N22 = (dT - Rpp * ip) * t;
          y2 = -(dG + net_p * ip) * t; u2 = -ip * t;
#if NPAR
          t2 = t * fmin(1 / p, real(1e33));
#endif
#if FIELD
          a10 -= u1 * by_l; a20 -= u2 * by_l; c10 += u1 * by_r; c20 += u2 * by_r;
#endif
        }
        int charges = 0;                                       // the row that has Poisson's equation
#if FREE == 3
        if (i == NP && !poisson) {
          // Nothing fixes the potential, and one row follows from the others: the last point keeps its potential
          // instead. In time Poisson's gives way, in a steady state the majority's balance there, with Poisson's
          // in its place
          if (!moving) {
            charges = D.gauge > 1 ? 2 : 1;
            if (charges == 1) { a10 = a00; a11 = 0; c10 = 0; m11 = N01; N10 = N00; N11 = N01; N12 = N02; y1 = y0; u1 = 0; }
            else { a20 = a00; a22 = 0; c20 = 0; m22 = N02; N20 = N00; N21 = N01; N22 = N02; y2 = y0; u2 = 0; }
          } else sH = 0;
          a00 = c00 = N01 = N02 = y0 = 0; N00 = -1;
#if NPAR
          if (tangents) EACH { if (charges) ty[a][charges] = ty[a][0]; ty[a][0] = 0; }
          if (charges == 1) t1 = 1; else if (charges == 2) t2 = 1;
#endif
        }
#elif FREE
        // A steady state's sum of all balances is that no current flows to the one contact. It stands for the
        // majority's balance beside it: a contact that hardly recombines is not seen beside the other rates in
        // FP32, and with it the device's charge
        const Side &nc_ = FREE == 1 ? n0 : Ln, &pc_ = FREE == 1 ? p0 : Lp;
        constexpr real way = FREE == 1 ? 1 : -1;
        if (i == (FREE == 1 ? NP : 1) && !poisson && !moving && !(L.hold > 0)) {
          const bool e_ = n >= p;
          const real own = 1 / (e_ ? n : p), wn = e_ ? real(1) : n * own, wp = e_ ? p * own : real(1);
          const real all = wn * (nc_.c + fabs(nc_.F)) + wp * (pc_.c + fabs(pc_.F));
          if (all > 0) {
            const real t = (e_ ? 1 : -1) / all, y_ = way * (wp * pc_.F - wn * nc_.F) * t, m1 = -wn * nc_.o * t, m2 = wp * pc_.o * t;
#if FREE == 1
            const real c0 = (wn * nc_.e + wp * pc_.e) * t, k0 = (wn * SUM(nc_) + wp * SUM(pc_)) * t, k1 = wn * SUM(nc_) * t, k2 = -wp * SUM(pc_) * t;
            if (e_) c12 = -wp * pc_.c * t; else c21 = wn * nc_.c * t;
#else                                                          // the contact before it does not move
            const real c0 = 0, k0 = -(wn * (SUM(nc_) + nc_.e) + wp * (SUM(pc_) + pc_.e)) * t, k1 = m1, k2 = m2;
#endif
            if (e_) { a10 = a11 = u1 = 0; c10 = c0; N10 = k0; N11 = k1; N12 = k2; m11 = m1; y1 = y_; }
            else { a20 = a22 = u2 = 0; c20 = c0; N20 = k0; N21 = k1; N22 = k2; m22 = m2; y2 = y_; }
#if NPAR
            if (tangents) EACH                                 // the contact's own changes before it are in none of its terms
              ty[a][e_ ? 1 : 2] = FREE == 1 ? tF[a][1] - tF[a][0]
                : tc0[a] - n * (nc_.e * ts[a][0] + nc_.c * ts[a][1]) - p * (pc_.e * ts[a][0] - pc_.c * ts[a][2]);
            (e_ ? t1 : t2) = t * own;
#endif
          }
        }
#endif
        real m10 = 0, m12 = 0, i0 = 0, i1 = 0, i2 = 0, l0 = 0, l2 = 0, k0 = 0, q20 = 0;     // the factors, for SOLVE
#if NI || NIF
        real m[NU][NU], low[NU][NU], inv[NU];                  // ... in a region, at an interface
#if !NIF
        const bool block = S.ion & 0x101;
#else
        const bool block = wide || S.ion & 0x101;
        real ba[3][3], fa[3][3];                               // an interface's: of the last point, the next one
        {
          const real u[3] = {-sH, u1, u2};
          for (int o = 0; o < 3; ++o) {
            ba[o][0] = u[o] * (back[o][0] - back[o][1]); ba[o][1] = u[o] * back[o][0]; ba[o][2] = u[o] * back[o][1];
            fa[o][0] = u[o] * (far[o][0] - far[o][1]); fa[o][1] = u[o] * far[o][0]; fa[o][2] = u[o] * far[o][1];
          }
        }
#endif
#if NI
        real qo[NI][NU], ki[NI], ti[NI];                       // Q's derivatives at the point, the rows' factors
        SPECIES { ki[s_] = ti[s_] = 0; for (int c = 0; c < NU; ++c) qo[s_][c] = 0; }
#endif
        if (block) {
          const real n0_[3][3] = {{N00, N01, N02}, {N10, N11, N12}, {N20, N21, N22}};
          real N[NU][NU], y[NU];
#pragma unroll
          for (int c = 0; c < NU; ++c) {
#if NI
            N[0][c] = (c < 3 ? n0_[0][c < 3 ? c : 0] : charges ? real(0) : -Z(c - 3) * ds_[c < 3 ? 0 : c - 3] * sH) - a00 * M_(0, c);
#else
            N[0][c] = n0_[0][c] - a00 * M_(0, c);
#endif
            N[1][c] = (c < 3 ? n0_[1][c < 3 ? c : 0] : real(0)) - a10 * M_(0, c) - a11 * M_(1, c);
            N[2][c] = (c < 3 ? n0_[2][c < 3 ? c : 0] : real(0)) - a20 * M_(0, c) - a22 * M_(2, c);
          }
#if NI && FREE == 3
          if (charges) for (int c = 3; c < NU; ++c) N[charges][c] -= Z(c - 3) * ds_[c - 3] * sH;
#endif
          y[0] = y0 - a00 * s[0]; y[1] = y1 - a10 * s[0] - a11 * s[1]; y[2] = y2 - a20 * s[0] - a22 * s[2];
#if NIF
          for (int o = 0; o < 3; ++o) {
#pragma unroll
            for (int c = 0; c < NU; ++c) N[o][c] += (c < 3 ? ba[o][c < 3 ? c : 0] : real(0)) - (ba[o][0] * M_(0, c) + ba[o][1] * M_(1, c) + ba[o][2] * M_(2, c));
            y[o] -= ba[o][0] * s[0] + ba[o][1] * s[1] + ba[o][2] * s[2];
          }
#endif
#if NI
          real cq[NI][2];                                      // what the row has of the next v, and its pivot
          SPECIES {
            const int r = 3 + s_;
            if (IN(S.ion, s_)) {
              const Reg& R = rg[REGION(S.ion, s_)];
              const bool open = ON(S.ion, s_) && !frozen;
              if (i == R.first || frozen) { qk[s_] = qv[s_] = 0; for (int c = 0; c < NU; ++c) qa[s_][c] = 0; }
              // the point's volume; for the number half the region's intervals beside it, with the contact's half
              const real own = moving || frozen ? H : H - 2 * ((i == R.first && !(R.contact & 1) ? R.wl : 0.f) + (i == R.last && !(R.contact & 2) ? R.wr : 0.f));
              const Band bl = filled(hq0[s_] + Z(s_) * D.v0, S.ks[s_]), br = filled(hq0[s_] + Z(s_) * vb, S.ks[s_]);
              const real nl = !moving && i == R.first && R.contact & 1 ? -2 * R.wl * expd(hq0[s_] + Z(s_) * D.v0) * bl.g : real(0);
              const real nr = !moving && i == R.last && R.contact & 2 ? -2 * R.wr * expd(hq0[s_] + Z(s_) * vb) * br.g : real(0), nr_ = nr * br.s;
              qv[s_] += (double)(own * gain[s_]);
              if (nl > 0) qv[s_] += (double)(nl + 2 * R.wl * R.cref);
              if (nr > 0) qv[s_] += (double)(nr + 2 * R.wr * R.cref);
              qa[s_][0] += Z(s_) * own * ds_[s_]; qa[s_][r] += own * ds_[s_] + nl * bl.s;
              const real k = open ? (moving ? D.vol * dti : R.rate * slow) : real(1), F = Fq[s_], FS = den[s_] * SUMQ(q0[s_]);
              const real c1 = den[s_] * q0[s_].c, c0 = Z(s_) * den[s_] * q0[s_].e, t = 1 / (c1 + k * (qa[s_][r] + nr_) + fabs(F));
              cq[s_][0] = (open ? c0 : -Z(s_) * nr_) * t; cq[s_][1] = -(den[s_] * q0[s_].o + k * (qa[s_][r] + nr_)) * t;
#pragma unroll
              for (int c = 0; c < NU; ++c)
                N[r][c] = ((c == 0 ? Z(s_) * FS : c == r ? FS : real(0)) - k * (qa[s_][c] + (c == 0 ? Z(s_) * nr_ : c == r ? nr_ : real(0)))) * t;
              y[r] = (k * (real)(qv[s_] + qk[s_]) - F) * t;
              const int g_ = REGION(S.ion, s_);
              const real old = old_[s_], far = at_x * Z(s_) * vol * dti;
              if (i == R.first) for (int q = 0; q < NREG; ++q) kz[q][s_] = 0;
              if (moving) { kz[g_][s_] -= (double)(own * old); tcz[g_] -= far * old; }
              ki[s_] = k; ti[s_] = t;
              for (int c = 0; c < NU; ++c) qo[s_][c] = qa[s_][c];
#if NPAR
              if (tangents) {
                if (i == R.first) EACH qt[a][s_] = 0;
                // by eta (_x) and by ln ks (_k): the old density, and its change over the step
                const real dl = eq0[s_] + Z(s_) * ev0, was_s = slope(iq0[s_], dl), up_ = den[s_] * gained(iq0[s_], dl);
                const real old_x = old * was_s, old_k = old_x - old, up_x = up_ * (was_s - iq0[s_].u), up_k = up_x - up_, dil_ = L.dil[g_];
                EACH {
                  const real xh = pt[i].x[a][r][w], g1_ = pt[i].dx[a][r][w], g0_ = pt[i].dx[a][0][w];
                  const real X = moving || frozen ? xh + Z(s_) * pt[i].x[a][0][w] : real(0);
                  const real ks_ = HAS(P_SITE, a) ? ds[a * NSEG + si].ks_r[s_] : 0.f, ks1 = HAS(P_SITE, a) && last && i < NP ? ds[a * NSEG + si + 1].ks_r[s_] : ks_;
                  DReg of_ = {0, 0, 0, 0};
                  if (HAS(P_ION, a)) of_ = A.dreg[((size_t)L.dev * NPAR + a) * NREG + g_];
                  const real of = of_.cref_r;
                  const real Fd = !moving ? real(0) : FS * X + F * ((HAS(P_MUI, a) ? ds[a * NSEG + si].mui_r[s_] : 0.f) - lam[a]) + c1 * g1_ + c0 * g0_ + den[s_] * (by_s[s_][0] * ks_ + by_s[s_][1] * ks1);
                  qt[a][s_] += (double)(moving ? own * ((up_x - dil_ * old_x) * X + (up_k - dil_ * old_k) * ks_)
                                              : -own * ((frozen ? old_x * X + old_k * ks_ : R.cref * of) + den[s_] * iq0[s_].u * ks_));
                  if (HAS(P_H, a) && !frozen) {                // the volumes, and what the number does not count of them
                    real d_ = (lam[a] * RIGHT(i) * hi + lamm[a] * LEFT(i) * hm) * gain[s_];
                    if (!moving && i == R.first) d_ -= 2 * of_.wl * (R.contact & 1 ? expd(hq0[s_] + Z(s_) * D.v0) * bl.g - R.cref : gain[s_]);
                    if (!moving && i == R.last) d_ -= 2 * of_.wr * (R.contact & 2 ? expd(hq0[s_] + Z(s_) * vb) * br.g - R.cref : gain[s_]);
                    qt[a][s_] += (double)d_;
                  }
                  if (nl > 0) qt[a][s_] += (double)(nl * (bl.s * Z(s_) * dd[a].v0 - bl.u * ks_) + 2 * R.wl * R.cref * of);
                  if (nr > 0) qt[a][s_] += (double)(2 * R.wr * R.cref * of - nr * br.u * ks_);
                  if (moving) { tc[a] -= far * dil_ * (old_x * X + old_k * ks_); ty[a][charges] += sH * Z(s_) * (up_x * X + up_k * ks_); }
                  else ty[a][charges] -= sH * Z(s_) * den[s_] * iq0[s_].u * ks_;
                  ty[a][r] = (k * ((real)qt[a][s_] + (HAS(P_VOL, a) ? dd[a].vol_r * (real)qv[s_] : real(0))) - Fd) * t;
                }
              }
#endif
            } else {
              for (int c = 0; c < NU; ++c) N[r][c] = c == r ? -1 : 0;
              cq[s_][0] = y[r] = 0; cq[s_][1] = -1;
            }
          }
#endif
#pragma unroll
          for (int r = 0; r < NU; ++r)
#pragma unroll
            for (int c = 0; c < NU; ++c) m[r][c] = N[r][c];
          m[0][0] -= c00; m[1][0] -= c10; m[2][0] -= c20; m[1][2] -= c12; m[2][1] -= c21;
          m[1][1] = m11 - a10 * M_(0, 1) - a11 * M_(1, 1); m[2][2] = m22 - a20 * M_(0, 2) - a22 * M_(2, 2);
#if NIF
#pragma unroll
          for (int o = 0; o < 3; ++o) {
            if (o) m[o][o] += ba[o][o] - (ba[o][0] * M_(0, o) + ba[o][1] * M_(1, o) + ba[o][2] * M_(2, o));
#pragma unroll
            for (int c = 0; c < 3; ++c) N[o][c] += fa[o][c];
          }
#endif
#if NI
          SPECIES { m[3 + s_][0] -= cq[s_][0]; m[3 + s_][3 + s_] = cq[s_][1]; }
#endif
          factor(m, low, inv);
#pragma unroll
          for (int c = 0; c < NU; ++c) {
            real z[NU];
            for (int r = 0; r < NU; ++r) z[r] = N[r][c];
            apply(m, low, inv, z);
            for (int r = 0; r < NU; ++r) M_(r, c) = z[r];
          }
          apply(m, low, inv, y);
          for (int r = 0; r < NU; ++r) s[r] = y[r];
#if NI
          SPECIES if (!ON(S.ion, s_) || frozen) for (int r = 0; r < NU; ++r) M_(r, 3 + s_) = r == 3 + s_;
          SPECIES {                                            // what Q changes by, in the next point's steps
            real q[NU], k = 0;
#pragma unroll
            for (int c = 0; c < NU; ++c) {
              real to = qa[s_][c];
#pragma unroll
              for (int r = 0; r < NU; ++r) to -= qa[s_][r] * M_(r, c);
              q[c] = to; k += qa[s_][c] * s[c];
            }
            for (int c = 0; c < NU; ++c) qa[s_][c] = q[c];
            qk[s_] += (double)k;
          }
#endif
        } else {
#endif
        N00 -= a00 * M_(0, 0); N01 -= a00 * M_(0, 1); N02 -= a00 * M_(0, 2);
        const real t11 = a10 * M_(0, 1) + a11 * M_(1, 1), t22 = a20 * M_(0, 2) + a22 * M_(2, 2);
        m11 -= t11; m22 -= t22;
        N10 -= a10 * M_(0, 0) + a11 * M_(1, 0); N11 -= t11; N12 -= a10 * M_(0, 2) + a11 * M_(1, 2);
        N20 -= a20 * M_(0, 0) + a22 * M_(2, 0); N21 -= a20 * M_(0, 1) + a22 * M_(2, 1); N22 -= t22;
        m10 = N10 - c10; m12 = N12 - c12;
        i1 = 1 / m11; l2 = (N21 - c21) * i1; l0 = N01 * i1;
        q20 = N20 - c20 - l2 * m10; i2 = 1 / (m22 - l2 * m12);
        k0 = (N02 - l0 * m12) * i2; i0 = 1 / (N00 - c00 - l0 * m10 - k0 * q20);
        y0 -= a00 * s[0]; y1 -= a10 * s[0] + a11 * s[1]; y2 -= a20 * s[0] + a22 * s[2];
        SOLVE(s[0], s[1], s[2], y0, y1, y2)
        SOLVE(M_(0, 0), M_(1, 0), M_(2, 0), N00, N10, N20)
        SOLVE(M_(0, 1), M_(1, 1), M_(2, 1), N01, N11, N21)
        SOLVE(M_(0, 2), M_(1, 2), M_(2, 2), N02, N12, N22)
#if NI
          SPECIES { for (int o = 0; o < NU; ++o) M_(3 + s_, o) = M_(o, 3 + s_) = 0; M_(3 + s_, 3 + s_) = 1; s[3 + s_] = 0; }
#endif
#if NI || NIF
        }
#endif
#if NI
        SPECIES {
          for (int o = 0; o < 3; ++o) pt[i].mq[s_ * (NU + 4) + o][w] = M_(o, 3 + s_);
          for (int o = 0; o < NU; ++o) pt[i].mq[s_ * (NU + 4) + 3 + o][w] = M_(3 + s_, o);
          pt[i].mq[s_ * (NU + 4) + 3 + NU][w] = s[3 + s_];
        }
#endif
        KEEP(pt[i].m[0], M_(0, 0), M_(0, 1), M_(0, 2))
        KEEP(pt[i].m[1], M_(1, 0), M_(1, 1), M_(1, 2))
        KEEP(pt[i].m[2], M_(2, 0), M_(2, 1), M_(2, 2))
        KEEP(pt[i].m[3], s[0], s[1], s[2])
#if NPAR || NLEV || NIF
        if (moving || NIF) {
          // `mean - held` at the last interval is minus the sum of x_i times what point i takes
          const real c_ = -at_x * vol;
          row[0] += c_ * (wn - wp); row[1] += c_ * wn; row[2] += c_ * wp;
#pragma unroll
          for (int o = 0; o < NU; ++o) ct += row[o] * s[o];
        }
#endif
#if NPAR
        if (tangents) {
          EACH {
            real b0 = ty[a][0] - a00 * ts[a][0], b1 = ty[a][1] * t1 - a10 * ts[a][0] - a11 * ts[a][1],
                       b2 = ty[a][2] * t2 - a20 * ts[a][0] - a22 * ts[a][2];
#if NIF
            real bi[3];
#pragma unroll
            for (int o = 0; o < 3; ++o) bi[o] = ba[o][0] * ts[a][0] + ba[o][1] * ts[a][1] + ba[o][2] * ts[a][2];
            b0 -= bi[0]; b1 -= bi[1]; b2 -= bi[2];
#endif
#if NI || NIF
            if (block) {
              ts[a][0] = b0; ts[a][1] = b1; ts[a][2] = b2;
#if NI
              SPECIES ts[a][3 + s_] = IN(S.ion, s_) ? ty[a][3 + s_] : real(0);
#endif
              apply(m, low, inv, ts[a]);
#if NI
              SPECIES {
                real k = 0;
#pragma unroll
                for (int c = 0; c < NU; ++c) k += qo[s_][c] * ts[a][c];
                qt[a][s_] += (double)k;
              }
#endif
            } else {
#if NI
              SPECIES ts[a][3 + s_] = 0;
#endif
#else
            {
#endif
            SOLVE(ts[a][0], ts[a][1], ts[a][2], b0, b1, b2)
            }
#pragma unroll
            for (int o = 0; o < NU; ++o) { pt[i].sx[a][o][w] = ts[a][o]; tc[a] += row[o] * ts[a][o]; }
          }
        }
#endif
#if NI
          if (moving) {
            SPECIES if (IN(S.ion, s_)) {                       // a region's ends: their densities' change
              const int g_ = REGION(S.ion, s_);
              const Reg& R = rg[g_];
#pragma unroll
              for (int end = 0; end < 2; ++end) if (i == (end ? R.last : R.first)) {
                const bool contact = R.contact & (end ? 2 : 1);
                const double eta = hq0[s_] + Z(s_) * (end ? vb : D.v0);
                const Band b_ = contact ? filled(eta, S.ks[s_]) : iq0[s_];
                const real at_ = contact ? expd(eta) * b_.g : den[s_], c = (end ? R.wr : R.wl) * at_, cs = c * b_.s;
                const real dl = eq0[s_] + Z(s_) * (contact ? (end ? ev1 : real(0)) : ev0), old = c * kept(b_, dl), up = c * gained(b_, dl);
                hold[g_] += old; held0[g_] += (double)up;
                re[g_][3 + s_] += cs;
                if (!contact) re[g_][0] += Z(s_) * cs;
                if (contact && end) late_z[g_] = Z(s_) * cs;
#if NPAR
                if (tangents) EACH {
                  const real X = pt[i].x[a][3 + s_][w] + Z(s_) * (contact ? (end ? dd[a].vL - 2 * dd[a].dv * (real)(L.Vint - (double)L.E[0]) + wr * (real)A.dlane[id].V[a] : pt[0].x[a][0][w]) : pt[i].x[a][0][w]);
                  const real was_s = slope(b_, dl), up_x = up * (was_s - b_.u), old_x = old * was_s, ks_ = HAS(P_SITE, a) ? ds[a * NSEG + si].ks_r[s_] : 0.f;
                  te[g_][a] += (up_x - L.dil[g_] * old_x) * X + (up_x - up - L.dil[g_] * (old_x - old)) * ks_;
                  if (HAS(P_H & P_ION, a)) {
                    const DReg& e = A.dreg[((size_t)L.dev * NPAR + a) * NREG + g_];
                    te[g_][a] += (end ? e.wr : e.wl) * at_ * (gained(b_, dl) - L.dil[g_] * kept(b_, dl));
                  }
                }
#endif
              }
            }
#pragma unroll
            for (int q = 0; q < NREG; ++q) {
              real b[NU];
              b[0] = -a00 * tz[q][0]; b[1] = -a10 * tz[q][0] - a11 * tz[q][1]; b[2] = -a20 * tz[q][0] - a22 * tz[q][2];
              SPECIES b[3 + s_] = ki[s_] * (real)kz[q][s_] * ti[s_];
#if NIF
              for (int o = 0; o < 3; ++o) b[o] -= ba[o][0] * tz[q][0] + ba[o][1] * tz[q][1] + ba[o][2] * tz[q][2];
#endif
              if (block) apply(m, low, inv, b);
              else { const real b0 = b[0], b1 = b[1], b2 = b[2]; SOLVE(b[0], b[1], b[2], b0, b1, b2) SPECIES b[3 + s_] = 0; }
              SPECIES {
                real k = 0;
#pragma unroll
                for (int c = 0; c < NU; ++c) k += qo[s_][c] * b[c];
                kz[q][s_] += (double)k;
              }
#pragma unroll
              for (int c = 0; c < NU; ++c) { tz[q][c] = b[c]; pt[i].sz[q][c][w] = b[c]; }
#if NPAR || NLEV || NIF
#pragma unroll
              for (int c = 0; c < NU; ++c) tcz[q] += row[c] * b[c];
#endif
            }
#pragma unroll
            for (int g_ = 0; g_ < NREG; ++g_) {
#if NPAR
              if (tangents) EACH
#pragma unroll
                for (int c = 0; c < NU; ++c) te[g_][a] += re[g_][c] * ts[a][c];
#endif
#pragma unroll
              for (int c = 0; c < NU; ++c) t0[g_] += re[g_][c] * s[c];
#pragma unroll
              for (int q = 0; q < NREG; ++q)
#pragma unroll
                for (int c = 0; c < NU; ++c) tez[g_][q] += re[g_][c] * tz[q][c];
              real to[NU];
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
#if NPAR || NLEV || NIF
        if (moving || NIF) {                                   // along with the elimination
          real to[NU];
#pragma unroll
          for (int c = 0; c < NU; ++c) {
            to[c] = row[c];
#pragma unroll
            for (int o = 0; o < NU; ++o) to[c] -= row[o] * M_(o, c);
          }
#if NIF
          for (int c = 0; c < NU; ++c) to[c] += late[c];
#endif
          for (int c = 0; c < NU; ++c) row[c] = to[c];
        }
#endif
#if NPAR
        if (tangents) EACH if (HAS(P_H, a)) tc[a] -= (held - passed) * (at_x * (lam[a] * hi + lamm[a] * hm) / H + xl[a]);
#endif
        for (int k = 0; k < 4; ++k) if (i == at_j[k]) {
          const real kd = D.vol * dti * fu;                    // the displacement current's
          Jm[k][0] = n * SUM(n0); Jm[k][1] = n * n0.c; Jm[k][2] = n * n0.e - kd;
#if STAT
          Jc[k] = (Fp - p * SUM(p0)) - (Fn - n * SUM(n0));
#endif
          Jm[k][3] = p * SUM(p0); Jm[k][4] = p * p0.c; Jm[k][5] = -p * p0.e;
          Jm[k][6] = kd * de; Jm[k][7] = held;
#if NI
          if (k < 3) SPECIES {
            const real on_ = moving ? -Z(s_) : 0;
            Jq[k][s_][0] = on_ * den[s_] * SUMQ(q0[s_]); Jq[k][s_][3] = on_ * Fq[s_] - Jq[k][s_][0]; Jq[k][s_][1] = on_ * den[s_] * q0[s_].c; Jq[k][s_][2] = on_ * Z(s_) * den[s_] * q0[s_].e;
          }
#endif
        }
      }
      mean += hi * D.per * held;
#if NPAR
      if (tangents) EACH if (HAS(P_H, a)) { xl[a] += lam[a] * hi * D.per; lamm[a] = lam[a]; }
#endif
#if NPAR || NI || NLEV || NIF
      at_x += hi * D.per;
#endif
      Dl = Dr; Fnl = Fn; Fpl = Fp; deep_n = tn < LEAST; deep_p = tp < LEAST;
#if STAT
      an0 = an1; ap0 = ap1;
#endif
      v0 = v1; f0 = f1; g0 = g1; Ln = n1; Lp = p1; hm = hi; dvm = dv; dem = de; fum = fu; epsm = S.eps;
      ev0 = ev1; ef0 = ef1; eg0 = eg1;
#if NI
      SPECIES { hq0[s_] = hq1[s_]; eq0[s_] = eq1[s_]; }
#endif
#if FIELD
      fnl = fmn; fpl = fmp; snl = sn_; spl = sp_; dvl = dv;
      if (i < NP && last) X_ = mo[si + 1];
#endif
      if (i < NP) { hi = pt[i + 1].h[w]; if (last) S = sg[++si]; }
    }
// The current over interval K_ of the differences d and the left point's steps of ln n, ln p
#define CURRENT(K_, D0_, D1_, D2_, LN_, LP_)                                                 \
  (Jm[K_][3] * (LP_) + Jm[K_][4] * (D2_) + Jm[K_][5] * (D0_)                                 \
   - (Jm[K_][0] * (LN_) + Jm[K_][1] * (D1_) + Jm[K_][2] * (D0_)))

    // ---- the internal voltage's step, from the current over the last interval
    real step = 0, j3 = 0;
    if (L.stage == 4 || (!poisson && LIT(at) > 0)) {
      // x(NP+1) = wr (1, -1, 1) step: neither ln n nor ln p moves there
      const real h0 = wr * (M_(0, 0) - M_(0, 1) + M_(0, 2)), h1 = wr * (M_(1, 0) - M_(1, 1) + M_(1, 2)), h2 = wr * (M_(2, 0) - M_(2, 1) + M_(2, 2));
      real fix = CURRENT(3, -s[0], -s[1], -s[2], 1 + s[1] + s[0], 1 + s[2] - s[0]) + Jm[3][6] + REST_OF(3);
      real slope = CURRENT(3, h0, h1, h2, -(h1 + h0), -(h2 - h0));
#if NPAR || NLEV || NIF
      fix += ct; slope += wr * (row[0] - row[1] + row[2]);
#endif
#if NI
      // what the ions' numbers ask of the changes of `dil`: with the voltage held (dd0), and per volt
      real jz[NREG];
      if (moving) {
        double B[NREG][NREG], Ex[NREG], Ev[NREG];
        for (int q = 0; q < NREG; ++q) {
          for (int c = 0; c < NREG; ++c) B[q][c] = -(double)tez[q][c];
          const double all = (double)(rg[q].tot + hold[q]);
          B[q][q] += all;
          Ex[q] = held0[q] - (double)L.dil[q] * all + (double)t0[q];
          Ev[q] = (double)(wr * (re[q][0] - re[q][1] + re[q][2] + late_z[q]));
          jz[q] = CURRENT(3, -tz[q][0], -tz[q][1], -tz[q][2], tz[q][1] + tz[q][0], tz[q][2] - tz[q][0]) + tcz[q];
        }
        for (int q = 0; q < NREG; ++q) {                       // Gauss and Jordan: Bi, the inverse
          const double i_ = 1 / B[q][q];
          for (int c = 0; c < NREG; ++c) { B[q][c] *= i_; Bi[q][c] *= i_; }
          for (int r = 0; r < NREG; ++r) if (r != q) {
            const double f_ = B[r][q];
            for (int c = 0; c < NREG; ++c) { B[r][c] -= f_ * B[q][c]; Bi[r][c] -= f_ * Bi[q][c]; }
          }
        }
        for (int q = 0; q < NREG; ++q) {
          for (int c = 0; c < NREG; ++c) { dd0[q] += Bi[q][c] * Ex[c]; per[q] += Bi[q][c] * Ev[c]; }
          fix += jz[q] * (real)dd0[q]; slope += jz[q] * (real)per[q];
        }
      }
#endif
      const real j_fix = fix, j_slope = slope, lean = FREE ? real(0) : mean - Jm[3][7];
      if (FREE) fix = slope = 0;
      const double Jx = (double)(D.jn * (fix + lean)) + D.Gsh * L.Vint;
      const double dJ = (double)(D.jn * slope) + D.Gsh;
      const double rest = at.flags & OC ? -Jx : at.V + (at.flags & RELATIVE ? L.Vref : 0.0) - L.Vint - D.R * Jx;
      const double by = at.flags & OC ? dJ : 1 + D.R * dJ;
      // Near the solution the slope is Newton's whatever its sign: a mobility in its field can fall with
      // the voltage, and in the dark the slope is a small difference
      const bool near = L.it > 0 && L.s1 < real(0.1);
      const real most = (near && by <= 0 ? 10 * L.s1 : real(5)) / fabs(wr);
      step = by > 0 || (near && by < 0) ? (real)fmin(fmax(rest / by, -(double)most), (double)most) : (rest > 0 ? most : -most);
      j3 = j_fix + j_slope * step;
#if NPAR
      if (tangents) {
        const double all = dJ;
#if NI
        if (moving) for (int q = 0; q < NREG; ++q) {
          EACH for (int c = 0; c < NREG; ++c)
            dz[a][q] += Bi[q][c] * (double)(te[c][a] - (HAS(P_ION, a) ? L.dil[c] * rg[c].tot * A.dreg[((size_t)L.dev * NPAR + a) * NREG + c].tot_r : 0.f));
        }
#endif
        const double J0 = FREE ? 0.0 : (double)(D.jn * (j3 + lean)), V0 = L.Vint + (double)step, J1 = J0 + D.Gsh * V0;
        EACH {
          const real bn = HAS(P_BAND, a) ? ds[a * NSEG + si].on : 0.f, bp = HAS(P_BAND, a) ? ds[a * NSEG + si].op : 0.f;
          // the contact's own tangents: at the start in the change, later in the old ones already
          const real swing = FREE & 2 ? real(0) : -2 * dd[a].dv * (real)(moving ? (double)(L.E[0] + step) : V0);   // V_T's part in the voltage
          const real b0 = moving ? swing : dd[a].vL + swing, b1 = moving ? -swing : dd[a].lnR - b0 - bn, b2 = moving ? swing : dd[a].lpR + b0 + bp;
          const double was = moving ? (double)A.dlane[id].V[a] : 0.0;
          const real d0 = M_(0, 0) * b0 + M_(0, 1) * b1 + M_(0, 2) * b2 - ts[a][0], d1 = M_(1, 0) * b0 + M_(1, 1) * b1 + M_(1, 2) * b2 - ts[a][1],
                     d2 = M_(2, 0) * b0 + M_(2, 1) * b1 + M_(2, 2) * b2 - ts[a][2];
          const real x0 = b0 - d0, x1 = b1 - d1, x2 = b2 - d2;
          real jd = CURRENT(3, d0, d1, d2, x1 + x0, x2 - x0) + tF[a][1] - tF[a][0] + tc[a]
                    + row[0] * b0 + row[1] * b1 + row[2] * b2;
          if (HAS(P_EPS, a)) jd += ds[a * NSEG + si].eps_r * Jm[3][6];
          if (HAS(P_VOL, a)) jd += dd[a].vol_r * (Jm[3][6] + lean);
          if (HAS(P_H, a)) jd -= lam[a] * Jm[3][6];
          if (FREE) jd = 0;
          double Jp = (double)(D.jn * jd) + dd[a].jn_r * J0 + dd[a].Gsh * V0 + D.Gsh * was;   // the voltage's tangent held
#if NI
          if (moving) for (int q = 0; q < NREG; ++q) {
            if (!(FREE & 2)) dz[a][q] += per[q] * (double)(swing / wr);
            if (!FREE) Jp += (double)(D.jn * jz[q]) * dz[a][q];
          }
#endif
          const double Vp = at.flags & OC ? -Jp / all
                            : ((at.flags & RELATIVE ? (double)A.dlane[id].ref[a] : 0.0) - was - dd[a].R * J1 - D.R * Jp) / (1 + D.R * all);
          const double Je = Jp + all * Vp, Ve = was + Vp + dd[a].R * J1 + D.R * Je;
          A.dlane[id].V[a] = was + Vp;
#if NI
          if (moving) for (int q = 0; q < NREG; ++q) dz[a][q] += per[q] * Vp;
          SPECIES ts[a][3 + s_] = 0;
#endif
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
#if NI
    real xq[NI], ddil[NREG];
    SPECIES xq[s_] = 0;
    for (int q = 0; q < NREG; ++q) {
      ddil[q] = clamp((real)(dd0[q] + per[q] * (double)step), real(0.3));
      size = fmax(size, fabs(ddil[q]));
    }
#endif
    for (int i = NP; i >= 1; --i) {
      if (si > 0 && i <= sg[si - 1].end) S = sg[--si];
      real d0, d1, d2;
#if NI
      real dq[NI];
#endif
      { READ(pt[i].m[0], m0_, m1_, m2_) READ(pt[i].m[1], m3_, m4_, m5_)
        READ(pt[i].m[2], m6_, m7_, m8_) READ(pt[i].m[3], s0_, s1_, s2_)
        d0 = m0_ * x0 + m1_ * x1 + m2_ * x2 - s0_; d1 = m3_ * x0 + m4_ * x1 + m5_ * x2 - s1_;
        d2 = m6_ * x0 + m7_ * x1 + m8_ * x2 - s2_;
#if NI
        real mq[NI][NU + 4];
        SPECIES {
          for (int c = 0; c < NU + 4; ++c) mq[s_][c] = pt[i].mq[s_ * (NU + 4) + c][w];
          d0 += mq[s_][0] * xq[s_]; d1 += mq[s_][1] * xq[s_]; d2 += mq[s_][2] * xq[s_];
          dq[s_] = mq[s_][3] * x0 + mq[s_][4] * x1 + mq[s_][5] * x2 - mq[s_][3 + NU];
#pragma unroll
          for (int c = 0; c < NI; ++c) dq[s_] += mq[s_][6 + c] * xq[c];
        }
        if (moving)
#pragma unroll
          for (int q = 0; q < NREG; ++q) {
            d0 -= ddil[q] * pt[i].sz[q][0][w]; d1 -= ddil[q] * pt[i].sz[q][1][w]; d2 -= ddil[q] * pt[i].sz[q][2][w];
            SPECIES dq[s_] -= ddil[q] * pt[i].sz[q][3 + s_][w];
          }
#endif
#if NPAR
        real y[NPAR][NU], x[NPAR][NU], g[NPAR][NU];
        if (tangents) EACH for (int o = 0; o < NU; ++o) {
          const real x_ = pt[i].x[a][o][w], g_ = pt[i].dx[a][o][w];
          y[a][o] = pt[i].sx[a][o][w]; x[a][o] = moving ? x_ : real(0); g[a][o] = moving ? g_ : real(0);
        }
#if NI
        if (tangents && moving) for (int q = 0; q < NREG; ++q) for (int o = 0; o < NU; ++o) {
          const real z_ = pt[i].sz[q][o][w];
          EACH y[a][o] += (real)dz[a][q] * z_;
        }
#endif
        if (tangents) EACH {
          const real a0 = ts[a][0], a1 = ts[a][1], a2 = ts[a][2];
          real g0_ = m0_ * a0 + m1_ * a1 + m2_ * a2 - y[a][0], g1_ = m3_ * a0 + m4_ * a1 + m5_ * a2 - y[a][1],
               g2_ = m6_ * a0 + m7_ * a1 + m8_ * a2 - y[a][2];
#if NI
          real gq[NI];
          SPECIES {
            const real* const mq_ = mq[s_];
            const real aq = ts[a][3 + s_];
            g0_ += mq_[0] * aq; g1_ += mq_[1] * aq; g2_ += mq_[2] * aq;
            gq[s_] = mq_[3] * a0 + mq_[4] * a1 + mq_[5] * a2 - y[a][3 + s_];
#pragma unroll
            for (int c = 0; c < NI; ++c) gq[s_] += mq_[6 + c] * ts[a][3 + c];
          }
          SPECIES {
            const int o = 3 + s_;
            ts[a][o] -= gq[s_]; pt[i].sx[a][o][w] = ts[a][o];
            pt[i].dx[a][o][w] = g[a][o] + gq[s_]; pt[i].x[a][o][w] = x[a][o] + ts[a][o];
          }
#endif
          ts[a][0] = a0 - g0_; ts[a][1] = a1 - g1_; ts[a][2] = a2 - g2_;
          pt[i].sx[a][0][w] = ts[a][0]; pt[i].sx[a][1][w] = ts[a][1]; pt[i].sx[a][2][w] = ts[a][2];
          pt[i].dx[a][0][w] = g[a][0] + g0_; pt[i].dx[a][1][w] = g[a][1] + g1_; pt[i].dx[a][2][w] = g[a][2] + g2_;
          pt[i].x[a][0][w] = x[a][0] + ts[a][0]; pt[i].x[a][1][w] = x[a][1] + ts[a][1]; pt[i].x[a][2][w] = x[a][2] + ts[a][2];
        }
#endif
      }
      x0 -= d0; x1 -= d1; x2 -= d2;
#if NI
      SPECIES xq[s_] -= dq[s_];
#endif
      for (int k = 0; k < 3; ++k) if (i == at_j[k]) {
        js[k] = CURRENT(k, d0, d1, d2, 1 + x1 + x0, 1 + x2 - x0) + Jm[k][6] - Jm[k][7] + REST_OF(k);
#if NI
        SPECIES js[k] += Jq[k][s_][0] * (1 + xq[s_] + Z(s_) * x0) + Jq[k][s_][1] * dq[s_] + Jq[k][s_][2] * d0 + Jq[k][s_][3];
#endif
      }
      LOAD(i, v, f, g, ev, ef, eg)
      const real sv = clamp(x0, 10);
#if NI
      double hq[NI];
      real eq[NI];
      LOADQ(i, hq, eq, ev)
      SPECIES if (IN(S.ion, s_)) {
        real ln = (real)(hq[s_] + Z(s_) * v), dn = xq[s_] + Z(s_) * x0, turn = 1;
#if SITES                                                      // where hardly a site is free, those count
        const real ks = S.ks[s_], free_ = ks > 0 ? -log(ks) - log1p(ks * exp(fmin(ln, real(80)))) : real(80);
        if (free_ < lfl) { ln = free_; dn = -dn; turn = -1; }
#endif
        const real to = dens_step(dn, ln < lfl);
        const real st = to == dn && sv == x0 ? xq[s_] : turn * to - Z(s_) * sv;
        size = fmax(size, fabs(to) * weight(ln, dn, to, lfl, D.floor));
        if (fresh) pt[i].eq1[s_][w] = pt[i].eq[s_][w];
        const double h = hq[s_] + (double)st;
        const real e = eq[s_] + st;
        pt[i].q[s_][w] = h; pt[i].eq[s_][w] = e;
      }
#endif
      size = fmax(size, fabs(sv));
      if (!poisson) {
        const real ln = (real)(f + v + S.on), lp = (real)(g - v - S.op), dn = x1 + x0, dp = x2 - x0;
#if RECYCLE
        // Photons fall where hardly a minority was: such a density goes to its place at once, and a step is not
        // done while one moves by more than e: the next one, and the tangents, start from it
        const real sn = ln < lfl && dn > 0 ? log1p(dn) : dens_step(dn, ln < lfl), sp = lp < lfl && dp > 0 ? log1p(dp) : dens_step(dp, lp < lfl);
        if (fmax(fabs(sn), fabs(sp)) > 1) size = fmax(size, real(1));
#else
        const real sn = dens_step(dn, ln < lfl), sp = dens_step(dp, lp < lfl);
#endif
        const real sf = sn == dn && sv == x0 ? x1 : sn - sv, sg_ = sp == dp && sv == x0 ? x2 : sp + sv;
        size = fmax(size, fmax(fabs(sn) * weight(ln, dn, sn, lfl, D.floor), fabs(sp) * weight(lp, dp, sp, lfl, D.floor)));
        pt[i].f[w] = f + (double)sf; pt[i].g[w] = g + (double)sg_;
        if (fresh) KEEP(pt[i].e1, pt[i].e[0][w], pt[i].e[1][w], pt[i].e[2][w])
        pt[i].e[0][w] = ev + sv; pt[i].e[1][w] = ef + sf; pt[i].e[2][w] = eg + sg_;
      }
      pt[i].v[w] = v + (double)sv;
    }
#if NPAR
#if NI
    if (tangents) EACH SPECIES pt[0].x[a][3 + s_][w] = pt[0].dx[a][3 + s_][w] = 0;
#endif
    if (tangents) EACH for (int o = 0; o < 3; ++o)             // from the left contact, whose own do not change
      pt[0].dx[a][o][w] = moving ? pt[0].dx[a][o][w] + ts[a][o] : ts[a][o] - pt[0].x[a][o][w];
#endif
#if NI
    for (int q = 0; q < NREG; ++q) L.dil[q] = moving ? L.dil[q] + ddil[q] : real(0);
    if (easing) size = fmax(size, real(1));
#endif
    L.Vint += (double)step; L.E[0] += step;
    L.fresh = 0; ++L.it;

    // ---- converged? The next step, stage or device
#ifdef DEBUG
    if (L.dev == DEBUG)
      printf("stage %d step %d it %d: size %.2e V %.4f j %.4e step %.2e hold %.1e branch %d\n", L.stage, L.k, L.it, (double)size, L.Vint, (double)j3, (double)step, (double)L.hold, L.branch);
#endif
    bool ok = poisson ? size < POISSON_TOL : STOP(size, L.s1, L.s2, L.it);
    // Steps that stay small without becoming smaller, and a current that does not move: a point where
    // the field changes its sign, and with it the root in a mobility's logarithm
    const real jnow = j3 + (mean - Jm[3][7]);
    if (!poisson && !tangents && L.it > 6 && fmax(size, fmax(L.s1, L.s2)) < real(1e-3) && fabs(jnow - L.jl) < real(1e-6) * (D.jscale + fabs(jnow))) ok = true;
    L.jl = jnow;
#if SURF
    // Where S holds for extraction alone, an injecting contact is ideal. Which of the two is kept until
    // Newton's steps are small: chosen anew in each of them, they alternate at the kink. From the third
    // change on (bits 4 and up count them) the first contact alone changes that has to: together they may
    // change for ever. Near the kink neither way may agree with its solution: from the fourth on they stay
    // as they are if that did not move the current beyond its tolerance
    if (!poisson && !tangents && D.both == 0 && (ok || size < real(1e-3))) {
      const double vR = D.vL - 2 * D.dv * L.Vint;              // the contacts' logarithms less those beside them
      const double d[4] = {pt[1].f[w] - (D.lnL - D.v0 - sg[0].on), pt[1].g[w] - (D.lpL + D.v0 + sg[0].op),
                           pt[NP].f[w] - (D.lnR - vR - sg[NSEG - 1].on), pt[NP].g[w] - (D.lpR + vR + sg[NSEG - 1].op)};
      int turn = 0;
      for (int k = 0; k < 4; ++k)
        if (D.S[k] >= 0 && !SURFACE(k) && fabs(d[k]) > 1e-13 && (d[k] > 0) != (L.branch >> k & 1) && !(turn && L.branch >> 4 > 2)) turn |= 1 << k;
      const real j = jnow;
      if (L.branch >> 4 > 5) {                                 // they go in circles: every combination in turn
        if (turn) {
          int may = 0;
          for (int k = 0; k < 4; ++k) may |= (D.S[k] >= 0 && !SURFACE(k)) << k;
          turn = (L.branch & 15) ^ (((L.branch | ~may) + 1) & may);
        }
      } else if (L.branch >> 4 > 3 && fabs(j - L.jt) < real(SPREAD) * (D.jscale + fabs(j))) turn = 0;
      if (turn) L.jt = j;
      if (turn) { L.branch = (L.branch ^ turn) + 16; L.s1 = L.s2 = real(1e30); if (L.it < 4 * A.maxit && L.branch >> 4 < 24) continue; }
    }
#endif
#if NPAR
    if (L.stage == 4) {
      // (a small step of densities still held says nothing: not then)
      if (tangents) ok = size < real(1e-2);  // else in FP64: the old tangents are gone
      else if ((ok || size < real(NEAR)) && L.it < A.maxit && !(L.hold > 0)) { L.tan = 1; L.s2 = L.s1; L.s1 = size; continue; }
      L.tan = 0;
    }
#endif
    // A start that takes long or loses its numbers begins anew, its densities held to a pseudo time
    // whose steps grow as Newton's become small; at the third time from a shorter first step
    if (L.k == 0 && !tangents) {
      const bool lost = !(fabs(step) < real(1e30)) || !(size < real(1e30)) || !(fabs(j3) < real(1e30));
      const int far = at.flags & OC ? 0 : (int)(fabs(wr * (real)at.V) * real(0.2));   // the steps to the voltage, 5 V_T each at most
      if (L.slow < 3 && (lost || (!ok && !L.slow && L.it >= DIRECT + far))) { L.slow = -(L.slow + 1); continue; }
      if (L.hold > 0 && !poisson) {
        ok = false;
        L.hold = size > 2 ? L.hold : L.hold * fmax(size * real(0.5), real(0.05));
        if (L.hold < 1) L.hold = 0;
      }
    }
    const real j = j3 + (mean - Jm[3][7]), base = FREE & 1 ? real(0) : j3 - Jm[3][7];   // at a free left end there is none
    const real spread = fmax(fmax(fabs(js[0] - base), fabs(js[1] - base)), fabs(js[2] - base));
    // A small step whose current still differs along the device: another one takes FP32's part of it
    // out. At the open circuit it does not move the voltage
    if (ok && !poisson && !tangents && L.stage == 4 && !(at.flags & OC) && L.it < 4 && !(spread < real(SETTLE) * (D.jscale + fabs(j)))) ok = false;
    L.s2 = L.s1; L.s1 = size;
    if (!ok && L.it < (L.slow ? 4 : 1) * A.maxit && !tangents) continue;
    const int it = L.it;
    L.branch &= 15; L.it = 0; L.s1 = L.s2 = real(1e30);
    if (L.stage < 4) { L.stage += L.stage == 2 && lit_oc ? 2 : 1; L.fresh = L.stage == 4; if (L.slow) L.hold = HELD(L.slow); continue; }
    const double Jx = (FREE ? 0.0 : (double)(D.jn * j)) + D.Gsh * L.Vint, Vx = L.Vint + D.R * Jx;
    A.V[D.first + L.k] = Vx; A.J[D.first + L.k] = (float)Jx;
    if (!ok || !(spread < real(SPREAD) * (D.jscale + fabs(j)))) { L.dev = -1; continue; }  // the rest stays at 0: FP64
    A.its[D.first + L.k] = it;
#if RAD
    {                                                          // the direct recombination of the state just found
      double rad = 0, dark = 0;
#if NPAR
      real drad[NPAR], ddark[NPAR];
      EACH drad[a] = ddark[a] = 0;
#endif
      S = sg[si = 0];
#if FIELD
      X_ = mo[0];
#endif
      for (int i = 1; i <= NP; ++i) {
        while (i > S.end) {
          S = sg[++si];
#if FIELD
          X_ = mo[si];
#endif
        }
        const real hl = pt[i - 1].h[w], hr = pt[i].h[w], H = RIGHT(i) * hr + LEFT(i) * hl;
        const double v = pt[i].v[w], tn = pt[i].f[w] + v + S.on, tp = pt[i].g[w] - v - S.op;
#if STAT
        const Band bn = band(tn - S.lnc), bp = band(tp - S.lnc);
#else
        constexpr Band bn = {0, 1, 1, 0}, bp = bn;
#endif
        const real np = expd(tn) * bn.g * expd(tp) * bp.g;
        real k = S.kd;
#if FIELD
        const real dl = DEAD(i - 1) ? real(0) : (real)(v - (i > 1 ? pt[i - 1].v[w] : D.v0)), dr = DEAD(i) ? real(0) : (real)((i < NP ? pt[i + 1].v[w] : D.vL - 2 * D.dv * L.Vint) - v);
        const bool before = X_.before > 0;
        const real y = before ? dl : dr, iy = 1 / (before ? hl : hr);
        real sn, sp;
        const real rn = rise_of(X_.gn, y, iy, sn), rp = rise_of(X_.gp, y, iy, sp), kn = X_.kln * exp(rn), kp = X_.klp * exp(rp), k0 = k + kn + kp;
        k = k0;
#if NTAB
        real bb = 0, db_ = 0, by_t = 0, by_E = 0, free_ = 0, stay = 1;
        if (X_.on > 0 && k0 > 0) {
          bb = X_.cb * fabs(dl + dr) / (hl + hr);
          const real t = log(k0) + X_.lb + bessel(bb, db_) - X_.cE, dL = t + braun(A.tab + ((size_t)L.dev * NTAB + X_.tab) * TAB * 4, t, by_t, by_E);
          free_ = 1 / (1 + exp(-dL)); stay = 1 / (1 + exp(dL)); k = k0 * stay;
        }
#endif
#endif
        rad += (double)(H * k * np); dark += (double)(H * k * S.ni2);
#if NPAR
        EACH {
          const DSeg& e = ds[a * NSEG + si];
          const real nc = LNC(a, si), x0 = pt[i].x[a][0][w];
          real dn = pt[i].x[a][1][w] + x0 - nc, dp = pt[i].x[a][2][w] - x0 - nc, wide = 0, dk = HAS(P_KD, a) ? e.kd : 0.f;
          if (HAS(P_BAND, a)) { dn += e.on; dp -= e.op; }
          real l0 = 0, l1 = 0;
          if (HAS(P_H, a)) {
            const float* const to = A.dh + ((size_t)L.dev * NSPAN + place(P_H, a)) * (NP + 2) + i;
            l0 = to[-1]; l1 = to[0]; wide = (l1 * RIGHT(i) * hr + l0 * LEFT(i) * hl) / H;
          }
#if FIELD
          const DMore none = {}, &x_ = HAS(P_MORE, a) ? dm[a * NSEG + si] : none;
          const real d0 = pt[i - 1].dx[a][0][w], d1 = pt[i].dx[a][0][w], root = sqrt(fabs(y) * iy), dy = before ? d0 : d1, ly = before ? l0 : l1;
          dk += kn * (x_.gn * root + sn * dy - real(0.5) * ly * rn) + x_.kln * exp(rn) + kp * (x_.gp * root + sp * dy - real(0.5) * ly * rp) + x_.klp * exp(rp);
#if NTAB
          if (X_.on > 0 && k0 > 0) {
            const real two = dl + dr, db = (x_.cb * fabs(two) + X_.cb * (two > 0 ? d0 + d1 : -(d0 + d1))) / (hl + hr) - bb * (l0 * hl + l1 * hr) / (hl + hr);
            dk = dk * stay - k0 * free_ * stay * ((1 + by_t) * (dk / k0 + x_.lb - x_.cE + db_ * db) + by_E * x_.cE);
          }
#endif
#endif
          drad[a] += H * (np * (k * (bn.s * dn + bp.s * dp + 2 * nc + wide) + dk));
          ddark[a] += H * (k * (HAS(P_KD, a) ? e.ni2 : 0.f) + (k * wide + dk) * S.ni2);
        }
#endif
      }
      double* const to = A.E + (size_t)(D.first + L.k) * 2;
      to[0] = rad; to[1] = dark;
#if NPAR
      EACH { float* const d = A.dE + ((size_t)(D.first + L.k) * NPAR + a) * 2; d[0] = (float)(drad[a] / rad); d[1] = dark > 0 ? (float)(ddark[a] / dark) : 0.f; }
#endif
    }
#endif
    if (A.state) {
      double* const to = A.state + (size_t)(D.first + L.k) * (NP + 1) * NU;
      to[0] = L.Vint; to[1] = L.branch;
      for (int i = 1; i <= NP; ++i) {
        double* const z = to + (size_t)i * NU;
        z[0] = pt[i].v[w]; z[1] = pt[i].f[w]; z[2] = pt[i].g[w];
#if NI
        SPECIES z[3 + s_] = pt[i].q[s_][w];
#endif
      }
    }
    if (at.flags & OC) L.Vref = Vx;
    if (moving && !(L.was > 0)) L.Th[0] = 0;                   // the steady state is time 0
    for (int o = 3; o > 0; --o) L.Th[o] = L.Th[o - 1];
    L.Th[0] = moving ? at.t : at.V;
    L.nh = L.k == 0 && !A.start ? 0 : at.flags & JUMP ? 1 : (L.nh < 3 ? L.nh + 1 : 3);
    L.was = dti;
    L.fresh = 1;
    if (++L.k == D.count) {
      if (A.last) carry(A.last + (size_t)L.dev * STATE, false, L, TAN_, pt, IT_, w);
      L.dev = -1;
    }
  }
  A.lanes[id] = L;
  if (done_steps) atomicAdd(A.steps, done_steps);
  if (L.dev != -2) atomicAdd(A.steps + 1, 1u);
}
