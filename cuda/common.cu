// What the kernels share: a carrier's flux over an interval, Newton's caps, three numbers kept
// in 63 bits, the 3 x 3 solve. kernel.py puts it in front of each.
typedef unsigned int u32;
typedef unsigned char u8;
typedef REAL real;
#define W 32                           // a warp
#if PACK
#define THREE 2                        // three numbers in 63 bits
typedef u32 num;
#else
#define THREE 3
typedef real num;
#endif

#define INL __device__ __forceinline__
INL real clamp(real x, real c) { return fmin(fmax(x, -c), c); }
#define LEAST (-83.0)                   // the least logarithm of a density
INL real expd(double t) {               // exp of an FP64 argument to the last digits of `real`
  t = fmin(fmax(t, LEAST), 80.0);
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
// right end (R). A step common to both ends changes it by the flux itself (the row's sum), one of
// the near end alone by F - c = -o, which the difference loses where the far end is far above.
struct Side {
  real F, c, e, o;
#if STAT || SITES
  real S;                              // the row's sum, F by Boltzmann's statistics
#endif
};
INL void edge(real x, real d, real g, Side& L, Side& R) {
  d = clamp(d, 60);
  real B, Bm, dB, dBm;
  bern(x, B, Bm, dB, dBm);
  const real ed = expm1(d), em = expm1(-d);
  L.o = g * Bm; R.o = g * B;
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
// m X = Y, m eliminated in the order f, g, v
#define SOLVE(X0_, X1_, X2_, Y0_, Y1_, Y2_)                                                  \
  { const real y1_ = (Y1_), z2_ = (Y2_) - l2 * y1_, z0_ = ((Y0_) - l0 * y1_ - k0 * z2_) * i0; \
    X2_ = (z2_ - q20 * z0_) * i2; X1_ = (y1_ - m10 * z0_ - m12 * X2_) * i1; X0_ = z0_; }
