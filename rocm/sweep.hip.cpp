// The block Thomas sweep of a batch in one HIP kernel (solver._block_thomas), called by JAX
// through the XLA FFI. One thread per device runs over every grid point, its carry in registers.
// A, B, C: n x NP x b x b, d: n x NP x b x k, x like d; cp: scratch, n x NP x b x b.
#include <hip/hip_runtime.h>
#include "xla/ffi/api/ffi.h"
namespace ffi = xla::ffi;

template <int R, int M, int K>
__device__ __forceinline__ void mm(const double (&a)[R][M], const double (&b)[M][K], double (&o)[R][K]) {
  for (int r = 0; r < R; ++r) for (int c = 0; c < K; ++c) {
    double s = a[r][0] * b[0][c];
    for (int m = 1; m < M; ++m) s += a[r][m] * b[m][c];
    o[r][c] = s;
  }
}
__device__ __forceinline__ void inv(const double (&m)[3][3], double (&o)[3][3]) {  // adjugate / determinant
  const double a = m[0][0], b = m[0][1], c = m[0][2], d = m[1][0], e = m[1][1], f = m[1][2], g = m[2][0], h = m[2][1], i = m[2][2];
  const double c00 = e * i - f * h, c10 = f * g - d * i, c20 = d * h - e * g;
  const double q = 1.0 / (a * c00 + b * c10 + c * c20);
  o[0][0] = c00 * q; o[0][1] = (c * h - b * i) * q; o[0][2] = (b * f - c * e) * q;
  o[1][0] = c10 * q; o[1][1] = (a * i - c * g) * q; o[1][2] = (c * d - a * f) * q;
  o[2][0] = c20 * q; o[2][1] = (b * g - a * h) * q; o[2][2] = (a * e - b * d) * q;
}
__device__ __forceinline__ void inv(const double (&m)[5][5], double (&o)[5][5]) {  // solver._inverse5's partition
  double P[3][3], Q[3][2], R[2][3], Pi[3][3], PiQ[3][2], RPi[2][3], RPQ[2][2], Si[2][2], T[2][3], U[3][3], V[3][2];
  for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) P[r][c] = m[r][c]; for (int c = 0; c < 2; ++c) Q[r][c] = m[r][3 + c]; }
  for (int r = 0; r < 2; ++r) for (int c = 0; c < 3; ++c) R[r][c] = m[3 + r][c];
  inv(P, Pi); mm(Pi, Q, PiQ); mm(R, Pi, RPi); mm(R, PiQ, RPQ);
  const double a = m[3][3] - RPQ[0][0], b = m[3][4] - RPQ[0][1], c = m[4][3] - RPQ[1][0], d = m[4][4] - RPQ[1][1], q = 1.0 / (a * d - b * c);
  Si[0][0] = d * q; Si[0][1] = -b * q; Si[1][0] = -c * q; Si[1][1] = a * q;
  mm(Si, RPi, T); mm(PiQ, T, U); mm(PiQ, Si, V);
  for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) o[r][c] = Pi[r][c] + U[r][c]; for (int c = 0; c < 2; ++c) o[r][3 + c] = -V[r][c]; }
  for (int r = 0; r < 2; ++r) { for (int c = 0; c < 3; ++c) o[3 + r][c] = -T[r][c]; for (int c = 0; c < 2; ++c) o[3 + r][3 + c] = Si[r][c]; }
}
template <int B, int K>
__global__ void sweep(const double* __restrict__ A, const double* __restrict__ Bb, const double* __restrict__ C,
                      const double* __restrict__ D, double* __restrict__ X, double* __restrict__ CP, int n, int NP) {
  const int dev = blockIdx.x * blockDim.x + threadIdx.x;
  if (dev >= n) return;
  const size_t s0 = size_t(dev) * NP;  // the device's first point
  double cp[B][B] = {}, dp[B][K] = {}, a[B][B], m[B][B], mi[B][B], t[B][B], c[B][B], u[B][K];
  for (int i = 0; i < NP; ++i) {
    const double *pa = A + (s0 + i) * B * B, *pb = Bb + (s0 + i) * B * B, *pc = C + (s0 + i) * B * B, *pd = D + (s0 + i) * B * K;
    for (int r = 0; r < B; ++r) for (int q = 0; q < B; ++q) { a[r][q] = pa[r * B + q]; c[r][q] = pc[r * B + q]; }
    mm(a, cp, t); mm(a, dp, u);
    for (int r = 0; r < B; ++r) for (int q = 0; q < B; ++q) m[r][q] = pb[r * B + q] - t[r][q];
    for (int r = 0; r < B; ++r) for (int q = 0; q < K; ++q) u[r][q] = pd[r * K + q] - u[r][q];
    inv(m, mi); mm(mi, c, cp); mm(mi, u, dp);
    double *qc = CP + (s0 + i) * B * B, *qx = X + (s0 + i) * B * K;
    for (int r = 0; r < B; ++r) { for (int q = 0; q < B; ++q) qc[r * B + q] = cp[r][q]; for (int q = 0; q < K; ++q) qx[r * K + q] = dp[r][q]; }
  }
  for (int i = NP - 2; i >= 0; --i) {  // dp holds x[i + 1]
    const double* qc = CP + (s0 + i) * B * B; double* qx = X + (s0 + i) * B * K;
    for (int r = 0; r < B; ++r) for (int q = 0; q < B; ++q) c[r][q] = qc[r * B + q];
    mm(c, dp, u);
    for (int r = 0; r < B; ++r) for (int q = 0; q < K; ++q) { dp[r][q] = qx[r * K + q] - u[r][q]; }
    for (int r = 0; r < B; ++r) for (int q = 0; q < K; ++q) qx[r * K + q] = dp[r][q];
  }
}
template <int B, int K>
static bool launch(int b, int k, hipStream_t s, const double* A, const double* Bb, const double* C, const double* D, double* X, double* CP, int n, int NP) {
  if (b != B || k != K) return false;
  sweep<B, K><<<dim3((n + 63) / 64), dim3(64), 0, s>>>(A, Bb, C, D, X, CP, n, NP);
  return true;
}
static ffi::Error Sweep(hipStream_t s, ffi::Buffer<ffi::DataType::F64> A, ffi::Buffer<ffi::DataType::F64> Bb, ffi::Buffer<ffi::DataType::F64> C,
                        ffi::Buffer<ffi::DataType::F64> D, ffi::Result<ffi::Buffer<ffi::DataType::F64>> X, ffi::Result<ffi::Buffer<ffi::DataType::F64>> CP) {
  auto dim = D.dimensions();
  if (dim.size() != 4) return ffi::Error(XLA_FFI_Error_Code_INVALID_ARGUMENT, "jaxdd_sweep: d is n x NP x b x k");
  const int n = dim[0], NP = dim[1], b = dim[2], k = dim[3];
#define TRY(B, K) launch<B, K>(b, k, s, A.typed_data(), Bb.typed_data(), C.typed_data(), D.typed_data(), X->typed_data(), CP->typed_data(), n, NP)
  const bool ok = TRY(3, 1) || TRY(3, 2) || TRY(3, 3) || TRY(3, 4) || TRY(3, 5) || TRY(3, 6) || TRY(3, 7) || TRY(3, 8) || TRY(3, 9) ||
                  TRY(5, 1) || TRY(5, 2) || TRY(5, 3) || TRY(5, 4) || TRY(5, 5) || TRY(5, 6) || TRY(5, 7) || TRY(5, 8) || TRY(5, 9);
  if (!ok) return ffi::Error(XLA_FFI_Error_Code_INVALID_ARGUMENT, "jaxdd_sweep: no kernel for this b and k");
  const hipError_t e = hipPeekAtLastError();
  if (e != hipSuccess) return ffi::Error(XLA_FFI_Error_Code_INTERNAL, hipGetErrorString(e));
  return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(jaxdd_sweep, Sweep,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<hipStream_t>>()
        .Arg<ffi::Buffer<ffi::DataType::F64>>().Arg<ffi::Buffer<ffi::DataType::F64>>().Arg<ffi::Buffer<ffi::DataType::F64>>().Arg<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>().Ret<ffi::Buffer<ffi::DataType::F64>>());
