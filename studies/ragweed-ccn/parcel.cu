// One CUDA block per ascent and one dry-size/material class per active thread.
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
constexpr double V = 4.18879020478639098, RD = 287.05799595894405,
                 RV = 461.52280831345604;
constexpr double L = 2.5e6, CP = 1005., G = 9.80665;
__device__ double psat(double t) {
  return 611.2 * exp(L / RV * (1. / 273.15 - 1. / t));
}
__device__ double rh(double p, double t, double q) {
  return p * q / ((RD / RV + q) * psat(t));
}
__device__ double volume(double p, double t, double q) {
  return (RD + RV * q) * t / p;
}
__device__ double2 sum(double a, double b) {
  __shared__ double2 parts[32];
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (int off = 16; off; off /= 2) {
    a += __shfl_down_sync(0xffffffff, a, off);
    b += __shfl_down_sync(0xffffffff, b, off);
  }
  if (!lane)
    parts[warp] = make_double2(a, b);
  __syncthreads();
  if (!warp) {
    a = lane < blockDim.x / 32 ? parts[lane].x : 0.;
    b = lane < blockDim.x / 32 ? parts[lane].y : 0.;
    for (int off = 16; off; off /= 2) {
      a += __shfl_down_sync(0xffffffff, a, off);
      b += __shfl_down_sync(0xffffffff, b, off);
    }
    if (!lane)
      parts[0] = make_double2(a, b);
  }
  __syncthreads();
  double2 res = parts[0];
  __syncthreads();
  return res;
}
struct Drop {
  double a, a3, k;
  // Solve backward Euler in squared wet radius with the native parcel's
  // diffusional resistance, latent heat conduction, activity and Kelvin term.
  __device__ double step(double u0, double u, double t, double p, double sr,
                         double dt, double &dr) {
    double diff = 2.11e-5 * pow(t / 273.15, 1.94) * 101325. / p;
    double m = diff * psat(t) / (RV * t), kg = dt * 2. * m / 1000.,
           K = 0.001 * (4.39 + .071 * t);
    double lo = a * a, hi = u0 + kg * sr;
    for (int j = 0; j < 24; j++) {
      double r = sqrt(u), wet = r * u, frac = (wet - a3) / a3, den = frac + k;
      double cv = .144 / (1000. * RV * t * r), kel = exp(cv);
      double eq = frac / den * kel,
             eq_u = (kel * 1.5 * r * k / (a3 * den * den) - eq * cv / (2. * u));
      double b = L * m / (t * K), eff = 1. + b * eq * (L / (RV * t) - 1. - cv);
      double dep = b * (eq_u * (L / (RV * t) - 1. - cv) + eq * cv / (2. * u));
      double residual = (u - u0) * eff - kg * (sr - eq),
             slope = eff + (u - u0) * dep + kg * eq_u;
      dr = kg / fmax(.2, slope);
      if (fabs(residual) < 1e-12 * u + 1e-27)
        break;
      if (residual > 0.)
        hi = u;
      else
        lo = u;
      double next = u - residual / fmax(.2, slope);
      u = (next >= lo && next <= hi) ? next : .5 * (lo + hi);
    }
    return u;
  }
};
// path consists of T,p,RH,q at every accepted step, retained on device for
// the changed-population replay under baseline thermodynamic forcing.
__global__ void __launch_bounds__(1024, 1)
    ascent(const double *params, const double *seed, double *path, double *out,
           double *wet, int n, int steps, int arm) {
  int box = blockIdx.x, lane = threadIdx.x, i = lane < n ? lane : 0;
  const double *c = seed + (box * n + i) * 4, *par = params + box * 12;
  Drop d = {c[0], c[0] * c[0] * c[0], c[2]};
  double num = lane < n ? c[1] : 0., r = c[3], u = r * r;
  double t = par[0], p = par[1], w = par[2], dt = par[3],
         sr0 = par[arm == 2 ? 5 : 4];
  double e = psat(t) * sr0, q = RD / RV * e / (p - e);
  double qt = q + sum(num * V * 1000. * (r * u - d.a3), 0.).x;
  double height = 0., after = -2., above = 0., mind = 0.;
  double mx = -2., mxz = 0., imbalance = 0., imp = 0.;
  for (int s = 0; s < steps; s++) {
    w = par[2] * par[8 + (3 * s) / steps];
    height += w * dt;
    double v = volume(p, t, q), dp = -(1. + qt) * G * w * dt / v,
           td = t + v * dp / CP;
    double dl = 0., x = u, sr = rh(p + dp, td, q);
    double *state = path + (box * steps + s) * 4;
    if (arm == 1) {
      double deriv;
      t = state[0];
      p = state[1];
      sr = state[2];
      q = state[3];
      x = d.step(u, x, t, p, sr, dt, deriv);
    } else {
      p += dp;
      for (int j = 0; j < 10; j++) {
        double deriv;
        x = d.step(u, x, td + L / CP * dl, p, sr, dt, deriv);
        double newr = sqrt(x);
        double2 change = sum(num * V * 1000. * (newr * x - r * u),
                             num * V * 1500. * newr * deriv);
        dl = change.x;
        double q1 = q - dl, t1 = td + L / CP * dl;
        double pred = rh(p, t1, q1), err = sr - pred;
        if (fabs(err) < 1.e-11 || j == 9) {
          imp = fmax(imp, fabs(err));
          break;
        }
        double slope = pred * ((RD / RV) / (q1 * (RD / RV + q1)) +
                               L * L / (CP * RV * t1 * t1));
        sr -= err / (1. + slope * change.y);
      }
      q -= dl;
      t = td + L / CP * dl;
      sr = rh(p, t, q);
      if (!lane) {
        state[0] = t;
        state[1] = p;
        state[2] = sr;
        state[3] = q;
      }
    }
    u = x;
    r = sqrt(u);
    if (s >= steps * 2 / 3)
      after = fmax(sr - 1., after);
    if (sr > 1.)
      above += dt;
    if (s >= steps / 3 && s < steps * 2 / 3)
      mind = fmin(mind, sr - 1.);
    if (sr - 1. > mx) {
      mx = sr - 1.;
      mxz = height;
    }
  }
  if (lane < n)
    wet[box * n + lane] = r;
  imbalance = q + sum(num * V * 1000. * (r * u - d.a3), 0.).x - qt;
  if (!lane) {
    double *o = out + box * 12;
    o[0] = 100. * mx;
    o[1] = mxz;
    o[2] = volume(p, t, q);
    o[3] = imbalance;
    o[4] = imp;
    o[5] = t;
    o[8] = 100. * after;
    o[9] = height;
    o[10] = above;
    o[11] = 100. * mind;
  }
}

__global__ void crossing(const double *params, const double *seed,
                         const double *path, const double *wet, double *out,
                         int n, int steps, int arm) {
  int box = blockIdx.x, tr = threadIdx.x / 32, lane = threadIdx.x % 32;
  const double *par = params + box * 12;
  int nb = (int)par[6], fine = (int)par[7];
  double target = par[11] * 1e-6;
  int start = tr == 0 ? 0 : nb + 147, end = tr == 0 ? nb : nb + 147 + fine;
  int j = start;
  while (j < end && wet[box * n + j] < target)
    ++j;
  double *dst = out + box * 12 + 6 + tr;
  if (j == start || j == end) {
    if (!lane)
      *dst = j == start ? -1. : 1e8;
    return;
  }
  const double *lo = seed + (box * n + j - 1) * 4;
  const double *hi = lo + 4;
  double T = par[0], dt = par[3], sr0 = par[arm == 2 ? 5 : 4];
  double low = 0., high = 1.;
  for (int lev = 0; lev < 2; lev++) {
    double h = (high - low) / 33.;
    double f = low + (lane + 1) * h;
    double a = lo[0] * exp(f * log(hi[0] / lo[0])),
           k = lo[2] + f * (hi[2] - lo[2]);
    double bottom = 1., top = cbrt(1. + k * sr0 / (1. - sr0));
    for (int i = 0; i < 46; i++) {
      double g = .5 * (bottom + top), water = g * g * g - 1.;
      double s = water / (water + k) * exp(.144 / (1000. * RV * T * a * g));
      if (s < sr0)
        bottom = g;
      else
        top = g;
    }
    Drop d = {a, a * a * a, k};
    double rad = a * .5 * (bottom + top), u = rad * rad;
    for (int s = 0; s < steps; ++s) {
      const double *p = path + (box * steps + s) * 4;
      double der;
      u = d.step(u, u, p[0], p[1], p[2], dt, der);
    }
    unsigned flags = __ballot_sync(0xffffffff, u < target * target);
    int count = __popc(flags);
    if (count < 32 && flags != ((1u << count) - 1u)) {
      if (!lane)
        *dst = -2.;
      return;
    }
    low += count * h;
    high = low + h;
  }
  if (!lane)
    *dst = (j - start - 1) + .5 * (low + high);
}

extern "C" const char *device_name() {
  static cudaDeviceProp prop;
  return cudaGetDeviceProperties(&prop, 0) == cudaSuccess ? prop.name
                                                          : "unavailable";
}
extern "C" int paired(double *params, double *seeds, double *out, double *wet,
                      int b, int n, int steps) {
  void *ptr[5] = {};
  size_t sizes[] = {size_t(b) * 12 * 8, size_t(b) * n * 4 * 8,
                    size_t(b) * steps * 4 * 8, size_t(b) * 12 * 8,
                    size_t(b) * n * 8};
  cudaError_t err = cudaSetDevice(0);
  for (int i = 0; i < 5 && !err; i++)
    err = cudaMalloc(&ptr[i], sizes[i]);
  if (!err)
    err = cudaMemcpy(ptr[0], params, sizes[0], cudaMemcpyHostToDevice);
  for (int j = 0; j < 3 && !err; j++) {
    err = cudaMemcpy(ptr[1], seeds + (j == 0 ? 0 : b * n * 4), sizes[1],
                     cudaMemcpyHostToDevice);
    if (!err) {
      ascent<<<b, 32 * ((n + 31) / 32)>>>((double *)ptr[0], (double *)ptr[1],
                                          (double *)ptr[2], (double *)ptr[3],
                                          (double *)ptr[4], n, steps, j);
      err = cudaGetLastError();
    }
    if (!err) {
      crossing<<<b, 64>>>((double *)ptr[0], (double *)ptr[1], (double *)ptr[2],
                          (double *)ptr[4], (double *)ptr[3], n, steps, j);
      err = cudaGetLastError();
    }
    if (!err)
      err = cudaDeviceSynchronize();
    if (!err)
      err = cudaMemcpy(out + j * b * 12, ptr[3], sizes[3],
                       cudaMemcpyDeviceToHost);
    if (!err)
      err =
          cudaMemcpy(wet + j * b * n, ptr[4], sizes[4], cudaMemcpyDeviceToHost);
  }
  for (auto p : ptr)
    if (p)
      cudaFree(p);
  if (err)
    fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(err));
  return err;
}
