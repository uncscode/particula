// Size quadrature for sensitivity.py. Inventories in µmol/m³ air. Liquid
// concentration in M. For prescribed ammonia, changes of nitrogen inventory
// imply an open boundary.
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
extern "C" int integrate(int n, int nt, int gas, int am, double *par, double *K,
                         double *num, double *seed, double *weight,
                         double *made, double *diag) {
  const double T = par[0], atm = par[1], g0 = par[2], n0 = par[3],
               water = par[4], dt = par[5] / nt, neutral = par[6], o3 = par[7],
               mult = par[8], bias = par[9], follow = par[11];
  const double B = 8.314462618 * T / 101325e6, k1 = K[0], k2 = K[1], k3 = K[2],
               kb = K[3], kw = K[4], ho = K[5], hs = K[6], r0 = K[7], r1 = K[8],
               r2 = K[9], hn = K[10],
               dg = 1.e-5 * pow(T / 298., 1.75) / (atm * 1.01325);
  vector<double> h(n, 1e-5), rates(n), y(n);
  double lastS = 1, lastN = 1, prod = 0;
  for (int it = 0; it < nt; it++) {
    for (int pass = 0; pass < 2; pass++) {
      double tm = (it + (pass ? .5 : 0.)) / nt;
      double sn = sin(M_PI * tm);
      double W = water * (sn * (1 + bias * cos(M_PI * tm)));
      double total = 0;
      for (int j = 0; j < n; j++) {
        y[j] = made[j] + (pass ? .5 * dt * rates[j] : 0.);
        total += y[j];
      }
      double avail = g0 - total;
      if (!gas && avail < -1e-10)
        return 1;
      double G = gas ? g0 : max(0., avail) * lastS, N = am ? n0 : n0 * lastN;
      if (W < 1e-10) {
        fill(rates.begin(), rates.end(), 0.);
        continue;
      }
      double siv = 0, na = 0, nh4 = 0;
      double pH = 0;
      int itg = 0;
      for (; itg < 50; itg++) {
        siv = na = nh4 = 0;
        double coS = 0., coN = 0.;
        double sol = hs * B * G, ba = hn * B * N, bc = ba * kb / kw;
        for (int j = 0; j < n; j++) {
          const double U = W * 1e3 * weight[j], s6 = (seed[j] + y[j]) / U,
                       base = neutral * (seed[j] + follow * y[j]) / U;
          double x = h[j];
          // Charge residual strictly increasing. Newton limited to positive H.
          for (int l = 0; l < 80; l++) {
            double left = x * (1 + bc) + base, a = (kw + sol * k1) / x,
                   b = 2 * sol * k1 * k2 / (x * x);
            double f = left - a - b - s6 * (1 + k3 / (x + k3));
            double slope =
                1 + bc + (a + 2 * b) / x + s6 * k3 / ((x + k3) * (x + k3));
            if (abs(f) < 2e-12 * left)
              break;
            if (l == 79)
              return 2;
            x = max(x * .1, x - f / slope);
          }
          h[j] = x;
          double a = k1 / x, b = a * k2 / x;
          coS += U * hs * B * (1 + a + b);
          coN += U * hn * B * (1 + kb * x / kw);
          nh4 += U * bc * x;
        }
        siv = coS * G;
        na = coN * N;
        if ((gas || abs(G + siv - avail) < 1e-10 * g0) &&
            (am || abs(N + na - n0) < 1e-10 * n0))
          break;
        if (!gas) {
          lastS = 1 / (1 + coS);
          G = max(0., avail) * lastS;
        }
        if (!am) {
          lastN = 1 / (1 + coN);
          N = n0 * lastN;
        }
      }
      if (itg == 50)
        return 3;
      double used = 0;
      for (int j = 0; j < n; j++) {
        const double U = W * 1e3 * weight[j];
        double a = k1 / h[j], b = a * k2 / h[j],
               ko = hs * B * G * mult * (r0 + r1 * a + r2 * b);
        double rad = cbrt(3 * U * 1e-9 / (4 * M_PI * num[j]));
        double q = rad * sqrt(ko / 1e-9);
        double Q = q > .001 ? 3 * (1 / tanh(q) - 1 / q) / q : 1 - q * q / 15;
        double tau =
            rad * rad / (3 * dg) +
            rad * sqrt(2 * M_PI * .048 / (8.314462618 * T)) / (3 * .04);
        double rate = ko * Q * o3 * ho * U / (1 + tau * ho * B * 1e9 * ko * Q);
        rates[j] = rate;
        if (pass)
          made[j] += rate * dt;
        used += rate * dt;
      }
      if (pass) {
        prod += used;
        // Table 5 excludes the initial seed. Sum both additional sources
        // at this midpoint before taking the maximum over time.
        const double supplied = neutral * follow * total;
        diag[0] = max(diag[0], nh4 + supplied);
        diag[1] = max(diag[1], siv);
        diag[2] = max(diag[2], -log10(h[int(par[10])]));
        diag[3] = max(diag[3], abs(G + siv - avail));
        diag[4] = max(diag[4], abs(N + na - n0));
        diag[5] = max(diag[5], double(itg));
        diag[6] = max(diag[6], used / g0);
      }
    }
  }
  diag[7] = prod;
  if (!isfinite(prod) || (!gas && prod > g0 + 1e-9))
    return 4;
  return 0;
}
