// Cycles: gas/water exchange (core.h) split with aqueous S(IV) oxidation and
// collisions. Class state: n (/kg dry air), S (mol sulfate), V (m3 insoluble),
// y=(W,N,A) mol, all per particle.
#include "core.h"
namespace pm {
#define NX 12
// x: 0 SO2 total mol/kg, 1 H2O2 total, 2 O3 mol/kg (held), 3 chem on, 4 coag
// scale, 5 dissipation m2/s3, 6 dt cloud, 7 dt clear, 8 S made mol/kg, 9
// collision steps every k, 10 number lost /kg, 11 S lost to O3 path mol/kg
HD double coldT(double k, double b, double T) {
  return k * exp(b * (1 / T - 1 / 298.15));
}
HD void chem(const Cfg &c, const Env &e, int nb, const double *n,
             const double *y, const double *hg, double *S, double *x,
             double dt) {
  double T = e.T, RT = RG * T, sh = 0, sl = 0, atm = 1 / 101325.;
  double Hs = coldT(1.23, 3145, T), K1 = coldT(1.3e-2, 1960, T),
         K2 = coldT(6.6e-8, 1500, T), Hh = coldT(1e5, 7297, T),
         k = coldT(7.5e7, -4430, T);
  double Ho = coldT(1.1e-2, 2400, T), k0 = 2.4e4, k1 = coldT(3.7e5, -5530, T),
         k2 = coldT(1.5e9, -5280, T);
  for (int i = 0; i < nb; i++) {
    double L = n[i] * y[3 * i] * MWW * e.rho;
    sl += L;
    sh += L * (1 + K1 / hg[i] + K1 * K2 / (hg[i] * hg[i]));
  } // litre water per m3 air
  double fs_ = e.rho * RT * atm / (1 + Hs * sh * RT * atm),
         fh_ = e.rho * RT * atm /
               (1 + Hh * sl * RT * atm); // mol/kg -> atm in equilibrium
  double po = x[2] * e.rho * RT * atm, w = 0, wo = 0;
  for (int i = 0; i < nb; i++) {
    double L = n[i] * y[3 * i] * MWW, h = hg[i];
    w += L / (1 + 13 * h);
    wo += L * (k0 + k1 * K1 / h + k2 * K1 * K2 / (h * h));
  }
  double kk = k * Hs * K1 * Hh * fs_ * fh_ * w, a = x[0], b = x[1],
         X = 0; // mol/kg/s per (mol/kg)^2
  if (a > 0 && b > 0) {
    double d = (a - b) * kk * dt;
    if (fabs(d) < 1e-6)
      X = a * b * kk * dt / (1 + a * kk * dt);
    else if (d > 0) {
      double q = exp(-d);
      X = a * b * (1 - q) / (a - b * q);
    } else {
      double q = exp(d);
      X = a * b * (1 - q) / (b - a * q);
    }
  }
  double Y = (a - X) * (1 - exp(-Hs * fs_ * Ho * po * wo * dt));
  for (int i = 0; i < nb; i++) {
    double h = hg[i], L = y[3 * i] * MWW;
    S[i] +=
        X * L / (1 + 13 * h) / w +
        (wo > 0 ? Y * L * (k0 + k1 * K1 / h + k2 * K1 * K2 / (h * h)) / wo : 0);
  }
  x[0] -= X + Y;
  x[1] -= X;
  x[8] += X + Y;
  x[11] += Y;
}
struct Pt {
  double r, v, D, c, g, Re, m;
};
HD void part(double T, double p, double rho, double m, double r, Pt &o) {
  double mu = 1.8325e-5 * (416.16 / (T + 120)) * pow(T / 296.16, 1.5),
         lam = 2 * mu / (p * sqrt(8 * MWA / (PI * RG * T))), kn = lam / r,
         cc = 1 + kn * (1.257 + .4 * exp(-1.1 / kn));
  double rp = m / (4. / 3 * PI * r * r * r),
         v = 2. / 9 * r * r * (rp - rho) * G0 * cc / mu;
  for (int k = 0; k < 6; k++) {
    double Re = 2 * r * v * rho / mu;
    double vn =
        2. / 9 * r * r * (rp - rho) * G0 * cc / mu / (1 + .15 * pow(Re, .687));
    v = .5 * (v + vn);
    if (Re < .01)
      break;
  }
  double kb = 1.380649e-23;
  o.r = r;
  o.v = v;
  o.m = m;
  o.D = kb * T * cc / (6 * PI * mu * r);
  o.c = sqrt(8 * kb * T / (PI * m));
  double l = 8 * o.D / (PI * o.c), d = 2 * r;
  o.g = (pow(d + l, 3) - pow(d * d + l * l, 1.5)) / (3 * d * l) - d;
  o.Re = 2 * r * v * rho / mu;
}
HD double kern(const Pt &a, const Pt &b, double nu, double eps,
               double *parts) { // b is the larger
  double R = a.r + b.r, D = a.D + b.D, g = sqrt(a.g * a.g + b.g * b.g),
         c = sqrt(a.c * a.c + b.c * b.c),
         KB = 4 * PI * R * D / (R / (R + g) + 4 * D / (c * R));
  double sc = cbrt(nu / a.D),
         KE = KB * .45 * (b.Re <= 1 ? cbrt(b.Re) : sqrt(b.Re)) * sc;
  double dv = fabs(b.v - a.v), St = a.v * dv / (b.r * G0),
         EV = St > 1.214 ? pow(1 + .75 * log(2 * St) / (St - 1.214), -2) : 0,
         EA = St * St / ((St + .5) * (St + .5)),
         E = (60 * EV + EA * b.Re) / (60 + b.Re);
  double KG = E * PI * R * R * dv,
         KI = PI * pow(eps, .75) / (G0 * pow(nu, .25)) * R * R * dv,
         KS = sqrt(8 * PI * eps / (15 * nu)) * R * R * R;
  if (parts) {
    parts[0] = KB;
    parts[1] = KE;
    parts[2] = KG;
    parts[3] = KI;
    parts[4] = KS;
  }
  return KB + KE + sqrt(KG * KG + KI * KI + KS * KS);
}
#define NCW 16
HD void coag(const Cfg &c, const Env &e, int nb, double *n, double *S,
             double *V, double *y, double *x, double *w, double dt) {
  Pt *P = (Pt *)w;
  double *dn = w + 7 * nb, *ls = w + 8 * nb,
         *G = w + 9 * nb; // G: gains of S,V,W,N,A
  double mu = 1.8325e-5 * (416.16 / (e.T + 120)) * pow(e.T / 296.16, 1.5),
         nu = mu / e.rho;
  for (int i = 0; i < nb; i++) {
    double vol = S[i] * c.vS() + V[i] + y[3 * i + 1] * c.vN() +
                 y[3 * i] * MWW / 1000,
           m = y[3 * i] * MWW + S[i] * .13214 + V[i] * 2000 +
               y[3 * i + 1] * .080043;
    part(e.T, e.p, e.rho, m, cbrt(.75 / PI * vol), P[i]);
    dn[i] = ls[i] = 0;
  }
  for (int i = 0; i < 5 * nb; i++)
    G[i] = 0;
  double f = dt * e.rho * x[4];
  for (int i = 0; i < nb; i++) {
    double a = 0;
    for (int j = 0; j < nb; j++)
      if (j != i && (P[j].r > P[i].r || (P[j].r == P[i].r && j > i)))
        a += kern(P[i], P[j], nu, x[5], 0) * n[j];
    ls[i] = a * f;
    dn[i] = .5 * kern(P[i], P[i], nu, x[5], 0) * n[i] * f;
  }
  for (int i = 0; i < nb; i++) {
    if (!(ls[i] > 0))
      continue;
    double q = n[i] * (1 - exp(-ls[i])) / ls[i] * f;
    for (int j = 0; j < nb; j++)
      if (j != i && (P[j].r > P[i].r || (P[j].r == P[i].r && j > i))) {
        double z = q * kern(P[i], P[j], nu, x[5], 0) * n[j];
        G[j] += z * S[i];
        G[nb + j] += z * V[i];
        for (int k = 0; k < 3; k++)
          G[(2 + k) * nb + j] += z * y[3 * i + k];
      }
  }
  for (int i = 0; i < nb; i++) {
    double keep = exp(-ls[i]), n0 = n[i], m = n0 * keep * exp(-dn[i]);
    x[10] += n0 - m;
    n[i] = m;
    S[i] = (n0 * keep * S[i] + G[i]) / m;
    V[i] = (n0 * keep * V[i] + G[nb + i]) / m;
    for (int k = 0; k < 3; k++)
      y[3 * i + k] = (n0 * keep * y[3 * i + k] + G[(2 + k) * nb + i]) / m;
  }
}
// one parcel. gout 14 per output, cout 6 per class (W,N,A,S,V,n)
HD int drive(const double *cf, int nk, const double *knots, int nb, double *n,
             double *S, double *V, double *y, double *x, double *wk, double *w2,
             double *st, int nout, const double *tout, double *gout,
             double *cout, int maxsub, const Tab &tb, const Pure &pt,
             double *prog) {
  // prog: 0 output index, 1 collision accumulator, 2 status
  Cfg c{cf};
  double *hg = wk + 27 * nb;
  int io = (int)prog[0];
  double dum[10];
  double *cc = w2 + NCW * nb;
  for (int it = 0; it < maxsub && io < nout; it++) {
    double t = st[0], tn = tout[io];
    bool wet = prog[3] > 0;
    double d = wet ? x[6] : x[7];
    bool out = true;
    if (t + d < tn - 1e-6) {
      tn = t + d;
      out = false;
    }
    if (tn > t) {
      st[7] = 0;
      st[8] = 0;
      advance(cf, nk, knots, nb, n, S, V, y, wk, st, 1, &tn, dum, cc, 20000, tb,
              pt);
      if (st[8] != 1) {
        prog[2] = 2;
        return 2;
      }
    }
    double dt = tn - t;
    Env e;
    double a, b, l, z;
    wind(nk, knots, tn, z);
    globals(c, nb, n, y, z, st[2], e, a, b, l);
    prog[3] = e.rh > .985 || l * MWW > 2e-5 ? 1 : 0;
#ifdef ENDPOINT_ACIDITY
    // The archived scheme carries acidity forward from the start of the
    // last accepted exchange substep. Test freshly equilibrated acidity.
    auto refresh_acidity = [&]() {
      for (int i = 0; i < nb; ++i) {
        Sol solution;
        const double water = y[3 * i] * MWW;
        speciate(pt, e, c.gamma_on(), S[i] / water, y[3 * i + 1] / water,
                 y[3 * i + 2] / water, hg[i], solution);
      }
    };
    if (dt > 0 && x[3] > 0)
      refresh_acidity();
#endif
    if (dt > 0) {
      if (x[3] > 0)
        chem(c, e, nb, n, y, hg, S, x, dt);
      if (x[4] > 0) {
        prog[1] += dt;
        if (prog[1] >= x[9] - 1e-9 || out || prog[3] != (wet ? 1 : 0)) {
          coag(c, e, nb, n, S, V, y, x, w2, prog[1]);
          prog[1] = 0;
        }
      }
    }
    if (out) {
#ifdef ENDPOINT_ACIDITY
      refresh_acidity();
#endif
      double hv = 0, lv = 0;
      for (int i = 0; i < nb; i++) {
        double L = n[i] * y[3 * i];
        hv += L * hg[i];
        lv += L;
      }
      double *g = gout + 14 * io;
      double r[10] = {tn, z, e.T, st[2], e.rh, a, b, l, 1 / e.rho, hv / lv};
      for (int k = 0; k < 10; k++)
        g[k] = r[k];
      g[10] = x[0];
      g[11] = x[1];
      g[12] = x[8];
      g[13] = st[3];
      st[3] = 0;
      double *q = cout + (size_t)6 * nb * io;
      for (int i = 0; i < nb; i++) {
        for (int k = 0; k < 3; k++)
          q[6 * i + k] = y[3 * i + k];
        q[6 * i + 3] = S[i];
        q[6 * i + 4] = V[i];
        q[6 * i + 5] = n[i];
      }
      io++;
      prog[0] = io;
    }
  }
  if (io >= nout)
    prog[2] = 1;
  return 0;
}
} // namespace pm
