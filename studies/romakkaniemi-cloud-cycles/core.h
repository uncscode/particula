// Closed parcel: size classes exchange H2O, HNO3 and NH3 with one finite gas
// supply. Per-class state (mol/particle): W water, N total nitrate, A total
// ammonia. Sulfate S fixed. Water growth, hydrostatic and heat laws copy
// particula.dynamics.parcel (continuum, unit accommodation).
#include <math.h>
#ifndef HD
#define HD inline
#endif
#define NCFG 26
#define NTB 2048
#define NSTAT 10
namespace pm {
const double RG = 8.31446261815324, MWA = 0.0289644, MWW = 0.01801528,
             LV = 2.5e6, CPD = 1005., G0 = 9.80665, PI = 3.14159265358979;
struct Pure {
  double v[NTB][8][2];
}; // pure-electrolyte log10 gamma(298 K)/zz... and the shared T-correction, vs
   // ln I
const double LI0 = -20., DLI = 26. / (NTB - 1);
struct Env {
  double T, p, rh, cN, cA, rho, resist, logc, kN, kA, k1, kelv, ksol, rn, cb,
      DN, DA, lamN, lamA, lamW, lamH;
};
struct Cfg {
  const double *c;
  HD double T0() const { return c[0]; }
  HD double p0() const { return c[1]; }
  HD double qw() const { return c[2]; } // total water mol/kg dry air
  HD double qn() const { return c[3]; } // total nitrate mol/kg (gas+particle)
  HD double qa() const { return c[4]; }
  HD double liq0() const {
    return c[5];
  } // initial liquid water mol/kg (heat reference)
  HD double aN() const { return c[6]; }
  HD double aA() const { return c[7]; }
  HD double aW() const { return c[8]; } // <=0: native continuum law
  HD double sig() const { return c[9]; }
  HD double gamma_on() const { return c[10]; } // 1 Kusik-Meissner, 0 ideal
  HD double kvS() const { return c[11]; }
  HD double kvN() const { return c[12]; } // kappa * molar volume
  HD double vS() const { return c[13]; }
  HD double vN() const { return c[14]; }
  HD double rtol() const { return c[15]; }
  HD double dtmax() const { return c[16]; }
  HD double Rd() const { return c[17]; }
  HD double fixedT() const {
    return c[18];
  } // 1: hold T,p,rh at reference (open water/heat reservoir)
  HD double rhset() const { return c[19]; }
  HD double kvO() const { return c[20]; }
  HD double vO() const {
    return c[21];
  } // per mol sulfate: added inert/organic solute
  HD double sn() const {
    return c[22];
  } // scale factor of HNO3 solubility constant
  HD double sa() const { return c[23]; }
  HD double treset() const { return c[24]; }
  HD double skelv() const { return c[25]; } // peak diagnostics start here
};
HD double es(double T) {
  return 611.2 * exp(LV * MWW / RG * (1 / 273.15 - 1 / T));
}
HD double vh(double T, double a, double b) {
  double u = 298.15 / T;
  return exp(a * (u - 1) + b * (1 + log(u) - u));
}
HD double fs(double kn, double al) {
  return .75 * al * (1 + kn) / (kn * kn + kn + .283 * kn * al + .75 * al);
}
HD double tcond(double T) { return 1e-3 * (4.39 + 0.071 * T); }
HD void setenv(const Cfg &c, double T, double p, double qv, double gN,
               double gA, Env &e) {
  e.T = T;
  e.p = p;
  double rv = RG / MWW, rd = c.Rd();
  double q = qv * MWW;
  e.rh = p * q / (rd / rv + q) / es(T);
  if (c.fixedT() > 0)
    e.rh = c.rhset();
  e.rho = p / ((rd + q * rv) * T);
  e.cN = gN * e.rho;
  e.cA = gA * e.rho;
  double Dw = 2.11e-5 * pow(T / 273.15, 1.94) * 101325 / p;
  double a = rv * T / (Dw * es(T)),
         b = LV / (tcond(T) * T) * (LV / (rv * T) - 1);
  e.resist = a;
  e.logc = b;
  e.DN = 0.1145e-4 * pow(T / 296., 1.75) * 101325 / p;
  e.DA = 0.1978e-4 * pow(T / 273.15, 1.81) * 101325 / p;
  e.lamN = 3 * e.DN / sqrt(8 * RG * T / (PI * .063013));
  e.lamA = 3 * e.DA / sqrt(8 * RG * T / (PI * .017031));
  e.lamW = 3 * Dw / sqrt(8 * RG * T / (PI * MWW));
  e.lamH = 6.6e-8 * (101325 / p) * (T / 293.15);
  // equilibrium constants on molal/atm basis (Kim et al. 1993 set used in
  // ISORROPIA/EQUISOLV families)
  e.kN = c.sn() * 2.511e6 * vh(T, 29.17, 16.83);
  double kh = 57.64 * vh(T, 13.79, -5.39), kb = 1.805e-5 * vh(T, -1.50, 26.92),
         kw = 1.010e-14 * vh(T, -22.52, 26.92);
  e.kA = c.sa() * kh * kb / kw;
  e.k1 = 1.015e-2 * vh(T, 8.85, 25.14);
  e.kelv = 2 * c.sig() / (RG * T);
  e.ksol = e.kelv * c.skelv();
  e.rn = 5.7e-10 * vh(T, -21.02, 0);
  e.cb = 6e-12 * exp(1200 * (1 / T - 1 / 298.15)) +
         1e-14; // NH4+ dissociation; bicarbonate at 400 ppm plus OH
}
HD double km0(double q, double zz,
              double I) { // Kusik-Meissner log10 gamma, 298 K
  double r = sqrt(I), C = 1 + .055 * q * exp(-.023 * I * I * I),
         B = .75 - .065 * q;
  return zz * (log10(1 + B * pow(1 + .1 * I, q) - B) - .5107 * r / (1 + C * r));
}
HD double cor(double I) {
  double r = sqrt(I);
  return .039 * pow(I, .92) - .41 * r / (1 + r);
}
HD void pure_table(Pure &t) {
  double q[7] = {2.60, -.1, 8., -1.15, -.25, .82, 6.},
         z[7] = {1, 2, 1, 1, 2, 1, 1};
  for (int i = 0; i < NTB; i++) {
    double x = LI0 + i * DLI, I = exp(x), e = 1e-4;
    for (int k = 0; k < 8; k++) {
      double a = k < 7 ? km0(q[k], z[k], I) : cor(I),
             p = k < 7 ? km0(q[k], z[k], exp(x + e)) : cor(exp(x + e)),
             m = k < 7 ? km0(q[k], z[k], exp(x - e)) : cor(exp(x - e));
      t.v[i][k][0] = a;
      t.v[i][k][1] = (p - m) / (2 * e) * DLI;
    }
  }
}
HD void lookup(const Pure &t, double I, double *o) {
  double x = (log(I) - LI0) / DLI;
  if (x < 0)
    x = 0;
  if (x > NTB - 1.0001)
    x = NTB - 1.0001;
  int i = (int)x;
  double u = x - i, u2 = u * u, u3 = u2 * u;
  double a = 2 * u3 - 3 * u2 + 1, b = u3 - 2 * u2 + u, c = -2 * u3 + 3 * u2,
         d = u3 - u2;
  for (int k = 0; k < 8; k++)
    o[k] = a * t.v[i][k][0] + b * t.v[i][k][1] + c * t.v[i + 1][k][0] +
           d * t.v[i + 1][k][1];
}
// solve proton balance. mS,mN,mA molal totals. x: in/out guess of h
struct Sol {
  double h, b, gHN, ratio, g1;
}; // gHN: gamma^2(HNO3); ratio gammaNH4/gammaH ; g1: gammaH gammaSO4/gammaHSO4
HD void speciate(const Pure &pt, const Env &e, double on, double mS, double mN,
                 double mA, double &hg, Sol &o) {
  double h = hg > 0 ? hg : 1e-3, cb = e.cb; // bicarbonate + OH
  o.b = 0;
  o.gHN = 1;
  o.ratio = 1;
  o.g1 = 1;
  double ex = mN + 2 * mS - mA;
  for (int it = 0; it < 30; it++) {
    double h0 = h;
    double k = e.k1 / o.g1; // mH*mSO4/mHSO4 = k
    // f(h)= h + NH4 - N - 2S + b - cb/h ; NH4 = A/(1+ kb'/h)
    double r = e.rn / o.ratio; // NH4 = A h/(h+r)
    for (int j = 0; j < 60; j++) {
      double b = mS * h / (h + k), nn = mA * r / (h + r);
      double f = h - ex - nn + b - cb / h,
             d = 1 + mS * k / ((h + k) * (h + k)) +
                 mA * r / ((h + r) * (h + r)) + cb / (h * h);
      double hn = h - f / d;
      if (hn <= .05 * h)
        hn = .05 * h;
      if (hn > 20 * h)
        hn = 20 * h;
      double dd = fabs(hn - h);
      h = hn;
      if (dd < 1e-13 * h)
        break;
    }
    o.b = mS * h / (h + k);
    if (on <= 0)
      break;
    double s4 = mS - o.b, am = mA * h / (h + r);
    double I = .5 * (h + am + mN + o.b + 4 * s4) + 1e-12;
    double T = e.T;
    double A = .5107 * sqrt(I) / (1 + sqrt(I));
    double L[8];
    lookup(pt, I, L);
    double ca = 1.125 - .005 * (T - 273.15), cc = .125 - .005 * (T - 273.15);
    const double zz[7] = {1, 2, 1, 1, 2, 1, 1};
    for (int k = 0; k < 7; k++)
      L[k] = ca * L[k] - cc * zz[k] * L[7];
    double L_HN = L[0], L_HS = L[1], L_HB = L[2], L_AN = L[3], L_AS = L[4],
           L_AB = L_HB + L[5] - L[6]; // NH4HSO4 from HHSO4 NH4Cl HCl
    double y1N = mN / I, y1S = 2.25 * s4 / I, y1B = o.b / I;
    double FH =
        y1N * L_HN + y1S * L_HS + y1B * L_HB + A * (y1N + 2 * y1S + y1B);
    double FA =
        y1N * L_AN + y1S * L_AS + y1B * L_AB + A * (y1N + 2 * y1S + y1B);
    double xH = h / I, xA = am / I, xH2 = 2.25 * h / I, xA2 = 2.25 * am / I;
    double FN = xH * L_HN + xA * L_AN + A * (xH + xA);
    double FB = xH * L_HB + xA * L_AB + A * (xH + xA);
    double FS = xH2 * L_HS + xA2 * L_AS + A * 2 * (xH2 + xA2);
    double lHN = -A + .5 * (FH + FN), lAN = -A + .5 * (FA + FN),
           lHB = -A + .5 * (FH + FB), lHS = -2 * A + 2. / 3 * (FH + FS / 2);
    o.gHN = exp(2.302585092994046 * (2 * lHN));
    o.ratio = exp(2.302585092994046 * (2 * (lAN - lHN)));
    o.g1 = exp(2.302585092994046 * (3 * lHS - 2 * lHB));
    if (it > 0 && fabs(h - h0) < 1e-9 * h)
      break;
  }
  o.h = h;
  hg = h;
}
struct Cls {
  double f[3], kW, kN, kA, r, aw, pN, pA;
};
HD void rate(const Pure &pt, const Cfg &c, const Env &e, double S, double V,
             double W, double N, double A, double &hg, Cls &o) {
  double vw = W * MWW / 1000., sol = S * (c.kvS() + c.kvO()) + N * c.kvN(),
         dry = S * c.vS() + V + N * c.vN();
  double r = cbrt(.75 / PI * (vw + dry));
  o.r = r;
  o.aw = vw / (vw + sol);
  double kg = W * MWW;
  Sol q;
  speciate(pt, e, c.gamma_on(), S / kg, N / kg, A / kg, hg, q);
  double nh4 = A / kg * q.h / (q.h + e.rn / q.ratio);
  double pN = q.h * (N / kg) * q.gHN / e.kN * 101325 * exp(e.ksol * 29e-6 / r),
         pA = nh4 * q.ratio / (q.h * e.kA) * 101325 * exp(e.ksol * 17.5e-6 / r);
  double Kw = exp(e.kelv * MWW / 1000. / r);
  double fd = 1, fh = 1;
  if (c.aW() > 0) {
    fd = fs(e.lamW / r, c.aW());
    fh = fs(e.lamH / r, 1.);
  }
  o.kW = 4 * PI * r / (e.resist / fd + e.logc / fh) / MWW;
  o.kN = 4 * PI * r * e.DN * fs(e.lamN / r, c.aN());
  o.kA = 4 * PI * r * e.DA * fs(e.lamA / r, c.aA());
  double cn = pN / (RG * e.T), ca = pA / (RG * e.T);
  o.pN = pN;
  o.pA = pA;
  o.f[0] = o.kW * (e.rh - o.aw * Kw);
  o.f[1] = o.kN * (e.cN - cn);
  o.f[2] = o.kA * (e.cA - ca);
}
HD bool inv3(const double *a, double *o) {
  double c0 = a[4] * a[8] - a[5] * a[7], c1 = a[5] * a[6] - a[3] * a[8],
         c2 = a[3] * a[7] - a[4] * a[6], d = a[0] * c0 + a[1] * c1 + a[2] * c2;
  if (!(fabs(d) > 0))
    return false;
  d = 1 / d;
  o[0] = c0 * d;
  o[3] = c1 * d;
  o[6] = c2 * d;
  o[1] = (a[2] * a[7] - a[1] * a[8]) * d;
  o[4] = (a[0] * a[8] - a[2] * a[6]) * d;
  o[7] = (a[1] * a[6] - a[0] * a[7]) * d;
  o[2] = (a[1] * a[5] - a[2] * a[4]) * d;
  o[5] = (a[2] * a[3] - a[0] * a[5]) * d;
  o[8] = (a[0] * a[4] - a[1] * a[3]) * d;
  return true;
}
struct Tab {
  double a[4][4], c[4][4], m[4], e[4], g, al[4];
};
HD void tableau(Tab &t) {
  double g = 4.3586652150845900e-01;
  double al[4][4] = {{0, 0, 0, 0},
                     {8.7173304301691801e-01, 0, 0, 0},
                     {8.4457060015369423e-01, -1.1299064236484185e-01, 0, 0},
                     {0, 0, 1, 0}};
  double G[4][4] = {{g, 0, 0, 0},
                    {-8.7173304301691801e-01, g, 0, 0},
                    {-9.0338057013044082e-01, 5.4180672388095326e-02, g, 0},
                    {2.4212380706095346e-01, -1.2232505839045147e+00,
                     5.4526025533510214e-01, g}};
  double b[4] = {2.4212380706095346e-01, -1.2232505839045147e+00,
                 1.5452602553351020e+00, g};
  double bh[4] = {3.7810903145819369e-01, -9.6042292212423178e-02, .5,
                  2.1793326075422950e-01};
  double I[4][4];
  for (int j = 0; j < 4; j++)
    for (int i = 0; i < 4; i++) {
      double s = i == j;
      for (int k = 0; k < i; k++)
        s -= G[i][k] * I[k][j];
      I[i][j] = s / G[i][i];
    }
  for (int i = 0; i < 4; i++) {
    t.al[i] = 0;
    for (int j = 0; j < 4; j++) {
      t.al[i] += al[i][j];
      double s = 0;
      for (int k = 0; k < 4; k++)
        s += al[i][k] * I[k][j];
      t.a[i][j] = s;
      t.c[i][j] = -I[i][j];
    }
  }
  for (int j = 0; j < 4; j++) {
    double s = 0, u = 0;
    for (int k = 0; k < 4; k++) {
      s += b[k] * I[k][j];
      u += (b[k] - bh[k]) * I[k][j];
    }
    t.m[j] = s;
    t.e[j] = u;
  }
  t.g = g;
}
HD double wind(int nk, const double *k, double t,
               double &z) { // piecewise-linear velocity, integral z
  z = 0;
  if (nk == 1) {
    z = k[1] * t;
    return k[1];
  }
  for (int i = 0; i < nk - 1; i++) {
    double t0 = k[2 * i], t1 = k[2 * i + 2], w0 = k[2 * i + 1],
           w1 = k[2 * i + 3];
    if (t <= t1) {
      double x = t - t0, s = (w1 - w0) / (t1 - t0);
      z += w0 * x + .5 * s * x * x;
      return w0 + s * x;
    }
    z += .5 * (w0 + w1) * (t1 - t0);
  }
  z += k[2 * nk - 1] * (t - k[2 * nk - 2]);
  return k[2 * nk - 1];
}
// work: per class 3 y + 3 ynew + 4*3 u + 9 inv + 3 (kW,kN,kA) + 1 hguess  = 31
#define NWORK 31
HD void globals(const Cfg &c, int nb, const double *n, const double *y,
                double z, double p, Env &e, double &gN, double &gA,
                double &liq) {
  double a = 0, b = 0, d = 0;
  for (int i = 0; i < nb; i++) {
    a += n[i] * y[3 * i];
    b += n[i] * y[3 * i + 1];
    d += n[i] * y[3 * i + 2];
  }
  liq = a;
  gN = c.qn() - b;
  gA = c.qa() - d;
  double load = 1 + c.qw() * MWW;
  double T = c.T0() - G0 * z * load / CPD + LV * MWW * (a - c.liq0()) / CPD;
  if (c.fixedT() > 0)
    T = c.T0();
  setenv(c, T, p, c.qw() - a, gN, gA, e);
}
// st: t,h,p,rhmax,trhmax,steps,rejects,iout,status,zrhmax
HD void advance(const double *cf, int nk, const double *knots, int nb,
                const double *n, const double *S, const double *V, double *y,
                double *wk, double *st, int nout, const double *tout,
                double *gout, double *cout, int maxsteps, const Tab &tb,
                const Pure &pt) {
  Cfg c{cf};
  double t = st[0], h = st[1], p = st[2];
  int io = (int)st[7];
  if (st[8] != 0)
    return;
  double *yn = wk, *u = wk + 3 * nb, *M = wk + 15 * nb, *kk = wk + 24 * nb,
         *hg = wk + 27 * nb, *bb = wk + 28 * nb;
  double rt = c.rtol();
  for (int step = 0; step < maxsteps && io < nout; step++) {
    double tend = tout[io];
    bool hit = false, knot = false;
    double hh = h;
    if (t + hh >= tend - 1e-9 * fmax(1., tend)) {
      hh = tend - t;
      hit = true;
    }
    for (int i = 0; i < nk; i++) {
      double tk = knots[2 * i];
      if (tk >
          t + 1e-9 *
                  fmax(1.,
                       t)) { // never step across a change of the velocity path
        if (t + hh >= tk - 1e-9 * fmax(1., tk)) {
          knot = true;
          if (!(hit && fabs(tend - tk) <= 1e-9 * fmax(1., tk))) {
            hh = tk - t;
            tend = tk;
            hit = false;
          }
        }
        break;
      }
    }
    double z, w = wind(nk, knots, t, z);
    Env e;
    double gN, gA, liq;
    if (hh > 0) {
      globals(c, nb, n, y, z, p, e, gN, gA, liq);
      double igh = 1 / (tb.g * hh);
      double rv = RG / MWW, rd = c.Rd(), q = (c.qw() - liq) * MWW,
             drq = e.rh * (1 / q - 1 / (rd / rv + q)),
             drT = -e.rh * LV * MWW / (RG * e.T * e.T);
      double gw = c.fixedT() > 0 ? 0 : (-MWW * drq + LV * MWW / CPD * drT);
      double gs[3] = {gw, -e.rho, -e.rho};
      double B[9] = {0};
      bool ok = true;
      for (int i = 0; i < nb; i++) {
        Cls o, v;
        double *yy = y + 3 * i;
        double g = hg[i];
        rate(pt, c, e, S[i], V[i], yy[0], yy[1], yy[2], g, o);
        hg[i] = g;
        kk[3 * i] = o.kW;
        kk[3 * i + 1] = o.kN;
        kk[3 * i + 2] = o.kA;
        double D[9];
        for (int k = 0; k < 3; k++) {
          double x[3] = {yy[0], yy[1], yy[2]};
          double sc =
              k == 0 ? 1e-6 * yy[0]
                     : fmax(1e-10 * S[i], fmin(1e-6 * fmax(x[k], 1e-3 * S[i]),
                                               1e-3 * g * yy[0] * MWW));
          x[k] += sc;
          double gg = g;
          rate(pt, c, e, S[i], V[i], x[0], x[1], x[2], gg, v);
          double lo = fmin(sc, x[k] - sc);
          x[k] -= sc + lo;
          Cls vm;
          gg = g;
          rate(pt, c, e, S[i], V[i], x[0], x[1], x[2], gg, vm);
          for (int m = 0; m < 3; m++)
            D[3 * m + k] = (v.f[m] - vm.f[m]) / (sc + lo);
        }
        double K[9];
        for (int m = 0; m < 9; m++)
          K[m] = -D[m];
        K[0] += igh;
        K[4] += igh;
        K[8] += igh;
        if (!inv3(K, M + 9 * i))
          ok = false;
        for (int m = 0; m < 3; m++)
          for (int k = 0; k < 3; k++)
            B[3 * m + k] -= n[i] * M[9 * i + 3 * m + k] * kk[3 * i + k] * gs[k];
      }
      B[0] += 1;
      B[4] += 1;
      B[8] += 1;
      double Bi[9];
      if (!inv3(B, Bi))
        ok = false;
      double up[4];
      for (int s = 0; s < 4 && ok; s++) {
        double ps = p;
        for (int j = 0; j < s; j++)
          ps += tb.a[s][j] * up[j];
        for (int i = 0; i < 3 * nb; i++) {
          double v = y[i];
          for (int j = 0; j < s; j++)
            v += tb.a[s][j] * u[3 * nb * j + i];
          yn[i] = v;
        }
        for (int i = 0; i < nb; i++)
          if (!(yn[3 * i] > 0) || !(yn[3 * i + 1] >= -1e-9 * S[i]) ||
              !(yn[3 * i + 2] >= 0)) {
            ok = false;
          }
        if (!ok)
          break;
        for (int i = 0; i < nb; i++)
          if (yn[3 * i + 1] < 0)
            yn[3 * i + 1] = 0;
        double zz, ww = wind(nk, knots, t + tb.al[s] * hh, zz);
        Env es_;
        double a1, a2, a3;
        globals(c, nb, n, yn, zz, ps, es_, a1, a2, a3);
        if (!(a1 >= -1e-7 * c.qn() - 1e-30) ||
            !(a2 >= -1e-7 * c.qa() - 1e-30) || !(es_.rh > 0)) {
          ok = false;
          break;
        }
        double fp = -(1 + c.qw() * MWW) * G0 * ww * es_.rho;
        if (c.fixedT() > 0)
          fp = 0;
        for (int j = 0; j < s; j++)
          fp += tb.c[s][j] * up[j] / hh;
        up[s] = fp / igh;
        double R[3] = {0, 0, 0};
        double *us = u + 3 * nb * s;
        for (int i = 0; i < nb; i++) {
          Cls o;
          double g = hg[i];
          rate(pt, c, es_, S[i], V[i], yn[3 * i], yn[3 * i + 1], yn[3 * i + 2],
               g, o);
          for (int k = 0; k < 3; k++) {
            double f = o.f[k];
            for (int j = 0; j < s; j++)
              f += tb.c[s][j] * u[3 * nb * j + 3 * i + k] / hh;
            bb[3 * i + k] = f;
          }
          for (int m = 0; m < 3; m++)
            for (int k = 0; k < 3; k++)
              R[m] += n[i] * M[9 * i + 3 * m + k] * bb[3 * i + k];
        }
        double x[3];
        for (int m = 0; m < 3; m++)
          x[m] =
              (Bi[3 * m] * R[0] + Bi[3 * m + 1] * R[1] + Bi[3 * m + 2] * R[2]) *
              gs[m];
        for (int i = 0; i < nb; i++)
          for (int m = 0; m < 3; m++) {
            double v = 0;
            for (int k = 0; k < 3; k++)
              v +=
                  M[9 * i + 3 * m + k] * (bb[3 * i + k] + kk[3 * i + k] * x[k]);
            us[3 * i + m] = v;
          }
      }
      double err = 0;
      if (ok) {
        double pn = p, pe = 0;
        for (int j = 0; j < 4; j++) {
          pn += tb.m[j] * up[j];
          pe += tb.e[j] * up[j];
        }
        for (int i = 0; i < nb && ok; i++) {
          for (int k = 0; k < 3; k++) {
            int q_ = 3 * i + k;
            double v = y[q_], er = 0;
            for (int j = 0; j < 4; j++) {
              v += tb.m[j] * u[3 * nb * j + q_];
              er += tb.e[j] * u[3 * nb * j + q_];
            }
            double fl = k == 0 ? 0 : 1e-3 * S[i];
            double sc = rt * (fmax(fabs(v), fabs(y[q_])) + fl);
            double x = fabs(er) / sc;
            if (x > err)
              err = x;
            yn[q_] = v;
          }
          if (!(yn[3 * i] > 0) || !(yn[3 * i + 1] >= -1e-9 * S[i]) ||
              !(yn[3 * i + 2] >= 0))
            ok = false;
          if (yn[3 * i + 1] < 0)
            yn[3 * i + 1] = 0;
        }
        if (!(err < 1e30))
          ok = false;
        if (ok && err <= 1) {
          p = pn;
          t = (hit || knot) ? tend : t + hh;
          for (int i = 0; i < 3 * nb; i++)
            y[i] = yn[i];
          st[5] += 1;
          double zz;
          wind(nk, knots, t, zz);
          Env ee;
          double a1, a2, a3;
          globals(c, nb, n, y, zz, p, ee, a1, a2, a3);
          if (t >= c.treset() && ee.rh > st[3]) {
            st[3] = ee.rh;
            st[4] = t;
            st[9] = zz;
          }
        } else
          hit = knot = false;
      }
      double fac =
          ok ? fmin(4., fmax(.2, .85 * pow(fmax(err, 1e-8), -1. / 3))) : .25;
      if (!ok || err > 1) {
        st[6] += 1;
        h = hh * fmin(fac, .9);
      } else if (!hit || fac < 1 || hh * fac > h)
        h = hh * fac;
      if (ok && err <= 1 && knot)
        h = fmin(h, 1.);
      if (h > c.dtmax())
        h = c.dtmax();
      if (h < 1e-10) {
        st[8] = 2;
        break;
      }
      if (!ok || !hit)
        continue;
    }
    wind(nk, knots, t, z);
    globals(c, nb, n, y, z, p, e, gN, gA, liq);
    double *g = gout + 10 * io;
    g[0] = t;
    g[1] = z;
    g[2] = e.T;
    g[3] = p;
    g[4] = e.rh;
    g[5] = gN;
    g[6] = gA;
    g[7] = liq;
    g[8] = 1 / e.rho;
    g[9] = e.cN * RG * e.T;
    for (int i = 0; i < 3 * nb; i++)
      cout[3 * nb * io + i] = y[i];
    io++;
  }
  st[0] = t;
  st[1] = h;
  st[2] = p;
  st[7] = io;
  if (io >= nout)
    st[8] = 1;
}
} // namespace pm
