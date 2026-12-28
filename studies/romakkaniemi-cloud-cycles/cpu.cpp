#include "drive.h"
#include <vector>
extern "C" void run_cpu(int nc, int nb, int nk, int nout, const double *cfg,
                        const double *knots, double *n, double *S, double *V,
                        double *y, double *x, double *st, double *hg,
                        const double *tout, double *g, double *c, double *prog,
                        int threads) {
  pm::Tab tb;
  pm::tableau(tb);
  static pm::Pure pt;
  pm::pure_table(pt);
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int k = 0; k < nc; k++) {
    std::vector<double> w(NWORK * nb), w2((NCW + 3) * nb);
    for (int i = 0; i < nb; i++)
      w[27 * nb + i] = hg[k * nb + i];
    pm::drive(cfg + k * NCFG, nk, knots + 2 * nk * k, nb, n + k * nb,
              S + k * nb, V + k * nb, y + 3 * nb * k, x + NX * k, w.data(),
              w2.data(), st + k * NSTAT, nout, tout + k * nout,
              g + 14 * nout * k, c + (size_t)6 * nb * nout * k, 1 << 30, tb, pt,
              prog + 4 * k);
  }
}
extern "C" void kernels(int m, double T, double p, double rho, double eps,
                        const double *r, const double *d, double *out) {
  double nu = 1.8325e-5 * (416.16 / (T + 120)) * pow(T / 296.16, 1.5) / rho;
  std::vector<pm::Pt> P(m);
  for (int i = 0; i < m; i++)
    pm::part(T, p, rho, d[i] * 4. / 3 * pm::PI * r[i] * r[i] * r[i], r[i],
             P[i]);
  for (int i = 0; i < m; i++)
    for (int j = 0; j < m; j++) {
      int a = r[i] <= r[j] ? i : j, b = a == i ? j : i;
      double q[5];
      double K = pm::kern(P[a], P[b], nu, eps, q);
      double *o = out + 6 * (i * m + j);
      for (int k = 0; k < 5; k++)
        o[k] = q[k];
      o[5] = K;
    }
}
