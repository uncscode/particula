#include <cmath>
#include <random>

#include <algorithm>
#include <cstdint>
using namespace std;

// Invert the integrated hazard over one constant-speed flight. "budget" is
// the exponential draw divided by the suppressed hazard (seconds).
static double flight(double budget, double speed, double distance, double depth,
                     double factor) {
  if (distance >= depth)
    return budget / factor;
  const double initial = 1 + (factor - 1) * distance / depth;
  const double slope = (factor - 1) * speed / depth;
  const double remaining = (depth - distance) / speed;
  const double area = remaining * (initial + factor) / 2;
  if (budget >= area)
    return remaining + (budget - area) / factor;
  return 2 * budget / (initial + sqrt(initial * initial + 2 * slope * budget));
}

// Exact exponential waiting times, unit background-drop jumps. Integrate
// release slab analytically.
extern "C" int jump(int reps, uint64_t seed, double Q, double m0, double mb,
                    double H, int length, double *speed, double *hazard,
                    double *states, double *exportG, double factor,
                    double change, double depth) {
  mt19937_64 rng(seed);
  exponential_distribution<double> wait(1.);
  double n = Q / m0, low = H - 100, high = H + 100;
  for (int rep = 0; rep < reps; rep++) {
    rng.seed(seed + 100000ULL * rep);
    double distance = 0;
    double z = 0, t = 0, loss = 0, uptake = 0;
    int k = 0, snap = 0, minute = 0;
    while (t < 4200 && z < high) {
      if (k >= length || !(hazard[k] > 0))
        return -1;
      double dt = wait(rng) / hazard[k];
      if (t >= change)
        dt = flight(dt, speed[k], distance, depth, factor);
      else if (t + dt > change)
        dt = change - t + flight(dt - (change - t), speed[k], 0, depth, factor);
      double stop = min(4200., t + dt), w = speed[k], m = m0 + k * mb;
      while (snap < 5 && snap * 150 <= stop) {
        double h = z + (150 * snap - t) * w;
        if (h >= low)
          return -2;
        states[3 * snap] += n * m / reps;
        states[3 * snap + 1] += n / reps;
        states[3 * snap + 2] += h / reps;
        snap++;
      }
      auto delivered = [&](double time) {
        return n * m * max(0., min(high, z + w * (time - t)) - max(low, z));
      };
      while (minute < 60 && 660 + 60 * minute <= stop) {
        exportG[minute] += (loss + delivered(660 + 60 * minute)) / reps;
        minute++;
      }
      loss += delivered(stop);
      distance += w * max(0., stop - max(t, change));
      z += w * (stop - t);
      t = stop;
      if (t < 4200 && z < high) {
        uptake += mb * n * min(200., high - z);
        k++;
      }
    }
    if (abs(loss + n * (m0 + k * mb) * clamp(high - z, 0., 200.) - uptake -
            200 * Q) > 1e-8 * 200 * Q)
      return -4;
    while (minute < 60)
      exportG[minute++] += loss / reps;
  }
  return 0;
}
