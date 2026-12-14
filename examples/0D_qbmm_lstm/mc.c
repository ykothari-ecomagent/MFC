/* Monte Carlo truth for case.py: independent bubbles obeying R R'' + 1.5 R'^2 = R^-3 - p, p constant.

   mc <ratio> <bubbles> <dt> <tend> <frac> <seed> <out>
   Each bubble starts from R ~ N(1, 0.01), R' ~ N(0, 0.05) and is integrated by RK4 with its own step,
   h = frac * min(R / |R'|, sqrt(R / |R''|)), clipped to land on every output time k * dt. Writes the moments
   E[R], E[R'], E[R^2], E[R R'], E[R'^2] at each output time as (steps + 1) x 5 doubles. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t s;
static double uniform(void) { /* splitmix64 */
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return ((z ^ (z >> 31)) >> 11) * 0x1.0p-53;
}
static double normal(void) { return sqrt(-2.0 * log(1.0 - uniform())) * cos(2.0 * M_PI * uniform()); }

static double p;
static double acc(double r, double v) { return (pow(r, -3.0) - p - 1.5 * v * v) / r; }

int main(int argc, char **argv) {
    if (argc != 8) { fprintf(stderr, "usage: mc ratio bubbles dt tend frac seed out\n"); return 2; }
    double ratio = atof(argv[1]), dt = atof(argv[3]), tend = atof(argv[4]), frac = atof(argv[5]);
    long nb = atol(argv[2]), steps = lround(tend / dt);
    s = strtoull(argv[6], NULL, 10);
    p = 1.0 / ratio;
    double *sum = calloc((size_t)(steps + 1) * 5, sizeof(double));
    double rmin = 1e300;
    for (long b = 0; b < nb; ++b) {
        double r = 1.0 + 0.1 * normal(), v = sqrt(0.05) * normal();
        for (long k = 0;; ++k) {
            double *m = sum + 5 * k;
            m[0] += r; m[1] += v; m[2] += r * r; m[3] += r * v; m[4] += v * v;
            if (k == steps) break;
            double left = dt;
            while (left > 0.0) {
                double a = acc(r, v), h = frac * fmin(r / fmax(fabs(v), 1e-300), sqrt(r / fmax(fabs(a), 1e-300)));
                h = fmin(h, left);
                if (left - h < 1e-12 * dt) h = left;
                double k1r = v, k1v = a;
                double k2r = v + 0.5 * h * k1v, k2v = acc(r + 0.5 * h * k1r, v + 0.5 * h * k1v);
                double k3r = v + 0.5 * h * k2v, k3v = acc(r + 0.5 * h * k2r, v + 0.5 * h * k2v);
                double k4r = v + h * k3v, k4v = acc(r + h * k3r, v + h * k3v);
                r += h / 6.0 * (k1r + 2 * k2r + 2 * k3r + k4r);
                v += h / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v);
                left -= h;
                if (r < rmin) rmin = r;
            }
        }
    }
    for (long i = 0; i < (steps + 1) * 5; ++i) sum[i] /= (double)nb;
    FILE *f = fopen(argv[7], "wb");
    fwrite(sum, sizeof(double), (size_t)(steps + 1) * 5, f);
    fclose(f);
    fprintf(stderr, "ratio %g: smallest R reached %.4g, finite %d\n", ratio, rmin, isfinite(sum[(steps + 1) * 5 - 1]));
    return 0;
}
