#include "../common.h"

#include <omp.h>
#include <stdlib.h>

static inline double sinsum(double x, int terms) {
    double term = x;
    double sum = term;
    double x2 = x * x;
    for (int i = 1; i < terms; i++) {
        term *= -x2 / ((2 * i) * (2 * i + 1));
        sum += term;
    }
    return sum;
}

int main(int argc, char *argv[]) {
    int steps = (argc > 1) ? atoi(argv[1]) : 1000000;
    int terms = (argc > 2) ? atoi(argv[2]) : 20;
    if (argc > 3) {
        omp_set_num_threads(atoi(argv[3]));
    }

    const double pi = 3.14159265358979323846;
    double step_size = pi / (steps - 1);

    int ok = 1;
    // Compare Taylor series sinsum(x) against libm sin(x) at several points.
    const double pts[] = {0.0, 0.5, 1.0, pi * 0.5, 2.5, pi};
    for (size_t i = 0; i < sizeof(pts) / sizeof(pts[0]); i++) {
        if (fabs(sinsum(pts[i], terms) - sin(pts[i])) > 1e-9) ok = 0;
    }

    // Scalar reference.
    double t0 = now_ms();
    double ref_sum = 0.0;
    for (int i = 0; i < steps; i++) {
        double x = i * step_size;
        ref_sum += sinsum(x, terms);
    }
    ref_sum -= 0.5 * (sinsum(0.0, terms) + sinsum(pi, terms));
    ref_sum *= step_size;
    double t_ref = now_ms() - t0;

    // OpenMP parallel reduction.
    double t1 = now_ms();
    double omp_sum = 0.0;
    #pragma omp parallel for reduction(+:omp_sum)
    for (int i = 0; i < steps; i++) {
        double x = i * step_size;
        omp_sum += sinsum(x, terms);
    }
    omp_sum -= 0.5 * (sinsum(0.0, terms) + sinsum(pi, terms));
    omp_sum *= step_size;
    double t_omp = now_ms() - t1;

    if (fabs(ref_sum - 2.0) > 1e-6 || fabs(omp_sum - 2.0) > 1e-6) ok = 0;

    printf("sinsum (steps=%d, terms=%d): ref %.10f (%.3f ms), omp %.10f (%.3f ms)\n",
           steps, terms, ref_sum, t_ref, omp_sum, t_omp);
    return report("sinsum", ok);
}
