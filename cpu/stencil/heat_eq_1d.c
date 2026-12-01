#include <assert.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common.h"

#if defined(_WIN32) || defined(_WIN64)
#include <malloc.h>

double *allocate_aligned_memory(size_t size, size_t alignment)
{
    return (double *)_aligned_malloc(size * sizeof(double), alignment);
}

void free_aligned_memory(void *ptr)
{
    _aligned_free(ptr);
}
#else
double *allocate_aligned_memory(size_t size, size_t alignment)
{
    double *ptr;
    if (posix_memalign((void **)&ptr, alignment, size * sizeof(double)) != 0)
        return NULL;
    return ptr;
}

void free_aligned_memory(void *ptr)
{
    free(ptr);
}
#endif

// Structure to hold simulation parameters
typedef struct {
    double alpha;      // Thermal diffusivity
    double dt;         // Time step size
    double dx;         // Spatial step size
    size_t n;          // Number of spatial points
    size_t time_steps; // Total number of time steps
} HeatEquationParams;

// Serial reference solver for the 1D explicit heat equation
int solve_heat_equation_serial(double *u, const HeatEquationParams *params)
{
    if (u == NULL || params == NULL || params->n <= 2) {
        fprintf(stderr, "Error: Invalid input parameters.\n");
        return -1;
    }

    const double coeff = params->alpha * params->dt / (params->dx * params->dx);
    const size_t n = params->n;
    const size_t time_steps = params->time_steps;

    if (coeff > 0.5) {
        fprintf(stderr, "Error: Stability condition violated (coeff = %f > 0.5).\n", coeff);
        return -1;
    }

    double *buf = allocate_aligned_memory(n, 64);
    if (buf == NULL) {
        fprintf(stderr, "Error: Memory allocation failed for buf.\n");
        return -1;
    }

    double *cur = u;
    double *nxt = buf;
    memcpy(nxt, cur, n * sizeof(double));

    for (size_t t = 0; t < time_steps; t++) {
        for (size_t i = 1; i < n - 1; i++)
            nxt[i] = cur[i] + coeff * (cur[i + 1] - 2.0 * cur[i] + cur[i - 1]);

        nxt[0] = 0.0;
        nxt[n - 1] = 0.0;

        double *tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    if (cur != u)
        memcpy(u, cur, n * sizeof(double));

    free_aligned_memory(buf);
    return 0;
}

// OpenMP solver for the 1D explicit heat equation
int solve_heat_equation(double *u, const HeatEquationParams *params)
{
    if (u == NULL || params == NULL || params->n <= 2) {
        fprintf(stderr, "Error: Invalid input parameters.\n");
        return -1;
    }

    const double coeff = params->alpha * params->dt / (params->dx * params->dx);
    const size_t n = params->n;
    const size_t time_steps = params->time_steps;

    if (coeff > 0.5) {
        fprintf(stderr, "Error: Stability condition violated (coeff = %f > 0.5).\n", coeff);
        return -1;
    }

    double *buf = allocate_aligned_memory(n, 64);
    if (buf == NULL) {
        fprintf(stderr, "Error: Memory allocation failed for buf.\n");
        return -1;
    }

    double *cur = u;
    double *nxt = buf;
    memcpy(nxt, cur, n * sizeof(double));

    for (size_t t = 0; t < time_steps; t++) {
#pragma omp parallel for schedule(static)
        for (size_t i = 1; i < n - 1; i++)
            nxt[i] = cur[i] + coeff * (cur[i + 1] - 2.0 * cur[i] + cur[i - 1]);

        nxt[0] = 0.0;
        nxt[n - 1] = 0.0;

        double *tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    // Ensure caller's buffer u holds the final state, and free our scratch buffer
    if (cur != u)
        memcpy(u, cur, n * sizeof(double));

    free_aligned_memory(buf);
    return 0;
}

static double total_heat(const double *u, size_t n, double dx)
{
    double sum = 0.0;
    for (size_t i = 0; i < n; i++)
        sum += u[i];
    return sum * dx;
}

static double max_abs_diff_d(const double *a, const double *b, size_t n)
{
    double m = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs(a[i] - b[i]);
        if (d > m || d != d)
            m = d;
    }
    return m;
}

int main(void)
{
    HeatEquationParams params = {
        .alpha = 1.0,
        .dt = 0.004,      // coeff = 0.4 <= 0.5
        .dx = 0.1,
        .n = 10000,
        .time_steps = 100
    };

    double *u_ref = allocate_aligned_memory(params.n, 64);
    double *u_omp = allocate_aligned_memory(params.n, 64);
    if (u_ref == NULL || u_omp == NULL) {
        fprintf(stderr, "Error: Memory allocation failed.\n");
        free_aligned_memory(u_ref);
        free_aligned_memory(u_omp);
        return 1;
    }

    memset(u_ref, 0, params.n * sizeof(double));
    u_ref[params.n / 2] = 100.0;
    memcpy(u_omp, u_ref, params.n * sizeof(double));

    double heat_init = total_heat(u_ref, params.n, params.dx);

    double t0 = now_ms();
    int rc_ref = solve_heat_equation_serial(u_ref, &params);
    double t1 = now_ms();

    double t2 = now_ms();
    int rc_omp = solve_heat_equation(u_omp, &params);
    double t3 = now_ms();

    double diff = max_abs_diff_d(u_ref, u_omp, params.n);
    double heat_final = total_heat(u_omp, params.n, params.dx);
    double heat_rel_err = fabs(heat_final - heat_init) / fabs(heat_init);

    printf("heat_eq_1d: serial=%.3f ms omp=%.3f ms max_diff=%.3e heat_rel_err=%.3e\n",
           t1 - t0, t3 - t2, diff, heat_rel_err);

    int ok = (rc_ref == 0 && rc_omp == 0 && diff < 1e-12 && heat_rel_err < 1e-9);

    free_aligned_memory(u_ref);
    free_aligned_memory(u_omp);

    return report("heat_eq_1d", ok);
}
