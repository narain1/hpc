#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common.h"

#define NX 80
#define NY 80
#define MAX_ITERS 50000
#define TOL 5e-7

#define IDX(i, j) ((i) * NY + (j))

// Fixed Dirichlet boundary conditions: top & left = 100, bottom & right = 0
static void apply_boundary_conditions(double *T)
{
    for (int i = 0; i < NX; i++) {
        T[IDX(i, 0)] = 100.0;
        T[IDX(i, NY - 1)] = 0.0;
    }
    for (int j = 0; j < NY; j++) {
        T[IDX(0, j)] = 100.0;
        T[IDX(NX - 1, j)] = 0.0;
    }
}

static void init_grid(double *T)
{
    memset(T, 0, (size_t)NX * NY * sizeof(double));
    apply_boundary_conditions(T);
}

// (a) Jacobi iteration with OpenMP
static int solve_jacobi_omp(double *T)
{
    double *T_new = (double *)malloc((size_t)NX * NY * sizeof(double));
    if (!T_new)
        return -1;
    memcpy(T_new, T, (size_t)NX * NY * sizeof(double));

    double *cur = T;
    double *nxt = T_new;
    int iter = 0;

    for (iter = 1; iter <= MAX_ITERS; iter++) {
        double max_res = 0.0;
#pragma omp parallel for collapse(2) reduction(max : max_res) schedule(static)
        for (int i = 1; i < NX - 1; i++) {
            for (int j = 1; j < NY - 1; j++) {
                double val = 0.25 * (cur[IDX(i + 1, j)] + cur[IDX(i - 1, j)] +
                                     cur[IDX(i, j + 1)] + cur[IDX(i, j - 1)]);
                double r = fabs(val - cur[IDX(i, j)]);
                if (r > max_res)
                    max_res = r;
                nxt[IDX(i, j)] = val;
            }
        }

        double *tmp = cur;
        cur = nxt;
        nxt = tmp;

        if (max_res < TOL)
            break;
    }

    if (cur != T)
        memcpy(T, cur, (size_t)NX * NY * sizeof(double));

    free(T_new);
    return iter;
}

// (b) Serial Gauss-Seidel in-place
static int solve_gauss_seidel_serial(double *T)
{
    int iter = 0;
    for (iter = 1; iter <= MAX_ITERS; iter++) {
        double max_res = 0.0;
        for (int i = 1; i < NX - 1; i++) {
            for (int j = 1; j < NY - 1; j++) {
                double old = T[IDX(i, j)];
                double val = 0.25 * (T[IDX(i + 1, j)] + T[IDX(i - 1, j)] +
                                     T[IDX(i, j + 1)] + T[IDX(i, j - 1)]);
                double r = fabs(val - old);
                if (r > max_res)
                    max_res = r;
                T[IDX(i, j)] = val;
            }
        }
        if (max_res < TOL)
            break;
    }
    return iter;
}

// (c) Red-Black Gauss-Seidel with OpenMP
static int solve_red_black_gs_omp(double *T)
{
    int iter = 0;
    for (iter = 1; iter <= MAX_ITERS; iter++) {
        double max_res = 0.0;

        // Red points: (i + j) % 2 == 0
#pragma omp parallel for reduction(max : max_res) schedule(static)
        for (int i = 1; i < NX - 1; i++) {
            int j_start = 1 + ((i + 1) & 1);
            for (int j = j_start; j < NY - 1; j += 2) {
                double old = T[IDX(i, j)];
                double val = 0.25 * (T[IDX(i + 1, j)] + T[IDX(i - 1, j)] +
                                     T[IDX(i, j + 1)] + T[IDX(i, j - 1)]);
                double r = fabs(val - old);
                if (r > max_res)
                    max_res = r;
                T[IDX(i, j)] = val;
            }
        }

        // Black points: (i + j) % 2 == 1
#pragma omp parallel for reduction(max : max_res) schedule(static)
        for (int i = 1; i < NX - 1; i++) {
            int j_start = 1 + (i & 1);
            for (int j = j_start; j < NY - 1; j += 2) {
                double old = T[IDX(i, j)];
                double val = 0.25 * (T[IDX(i + 1, j)] + T[IDX(i - 1, j)] +
                                     T[IDX(i, j + 1)] + T[IDX(i, j - 1)]);
                double r = fabs(val - old);
                if (r > max_res)
                    max_res = r;
                T[IDX(i, j)] = val;
            }
        }

        if (max_res < TOL)
            break;
    }
    return iter;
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

int main(int argc, char **argv)
{
    const size_t n = (size_t)NX * NY;
    double *T_jac = (double *)malloc(n * sizeof(double));
    double *T_gs = (double *)malloc(n * sizeof(double));
    double *T_rb = (double *)malloc(n * sizeof(double));
    if (!T_jac || !T_gs || !T_rb) {
        fprintf(stderr, "Error: Memory allocation failed.\n");
        free(T_jac);
        free(T_gs);
        free(T_rb);
        return 1;
    }

    init_grid(T_jac);
    init_grid(T_gs);
    init_grid(T_rb);

    double t0 = now_ms();
    int it_jac = solve_jacobi_omp(T_jac);
    double t1 = now_ms();

    double t2 = now_ms();
    int it_gs = solve_gauss_seidel_serial(T_gs);
    double t3 = now_ms();

    double t4 = now_ms();
    int it_rb = solve_red_black_gs_omp(T_rb);
    double t5 = now_ms();

    double diff_rb = max_abs_diff_d(T_rb, T_gs, n);
    double diff_jac = max_abs_diff_d(T_jac, T_gs, n);

    printf("gauss_seidel: serial_gs=%.2f ms (%d iters) rb_gs_omp=%.2f ms (%d iters, diff=%.2e) jacobi_omp=%.2f ms (%d iters, diff=%.2e)\n",
           t3 - t2, it_gs, t5 - t4, it_rb, diff_rb, t1 - t0, it_jac, diff_jac);

    if (argc > 1) {
        FILE *fout = fopen(argv[1], "w");
        if (fout) {
            for (int i = 0; i < NX; i++) {
                for (int j = 0; j < NY; j++)
                    fprintf(fout, "%.6f ", T_rb[IDX(i, j)]);
                fprintf(fout, "\n");
            }
            fclose(fout);
        } else {
            fprintf(stderr, "Warning: could not open '%s' for writing.\n", argv[1]);
        }
    }

    int ok = (it_jac > 0 && it_gs > 0 && it_rb > 0 &&
              diff_rb < 1e-4 && diff_jac < 1e-3 &&
              it_gs < it_jac && it_rb < it_jac);

    free(T_jac);
    free(T_gs);
    free(T_rb);

    return report("gauss_seidel", ok);
}
