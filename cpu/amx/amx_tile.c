#define _GNU_SOURCE
#include "../common.h"

#include <cpuid.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef ARCH_REQ_XCOMP_PERM
#define ARCH_REQ_XCOMP_PERM 0x1023
#endif
#ifndef XFEATURE_XTILEDATA
#define XFEATURE_XTILEDATA 18
#endif

#define M_DIM 64
#define N_DIM 64
#define K_DIM 256
#define TILE_M 16
#define TILE_N 16
#define TILE_K 64

// 64-byte AMX tile configuration layout (palette 1).
typedef struct __attribute__((packed, aligned(64))) {
    uint8_t  palette_id;
    uint8_t  start_row;
    uint8_t  reserved[14];
    uint16_t colsb[16];
    uint8_t  rows[16];
} tilecfg_t;

_Static_assert(sizeof(tilecfg_t) == 64, "tilecfg_t must be 64 bytes");

// Check CPUID leaf 7, subleaf 0: EDX bit 24 (AMX-TILE) and bit 25 (AMX-INT8).
static int cpu_has_amx_int8(void) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx))
        return 0;
    return ((edx >> 24) & 1u) && ((edx >> 25) & 1u);
}

// Request Linux kernel permission to use AMX tile state.
static int enable_amx_state(void) {
    return syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) == 0;
}

// Pack B[K][N] into VNNI layout: B_packed[k/4][n*4 + k%4] = B[k][n].
static void pack_b_vnni(const int8_t *B, int8_t *B_packed, int K, int N) {
    for (int k = 0; k < K; k++) {
        for (int n = 0; n < N; n++) {
            B_packed[(k / 4) * (N * 4) + n * 4 + (k % 4)] = B[k * N + n];
        }
    }
}

// Scalar int32 reference GEMM: C = A * B.
static void scalar_mm(const int8_t *A, const int8_t *B, int32_t *C, int M, int N, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            int32_t acc = 0;
            for (int k = 0; k < K; k++) {
                acc += (int32_t)A[i * K + k] * (int32_t)B[k * N + j];
            }
            C[i * N + j] = acc;
        }
    }
}

// AMX INT8 tile GEMM: C[M][N] = A[M][K] * B_packed[K/4][N*4].
__attribute__((target("amx-tile,amx-int8")))
static void amx_tile_mm(const int8_t *A, const int8_t *B_packed, int32_t *C,
                        int M, int N, int K) {
    tilecfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.palette_id = 1;
    // tmm0: C accumulator (16 rows x 64 bytes = 16x16 int32)
    cfg.rows[0] = TILE_M;
    cfg.colsb[0] = TILE_N * sizeof(int32_t);
    // tmm1: A tile (16 rows x 64 bytes = 16x64 int8)
    cfg.rows[1] = TILE_M;
    cfg.colsb[1] = TILE_K;
    // tmm2: B tile in VNNI layout (16 rows x 64 bytes)
    cfg.rows[2] = TILE_K / 4;
    cfg.colsb[2] = TILE_N * 4;

    _tile_loadconfig(&cfg);

    for (int i = 0; i < M; i += TILE_M) {
        for (int j = 0; j < N; j += TILE_N) {
            _tile_zero(0);
            for (int k = 0; k < K; k += TILE_K) {
                _tile_loadd(1, A + i * K + k, K);
                _tile_loadd(2, B_packed + (k / 4) * (N * 4) + j * 4, N * 4);
                _tile_dpbssd(0, 1, 2);
            }
            _tile_stored(0, C + i * N + j, N * (int)sizeof(int32_t));
        }
    }

    _tile_release();
}

int main(void) {
    if (!cpu_has_amx_int8()) {
        printf("SKIP amx_tile: CPU does not support AMX-TILE/AMX-INT8\n");
        return 77;
    }
    if (!enable_amx_state()) {
        printf("SKIP amx_tile: kernel denied XFEATURE_XTILEDATA permission\n");
        return 77;
    }

    int8_t  *A        = (int8_t *)aligned_alloc(64, (size_t)M_DIM * K_DIM);
    int8_t  *B        = (int8_t *)aligned_alloc(64, (size_t)K_DIM * N_DIM);
    int8_t  *B_packed = (int8_t *)aligned_alloc(64, (size_t)K_DIM * N_DIM);
    int32_t *C_ref    = (int32_t *)aligned_alloc(64, (size_t)M_DIM * N_DIM * sizeof(int32_t));
    int32_t *C_amx    = (int32_t *)aligned_alloc(64, (size_t)M_DIM * N_DIM * sizeof(int32_t));
    if (!A || !B || !B_packed || !C_ref || !C_amx) {
        free(A); free(B); free(B_packed); free(C_ref); free(C_amx);
        return report("amx_tile", 0);
    }

    srand(42);
    for (int i = 0; i < M_DIM * K_DIM; i++) A[i] = (int8_t)((rand() % 17) - 8);
    for (int i = 0; i < K_DIM * N_DIM; i++) B[i] = (int8_t)((rand() % 17) - 8);
    pack_b_vnni(B, B_packed, K_DIM, N_DIM);

    double t0 = now_ms();
    scalar_mm(A, B, C_ref, M_DIM, N_DIM, K_DIM);
    double t_ref = now_ms() - t0;

    double t1 = now_ms();
    amx_tile_mm(A, B_packed, C_amx, M_DIM, N_DIM, K_DIM);
    double t_amx = now_ms() - t1;

    int ok = (memcmp(C_ref, C_amx, (size_t)M_DIM * N_DIM * sizeof(int32_t)) == 0);
    printf("amx_tile (%dx%dx%d): ref=%.3f ms, amx=%.3f ms\n",
           M_DIM, N_DIM, K_DIM, t_ref, t_amx);

    free(A);
    free(B);
    free(B_packed);
    free(C_ref);
    free(C_amx);
    return report("amx_tile", ok);
}
