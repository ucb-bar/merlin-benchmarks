/* FP32 GEMM checks with exactly representable values and independent integer sums.
 * C starts with a broadcast bias. XNNPACK takes the bias from packed weights.
 */
#include <stddef.h>
#include <stdint.h>
#if XNNPACK
#include "src/xnnpack/gemm.h"
#elif EXO
#include "kernels_RVV_4x4_fp32.h"
#else
extern void vec_sgemm_nn(size_t n, size_t m, size_t k, const float *a, size_t lda, const float *b,
                         size_t ldb, float *c, size_t ldc);
#endif

enum { MAX_M = 11, MAX_N = 137, MAX_K = 25, LDA = 29, LDB = 139, LDC = 141 };
static float a[MAX_M * LDA], b[MAX_K * LDB], c[(MAX_M + 1) * LDC];
#if XNNPACK
static float packed[(MAX_K + 1) * (MAX_N + 128)];
#endif
#if EXO
/* The Exo kernels take column-major C. Compute C^T = B^T A^T + C^T. */
#define EXO_ROW(N)                                                                                 \
    {gemm_RVV_##N##x1_b1_col_fp32, gemm_RVV_##N##x2_b1_col_fp32, gemm_RVV_##N##x3_b1_col_fp32,     \
     gemm_RVV_##N##x4_b1_col_fp32}
static __typeof__(&gemm_RVV_4x4_b1_col_fp32)
    const tile[4][4] = {EXO_ROW(1), EXO_ROW(2), EXO_ROW(3), EXO_ROW(4)};
static float at[MAX_K * MAX_M];
#endif

static int left(size_t i, size_t t) { return (int)((17 * i + 3 * t + i * t + 1) % 13) - 6; }
static int right(size_t t, size_t j) { return (int)((3 * t + 9 * j + 7 * t * j + 5) % 17) - 8; }
static int bias(size_t j) { return (int)(j % 7) + 1; }

static int run(size_t m, size_t n, size_t k) {
    for (size_t i = 0; i < m; ++i)
        for (size_t t = 0; t < k; ++t)
            a[i * LDA + t] = left(i, t);
    for (size_t t = 0; t < k; ++t)
        for (size_t j = 0; j < n; ++j)
            b[t * LDB + j] = right(t, j);
    for (size_t i = 0; i <= MAX_M; ++i)
        for (size_t j = 0; j < LDC; ++j)
            c[i * LDC + j] = (i < m && j < n && !XNNPACK) ? bias(j) : -9999;
#if XNNPACK
    const size_t nr = VLEN / 8; /* VLMAX for e32, m4 */
    float *out = packed;
    for (size_t base = 0; base < n; base += nr) {
        for (size_t j = 0; j < nr; ++j)
            *out++ = base + j < n ? bias(base + j) : 0;
        for (size_t t = 0; t < k; ++t)
            for (size_t j = 0; j < nr; ++j)
                *out++ = base + j < n ? b[t * LDB + base + j] : 0;
    }
    for (size_t base = 0; base < m; base += 7)
        xnn_f32_gemm_ukernel_7x4v__rvv(m - base < 7 ? m - base : 7, n, k * sizeof(float),
                                       a + base * LDA, LDA * sizeof(float), packed, c + base * LDC,
                                       LDC * sizeof(float), nr * sizeof(float), NULL);
#elif EXO
    const float one = 1;
    for (size_t i = 0; i < m; ++i)
        for (size_t t = 0; t < k; ++t)
            at[t * MAX_M + i] = a[i * LDA + t];
    for (size_t i = 0; i < m; i += 4)
        for (size_t j = 0; j < n; j += 4) {
            size_t rows = m - i < 4 ? m - i : 4, cols = n - j < 4 ? n - j : 4;
            tile[cols - 1][rows - 1](NULL, k, &one, b + j, LDB, at + i, MAX_M, &one,
                                     c + i * LDC + j, LDC);
        }
#else
    vec_sgemm_nn(n, m, k, a, LDA, b, LDB, c, LDC);
#endif
#ifdef CORRUPT
    c[(m - 1) * LDC + n - 1] += 1;
#endif
    for (size_t i = 0; i <= MAX_M; ++i)
        for (size_t j = 0; j < LDC; ++j) {
            int want = -9999;
            if (i < m && j < n) {
                want = bias(j);
                for (size_t t = 0; t < k; ++t)
                    want += left(i, t) * right(t, j);
            }
            if (c[i * LDC + j] != (float)want) return 1;
        }
    return 0;
}

int main(void) {
    size_t vlenb;
    asm volatile("csrr %0, vlenb" : "=r"(vlenb));
    if (vlenb * 8 != VLEN || VLEN > 1024) return 2;
    if (run(8, 64, 16)) return 11;
    if (run(11, 137, 25)) return 12;
    if (run(3, 5, 3)) return 13;
    if (run(1, 1, 1)) return 14;
    if (run(7, 65, 8)) return 15;
    return 0;
}
