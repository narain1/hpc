#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include "../common.h"

// Naive causal multi-head attention (llm.c / GPT-2 qkv layout).
// inp: (B, T, 3C), preatt/att: (B, NH, T, T), out: (B, T, C).
void attention_forward_cpu(float *out, float *preatt, float *att,
                           const float *inp, int B, int T, int C, int NH) {
    int C3 = C * 3;
    int hs = C / NH;
    float scale = 1.0f / sqrtf((float)hs);

    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < NH; h++) {
                const float *query_t = inp + b * T * C3 + t * C3 + h * hs;
                float *preatt_bth = preatt + b * NH * T * T + h * T * T + t * T;
                float *att_bth = att + b * NH * T * T + h * T * T + t * T;

                // Pass 1: query-key dot products and max for numerical stability
                float maxval = -INFINITY;
                for (int t2 = 0; t2 <= t; t2++) {
                    const float *key_t2 = inp + b * T * C3 + t2 * C3 + C + h * hs;
                    float val = 0.0f;
                    for (int i = 0; i < hs; i++) {
                        val += query_t[i] * key_t2[i];
                    }
                    val *= scale;
                    if (val > maxval) maxval = val;
                    preatt_bth[t2] = val;
                }

                // Pass 2: exp and sum
                float expsum = 0.0f;
                for (int t2 = 0; t2 <= t; t2++) {
                    float expv = expf(preatt_bth[t2] - maxval);
                    expsum += expv;
                    att_bth[t2] = expv;
                }
                float inv_expsum = 1.0f / expsum;

                // Pass 3: normalize and zero upper triangle (causal mask)
                for (int t2 = 0; t2 <= t; t2++) {
                    att_bth[t2] *= inv_expsum;
                }
                for (int t2 = t + 1; t2 < T; t2++) {
                    preatt_bth[t2] = -INFINITY;
                    att_bth[t2] = 0.0f;
                }

                // Pass 4: weighted sum of values
                float *out_bth = out + b * T * C + t * C + h * hs;
                for (int i = 0; i < hs; i++) {
                    out_bth[i] = 0.0f;
                }
                for (int t2 = 0; t2 <= t; t2++) {
                    const float *value_t2 = inp + b * T * C3 + t2 * C3 + 2 * C + h * hs;
                    float a = att_bth[t2];
                    for (int i = 0; i < hs; i++) {
                        out_bth[i] += a * value_t2[i];
                    }
                }
            }
        }
    }
}

// Flash-style causal attention: online softmax over key/value blocks of 32
// without materializing the T x T attention matrix.
void attention_forward_flash(float *out, const float *inp,
                             int B, int T, int C, int NH) {
    const int BLOCK = 32;
    int C3 = C * 3;
    int hs = C / NH;
    float scale = 1.0f / sqrtf((float)hs);

    #pragma omp parallel for collapse(3) schedule(dynamic)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < NH; h++) {
                const float *query_t = inp + b * T * C3 + t * C3 + h * hs;
                float *out_bth = out + b * T * C + t * C + h * hs;

                float m = -INFINITY;
                float l = 0.0f;
                float acc[hs];
                for (int i = 0; i < hs; i++) {
                    acc[i] = 0.0f;
                }

                for (int t2_start = 0; t2_start <= t; t2_start += BLOCK) {
                    int t2_end = t2_start + BLOCK;
                    if (t2_end > t + 1) t2_end = t + 1;
                    int blen = t2_end - t2_start;

                    float scores[32];
                    float block_max = -INFINITY;
                    for (int k = 0; k < blen; k++) {
                        int t2 = t2_start + k;
                        const float *key_t2 = inp + b * T * C3 + t2 * C3 + C + h * hs;
                        float val = 0.0f;
                        for (int i = 0; i < hs; i++) {
                            val += query_t[i] * key_t2[i];
                        }
                        val *= scale;
                        scores[k] = val;
                        if (val > block_max) block_max = val;
                    }

                    float m_new = (block_max > m) ? block_max : m;
                    float alpha = expf(m - m_new);
                    l *= alpha;
                    for (int i = 0; i < hs; i++) {
                        acc[i] *= alpha;
                    }

                    for (int k = 0; k < blen; k++) {
                        int t2 = t2_start + k;
                        float p = expf(scores[k] - m_new);
                        l += p;
                        const float *value_t2 = inp + b * T * C3 + t2 * C3 + 2 * C + h * hs;
                        for (int i = 0; i < hs; i++) {
                            acc[i] += p * value_t2[i];
                        }
                    }
                    m = m_new;
                }

                float inv_l = 1.0f / l;
                for (int i = 0; i < hs; i++) {
                    out_bth[i] = acc[i] * inv_l;
                }
            }
        }
    }
}

int main(void) {
    int B = 2, T = 128, C = 256, NH = 4;
    long n_inp = (long)B * T * 3 * C;
    long n_out = (long)B * T * C;
    long n_att = (long)B * NH * T * T;

    float *inp = (float *)malloc((size_t)n_inp * sizeof(float));
    float *out_ref = (float *)malloc((size_t)n_out * sizeof(float));
    float *out_flash = (float *)malloc((size_t)n_out * sizeof(float));
    float *preatt = (float *)malloc((size_t)n_att * sizeof(float));
    float *att = (float *)malloc((size_t)n_att * sizeof(float));

    srand(42);
    for (long i = 0; i < n_inp; i++) {
        inp[i] = 2.0f * ((float)rand() / (float)RAND_MAX) - 1.0f;
    }

    double t0 = now_ms();
    attention_forward_cpu(out_ref, preatt, att, inp, B, T, C, NH);
    double t_ref = now_ms() - t0;

    double t1 = now_ms();
    attention_forward_flash(out_flash, inp, B, T, C, NH);
    double t_flash = now_ms() - t1;

    float diff = max_abs_diff(out_flash, out_ref, n_out);
    int ok = (diff < 1e-4f);

    // Check each attention row sums to 1 and is zero above the diagonal
    for (int b = 0; b < B && ok; b++) {
        for (int h = 0; h < NH && ok; h++) {
            for (int t = 0; t < T && ok; t++) {
                const float *row = att + b * NH * T * T + h * T * T + t * T;
                float sum = 0.0f;
                for (int t2 = 0; t2 <= t; t2++) {
                    sum += row[t2];
                }
                if (fabsf(sum - 1.0f) >= 1e-5f) ok = 0;
                for (int t2 = t + 1; t2 < T; t2++) {
                    if (row[t2] != 0.0f) ok = 0;
                }
            }
        }
    }

    printf("attention: ref=%.2f ms, flash=%.2f ms, max_diff=%.2e\n",
           t_ref, t_flash, diff);

    free(inp);
    free(out_ref);
    free(out_flash);
    free(preatt);
    free(att);
    return report("attention", ok);
}
