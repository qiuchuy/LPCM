// File: test_19_gemm.c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "npu_runtime.h"
#include "coprocessor_runtime.h"

// 前置流程：合成图像 -> resize到32x32 -> 中心裁剪32x32 -> 归一化 -> 展平成K=3*32*32
static void generate_synthetic_image_hw3(int h, int w, float* img_hw3) {
    // NPU加速合成图像生成
    npu_synthetic_image(img_hw3, h, w);
    coprocessor_sync();
}

static void resize_nearest_hw3(const float* src_hw3, int sh, int sw,
                       float* dst_hw3, int dh, int dw) {
    for (int y = 0; y < dh; y++) {
        int sy = (int)((float)y * sh / dh); if (sy >= sh) sy = sh - 1;
        for (int x = 0; x < dw; x++) {
            int sx = (int)((float)x * sw / dw); if (sx >= sw) sx = sw - 1;
            const float* s = &src_hw3[(sy * sw + sx) * 3];
            float* d = &dst_hw3[(y * dw + x) * 3];
            d[0] = s[0]; d[1] = s[1]; d[2] = s[2];
        }
    }
}

static void center_crop_hw3(const float* src_hw3, int sh, int sw,
                   float* dst_hw3, int ch, int cw) {
    int y0 = (sh - ch) / 2; if (y0 < 0) y0 = 0;
    int x0 = (sw - cw) / 2; if (x0 < 0) x0 = 0;
    for (int y = 0; y < ch; y++) {
        int sy = y0 + y; if (sy >= sh) break;
        for (int x = 0; x < cw; x++) {
            int sx = x0 + x; if (sx >= sw) break;
            const float* s = &src_hw3[(sy * sw + sx) * 3];
            float* d = &dst_hw3[(y * cw + x) * 3];
            d[0] = s[0]; d[1] = s[1]; d[2] = s[2];
        }
    }
}

static void normalize_hw3_0_1_inplace(float* img_hw3, int h, int w) {
    float inv = 1.0f / 255.0f;
    for (int i = 0; i < h * w * 3; i++) img_hw3[i] *= inv;
}

static void flatten_hw3_to_vec(const float* img_hw3, int h, int w, float* vec_out) {
    int hw = h * w;
    float* c0 = vec_out;
    float* c1 = vec_out + hw;
    float* c2 = vec_out + 2 * hw;
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int idx = y * w + x;
            const float* s = &img_hw3[idx * 3];
            c0[idx] = s[0];
            c1[idx] = s[1];
            c2[idx] = s[2];
        }
    }
}

// C = alpha * A(MxK) * B(KxN) + beta * C(MxN)
void gemm_nn(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    float alpha,
    float beta
) {
    if (beta == 0.0f) {
        memset(C, 0, (size_t)M * N * sizeof(float));
    } else if (beta != 1.0f) {
        for (int i = 0; i < M * N; i++) C[i] *= beta;
    }
    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K; k++) {
            float a = alpha * A[i * K + k];
            const float* b_row = &B[k * N];
            float* c_row = &C[i * N];
            for (int j = 0; j < N; j++) {
                c_row[j] += a * b_row[j];
            }
        }
    }
}

int main() {
    // 来自 test_19_gemm 日志：M=64, N=128, K=3072
    int M = 64, N = 128, K = 3072;
    float alpha = 1.0f, beta = 0.0f;

    float* A = (float*)coprocessor_alloc((size_t)M * K * sizeof(float));
    float* B = (float*)coprocessor_alloc((size_t)K * N * sizeof(float));
    float* C = (float*)coprocessor_alloc((size_t)M * N * sizeof(float));
    if (!A || !B || !C) {
        fprintf(stderr, "内存分配失败\n");
        return 1;
    }

    // 前置流程：合成图像(40x40)->resize到32->中心裁剪32->归一化->展平为K=3072
    int src_h = 40, src_w = 40; // 任意大于等于32
    int dst_h = 32, dst_w = 32;
    float* img_src = (float*)coprocessor_alloc((size_t)src_h * src_w * 3 * sizeof(float));
    float* img_resized = (float*)coprocessor_alloc((size_t)dst_h * dst_w * 3 * sizeof(float));
    float* img_cropped = (float*)coprocessor_alloc((size_t)dst_h * dst_w * 3 * sizeof(float));
    float* vec = (float*)coprocessor_alloc((size_t)K * sizeof(float));
    if (!img_src || !img_resized || !img_cropped || !vec) { fprintf(stderr, "预处理内存分配失败\n"); return 1; }
    generate_synthetic_image_hw3(src_h, src_w, img_src);
    resize_nearest_hw3(img_src, src_h, src_w, img_resized, dst_h, dst_w);
    center_crop_hw3(img_resized, dst_h, dst_w, img_cropped, dst_h, dst_w);
    normalize_hw3_0_1_inplace(img_cropped, dst_h, dst_w);
    flatten_hw3_to_vec(img_cropped, dst_h, dst_w, vec);
    for (int i = 0; i < M; i++) memcpy(&A[i * K], vec, (size_t)K * sizeof(float));
    coprocessor_free(img_src); coprocessor_free(img_resized); coprocessor_free(img_cropped); coprocessor_free(vec);
    for (int i = 0; i < K * N; i++) B[i] = (float)rand() / RAND_MAX - 0.5f;
    for (int i = 0; i < M * N; i++) C[i] = 0.0f;

    gemm_nn(A, B, C, M, N, K, alpha, beta);

    printf("GEMM完成: (%d x %d) * (%d x %d) -> (%d x %d)\n", M, K, K, N, M, N);
    printf("输出前10元素: ");
    for (int i = 0; i < 10; i++) printf("%.6f ", C[i]);
    printf("\n");

    coprocessor_free(A);
    coprocessor_free(B);
    coprocessor_free(C);
    return 0;
}