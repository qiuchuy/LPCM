#ifndef NPU_RUNTIME_H
#define NPU_RUNTIME_H
#include <stdlib.h>
#include <string.h>

/* Function declarations */
void npu_matmul(float* C, const float* A, const float* B, int M, int N, int K);
void npu_fc(float* output, const float* input, const float* weight, int N, int C, int K);
void npu_dense_gemm(float* C, const float* A, const float* B, int M, int N, int K);
void npu_conv(float* output, const float* input, const float* filter, int N, int C, int H, int W, int K, int R, int S);
void npu_conv_with_padding(float* output, const float* input, const float* filter, int N, int C, int H, int W, int K, int R, int S, int padding, int stride);

void npu_matmul(float* C, const float* A, const float* B, int M, int N, int K) {
    // C = A * B
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            for (int k = 0; k < K; k++) {
                C[i * N + j] += A[i * K + k] * B[k * N + j];
            }
        }
    }
}
void npu_fc(float* output, const float* input, const float* weight, int N, int C, int K) {
    // output = input * weight
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < C; j++) {
            for (int k = 0; k < K; k++) {
                output[i * C + j] += input[i * K + k] * weight[k * C + j];
            }
        }
    }
}
void npu_dense_gemm(float* C, const float* A, const float* B, int M, int N, int K) {
    // C = A * B
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            for (int k = 0; k < K; k++) {
                C[i * N + j] += A[i * K + k] * B[k * N + j];
            }
        }
    }
}

/* Compute output size for "valid" convolution */
static inline int output_size(int in, int kernel) {
    return in - kernel + 1;
}

/* Index helpers for NCHW and KCRS layouts (row-major contiguous) */
static inline size_t idx_input(int n, int c, int h, int w, int N, int C, int H, int W) {
    return ((size_t)n * C + c) * H * W + (size_t)h * W + w;
}
static inline size_t idx_filter(int k, int c, int r, int s, int K, int C, int R, int S) {
    return ((size_t)k * C + c) * R * S + (size_t)r * S + s;
}
static inline size_t idx_output(int n, int k, int oh, int ow, int N, int K, int Ho, int Wo) {
    return ((size_t)n * K + k) * Ho * Wo + (size_t)oh * Wo + ow;
}

/*
 * Convolution with padding support (stride=1, no dilation)
 */
void npu_conv(float* output,
              const float* input,
              const float* filter,
              int N, int C, int H, int W,
              int K, int R, int S)
{
    npu_conv_with_padding(output, input, filter, N, C, H, W, K, R, S, 0, 1);
}

/*
 * Convolution with configurable padding and stride
 */
void npu_conv_with_padding(float* output,
                          const float* input,
                          const float* filter,
                          int N, int C, int H, int W,
                          int K, int R, int S,
                          int padding, int stride)
{
    if (!output || !input || !filter) return;

    int Ho = (H + 2 * padding - R) / stride + 1;
    int Wo = (W + 2 * padding - S) / stride + 1;

    if (Ho <= 0 || Wo <= 0) return;

    /* Clear output first */
    size_t out_elems = (size_t)N * K * Ho * Wo;
    memset(output, 0, out_elems * sizeof(float));

    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            for (int oh = 0; oh < Ho; ++oh) {
                for (int ow = 0; ow < Wo; ++ow) {
                    float acc = 0.0f;
                    
                    /* Convolve filter (k, :, :, :) with input patch */
                    for (int c = 0; c < C; ++c) {
                        for (int r = 0; r < R; ++r) {
                            for (int s = 0; s < S; ++s) {
                                /* Calculate input coordinates with padding */
                                int ih = oh * stride + r - padding;
                                int iw = ow * stride + s - padding;
                                
                                /* Boundary check for padding */
                                if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                                    size_t in_idx = idx_input(n, c, ih, iw, N, C, H, W);
                                    size_t fil_idx = idx_filter(k, c, r, s, K, C, R, S);
                                    acc += input[in_idx] * filter[fil_idx];
                                }
                                /* If outside boundary, treat as zero (padding) */
                            }
                        }
                    }
                    size_t out_idx = idx_output(n, k, oh, ow, N, K, Ho, Wo);
                    output[out_idx] = acc;
                }
            }
        }
    }
}

#endif
