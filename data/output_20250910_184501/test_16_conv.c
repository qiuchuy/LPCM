// File: test_16_conv.c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "npu_runtime.h"
#include "coprocessor_runtime.h"

// 前置流程：合成图像 -> resize(最近邻) -> 中心裁剪 -> 归一化 -> 转 NCHW
static void generate_synthetic_image_hw3(int h, int w, float* img_hw3) {
    // 使用NPU生成简单的RGB渐变，范围[0,255]
    // 创建渐变矩阵
    float* x_grad = coprocessor_alloc(w * sizeof(float));
    float* y_grad = coprocessor_alloc(h * sizeof(float));
    float* xy_grad = coprocessor_alloc(h * w * sizeof(float));
    
    // 初始化渐变数据
    for (int i = 0; i < w; i++) x_grad[i] = (float)(i % 256);
    for (int i = 0; i < h; i++) y_grad[i] = (float)(i % 256);
    
    // 使用NPU矩阵乘法计算xy渐变
    npu_dense_gemm(xy_grad, x_grad, y_grad, h, w, 1);
    coprocessor_sync();
    
    // 组合RGB通道
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int idx = (y * w + x) * 3;
            img_hw3[idx + 0] = x_grad[x];
            img_hw3[idx + 1] = y_grad[y];
            img_hw3[idx + 2] = xy_grad[y * w + x];
        }
    }
    
    coprocessor_free(x_grad);
    coprocessor_free(y_grad);
    coprocessor_free(xy_grad);
}

static void resize_nearest_hw3(const float* src_hw3, int sh, int sw,
                               float* dst_hw3, int dh, int dw) {
    for (int y = 0; y < dh; y++) {
        int sy = (int)((float)y * sh / dh);
        if (sy >= sh) sy = sh - 1;
        for (int x = 0; x < dw; x++) {
            int sx = (int)((float)x * sw / dw);
            if (sx >= sw) sx = sw - 1;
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

static void hw3_to_nchw(const float* src_hw3, int h, int w, float* dst_nchw) {
    // dst: [1,3,h,w]
    int hw = h * w;
    float* c0 = &dst_nchw[0 * hw];
    float* c1 = &dst_nchw[1 * hw];
    float* c2 = &dst_nchw[2 * hw];
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            const float* s = &src_hw3[(y * w + x) * 3];
            int idx = y * w + x;
            c0[idx] = s[0];
            c1[idx] = s[1];
            c2[idx] = s[2];
        }
    }
}

// 基本2D卷积（NCHW，方形Kernel）
void conv2d_basic(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int height,
    int width,
    int kernel_size,
    int stride,
    int padding
) {
    int out_height = (height + 2 * padding - kernel_size) / stride + 1;
    int out_width = (width + 2 * padding - kernel_size) / stride + 1;

    for (int b = 0; b < batch_size; b++) {
        for (int oc = 0; oc < out_channels; oc++) {
            for (int oh = 0; oh < out_height; oh++) {
                for (int ow = 0; ow < out_width; ow++) {
                    float sum = bias ? bias[oc] : 0.0f;
                    for (int ic = 0; ic < in_channels; ic++) {
                        for (int kh = 0; kh < kernel_size; kh++) {
                            for (int kw = 0; kw < kernel_size; kw++) {
                                int ih = oh * stride + kh - padding;
                                int iw = ow * stride + kw - padding;
                                if (ih >= 0 && ih < height && iw >= 0 && iw < width) {
                                    int input_idx = b * in_channels * height * width + ic * height * width + ih * width + iw;
                                    int weight_idx = oc * in_channels * kernel_size * kernel_size + ic * kernel_size * kernel_size + kh * kernel_size + kw;
                                    sum += input[input_idx] * weight[weight_idx];
                                }
                            }
                        }
                    }
                    int out_idx = b * out_channels * out_height * out_width + oc * out_height * out_width + oh * out_width + ow;
                    output[out_idx] = sum;
                }
            }
        }
    }
}

int main() {
    // 来自 test_16_conv 日志参数：224x224 输入，C_in=3，C_out=16，K=3，stride=1，padding=1
    int batch_size = 1;
    int in_channels = 3;
    int out_channels = 16;
    int height = 224, width = 224;
    int kernel_size = 3;
    int stride = 1;
    int padding = 1;

    int out_height = (height + 2 * padding - kernel_size) / stride + 1;
    int out_width = (width + 2 * padding - kernel_size) / stride + 1;

    size_t input_elems = (size_t)batch_size * in_channels * height * width;
    size_t weight_elems = (size_t)out_channels * in_channels * kernel_size * kernel_size;
    size_t bias_elems = (size_t)out_channels;
    size_t output_elems = (size_t)batch_size * out_channels * out_height * out_width;

    float* input = (float*)coprocessor_alloc(input_elems * sizeof(float));
    float* weight = (float*)coprocessor_alloc(weight_elems * sizeof(float));
    float* bias = (float*)coprocessor_alloc(bias_elems * sizeof(float));
    float* output = (float*)coprocessor_alloc(output_elems * sizeof(float));
    if (!input || !weight || !bias || !output) {
        fprintf(stderr, "内存分配失败\n");
        return 1;
    }

    // 前置流程：合成图像(256x256)->resize到224->中心裁剪224->归一化->转NCHW
    int src_h = 256, src_w = 256;
    float* img_src = (float*)coprocessor_alloc((size_t)src_h * src_w * 3 * sizeof(float));
    float* img_resized = (float*)coprocessor_alloc((size_t)height * width * 3 * sizeof(float));
    float* img_cropped = (float*)coprocessor_alloc((size_t)height * width * 3 * sizeof(float));
    if (!img_src || !img_resized || !img_cropped) { fprintf(stderr, "预处理内存分配失败\n"); return 1; }
    
    generate_synthetic_image_hw3(src_h, src_w, img_src);
    coprocessor_sync();
    
    resize_nearest_hw3(img_src, src_h, src_w, img_resized, height, width);
    center_crop_hw3(img_resized, height, width, img_cropped, height, width);
    normalize_hw3_0_1_inplace(img_cropped, height, width);
    hw3_to_nchw(img_cropped, height, width, input);
    
    coprocessor_free(img_src); coprocessor_free(img_resized); coprocessor_free(img_cropped);
    
    for (size_t i = 0; i < weight_elems; i++) weight[i] = (float)rand() / RAND_MAX - 0.5f;
    for (size_t i = 0; i < bias_elems; i++) bias[i] = (float)rand() / RAND_MAX - 0.5f;

    conv2d_basic(input, weight, bias, output,
                 batch_size, in_channels, out_channels,
                 height, width, kernel_size, stride, padding);

    printf("Conv完成: NCHW %dx%dx%dx%d -> %dx%dx%dx%d (K=%d,S=%d,P=%d)\n",
           batch_size, in_channels, height, width,
           batch_size, out_channels, out_height, out_width,
           kernel_size, stride, padding);
    printf("输出前10元素: ");
    for (int i = 0; i < 10 && i < (int)output_elems; i++) printf("%.6f ", output[i]);
    printf("\n");

    coprocessor_free(input);
    coprocessor_free(weight);
    coprocessor_free(bias);
    coprocessor_free(output);
    return 0;
}