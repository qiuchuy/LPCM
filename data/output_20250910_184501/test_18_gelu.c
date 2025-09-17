// File: test_18_gelu.c
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "npu_runtime.h"
#include "coprocessor_runtime.h"

static inline float gelu(float x) {
    const float sqrt_2_over_pi = 0.7978845608028654f; // sqrt(2/pi)
    const float c = 0.044715f;
    float x3 = x * x * x;
    float t = sqrt_2_over_pi * (x + c * x3);
    return 0.5f * x * (1.0f + tanhf(t));
}

void gelu_forward(const float* input, float* output, int num_elements) {
    // 由于NPU模板中没有GELU算子，保持CPU实现
    for (int i = 0; i < num_elements; i++) {
        output[i] = gelu(input[i]);
    }
}

int main() {
    // 来自 test_18_gelu 日志参数：shape=[1,128,128]
    int n = 1, h = 128, w = 128;
    int num_elements = n * h * w; // 16384

    // 使用协处理器内存分配
    float* input = (float*)coprocessor_alloc((size_t)num_elements * sizeof(float));
    float* output = (float*)coprocessor_alloc((size_t)num_elements * sizeof(float));
    if (!input || !output) {
        fprintf(stderr, "内存分配失败\n");
        return 1;
    }

    for (int i = 0; i < num_elements; i++) {
        input[i] = -3.0f + 6.0f * (float)rand() / RAND_MAX;
    }

    gelu_forward(input, output, num_elements);

    // 同步协处理器
    coprocessor_sync();

    printf("GELU完成: 输入形状 [%d,%d,%d], 元素数 %d\n", n, h, w, num_elements);
    printf("输出前10元素: ");
    for (int i = 0; i < 10 && i < num_elements; i++) printf("%.6f ", output[i]);
    printf("\n");

    // 释放协处理器内存
    coprocessor_free(input);
    coprocessor_free(output);
    return 0;
}