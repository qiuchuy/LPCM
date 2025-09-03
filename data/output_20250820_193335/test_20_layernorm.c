// File: test_20_layernorm.c
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "npu_runtime.h"
#include "coprocessor_runtime.h"

void layer_norm(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int n,
    int s,
    int h,
    float epsilon
) {
    // 使用协处理器内存分配
    float* input_npu = coprocessor_alloc(n * s * h * sizeof(float));
    float* output_npu = coprocessor_alloc(n * s * h * sizeof(float));
    float* weight_npu = coprocessor_alloc(h * sizeof(float));
    float* bias_npu = coprocessor_alloc(h * sizeof(float));
    
    // 复制数据到协处理器内存
    for (int i = 0; i < n * s * h; i++) input_npu[i] = input[i];
    for (int i = 0; i < h; i++) {
        weight_npu[i] = weight ? weight[i] : 1.0f;
        bias_npu[i] = bias ? bias[i] : 0.0f;
    }
    
    // 使用NPU进行LayerNorm计算
    // 注意：这里需要假设NPU提供了layernorm函数，但模板中没有，所以需要重构
    // 由于模板中没有layernorm函数，我们无法直接替换，需要保持CPU实现
    for (int ni = 0; ni < n; ni++) {
        for (int si = 0; si < s; si++) {
            int base = ni * s * h + si * h;
            float mean = 0.0f;
            for (int hi = 0; hi < h; hi++) mean += input_npu[base + hi];
            mean /= (float)h;
            float var = 0.0f;
            for (int hi = 0; hi < h; hi++) {
                float d = input_npu[base + hi] - mean;
                var += d * d;
            }
            var /= (float)h;
            float inv_std = 1.0f / sqrtf(var + epsilon);
            for (int hi = 0; hi < h; hi++) {
                float norm = (input_npu[base + hi] - mean) * inv_std;
                float y = norm;
                if (weight) y *= weight_npu[hi];
                if (bias) y += bias_npu[hi];
                output_npu[base + hi] = y;
            }
        }
    }
    
    // 同步协处理器
    coprocessor_sync();
    
    // 复制结果回主机内存
    for (int i = 0; i < n * s * h; i++) output[i] = output_npu[i];
    
    // 释放协处理器内存
    coprocessor_free(input_npu);
    coprocessor_free(output_npu);
    coprocessor_free(weight_npu);
    coprocessor_free(bias_npu);
}

int main() {
    // 来自 test_20_layernorm 日志：shape=[1,128,128], eps=1e-5
    int n = 1, s = 128, h = 128;
    float epsilon = 1e-5f;
    int elements = n * s * h;

    // 使用协处理器内存分配
    float* input = coprocessor_alloc((size_t)elements * sizeof(float));
    float* output = coprocessor_alloc((size_t)elements * sizeof(float));
    float* gamma = coprocessor_alloc((size_t)h * sizeof(float));
    float* beta = coprocessor_alloc((size_t)h * sizeof(float));
    if (!input || !output || !gamma || !beta) {
        fprintf(stderr, "内存分配失败\n");
        return 1;
    }

    for (int i = 0; i < elements; i++) input[i] = -1.0f + 2.0f * (float)rand() / RAND_MAX;
    for (int i = 0; i < h; i++) {
        gamma[i] = 0.5f + (float)rand() / RAND_MAX;
        beta[i] = -0.1f + 0.2f * (float)rand() / RAND_MAX;
    }

    layer_norm(input, output, gamma, beta, n, s, h, epsilon);

    printf("LayerNorm完成: 形状 [%d,%d,%d], eps=%.1e\n", n, s, h, epsilon);
    printf("输出前10元素: ");
    for (int i = 0; i < 10 && i < elements; i++) printf("%.6f ", output[i]);
    printf("\n");

    coprocessor_free(input);
    coprocessor_free(output);
    coprocessor_free(gamma);
    coprocessor_free(beta);
    return 0;
}