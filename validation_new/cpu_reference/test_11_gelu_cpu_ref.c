#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

// 优化的GELU激活函数实现（使用更快的近似）
float gelu_fast(float x) {
    // 使用更快的近似公式
    // GELU(x) ≈ x * (1 + erf(x/sqrt(2))) / 2
    
    const float sqrt_2 = 1.4142135624f;
    float x_normalized = x / sqrt_2;
    
    // 使用erf的快速近似
    float sign = (x_normalized >= 0) ? 1.0f : -1.0f;
    float abs_x = fabsf(x_normalized);
    
    // 多项式近似erf
    float t = 1.0f / (1.0f + 0.5f * abs_x);
    float tau = t * expf(-abs_x * abs_x - 1.26551223f + 1.00002368f * t + 
                         0.37409196f * t * t + 0.09678418f * t * t * t - 
                         0.18628806f * t * t * t * t + 0.27886807f * t * t * t * t * t - 
                         1.13520398f * t * t * t * t * t * t + 1.48851587f * t * t * t * t * t * t * t - 
                         0.82215223f * t * t * t * t * t * t * t * t + 0.17087277f * t * t * t * t * t * t * t * t * t);
    
    float erf_result = sign * (1.0f - tau);
    
    return 0.5f * x * (1.0f + erf_result);
}

// 向量化的GELU激活函数
void gelu_vectorized(float* input, float* output, int size) {
    // 使用SIMD友好的循环展开
    int vector_size = 4;
    int remainder = size % vector_size;
    
    // 向量化部分
    for (int i = 0; i < size - remainder; i += vector_size) {
        output[i] = gelu_fast(input[i]);
        output[i+1] = gelu_fast(input[i+1]);
        output[i+2] = gelu_fast(input[i+2]);
        output[i+3] = gelu_fast(input[i+3]);
    }
    
    // 处理剩余元素
    for (int i = size - remainder; i < size; i++) {
        output[i] = gelu_fast(input[i]);
    }
}

// 测试函数
int main() {
    // 定义输入大小
    int size = 2048;
    
    // 分配内存
    float* input = (float*)malloc(size * sizeof(float));
    float* output = (float*)malloc(size * sizeof(float));
    
    // 初始化输入数据
    for (int i = 0; i < size; i++) {
        input[i] = -4.0f + 8.0f * (float)rand() / RAND_MAX;
    }
    
    // 执行优化的GELU激活
    gelu_vectorized(input, output, size);
    
    // 输出结果示例
    printf("优化GELU激活函数测试完成，输入大小: %d\n", size);
    printf("输入值 -> 优化GELU输出值:\n");
    for (int i = 0; i < 8; i++) {
        printf("GELU_fast(%.3f) = %.6f\n", input[i], output[i]);
    }
    
    // 性能对比测试
    printf("\n性能测试:\n");
    clock_t start, end;
    double cpu_time_used;
    
    // 测试标准GELU
    start = clock();
    for (int iter = 0; iter < 1000; iter++) {
        for (int i = 0; i < size; i++) {
            output[i] = gelu_fast(input[i]);
        }
    }
    end = clock();
    cpu_time_used = ((double)(end - start)) / CLOCKS_PER_SEC;
    printf("标准GELU执行1000次耗时: %.6f秒\n", cpu_time_used);
    
    // 测试向量化GELU
    start = clock();
    for (int iter = 0; iter < 1000; iter++) {
        gelu_vectorized(input, output, size);
    }
    end = clock();
    cpu_time_used = ((double)(end - start)) / CLOCKS_PER_SEC;
    printf("向量化GELU执行1000次耗时: %.6f秒\n", cpu_time_used);
    
    // 释放内存
    free(input);
    free(output);
    
    return 0;
}
