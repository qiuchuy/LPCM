// File: test_2_gemm.c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "npu_runtime.h"
#include "coprocessor_runtime.h"

// 使用NPU稠密矩阵乘法算子替换优化的GEMM实现
void gemm_optimized(float* A, float* B, float* C, 
                    int M, int N, int K, 
                    float alpha, float beta) {
    // C = alpha * A * B + beta * C
    
    // 初始化输出矩阵C
    if (beta != 0.0f) {
        for (int i = 0; i < M * N; i++) {
            C[i] = beta * C[i];
        }
    } else {
        memset(C, 0, M * N * sizeof(float));
    }
    
    // 使用NPU执行矩阵乘法
    npu_dense_gemm(C, A, B, M, N, K);
    
    // 同步协处理器确保计算完成
    coprocessor_sync();
    
    // 应用alpha缩放因子
    if (alpha != 1.0f) {
        for (int i = 0; i < M * N; i++) {
            C[i] = alpha * C[i];
        }
    }
}

// 测试函数
int main() {
    // 定义矩阵维度
    int M = 256, N = 256, K = 256;
    
    // 使用协处理器内存分配
    float* A = (float*)coprocessor_alloc(M * K * sizeof(float));
    float* B = (float*)coprocessor_alloc(K * N * sizeof(float));
    float* C = (float*)coprocessor_alloc(M * N * sizeof(float));
    
    // 初始化输入矩阵
    for (int i = 0; i < M * K; i++) {
        A[i] = (float)rand() / RAND_MAX;
    }
    for (int i = 0; i < K * N; i++) {
        B[i] = (float)rand() / RAND_MAX;
    }
    
    // 执行优化的GEMM运算（现在使用NPU）
    gemm_optimized(A, B, C, M, N, K, 1.0f, 0.0f);
    
    // 输出结果示例
    printf("优化GEMM运算完成: %dx%d * %dx%d = %dx%d\n", M, K, K, N, M, N);
    printf("结果矩阵C的前5个元素: ");
    for (int i = 0; i < 5; i++) {
        printf("%.6f ", C[i]);
    }
    printf("\n");
    
    // 释放协处理器内存
    coprocessor_free(A);
    coprocessor_free(B);
    coprocessor_free(C);
    
    return 0;
}