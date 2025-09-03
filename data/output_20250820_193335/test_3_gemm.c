// File: test_3_gemm.c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "npu_runtime.h"
#include "coprocessor_runtime.h"

// 批量GEMM算子实现（使用NPU）
void batch_gemm(float* A, float* B, float* C, 
                 int batch_size, int M, int N, int K, 
                 float alpha, float beta) {
    // 对每个批次执行GEMM运算
    for (int b = 0; b < batch_size; b++) {
        float* A_batch = A + b * M * K;
        float* B_batch = B + b * K * N;
        float* C_batch = C + b * M * N;
        
        // 初始化输出矩阵C
        if (beta != 0.0f) {
            for (int i = 0; i < M * N; i++) {
                C_batch[i] = beta * C_batch[i];
            }
        } else {
            memset(C_batch, 0, M * N * sizeof(float));
        }
        
        // 使用NPU执行矩阵乘法
        npu_dense_gemm(C_batch, A_batch, B_batch, M, N, K);
    }
    
    // 同步协处理器
    coprocessor_sync();
}

// 测试函数
int main() {
    // 定义参数
    int batch_size = 4;
    int M = 64, N = 64, K = 64;
    
    // 使用协处理器内存分配
    float* A = (float*)coprocessor_alloc(batch_size * M * K * sizeof(float));
    float* B = (float*)coprocessor_alloc(batch_size * K * N * sizeof(float));
    float* C = (float*)coprocessor_alloc(batch_size * M * N * sizeof(float));
    
    // 初始化输入矩阵
    for (int b = 0; b < batch_size; b++) {
        for (int i = 0; i < M * K; i++) {
            A[b * M * K + i] = (float)rand() / RAND_MAX;
        }
        for (int i = 0; i < K * N; i++) {
            B[b * K * N + i] = (float)rand() / RAND_MAX;
        }
    }
    
    // 执行批量GEMM运算
    batch_gemm(A, B, C, batch_size, M, N, K, 1.0f, 0.0f);
    
    // 输出结果示例
    printf("批量GEMM运算完成: 批次大小=%d, %dx%d * %dx%d = %dx%d\n", 
           batch_size, M, K, K, N, M, N);
    
    for (int b = 0; b < batch_size; b++) {
        printf("批次%d - 结果矩阵C的前3个元素: ", b);
        for (int i = 0; i < 3; i++) {
            printf("%.6f ", C[b * M * N + i]);
        }
        printf("\n");
    }
    
    // 释放协处理器内存
    coprocessor_free(A);
    coprocessor_free(B);
    coprocessor_free(C);
    
    return 0;
}