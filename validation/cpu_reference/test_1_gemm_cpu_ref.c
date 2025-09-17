#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// GEMM算子实现
void gemm_operation(float* A, float* B, float* C, 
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
    
    // 执行矩阵乘法
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            for (int k = 0; k < K; k++) {
                C[i * N + j] += alpha * A[i * K + k] * B[k * N + j];
            }
        }
    }
}

// 测试函数
int main() {
    // 定义矩阵维度
    int M = 128, N = 128, K = 128;
    
    // 分配内存
    float* A = (float*)malloc(M * K * sizeof(float));
    float* B = (float*)malloc(K * N * sizeof(float));
    float* C = (float*)malloc(M * N * sizeof(float));
    
    // 初始化输入矩阵
    for (int i = 0; i < M * K; i++) {
        A[i] = (float)rand() / RAND_MAX;
    }
    for (int i = 0; i < K * N; i++) {
        B[i] = (float)rand() / RAND_MAX;
    }
    
    // 执行GEMM运算
    gemm_operation(A, B, C, M, N, K, 1.0f, 0.0f);
    
    // 输出结果示例
    printf("GEMM运算完成: %dx%d * %dx%d = %dx%d\n", M, K, K, N, M, N);
    printf("结果矩阵C的前5个元素: ");
    for (int i = 0; i < 5; i++) {
        printf("%.6f ", C[i]);
    }
    printf("\n");
    
    // 释放内存
    free(A);
    free(B);
    free(C);
    
    return 0;
}
