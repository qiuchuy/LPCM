#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// 批量GEMM算子实现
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
        
        // 执行矩阵乘法
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                for (int k = 0; k < K; k++) {
                    C_batch[i * N + j] += alpha * A_batch[i * K + k] * B_batch[k * N + j];
                }
            }
        }
    }
}

// 测试函数
int main() {
    // 定义参数
    int batch_size = 4;
    int M = 64, N = 64, K = 64;
    
    // 分配内存
    float* A = (float*)malloc(batch_size * M * K * sizeof(float));
    float* B = (float*)malloc(batch_size * K * N * sizeof(float));
    float* C = (float*)malloc(batch_size * M * N * sizeof(float));
    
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
    
    // 释放内存
    free(A);
    free(B);
    free(C);
    
    return 0;
}
