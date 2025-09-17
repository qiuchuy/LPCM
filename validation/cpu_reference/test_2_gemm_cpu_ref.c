#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// 优化的GEMM算子实现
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
    
    // 使用分块优化提高缓存命中率
    int block_size = 32;
    
    for (int i = 0; i < M; i += block_size) {
        for (int j = 0; j < N; j += block_size) {
            for (int k = 0; k < K; k += block_size) {
                
                int i_end = (i + block_size < M) ? i + block_size : M;
                int j_end = (j + block_size < N) ? j + block_size : N;
                int k_end = (k + block_size < K) ? k + block_size : K;
                
                for (int ii = i; ii < i_end; ii++) {
                    for (int jj = j; jj < j_end; jj++) {
                        float sum = 0.0f;
                        for (int kk = k; kk < k_end; kk++) {
                            sum += A[ii * K + kk] * B[kk * N + jj];
                        }
                        C[ii * N + jj] += alpha * sum;
                    }
                }
            }
        }
    }
}

// 测试函数
int main() {
    // 定义矩阵维度
    int M = 256, N = 256, K = 256;
    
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
    
    // 执行优化的GEMM运算
    gemm_optimized(A, B, C, M, N, K, 1.0f, 0.0f);
    
    // 输出结果示例
    printf("优化GEMM运算完成: %dx%d * %dx%d = %dx%d\n", M, K, K, N, M, N);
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
