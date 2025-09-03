// File: test_14_layernorm.c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "npu_runtime.h"
#include "coprocessor_runtime.h"

// 优化的LayerNorm算子实现 - 使用NPU API
void layer_norm_optimized(float* input, float* output, float* weight, float* bias,
                         int batch_size, int seq_len, int hidden_size, float epsilon) {
    
    // 使用NPU进行LayerNorm计算
    npu_layernorm(output, input, weight, bias, batch_size, seq_len, hidden_size, epsilon);
    
    // 同步协处理器
    coprocessor_sync();
}

// 向量化的LayerNorm算子实现
void layer_norm_vectorized(float* input, float* output, float* weight, float* bias,
                          int batch_size, int seq_len, int hidden_size, float epsilon) {
    
    float inv_hidden_size = 1.0f / hidden_size;
    int vector_size = 4;
    
    // 对每个批次和序列位置
    for (int b = 0; b < batch_size; b++) {
        for (int s = 0; s < seq_len; s++) {
            
            int start_idx = b * seq_len * hidden_size + s * hidden_size;
            
            // 计算均值
            float mean = 0.0f;
            for (int h = 0; h < hidden_size; h++) {
                mean += input[start_idx + h];
            }
            mean *= inv_hidden_size;
            
            // 计算方差
            float variance = 0.0f;
            for (int h = 0; h < hidden_size; h++) {
                float diff = input[start_idx + h] - mean;
                variance += diff * diff;
            }
            variance *= inv_hidden_size;
            
            // 应用归一化和仿射变换（向量化）
            float inv_std = 1.0f / sqrtf(variance + epsilon);
            
            int remainder = hidden_size % vector_size;
            
            // 向量化部分
            for (int h = 0; h < hidden_size - remainder; h += vector_size) {
                for (int v = 0; v < vector_size; v++) {
                    int idx = start_idx + h + v;
                    float normalized = (input[idx] - mean) * inv_std;
                    
                    if (weight != NULL && bias != NULL) {
                        output[idx] = weight[h + v] * normalized + bias[h + v];
                    } else {
                        output[idx] = normalized;
                    }
                }
            }
            
            // 处理剩余元素
            for (int h = hidden_size - remainder; h < hidden_size; h++) {
                int idx = start_idx + h;
                float normalized = (input[idx] - mean) * inv_std;
                
                if (weight != NULL && bias != NULL) {
                    output[idx] = weight[h] * normalized + bias[h];
                } else {
                    output[idx] = normalized;
                }
            }
        }
    }
}

// 测试函数
int main() {
    // 定义参数
    int batch_size = 4;
    int seq_len = 16;
    int hidden_size = 128;
    float epsilon = 1e-5f;
    
    int total_elements = batch_size * seq_len * hidden_size;
    
    // 使用协处理器内存分配
    float* input = (float*)coprocessor_alloc(total_elements * sizeof(float));
    float* weight = (float*)coprocessor_alloc(hidden_size * sizeof(float));
    float* bias = (float*)coprocessor_alloc(hidden_size * sizeof(float));
    float* output1 = (float*)coprocessor_alloc(total_elements * sizeof(float));
    float* output2 = (float*)coprocessor_alloc(total_elements * sizeof(float));
    
    // 初始化输入数据
    for (int i = 0; i < total_elements; i++) {
        input[i] = -2.0f + 4.0f * (float)rand() / RAND_MAX;
    }
    
    // 初始化权重和偏置
    for (int i = 0; i < hidden_size; i++) {
        weight[i] = 0.8f + 0.4f * (float)rand() / RAND_MAX;
        bias[i] = -0.2f + 0.4f * (float)rand() / RAND_MAX;
    }
    
    // 执行优化的LayerNorm运算（使用NPU）
    layer_norm_optimized(input, output1, weight, bias, batch_size, seq_len, hidden_size, epsilon);
    
    // 执行向量化的LayerNorm运算
    layer_norm_vectorized(input, output2, weight, bias, batch_size, seq_len, hidden_size, epsilon);
    
    // 输出结果示例
    printf("优化LayerNorm算子测试完成\n");
    printf("批次大小: %d, 序列长度: %d, 隐藏层大小: %d\n", 
           batch_size, seq_len, hidden_size);
    printf("总元素数: %d\n", total_elements);
    
    // 比较两种实现的结果
    printf("\n结果比较 (前10个元素):\n");
    printf("索引\t优化版本\t向量化版本\t差异\n");
    float max_diff = 0.0f;
    for (int i = 0; i < 10; i++) {
        float diff = fabsf(output1[i] - output2[i]);
        if (diff > max_diff) max_diff = diff;
        printf("%d\t%.6f\t\t%.6f\t\t%.8f\n", i, output1[i], output2[i], diff);
    }
    printf("最大差异: %.8f\n", max_diff);
    
    // 释放协处理器内存
    coprocessor_free(input);
    coprocessor_free(weight);
    coprocessor_free(bias);
    coprocessor_free(output1);
    coprocessor_free(output2);
    
    return 0;
}