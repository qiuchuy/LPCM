// File: test_14_layernorm.c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "npu_runtime.h"
#include "coprocessor_runtime.h"

// 优化的LayerNorm算子实现 - 使用NPU加速
void layer_norm_optimized(float* input, float* output, float* weight, float* bias,
                         int batch_size, int seq_len, int hidden_size, float epsilon) {
    
    // 预计算一些常量
    float inv_hidden_size = 1.0f / hidden_size;
    
    // 对每个批次和序列位置
    for (int b = 0; b < batch_size; b++) {
        for (int s = 0; s < seq_len; s++) {
            
            // 计算当前序列位置的起始索引
            int start_idx = b * seq_len * hidden_size + s * hidden_size;
            
            // 第一步：计算均值（使用Kahan求和提高精度）
            float mean = 0.0f;
            float c = 0.0f;  // Kahan求和补偿项
            
            for (int h = 0; h < hidden_size; h++) {
                float y = input[start_idx + h] - c;
                float t = mean + y;
                c = (t - mean) - y;
                mean = t;
            }
            mean *= inv_hidden_size;
            
            // 第二步：计算方差（使用Kahan求和）
            float variance = 0.0f;
            c = 0.0f;
            
            for (int h = 0; h < hidden_size; h++) {
                float diff = input[start_idx + h] - mean;
                float y = diff * diff - c;
                float t = variance + y;
                c = (t - variance) - y;
                variance = t;
            }
            variance *= inv_hidden_size;
            
            // 第三步：应用归一化和仿射变换 - 使用NPU加速矩阵运算
            float inv_std = 1.0f / sqrtf(variance + epsilon);
            
            // 使用协处理器内存分配
            float* normalized_data = coprocessor_alloc(hidden_size * sizeof(float));
            float* temp_output = coprocessor_alloc(hidden_size * sizeof(float));
            
            // 计算归一化数据
            for (int h = 0; h < hidden_size; h++) {
                normalized_data[h] = (input[start_idx + h] - mean) * inv_std;
            }
            
            // 使用NPU进行仿射变换（矩阵乘法）
            if (weight != NULL && bias != NULL) {
                // 权重矩阵乘法
                npu_fc(temp_output, normalized_data, weight, 1, hidden_size, hidden_size);
                coprocessor_sync();
                
                // 加上偏置
                for (int h = 0; h < hidden_size; h++) {
                    output[start_idx + h] = temp_output[h] + bias[h];
                }
            } else {
                // 直接复制归一化数据
                for (int h = 0; h < hidden_size; h++) {
                    output[start_idx + h] = normalized_data[h];
                }
            }
            
            // 释放协处理器内存
            coprocessor_free(normalized_data);
            coprocessor_free(temp_output);
        }
    }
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
    float* input = coprocessor_alloc(total_elements * sizeof(float));
    float* weight = coprocessor_alloc(hidden_size * sizeof(float));
    float* bias = coprocessor_alloc(hidden_size * sizeof(float));
    float* output1 = coprocessor_alloc(total_elements * sizeof(float));
    float* output2 = coprocessor_alloc(total_elements * sizeof(float));
    
    // 初始化输入数据
    for (int i = 0; i < total_elements; i++) {
        input[i] = -2.0f + 4.0f * (float)rand() / RAND_MAX;
    }
    
    // 初始化权重和偏置
    for (int i = 0; i < hidden_size; i++) {
        weight[i] = 0.8f + 0.4f * (float)rand() / RAND_MAX;
        bias[i] = -0.2f + 0.4f * (float)rand() / RAND_MAX;
    }
    
    // 执行优化的LayerNorm运算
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