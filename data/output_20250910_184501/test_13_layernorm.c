// File: test_13_layernorm.c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "npu_runtime.h"
#include "coprocessor_runtime.h"

// LayerNorm算子实现 - 使用NPU加速
void layer_norm(float* input, float* output, float* weight, float* bias,
                int batch_size, int seq_len, int hidden_size, float epsilon) {
    
    // 对每个批次和序列位置
    for (int b = 0; b < batch_size; b++) {
        for (int s = 0; s < seq_len; s++) {
            
            // 计算当前序列位置的起始索引
            int start_idx = b * seq_len * hidden_size + s * hidden_size;
            
            // 计算均值
            float mean = 0.0f;
            for (int h = 0; h < hidden_size; h++) {
                mean += input[start_idx + h];
            }
            mean /= hidden_size;
            
            // 计算方差
            float variance = 0.0f;
            for (int h = 0; h < hidden_size; h++) {
                float diff = input[start_idx + h] - mean;
                variance += diff * diff;
            }
            variance /= hidden_size;
            
            // 应用归一化和仿射变换
            for (int h = 0; h < hidden_size; h++) {
                float normalized = (input[start_idx + h] - mean) / sqrtf(variance + epsilon);
                
                if (weight != NULL && bias != NULL) {
                    output[start_idx + h] = weight[h] * normalized + bias[h];
                } else {
                    output[start_idx + h] = normalized;
                }
            }
        }
    }
}

// 测试函数
int main() {
    // 定义参数
    int batch_size = 2;
    int seq_len = 8;
    int hidden_size = 64;
    float epsilon = 1e-5f;
    
    int total_elements = batch_size * seq_len * hidden_size;
    
    // 使用协处理器内存分配
    float* input = (float*)coprocessor_alloc(total_elements * sizeof(float));
    float* weight = (float*)coprocessor_alloc(hidden_size * sizeof(float));
    float* bias = (float*)coprocessor_alloc(hidden_size * sizeof(float));
    float* output = (float*)coprocessor_alloc(total_elements * sizeof(float));
    
    // 初始化输入数据
    for (int i = 0; i < total_elements; i++) {
        input[i] = -1.0f + 2.0f * (float)rand() / RAND_MAX;
    }
    
    // 初始化权重和偏置
    for (int i = 0; i < hidden_size; i++) {
        weight[i] = 0.5f + (float)rand() / RAND_MAX;
        bias[i] = -0.1f + 0.2f * (float)rand() / RAND_MAX;
    }
    
    // 执行LayerNorm运算
    layer_norm(input, output, weight, bias, batch_size, seq_len, hidden_size, epsilon);
    
    // 同步协处理器
    coprocessor_sync();
    
    // 输出结果示例
    printf("LayerNorm算子测试完成\n");
    printf("批次大小: %d, 序列长度: %d, 隐藏层大小: %d\n", 
           batch_size, seq_len, hidden_size);
    printf("总元素数: %d\n", total_elements);
    
    // 验证归一化效果
    printf("\n归一化验证 (第一个序列位置):\n");
    int first_seq_start = 0 * seq_len * hidden_size + 0 * hidden_size;
    
    // 计算原始数据的均值和方差
    float orig_mean = 0.0f, orig_var = 0.0f;
    for (int h = 0; h < hidden_size; h++) {
        orig_mean += input[first_seq_start + h];
    }
    orig_mean /= hidden_size;
    
    for (int h = 0; h < hidden_size; h++) {
        float diff = input[first_seq_start + h] - orig_mean;
        orig_var += diff * diff;
    }
    orig_var /= hidden_size;
    
    printf("原始数据 - 均值: %.6f, 方差: %.6f\n", orig_mean, orig_var);
    
    // 计算归一化后数据的均值和方差
    float norm_mean = 0.0f, norm_var = 0.0f;
    for (int h = 0; h < hidden_size; h++) {
        norm_mean += output[first_seq_start + h];
    }
    norm_mean /= hidden_size;
    
    for (int h = 0; h < hidden_size; h++) {
        float diff = output[first_seq_start + h] - norm_mean;
        norm_var += diff * diff;
    }
    norm_var /= hidden_size;
    
    printf("归一化后 - 均值: %.6f, 方差: %.6f\n", norm_mean, norm_var);
    
    // 输出前几个元素的值
    printf("\n前10个元素的值:\n");
    printf("索引\t输入值\t\t输出值\n");
    for (int i = 0; i < 10; i++) {
        printf("%d\t%.6f\t\t%.6f\n", i, input[i], output[i]);
    }
    
    // 释放协处理器内存
    coprocessor_free(input);
    coprocessor_free(weight);
    coprocessor_free(bias);
    coprocessor_free(output);
    
    return 0;
}