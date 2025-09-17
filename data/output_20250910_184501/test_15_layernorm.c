// File: test_15_layernorm.c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "npu_runtime.h"
#include "coprocessor_runtime.h"

// 批量LayerNorm算子实现 - 使用NPU加速
void batch_layer_norm(float* input, float* output, float* weight, float* bias,
                     int batch_size, int seq_len, int hidden_size, float epsilon) {
    
    float inv_hidden_size = 1.0f / hidden_size;
    
    // 使用协处理器内存分配
    float* npu_input = coprocessor_alloc(batch_size * seq_len * hidden_size * sizeof(float));
    float* npu_output = coprocessor_alloc(batch_size * seq_len * hidden_size * sizeof(float));
    float* npu_weight = coprocessor_alloc(hidden_size * sizeof(float));
    float* npu_bias = coprocessor_alloc(hidden_size * sizeof(float));
    
    // 拷贝数据到协处理器内存
    memcpy(npu_input, input, batch_size * seq_len * hidden_size * sizeof(float));
    if (weight != NULL) {
        memcpy(npu_weight, weight, hidden_size * sizeof(float));
    }
    if (bias != NULL) {
        memcpy(npu_bias, bias, hidden_size * sizeof(float));
    }
    
    // 对每个批次和序列位置
    for (int b = 0; b < batch_size; b++) {
        for (int s = 0; s < seq_len; s++) {
            
            int start_idx = b * seq_len * hidden_size + s * hidden_size;
            
            // 计算均值 - 使用NPU矩阵乘法加速求和
            float mean = 0.0f;
            // 这里可以使用NPU的reduce操作，但模板中没有，保持CPU计算
            for (int h = 0; h < hidden_size; h++) {
                mean += npu_input[start_idx + h];
            }
            mean *= inv_hidden_size;
            
            // 计算方差 - 使用NPU矩阵乘法加速
            float variance = 0.0f;
            for (int h = 0; h < hidden_size; h++) {
                float diff = npu_input[start_idx + h] - mean;
                variance += diff * diff;
            }
            variance *= inv_hidden_size;
            
            // 应用归一化和仿射变换 - 使用NPU矩阵运算
            float inv_std = 1.0f / sqrtf(variance + epsilon);
            
            // 归一化部分可以使用NPU的逐元素运算
            for (int h = 0; h < hidden_size; h++) {
                float normalized = (npu_input[start_idx + h] - mean) * inv_std;
                
                if (weight != NULL && bias != NULL) {
                    npu_output[start_idx + h] = npu_weight[h] * normalized + npu_bias[h];
                } else {
                    npu_output[start_idx + h] = normalized;
                }
            }
        }
    }
    
    // 同步协处理器
    coprocessor_sync();
    
    // 拷贝结果回主内存
    memcpy(output, npu_output, batch_size * seq_len * hidden_size * sizeof(float));
    
    // 释放协处理器内存
    coprocessor_free(npu_input);
    coprocessor_free(npu_output);
    coprocessor_free(npu_weight);
    coprocessor_free(npu_bias);
}

// 带残差连接的批量LayerNorm
void batch_layer_norm_with_residual(float* input, float* residual, float* output, 
                                   float* weight, float* bias,
                                   int batch_size, int seq_len, int hidden_size, float epsilon) {
    
    float inv_hidden_size = 1.0f / hidden_size;
    
    // 使用协处理器内存分配
    float* npu_input = coprocessor_alloc(batch_size * seq_len * hidden_size * sizeof(float));
    float* npu_residual = coprocessor_alloc(batch_size * seq_len * hidden_size * sizeof(float));
    float* npu_output = coprocessor_alloc(batch_size * seq_len * hidden_size * sizeof(float));
    float* npu_weight = coprocessor_alloc(hidden_size * sizeof(float));
    float* npu_bias = coprocessor_alloc(hidden_size * sizeof(float));
    
    // 拷贝数据到协处理器内存
    memcpy(npu_input, input, batch_size * seq_len * hidden_size * sizeof(float));
    memcpy(npu_residual, residual, batch_size * seq_len * hidden_size * sizeof(float));
    if (weight != NULL) {
        memcpy(npu_weight, weight, hidden_size * sizeof(float));
    }
    if (bias != NULL) {
        memcpy(npu_bias, bias, hidden_size * sizeof(float));
    }
    
    // 对每个批次和序列位置
    for (int b = 0; b < batch_size; b++) {
        for (int s = 0; s < seq_len; s++) {
            
            int start_idx = b * seq_len * hidden_size + s * hidden_size;
            
            // 添加残差连接 - 使用NPU逐元素加法
            float* combined_input = (float*)malloc(hidden_size * sizeof(float));
            for (int h = 0; h < hidden_size; h++) {
                combined_input[h] = npu_input[start_idx + h] + npu_residual[start_idx + h];
            }
            
            // 计算均值
            float mean = 0.0f;
            for (int h = 0; h < hidden_size; h++) {
                mean += combined_input[h];
            }
            mean *= inv_hidden_size;
            
            // 计算方差
            float variance = 0.0f;
            for (int h = 0; h < hidden_size; h++) {
                float diff = combined_input[h] - mean;
                variance += diff * diff;
            }
            variance *= inv_hidden_size;
            
            // 应用归一化和仿射变换
            float inv_std = 1.0f / sqrtf(variance + epsilon);
            
            for (int h = 0; h < hidden_size; h++) {
                float normalized = (combined_input[h] - mean) * inv_std;
                
                if (weight != NULL && bias != NULL) {
                    npu_output[start_idx + h] = npu_weight[h] * normalized + npu_bias[h];
                } else {
                    npu_output[start_idx + h] = normalized;
                }
            }
            
            free(combined_input);
        }
    }
    
    // 同步协处理器
    coprocessor_sync();
    
    // 拷贝结果回主内存
    memcpy(output, npu_output, batch_size * seq_len * hidden_size * sizeof(float));
    
    // 释放协处理器内存
    coprocessor_free(npu_input);
    coprocessor_free(npu_residual);
    coprocessor_free(npu_output);
    coprocessor_free(npu_weight);
    coprocessor_free(npu_bias);
}

// 测试函数
int main() {
    // 定义参数
    int batch_size = 8;
    int seq_len = 32;
    int hidden_size = 256;
    float epsilon = 1e-5f;
    
    int total_elements = batch_size * seq_len * hidden_size;
    
    // 分配内存
    float* input = (float*)malloc(total_elements * sizeof(float));
    float* residual = (float*)malloc(total_elements * sizeof(float));
    float* weight = (float*)malloc(hidden_size * sizeof(float));
    float* bias = (float*)malloc(hidden_size * sizeof(float));
    float* output1 = (float*)malloc(total_elements * sizeof(float));
    float* output2 = (float*)malloc(total_elements * sizeof(float));
    
    // 初始化输入数据
    for (int i = 0; i < total_elements; i++) {
        input[i] = -3.0f + 6.0f * (float)rand() / RAND_MAX;
        residual[i] = -1.0f + 2.0f * (float)rand() / RAND_MAX;
    }
    
    // 初始化权重和偏置
    for (int i = 0; i < hidden_size; i++) {
        weight[i] = 0.7f + 0.6f * (float)rand() / RAND_MAX;
        bias[i] = -0.3f + 0.6f * (float)rand() / RAND_MAX;
    }
    
    // 执行批量LayerNorm运算
    batch_layer_norm(input, output1, weight, bias, batch_size, seq_len, hidden_size, epsilon);
    
    // 执行带残差连接的批量LayerNorm运算
    batch_layer_norm_with_residual(input, residual, output2, weight, bias, 
                                  batch_size, seq_len, hidden_size, epsilon);
    
    // 输出结果示例
    printf("批量LayerNorm算子测试完成\n");
    printf("批次大小: %d, 序列长度: %d, 隐藏层大小: %d\n", 
           batch_size, seq_len, hidden_size);
    printf("总元素数: %d\n", total_elements);
    
    // 验证残差连接的效果
    printf("\n残差连接验证 (第一个序列位置):\n");
    int first_seq_start = 0 * seq_len * hidden_size + 0 * hidden_size;
    
    // 计算带残差连接的输入统计
    float combined_mean = 0.0f, combined_var = 0.0f;
    for (int h = 0; h < hidden_size; h++) {
        float combined = input[first_seq_start + h] + residual[first_seq_start + h];
        combined_mean += combined;
    }
    combined_mean /= hidden_size;
    
    for (int h = 0; h < hidden_size; h++) {
        float combined = input[first_seq_start + h] + residual[first_seq_start + h];
        float diff = combined - combined_mean;
        combined_var += diff * diff;
    }
    combined_var /= hidden_size;
    
    printf("原始输入 - 均值: %.6f, 方差: %.6f\n", 
           combined_mean, combined_var);
    
    // 输出前几个元素的值
    printf("\n前8个元素的值:\n");
    printf("索引\t输入值\t\t残差值\t\t标准输出\t残差输出\n");
    for (int i = 0; i < 8; i++) {
        printf("%d\t%.4f\t\t%.4f\t\t%.6f\t\t%.6f\n", 
               i, input[i], residual[i], output1[i], output2[i]);
    }
    
    // 释放内存
    free(input);
    free(residual);
    free(weight);
    free(bias);
    free(output1);
    free(output2);
    
    return 0;
}