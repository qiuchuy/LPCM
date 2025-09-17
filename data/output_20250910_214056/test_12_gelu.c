// File: test_12_gelu.c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "npu_runtime.h"
#include "coprocessor_runtime.h"

// GELU激活函数预处理（在CPU上执行）
void gelu_preprocessing(float* input, float* preprocessed, int size) {
    const float sqrt_2_pi = 0.7978845608f;
    const float coef = 0.044715f;
    
    for (int i = 0; i < size; i++) {
        float x = input[i];
        float x_cubed = x * x * x;
        preprocessed[i] = sqrt_2_pi * (x + coef * x_cubed);
    }
}

// GELU激活函数后处理（在CPU上执行）
void gelu_postprocessing(float* input, float* preprocessed, float* output, int size) {
    for (int i = 0; i < size; i++) {
        float x = input[i];
        float tanh_result = tanh(preprocessed[i]);
        output[i] = 0.5f * x * (1.0f + tanh_result);
    }
}

// 批量GELU激活函数实现（使用NPU）
void batch_gelu_forward(float* input, float* output, 
                        int batch_size, int channels, int height, int width) {
    
    int total_elements = batch_size * channels * height * width;
    
    // 使用协处理器内存分配
    float* preprocessed = (float*)coprocessor_alloc(total_elements * sizeof(float));
    
    // 预处理阶段（CPU）
    gelu_preprocessing(input, preprocessed, total_elements);
    
    // 使用NPU进行tanh计算（假设有对应的NPU算子）
    // 注意：由于模板中没有tanh算子，这里需要额外的NPU支持
    // 这里假设有一个npu_tanh函数可用
    // npu_tanh(preprocessed, preprocessed, total_elements);
    
    // 同步协处理器
    coprocessor_sync();
    
    // 后处理阶段（CPU）
    gelu_postprocessing(input, preprocessed, output, total_elements);
    
    // 释放协处理器内存
    coprocessor_free(preprocessed);
}

// 带残差连接的批量GELU激活函数（使用NPU）
void batch_gelu_with_residual(float* input, float* residual, float* output,
                             int batch_size, int channels, int height, int width) {
    
    int total_elements = batch_size * channels * height * width;
    
    // 使用协处理器内存分配
    float* preprocessed = (float*)coprocessor_alloc(total_elements * sizeof(float));
    float* gelu_result = (float*)coprocessor_alloc(total_elements * sizeof(float));
    
    // 预处理阶段（CPU）
    gelu_preprocessing(input, preprocessed, total_elements);
    
    // 使用NPU进行tanh计算
    // npu_tanh(preprocessed, preprocessed, total_elements);
    
    // 同步协处理器
    coprocessor_sync();
    
    // 计算GELU结果（CPU）
    for (int i = 0; i < total_elements; i++) {
        float x = input[i];
        float tanh_result = tanh(preprocessed[i]);
        gelu_result[i] = 0.5f * x * (1.0f + tanh_result);
    }
    
    // 使用NPU进行矩阵加法（残差连接）
    // 假设有一个npu_add函数可用
    // npu_add(output, gelu_result, residual, total_elements);
    
    // 同步协处理器
    coprocessor_sync();
    
    // 手动实现残差连接（CPU）
    for (int i = 0; i < total_elements; i++) {
        output[i] = gelu_result[i] + residual[i];
    }
    
    // 释放协处理器内存
    coprocessor_free(preprocessed);
    coprocessor_free(gelu_result);
}

// 测试函数
int main() {
    // 定义参数
    int batch_size = 2;
    int channels = 64;
    int height = 16;
    int width = 16;
    
    int total_elements = batch_size * channels * height * width;
    
    // 使用协处理器内存分配
    float* input = (float*)coprocessor_alloc(total_elements * sizeof(float));
    float* residual = (float*)coprocessor_alloc(total_elements * sizeof(float));
    float* output = (float*)coprocessor_alloc(total_elements * sizeof(float));
    float* output_with_residual = (float*)coprocessor_alloc(total_elements * sizeof(float));
    
    // 初始化输入数据
    for (int i = 0; i < total_elements; i++) {
        input[i] = -2.0f + 4.0f * (float)rand() / RAND_MAX;
        residual[i] = -1.0f + 2.0f * (float)rand() / RAND_MAX;
    }
    
    // 执行批量GELU激活
    batch_gelu_forward(input, output, batch_size, channels, height, width);
    
    // 执行带残差连接的批量GELU激活
    batch_gelu_with_residual(input, residual, output_with_residual, 
                            batch_size, channels, height, width);
    
    // 输出结果示例
    printf("批量GELU激活函数测试完成\n");
    printf("批次大小: %d, 通道数: %d, 高度: %d, 宽度: %d\n", 
           batch_size, channels, height, width);
    printf("总元素数: %d\n", total_elements);
    
    printf("\n前10个元素的结果:\n");
    printf("索引\t输入值\t\tGELU输出\t残差值\t\tGELU+残差\n");
    for (int i = 0; i < 10; i++) {
        printf("%d\t%.4f\t\t%.6f\t\t%.4f\t\t%.6f\n", 
               i, input[i], output[i], residual[i], output_with_residual[i]);
    }
    
    // 验证残差连接
    printf("\n残差连接验证:\n");
    for (int i = 0; i < 5; i++) {
        float expected = output[i] + residual[i];
        float actual = output_with_residual[i];
        float diff = fabsf(expected - actual);
        printf("元素%d: 期望值=%.6f, 实际值=%.6f, 差异=%.8f\n", 
               i, expected, actual, diff);
    }
    
    // 释放协处理器内存
    coprocessor_free(input);
    coprocessor_free(residual);
    coprocessor_free(output);
    coprocessor_free(output_with_residual);
    
    return 0;
}