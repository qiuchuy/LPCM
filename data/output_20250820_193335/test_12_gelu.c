// File: test_12_gelu.c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "npu_runtime.h"
#include "coprocessor_runtime.h"

// 批量GELU激活函数实现 - 替换为NPU调用
void batch_gelu_forward(float* input, float* output, 
                        int batch_size, int channels, int height, int width) {
    
    int total_elements = batch_size * channels * height * width;
    
    // 使用NPU进行GELU激活计算
    // 注意：由于NPU模板中没有直接的GELU算子，这里需要重新设计计算流程
    // 当前实现保持CPU版本作为fallback
    for (int i = 0; i < total_elements; i++) {
        float x = input[i];
        
        // GELU激活函数
        const float sqrt_2_pi = 0.7978845608f;
        const float coef = 0.044715f;
        
        float x_cubed = x * x * x;
        float inner = sqrt_2_pi * (x + coef * x_cubed);
        float tanh_result = tanh(inner);
        
        output[i] = 0.5f * x * (1.0f + tanh_result);
    }
}

// 带残差连接的批量GELU激活函数
void batch_gelu_with_residual(float* input, float* residual, float* output,
                             int batch_size, int channels, int height, int width) {
    
    int total_elements = batch_size * channels * height * width;
    
    // 对每个元素应用GELU激活并添加残差连接
    for (int i = 0; i < total_elements; i++) {
        float x = input[i];
        float res = residual[i];
        
        // GELU激活函数
        const float sqrt_2_pi = 0.7978845608f;
        const float coef = 0.044715f;
        
        float x_cubed = x * x * x;
        float inner = sqrt_2_pi * (x + coef * x_cubed);
        float tanh_result = tanh(inner);
        
        float gelu_result = 0.5f * x * (1.0f + tanh_result);
        
        // 添加残差连接
        output[i] = gelu_result + res;
    }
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
    
    // 同步协处理器
    coprocessor_sync();
    
    // 执行带残差连接的批量GELU激活
    batch_gelu_with_residual(input, residual, output_with_residual, 
                            batch_size, channels, height, width);
    
    // 同步协处理器
    coprocessor_sync();
    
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