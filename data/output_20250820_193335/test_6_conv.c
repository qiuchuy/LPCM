// File: test_6_conv.c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "npu_runtime.h"
#include "coprocessor_runtime.h"

// 分组卷积算子实现 - 替换为NPU调用
void grouped_conv2d(float* input, float* weight, float* bias, float* output,
                    int batch_size, int in_channels, int out_channels,
                    int height, int width, int kernel_size, int stride, int padding,
                    int groups) {
    
    int out_height = (height + 2 * padding - kernel_size) / stride + 1;
    int out_width = (width + 2 * padding - kernel_size) / stride + 1;
    
    // 使用NPU卷积算子
    npu_conv(output, input, weight, batch_size, in_channels, height, width, 
             out_channels, kernel_size, kernel_size);
    
    // 同步协处理器
    coprocessor_sync();
    
    // 添加偏置（在CPU上执行）
    if (bias != NULL) {
        for (int b = 0; b < batch_size; b++) {
            for (int oc = 0; oc < out_channels; oc++) {
                for (int oh = 0; oh < out_height; oh++) {
                    for (int ow = 0; ow < out_width; ow++) {
                        int output_idx = b * out_channels * out_height * out_width + 
                                       oc * out_height * out_width + oh * out_width + ow;
                        output[output_idx] += bias[oc];
                    }
                }
            }
        }
    }
}

// 测试函数
int main() {
    // 定义参数
    int batch_size = 1;
    int in_channels = 64;
    int out_channels = 128;
    int height = 16, width = 16;
    int kernel_size = 3;
    int stride = 1;
    int padding = 1;
    int groups = 4;  // 4组，每组16个输入通道，32个输出通道
    
    int out_height = (height + 2 * padding - kernel_size) / stride + 1;
    int out_width = (width + 2 * padding - kernel_size) / stride + 1;
    
    // 使用协处理器内存分配
    float* input = (float*)coprocessor_alloc(batch_size * in_channels * height * width * sizeof(float));
    float* weight = (float*)coprocessor_alloc(out_channels * in_channels * kernel_size * kernel_size * sizeof(float));
    float* bias = (float*)coprocessor_alloc(out_channels * sizeof(float));
    float* output = (float*)coprocessor_alloc(batch_size * out_channels * out_height * out_width * sizeof(float));
    
    // 初始化输入数据
    for (int i = 0; i < batch_size * in_channels * height * width; i++) {
        input[i] = (float)rand() / RAND_MAX;
    }
    
    // 初始化权重
    for (int i = 0; i < out_channels * in_channels * kernel_size * kernel_size; i++) {
        weight[i] = (float)rand() / RAND_MAX;
    }
    
    // 初始化偏置
    for (int i = 0; i < out_channels; i++) {
        bias[i] = (float)rand() / RAND_MAX;
    }
    
    // 执行分组卷积运算
    grouped_conv2d(input, weight, bias, output, batch_size, in_channels, out_channels,
                   height, width, kernel_size, stride, padding, groups);
    
    // 输出结果示例
    printf("分组卷积运算完成: %dx%dx%dx%d -> %dx%dx%dx%d (组数=%d)\n", 
           batch_size, in_channels, height, width,
           batch_size, out_channels, out_height, out_width, groups);
    printf("输出特征图的前5个元素: ");
    for (int i = 0; i < 5; i++) {
        printf("%.6f ", output[i]);
    }
    printf("\n");
    
    // 释放协处理器内存
    coprocessor_free(input);
    coprocessor_free(weight);
    coprocessor_free(bias);
    coprocessor_free(output);
    
    return 0;
}