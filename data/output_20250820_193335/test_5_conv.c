// File: test_5_conv.c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "npu_runtime.h"
#include "coprocessor_runtime.h"

// 深度可分离卷积算子实现（使用NPU）
void depthwise_separable_conv2d(float* input, float* depthwise_weight, float* pointwise_weight,
                                float* depthwise_bias, float* pointwise_bias, float* output,
                                int batch_size, int in_channels, int out_channels,
                                int height, int width, int kernel_size, int stride, int padding) {
    
    int out_height = (height + 2 * padding - kernel_size) / stride + 1;
    int out_width = (width + 2 * padding - kernel_size) / stride + 1;
    
    // 分配中间结果内存（使用协处理器内存）
    float* depthwise_output = (float*)coprocessor_alloc(batch_size * in_channels * out_height * out_width * sizeof(float));
    
    // 第一步：深度卷积（使用NPU卷积算子）
    npu_conv(depthwise_output, input, depthwise_weight, batch_size, in_channels, height, width, 
             in_channels, kernel_size, kernel_size);
    
    // 同步协处理器
    coprocessor_sync();
    
    // 添加深度卷积偏置（在CPU上执行）
    if (depthwise_bias != NULL) {
        for (int b = 0; b < batch_size; b++) {
            for (int c = 0; c < in_channels; c++) {
                for (int oh = 0; oh < out_height; oh++) {
                    for (int ow = 0; ow < out_width; ow++) {
                        int idx = b * in_channels * out_height * out_width + 
                                 c * out_height * out_width + oh * out_width + ow;
                        depthwise_output[idx] += depthwise_bias[c];
                    }
                }
            }
        }
    }
    
    // 第二步：逐点卷积（1x1卷积，使用NPU全连接算子）
    // 将4D张量重塑为2D矩阵进行逐点卷积
    npu_fc(output, depthwise_output, pointwise_weight, batch_size * out_height * out_width, 
           in_channels, out_channels);
    
    // 同步协处理器
    coprocessor_sync();
    
    // 添加逐点卷积偏置（在CPU上执行）
    if (pointwise_bias != NULL) {
        for (int b = 0; b < batch_size; b++) {
            for (int oc = 0; oc < out_channels; oc++) {
                for (int oh = 0; oh < out_height; oh++) {
                    for (int ow = 0; ow < out_width; ow++) {
                        int idx = b * out_channels * out_height * out_width + 
                                 oc * out_height * out_width + oh * out_width + ow;
                        output[idx] += pointwise_bias[oc];
                    }
                }
            }
        }
    }
    
    // 释放中间结果内存（使用协处理器内存释放）
    coprocessor_free(depthwise_output);
}

// 测试函数
int main() {
    // 定义参数
    int batch_size = 1;
    int in_channels = 32;
    int out_channels = 64;
    int height = 16, width = 16;
    int kernel_size = 3;
    int stride = 1;
    int padding = 1;
    
    int out_height = (height + 2 * padding - kernel_size) / stride + 1;
    int out_width = (width + 2 * padding - kernel_size) / stride + 1;
    
    // 分配内存（使用协处理器内存分配）
    float* input = (float*)coprocessor_alloc(batch_size * in_channels * height * width * sizeof(float));
    float* depthwise_weight = (float*)coprocessor_alloc(in_channels * kernel_size * kernel_size * sizeof(float));
    float* pointwise_weight = (float*)coprocessor_alloc(out_channels * in_channels * sizeof(float));
    float* depthwise_bias = (float*)coprocessor_alloc(in_channels * sizeof(float));
    float* pointwise_bias = (float*)coprocessor_alloc(out_channels * sizeof(float));
    float* output = (float*)coprocessor_alloc(batch_size * out_channels * out_height * out_width * sizeof(float));
    
    // 初始化输入数据
    for (int i = 0; i < batch_size * in_channels * height * width; i++) {
        input[i] = (float)rand() / RAND_MAX;
    }
    
    // 初始化深度卷积权重
    for (int i = 0; i < in_channels * kernel_size * kernel_size; i++) {
        depthwise_weight[i] = (float)rand() / RAND_MAX;
    }
    
    // 初始化逐点卷积权重
    for (int i = 0; i < out_channels * in_channels; i++) {
        pointwise_weight[i] = (float)rand() / RAND_MAX;
    }
    
    // 初始化偏置
    for (int i = 0; i < in_channels; i++) {
        depthwise_bias[i] = (float)rand() / RAND_MAX;
    }
    for (int i = 0; i < out_channels; i++) {
        pointwise_bias[i] = (float)rand() / RAND_MAX;
    }
    
    // 执行深度可分离卷积运算
    depthwise_separable_conv2d(input, depthwise_weight, pointwise_weight,
                               depthwise_bias, pointwise_bias, output,
                               batch_size, in_channels, out_channels,
                               height, width, kernel_size, stride, padding);
    
    // 输出结果示例
    printf("深度可分离卷积运算完成: %dx%dx%dx%d -> %dx%dx%dx%d\n", 
           batch_size, in_channels, height, width,
           batch_size, out_channels, out_height, out_width);
    printf("输出特征图的前5个元素: ");
    for (int i = 0; i < 5; i++) {
        printf("%.6f ", output[i]);
    }
    printf("\n");
    
    // 释放内存（使用协处理器内存释放）
    coprocessor_free(input);
    coprocessor_free(depthwise_weight);
    coprocessor_free(pointwise_weight);
    coprocessor_free(depthwise_bias);
    coprocessor_free(pointwise_bias);
    coprocessor_free(output);
    
    return 0;
}