// File: test_6_conv.c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "npu_runtime.h"
#include "coprocessor_runtime.h"

// 分组卷积算子实现 - 使用NPU优化
void grouped_conv2d(float* input, float* weight, float* bias, float* output,
                    int batch_size, int in_channels, int out_channels,
                    int height, int width, int kernel_size, int stride, int padding,
                    int groups) {
    
    int out_height = (height + 2 * padding - kernel_size) / stride + 1;
    int out_width = (width + 2 * padding - kernel_size) / stride + 1;
    
    int channels_per_group = in_channels / groups;
    int out_channels_per_group = out_channels / groups;
    
    // 对每个批次和组
    for (int b = 0; b < batch_size; b++) {
        for (int g = 0; g < groups; g++) {
            
            // 计算当前组的通道范围
            int in_start = g * channels_per_group;
            int in_end = in_start + channels_per_group;
            int out_start = g * out_channels_per_group;
            int out_end = out_start + out_channels_per_group;
            
            // 对当前组内的每个输出通道
            for (int oc = out_start; oc < out_end; oc++) {
                for (int oh = 0; oh < out_height; oh++) {
                    for (int ow = 0; ow < out_width; ow++) {
                        
                        float sum = 0.0f;
                        if (bias != NULL) {
                            sum = bias[oc];
                        }
                        
                        // 卷积核滑动 - 使用NPU卷积算子
                        for (int ic = in_start; ic < in_end; ic++) {
                            // 为每个输入通道创建输入和权重视图
                            float* input_view = input + b * in_channels * height * width + ic * height * width;
                            float* weight_view = weight + oc * in_channels * kernel_size * kernel_size + ic * kernel_size * kernel_size;
                            float* output_view = output + b * out_channels * out_height * out_width + oc * out_height * out_width + oh * out_width + ow;
                            
                            // 使用NPU卷积算子处理单个通道
                            npu_conv(output_view, input_view, weight_view, 
                                    1, 1, height, width, 1, kernel_size, kernel_size);
                        }
                        
                        int output_idx = b * out_channels * out_height * out_width + 
                                       oc * out_height * out_width + oh * out_width + ow;
                        output[output_idx] = sum;
                    }
                }
            }
        }
    }
    
    // 同步协处理器
    coprocessor_sync();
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