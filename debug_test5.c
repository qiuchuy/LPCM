#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// 包含NPU运行时
#include "data/output_20250820_193335/npu_runtime.h"

// 协处理器运行时的简单模拟
void coprocessor_sync() {}
void* coprocessor_alloc(size_t size) { return malloc(size); }
void coprocessor_free(void* ptr) { free(ptr); }

// NPU版本的深度可分离卷积
void depthwise_separable_conv2d_npu(float* input, float* depthwise_weight, float* pointwise_weight,
                                    float* depthwise_bias, float* pointwise_bias, float* output,
                                    int batch_size, int in_channels, int out_channels,
                                    int height, int width, int kernel_size, int stride, int padding) {
    
    int out_height = (height + 2 * padding - kernel_size) / stride + 1;
    int out_width = (width + 2 * padding - kernel_size) / stride + 1;
    
    // 分配中间结果内存
    float* depthwise_output = (float*)coprocessor_alloc(batch_size * in_channels * out_height * out_width * sizeof(float));
    
    printf("NPU版本 - 深度卷积输入尺寸: %dx%dx%dx%d\n", batch_size, in_channels, height, width);
    printf("NPU版本 - 深度卷积输出尺寸: %dx%dx%dx%d\n", batch_size, in_channels, out_height, out_width);
    
    // 第一步：深度卷积（使用旧的NPU卷积算子，没有padding）
    npu_conv(depthwise_output, input, depthwise_weight, batch_size, in_channels, height, width, 
             in_channels, kernel_size, kernel_size);
    
    printf("NPU版本 - 深度卷积完成，实际输出尺寸可能不匹配\n");
    
    coprocessor_sync();
    
    // 添加深度卷积偏置
    if (depthwise_bias != NULL) {
        // 注意：这里的循环假设输出尺寸是 out_height x out_width，但实际可能不是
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
    
    // 第二步：逐点卷积（使用NPU全连接算子）
    npu_fc(output, depthwise_output, pointwise_weight, batch_size * out_height * out_width, 
           in_channels, out_channels);
    
    coprocessor_sync();
    
    // 添加逐点卷积偏置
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
    
    coprocessor_free(depthwise_output);
}

// 原始版本的深度可分离卷积
void depthwise_separable_conv2d_original(float* input, float* depthwise_weight, float* pointwise_weight,
                                        float* depthwise_bias, float* pointwise_bias, float* output,
                                        int batch_size, int in_channels, int out_channels,
                                        int height, int width, int kernel_size, int stride, int padding) {
    
    int out_height = (height + 2 * padding - kernel_size) / stride + 1;
    int out_width = (width + 2 * padding - kernel_size) / stride + 1;
    
    printf("原始版本 - 深度卷积输入尺寸: %dx%dx%dx%d\n", batch_size, in_channels, height, width);
    printf("原始版本 - 深度卷积输出尺寸: %dx%dx%dx%d\n", batch_size, in_channels, out_height, out_width);
    
    // 分配中间结果内存
    float* depthwise_output = (float*)malloc(batch_size * in_channels * out_height * out_width * sizeof(float));
    
    // 第一步：深度卷积
    for (int b = 0; b < batch_size; b++) {
        for (int c = 0; c < in_channels; c++) {
            for (int oh = 0; oh < out_height; oh++) {
                for (int ow = 0; ow < out_width; ow++) {
                    
                    float sum = 0.0f;
                    if (depthwise_bias != NULL) {
                        sum = depthwise_bias[c];
                    }
                    
                    // 深度卷积核滑动
                    for (int kh = 0; kh < kernel_size; kh++) {
                        for (int kw = 0; kw < kernel_size; kw++) {
                            
                            int ih = oh * stride + kh - padding;
                            int iw = ow * stride + kw - padding;
                            
                            // 边界检查
                            if (ih >= 0 && ih < height && iw >= 0 && iw < width) {
                                int input_idx = b * in_channels * height * width + 
                                              c * height * width + ih * width + iw;
                                int weight_idx = c * kernel_size * kernel_size + kh * kernel_size + kw;
                                
                                sum += input[input_idx] * depthwise_weight[weight_idx];
                            }
                        }
                    }
                    
                    int depthwise_idx = b * in_channels * out_height * out_width + 
                                      c * out_height * out_width + oh * out_width + ow;
                    depthwise_output[depthwise_idx] = sum;
                }
            }
        }
    }
    
    // 第二步：逐点卷积（1x1卷积）
    for (int b = 0; b < batch_size; b++) {
        for (int oc = 0; oc < out_channels; oc++) {
            for (int oh = 0; oh < out_height; oh++) {
                for (int ow = 0; ow < out_width; ow++) {
                    
                    float sum = 0.0f;
                    if (pointwise_bias != NULL) {
                        sum = pointwise_bias[oc];
                    }
                    
                    // 逐点卷积
                    for (int ic = 0; ic < in_channels; ic++) {
                        int depthwise_idx = b * in_channels * out_height * out_width + 
                                          ic * out_height * out_width + oh * out_width + ow;
                        int weight_idx = oc * in_channels + ic;
                        
                        sum += depthwise_output[depthwise_idx] * pointwise_weight[weight_idx];
                    }
                    
                    int output_idx = b * out_channels * out_height * out_width + 
                                   oc * out_height * out_width + oh * out_width + ow;
                    output[output_idx] = sum;
                }
            }
        }
    }
    
    free(depthwise_output);
}

int main() {
    // 简单测试参数
    int batch_size = 1;
    int in_channels = 2;
    int out_channels = 3;
    int height = 4, width = 4;
    int kernel_size = 3;
    int stride = 1;
    int padding = 1;
    
    int out_height = (height + 2 * padding - kernel_size) / stride + 1;
    int out_width = (width + 2 * padding - kernel_size) / stride + 1;
    
    printf("测试参数:\n");
    printf("输入: %dx%dx%dx%d\n", batch_size, in_channels, height, width);
    printf("输出: %dx%dx%dx%d\n", batch_size, out_channels, out_height, out_width);
    printf("卷积核: %dx%d, stride: %d, padding: %d\n\n", kernel_size, kernel_size, stride, padding);
    
    // 分配内存
    size_t input_size = batch_size * in_channels * height * width;
    size_t depthwise_weight_size = in_channels * kernel_size * kernel_size;
    size_t pointwise_weight_size = out_channels * in_channels;
    size_t output_size = batch_size * out_channels * out_height * out_width;
    
    float* input = (float*)calloc(input_size, sizeof(float));
    float* depthwise_weight = (float*)calloc(depthwise_weight_size, sizeof(float));
    float* pointwise_weight = (float*)calloc(pointwise_weight_size, sizeof(float));
    float* depthwise_bias = (float*)calloc(in_channels, sizeof(float));
    float* pointwise_bias = (float*)calloc(out_channels, sizeof(float));
    float* output1 = (float*)calloc(output_size, sizeof(float));
    float* output2 = (float*)calloc(output_size, sizeof(float));
    
    // 初始化简单数据
    for (int i = 0; i < input_size; i++) {
        input[i] = i + 1;
    }
    
    for (int i = 0; i < depthwise_weight_size; i++) {
        depthwise_weight[i] = 0.1f * (i + 1);
    }
    
    for (int i = 0; i < pointwise_weight_size; i++) {
        pointwise_weight[i] = 0.1f * (i + 1);
    }
    
    printf("执行原始版本...\n");
    depthwise_separable_conv2d_original(input, depthwise_weight, pointwise_weight,
                                       depthwise_bias, pointwise_bias, output1,
                                       batch_size, in_channels, out_channels,
                                       height, width, kernel_size, stride, padding);
    
    printf("\n执行NPU版本...\n");
    // 注意：这可能会因为尺寸不匹配而出错
    depthwise_separable_conv2d_npu(input, depthwise_weight, pointwise_weight,
                                   depthwise_bias, pointwise_bias, output2,
                                   batch_size, in_channels, out_channels,
                                   height, width, kernel_size, stride, padding);
    
    printf("\n结果比较:\n");
    printf("位置    原始版本        NPU版本         差值\n");
    printf("--------------------------------------------\n");
    
    for (int i = 0; i < 6 && i < output_size; i++) {
        float diff = fabs(output1[i] - output2[i]);
        printf("%-6d  %12.6f  %12.6f  %12.6f\n", i, output1[i], output2[i], diff);
    }
    
    // 释放内存
    free(input);
    free(depthwise_weight);
    free(pointwise_weight);
    free(depthwise_bias);
    free(pointwise_bias);
    free(output1);
    free(output2);
    
    return 0;
}
