#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// 包含NPU运行时
#include "data/output_20250820_193335/npu_runtime.h"

void coprocessor_sync() {}
void* coprocessor_alloc(size_t size) { return malloc(size); }
void coprocessor_free(void* ptr) { free(ptr); }

// 手动深度卷积实现
void manual_depthwise_conv(float* input, float* depthwise_weight, float* output,
                          int batch_size, int in_channels, int height, int width,
                          int kernel_size, int stride, int padding) {
    
    int out_height = (height + 2 * padding - kernel_size) / stride + 1;
    int out_width = (width + 2 * padding - kernel_size) / stride + 1;
    
    printf("手动深度卷积:\n");
    printf("输入: %dx%dx%dx%d\n", batch_size, in_channels, height, width);
    printf("输出: %dx%dx%dx%d\n", batch_size, in_channels, out_height, out_width);
    
    for (int b = 0; b < batch_size; b++) {
        for (int c = 0; c < in_channels; c++) {
            for (int oh = 0; oh < out_height; oh++) {
                for (int ow = 0; ow < out_width; ow++) {
                    
                    float sum = 0.0f;
                    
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
                    
                    int output_idx = b * in_channels * out_height * out_width + 
                                   c * out_height * out_width + oh * out_width + ow;
                    output[output_idx] = sum;
                }
            }
        }
    }
}

// NPU深度卷积实现
void npu_depthwise_conv(float* input, float* depthwise_weight, float* output,
                       int batch_size, int in_channels, int height, int width,
                       int kernel_size, int stride, int padding) {
    
    int out_height = (height + 2 * padding - kernel_size) / stride + 1;
    int out_width = (width + 2 * padding - kernel_size) / stride + 1;
    
    printf("NPU深度卷积:\n");
    printf("输入: %dx%dx%dx%d\n", batch_size, in_channels, height, width);
    printf("输出: %dx%dx%dx%d\n", batch_size, in_channels, out_height, out_width);
    
    // 为深度卷积重新排列权重：从 [in_channels, K, K] 转换为 [in_channels, in_channels, K, K]
    float* npu_depthwise_weight = (float*)malloc(in_channels * in_channels * kernel_size * kernel_size * sizeof(float));
    memset(npu_depthwise_weight, 0, in_channels * in_channels * kernel_size * kernel_size * sizeof(float));
    
    printf("原始深度权重 [%d, %d, %d]:\n", in_channels, kernel_size, kernel_size);
    for (int c = 0; c < in_channels; c++) {
        printf("通道 %d: ", c);
        for (int kh = 0; kh < kernel_size; kh++) {
            for (int kw = 0; kw < kernel_size; kw++) {
                int idx = c * kernel_size * kernel_size + kh * kernel_size + kw;
                printf("%.1f ", depthwise_weight[idx]);
            }
        }
        printf("\n");
    }
    
    // 重新排列深度卷积权重
    for (int c = 0; c < in_channels; c++) {
        for (int kh = 0; kh < kernel_size; kh++) {
            for (int kw = 0; kw < kernel_size; kw++) {
                int src_idx = c * kernel_size * kernel_size + kh * kernel_size + kw;
                int dst_idx = c * in_channels * kernel_size * kernel_size + 
                             c * kernel_size * kernel_size + kh * kernel_size + kw;
                npu_depthwise_weight[dst_idx] = depthwise_weight[src_idx];
            }
        }
    }
    
    printf("NPU深度权重 [%d, %d, %d, %d] (只显示非零元素):\n", in_channels, in_channels, kernel_size, kernel_size);
    for (int oc = 0; oc < in_channels; oc++) {
        for (int ic = 0; ic < in_channels; ic++) {
            if (oc == ic) {  // 只有对角线元素非零
                printf("权重[%d][%d]: ", oc, ic);
                for (int kh = 0; kh < kernel_size; kh++) {
                    for (int kw = 0; kw < kernel_size; kw++) {
                        int idx = oc * in_channels * kernel_size * kernel_size + 
                                 ic * kernel_size * kernel_size + kh * kernel_size + kw;
                        printf("%.1f ", npu_depthwise_weight[idx]);
                    }
                }
                printf("\n");
            }
        }
    }
    
    // 使用NPU卷积
    npu_conv_with_padding(output, input, npu_depthwise_weight, 
                         batch_size, in_channels, height, width, 
                         in_channels, kernel_size, kernel_size, padding, stride);
    
    free(npu_depthwise_weight);
}

int main() {
    // 简单测试
    int batch_size = 1;
    int in_channels = 2;
    int height = 3, width = 3;
    int kernel_size = 2;
    int stride = 1;
    int padding = 0;  // 无padding，简化调试
    
    int out_height = (height + 2 * padding - kernel_size) / stride + 1;
    int out_width = (width + 2 * padding - kernel_size) / stride + 1;
    
    printf("测试参数:\n");
    printf("输入: %dx%dx%dx%d\n", batch_size, in_channels, height, width);
    printf("输出: %dx%dx%dx%d\n", batch_size, in_channels, out_height, out_width);
    printf("卷积核: %dx%d, stride: %d, padding: %d\n\n", kernel_size, kernel_size, stride, padding);
    
    // 分配内存
    float* input = (float*)malloc(batch_size * in_channels * height * width * sizeof(float));
    float* depthwise_weight = (float*)malloc(in_channels * kernel_size * kernel_size * sizeof(float));
    float* output1 = (float*)calloc(batch_size * in_channels * out_height * out_width, sizeof(float));
    float* output2 = (float*)calloc(batch_size * in_channels * out_height * out_width, sizeof(float));
    
    // 初始化简单数据
    printf("输入数据:\n");
    for (int i = 0; i < batch_size * in_channels * height * width; i++) {
        input[i] = i + 1;
        printf("input[%d] = %.1f\n", i, input[i]);
    }
    
    printf("\n深度权重:\n");
    for (int i = 0; i < in_channels * kernel_size * kernel_size; i++) {
        depthwise_weight[i] = 0.1f * (i + 1);
        printf("weight[%d] = %.1f\n", i, depthwise_weight[i]);
    }
    
    // 执行手动深度卷积
    printf("\n");
    manual_depthwise_conv(input, depthwise_weight, output1,
                         batch_size, in_channels, height, width,
                         kernel_size, stride, padding);
    
    // 执行NPU深度卷积
    printf("\n");
    npu_depthwise_conv(input, depthwise_weight, output2,
                      batch_size, in_channels, height, width,
                      kernel_size, stride, padding);
    
    // 比较结果
    printf("\n结果比较:\n");
    printf("位置    手动实现        NPU实现         差值\n");
    printf("--------------------------------------------\n");
    
    size_t output_size = batch_size * in_channels * out_height * out_width;
    for (int i = 0; i < output_size; i++) {
        float diff = fabs(output1[i] - output2[i]);
        printf("%-6d  %12.6f  %12.6f  %12.6f\n", i, output1[i], output2[i], diff);
    }
    
    // 释放内存
    free(input);
    free(depthwise_weight);
    free(output1);
    free(output2);
    
    return 0;
}
