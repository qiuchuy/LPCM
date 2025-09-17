#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// 包含修复后的NPU运行时
#include "data/output_20250820_193335/npu_runtime.h"

// 协处理器运行时的简单模拟
void coprocessor_sync() {}
void* coprocessor_alloc(size_t size) { return malloc(size); }
void coprocessor_free(void* ptr) { free(ptr); }

// 修复后的NPU版本深度可分离卷积
void depthwise_separable_conv2d_npu_fixed(float* input, float* depthwise_weight, float* pointwise_weight,
                                          float* depthwise_bias, float* pointwise_bias, float* output,
                                          int batch_size, int in_channels, int out_channels,
                                          int height, int width, int kernel_size, int stride, int padding) {
    
    int out_height = (height + 2 * padding - kernel_size) / stride + 1;
    int out_width = (width + 2 * padding - kernel_size) / stride + 1;
    
    // 分配中间结果内存
    float* depthwise_output = (float*)coprocessor_alloc(batch_size * in_channels * out_height * out_width * sizeof(float));
    
    // 为深度卷积重新排列权重：从 [in_channels, K, K] 转换为 [in_channels, in_channels, K, K]
    float* npu_depthwise_weight = (float*)coprocessor_alloc(in_channels * in_channels * kernel_size * kernel_size * sizeof(float));
    memset(npu_depthwise_weight, 0, in_channels * in_channels * kernel_size * kernel_size * sizeof(float));
    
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
    
    // 第一步：深度卷积（使用NPU卷积算子，带padding支持）
    npu_conv_with_padding(depthwise_output, input, npu_depthwise_weight, 
                         batch_size, in_channels, height, width, 
                         in_channels, kernel_size, kernel_size, padding, stride);
    
    coprocessor_sync();
    
    // 添加深度卷积偏置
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
    
    // 第二步：逐点卷积（转置权重以匹配npu_fc的期望）
    float* transposed_pointwise_weight = (float*)coprocessor_alloc(in_channels * out_channels * sizeof(float));
    for (int oc = 0; oc < out_channels; oc++) {
        for (int ic = 0; ic < in_channels; ic++) {
            int src_idx = oc * in_channels + ic;  // [out_channels, in_channels]
            int dst_idx = ic * out_channels + oc; // [in_channels, out_channels]
            transposed_pointwise_weight[dst_idx] = pointwise_weight[src_idx];
        }
    }
    
    // 重新排列深度卷积输出以适配NPU FC的输入格式
    float* reshaped_input = (float*)coprocessor_alloc(batch_size * out_height * out_width * in_channels * sizeof(float));
    for (int b = 0; b < batch_size; b++) {
        for (int oh = 0; oh < out_height; oh++) {
            for (int ow = 0; ow < out_width; ow++) {
                for (int ic = 0; ic < in_channels; ic++) {
                    int src_idx = b * in_channels * out_height * out_width + 
                                 ic * out_height * out_width + oh * out_width + ow;
                    int spatial_idx = b * out_height * out_width + oh * out_width + ow;
                    int dst_idx = spatial_idx * in_channels + ic;
                    reshaped_input[dst_idx] = depthwise_output[src_idx];
                }
            }
        }
    }
    
    // 分配临时输出内存用于NPU FC
    float* temp_output = (float*)coprocessor_alloc(batch_size * out_height * out_width * out_channels * sizeof(float));
    memset(temp_output, 0, batch_size * out_height * out_width * out_channels * sizeof(float));
    
    npu_fc(temp_output, reshaped_input, transposed_pointwise_weight, 
           batch_size * out_height * out_width, out_channels, in_channels);
    
    // 重新排列输出：从 [N, C] 转换为 [batch, out_channels, height, width]
    for (int b = 0; b < batch_size; b++) {
        for (int oh = 0; oh < out_height; oh++) {
            for (int ow = 0; ow < out_width; ow++) {
                for (int oc = 0; oc < out_channels; oc++) {
                    int spatial_idx = b * out_height * out_width + oh * out_width + ow;
                    int npu_idx = spatial_idx * out_channels + oc;
                    int expected_idx = b * out_channels * out_height * out_width + 
                                      oc * out_height * out_width + oh * out_width + ow;
                    output[expected_idx] = temp_output[npu_idx];
                }
            }
        }
    }
    
    coprocessor_free(reshaped_input);
    coprocessor_free(temp_output);
    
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
    coprocessor_free(npu_depthwise_weight);
    coprocessor_free(transposed_pointwise_weight);
}

// 原始版本的深度可分离卷积
void depthwise_separable_conv2d_original(float* input, float* depthwise_weight, float* pointwise_weight,
                                        float* depthwise_bias, float* pointwise_bias, float* output,
                                        int batch_size, int in_channels, int out_channels,
                                        int height, int width, int kernel_size, int stride, int padding) {
    
    int out_height = (height + 2 * padding - kernel_size) / stride + 1;
    int out_width = (width + 2 * padding - kernel_size) / stride + 1;
    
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
    // 测试参数
    int batch_size = 1;
    int in_channels = 3;
    int out_channels = 4;
    int height = 4, width = 4;
    int kernel_size = 3;
    int stride = 1;
    int padding = 1;
    
    int out_height = (height + 2 * padding - kernel_size) / stride + 1;
    int out_width = (width + 2 * padding - kernel_size) / stride + 1;
    
    printf("测试参数:\n");
    printf("输入尺寸: %dx%dx%dx%d\n", batch_size, in_channels, height, width);
    printf("输出尺寸: %dx%dx%dx%d\n", batch_size, out_channels, out_height, out_width);
    printf("卷积核: %dx%d, stride: %d, padding: %d\n\n", kernel_size, kernel_size, stride, padding);
    
    // 分配内存
    size_t input_size = batch_size * in_channels * height * width;
    size_t depthwise_weight_size = in_channels * kernel_size * kernel_size;
    size_t pointwise_weight_size = out_channels * in_channels;
    size_t output_size = batch_size * out_channels * out_height * out_width;
    
    float* input = (float*)malloc(input_size * sizeof(float));
    float* depthwise_weight = (float*)malloc(depthwise_weight_size * sizeof(float));
    float* pointwise_weight = (float*)malloc(pointwise_weight_size * sizeof(float));
    float* depthwise_bias = (float*)malloc(in_channels * sizeof(float));
    float* pointwise_bias = (float*)malloc(out_channels * sizeof(float));
    float* output1 = (float*)calloc(output_size, sizeof(float));
    float* output2 = (float*)calloc(output_size, sizeof(float));
    
    // 初始化数据（使用固定种子确保可重复）
    srand(42);
    for (int i = 0; i < input_size; i++) {
        input[i] = (float)(rand() % 10) / 10.0f;
    }
    
    for (int i = 0; i < depthwise_weight_size; i++) {
        depthwise_weight[i] = (float)(rand() % 10) / 10.0f;
    }
    
    for (int i = 0; i < pointwise_weight_size; i++) {
        pointwise_weight[i] = (float)(rand() % 10) / 10.0f;
    }
    
    for (int i = 0; i < in_channels; i++) {
        depthwise_bias[i] = (float)(rand() % 10) / 10.0f;
    }
    
    for (int i = 0; i < out_channels; i++) {
        pointwise_bias[i] = (float)(rand() % 10) / 10.0f;
    }
    
    // 执行原始版本
    depthwise_separable_conv2d_original(input, depthwise_weight, pointwise_weight,
                                       depthwise_bias, pointwise_bias, output1,
                                       batch_size, in_channels, out_channels,
                                       height, width, kernel_size, stride, padding);
    
    // 执行修复后的NPU版本
    depthwise_separable_conv2d_npu_fixed(input, depthwise_weight, pointwise_weight,
                                        depthwise_bias, pointwise_bias, output2,
                                        batch_size, in_channels, out_channels,
                                        height, width, kernel_size, stride, padding);
    
    // 比较结果
    printf("结果比较:\n");
    printf("位置    原始实现        NPU实现         差值\n");
    printf("--------------------------------------------\n");
    
    float max_diff = 0.0f;
    int diff_count = 0;
    
    for (int i = 0; i < output_size; i++) {
        float diff = fabs(output1[i] - output2[i]);
        if (diff > 1e-6) {
            diff_count++;
        }
        if (diff > max_diff) {
            max_diff = diff;
        }
        
        if (i < 10) {  // 只显示前10个元素
            printf("%-6d  %12.6f  %12.6f  %12.6f\n", i, output1[i], output2[i], diff);
        }
    }
    
    printf("\n测试结果:\n");
    printf("最大差值: %.9f\n", max_diff);
    printf("有差异的元素数量: %d / %zu\n", diff_count, output_size);
    
    if (max_diff < 1e-5) {
        printf("✅ 测试通过！NPU实现与原始实现结果一致。\n");
    } else {
        printf("❌ 测试失败！NPU实现与原始实现存在差异。\n");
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
