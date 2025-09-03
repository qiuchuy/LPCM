#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// 深度可分离卷积算子实现
void depthwise_separable_conv2d(float* input, float* depthwise_weight, float* pointwise_weight,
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
    
    // 释放中间结果内存
    free(depthwise_output);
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
    
    // 分配内存
    float* input = (float*)malloc(batch_size * in_channels * height * width * sizeof(float));
    float* depthwise_weight = (float*)malloc(in_channels * kernel_size * kernel_size * sizeof(float));
    float* pointwise_weight = (float*)malloc(out_channels * in_channels * sizeof(float));
    float* depthwise_bias = (float*)malloc(in_channels * sizeof(float));
    float* pointwise_bias = (float*)malloc(out_channels * sizeof(float));
    float* output = (float*)malloc(batch_size * out_channels * out_height * out_width * sizeof(float));
    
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
    
    // 释放内存
    free(input);
    free(depthwise_weight);
    free(pointwise_weight);
    free(depthwise_bias);
    free(pointwise_bias);
    free(output);
    
    return 0;
}
