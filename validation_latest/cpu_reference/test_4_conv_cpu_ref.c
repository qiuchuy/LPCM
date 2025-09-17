#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// 基本卷积算子实现
void conv2d_basic(float* input, float* weight, float* bias, float* output,
                  int batch_size, int in_channels, int out_channels,
                  int height, int width, int kernel_size, int stride, int padding) {
    
    int out_height = (height + 2 * padding - kernel_size) / stride + 1;
    int out_width = (width + 2 * padding - kernel_size) / stride + 1;
    
    // 对每个批次和输出通道
    for (int b = 0; b < batch_size; b++) {
        for (int oc = 0; oc < out_channels; oc++) {
            for (int oh = 0; oh < out_height; oh++) {
                for (int ow = 0; ow < out_width; ow++) {
                    
                    float sum = 0.0f;
                    if (bias != NULL) {
                        sum = bias[oc];
                    }
                    
                    // 卷积核滑动
                    for (int ic = 0; ic < in_channels; ic++) {
                        for (int kh = 0; kh < kernel_size; kh++) {
                            for (int kw = 0; kw < kernel_size; kw++) {
                                
                                int ih = oh * stride + kh - padding;
                                int iw = ow * stride + kw - padding;
                                
                                // 边界检查
                                if (ih >= 0 && ih < height && iw >= 0 && iw < width) {
                                    int input_idx = b * in_channels * height * width + 
                                                  ic * height * width + ih * width + iw;
                                    int weight_idx = oc * in_channels * kernel_size * kernel_size + 
                                                   ic * kernel_size * kernel_size + kh * kernel_size + kw;
                                    
                                    sum += input[input_idx] * weight[weight_idx];
                                }
                            }
                        }
                    }
                    
                    int output_idx = b * out_channels * out_height * out_width + 
                                   oc * out_height * out_width + oh * out_width + ow;
                    output[output_idx] = sum;
                }
            }
        }
    }
}

// 测试函数
int main() {
    // 定义参数
    int batch_size = 1;
    int in_channels = 3;
    int out_channels = 16;
    int height = 32, width = 32;
    int kernel_size = 3;
    int stride = 1;
    int padding = 1;
    
    int out_height = (height + 2 * padding - kernel_size) / stride + 1;
    int out_width = (width + 2 * padding - kernel_size) / stride + 1;
    
    // 分配内存
    float* input = (float*)malloc(batch_size * in_channels * height * width * sizeof(float));
    float* weight = (float*)malloc(out_channels * in_channels * kernel_size * kernel_size * sizeof(float));
    float* bias = (float*)malloc(out_channels * sizeof(float));
    float* output = (float*)malloc(batch_size * out_channels * out_height * out_width * sizeof(float));
    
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
    
    // 执行卷积运算
    conv2d_basic(input, weight, bias, output, batch_size, in_channels, out_channels,
                 height, width, kernel_size, stride, padding);
    
    // 输出结果示例
    printf("卷积运算完成: %dx%dx%dx%d -> %dx%dx%dx%d\n", 
           batch_size, in_channels, height, width,
           batch_size, out_channels, out_height, out_width);
    printf("输出特征图的前5个元素: ");
    for (int i = 0; i < 5; i++) {
        printf("%.6f ", output[i]);
    }
    printf("\n");
    
    // 释放内存
    free(input);
    free(weight);
    free(bias);
    free(output);
    
    return 0;
}
