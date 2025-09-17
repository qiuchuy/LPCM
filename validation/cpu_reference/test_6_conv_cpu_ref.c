#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// 分组卷积算子实现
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
                        
                        // 卷积核滑动
                        for (int ic = in_start; ic < in_end; ic++) {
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
    
    // 释放内存
    free(input);
    free(weight);
    free(bias);
    free(output);
    
    return 0;
}
