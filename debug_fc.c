#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// NPU FC 实现
void npu_fc(float* output, const float* input, const float* weight, int N, int C, int K) {
    // output = input * weight
    // input: N x K, weight: K x C, output: N x C
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < C; j++) {
            output[i * C + j] = 0.0f;  // 清零
            for (int k = 0; k < K; k++) {
                output[i * C + j] += input[i * K + k] * weight[k * C + j];
            }
        }
    }
}

// 手动实现逐点卷积
void manual_pointwise_conv(float* depthwise_output, float* pointwise_weight, float* output,
                          int batch_size, int in_channels, int out_channels,
                          int out_height, int out_width) {
    
    printf("手动逐点卷积:\n");
    printf("输入: %dx%dx%dx%d\n", batch_size, in_channels, out_height, out_width);
    printf("权重: %dx%d\n", out_channels, in_channels);
    printf("输出: %dx%dx%dx%d\n", batch_size, out_channels, out_height, out_width);
    
    for (int b = 0; b < batch_size; b++) {
        for (int oc = 0; oc < out_channels; oc++) {
            for (int oh = 0; oh < out_height; oh++) {
                for (int ow = 0; ow < out_width; ow++) {
                    
                    float sum = 0.0f;
                    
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
}

// 使用 NPU FC 实现逐点卷积
void npu_pointwise_conv(float* depthwise_output, float* pointwise_weight, float* output,
                       int batch_size, int in_channels, int out_channels,
                       int out_height, int out_width) {
    
    printf("NPU FC 逐点卷积:\n");
    printf("输入: %dx%dx%dx%d\n", batch_size, in_channels, out_height, out_width);
    printf("权重: %dx%d\n", out_channels, in_channels);
    printf("输出: %dx%dx%dx%d\n", batch_size, out_channels, out_height, out_width);
    
    // 转置权重: [out_channels, in_channels] -> [in_channels, out_channels]
    float* transposed_weight = (float*)malloc(in_channels * out_channels * sizeof(float));
    for (int oc = 0; oc < out_channels; oc++) {
        for (int ic = 0; ic < in_channels; ic++) {
            int src_idx = oc * in_channels + ic;  // [out_channels, in_channels]
            int dst_idx = ic * out_channels + oc; // [in_channels, out_channels]
            transposed_weight[dst_idx] = pointwise_weight[src_idx];
        }
    }
    
    // 使用 NPU FC
    // 输入: [batch_size * out_height * out_width, in_channels]
    // 权重: [in_channels, out_channels]
    // 输出: [batch_size * out_height * out_width, out_channels]
    int N = batch_size * out_height * out_width;
    int K = in_channels;
    int C = out_channels;
    
    printf("NPU FC 参数: N=%d, K=%d, C=%d\n", N, K, C);
    
    npu_fc(output, depthwise_output, transposed_weight, N, C, K);
    
    free(transposed_weight);
}

int main() {
    // 简单测试
    int batch_size = 1;
    int in_channels = 2;
    int out_channels = 3;
    int out_height = 2;
    int out_width = 2;
    
    // 分配内存
    float* depthwise_output = (float*)malloc(batch_size * in_channels * out_height * out_width * sizeof(float));
    float* pointwise_weight = (float*)malloc(out_channels * in_channels * sizeof(float));
    float* output1 = (float*)calloc(batch_size * out_channels * out_height * out_width, sizeof(float));
    float* output2 = (float*)calloc(batch_size * out_channels * out_height * out_width, sizeof(float));
    
    // 初始化数据
    printf("初始化深度卷积输出:\n");
    for (int i = 0; i < batch_size * in_channels * out_height * out_width; i++) {
        depthwise_output[i] = i + 1;
        printf("depthwise_output[%d] = %.1f\n", i, depthwise_output[i]);
    }
    
    printf("\n初始化逐点卷积权重:\n");
    for (int i = 0; i < out_channels * in_channels; i++) {
        pointwise_weight[i] = 0.1f * (i + 1);
        printf("pointwise_weight[%d] = %.1f\n", i, pointwise_weight[i]);
    }
    
    // 执行手动逐点卷积
    printf("\n执行手动逐点卷积...\n");
    manual_pointwise_conv(depthwise_output, pointwise_weight, output1,
                         batch_size, in_channels, out_channels, out_height, out_width);
    
    // 执行NPU逐点卷积
    printf("\n执行NPU逐点卷积...\n");
    npu_pointwise_conv(depthwise_output, pointwise_weight, output2,
                      batch_size, in_channels, out_channels, out_height, out_width);
    
    // 比较结果
    printf("\n结果比较:\n");
    printf("位置    手动实现        NPU实现         差值\n");
    printf("--------------------------------------------\n");
    
    size_t output_size = batch_size * out_channels * out_height * out_width;
    for (int i = 0; i < output_size; i++) {
        float diff = fabs(output1[i] - output2[i]);
        printf("%-6d  %12.6f  %12.6f  %12.6f\n", i, output1[i], output2[i], diff);
    }
    
    // 释放内存
    free(depthwise_output);
    free(pointwise_weight);
    free(output1);
    free(output2);
    
    return 0;
}
