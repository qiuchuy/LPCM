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

// 手动逐点卷积
void manual_pointwise_conv(float* depthwise_output, float* pointwise_weight, float* output,
                          int batch_size, int in_channels, int out_channels,
                          int out_height, int out_width) {
    
    printf("手动逐点卷积:\n");
    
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
                        
                        printf("位置[%d,%d,%d,%d] += depthwise[%d](%.1f) * weight[%d](%.1f)\n",
                               b, oc, oh, ow, depthwise_idx, depthwise_output[depthwise_idx],
                               weight_idx, pointwise_weight[weight_idx]);
                        
                        sum += depthwise_output[depthwise_idx] * pointwise_weight[weight_idx];
                    }
                    
                    int output_idx = b * out_channels * out_height * out_width + 
                                   oc * out_height * out_width + oh * out_width + ow;
                    output[output_idx] = sum;
                    
                    printf("  -> output[%d] = %.1f\n", output_idx, sum);
                }
            }
        }
    }
}

// NPU逐点卷积
void npu_pointwise_conv(float* depthwise_output, float* pointwise_weight, float* output,
                       int batch_size, int in_channels, int out_channels,
                       int out_height, int out_width) {
    
    printf("NPU逐点卷积:\n");
    
    // 转置权重: [out_channels, in_channels] -> [in_channels, out_channels]
    float* transposed_weight = (float*)malloc(in_channels * out_channels * sizeof(float));
    printf("权重转置:\n");
    for (int oc = 0; oc < out_channels; oc++) {
        for (int ic = 0; ic < in_channels; ic++) {
            int src_idx = oc * in_channels + ic;  // [out_channels, in_channels]
            int dst_idx = ic * out_channels + oc; // [in_channels, out_channels]
            transposed_weight[dst_idx] = pointwise_weight[src_idx];
            printf("weight[%d][%d] = %.1f -> transposed[%d][%d] = %.1f\n",
                   oc, ic, pointwise_weight[src_idx], ic, oc, transposed_weight[dst_idx]);
        }
    }
    
    // 分配临时输出内存
    float* temp_output = (float*)malloc(batch_size * out_height * out_width * out_channels * sizeof(float));
    memset(temp_output, 0, batch_size * out_height * out_width * out_channels * sizeof(float));
    
    // 使用 NPU FC
    int N = batch_size * out_height * out_width;
    int K = in_channels;
    int C = out_channels;
    
    printf("NPU FC 调用: N=%d, K=%d, C=%d\n", N, K, C);
    printf("输入矩阵 [%d x %d]:\n", N, K);
    for (int i = 0; i < N; i++) {
        printf("行 %d: ", i);
        for (int k = 0; k < K; k++) {
            printf("%.1f ", depthwise_output[i * K + k]);
        }
        printf("\n");
    }
    
    printf("权重矩阵 [%d x %d]:\n", K, C);
    for (int k = 0; k < K; k++) {
        printf("行 %d: ", k);
        for (int c = 0; c < C; c++) {
            printf("%.1f ", transposed_weight[k * C + c]);
        }
        printf("\n");
    }
    
    npu_fc(temp_output, depthwise_output, transposed_weight, N, C, K);
    
    printf("NPU FC 输出 [%d x %d]:\n", N, C);
    for (int i = 0; i < N; i++) {
        printf("行 %d: ", i);
        for (int c = 0; c < C; c++) {
            printf("%.1f ", temp_output[i * C + c]);
        }
        printf("\n");
    }
    
    // 重新排列输出：从 [N, C] 转换为 [batch, out_channels, height, width]
    printf("输出重排:\n");
    for (int b = 0; b < batch_size; b++) {
        for (int oc = 0; oc < out_channels; oc++) {
            for (int oh = 0; oh < out_height; oh++) {
                for (int ow = 0; ow < out_width; ow++) {
                    int spatial_idx = b * out_height * out_width + oh * out_width + ow;
                    int npu_idx = spatial_idx * out_channels + oc;
                    int expected_idx = b * out_channels * out_height * out_width + 
                                      oc * out_height * out_width + oh * out_width + ow;
                    
                    output[expected_idx] = temp_output[npu_idx];
                    
                    printf("位置[%d,%d,%d,%d]: temp[%d](%.1f) -> output[%d]\n",
                           b, oc, oh, ow, npu_idx, temp_output[npu_idx], expected_idx);
                }
            }
        }
    }
    
    free(transposed_weight);
    free(temp_output);
}

int main() {
    // 简单测试
    int batch_size = 1;
    int in_channels = 2;
    int out_channels = 2;
    int out_height = 2;
    int out_width = 2;
    
    printf("测试参数:\n");
    printf("深度卷积输出: %dx%dx%dx%d\n", batch_size, in_channels, out_height, out_width);
    printf("逐点权重: %dx%d\n", out_channels, in_channels);
    printf("最终输出: %dx%dx%dx%d\n\n", batch_size, out_channels, out_height, out_width);
    
    // 分配内存
    float* depthwise_output = (float*)malloc(batch_size * in_channels * out_height * out_width * sizeof(float));
    float* pointwise_weight = (float*)malloc(out_channels * in_channels * sizeof(float));
    float* output1 = (float*)calloc(batch_size * out_channels * out_height * out_width, sizeof(float));
    float* output2 = (float*)calloc(batch_size * out_channels * out_height * out_width, sizeof(float));
    
    // 初始化数据
    printf("深度卷积输出数据:\n");
    for (int i = 0; i < batch_size * in_channels * out_height * out_width; i++) {
        depthwise_output[i] = i + 1;
        printf("depthwise_output[%d] = %.1f\n", i, depthwise_output[i]);
    }
    
    printf("\n逐点权重数据:\n");
    for (int i = 0; i < out_channels * in_channels; i++) {
        pointwise_weight[i] = 0.1f * (i + 1);
        printf("pointwise_weight[%d] = %.1f\n", i, pointwise_weight[i]);
    }
    
    // 执行手动逐点卷积
    printf("\n=== 执行手动逐点卷积 ===\n");
    manual_pointwise_conv(depthwise_output, pointwise_weight, output1,
                         batch_size, in_channels, out_channels, out_height, out_width);
    
    // 执行NPU逐点卷积
    printf("\n=== 执行NPU逐点卷积 ===\n");
    npu_pointwise_conv(depthwise_output, pointwise_weight, output2,
                      batch_size, in_channels, out_channels, out_height, out_width);
    
    // 比较结果
    printf("\n=== 结果比较 ===\n");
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
