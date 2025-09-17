#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// GELU激活函数实现
float gelu(float x) {
    // GELU(x) = x * Φ(x)
    // 其中Φ(x)是标准正态分布的累积分布函数
    // 使用近似公式: GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
    
    const float sqrt_2_pi = 0.7978845608f;
    const float coef = 0.044715f;
    
    float x_cubed = x * x * x;
    float inner = sqrt_2_pi * (x + coef * x_cubed);
            float tanh_result = tanh(inner);
    
    return 0.5f * x * (1.0f + tanh_result);
}

// 批量GELU激活函数
void gelu_forward(float* input, float* output, int size) {
    for (int i = 0; i < size; i++) {
        output[i] = gelu(input[i]);
    }
}

// 测试函数
int main() {
    // 定义输入大小
    int size = 1024;
    
    // 分配内存
    float* input = (float*)malloc(size * sizeof(float));
    float* output = (float*)malloc(size * sizeof(float));
    
    // 初始化输入数据（生成一些测试值）
    for (int i = 0; i < size; i++) {
        // 生成-3到3之间的值
        input[i] = -3.0f + 6.0f * (float)rand() / RAND_MAX;
    }
    
    // 执行GELU激活
    gelu_forward(input, output, size);
    
    // 输出结果示例
    printf("GELU激活函数测试完成，输入大小: %d\n", size);
    printf("输入值 -> GELU输出值:\n");
    for (int i = 0; i < 10; i++) {
        printf("GELU(%.3f) = %.6f\n", input[i], output[i]);
    }
    
    // 计算一些特殊值
    printf("\n特殊值测试:\n");
    printf("GELU(0.0) = %.6f\n", gelu(0.0f));
    printf("GELU(1.0) = %.6f\n", gelu(1.0f));
    printf("GELU(-1.0) = %.6f\n", gelu(-1.0f));
    printf("GELU(2.0) = %.6f\n", gelu(2.0f));
    printf("GELU(-2.0) = %.6f\n", gelu(-2.0f));
    
    // 释放内存
    free(input);
    free(output);
    
    return 0;
}
