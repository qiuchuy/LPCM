# ONNXim算子C代码实现

本目录包含了将ONNXim项目中15个ONNX模型转换为C代码的实现。这些C代码实现了常见的深度学习算子，可以直接编译运行。

## 文件列表

### GEMM算子 (矩阵乘法)
- **test_1_gemm.c** - 基本GEMM算子实现
- **test_2_gemm.c** - 优化的GEMM算子（分块优化）
- **test_3_gemm.c** - 批量GEMM算子

### 卷积算子
- **test_4_conv.c** - 基本2D卷积算子
- **test_5_conv.c** - 深度可分离卷积算子
- **test_6_conv.c** - 分组卷积算子

### GELU激活函数
- **test_10_gelu.c** - 基本GELU激活函数
- **test_11_gelu.c** - 优化的GELU激活函数（快速近似）
- **test_12_gelu.c** - 批量GELU激活函数（带残差连接）

### LayerNorm算子
- **test_13_layernorm.c** - 基本LayerNorm算子
- **test_14_layernorm.c** - 优化的LayerNorm算子（Kahan求和+向量化）
- **test_15_layernorm.c** - 批量LayerNorm算子（带残差连接）

## 编译和运行

### 编译所有文件
```bash
make all
```

### 运行所有测试
```bash
make test
```

### 运行特定类型的测试
```bash
make run_gemm      # 运行GEMM算子测试
make run_conv      # 运行卷积算子测试
make run_gelu      # 运行GELU激活函数测试
make run_layernorm # 运行LayerNorm算子测试
```

### 清理编译文件
```bash
make clean
```

## 单独编译和运行

### 编译单个文件
```bash
gcc -Wall -Wextra -O2 -std=c99 -lm -o test_1_gemm test_1_gemm.c
```

### 运行单个程序
```bash
./test_1_gemm
```

## 功能特性

### GEMM算子
- 支持不同矩阵维度
- 包含alpha和beta参数
- 优化的分块算法提高缓存命中率
- 批量处理支持

### 卷积算子
- 支持不同的卷积核大小
- 可配置的步长和填充
- 深度可分离卷积实现
- 分组卷积支持

### GELU激活函数
- 精确的数学实现
- 快速近似算法
- 向量化优化
- 残差连接支持

### LayerNorm算子
- 标准的LayerNorm实现
- Kahan求和算法提高数值精度
- SIMD友好的向量化
- 批量处理和残差连接

## 性能优化

- 使用分块算法优化内存访问模式
- 循环展开提高指令级并行性
- Kahan求和算法减少浮点误差
- 向量化友好的代码结构

## 注意事项

1. 所有代码使用C99标准
2. 需要链接数学库（-lm）
3. 内存管理使用malloc/free
4. 包含边界检查和错误处理
5. 支持NULL指针检查

## 扩展建议

- 可以添加OpenMP并行化支持
- 集成SIMD指令集优化
- 添加量化支持（INT8/FP16）
- 实现更多算子类型（如Attention、Softmax等）
