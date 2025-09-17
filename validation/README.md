# NPU代码转换验证系统

本验证系统用于验证大模型生成的CPU到NPU代码转换结果的正确性，提供完整的编译、运行和数值比较验证。

## 系统架构

```
validation/
├── README.md                   # 本文档
├── run_validation.sh          # 主运行脚本
├── main_validator.py          # 主验证器
├── cpu_reference_extractor.py # CPU参考实现提取器
├── npu_compiler.py           # NPU代码编译器
├── numerical_validator.py    # 数值比较验证器
├── cpu_reference/            # CPU参考实现目录
├── build/                    # NPU代码编译目录
├── results/                  # 运行结果目录
└── reports/                  # 验证报告目录
```

## 功能特性

### 1. CPU参考实现提取
- 从`data/input/`目录的JSON文件中提取原始CPU实现代码
- 自动生成可编译的CPU参考程序
- 生成Makefile用于批量编译和运行

### 2. NPU代码编译验证
- 编译`data/output_*/`目录中的NPU转换代码
- 检测编译错误和语法问题
- 运行NPU程序并捕获输出

### 3. 数值比较验证
- 比较CPU参考实现和NPU实现的数值输出
- 支持绝对误差和相对误差容忍度设置
- 自动提取程序输出中的数值进行比较

### 4. 错误分析和报告
- 分类错误类型：编译错误、运行时错误、数值精度错误等
- 生成详细的验证报告
- 提供改进建议

## 使用方法

### 快速开始

```bash
# 进入项目根目录
cd /Users/qiuchu/Desktop/LPCM

# 运行验证脚本
chmod +x validation/run_validation.sh
./validation/run_validation.sh
```

### 手动运行

```bash
# 进入验证目录
cd validation

# 运行主验证程序
python3 main_validator.py
```

### 分步运行

```bash
# 1. 提取CPU参考实现
python3 cpu_reference_extractor.py

# 2. 编译NPU代码
python3 npu_compiler.py

# 3. 数值验证
python3 numerical_validator.py
```

## 配置选项

### 主验证器参数

```bash
python3 main_validator.py \
    --input-dir data/input \
    --npu-output-dir data/output_20250820_193335 \
    --validation-dir validation
```

### 数值容忍度设置

在`numerical_validator.py`中可以调整：
- `tolerance_abs`: 绝对误差容忍度 (默认: 1e-5)
- `tolerance_rel`: 相对误差容忍度 (默认: 1e-3)

## 验证报告

验证完成后会生成以下报告：

### 1. 总体统计报告
- 总测试数量
- 编译成功率
- 运行成功率
- 数值验证通过率
- 总体转换成功率

### 2. 错误分析报告
- 编译错误详情
- 运行时错误分析
- 数值精度问题
- 缺失API统计
- 内存管理错误

### 3. 改进建议
- 针对不同错误类型的具体建议
- NPU运行时库完善建议
- 代码生成优化建议

## 输出文件

- `reports/validation_report_YYYYMMDD_HHMMSS.txt`: 人类可读的验证报告
- `reports/validation_data_YYYYMMDD_HHMMSS.json`: 机器可读的详细数据
- `results/compilation_report.json`: 编译结果详情
- `results/numerical_validation_results.json`: 数值验证详情

## 支持的测试类型

当前支持以下类型的算子验证：

1. **矩阵运算 (GEMM)**
   - 基本矩阵乘法
   - 批量矩阵运算
   - 不同维度组合

2. **卷积运算 (Conv)**
   - 标准卷积
   - 深度可分离卷积
   - 不同padding和stride

3. **激活函数**
   - GELU激活
   - 批量激活函数

4. **归一化算子**
   - LayerNorm
   - 批量归一化

5. **注意力机制**
   - Multi-head attention
   - 自注意力机制

## 错误处理

### 常见错误类型

1. **编译错误**
   - 语法错误
   - 未定义的函数引用
   - 头文件缺失

2. **运行时错误**
   - 段错误 (内存访问)
   - 数组越界
   - 空指针引用

3. **数值精度错误**
   - 算法实现差异
   - 浮点精度损失
   - 数值稳定性问题

4. **逻辑错误**
   - 输出格式不匹配
   - 数据维度错误
   - API调用错误

### 调试建议

1. **检查编译错误**
   ```bash
   # 查看编译日志
   cat validation/results/compilation_report.json
   ```

2. **分析运行时错误**
   ```bash
   # 查看程序输出
   cat validation/results/*_npu_output.txt
   ```

3. **验证数值结果**
   ```bash
   # 查看数值比较详情
   cat validation/results/numerical_validation_results.json
   ```

## 依赖要求

- Python 3.6+
- NumPy
- GCC (支持C99标准)
- Make

```bash
# 安装Python依赖
pip install numpy

# 检查GCC
gcc --version
```

## 扩展功能

### 添加新的测试类型

1. 在`data/input/`中添加新的测试JSON文件
2. 确保JSON格式符合现有规范
3. 重新运行验证流程

### 自定义验证逻辑

可以修改`numerical_validator.py`中的数值提取和比较逻辑以适应特定的测试需求。

### 集成到CI/CD

可以将验证脚本集成到持续集成流程中：

```yaml
# GitHub Actions 示例
- name: Run NPU Validation
  run: |
    chmod +x validation/run_validation.sh
    ./validation/run_validation.sh
```

## 故障排除

### 常见问题

1. **找不到Python模块**
   ```bash
   export PYTHONPATH=$PWD/validation:$PYTHONPATH
   ```

2. **编译失败**
   - 检查GCC版本和C99支持
   - 确认头文件路径正确

3. **数值比较失败**
   - 调整容忍度参数
   - 检查输出格式一致性

4. **内存错误**
   - 使用valgrind检查内存泄漏
   - 验证数组边界访问

## 贡献指南

1. 代码风格遵循PEP 8
2. 添加适当的错误处理和日志
3. 更新文档和测试用例
4. 提交前运行完整验证流程

## 许可证

本项目遵循MIT许可证。
