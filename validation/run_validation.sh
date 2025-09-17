#!/bin/bash

# NPU代码转换验证脚本
# 自动运行完整的验证流程

set -e  # 遇到错误时退出

echo "========================================"
echo "NPU代码转换验证系统"
echo "========================================"

# 检查Python环境
if ! command -v python3 &> /dev/null; then
    echo "错误: 未找到python3"
    exit 1
fi

# 检查必要的Python包
echo "检查Python依赖..."
python3 -c "import numpy" 2>/dev/null || {
    echo "错误: 未安装numpy, 请运行: pip install numpy"
    exit 1
}

# 检查必要目录
if [ ! -d "data/input" ]; then
    echo "错误: 找不到data/input目录"
    exit 1
fi

if [ ! -d "data/output_20250820_193335" ]; then
    echo "错误: 找不到data/output_20250820_193335目录"
    exit 1
fi

# 创建验证目录
mkdir -p validation

# 进入验证目录
cd validation

echo "开始运行验证流程..."

# 运行主验证脚本
python3 main_validator.py "$@"

validation_exit_code=$?

echo ""
echo "========================================"
if [ $validation_exit_code -eq 0 ]; then
    echo "✅ 验证完成，总体成功!"
else
    echo "⚠️  验证完成，但存在问题需要改进"
fi
echo "========================================"

# 显示报告位置
if [ -d "reports" ]; then
    echo "📄 验证报告保存在:"
    ls -la reports/validation_report_*.txt 2>/dev/null | tail -1 || echo "  未找到报告文件"
fi

exit $validation_exit_code
