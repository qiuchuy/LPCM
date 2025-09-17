#!/bin/bash

# NPU代码转换快速验证脚本
# 用于快速验证转换结果的正确性

echo "🚀 NPU代码转换快速验证"
echo "========================================"

# 检查环境
if [ ! -d "validation" ]; then
    echo "❌ 验证目录不存在，请先运行完整验证系统"
    exit 1
fi

if [ ! -d "data/input" ] || [ ! -d "data/output_20250820_193335" ]; then
    echo "❌ 缺少必要的数据目录"
    exit 1
fi

echo "📊 显示最新验证结果..."
python3 validation_summary.py

echo ""
echo "📄 查看详细报告请运行:"
echo "  cat validation/reports/validation_report_*.txt | tail -50"

echo ""
echo "🔄 重新运行完整验证请运行:"
echo "  ./validation/run_validation.sh"

echo ""
echo "🛠️  单独测试某个组件:"
echo "  cd validation && python3 demo_run.py"

echo ""
echo "📈 查看单个测试结果:"
echo "  ls -la validation/results/*_npu_output.txt"

echo ""
echo "========================================"
