#!/usr/bin/env python3
"""
NPU代码转换验证结果汇总脚本
"""

import os
import json
from pathlib import Path


def print_summary():
    """打印验证结果汇总"""
    
    # 查找最新的验证报告
    reports_dir = "validation/reports"
    if not os.path.exists(reports_dir):
        print("❌ 找不到验证报告目录")
        return
    
    # 查找最新的验证报告文件
    report_files = [f for f in os.listdir(reports_dir) if f.startswith("validation_report_")]
    if not report_files:
        print("❌ 找不到验证报告文件")
        return
    
    latest_report = sorted(report_files)[-1]
    report_path = os.path.join(reports_dir, latest_report)
    
    # 读取并显示报告
    print("🎯 NPU代码转换验证结果汇总")
    print("=" * 50)
    
    with open(report_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 提取关键信息
    lines = content.split('\n')
    for line in lines:
        if any(keyword in line for keyword in ['📊 总体统计:', '总测试数:', '编译成功:', '运行成功:', '数值验证通过:', '🎯 总体成功率:']):
            print(line)
        elif line.startswith('✅ 完全成功的测试'):
            print(f"\n{line}")
            break
    
    # 显示成功的测试案例
    success_section = False
    for line in lines:
        if line.startswith('✅ 完全成功的测试'):
            success_section = True
            continue
        elif success_section and line.startswith('🔍 错误分析:'):
            break
        elif success_section and line.strip() and not line.startswith(' '):
            break
        elif success_section and line.strip():
            print(line)
    
    print(f"\n📄 详细报告: {report_path}")
    
    # 显示错误汇总
    json_files = [f for f in os.listdir(reports_dir) if f.startswith("validation_data_")]
    if json_files:
        latest_json = sorted(json_files)[-1]
        json_path = os.path.join(reports_dir, latest_json)
        
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        error_analysis = data.get('error_analysis', {})
        
        print("\n🔍 错误类型统计:")
        error_type_names = {
            'compilation_errors': '编译错误',
            'runtime_errors': '运行时错误',
            'numerical_errors': '数值精度错误',
            'missing_npu_apis': '缺失NPU API',
            'memory_errors': '内存错误',
            'logic_errors': '逻辑错误'
        }
        
        for error_type, errors in error_analysis.items():
            if errors:
                type_name = error_type_names.get(error_type, error_type)
                print(f"  - {type_name}: {len(errors)} 个")
    
    print("\n" + "=" * 50)


if __name__ == "__main__":
    print_summary()
