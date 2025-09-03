#!/usr/bin/env python3
"""
生成输入JSON文件的脚本
读取test_C目录下的每个测试.c文件，按照input.json的格式将这些文件组织成对应各自文件名的json文件
"""

import os
import json
import glob
from pathlib import Path


def read_c_file(file_path):
    """读取C文件内容"""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        print(f"读取文件 {file_path} 时出错: {e}")
        return None


def extract_function_name(content):
    """从C文件内容中提取主要函数名"""
    # 常见的函数名模式
    function_patterns = [
        r"void\s+(\w+)\s*\(",
        r"int\s+(\w+)\s*\(",
        r"float\s+(\w+)\s*\(",
        r"double\s+(\w+)\s*\(",
    ]

    import re

    results = []
    for pattern in function_patterns:
        matches = re.findall(pattern, content)
        matches = [match for match in matches if match != "main"]
        if matches:
            # 返回第一个非main的函数名
            for match in matches:
                if match == "main":
                    continue
                results.append(match)

    if results:
        return results[0]

    # 如果没有找到，返回默认值
    return "unknown_function"


def determine_coprocessor_type(filename):
    return "npu"


def generate_json_for_c_file(c_file_path, output_dir):
    """为单个C文件生成JSON文件"""
    # 读取C文件内容
    content = read_c_file(c_file_path)
    if content is None:
        return False

    # 获取文件名（不含扩展名）
    filename = os.path.basename(c_file_path)
    base_name = os.path.splitext(filename)[0]

    # 提取函数名
    function_name = extract_function_name(content)

    # 确定协处理器类型
    coprocessor_type = determine_coprocessor_type(base_name)

    # 构建JSON结构
    json_data = {
        "partition_solution": {
            "solution_id": f"sol_{base_name}",
            "coprocessor_functions": [
                {"function_name": function_name, "coprocessor_type": coprocessor_type}
            ],
        },
        "source_code_files": {filename: {"content": content, "language": "c"}},
        "compilation_options": {"target_platform": "riscv", "optimization_level": "O2"},
    }

    # 生成输出文件路径
    output_file = os.path.join(output_dir, f"{base_name}.json")

    # 写入JSON文件
    try:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(json_data, f, indent=4, ensure_ascii=False)
        print(f"已生成: {output_file}")
        return True
    except Exception as e:
        print(f"生成文件 {output_file} 时出错: {e}")
        return False


def main():
    """主函数"""
    # 设置路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    test_c_dir = os.path.join(project_root, "test_C")
    output_dir = os.path.join(project_root, "data", "input")

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 查找所有.c文件
    c_files = glob.glob(os.path.join(test_c_dir, "*.c"))

    if not c_files:
        print(f"在 {test_c_dir} 目录下未找到.c文件")
        return

    print(f"找到 {len(c_files)} 个.c文件")

    # 为每个C文件生成JSON
    success_count = 0
    for c_file in c_files:
        if generate_json_for_c_file(c_file, output_dir):
            success_count += 1

    print(f"\n处理完成: 成功生成 {success_count}/{len(c_files)} 个JSON文件")
    print(f"输出目录: {output_dir}")


if __name__ == "__main__":
    main()
