#!/usr/bin/env python3
"""
CPU参考实现提取工具
从input目录的JSON文件中提取原始CPU实现代码，生成参考文件
"""

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Any, Optional


class CPUReferenceExtractor:
    """从input JSON文件中提取CPU参考实现"""

    def __init__(self, input_dir: str = "data/input", output_dir: str = "validation/cpu_reference"):
        self.input_dir = input_dir
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def extract_cpu_code(self, input_file: str) -> Dict[str, str]:
        """提取CPU参考代码"""
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        source_files = data.get('source_code_files', {})
        extracted_code = {}
        
        for filename, file_info in source_files.items():
            content = file_info.get('content', '')
            # 移除LLM转换的注释，保留原始CPU实现
            cleaned_content = self._clean_cpu_code(content)
            extracted_code[filename] = cleaned_content
        
        return extracted_code

    def _clean_cpu_code(self, content: str) -> str:
        """清理CPU代码，移除LLM转换相关的注释"""
        # 保持原始结构，但确保使用标准malloc/free
        content = content.replace('coprocessor_alloc', 'malloc')
        content = content.replace('coprocessor_free', 'free')
        
        # 移除NPU相关的include
        lines = content.split('\n')
        cleaned_lines = []
        
        for line in lines:
            # 跳过NPU运行时头文件
            if '"npu_runtime.h"' in line or '"coprocessor_runtime.h"' in line:
                continue
            # 跳过coprocessor_sync调用
            if 'coprocessor_sync()' in line:
                continue
            cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)

    def generate_reference_files(self):
        """生成所有CPU参考文件"""
        if not os.path.exists(self.input_dir):
            print(f"输入目录 {self.input_dir} 不存在")
            return
        
        input_files = [f for f in os.listdir(self.input_dir) if f.endswith('.json')]
        input_files.sort()
        
        print(f"找到 {len(input_files)} 个输入文件")
        
        for input_file in input_files:
            input_path = os.path.join(self.input_dir, input_file)
            
            try:
                cpu_code = self.extract_cpu_code(input_path)
                
                # 为每个测试用例生成CPU参考文件
                test_name = input_file.replace('.json', '')
                
                for filename, content in cpu_code.items():
                    # 生成CPU参考文件名
                    cpu_filename = f"{test_name}_cpu_ref.c"
                    output_path = os.path.join(self.output_dir, cpu_filename)
                    
                    with open(output_path, 'w', encoding='utf-8') as f:
                        f.write(content)
                    
                    print(f"生成CPU参考文件: {output_path}")
                    
            except Exception as e:
                print(f"处理文件 {input_file} 时出错: {e}")

    def generate_makefile(self):
        """生成CPU参考实现的Makefile"""
        makefile_content = """# CPU参考实现编译Makefile
CC = gcc
CFLAGS = -Wall -Wextra -O2 -std=c99 -lm
TARGET_DIR = cpu_reference
TARGETS = $(patsubst %.c,%,$(wildcard *_cpu_ref.c))

.PHONY: all clean

all: $(TARGETS)

%: %.c
	$(CC) $(CFLAGS) -o $@ $<

clean:
	rm -f $(TARGETS)

test: all
	@echo "运行所有CPU参考测试..."
	@for target in $(TARGETS); do \\
		echo "运行 $$target..."; \\
		./$$target > $$target.output 2>&1 || echo "$$target 执行失败"; \\
	done
"""
        
        makefile_path = os.path.join(self.output_dir, "Makefile")
        with open(makefile_path, 'w', encoding='utf-8') as f:
            f.write(makefile_content)
        
        print(f"生成Makefile: {makefile_path}")


def main():
    """主函数"""
    extractor = CPUReferenceExtractor()
    print("开始提取CPU参考实现...")
    extractor.generate_reference_files()
    extractor.generate_makefile()
    print("CPU参考实现提取完成!")


if __name__ == "__main__":
    main()
