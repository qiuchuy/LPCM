#!/usr/bin/env python3
"""
NPU代码编译和运行工具
"""

import os
import subprocess
import json
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple


class NPUCompiler:
    """NPU代码编译器"""

    def __init__(self, npu_output_dir: str = "data/output_20250820_193335", 
                 validation_dir: str = "validation"):
        self.npu_output_dir = npu_output_dir
        self.validation_dir = validation_dir
        self.build_dir = os.path.join(validation_dir, "build")
        self.results_dir = os.path.join(validation_dir, "results")
        
        # 创建必要的目录
        os.makedirs(self.build_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)

    def find_npu_files(self) -> List[str]:
        """查找所有NPU C文件"""
        if not os.path.exists(self.npu_output_dir):
            return []
        
        npu_files = []
        for filename in os.listdir(self.npu_output_dir):
            if filename.endswith('.c') and not filename.startswith('npu_runtime') and not filename.startswith('coprocessor_runtime'):
                npu_files.append(os.path.join(self.npu_output_dir, filename))
        
        return sorted(npu_files)

    def compile_npu_code(self, source_file: str) -> Tuple[bool, str, str]:
        """编译单个NPU代码文件"""
        filename = os.path.basename(source_file)
        test_name = filename.replace('.c', '')
        executable = os.path.join(self.build_dir, test_name)
        
        # 编译命令
        compile_cmd = [
            'gcc',
            '-Wall', '-Wextra', '-O2', '-std=c99',
            '-I', self.npu_output_dir,  # 包含npu_runtime.h等头文件
            '-o', executable,
            source_file,
            '-lm'  # 链接数学库
        ]
        
        try:
            result = subprocess.run(
                compile_cmd,
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode == 0:
                return True, executable, ""
            else:
                return False, "", result.stderr
                
        except subprocess.TimeoutExpired:
            return False, "", "编译超时"
        except Exception as e:
            return False, "", f"编译出错: {str(e)}"

    def run_executable(self, executable: str, timeout: int = 10) -> Tuple[bool, str, str]:
        """运行可执行文件"""
        try:
            # 确保可执行文件存在
            if not os.path.exists(executable):
                return False, "", f"可执行文件不存在: {executable}"
            
            # 使用绝对路径运行
            abs_executable = os.path.abspath(executable)
            
            result = subprocess.run(
                [abs_executable],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=os.path.dirname(abs_executable)
            )
            
            return result.returncode == 0, result.stdout, result.stderr
            
        except subprocess.TimeoutExpired:
            return False, "", "运行超时"
        except Exception as e:
            return False, "", f"运行出错: {str(e)}"

    def compile_and_run_all(self) -> Dict[str, Dict[str, Any]]:
        """编译并运行所有NPU代码"""
        npu_files = self.find_npu_files()
        results = {}
        
        print(f"找到 {len(npu_files)} 个NPU文件")
        
        for npu_file in npu_files:
            filename = os.path.basename(npu_file)
            test_name = filename.replace('.c', '')
            
            print(f"处理 {test_name}...")
            
            # 编译
            compile_success, executable, compile_error = self.compile_npu_code(npu_file)
            
            result = {
                'file': npu_file,
                'compile_success': compile_success,
                'compile_error': compile_error,
                'run_success': False,
                'stdout': '',
                'stderr': '',
                'executable': executable if compile_success else None
            }
            
            if compile_success:
                # 运行
                run_success, stdout, stderr = self.run_executable(executable)
                result.update({
                    'run_success': run_success,
                    'stdout': stdout,
                    'stderr': stderr
                })
                
                # 保存输出到文件
                output_file = os.path.join(self.results_dir, f"{test_name}_npu_output.txt")
                with open(output_file, 'w', encoding='utf-8') as f:
                    f.write("=== NPU程序输出 ===\n")
                    f.write(f"编译成功: {compile_success}\n")
                    f.write(f"运行成功: {run_success}\n")
                    f.write("\n=== 标准输出 ===\n")
                    f.write(stdout)
                    if stderr:
                        f.write("\n=== 标准错误 ===\n")
                        f.write(stderr)
            
            results[test_name] = result
        
        return results

    def generate_makefile(self):
        """生成NPU代码的Makefile"""
        npu_files = self.find_npu_files()
        
        # 避免Python字符串格式化冲突，使用字符串拼接
        makefile_content = f"""# NPU代码编译Makefile
CC = gcc
CFLAGS = -Wall -Wextra -O2 -std=c99 -I{self.npu_output_dir} -lm
BUILD_DIR = {self.build_dir}
RESULTS_DIR = {self.results_dir}

# 源文件列表
SOURCES = {' '.join([os.path.basename(f) for f in npu_files])}
TARGETS = $$(patsubst %.c,$$(BUILD_DIR)/%,$$(SOURCES))

.PHONY: all clean run_all dirs

all: dirs $$(TARGETS)

dirs:
\t@mkdir -p $$(BUILD_DIR) $$(RESULTS_DIR)

$$(BUILD_DIR)/%: {self.npu_output_dir}/%.c
\t$$(CC) $$(CFLAGS) -o $$@ $$<

clean:
\trm -rf $$(BUILD_DIR) $$(RESULTS_DIR)

run_all: all
\t@echo "运行所有NPU程序..."
\t@for target in $$(TARGETS); do \\
\t\ttest_name=$$$$(basename $$$$target); \\
\t\techo "运行 $$$$test_name..."; \\
\t\t$$$$target > $$(RESULTS_DIR)/$$$${{test_name}}_output.txt 2>&1 || echo "$$$$test_name 执行失败"; \\
\tdone
"""
        
        makefile_path = os.path.join(self.validation_dir, "Makefile_npu")
        with open(makefile_path, 'w', encoding='utf-8') as f:
            f.write(makefile_content)
        
        print(f"生成NPU Makefile: {makefile_path}")


def main():
    """主函数"""
    compiler = NPUCompiler()
    
    print("开始编译和运行NPU代码...")
    results = compiler.compile_and_run_all()
    
    # 生成汇总报告
    report_file = os.path.join(compiler.results_dir, "compilation_report.json")
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # 打印汇总统计
    total = len(results)
    compile_success = sum(1 for r in results.values() if r['compile_success'])
    run_success = sum(1 for r in results.values() if r['run_success'])
    
    print(f"\n=== 编译运行统计 ===")
    print(f"总文件数: {total}")
    print(f"编译成功: {compile_success}/{total} ({compile_success/total*100:.1f}%)")
    print(f"运行成功: {run_success}/{total} ({run_success/total*100:.1f}%)")
    
    # 输出失败的案例
    failed_cases = [name for name, result in results.items() 
                   if not result['compile_success'] or not result['run_success']]
    
    if failed_cases:
        print(f"\n失败的案例 ({len(failed_cases)}):")
        for case in failed_cases:
            result = results[case]
            if not result['compile_success']:
                print(f"  {case}: 编译失败 - {result['compile_error'][:100]}...")
            elif not result['run_success']:
                print(f"  {case}: 运行失败 - {result['stderr'][:100]}...")
    
    compiler.generate_makefile()
    print(f"\n详细报告保存到: {report_file}")


if __name__ == "__main__":
    main()
