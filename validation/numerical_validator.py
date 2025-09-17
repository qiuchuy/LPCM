#!/usr/bin/env python3
"""
数值比较验证工具
比较CPU参考实现和NPU实现的数值结果
"""

import os
import re
import json
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass


@dataclass
class NumericalResult:
    """数值比较结果"""
    test_name: str
    is_valid: bool
    max_abs_error: float
    max_rel_error: float
    mean_abs_error: float
    mean_rel_error: float
    total_elements: int
    error_message: str = ""


class NumericalValidator:
    """数值验证器"""

    def __init__(self, 
                 cpu_ref_dir: str = "validation/cpu_reference",
                 npu_results_dir: str = "validation/results",
                 tolerance_abs: float = 1e-5,
                 tolerance_rel: float = 1e-3):
        self.cpu_ref_dir = cpu_ref_dir
        self.npu_results_dir = npu_results_dir
        self.tolerance_abs = tolerance_abs
        self.tolerance_rel = tolerance_rel

    def extract_numbers_from_output(self, text: str) -> List[float]:
        """从程序输出中提取数值"""
        # 匹配浮点数的正则表达式
        float_pattern = r'-?\d+\.?\d*(?:[eE][+-]?\d+)?'
        numbers = []
        
        # 按行处理，避免提取到不相关的数字（如数组大小等）
        lines = text.split('\n')
        
        for line in lines:
            # 跳过包含维度信息的行
            if any(keyword in line.lower() for keyword in ['大小', 'size', '维度', 'dimension', '完成', 'complete']):
                continue
            
            # 提取包含具体数值结果的行
            if any(keyword in line for keyword in ['元素', 'element', '结果', 'result', '=', ':', 'GELU', 'GEMM']):
                matches = re.findall(float_pattern, line)
                for match in matches:
                    try:
                        num = float(match)
                        # 过滤掉明显的索引或计数器（如0, 1, 2, 3, 4）
                        if not (num.is_integer() and 0 <= num <= 20):
                            numbers.append(num)
                    except ValueError:
                        continue
        
        return numbers

    def extract_matrix_results(self, text: str) -> List[float]:
        """提取矩阵运算结果"""
        numbers = []
        
        # 查找结果矩阵的行
        lines = text.split('\n')
        result_section = False
        
        for line in lines:
            # 检测结果输出开始
            if any(keyword in line for keyword in ['前', '元素', 'element', 'result', '结果']):
                result_section = True
                continue
            
            if result_section:
                # 提取这一行中的浮点数
                float_pattern = r'-?\d+\.?\d*(?:[eE][+-]?\d+)?'
                matches = re.findall(float_pattern, line)
                
                for match in matches:
                    try:
                        num = float(match)
                        # 只保留有意义的结果数值
                        if abs(num) > 1e-10:  # 避免零值
                            numbers.append(num)
                    except ValueError:
                        continue
                
                # 如果找到了空行，可能结果段结束了
                if not line.strip():
                    break
        
        return numbers

    def compare_numerical_results(self, cpu_output: str, npu_output: str, test_name: str) -> NumericalResult:
        """比较CPU和NPU的数值结果"""
        try:
            # 提取数值
            cpu_numbers = self.extract_numbers_from_output(cpu_output)
            npu_numbers = self.extract_numbers_from_output(npu_output)
            
            # 如果通用提取失败，尝试矩阵结果提取
            if len(cpu_numbers) < 3:
                cpu_numbers = self.extract_matrix_results(cpu_output)
            if len(npu_numbers) < 3:
                npu_numbers = self.extract_matrix_results(npu_output)
            
            # 检查数据长度
            if len(cpu_numbers) == 0:
                return NumericalResult(
                    test_name=test_name,
                    is_valid=False,
                    max_abs_error=float('inf'),
                    max_rel_error=float('inf'),
                    mean_abs_error=float('inf'),
                    mean_rel_error=float('inf'),
                    total_elements=0,
                    error_message="无法从CPU输出中提取数值"
                )
            
            if len(npu_numbers) == 0:
                return NumericalResult(
                    test_name=test_name,
                    is_valid=False,
                    max_abs_error=float('inf'),
                    max_rel_error=float('inf'),
                    mean_abs_error=float('inf'),
                    mean_rel_error=float('inf'),
                    total_elements=0,
                    error_message="无法从NPU输出中提取数值"
                )
            
            if len(cpu_numbers) != len(npu_numbers):
                return NumericalResult(
                    test_name=test_name,
                    is_valid=False,
                    max_abs_error=float('inf'),
                    max_rel_error=float('inf'),
                    mean_abs_error=float('inf'),
                    mean_rel_error=float('inf'),
                    total_elements=len(cpu_numbers),
                    error_message=f"数值数量不匹配: CPU={len(cpu_numbers)}, NPU={len(npu_numbers)}"
                )
            
            # 转换为numpy数组进行比较
            cpu_array = np.array(cpu_numbers)
            npu_array = np.array(npu_numbers)
            
            # 计算误差
            abs_errors = np.abs(cpu_array - npu_array)
            rel_errors = np.abs(abs_errors / (np.abs(cpu_array) + 1e-15))  # 避免除零
            
            max_abs_error = np.max(abs_errors)
            max_rel_error = np.max(rel_errors)
            mean_abs_error = np.mean(abs_errors)
            mean_rel_error = np.mean(rel_errors)
            
            # 判断是否通过验证
            is_valid = (max_abs_error <= self.tolerance_abs) or (max_rel_error <= self.tolerance_rel)
            
            return NumericalResult(
                test_name=test_name,
                is_valid=is_valid,
                max_abs_error=max_abs_error,
                max_rel_error=max_rel_error,
                mean_abs_error=mean_abs_error,
                mean_rel_error=mean_rel_error,
                total_elements=len(cpu_numbers),
                error_message="" if is_valid else f"数值误差超出容忍范围 (abs_tol={self.tolerance_abs}, rel_tol={self.tolerance_rel})"
            )
            
        except Exception as e:
            return NumericalResult(
                test_name=test_name,
                is_valid=False,
                max_abs_error=float('inf'),
                max_rel_error=float('inf'),
                mean_abs_error=float('inf'),
                mean_rel_error=float('inf'),
                total_elements=0,
                error_message=f"比较过程出错: {str(e)}"
            )

    def validate_all_tests(self) -> Dict[str, NumericalResult]:
        """验证所有测试用例"""
        results = {}
        
        # 查找所有NPU输出文件
        if not os.path.exists(self.npu_results_dir):
            print(f"NPU结果目录不存在: {self.npu_results_dir}")
            return results
        
        npu_output_files = [f for f in os.listdir(self.npu_results_dir) 
                           if f.endswith('_npu_output.txt')]
        
        print(f"找到 {len(npu_output_files)} 个NPU输出文件")
        
        for npu_file in npu_output_files:
            # 提取测试名称
            test_name = npu_file.replace('_npu_output.txt', '')
            
            # 读取NPU输出
            npu_path = os.path.join(self.npu_results_dir, npu_file)
            with open(npu_path, 'r', encoding='utf-8') as f:
                npu_output = f.read()
            
            # 查找对应的CPU参考输出
            cpu_ref_file = f"{test_name}_cpu_ref.output"
            cpu_ref_path = os.path.join(self.cpu_ref_dir, cpu_ref_file)
            
            if not os.path.exists(cpu_ref_path):
                results[test_name] = NumericalResult(
                    test_name=test_name,
                    is_valid=False,
                    max_abs_error=float('inf'),
                    max_rel_error=float('inf'),
                    mean_abs_error=float('inf'),
                    mean_rel_error=float('inf'),
                    total_elements=0,
                    error_message=f"找不到CPU参考输出文件: {cpu_ref_path}"
                )
                continue
            
            # 读取CPU参考输出
            with open(cpu_ref_path, 'r', encoding='utf-8') as f:
                cpu_output = f.read()
            
            # 进行数值比较
            print(f"验证 {test_name}...")
            result = self.compare_numerical_results(cpu_output, npu_output, test_name)
            results[test_name] = result
        
        return results

    def generate_validation_report(self, results: Dict[str, NumericalResult]) -> str:
        """生成验证报告"""
        total_tests = len(results)
        valid_tests = sum(1 for r in results.values() if r.is_valid)
        
        report = []
        report.append("=" * 80)
        report.append("NPU代码转换数值验证报告")
        report.append("=" * 80)
        report.append(f"总测试数: {total_tests}")
        report.append(f"通过验证: {valid_tests}")
        report.append(f"验证通过率: {valid_tests/total_tests*100:.1f}%" if total_tests > 0 else "无测试数据")
        report.append(f"绝对误差容忍度: {self.tolerance_abs}")
        report.append(f"相对误差容忍度: {self.tolerance_rel}")
        report.append("")
        
        # 通过的测试
        passed_tests = [name for name, result in results.items() if result.is_valid]
        if passed_tests:
            report.append(f"✅ 通过验证的测试 ({len(passed_tests)}):")
            for test_name in sorted(passed_tests):
                result = results[test_name]
                report.append(f"  {test_name}: 最大绝对误差={result.max_abs_error:.2e}, "
                             f"最大相对误差={result.max_rel_error:.2e}")
            report.append("")
        
        # 失败的测试
        failed_tests = [name for name, result in results.items() if not result.is_valid]
        if failed_tests:
            report.append(f"❌ 未通过验证的测试 ({len(failed_tests)}):")
            for test_name in sorted(failed_tests):
                result = results[test_name]
                report.append(f"  {test_name}:")
                report.append(f"    错误原因: {result.error_message}")
                if result.max_abs_error != float('inf'):
                    report.append(f"    最大绝对误差: {result.max_abs_error:.2e}")
                    report.append(f"    最大相对误差: {result.max_rel_error:.2e}")
                    report.append(f"    平均绝对误差: {result.mean_abs_error:.2e}")
                    report.append(f"    总元素数: {result.total_elements}")
                report.append("")
        
        report.append("=" * 80)
        
        return "\n".join(report)


def main():
    """主函数"""
    validator = NumericalValidator()
    
    print("开始数值验证...")
    results = validator.validate_all_tests()
    
    # 生成报告
    report = validator.generate_validation_report(results)
    print(report)
    
    # 保存报告到文件
    report_file = os.path.join(validator.npu_results_dir, "numerical_validation_report.txt")
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report)
    
    # 保存详细结果到JSON
    results_dict = {}
    for name, result in results.items():
        results_dict[name] = {
            'test_name': result.test_name,
            'is_valid': result.is_valid,
            'max_abs_error': result.max_abs_error if result.max_abs_error != float('inf') else None,
            'max_rel_error': result.max_rel_error if result.max_rel_error != float('inf') else None,
            'mean_abs_error': result.mean_abs_error if result.mean_abs_error != float('inf') else None,
            'mean_rel_error': result.mean_rel_error if result.mean_rel_error != float('inf') else None,
            'total_elements': result.total_elements,
            'error_message': result.error_message
        }
    
    json_file = os.path.join(validator.npu_results_dir, "numerical_validation_results.json")
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(results_dict, f, indent=2, ensure_ascii=False)
    
    print(f"\n报告保存到: {report_file}")
    print(f"详细结果保存到: {json_file}")


if __name__ == "__main__":
    main()
