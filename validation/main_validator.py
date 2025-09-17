#!/usr/bin/env python3
"""
主验证脚本
整合所有验证流程，提供完整的NPU代码转换验证
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 导入其他验证模块
try:
    from cpu_reference_extractor import CPUReferenceExtractor
    from npu_compiler import NPUCompiler
    from numerical_validator import NumericalValidator
except ImportError as e:
    print(f"导入模块失败: {e}")
    print("请确保所有验证模块都在validation目录中")
    sys.exit(1)


class MainValidator:
    """主验证器"""

    def __init__(self, 
                 input_dir: str = "data/input",
                 npu_output_dir: str = "data/output_20250820_193335",
                 validation_dir: str = "validation"):
        self.input_dir = input_dir
        self.npu_output_dir = npu_output_dir
        self.validation_dir = validation_dir
        
        # 子目录
        self.cpu_ref_dir = os.path.join(validation_dir, "cpu_reference")
        self.results_dir = os.path.join(validation_dir, "results")
        self.reports_dir = os.path.join(validation_dir, "reports")
        
        # 创建目录
        os.makedirs(self.validation_dir, exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)

    def step1_extract_cpu_reference(self) -> bool:
        """步骤1: 提取CPU参考实现"""
        print("\n" + "="*60)
        print("步骤1: 提取CPU参考实现")
        print("="*60)
        
        try:
            extractor = CPUReferenceExtractor(self.input_dir, self.cpu_ref_dir)
            extractor.generate_reference_files()
            extractor.generate_makefile()
            
            # 编译CPU参考实现
            print("\n编译CPU参考实现...")
            import subprocess
            result = subprocess.run(
                ["make", "test"],
                cwd=self.cpu_ref_dir,
                capture_output=True,
                text=True
            )
            
            if result.returncode == 0:
                print("✅ CPU参考实现提取和编译成功")
                return True
            else:
                print(f"❌ CPU参考实现编译失败: {result.stderr}")
                return False
                
        except Exception as e:
            print(f"❌ 提取CPU参考实现失败: {e}")
            return False

    def step2_compile_npu_code(self) -> Dict[str, Any]:
        """步骤2: 编译和运行NPU代码"""
        print("\n" + "="*60)
        print("步骤2: 编译和运行NPU代码")
        print("="*60)
        
        try:
            print(f"创建NPUCompiler: npu_dir={self.npu_output_dir}, validation_dir={self.validation_dir}")
            compiler = NPUCompiler(self.npu_output_dir, self.validation_dir)
            
            print("开始调用compile_and_run_all...")
            results = compiler.compile_and_run_all()
            print(f"compile_and_run_all完成，结果数量: {len(results)}")
            
            print("生成Makefile...")
            compiler.generate_makefile()
            
            # 统计结果
            total = len(results)
            compile_success = sum(1 for r in results.values() if r['compile_success'])
            run_success = sum(1 for r in results.values() if r['run_success'])
            
            print(f"✅ NPU代码编译运行完成")
            print(f"   编译成功率: {compile_success}/{total} ({compile_success/total*100:.1f}%)")
            print(f"   运行成功率: {run_success}/{total} ({run_success/total*100:.1f}%)")
            
            return results
            
        except Exception as e:
            import traceback
            print(f"❌ NPU代码编译运行失败: {e}")
            print("详细堆栈:")
            traceback.print_exc()
            return {}

    def step3_numerical_validation(self) -> Dict[str, Any]:
        """步骤3: 数值验证"""
        print("\n" + "="*60)
        print("步骤3: 数值验证比较")
        print("="*60)
        
        try:
            validator = NumericalValidator(self.cpu_ref_dir, self.results_dir)
            results = validator.validate_all_tests()
            
            # 生成报告
            report = validator.generate_validation_report(results)
            print(report)
            
            return results
            
        except Exception as e:
            print(f"❌ 数值验证失败: {e}")
            return {}

    def analyze_errors(self, compile_results: Dict[str, Any], 
                      numerical_results: Dict[str, Any]) -> Dict[str, List[str]]:
        """分析错误原因"""
        error_analysis = {
            'compilation_errors': [],
            'runtime_errors': [],
            'numerical_errors': [],
            'missing_npu_apis': [],
            'memory_errors': [],
            'logic_errors': []
        }
        
        # 分析编译错误
        for test_name, result in compile_results.items():
            if not result['compile_success']:
                error_msg = result['compile_error']
                
                if 'npu_layernorm' in error_msg:
                    error_analysis['missing_npu_apis'].append(
                        f"{test_name}: 缺少npu_layernorm API实现"
                    )
                elif 'undefined reference' in error_msg:
                    error_analysis['missing_npu_apis'].append(
                        f"{test_name}: 未定义的NPU API引用"
                    )
                elif 'syntax error' in error_msg or 'parse error' in error_msg:
                    error_analysis['compilation_errors'].append(
                        f"{test_name}: 语法错误 - {error_msg[:100]}..."
                    )
                else:
                    error_analysis['compilation_errors'].append(
                        f"{test_name}: 编译错误 - {error_msg[:100]}..."
                    )
            
            elif not result['run_success']:
                error_msg = result['stderr']
                
                if 'segmentation fault' in error_msg.lower():
                    error_analysis['memory_errors'].append(
                        f"{test_name}: 段错误，可能的内存访问问题"
                    )
                elif 'malloc' in error_msg or 'free' in error_msg:
                    error_analysis['memory_errors'].append(
                        f"{test_name}: 内存管理错误"
                    )
                else:
                    error_analysis['runtime_errors'].append(
                        f"{test_name}: 运行时错误 - {error_msg[:100]}..."
                    )
        
        # 分析数值错误
        for test_name, result in numerical_results.items():
            if not result.is_valid:
                if "无法提取数值" in result.error_message:
                    error_analysis['logic_errors'].append(
                        f"{test_name}: 输出格式问题，无法提取数值进行比较"
                    )
                elif "数量不匹配" in result.error_message:
                    error_analysis['logic_errors'].append(
                        f"{test_name}: CPU和NPU输出的数值数量不匹配"
                    )
                elif "超出容忍范围" in result.error_message:
                    error_analysis['numerical_errors'].append(
                        f"{test_name}: 数值精度不足 (最大绝对误差: {result.max_abs_error:.2e})"
                    )
                else:
                    error_analysis['numerical_errors'].append(
                        f"{test_name}: {result.error_message}"
                    )
        
        return error_analysis

    def generate_final_report(self, 
                            compile_results: Dict[str, Any],
                            numerical_results: Dict[str, Any],
                            error_analysis: Dict[str, List[str]]) -> str:
        """生成最终报告"""
        total_tests = len(compile_results)
        compile_success = sum(1 for r in compile_results.values() if r['compile_success'])
        run_success = sum(1 for r in compile_results.values() if r['run_success'])
        numerical_valid = sum(1 for r in numerical_results.values() if r.is_valid)
        
        # 计算总体成功率
        overall_success = sum(1 for test_name in compile_results.keys()
                             if (compile_results[test_name]['compile_success'] and 
                                 compile_results[test_name]['run_success'] and
                                 test_name in numerical_results and
                                 numerical_results[test_name].is_valid))
        
        report = []
        report.append("=" * 80)
        report.append("NPU代码转换验证最终报告")
        report.append("=" * 80)
        report.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"输入目录: {self.input_dir}")
        report.append(f"NPU输出目录: {self.npu_output_dir}")
        report.append("")
        
        # 总体统计
        report.append("📊 总体统计:")
        report.append(f"  总测试数: {total_tests}")
        report.append(f"  编译成功: {compile_success}/{total_tests} ({compile_success/total_tests*100:.1f}%)")
        report.append(f"  运行成功: {run_success}/{total_tests} ({run_success/total_tests*100:.1f}%)")
        report.append(f"  数值验证通过: {numerical_valid}/{len(numerical_results)} ({numerical_valid/len(numerical_results)*100 if numerical_results else 0:.1f}%)")
        report.append(f"  🎯 总体成功率: {overall_success}/{total_tests} ({overall_success/total_tests*100:.1f}%)")
        report.append("")
        
        # 成功的测试
        successful_tests = []
        for test_name in compile_results.keys():
            if (compile_results[test_name]['compile_success'] and 
                compile_results[test_name]['run_success'] and
                test_name in numerical_results and
                numerical_results[test_name].is_valid):
                successful_tests.append(test_name)
        
        if successful_tests:
            report.append(f"✅ 完全成功的测试 ({len(successful_tests)}):")
            for test_name in sorted(successful_tests):
                if test_name in numerical_results:
                    result = numerical_results[test_name]
                    report.append(f"  {test_name} (误差: abs={result.max_abs_error:.2e}, rel={result.max_rel_error:.2e})")
                else:
                    report.append(f"  {test_name}")
            report.append("")
        
        # 错误分析
        report.append("🔍 错误分析:")
        for error_type, errors in error_analysis.items():
            if errors:
                type_names = {
                    'compilation_errors': '编译错误',
                    'runtime_errors': '运行时错误', 
                    'numerical_errors': '数值精度错误',
                    'missing_npu_apis': '缺失NPU API',
                    'memory_errors': '内存错误',
                    'logic_errors': '逻辑错误'
                }
                report.append(f"  {type_names.get(error_type, error_type)} ({len(errors)}):")
                for error in errors:
                    report.append(f"    - {error}")
                report.append("")
        
        # 改进建议
        report.append("💡 改进建议:")
        
        if error_analysis['missing_npu_apis']:
            report.append("  1. 完善NPU运行时库:")
            report.append("     - 实现缺失的NPU API (如 npu_layernorm)")
            report.append("     - 检查API函数签名的一致性")
        
        if error_analysis['numerical_errors']:
            report.append("  2. 提高数值精度:")
            report.append("     - 检查NPU算法实现的数学正确性")
            report.append("     - 调整数值容忍度参数")
        
        if error_analysis['memory_errors']:
            report.append("  3. 修复内存管理:")
            report.append("     - 检查协处理器内存分配/释放")
            report.append("     - 验证数组边界访问")
        
        if error_analysis['logic_errors']:
            report.append("  4. 改进代码转换逻辑:")
            report.append("     - 优化LLM提示词以生成更准确的代码")
            report.append("     - 增加代码生成后的语法检查")
        
        report.append("")
        report.append("=" * 80)
        
        return "\n".join(report)

    def run_full_validation(self) -> bool:
        """运行完整验证流程"""
        print("开始NPU代码转换完整验证流程...")
        
        # 步骤1: 提取CPU参考实现
        if not self.step1_extract_cpu_reference():
            print("❌ 验证流程中断: CPU参考实现提取失败")
            return False
        
        # 步骤2: 编译运行NPU代码
        compile_results = self.step2_compile_npu_code()
        if not compile_results:
            print("❌ 验证流程中断: NPU代码编译失败")
            return False
        
        # 步骤3: 数值验证
        numerical_results = self.step3_numerical_validation()
        
        # 错误分析
        print("\n" + "="*60)
        print("步骤4: 错误分析和报告生成")
        print("="*60)
        
        error_analysis = self.analyze_errors(compile_results, numerical_results)
        
        # 生成最终报告
        final_report = self.generate_final_report(compile_results, numerical_results, error_analysis)
        print(final_report)
        
        # 保存报告
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = os.path.join(self.reports_dir, f"validation_report_{timestamp}.txt")
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(final_report)
        
        # 保存详细数据，确保JSON可序列化
        detailed_results = {
            'timestamp': timestamp,
            'compile_results': compile_results,
            'numerical_results': {name: {
                'test_name': r.test_name,
                'is_valid': bool(r.is_valid),  # 确保是Python bool
                'max_abs_error': float(r.max_abs_error) if r.max_abs_error != float('inf') else None,
                'max_rel_error': float(r.max_rel_error) if r.max_rel_error != float('inf') else None,
                'error_message': r.error_message
            } for name, r in numerical_results.items()},
            'error_analysis': error_analysis
        }
        
        json_file = os.path.join(self.reports_dir, f"validation_data_{timestamp}.json")
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(detailed_results, f, indent=2, ensure_ascii=False)
        
        print(f"\n📄 完整报告保存到: {report_file}")
        print(f"📊 详细数据保存到: {json_file}")
        
        # 计算总体成功率
        total_tests = len(compile_results)
        overall_success = sum(1 for test_name in compile_results.keys()
                             if (compile_results[test_name]['compile_success'] and 
                                 compile_results[test_name]['run_success'] and
                                 test_name in numerical_results and
                                 numerical_results[test_name].is_valid))
        
        success_rate = overall_success / total_tests * 100 if total_tests > 0 else 0
        print(f"\n🎯 总体转换成功率: {success_rate:.1f}% ({overall_success}/{total_tests})")
        
        return success_rate > 50  # 如果成功率超过50%认为基本成功


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="NPU代码转换验证工具")
    parser.add_argument("--input-dir", default="data/input", 
                       help="输入JSON文件目录")
    parser.add_argument("--npu-output-dir", default="data/output_20250820_193335",
                       help="NPU输出代码目录")
    parser.add_argument("--validation-dir", default="validation",
                       help="验证工作目录")
    
    args = parser.parse_args()
    
    # 检查必要目录
    if not os.path.exists(args.input_dir):
        print(f"❌ 输入目录不存在: {args.input_dir}")
        sys.exit(1)
    
    if not os.path.exists(args.npu_output_dir):
        print(f"❌ NPU输出目录不存在: {args.npu_output_dir}")
        sys.exit(1)
    
    # 创建验证器并运行
    validator = MainValidator(args.input_dir, args.npu_output_dir, args.validation_dir)
    
    success = validator.run_full_validation()
    
    if success:
        print("\n🎉 验证流程完成，总体成功!")
        sys.exit(0)
    else:
        print("\n⚠️  验证流程完成，但存在较多问题需要改进")
        sys.exit(1)


if __name__ == "__main__":
    main()
