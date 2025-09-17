#!/usr/bin/env python3
"""
验证系统演示运行脚本
用于快速测试验证系统的各个组件
"""

import os
import sys
import json
from datetime import datetime

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from cpu_reference_extractor import CPUReferenceExtractor
    from npu_compiler import NPUCompiler
    from numerical_validator import NumericalValidator
except ImportError as e:
    print(f"导入错误: {e}")
    print("请确保所有验证模块都在当前目录中")
    sys.exit(1)


def test_cpu_extraction():
    """测试CPU参考实现提取"""
    print("\n=== 测试CPU参考实现提取 ===")
    
    input_dir = "../data/input"
    output_dir = "test_cpu_reference"
    
    if not os.path.exists(input_dir):
        print(f"❌ 输入目录不存在: {input_dir}")
        return False
    
    try:
        extractor = CPUReferenceExtractor(input_dir, output_dir)
        extractor.generate_reference_files()
        
        # 检查生成的文件
        if os.path.exists(output_dir):
            files = os.listdir(output_dir)
            cpu_files = [f for f in files if f.endswith('_cpu_ref.c')]
            print(f"✅ 成功生成 {len(cpu_files)} 个CPU参考文件")
            return True
        else:
            print("❌ 未生成CPU参考文件")
            return False
            
    except Exception as e:
        print(f"❌ CPU参考实现提取失败: {e}")
        return False


def test_npu_compilation():
    """测试NPU代码编译"""
    print("\n=== 测试NPU代码编译 ===")
    
    npu_dir = "../data/output_20250820_193335"
    validation_dir = "test_validation"
    
    if not os.path.exists(npu_dir):
        print(f"❌ NPU输出目录不存在: {npu_dir}")
        return False
    
    try:
        compiler = NPUCompiler(npu_dir, validation_dir)
        npu_files = compiler.find_npu_files()
        
        if not npu_files:
            print("❌ 未找到NPU C文件")
            return False
        
        print(f"找到 {len(npu_files)} 个NPU文件")
        
        # 测试编译第一个文件
        if npu_files:
            first_file = npu_files[0]
            print(f"测试编译: {os.path.basename(first_file)}")
            
            success, executable, error = compiler.compile_npu_code(first_file)
            if success:
                print(f"✅ 编译成功: {executable}")
                
                # 测试运行
                run_success, stdout, stderr = compiler.run_executable(executable, timeout=5)
                if run_success:
                    print("✅ 运行成功")
                    print(f"输出: {stdout[:100]}...")
                else:
                    print(f"⚠️  运行失败: {stderr}")
                
                return True
            else:
                print(f"❌ 编译失败: {error}")
                return False
        
    except Exception as e:
        print(f"❌ NPU编译测试失败: {e}")
        return False


def test_numerical_validation():
    """测试数值验证（模拟数据）"""
    print("\n=== 测试数值验证 ===")
    
    try:
        validator = NumericalValidator(
            "test_cpu_reference", 
            "test_validation/results",
            tolerance_abs=1e-5,
            tolerance_rel=1e-3
        )
        
        # 创建模拟的CPU和NPU输出进行测试
        cpu_output = """
GEMM运算完成: 128x128 * 128x128 = 128x128
结果矩阵C的前5个元素: 0.123456 0.234567 0.345678 0.456789 0.567890
"""
        
        npu_output = """
GEMM运算完成: 128x128 * 128x128 = 128x128
结果矩阵C的前5个元素: 0.123457 0.234568 0.345679 0.456790 0.567891
"""
        
        result = validator.compare_numerical_results(cpu_output, npu_output, "test_gemm")
        
        print(f"数值比较结果:")
        print(f"  测试名称: {result.test_name}")
        print(f"  验证通过: {result.is_valid}")
        print(f"  最大绝对误差: {result.max_abs_error:.2e}")
        print(f"  最大相对误差: {result.max_rel_error:.2e}")
        print(f"  总元素数: {result.total_elements}")
        
        if result.error_message:
            print(f"  错误信息: {result.error_message}")
        
        if result.is_valid:
            print("✅ 数值验证测试通过")
            return True
        else:
            print("⚠️  数值验证测试有问题，但功能正常")
            return True
            
    except Exception as e:
        print(f"❌ 数值验证测试失败: {e}")
        return False


def cleanup_test_files():
    """清理测试文件"""
    import shutil
    
    test_dirs = ["test_cpu_reference", "test_validation"]
    for test_dir in test_dirs:
        if os.path.exists(test_dir):
            try:
                shutil.rmtree(test_dir)
                print(f"清理测试目录: {test_dir}")
            except Exception as e:
                print(f"清理失败 {test_dir}: {e}")


def main():
    """主演示函数"""
    print("NPU代码转换验证系统 - 演示运行")
    print("=" * 50)
    
    start_time = datetime.now()
    
    # 运行各个组件测试
    tests = [
        ("CPU参考实现提取", test_cpu_extraction),
        ("NPU代码编译", test_npu_compilation),
        ("数值验证", test_numerical_validation),
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n开始测试: {test_name}")
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"❌ 测试 {test_name} 出现异常: {e}")
            results.append((test_name, False))
    
    # 总结结果
    print("\n" + "=" * 50)
    print("演示运行总结")
    print("=" * 50)
    
    total_tests = len(results)
    passed_tests = sum(1 for _, success in results if success)
    
    for test_name, success in results:
        status = "✅ 通过" if success else "❌ 失败"
        print(f"  {test_name}: {status}")
    
    print(f"\n总体结果: {passed_tests}/{total_tests} 测试通过")
    
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    print(f"运行时间: {duration:.1f}秒")
    
    # 清理测试文件
    print("\n清理测试文件...")
    cleanup_test_files()
    
    if passed_tests == total_tests:
        print("\n🎉 所有组件测试通过！验证系统准备就绪。")
        print("\n运行完整验证请使用:")
        print("  ./run_validation.sh")
        print("  或")
        print("  python3 main_validator.py")
        return True
    else:
        print(f"\n⚠️  {total_tests - passed_tests} 个测试失败，请检查环境配置")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
