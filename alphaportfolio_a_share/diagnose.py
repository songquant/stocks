#!/usr/bin/env python3
"""
诊断脚本 - 测试环境、导入和日志输出
用法：python3 diagnose.py
"""

import sys
import os
from pathlib import Path

print("=" * 60)
print("AlphaPortfolio 诊断脚本")
print("=" * 60)
print(f"Python 解释器: {sys.executable}")
print(f"Python 版本: {sys.version.split()[0]}")
print(f"当前工作目录: {Path.cwd()}")
print(f"脚本所在目录: {Path(__file__).parent.resolve()}")
print(f"sys.path[0]: {sys.path[0] if sys.path else 'empty'}")
print()

# 检查 sys.path 是否包含项目根目录
root = Path(__file__).parent.resolve()
print(f"项目根目录在 sys.path 中: {str(root) in sys.path}")
print()

# 检查 __init__.py
for sub in ["data", "models", "training", "backtest", "utils"]:
    init = root / sub / "__init__.py"
    print(f"[{sub}] __init__.py: {'✓ 存在' if init.exists() else '✗ 缺失!'}")

print()

# 测试导入
print("测试导入:")
try:
    from data.fetch_tushare import TushareDataFetcher
    print("  ✓ data.fetch_tushare")
except Exception as e:
    print(f"  ✗ data.fetch_tushare: {e}")

try:
    import tushare
    print(f"  ✓ tushare (version: {tushare.__version__})")
except Exception as e:
    print(f"  ✗ tushare: {e}")

try:
    import torch
    print(f"  ✓ torch (version: {torch.__version__})")
except Exception as e:
    print(f"  ✗ torch: {e}")

try:
    import pandas
    print(f"  ✓ pandas")
except Exception as e:
    print(f"  ✗ pandas: {e}")

try:
    import numpy
    print(f"  ✓ numpy")
except Exception as e:
    print(f"  ✗ numpy: {e}")

print()

# 测试 logging
import logging
print("测试 logging:")
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)
logger.info("INFO 级别日志")
logger.warning("WARNING 级别日志")
logger.error("ERROR 级别日志")
print("  如果上面没有红色/白色日志输出，说明 logging 有问题")

print()

# 测试 argparse
print("测试 argparse:")
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--token', type=str, default=None)
parser.add_argument('--start', type=str, default='20100101')
args = parser.parse_args(['--token', 'test_token_123', '--start', '20200101'])
print(f"  token = {args.token}")
print(f"  start = {args.start}")

print()
print("=" * 60)
print("诊断完成。如果上面有任何 ✗，请安装对应的包")
print("=" * 60)
