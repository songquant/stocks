import sys, logging, importlib.util
from pathlib import Path

# 加载 backtest.py 避免与 backtest/ 目录冲突
bt_path = Path('E:/data-ext/all_shiyan/alphaportfolio_a_share/backtest.py')
spec = importlib.util.spec_from_file_location("backtest_script", str(bt_path))
bt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bt)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

print("=" * 60)
print("历史成分股过滤效果测试")
print("=" * 60)

print("\n开始准备测试数据 (含历史成分股过滤)...")

test_data, returns_panel = bt.prepare_test_data()

if test_data is None:
    print("\n数据准备失败！")
    sys.exit(1)

print(f"\n--- 结果 ---")
print(f"有效月份: {len(test_data['months'])}")
print(f"features 样本: {len(test_data['features'])}")
print(f"returns 样本: {len(test_data['returns'])}")
print(f"returns_panel 总行数: {len(returns_panel)}")

import pandas as pd
month_counts = returns_panel.groupby('month').size()
print(f"\n每月股票数量统计:")
print(f"  平均: {month_counts.mean():.1f}")
print(f"  最小: {month_counts.min()}")
print(f"  最大: {month_counts.max()}")
print(f"  首月: {month_counts.index[0]} -> {month_counts.iloc[0]} 只")
print(f"  末月: {month_counts.index[-1]} -> {month_counts.iloc[-1]} 只")

print("\n测试完成，数据准备成功。")
print("\n如果每月股票数量稳定在 300 左右，说明过滤逻辑正确。")
print("如果每月数量差异很大（如 100-400），说明成分股变动确实显著。")
