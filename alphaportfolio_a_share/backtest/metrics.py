import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
from typing import Dict
from backtest.engine import BacktestResult


def print_metrics_table(results: Dict[str, BacktestResult]):
    """打印多策略对比表格"""
    print("\n" + "="*80)
    print(f"{'Strategy':<25} {'Ann.Return':<12} {'Ann.Vol':<12} {'Sharpe':<10} {'MDD':<10} {'Calmar':<10} {'Turnover':<10}")
    print("="*80)
    
    for name, result in results.items():
        print(f"{name:<25} {result.annual_return:>11.2%} {result.annual_volatility:>11.2%} "
              f"{result.sharpe_ratio:>9.4f} {result.max_drawdown:>9.2%} "
              f"{result.calmar_ratio:>9.4f} {result.avg_turnover:>9.4f}")
    
    print("="*80)


def generate_report(result: BacktestResult, benchmark_result=None):
    """生成文字报告"""
    report = []
    report.append("# AlphaPortfolio 回测报告")
    report.append(f"\n## 核心绩效指标")
    report.append(f"- 年化收益: {result.annual_return:.2%}")
    report.append(f"- 年化波动: {result.annual_volatility:.2%}")
    report.append(f"- Sharpe Ratio: {result.sharpe_ratio:.4f}")
    report.append(f"- 最大回撤: {result.max_drawdown:.2%}")
    report.append(f"- Calmar Ratio: {result.calmar_ratio:.4f}")
    report.append(f"- 平均换手率: {result.avg_turnover:.4f}")
    
    if benchmark_result:
        report.append(f"\n## 基准对比")
        report.append(f"- 策略超额收益: {result.annual_return - benchmark_result.annual_return:.2%}")
        report.append(f"- 策略Sharpe - 基准Sharpe: {result.sharpe_ratio - benchmark_result.sharpe_ratio:.4f}")
    
    return '\n'.join(report)
