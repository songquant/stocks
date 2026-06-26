import sys
from pathlib import Path
# PROJECT_ROOT = Path(__file__).parent.parent.resolve()
# if str(PROJECT_ROOT) not in sys.path:
#     sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path
from backtest.engine import BacktestResult

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def plot_results(result, benchmark=None, save_dir=None):
    """绘制回测结果对比图"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    ax = axes[0, 0]
    # 转换 Period 索引为 timestamp 以便 matplotlib 绘制
    x_idx = result.cumulative_value.index.to_timestamp() if hasattr(result.cumulative_value.index, 'to_timestamp') else result.cumulative_value.index
    ax.plot(x_idx, result.cumulative_value.values, 
            label='AlphaPortfolio', linewidth=2, color='#1f77b4')
    if benchmark:
        x_idx_b = benchmark.cumulative_value.index.to_timestamp() if hasattr(benchmark.cumulative_value.index, 'to_timestamp') else benchmark.cumulative_value.index
        ax.plot(x_idx_b, benchmark.cumulative_value.values,
                label='Equal Weight', linewidth=2, color='#ff7f0e', alpha=0.7)
    ax.set_title('Cumulative Returns', fontsize=14)
    ax.set_ylabel('Portfolio Value')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    ax = axes[0, 1]
    ax.hist(result.portfolio_returns.values, bins=20, alpha=0.7, 
            label='AlphaPortfolio', color='#1f77b4', edgecolor='white')
    if benchmark:
        ax.hist(benchmark.portfolio_returns.values, bins=20, alpha=0.5,
                label='Equal Weight', color='#ff7f0e', edgecolor='white')
    ax.set_title('Monthly Return Distribution', fontsize=14)
    ax.set_xlabel('Monthly Return')
    ax.set_ylabel('Frequency')
    ax.legend()
    ax.axvline(x=0, color='black', linestyle='--', alpha=0.3)
    
    ax = axes[1, 0]
    rolling_sharpe = result.portfolio_returns.rolling(12).apply(
        lambda x: x.mean() / x.std() * np.sqrt(12) if x.std() > 0 else 0
    )
    ax.plot(rolling_sharpe.index, rolling_sharpe.values, 
            label='AlphaPortfolio', color='#1f77b4', linewidth=2)
    if benchmark:
        bench_rolling = benchmark.portfolio_returns.rolling(12).apply(
            lambda x: x.mean() / x.std() * np.sqrt(12) if x.std() > 0 else 0
        )
        ax.plot(bench_rolling.index, bench_rolling.values,
                label='Equal Weight', color='#ff7f0e', alpha=0.7)
    ax.set_title('Rolling Sharpe Ratio (12M)', fontsize=14)
    ax.set_ylabel('Sharpe Ratio')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)
    
    ax = axes[1, 1]
    cumulative = result.cumulative_value
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    ax.fill_between(drawdown.index, drawdown.values, 0, 
                     alpha=0.3, color='#d62728', label='AlphaPortfolio')
    ax.plot(drawdown.index, drawdown.values, color='#d62728', linewidth=1.5)
    if benchmark:
        bench_cum = benchmark.cumulative_value
        bench_max = bench_cum.cummax()
        bench_dd = (bench_cum - bench_max) / bench_max
        ax.fill_between(bench_dd.index, bench_dd.values, 0,
                         alpha=0.2, color='#ff7f0e', label='Equal Weight')
    ax.set_title('Drawdown', fontsize=14)
    ax.set_ylabel('Drawdown')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_dir / 'backtest_results.png', dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_training_history(history, save_dir=None):
    """绘制训练历史"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = history.get('epoch', [])
    if epochs and history.get('train_reward'):
        ax.plot(epochs, history['train_reward'], label='Train Sharpe', linewidth=2, marker='o')
    if epochs and history.get('val_reward'):
        ax.plot(epochs, history['val_reward'], label='Val Sharpe', linewidth=2, marker='s')
    
    ax.set_title('Training History', fontsize=14)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Sharpe Ratio')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_dir / 'training_history.png', dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_comparison_table(results, save_dir=None):
    """绘制多策略对比表格"""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis('tight')
    ax.axis('off')
    
    data = []
    for name, result in results.items():
        data.append([
            name,
            f"{result.annual_return:.2%}",
            f"{result.annual_volatility:.2%}",
            f"{result.sharpe_ratio:.4f}",
            f"{result.max_drawdown:.2%}",
            f"{result.calmar_ratio:.4f}",
            f"{result.avg_turnover:.4f}"
        ])
    
    columns = ['Strategy', 'Ann.Return', 'Ann.Vol', 'Sharpe', 'MDD', 'Calmar', 'Turnover']
    table = ax.table(cellText=data, colLabels=columns, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    for i in range(len(data)):
        table[(i+1, 0)].set_facecolor('#f0f0f0')
    
    ax.set_title('Strategy Comparison', fontsize=14, pad=20)
    
    plt.tight_layout()
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_dir / 'comparison_table.png', dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
