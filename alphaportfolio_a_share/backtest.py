#!/usr/bin/env python3
"""
AlphaPortfolio 回测脚本 (BaoStock版，免费，无需Token)
使用方法：
  C:\Python\Python312\python.exe backtest.py
"""

import sys
import argparse
import logging
from pathlib import Path
import pandas as pd
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.fetch_baostock import BaoStockDataFetcher
from data.preprocess import FeatureEngineer
from models.srem import SREM
from models.caan import CAAN
from models.portfolio_generator import PortfolioGenerator, AlphaPortfolio
from backtest.engine import BacktestEngine, BenchmarkEngine
from backtest.metrics import print_metrics_table, generate_report
from utils.config import ModelConfig
from utils.visualization import plot_results, plot_comparison_table

if not logging.root.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logging.root.addHandler(handler)
    logging.root.setLevel(logging.INFO)

logger = logging.getLogger(__name__)

TEST_START = "2019-01-01"
TEST_END = "2024-12-31"


def parse_args():
    parser = argparse.ArgumentParser(description='AlphaPortfolio 回测 (BaoStock版，免费)')
    parser.add_argument('--device', type=str, default='cpu', help='cpu 或 cuda')
    return parser.parse_args()


def build_model(cfg, feature_dim=None):
    """构建模型，支持动态 feature_dim"""
    if feature_dim is not None:
        cfg.feature_dim = feature_dim
    srem = SREM(
        feature_dim=cfg.feature_dim,
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        d_ff=cfg.d_ff,
        num_te_layers=cfg.num_te_layers,
        dropout=cfg.dropout,
        seq_len=cfg.seq_len,
        use_lstm=cfg.use_lstm
    )
    caan = CAAN(
        representation_dim=srem.representation_dim,
        d_model=cfg.d_model,
        num_heads=cfg.caan_heads,
        d_k=cfg.caan_d_k,
        d_v=cfg.caan_d_v,
        dropout=cfg.dropout
    )
    gen = PortfolioGenerator(
        top_g_pct=cfg.top_g_pct,
        weight_method=cfg.weight_method,
        long_only=cfg.long_only
    )
    return AlphaPortfolio(srem, caan, gen)


def load_model(checkpoint_path, model, device='cpu'):
    if not checkpoint_path.exists():
        logger.error(f"模型文件不存在: {checkpoint_path}")
        return False
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    logger.info(f"模型已加载: {checkpoint_path}")
    return True


def prepare_test_data():
    """准备测试数据 (BaoStock版)"""
    fetcher = BaoStockDataFetcher(data_dir='./data/raw')
    
    # 获取历史成分股（按月查询）
    logger.info("获取历史 CSI300 成分股...")
    historical_constituents = fetcher.get_historical_csi300_constituents(TEST_START, TEST_END)
    logger.info(f"  历史成分股记录: {len(historical_constituents)} 行, {len(historical_constituents['month'].unique())} 个月")
    
    # 获取当前成分股（用于下载数据，已有缓存则直接读取）
    csi300 = fetcher.get_csi300_constituents()
    stock_codes = csi300['code'].tolist()
    
    daily_data = {}
    for code in stock_codes:
        try:
            df = fetcher.get_daily_prices(code, TEST_START, TEST_END, adjustflag='2')
            if not df.empty:
                df = df.rename(columns={'date': 'trade_date'})
                daily_data[code] = df
        except:
            pass
    
    index_daily = fetcher.get_index_daily('sh.000300', TEST_START, TEST_END)
    if not index_daily.empty:
        index_daily = index_daily.rename(columns={'date': 'trade_date'})
    
    engineer = FeatureEngineer(sequence_length=12)
    stock_data = {code: {'daily': df} for code, df in daily_data.items()}
    
    panel = engineer.build_feature_panel(stock_data, index_daily)
    if panel.empty:
        return None, None
    
    panel = engineer.preprocess_panel(panel)
    
    # 过滤：只保留历史 CSI300 成分股
    before_count = len(panel)
    panel = panel.merge(historical_constituents[['month', 'code']], on=['month', 'code'], how='inner')
    after_count = len(panel)
    logger.info(f"  Panel 过滤: {before_count} -> {after_count} 行 (历史成分股)")
    
    # 月度回报
    returns = {}
    for code, df in daily_data.items():
        df['month'] = pd.to_datetime(df['trade_date']).dt.to_period('M')
        monthly = df.groupby('month').last()['close'].pct_change().reset_index()
        monthly = monthly.rename(columns={'close': 'ret'})
        monthly['ret'] = monthly['ret'].fillna(0.0)
        monthly['code'] = code
        returns[code] = monthly
    
    returns_panel = pd.concat(returns.values(), ignore_index=True)
    # 过滤 returns_panel
    before_r = len(returns_panel)
    returns_panel = returns_panel.merge(historical_constituents[['month', 'code']], on=['month', 'code'], how='inner')
    logger.info(f"  Returns panel 过滤: {before_r} -> {len(returns_panel)} 行 (历史成分股)")
    
    # 构建序列
    test_months = sorted(panel['month'].unique())
    sequences, labels, seq_months, codes_dict = engineer.build_sequences(panel, test_months)
    
    returns_data = {}
    for month in test_months:
        month_ret = returns_panel[returns_panel['month'] == month]
        if not month_ret.empty and month in sequences:
            actual_codes = codes_dict[month]
            ret_dict = dict(zip(month_ret['code'], month_ret['ret']))
            ret_array = np.array([ret_dict.get(s, 0.0) for s in actual_codes])
            returns_data[month] = torch.tensor(ret_array, dtype=torch.float32)
    
    test_data = {
        'features': {m: torch.tensor(sequences[m], dtype=torch.float32) for m in test_months if m in sequences},
        'returns': {m: returns_data[m] for m in test_months if m in returns_data},
        'months': test_months,
        'codes_dict': codes_dict
    }
    
    return test_data, returns_panel


def main():
    args = parse_args()
    
    device = args.device if torch.cuda.is_available() else 'cpu'
    
    # 准备测试数据（先推断 feature_dim）
    test_data, returns_panel = prepare_test_data()
    if test_data is None:
        return 1
    
    sample_month = next(iter(test_data['features']))
    feature_dim = test_data['features'][sample_month].shape[-1]
    
    # 构建模型
    cfg = ModelConfig(feature_dim=feature_dim)
    model = build_model(cfg, feature_dim=feature_dim).to(device)
    
    # 加载训练好的模型
    checkpoint_path = Path('./results/checkpoints/best_model.pt')
    if not load_model(checkpoint_path, model, device):
        logger.error("请先运行训练: C:\\Python\\Python312\\python.exe train.py")
        return 1
    
    # 回测
    logger.info("\n开始回测...")
    engine = BacktestEngine(transaction_cost=0.0015, risk_free_rate=0.025)
    result = engine.run(model, test_data['features'], test_data['returns'], test_data['months'], test_data.get('codes_dict'), device)
    
    # 额外计算：算术平均年化收益（用于对比）
    returns_series = result.portfolio_returns
    n_months = len(returns_series)
    monthly_return_arith = returns_series.mean()
    annual_return_arith = (1 + monthly_return_arith) ** 12 - 1
    total_return = (1 + returns_series).prod() - 1
    annual_return_geom = (1 + total_return) ** (12 / n_months) - 1
    
    # 基准对比
    benchmark = BenchmarkEngine(transaction_cost=0.0015)
    eq_result = benchmark.equal_weight(returns_panel, test_data['months'])
    
    # 打印结果
    logger.info("\n" + "="*60)
    logger.info("回测结果（修复后）")
    logger.info("="*60)
    logger.info(f"  回测月份数: {n_months}")
    logger.info(f"  几何平均年化收益: {annual_return_geom:.2%}")
    logger.info(f"  算术平均年化收益: {annual_return_arith:.2%}")
    logger.info(f"  两者差异: {annual_return_arith - annual_return_geom:.2%}")
    logger.info(f"  总收益: {total_return:.2%}")
    logger.info("="*60)
    
    results = {
        'AlphaPortfolio': result,
        'Equal Weight': eq_result
    }
    print_metrics_table(results)
    
    # 保存结果（包含两种计算方式）
    report_dir = Path('./results/reports')
    report_dir.mkdir(parents=True, exist_ok=True)
    
    with open(report_dir / 'backtest_results_fixed.txt', 'w', encoding='utf-8') as f:
        f.write("Backtest Results (Fixed - Geometric Mean Annual Return)\n")
        f.write("="*60 + "\n")
        f.write(f"AlphaPortfolio Geometric Annual Return:  {annual_return_geom:.2%}\n")
        f.write(f"AlphaPortfolio Arithmetic Annual Return:  {annual_return_arith:.2%}\n")
        f.write(f"AlphaPortfolio Total Return:              {total_return:.2%}\n")
        f.write(f"AlphaPortfolio Sharpe:                    {result.sharpe_ratio:.4f}\n")
        f.write(f"AlphaPortfolio Max Drawdown:              {result.max_drawdown:.2%}\n")
        f.write(f"AlphaPortfolio Avg Turnover:              {result.avg_turnover:.4f}\n")
        f.write(f"Equal Weight Geometric Annual Return:     {eq_result.annual_return:.2%}\n")
        f.write(f"Equal Weight Sharpe:                      {eq_result.sharpe_ratio:.4f}\n")
        f.write("="*60 + "\n")
        f.write(f"\n注：年化收益已改为几何平均计算（标准量化做法）。\n")
        f.write(f"算术平均年化 = {annual_return_arith:.2%}，几何平均年化 = {annual_return_geom:.2%}\n")
    
    plot_results(result, eq_result, save_dir=report_dir)
    plot_comparison_table(results, save_dir=report_dir)
    
    logger.info(f"\n结果已保存到: {report_dir.absolute()}")
    logger.info(f"  backtest_results_fixed.txt")
    logger.info(f"  backtest_results.png")
    logger.info(f"  comparison_table.png")
    
    return 0


if __name__ == '__main__':
    exit(main())
