#!/usr/bin/env python3
"""
独立后台运行回测，将结果保存到文件
用法: python run_backtest_bg.py
"""
import sys, os, traceback, json
from pathlib import Path
import subprocess

# 设置工作目录
os.chdir(r'E:\data-ext\all_shiyan\alphaportfolio_a_share')

# 将项目根目录加入路径
PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import pandas as pd
import numpy as np
from data.fetch_baostock import BaoStockDataFetcher
from data.preprocess import FeatureEngineer
from models.srem import SREM
from models.caan import CAAN
from models.portfolio_generator import PortfolioGenerator, AlphaPortfolio
from backtest.engine import BacktestEngine, BenchmarkEngine
from backtest.metrics import print_metrics_table, generate_report
from utils.config import ModelConfig
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('backtest_bg.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

TEST_START = "2019-01-01"
TEST_END = "2024-12-31"

def build_model(cfg, feature_dim=None):
    if feature_dim is not None:
        cfg.feature_dim = feature_dim
    srem = SREM(
        feature_dim=cfg.feature_dim, d_model=cfg.d_model, num_heads=cfg.num_heads,
        d_ff=cfg.d_ff, num_te_layers=cfg.num_te_layers, dropout=cfg.dropout,
        seq_len=cfg.seq_len, use_lstm=cfg.use_lstm
    )
    caan = CAAN(
        representation_dim=srem.representation_dim, d_model=cfg.d_model,
        num_heads=cfg.caan_heads, d_k=cfg.caan_d_k, d_v=cfg.caan_d_v, dropout=cfg.dropout
    )
    gen = PortfolioGenerator(top_g_pct=cfg.top_g_pct, weight_method=cfg.weight_method, long_only=cfg.long_only)
    return AlphaPortfolio(srem, caan, gen)

def prepare_test_data():
    fetcher = BaoStockDataFetcher(data_dir='./data/raw')
    historical_constituents = fetcher.get_historical_csi300_constituents(TEST_START, TEST_END)
    logger.info(f"历史成分股记录: {len(historical_constituents)} 行, {len(historical_constituents['month'].unique())} 个月")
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
    panel = panel.merge(historical_constituents[['month', 'code']], on=['month', 'code'], how='inner')
    logger.info(f"Panel 过滤: {len(panel)} 行")
    returns = {}
    for code, df in daily_data.items():
        df['month'] = pd.to_datetime(df['trade_date']).dt.to_period('M')
        monthly = df.groupby('month').last()['close'].pct_change().reset_index()
        monthly = monthly.rename(columns={'close': 'ret'})
        monthly['ret'] = monthly['ret'].fillna(0.0)
        monthly['code'] = code
        returns[code] = monthly
    returns_panel = pd.concat(returns.values(), ignore_index=True)
    returns_panel = returns_panel.merge(historical_constituents[['month', 'code']], on=['month', 'code'], how='inner')
    logger.info(f"Returns panel 过滤: {len(returns_panel)} 行")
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
    try:
        logger.info("="*60)
        logger.info("开始回测")
        logger.info("="*60)
        
        device = 'cpu'
        test_data, returns_panel = prepare_test_data()
        if test_data is None:
            logger.error("数据准备失败")
            return 1
        
        sample_month = next(iter(test_data['features']))
        feature_dim = test_data['features'][sample_month].shape[-1]
        cfg = ModelConfig(feature_dim=feature_dim)
        model = build_model(cfg, feature_dim=feature_dim).to(device)
        
        checkpoint_path = Path('./results/checkpoints/best_model.pt')
        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"模型已加载: {checkpoint_path}")
        else:
            logger.error("模型文件不存在!")
            return 1
        
        logger.info("\n开始回测...")
        engine = BacktestEngine(transaction_cost=0.0015, risk_free_rate=0.025)
        result = engine.run(model, test_data['features'], test_data['returns'], test_data['months'], test_data.get('codes_dict'), device)
        
        benchmark = BenchmarkEngine(transaction_cost=0.0015)
        eq_result = benchmark.equal_weight(returns_panel, test_data['months'])
        
        logger.info("\n" + "="*60)
        logger.info("回测结果")
        logger.info("="*60)
        
        results = {'AlphaPortfolio': result, 'Equal Weight': eq_result}
        print_metrics_table(results)
        
        # 保存结果到文本
        report_dir = Path('./results/reports')
        report_dir.mkdir(parents=True, exist_ok=True)
        
        with open(report_dir / 'backtest_results_new.txt', 'w', encoding='utf-8') as f:
            f.write("Backtest Results (New Model - Historical CSI300 Constituents)\n")
            f.write("="*60 + "\n")
            f.write(f"AlphaPortfolio Annual Return:  {result.annual_return:.2%}\n")
            f.write(f"AlphaPortfolio Sharpe:         {result.sharpe_ratio:.4f}\n")
            f.write(f"AlphaPortfolio Max Drawdown:   {result.max_drawdown:.2%}\n")
            f.write(f"AlphaPortfolio Avg Turnover:   {result.avg_turnover:.4f}\n")
            f.write(f"Equal Weight Annual Return:    {eq_result.annual_return:.2%}\n")
            f.write(f"Equal Weight Sharpe:           {eq_result.sharpe_ratio:.4f}\n")
            f.write("="*60 + "\n")
        
        logger.info(f"\n结果已保存到: {report_dir / 'backtest_results_new.txt'}")
        return 0
    except Exception as e:
        logger.error(f"回测失败: {e}")
        traceback.print_exc()
        return 1

if __name__ == '__main__':
    exit(main())
