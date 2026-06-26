"""
主实验脚本：AlphaPortfolio A股迁移

完整流程：
1. 数据获取（沪深300成分股）
2. 特征工程
3. 模型训练
4. 回测评估
5. 基准对比
"""

import sys
sys.path.append('.')

import pandas as pd
import numpy as np
import torch
from pathlib import Path
import argparse
import logging

from utils.config import get_default_config, get_lstm_config, get_light_config
from data.fetch_tushare import TushareDataFetcher
from data.preprocess import FeatureEngineer
from models.srem import SREM
from models.caan import CAAN
from models.portfolio_generator import PortfolioGenerator, AlphaPortfolio
from training.trainer import Trainer, SharpeReward
from backtest.engine import BacktestEngine, BenchmarkEngine
from backtest.metrics import print_metrics_table
from utils.visualization import plot_results

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='AlphaPortfolio A股实验')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test', 'backtest'])
    parser.add_argument('--config', type=str, default='default', choices=['default', 'lstm', 'light'])
    parser.add_argument('--tushare_token', type=str, default=None, help='Tushare API token')
    parser.add_argument('--data_dir', type=str, default='./data/raw')
    parser.add_argument('--results_dir', type=str, default='./results')
    return parser.parse_args()


def prepare_data(cfg, fetcher):
    """数据准备：获取、特征工程、构建序列"""
    logger.info("=== Phase 1: Data Preparation ===")
    
    # 1. 获取沪深300成分股
    csi300 = fetcher.get_csi300_constituents()
    stock_codes = csi300['con_code'].tolist() if 'con_code' in csi300.columns else csi300['ts_code'].tolist()
    logger.info(f"沪深300成分股数量: {len(stock_codes)}")
    
    # 2. 获取日频数据（批量）
    logger.info("Fetching daily prices...")
    daily_data = fetcher.get_daily_prices_multi(
        stock_codes, 
        start_date=cfg.data.start_date, 
        end_date=cfg.data.end_date
    )
    logger.info(f"成功获取 {len(daily_data)} 只股票日频数据")
    
    # 3. 获取指数数据（沪深300）
    logger.info("Fetching index data...")
    index_daily = fetcher.get_index_daily(
        ts_code='000300.SH',
        start_date=cfg.data.start_date,
        end_date=cfg.data.end_date
    )
    
    # 4. 特征工程
    logger.info("Building features...")
    engineer = FeatureEngineer(
        feature_names=cfg.feature.feature_names,
        sequence_length=cfg.feature.sequence_length,
        fillna_method=cfg.feature.fillna_method,
        outlier_clip=cfg.feature.outlier_clip,
        normalize_method=cfg.feature.normalize_method
    )
    
    # 构建股票数据字典
    stock_data = {}
    for code, df in daily_data.items():
        stock_data[code] = {'daily': df}
    
    panel = engineer.build_feature_panel(stock_data, index_daily)
    panel = engineer.preprocess_panel(panel)
    
    # 5. 获取月度回报
    logger.info("Computing monthly returns...")
    returns = {}
    for code, df in daily_data.items():
        if df.empty:
            continue
        df['month'] = pd.to_datetime(df['trade_date']).dt.to_period('M')
        monthly = df.groupby('month').last()['close'].pct_change().reset_index()
        monthly['code'] = code
        returns[code] = monthly
    
    returns_panel = pd.concat(returns.values(), ignore_index=True)
    returns_panel['month'] = pd.to_datetime(returns_panel['month'].dt.to_timestamp('M'))
    
    # 6. 构建序列
    logger.info("Building sequences...")
    all_months = sorted(panel['month'].unique())
    train_months = [m for m in all_months if m.strftime('%Y%m%d') <= cfg.data.train_end]
    test_months = [m for m in all_months if m.strftime('%Y%m%d') >= cfg.data.test_start]
    
    # 构建序列数据
    sequences = engineer.build_sequences(panel, train_months + test_months)
    
    # 构建回报数据
    returns_data = {}
    for month in train_months + test_months:
        month_ret = returns_panel[returns_panel['month'] == month]
        if not month_ret.empty:
            # 与序列中的股票对齐
            if month in sequences:
                stocks = panel[(panel['month'] == month)]['code'].unique()
                ret_dict = dict(zip(month_ret['code'], month_ret['close']))
                ret_array = np.array([ret_dict.get(s, 0.0) for s in stocks])
                returns_data[month] = torch.tensor(ret_array, dtype=torch.float32)
    
    # 准备训练数据
    train_data = {
        'features': {m: torch.tensor(sequences[m], dtype=torch.float32) for m in train_months if m in sequences},
        'returns': {m: returns_data[m] for m in train_months if m in returns_data},
        'months': train_months
    }
    
    test_data = {
        'features': {m: torch.tensor(sequences[m], dtype=torch.float32) for m in test_months if m in sequences},
        'returns': {m: returns_data[m] for m in test_months if m in returns_data},
        'months': test_months
    }
    
    logger.info(f"训练月份: {len(train_months)}, 测试月份: {len(test_months)}")
    
    return train_data, test_data, returns_panel


def build_model(cfg):
    """构建模型"""
    srem = SREM(
        feature_dim=cfg.model.feature_dim,
        d_model=cfg.model.d_model,
        num_heads=cfg.model.num_heads,
        d_ff=cfg.model.d_ff,
        num_te_layers=cfg.model.num_te_layers,
        dropout=cfg.model.dropout,
        seq_len=cfg.model.seq_len,
        use_lstm=cfg.model.use_lstm,
        lstm_hidden=cfg.model.lstm_hidden,
        lstm_layers=cfg.model.lstm_layers,
        lstm_bidirectional=cfg.model.lstm_bidirectional
    )
    
    caan = CAAN(
        representation_dim=srem.representation_dim,
        d_model=cfg.model.d_model,
        num_heads=cfg.model.caan_heads,
        d_k=cfg.model.caan_d_k,
        d_v=cfg.model.caan_d_v,
        dropout=cfg.model.dropout
    )
    
    gen = PortfolioGenerator(
        top_g_pct=cfg.model.top_g_pct,
        weight_method=cfg.model.weight_method,
        long_only=cfg.model.long_only
    )
    
    model = AlphaPortfolio(srem, caan, gen)
    return model


def main():
    args = parse_args()
    
    # 加载配置
    if args.config == 'default':
        cfg = get_default_config()
    elif args.config == 'lstm':
        cfg = get_lstm_config()
    else:
        cfg = get_light_config()
    
    # 设置Tushare token
    if args.tushare_token:
        cfg.data.tushare_token = args.tushare_token
    
    device = cfg.train.device if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    
    # 数据获取
    fetcher = TushareDataFetcher(token=cfg.data.tushare_token, data_dir=args.data_dir)
    
    # 准备数据
    train_data, test_data, returns_panel = prepare_data(cfg, fetcher)
    
    # 构建模型
    model = build_model(cfg).to(device)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    # 优化器
    if cfg.train.optimizer == 'sgd':
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=cfg.train.lr,
            momentum=cfg.train.momentum,
            weight_decay=cfg.train.weight_decay
        )
    else:
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay
        )
    
    # 奖励函数
    reward_fn = SharpeReward(
        risk_free_rate=cfg.backtest.risk_free_rate / 12,
        horizon=cfg.train.reward_horizon,
        transaction_cost=cfg.backtest.transaction_cost
    )
    
    # 训练器
    trainer = Trainer(
        model, optimizer, reward_fn,
        device=device,
        checkpoint_dir=Path(args.results_dir) / 'checkpoints'
    )
    
    if args.mode == 'train':
        # 初始训练
        logger.info("=== Phase 2: Training ===")
        trainer.fit(
            train_data=train_data,
            val_data=test_data,
            epochs=cfg.train.epochs,
            save_every=cfg.train.save_every,
            early_stop_patience=cfg.train.early_stop_patience
        )
    
    elif args.mode == 'test':
        # 加载最佳模型
        trainer.load_checkpoint('best_model.pt')
    
    # 回测
    logger.info("=== Phase 3: Backtesting ===")
    backtest_engine = BacktestEngine(
        transaction_cost=cfg.backtest.transaction_cost,
        risk_free_rate=cfg.backtest.risk_free_rate
    )
    
    result = backtest_engine.run(
        model, test_data['features'], test_data['returns'], test_data['months'], device
    )
    
    # 基准对比
    benchmark_engine = BenchmarkEngine(transaction_cost=cfg.backtest.transaction_cost)
    
    # 等权基准
    eq_result = benchmark_engine.equal_weight(returns_panel, test_data['months'])
    
    # 打印结果
    logger.info("\n=== AlphaPortfolio Results ===")
    logger.info(f"Annual Return: {result.annual_return:.2%}")
    logger.info(f"Annual Volatility: {result.annual_volatility:.2%}")
    logger.info(f"Sharpe Ratio: {result.sharpe_ratio:.4f}")
    logger.info(f"Max Drawdown: {result.max_drawdown:.2%}")
    logger.info(f"Calmar Ratio: {result.calmar_ratio:.4f}")
    logger.info(f"Avg Turnover: {result.avg_turnover:.4f}")
    
    logger.info("\n=== Equal Weight Benchmark ===")
    logger.info(f"Annual Return: {eq_result.annual_return:.2%}")
    logger.info(f"Sharpe Ratio: {eq_result.sharpe_ratio:.4f}")
    logger.info(f"Max Drawdown: {eq_result.max_drawdown:.2%}")
    
    # 可视化
    plot_results(result, eq_result, save_dir=Path(args.results_dir) / 'reports')
    
    logger.info("\nExperiment completed!")


if __name__ == '__main__':
    main()
