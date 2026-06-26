#!/usr/bin/env python3
"""
AlphaPortfolio 训练脚本 (BaoStock版，免费，无需Token)
使用方法：
  C:\Python\Python312\python.exe train.py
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
from training.trainer import Trainer, RollingSharpeReward
from utils.config import ModelConfig
from utils.visualization import plot_training_history

if not logging.root.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logging.root.addHandler(handler)
    logging.root.setLevel(logging.INFO)

logger = logging.getLogger(__name__)

START_DATE = "2010-01-01"
END_DATE = "2024-12-31"


def parse_args():
    parser = argparse.ArgumentParser(description='AlphaPortfolio 训练 (BaoStock版，免费)')
    parser.add_argument('--epochs', type=int, default=30, help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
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
        use_lstm=cfg.use_lstm,
        lstm_hidden=cfg.lstm_hidden,
        lstm_layers=cfg.lstm_layers,
        lstm_bidirectional=cfg.lstm_bidirectional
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


def prepare_data(start_date=START_DATE, end_date=END_DATE):
    """准备数据：下载 + 特征工程 (BaoStock版, 历史成分股过滤)"""
    fetcher = BaoStockDataFetcher(data_dir='./data/raw')
    raw_dir = Path('./data/raw')
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. 获取历史 CSI300 成分股（训练/测试全期）
    logger.info("获取历史 CSI300 成分股...")
    historical_constituents = fetcher.get_historical_csi300_constituents(start_date, end_date)
    logger.info(f"  历史成分股记录: {len(historical_constituents)} 行, {len(historical_constituents['month'].unique())} 个月")
    
    # 获取当前成分股用于下载数据（已有缓存则直接读取）
    csi300 = fetcher.get_csi300_constituents()
    stock_codes = csi300['code'].tolist()
    logger.info(f"沪深300当前: {len(stock_codes)} 只")
    
    # 2. 加载日频数据
    logger.info("加载日频数据...")
    daily_data = {}
    for code in stock_codes:
        try:
            df = fetcher.get_daily_prices(code, start_date, end_date, adjustflag='2')
            if not df.empty:
                # BaoStock 列名是 'date'，重命名为 'trade_date' 以适配 FeatureEngineer
                df = df.rename(columns={'date': 'trade_date'})
                daily_data[code] = df
        except Exception as e:
            logger.warning(f"{code} 加载失败: {e}")
    logger.info(f"成功加载 {len(daily_data)} 只股票")
    
    # 3. 加载指数
    logger.info("加载指数数据...")
    index_daily = fetcher.get_index_daily('sh.000300', start_date, end_date)
    if not index_daily.empty:
        index_daily = index_daily.rename(columns={'date': 'trade_date'})
    
    # 4. 特征工程
    logger.info("构建特征...")
    engineer = FeatureEngineer(sequence_length=12)
    stock_data = {code: {'daily': df} for code, df in daily_data.items()}
    panel = engineer.build_feature_panel(stock_data, index_daily)
    if panel.empty:
        logger.error("特征面板为空，请检查数据")
        return None, None, None
    
    panel = engineer.preprocess_panel(panel)
    
    # 过滤：只保留历史 CSI300 成分股
    before_count = len(panel)
    panel = panel.merge(historical_constituents[['month', 'code']], on=['month', 'code'], how='inner')
    after_count = len(panel)
    logger.info(f"  Panel 过滤: {before_count} -> {after_count} 行 (历史成分股)")
    
    # 5. 计算月度回报
    logger.info("计算月度回报...")
    returns = {}
    for code, df in daily_data.items():
        df['month'] = pd.to_datetime(df['trade_date']).dt.to_period('M')
        monthly = df.groupby('month').last()['close'].pct_change().reset_index()
        monthly = monthly.rename(columns={'close': 'ret'})  # 避免列名混淆
        monthly['ret'] = monthly['ret'].fillna(0.0)
        monthly['code'] = code
        returns[code] = monthly
    
    returns_panel = pd.concat(returns.values(), ignore_index=True)
    # 过滤 returns_panel
    before_r = len(returns_panel)
    returns_panel = returns_panel.merge(historical_constituents[['month', 'code']], on=['month', 'code'], how='inner')
    logger.info(f"  Returns panel 过滤: {before_r} -> {len(returns_panel)} 行 (历史成分股)")
    
    # 6. 构建序列
    logger.info("构建序列...")
    all_months = sorted(panel['month'].unique())
    # build_sequences 返回 tuple: (sequences_dict, labels_dict, months_list, codes_dict)
    sequences, labels, seq_months, codes_dict = engineer.build_sequences(panel, all_months)
    
    # 只使用有完整序列的月份（前12个月因历史不足会被跳过）
    valid_months = sorted(sequences.keys())
    if len(valid_months) < 24:
        logger.error(f"有效月份不足: {len(valid_months)}，需要至少24个月")
        return None, None, None
    
    # 划分训练/测试集：前70%训练，后30%测试
    split_idx = int(len(valid_months) * 0.7)
    train_months = valid_months[:split_idx]
    test_months = valid_months[split_idx:]
    
    logger.info(f"有效月份: {len(valid_months)}，训练: {len(train_months)}，测试: {len(test_months)}")
    
    # 使用 codes_dict[month] 确保 returns_data 和 sequences 的股票数量一致
    returns_data = {}
    for month in valid_months:
        month_ret = returns_panel[returns_panel['month'] == month]
        if not month_ret.empty and month in sequences:
            actual_codes = codes_dict[month]
            ret_dict = dict(zip(month_ret['code'], month_ret['ret']))
            ret_array = np.array([ret_dict.get(s, 0.0) for s in actual_codes])
            returns_data[month] = torch.tensor(ret_array, dtype=torch.float32)
    
    train_data = {
        'features': {m: torch.tensor(sequences[m], dtype=torch.float32) for m in train_months if m in sequences},
        'returns': {m: returns_data[m] for m in train_months if m in returns_data},
        'months': train_months,
        'codes_dict': {m: codes_dict[m] for m in train_months if m in codes_dict}
    }
    
    test_data = {
        'features': {m: torch.tensor(sequences[m], dtype=torch.float32) for m in test_months if m in sequences},
        'returns': {m: returns_data[m] for m in test_months if m in returns_data},
        'months': test_months,
        'codes_dict': {m: codes_dict[m] for m in test_months if m in codes_dict}
    }
    
    logger.info(f"训练样本: {len(train_data['features'])} 月, 测试样本: {len(test_data['features'])} 月")
    return train_data, test_data, returns_panel


def main():
    args = parse_args()
    
    device = args.device if torch.cuda.is_available() else 'cpu'
    logger.info(f"使用设备: {device}")
    
    # 准备数据
    train_data, test_data, returns_panel = prepare_data()
    if train_data is None:
        return 1
    
    # 构建模型，动态推断 feature_dim
    sample_month = next(iter(train_data['features']))
    feature_dim = train_data['features'][sample_month].shape[-1]
    cfg = ModelConfig(feature_dim=feature_dim)
    model = build_model(cfg, feature_dim=feature_dim).to(device)
    logger.info(f"模型参数数: {sum(p.numel() for p in model.parameters())}")
    
    # 优化器
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-5)
    
    # 奖励函数
    reward_fn = RollingSharpeReward(risk_free_rate=0.025, window_size=6)
    
    # 训练器
    checkpoint_dir = Path('./results/checkpoints')
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    trainer = Trainer(model, optimizer, reward_fn, device=device, checkpoint_dir=checkpoint_dir, window_size=6)
    
    # 训练
    logger.info(f"\n开始训练 {args.epochs} 轮...")
    trainer.fit(train_data=train_data, val_data=test_data, epochs=args.epochs, 
                save_every=5, early_stop_patience=10)
    
    logger.info(f"\n训练完成！模型已保存到 {checkpoint_dir}")
    logger.info(f"  最佳模型: best_model.pt")
    logger.info(f"\n下一步：回测")
    logger.info(f"  C:\\Python\\Python312\\python.exe backtest.py")
    
    return 0


if __name__ == '__main__':
    exit(main())
