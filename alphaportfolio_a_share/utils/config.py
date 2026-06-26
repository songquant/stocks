import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
from dataclasses import dataclass
from typing import Optional, List, Tuple


@dataclass
class DataConfig:
    """数据配置"""
    data_source: str = 'tushare'
    tushare_token: str = os.environ.get('TUSHARE_TOKEN', 'your_token_here')
    start_date: str = '20100101'
    end_date: str = '20241231'
    train_end: str = '20181231'
    test_start: str = '20190101'
    universe: str = 'csi300'
    exclude_st: bool = True
    exclude_new: bool = True
    exclude_suspend: bool = True
    min_listing_months: int = 12


@dataclass
class FeatureConfig:
    """特征工程配置"""
    sequence_length: int = 12
    num_features: int = 24
    max_lag: int = 12
    fillna_method: str = 'forward_then_median'
    outlier_clip: float = 5.0
    normalize_method: str = 'zscore'
    feature_names = [
        'ret_m1', 'mom_3m', 'mom_6m', 'mom_12m',
        'volatility_12m', 'max_ret_daily',
        'ep_ttm', 'bp', 'sp_ttm', 'dp',
        'roe', 'roa', 'gross_profit_margin', 'net_profit_margin', 'asset_turnover',
        'asset_growth', 'revenue_growth', 'capex_to_asset', 'inv_to_asset',
        'turnover_1m', 'turnover_12m', 'amihud', 'log_market_cap',
        'market_volatility',
    ]


@dataclass
class ModelConfig:
    """模型架构配置"""
    d_model: int = 256
    num_heads: int = 4
    d_ff: int = 1024
    num_te_layers: int = 1
    dropout: float = 0.2
    use_lstm: bool = False
    lstm_hidden: int = 256
    lstm_layers: int = 2
    lstm_bidirectional: bool = True
    caan_heads: int = 4
    caan_d_k: int = 64
    caan_d_v: int = 64
    top_g_pct: float = 0.20
    weight_method: str = 'equal'
    long_only: bool = True
    feature_dim: int = 24
    seq_len: int = 12


@dataclass
class TrainConfig:
    """训练配置"""
    optimizer: str = 'sgd'
    lr: float = 1e-4
    weight_decay: float = 1e-5
    momentum: float = 0.9
    epochs: int = 30
    finetune_epochs: int = 6
    batch_size: int = 1
    reward_horizon: int = 12
    lr_schedule: List[Tuple[int, float]] = None
    early_stop_patience: int = 10
    device: str = 'cuda'
    seed: int = 42
    checkpoint_dir: str = './results/checkpoints'
    save_every: int = 5
    
    def __post_init__(self):
        if self.lr_schedule is None:
            self.lr_schedule = [(0, 1e-4), (2, 5e-5), (4, 1e-5)]


@dataclass
class BacktestConfig:
    """回测配置"""
    transaction_cost: float = 0.0015
    rebalance_freq: str = 'monthly'
    risk_free_rate: float = 0.025
    benchmark: str = '000300.SH'
    report_dir: str = './results/reports'
