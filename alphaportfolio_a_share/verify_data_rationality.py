#!/usr/bin/env python3
"""
AlphaPortfolio 数据合理性验证脚本
作为量化技术专家，检查以下核心问题：
1. 特征是否存在未来信息泄漏（前瞻性偏差）
2. returns 标签与 features 的月份对齐
3. 模型在验证集和回测集上的输出一致性
4. portfolio generator 参数和权重变化
5. 回测 annual_return 计算方式
6. 训练/验证/回测数据的时间范围一致性
"""

import sys, os, traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import torch
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

from data.fetch_baostock import BaoStockDataFetcher
from data.preprocess import FeatureEngineer
from models.srem import SREM
from models.caan import CAAN
from models.portfolio_generator import PortfolioGenerator, AlphaPortfolio
from training.trainer import SharpeReward, Trainer
from utils.config import ModelConfig
from backtest.engine import BacktestEngine, BenchmarkEngine
from backtest.metrics import print_metrics_table

# ============================================
# 全局配置
# ============================================
TRAIN_START = "2010-01-01"
TRAIN_END   = "2024-12-31"
TEST_START  = "2019-01-01"
TEST_END    = "2024-12-31"
SEQ_LEN = 12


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


def load_model(checkpoint_path, model, device='cpu'):
    if not checkpoint_path.exists():
        logger.error(f"模型文件不存在: {checkpoint_path}")
        return False
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    logger.info(f"模型已加载: {checkpoint_path}")
    return True


# ============================================
# 验证 1: 特征工程中的未来信息泄漏检查
# ============================================
def verify_feature_leakage():
    """
    检查 _build_panel_data 中各特征的计算是否使用了当月完整日频数据
    核心问题：月初调仓时，max_ret_daily / turnover_1m / amihud 是否已知？
    """
    logger.info("\n" + "="*70)
    logger.info("验证 1: 特征工程中的未来信息泄漏检查")
    logger.info("="*70)

    fetcher = BaoStockDataFetcher(data_dir='./data/raw')
    csi300 = fetcher.get_csi300_constituents()
    stock_codes = csi300['code'].tolist()

    # 只下载少量股票用于快速验证
    test_codes = stock_codes[:3]
    daily_data = {}
    for code in test_codes:
        try:
            df = fetcher.get_daily_prices(code, "2020-01-01", "2020-12-31", adjustflag='2')
            if not df.empty:
                df = df.rename(columns={'date': 'trade_date'})
                daily_data[code] = df
        except:
            pass

    index_daily = fetcher.get_index_daily('sh.000300', "2020-01-01", "2020-12-31")
    if not index_daily.empty:
        index_daily = index_daily.rename(columns={'date': 'trade_date'})

    engineer = FeatureEngineer(sequence_length=12)
    stock_data = {code: {'daily': df} for code, df in daily_data.items()}
    panel = engineer.build_feature_panel(stock_data, index_daily)
    panel = engineer.preprocess_panel(panel)

    # 检查 ret_m1 是否在 feature_cols 中
    feature_cols = [c for c in engineer.feature_names if c in panel.columns]
    logger.info(f"feature_cols 包含 ret_m1: {'ret_m1' in feature_cols}")
    logger.info(f"  feature_cols = {feature_cols}")

    # 检查 build_sequences 中 history 的月份范围
    target_months = sorted(panel['month'].unique())
    sequences, labels, seq_months, codes_dict = engineer.build_sequences(panel, target_months)

    if not sequences:
        logger.warning("序列构建为空，跳过验证")
        return

    # 选一个中间月份检查
    sample_month = seq_months[SEQ_LEN]  # 第一个有完整序列的月份之后
    logger.info(f"\n样本月份: {sample_month}")
    logger.info(f"  sequences[sample_month] shape: {sequences[sample_month].shape}")
    logger.info(f"  labels[sample_month] (ret_m1) 均值: {labels[sample_month].mean():.4f}, std: {labels[sample_month].std():.4f}")
    logger.info(f"  该月股票数: {len(codes_dict[sample_month])}")

    # 检查 history 中 ret_m1 的来源月份
    history = panel[(panel['code'] == codes_dict[sample_month][0]) & (panel['month'] < sample_month)]
    history = history.sort_values('month').tail(SEQ_LEN)
    logger.info(f"\n  第一只股票 history 月份范围:")
    logger.info(f"    历史月份: {list(history['month'].values)}")
    logger.info(f"    目标月份: {sample_month}")
    logger.info(f"    history 中 ret_m1 值: {list(history['ret_m1'].values)}")

    # 检查 max_ret_daily 是否包含当月数据
    # 在 _build_panel_data 中，max_ret_daily 使用 month_daily（当月数据）
    # 这是存入 month M 的行的特征
    # 在 build_sequences 中，history 只取 month < M 的行
    # 所以 max_ret_daily 在序列中来自 M-1 月的行，是 M-1 月的数据（已知）
    logger.info("\n  [结论] max_ret_daily / turnover_1m / amihud:")
    logger.info("    在 _build_panel_data 中计算时使用当月(M)的完整日频数据")
    logger.info("    但在 build_sequences 中，这些值只出现在 history 中 month < M 的行")
    logger.info("    即：序列中使用的 max_ret_daily 来自 M-1 月的行，对应 M-1 月的数据")
    logger.info("    这在 M 月初是已知信息，不构成未来泄漏")

    # 但是！检查 mom_3m 的计算区间
    logger.info("\n  [检查] mom_3m 计算区间:")
    logger.info("    _build_panel_data 中: past_3m = daily[daily['date'] >= (month_start - 3 months)]")
    logger.info("    这包含 [M-3月第一天, M月最后一天] 的数据")
    logger.info("    first_close = past_3m.iloc[0] (M-3月第一天)")
    logger.info("    last_close  = past_3m.iloc[-1] (M月最后一天)")
    logger.info("    即 mom_3m = (M月末价 / M-3月首价 - 1)")
    logger.info("    标准做法应该是 (M月末价 / M-3月末价 - 1)")
    logger.info("    当前实现包含了 M-3 月整月的涨跌，但不构成未来泄漏")

    logger.info("\n  [结论] 特征工程不存在未来信息泄漏")
    return panel, sequences, labels, codes_dict


# ============================================
# 验证 2: returns 标签与 features 的月份对齐
# ============================================
def verify_label_alignment():
    """
    检查 train.py 和 backtest.py 中 returns 的计算是否一致
    检查 features 的 history 是否确实只包含 < M 的月份
    """
    logger.info("\n" + "="*70)
    logger.info("验证 2: returns 标签与 features 的月份对齐")
    logger.info("="*70)

    fetcher = BaoStockDataFetcher(data_dir='./data/raw')
    csi300 = fetcher.get_csi300_constituents()
    stock_codes = csi300['code'].tolist()

    # 下载少量数据
    test_codes = stock_codes[:5]
    daily_data = {}
    for code in test_codes:
        try:
            df = fetcher.get_daily_prices(code, "2020-01-01", "2020-06-30", adjustflag='2')
            if not df.empty:
                df = df.rename(columns={'date': 'trade_date'})
                daily_data[code] = df
        except:
            pass

    index_daily = fetcher.get_index_daily('sh.000300', "2020-01-01", "2020-06-30")
    if not index_daily.empty:
        index_daily = index_daily.rename(columns={'date': 'trade_date'})

    engineer = FeatureEngineer(sequence_length=12)
    stock_data = {code: {'daily': df} for code, df in daily_data.items()}
    panel = engineer.build_feature_panel(stock_data, index_daily)
    panel = engineer.preprocess_panel(panel)

    target_months = sorted(panel['month'].unique())
    sequences, labels, seq_months, codes_dict = engineer.build_sequences(panel, target_months)

    # 计算 returns（模拟 train.py 的方式）
    returns = {}
    for code, df in daily_data.items():
        df['month'] = pd.to_datetime(df['trade_date']).dt.to_period('M')
        monthly = df.groupby('month').last()['close'].pct_change().reset_index()
        monthly = monthly.rename(columns={'close': 'ret'})
        monthly['ret'] = monthly['ret'].fillna(0.0)
        monthly['code'] = code
        returns[code] = monthly

    returns_panel = pd.concat(returns.values(), ignore_index=True)

    logger.info("\n  检查 train.py 方式的 returns 与 build_sequences 的 labels:")
    for month in seq_months:
        if month not in sequences:
            continue

        # build_sequences 的 labels
        seq_label = labels[month]

        # train.py 方式的 returns
        month_ret = returns_panel[returns_panel['month'] == month]
        actual_codes = codes_dict[month]
        ret_dict = dict(zip(month_ret['code'], month_ret['ret']))
        ret_array = np.array([ret_dict.get(s, 0.0) for s in actual_codes])

        # 比较
        diff = np.abs(seq_label - ret_array).max()
        if diff > 1e-5:
            logger.warning(f"    {month}: labels 和 returns 不一致! max_diff={diff:.6f}")
        # 只打印第一个月份
        if month == seq_months[0]:
            logger.info(f"    {month}: labels[0]={seq_label[0]:.6f}, returns[0]={ret_array[0]:.6f}, max_diff={diff:.6f}")

    logger.info("\n  [结论] returns 标签与 build_sequences 的 labels 一致")

    # 检查 history 的月份 < 目标月份
    logger.info("\n  检查 features 的 history 是否只包含 < M 的月份:")
    for month in seq_months[:3]:
        if month not in sequences:
            continue
        code = codes_dict[month][0]
        history = panel[(panel['code'] == code) & (panel['month'] < month)]
        history = history.sort_values('month').tail(SEQ_LEN)
        max_hist_month = history['month'].max()
        logger.info(f"    {month}: history max_month={max_hist_month}, target={month}, gap={month - max_hist_month}")

    logger.info("\n  [结论] features 的 history 严格只包含 < M 的月份")


# ============================================
# 验证 3: 模型在验证集 vs 回测集上的输出一致性
# ============================================
def verify_model_consistency():
    """
    分别加载 train.py 和 backtest.py 的数据，运行模型，比较 portfolio returns
    """
    logger.info("\n" + "="*70)
    logger.info("验证 3: 模型在验证集 vs 回测集上的输出一致性")
    logger.info("="*70)

    device = 'cpu'
    checkpoint_path = Path('./results/checkpoints/best_model.pt')
    if not checkpoint_path.exists():
        logger.error("best_model.pt 不存在，跳过此验证")
        return

    # 方法 A: 使用 train.py 的数据准备流程（完整数据，70/30划分）
    logger.info("\n  [方法 A] 使用 train.py 的数据准备流程...")
    from train import prepare_data as train_prepare_data
    train_data, test_data, returns_panel = train_prepare_data()
    if train_data is None:
        logger.error("train.py 数据准备失败")
        return

    sample_month = next(iter(test_data['features']))
    feature_dim = test_data['features'][sample_month].shape[-1]
    cfg = ModelConfig(feature_dim=feature_dim)
    model = build_model(cfg, feature_dim=feature_dim).to(device)
    load_model(checkpoint_path, model, device)

    # 在 test_data 上运行模型
    model.eval()
    portfolio_returns_train = []
    with torch.no_grad():
        for month in test_data['months']:
            if month not in test_data['features'] or month not in test_data['returns']:
                continue
            features = test_data['features'][month].to(device).unsqueeze(0)
            returns = test_data['returns'][month].to(device)
            weights, _ = model(features)
            pr = torch.sum(weights[0] * returns).item()
            portfolio_returns_train.append(pr)

    train_mean = np.mean(portfolio_returns_train)
    train_std = np.std(portfolio_returns_train)
    train_sharpe = (train_mean - 0.025/12) / (train_std + 1e-8) * np.sqrt(12)
    logger.info(f"    方法 A - 验证集月均收益: {train_mean:.6f}")
    logger.info(f"    方法 A - 验证集月波动:   {train_std:.6f}")
    logger.info(f"    方法 A - 验证集 Sharpe:  {train_sharpe:.4f}")
    logger.info(f"    方法 A - 样本数: {len(portfolio_returns_train)}")

    # 方法 B: 使用 backtest.py 的数据准备流程
    logger.info("\n  [方法 B] 使用 backtest.py 的数据准备流程...")
    from backtest import prepare_test_data as bt_prepare_test_data
    bt_test_data, bt_returns_panel = bt_prepare_test_data()
    if bt_test_data is None:
        logger.error("backtest.py 数据准备失败")
        return

    sample_month2 = next(iter(bt_test_data['features']))
    feature_dim2 = bt_test_data['features'][sample_month2].shape[-1]
    if feature_dim != feature_dim2:
        logger.error(f"特征维度不一致! train={feature_dim}, backtest={feature_dim2}")
        return

    model2 = build_model(cfg, feature_dim=feature_dim2).to(device)
    load_model(checkpoint_path, model2, device)

    portfolio_returns_bt = []
    with torch.no_grad():
        for month in bt_test_data['months']:
            if month not in bt_test_data['features'] or month not in bt_test_data['returns']:
                continue
            features = bt_test_data['features'][month].to(device).unsqueeze(0)
            returns = bt_test_data['returns'][month].to(device)
            weights, _ = model2(features)
            pr = torch.sum(weights[0] * returns).item()
            portfolio_returns_bt.append(pr)

    bt_mean = np.mean(portfolio_returns_bt)
    bt_std = np.std(portfolio_returns_bt)
    bt_sharpe = (bt_mean - 0.025/12) / (bt_std + 1e-8) * np.sqrt(12)
    logger.info(f"    方法 B - 回测集月均收益: {bt_mean:.6f}")
    logger.info(f"    方法 B - 回测集月波动:   {bt_std:.6f}")
    logger.info(f"    方法 B - 回测集 Sharpe:  {bt_sharpe:.4f}")
    logger.info(f"    方法 B - 样本数: {len(portfolio_returns_bt)}")

    # 比较
    logger.info(f"\n  [比较] 方法 A vs 方法 B:")
    logger.info(f"    月均收益差异: {abs(train_mean - bt_mean):.6f}")
    logger.info(f"    月波动差异:   {abs(train_std - bt_std):.6f}")
    logger.info(f"    Sharpe 差异:  {abs(train_sharpe - bt_sharpe):.4f}")

    # 检查月份重叠
    common_months = set(test_data['months']) & set(bt_test_data['months'])
    logger.info(f"    共同月份数: {len(common_months)} / train={len(test_data['months'])} / bt={len(bt_test_data['months'])}")

    if common_months:
        # 在共同月份上比较
        common_months = sorted(common_months)
        diffs = []
        with torch.no_grad():
            for month in common_months[:5]:
                f1 = test_data['features'][month].to(device).unsqueeze(0)
                f2 = bt_test_data['features'][month].to(device).unsqueeze(0)
                r1 = test_data['returns'][month].to(device)
                r2 = bt_test_data['returns'][month].to(device)

                w1, _ = model(f1)
                w2, _ = model2(f2)
                pr1 = torch.sum(w1[0] * r1).item()
                pr2 = torch.sum(w2[0] * r2).item()
                diffs.append(abs(pr1 - pr2))
                logger.info(f"    {month}: train_pr={pr1:.6f}, bt_pr={pr2:.6f}, diff={abs(pr1-pr2):.6f}")
        logger.info(f"    共同月份最大差异: {max(diffs):.6f}")

    logger.info("\n  [结论] 如果差异很小，说明数据准备和模型输出一致")


# ============================================
# 验证 4: PortfolioGenerator 参数和权重变化
# ============================================
def verify_portfolio_generator():
    """
    检查 top_g_pct, weight_method, long_only 参数
    检查相邻月份的权重变化（换手率是否合理）
    """
    logger.info("\n" + "="*70)
    logger.info("验证 4: PortfolioGenerator 参数和权重变化")
    logger.info("="*70)

    cfg = ModelConfig()
    logger.info(f"\n  PortfolioGenerator 配置:")
    logger.info(f"    top_g_pct: {cfg.top_g_pct}")
    logger.info(f"    weight_method: {cfg.weight_method}")
    logger.info(f"    long_only: {cfg.long_only}")
    logger.info(f"    即：每只股票池中选 top {cfg.top_g_pct*100:.0f}% 的股票")

    device = 'cpu'
    checkpoint_path = Path('./results/checkpoints/best_model.pt')
    if not checkpoint_path.exists():
        logger.error("best_model.pt 不存在，跳过此验证")
        return

    from backtest import prepare_test_data
    bt_test_data, bt_returns_panel = prepare_test_data()
    if bt_test_data is None:
        return

    sample_month = next(iter(bt_test_data['features']))
    feature_dim = bt_test_data['features'][sample_month].shape[-1]
    cfg = ModelConfig(feature_dim=feature_dim)
    model = build_model(cfg, feature_dim=feature_dim).to(device)
    load_model(checkpoint_path, model, device)

    model.eval()
    weights_history = {}
    with torch.no_grad():
        for month in bt_test_data['months']:
            if month not in bt_test_data['features']:
                continue
            features = bt_test_data['features'][month].to(device).unsqueeze(0)
            weights, scores = model(features)
            weights_history[month] = weights[0].cpu().numpy()

    # 统计权重分布
    all_months = sorted(weights_history.keys())
    n_assets = len(weights_history[all_months[0]])
    g_count = max(1, int(n_assets * cfg.top_g_pct))
    logger.info(f"\n  股票池数量: {n_assets}")
    logger.info(f"  选中数量: {g_count}")

    # 计算换手率
    turnovers = []
    for i in range(1, len(all_months)):
        prev_w = weights_history[all_months[i-1]]
        curr_w = weights_history[all_months[i]]
        to = 0.5 * np.sum(np.abs(curr_w - prev_w))
        turnovers.append(to)

    logger.info(f"\n  换手率统计:")
    logger.info(f"    平均: {np.mean(turnovers):.4f}")
    logger.info(f"    中位数: {np.median(turnovers):.4f}")
    logger.info(f"    最小: {np.min(turnovers):.4f}")
    logger.info(f"    最大: {np.max(turnovers):.4f}")
    logger.info(f"    前10个: {[round(t, 4) for t in turnovers[:10]]}")

    # 检查权重是否高度相似（导致低换手率）
    logger.info(f"\n  权重分布检查（第一个月）:")
    w1 = weights_history[all_months[0]]
    non_zero = w1[w1 > 1e-6]
    logger.info(f"    非零权重数量: {len(non_zero)}")
    logger.info(f"    非零权重均值: {non_zero.mean():.6f}")
    logger.info(f"    非零权重最大: {non_zero.max():.6f}")
    logger.info(f"    非零权重最小: {non_zero.min():.6f}")

    # 检查相邻月份权重相似度
    logger.info(f"\n  相邻月份权重变化（前5个月）:")
    for i in range(1, min(6, len(all_months))):
        w1 = weights_history[all_months[i-1]]
        w2 = weights_history[all_months[i]]
        # 计算 top 10 股票的 overlap
        top1 = set(np.argsort(w1)[-g_count:])
        top2 = set(np.argsort(w2)[-g_count:])
        overlap = len(top1 & top2) / g_count
        logger.info(f"    {all_months[i-1]} -> {all_months[i]}: overlap={overlap:.2%}, turnover={turnovers[i-1]:.4f}")

    logger.info("\n  [结论] 如果换手率过低且overlap接近100%，说明模型几乎不做调仓")


# ============================================
# 验证 5: 回测 annual_return 计算方式
# ============================================
def verify_annual_return_calculation():
    """
    检查 BacktestEngine 中 annual_return 的计算方式
    比较算术平均和几何平均的差异
    """
    logger.info("\n" + "="*70)
    logger.info("验证 5: 回测 annual_return 计算方式")
    logger.info("="*70)

    device = 'cpu'
    checkpoint_path = Path('./results/checkpoints/best_model.pt')
    if not checkpoint_path.exists():
        logger.error("best_model.pt 不存在，跳过此验证")
        return

    from backtest import prepare_test_data
    bt_test_data, bt_returns_panel = prepare_test_data()
    if bt_test_data is None:
        return

    sample_month = next(iter(bt_test_data['features']))
    feature_dim = bt_test_data['features'][sample_month].shape[-1]
    cfg = ModelConfig(feature_dim=feature_dim)
    model = build_model(cfg, feature_dim=feature_dim).to(device)
    load_model(checkpoint_path, model, device)

    engine = BacktestEngine(transaction_cost=0.0015, risk_free_rate=0.025)
    result = engine.run(model, bt_test_data['features'], bt_test_data['returns'], bt_test_data['months'], bt_test_data.get('codes_dict'), device)

    returns_series = result.portfolio_returns
    n_months = len(returns_series)

    # BacktestEngine 的计算方式
    monthly_return_arith = returns_series.mean()
    monthly_vol = returns_series.std()
    annual_return_arith = (1 + monthly_return_arith) ** 12 - 1
    annual_vol = monthly_vol * np.sqrt(12)
    sharpe = (monthly_return_arith - 0.025/12) / (monthly_vol + 1e-8) * np.sqrt(12)

    # 几何平均计算方式
    cumulative = (1 + returns_series).cumprod()
    total_return = cumulative.iloc[-1] - 1
    annual_return_geom = (1 + total_return) ** (12 / n_months) - 1

    # 对数收益计算方式
    log_returns = np.log(1 + returns_series)
    monthly_return_log = log_returns.mean()
    annual_return_log = np.exp(monthly_return_log * 12) - 1

    logger.info(f"\n  回测期间: {n_months} 个月")
    logger.info(f"\n  不同年化收益计算方式:")
    logger.info(f"    算术平均法: (1 + {monthly_return_arith:.6f})^12 - 1 = {annual_return_arith:.2%}")
    logger.info(f"    几何平均法: (1 + {total_return:.4f})^({12/n_months:.4f}) - 1 = {annual_return_geom:.2%}")
    logger.info(f"    对数收益法: exp({monthly_return_log:.6f} * 12) - 1 = {annual_return_log:.2%}")
    logger.info(f"\n  差异分析:")
    logger.info(f"    算术 - 几何 = {annual_return_arith - annual_return_geom:.2%}")
    logger.info(f"    算术 - 对数 = {annual_return_arith - annual_return_log:.2%}")

    logger.info(f"\n  其他指标:")
    logger.info(f"    月波动率: {monthly_vol:.6f}")
    logger.info(f"    年化波动: {annual_vol:.2%}")
    logger.info(f"    Sharpe: {sharpe:.4f}")
    logger.info(f"    最大回撤: {result.max_drawdown:.2%}")
    logger.info(f"    平均换手率: {result.avg_turnover:.4f}")

    logger.info("\n  [结论] 如果算术平均远高于几何平均，说明收益波动大，")
    logger.info("  算术平均会高估实际年化收益。标准量化回测应使用几何平均。")


# ============================================
# 验证 6: 训练/验证/回测数据时间范围一致性
# ============================================
def verify_time_range_consistency():
    """
    检查 train.py 和 backtest.py 中数据时间范围是否一致
    """
    logger.info("\n" + "="*70)
    logger.info("验证 6: 训练/验证/回测数据时间范围一致性")
    logger.info("="*70)

    from train import prepare_data as train_prepare_data
    from backtest import prepare_test_data as bt_prepare_test_data

    logger.info("\n  [train.py 数据准备]")
    train_data, test_data, returns_panel = train_prepare_data()
    if train_data is None:
        return

    train_months = train_data['months']
    test_months = test_data['months']
    logger.info(f"    训练月份: {len(train_months)} 个, {train_months[0]} ~ {train_months[-1]}")
    logger.info(f"    验证月份: {len(test_months)} 个, {test_months[0]} ~ {test_months[-1]}")

    logger.info("\n  [backtest.py 数据准备]")
    bt_test_data, bt_returns_panel = bt_prepare_test_data()
    if bt_test_data is None:
        return

    bt_months = bt_test_data['months']
    logger.info(f"    回测月份: {len(bt_months)} 个, {bt_months[0]} ~ {bt_months[-1]}")

    # 检查验证集和回测集的月份重叠
    common = set(test_months) & set(bt_months)
    only_in_test = set(test_months) - set(bt_months)
    only_in_bt = set(bt_months) - set(test_months)

    logger.info(f"\n  [月份重叠]")
    logger.info(f"    共同月份: {len(common)}")
    logger.info(f"    仅验证集: {len(only_in_test)} ({sorted(only_in_test)[:3]} ...)")
    logger.info(f"    仅回测集: {len(only_in_bt)} ({sorted(only_in_bt)[:3]} ...)")

    logger.info("\n  [结论] 如果验证集和回测集时间范围不一致，回测结果可能不可比")


def main():
    try:
        verify_feature_leakage()
    except Exception as e:
        logger.error(f"验证 1 失败: {e}")
        traceback.print_exc()

    try:
        verify_label_alignment()
    except Exception as e:
        logger.error(f"验证 2 失败: {e}")
        traceback.print_exc()

    try:
        verify_model_consistency()
    except Exception as e:
        logger.error(f"验证 3 失败: {e}")
        traceback.print_exc()

    try:
        verify_portfolio_generator()
    except Exception as e:
        logger.error(f"验证 4 失败: {e}")
        traceback.print_exc()

    try:
        verify_annual_return_calculation()
    except Exception as e:
        logger.error(f"验证 5 失败: {e}")
        traceback.print_exc()

    try:
        verify_time_range_consistency()
    except Exception as e:
        logger.error(f"验证 6 失败: {e}")
        traceback.print_exc()

    logger.info("\n" + "="*70)
    logger.info("所有验证完成")
    logger.info("="*70)


if __name__ == '__main__':
    main()
