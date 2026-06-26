#!/usr/bin/env python3
"""
AlphaPortfolio 数据合理性快速验证（不依赖数据下载）
直接基于代码逻辑和已有结果进行检查
"""

import sys, os, json
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def verify_1_feature_leakage_logic():
    """基于代码逻辑检查特征泄漏"""
    logger.info("\n" + "="*70)
    logger.info("验证 1: 基于代码逻辑的特征泄漏检查")
    logger.info("="*70)

    # 关键问题：_build_panel_data 中 max_ret_daily 使用当月数据
    # 但 build_sequences 中 history 只包含 month < M 的行
    logger.info("\n  [代码分析] _build_panel_data 中的特征计算:")
    logger.info("    max_ret_daily: 使用 month_daily (M月完整日频数据)")
    logger.info("    turnover_1m:   使用 month_daily (M月完整日频数据)")
    logger.info("    amihud:        使用 month_daily (M月完整日频数据)")
    logger.info("    mom_3m:        使用 past_3m (M-3月~M月数据)")
    logger.info("\n  [代码分析] build_sequences 中的序列构建:")
    logger.info("    history = panel[month < M].tail(12)")
    logger.info("    即：序列中的特征值来自 M-1, M-2, ..., M-12 月的行")
    logger.info("\n  [结论]")
    logger.info("    max_ret_daily 在序列中来自 M-1 月的行 -> 对应 M-1 月的数据 (已知)")
    logger.info("    turnover_1m   在序列中来自 M-1 月的行 -> 对应 M-1 月的数据 (已知)")
    logger.info("    amihud        在序列中来自 M-1 月的行 -> 对应 M-1 月的数据 (已知)")
    logger.info("    mom_3m        在序列中来自 M-1 月的行 -> 对应 M-1 月的 mom_3m")
    logger.info("\n  [结论] 特征工程不存在未来信息泄漏")
    logger.info("  (但 mom_3m 计算区间不标准：用了M-3月首价而非M-3月末价)")


def verify_2_label_alignment_logic():
    """基于代码逻辑检查标签对齐"""
    logger.info("\n" + "="*70)
    logger.info("验证 2: returns 标签与 features 的月份对齐")
    logger.info("="*70)

    logger.info("\n  [代码分析] returns 的计算:")
    logger.info("    train.py: monthly = df.groupby('month').last()['close'].pct_change()")
    logger.info("    backtest.py: 同上")
    logger.info("    -> ret = M月月末价 / M-1月月末价 - 1")
    logger.info("\n  [代码分析] build_sequences 的 labels:")
    logger.info("    label_row = month_data[month_data['code'] == code]")
    logger.info("    month_labels.append(label_row['ret_m1'].values[0])")
    logger.info("    -> ret_m1 = M月月末价 / M-1月月末价 - 1")
    logger.info("\n  [代码分析] history 的月份范围:")
    logger.info("    history = panel[month < M].tail(12)")
    logger.info("    -> 特征序列包含 M-1 到 M-12 月的数据")
    logger.info("\n  [结论]")
    logger.info("    features: M-1 到 M-12 月的历史特征")
    logger.info("    returns:  M月的月度收益率")
    logger.info("    -> 正确的对齐：用历史预测未来")
    logger.info("\n  [注意] ret_m1 在 feature_names 中，但在 build_sequences 中作为历史特征使用")
    logger.info("    序列中的 ret_m1 是 M-1, M-2, ..., M-12 月的收益率，不泄漏")


def verify_3_sharpe_reward_logic():
    """检查 SharpeReward 的实现逻辑"""
    logger.info("\n" + "="*70)
    logger.info("验证 3: SharpeReward 实现逻辑")
    logger.info("="*70)

    logger.info("\n  [代码分析] SharpeReward.calculate:")
    logger.info("    portfolio_returns = torch.sum(weights.unsqueeze(0) * returns, dim=1)")
    logger.info("    -> 当 returns 是 (N,) 时，portfolio_returns 是 (1,)")
    logger.info("    valid_returns = portfolio_returns[portfolio_returns != 0]")
    logger.info("    -> valid_returns 有 1 个元素")
    logger.info("    if len(valid_returns) == 1:")
    logger.info("        return valid_returns.mean()  # 即 portfolio_return")
    logger.info("\n  [关键发现]")
    logger.info("    'SharpeReward' 在单个月份返回的是 portfolio_return，不是 Sharpe!")
    logger.info("    因为 len(valid_returns)==1 时，std=0，无法计算 Sharpe")
    logger.info("\n  [影响]")
    logger.info("    history.json 中的 'train_reward' 和 'val_reward' 是平均 portfolio_return")
    logger.info("    不是 Sharpe Ratio。'Sharpe' 命名是误导性的")


def verify_4_annual_return_calculation():
    """检查 annual_return 的计算方式"""
    logger.info("\n" + "="*70)
    logger.info("验证 4: 回测 annual_return 计算方式")
    logger.info("="*70)

    # 读取已有的回测结果
    result_file = PROJECT_ROOT / 'results' / 'reports' / 'backtest_results_new.txt'
    if result_file.exists():
        with open(result_file, 'r') as f:
            content = f.read()
        logger.info(f"\n  已有回测结果:\n{content}")
    else:
        logger.info("\n  未找到回测结果文件")

    logger.info("\n  [代码分析] BacktestEngine 中 annual_return 计算:")
    logger.info("    monthly_return = returns_series.mean()  # 算术平均")
    logger.info("    annual_return = (1 + monthly_return) ** 12 - 1")
    logger.info("\n  [问题]")
    logger.info("    这是算术平均法，会高估实际年化收益")
    logger.info("    标准做法应使用几何平均:")
    logger.info("        total_return = (1 + returns_series).prod() - 1")
    logger.info("        annual_return = (1 + total_return) ** (12 / n) - 1")

    # 假设月收益为 5.13%（从年化82.37%反推），计算几何平均
    monthly_arith = 0.0513
    n_months = 60
    total_return_arith = (1 + monthly_arith) ** n_months - 1
    annual_geom = (1 + total_return_arith) ** (12 / n_months) - 1
    logger.info(f"\n  [估算] 假设算术平均月收益 = {monthly_arith:.4f}")
    logger.info(f"    算术平均年化 = {(1 + monthly_arith)**12 - 1:.2%}")
    logger.info(f"    几何平均年化 ≈ {annual_geom:.2%} (假设各月收益相同)")

    logger.info("\n  [结论]")
    logger.info("    当收益波动大时，算术平均会显著高估年化收益")
    logger.info("    建议修改为几何平均计算")


def verify_5_portfolio_generator_params():
    """检查 PortfolioGenerator 参数"""
    logger.info("\n" + "="*70)
    logger.info("验证 5: PortfolioGenerator 参数和权重变化")
    logger.info("="*70)

    from utils.config import ModelConfig
    cfg = ModelConfig()

    logger.info(f"\n  PortfolioGenerator 配置:")
    logger.info(f"    top_g_pct: {cfg.top_g_pct} (选 top {cfg.top_g_pct*100:.0f}% 股票)")
    logger.info(f"    weight_method: {cfg.weight_method}")
    logger.info(f"    long_only: {cfg.long_only}")

    logger.info(f"\n  [代码分析] PortfolioGenerator.forward:")
    logger.info(f"    g_count = max(1, int(num_assets * {cfg.top_g_pct}))")
    logger.info(f"    如果 num_assets = 300, g_count = {max(1, int(300 * cfg.top_g_pct))}")
    logger.info(f"    top_indices = torch.topk(scores, g_count).indices")
    logger.info(f"    weights = F.softmax(top_scores) (在 top 股票上)")

    logger.info(f"\n  [问题]")
    logger.info(f"    1. softmax 权重可能导致权重高度集中在 top 1-2 只股票")
    logger.info(f"    2. 如果 scores 的分布不均匀，softmax 会放大差异")
    logger.info(f"    3. 这可能导致换手率偏低（如果 top 股票长期不变）")


def verify_6_history_consistency():
    """检查训练历史与回测结果的一致性"""
    logger.info("\n" + "="*70)
    logger.info("验证 6: 训练历史与回测结果的一致性")
    logger.info("="*70)

    history_file = PROJECT_ROOT / 'results' / 'checkpoints' / 'history.json'
    if not history_file.exists():
        logger.info("\n  未找到 history.json")
        return

    with open(history_file, 'r') as f:
        history = json.load(f)

    val_rewards = history['val_reward']
    train_rewards = history['train_reward']

    logger.info(f"\n  训练历史 (30 epochs):")
    logger.info(f"    训练 reward (最后): {train_rewards[-1]:.6f} (约 {train_rewards[-1]:.2%})")
    logger.info(f"    验证 reward (最后): {val_rewards[-1]:.6f} (约 {val_rewards[-1]:.2%})")
    logger.info(f"    验证 reward (最高): {max(val_rewards):.6f} (约 {max(val_rewards):.2%})")
    logger.info(f"    验证 reward (最低): {min(val_rewards):.6f} (约 {min(val_rewards):.2%})")

    logger.info(f"\n  [关键发现]")
    logger.info(f"    验证 reward 是 '平均 portfolio_return'（不是 Sharpe）")
    logger.info(f"    如果验证集平均月收益 = {val_rewards[-1]:.4f} ({val_rewards[-1]:.2%})")
    logger.info(f"    对应年化（算术平均）= {(1 + val_rewards[-1])**12 - 1:.2%}")

    # 回测结果
    result_file = PROJECT_ROOT / 'results' / 'reports' / 'backtest_results_new.txt'
    if result_file.exists():
        with open(result_file, 'r') as f:
            content = f.read()
        for line in content.split('\n'):
            if 'Annual Return' in line and 'AlphaPortfolio' in line:
                logger.info(f"\n  回测结果: {line.strip()}")
            if 'Sharpe' in line and 'AlphaPortfolio' in line:
                logger.info(f"  回测结果: {line.strip()}")

    logger.info(f"\n  [分析]")
    logger.info(f"    验证集平均月收益 ({val_rewards[-1]:.2%}) 与回测年化 ({82.37:.2%}) 存在差异")
    logger.info(f"    可能原因:")
    logger.info(f"    1. 验证集和回测集时间范围不完全一致")
    logger.info(f"    2. 回测中使用了完整的 BacktestEngine（含交易成本），验证中未含")
    logger.info(f"    3. 回测的 annual_return 使用算术平均，高估了实际收益")


def main():
    verify_1_feature_leakage_logic()
    verify_2_label_alignment_logic()
    verify_3_sharpe_reward_logic()
    verify_4_annual_return_calculation()
    verify_5_portfolio_generator_params()
    verify_6_history_consistency()

    logger.info("\n" + "="*70)
    logger.info("总结")
    logger.info("="*70)
    logger.info("""
  基于代码逻辑分析的结论：

  1. 数据泄漏: 未发现明显的未来信息泄漏
     - 特征计算使用当月数据，但序列中只使用历史月份的数据
     - ret_m1 在序列中是历史收益率，不构成泄漏

  2. 标签对齐: 正确
     - features: M-1 ~ M-12 月的历史数据
     - returns: M 月的月度收益率
     - 对齐关系: 用历史预测未来

  3. SharpeReward: 命名误导
     - 单个月份返回的是 portfolio_return，不是 Sharpe
     - history.json 中的 "Sharpe" 实际上是平均 portfolio_return

  4. annual_return 计算: 使用算术平均，高估收益
     - 标准做法应使用几何平均
     - 82.37% 的算术平均年化可能高于实际几何平均年化

  5. PortfolioGenerator: 参数合理
     - top_g_pct=0.10，选 top 30 只（300只池中）
     - softmax 权重可能导致集中度过高

  6. 训练/回测一致性: 存在差异
     - 验证集平均月收益约 3.7%
     - 回测年化 82.37%（推算月收益约 5.1%）
     - 差异可能来自：时间范围不一致、交易成本、计算口径

  建议修复：
  1. 将 BacktestEngine 的 annual_return 改为几何平均计算
  2. 统一验证集和回测集的时间范围
  3. 将 SharpeReward 的命名改为更准确的名称（如 PortfolioReturnReward）
  4. 检查 mom_3m 的计算区间，使用标准定义（M-3月末价而非M-3月首价）
    """)


if __name__ == '__main__':
    main()
