# AlphaPortfolio A股复现实验

## 项目简介

本项目将论文《AlphaPortfolio: Direct Construction through Deep Reinforcement Learning and Interpretable AI》的方法迁移到A股市场，使用深度强化学习直接优化投资组合的Sharpe Ratio。

## 论文核心

- **直接优化**：端到端RL训练，替代传统"预测收益→组合优化"两步法
- **架构**：SREM（Transformer/LSTM） + CAAN（跨资产注意力） + Portfolio Generator
- **训练目标**：直接最大化样本外Sharpe Ratio
- **特色**：低换手率、稳健于大盘股、可解释性（经济蒸馏）

## 实验设计

| 项目 | 方案 |
|------|------|
| 资产池 | 沪深300成分股（300只大盘股） |
| 数据频率 | 日频 → 月度聚合 |
| 训练期 | 2010-2018年 |
| 测试期 | 2019-2024年 |
| 特征数 | 24个特征 × 12个月滞后 |
| 重平衡 | 月度 |
| 交易成本 | 0.15%（双边） |
| 组合策略 | 纯多头Top-10% |

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 获取Tushare Token

在 [Tushare官网](https://tushare.pro/register) 注册并获取免费token。

### 3. 运行实验

```bash
# 训练
python experiments/main.py --mode train --tushare_token YOUR_TOKEN

# 回测（加载已训练模型）
python experiments/main.py --mode test --tushare_token YOUR_TOKEN

# 使用LSTM变体
python experiments/main.py --mode train --config lstm --tushare_token YOUR_TOKEN
```

### 4. 查看结果

回测结果和图表保存在 `./results/reports/` 目录下。

## 项目结构

```
alphaportfolio_a_share/
├── data/               # 数据获取与预处理
├── models/             # 网络模型（SREM, CAAN, Portfolio Generator）
├── training/           # RL训练器
├── backtest/           # 回测引擎与评估指标
├── experiments/        # 主实验脚本
├── utils/              # 配置与可视化工具
└── results/            # 检查点与报告
```

## 核心模块说明

### 数据模块
- `fetch_tushare.py`: Tushare数据获取（主数据源）
- `fetch_baostock.py`: BaoStock备用数据
- `preprocess.py`: 特征工程（24个特征，月度面板）

### 模型模块
- `srem.py`: SREM序列表示提取（Transformer/LSTM-HA）
- `caan.py`: 跨资产注意力网络
- `portfolio_generator.py`: Top-G组合生成
- `alphaportfolio.py`: 完整模型整合

### 训练模块
- `trainer.py`: 直接优化Sharpe Ratio的RL训练器
- `reward.py`: Sharpe Ratio奖励函数

### 回测模块
- `engine.py`: 月度重平衡回测引擎
- `metrics.py`: 绩效评估指标
- `visualization.py`: 结果可视化

## 特征列表

| 类别 | 特征 | 说明 |
|------|------|------|
| 价格/动量 | ret_m1, mom_3m, mom_6m, mom_12m | 月度回报、多期动量 |
| | volatility_12m, max_ret_daily | 波动率、最大日收益 |
| 价值 | ep_ttm, bp, sp_ttm, dp | PE/PB/PS倒数、股息率 |
| 盈利 | roe, roa, gross_profit_margin, net_profit_margin, asset_turnover | ROE/ROA/利润率 |
| 投资/成长 | asset_growth, revenue_growth, capex_to_asset, inv_to_asset | 增长率/投资比率 |
| 交易摩擦 | turnover_1m, turnover_12m, amihud, log_market_cap | 换手率/非流动性 |
| 市场状态 | market_volatility | 沪深300波动率 |

## 实验结果（预期）

| 指标 | 论文（美股） | A股目标（纯多头） |
|------|------------|------------------|
| 年化Sharpe | >2.0 | >1.0（A股alpha难提取） |
| 年化Alpha | >13% | >5%（相对沪深300） |
| 月度换手率 | ~26% | <30% |
| 最大回撤 | <10% | <15% |

## 消融实验

| 实验 | 配置 | 验证目的 |
|------|------|----------|
| Baseline | TE + CAAN + RL | 完整模型 |
| Ablation 1 | 无CAAN | 跨资产注意力必要性 |
| Ablation 2 | 监督学习 | RL vs 两步法 |
| Ablation 3 | LSTM | Transformer vs LSTM |
| Ablation 4 | 无序列特征 | 时序特征必要性 |

## 参考文献

1. Cong, L.W., et al. (2022). AlphaPortfolio: Direct Construction through Deep Reinforcement Learning and Interpretable AI. *Journal of Financial Data Science*, 3(1).
2. Vaswani, A., et al. (2017). Attention Is All You Need. *NeurIPS*.
3. Gu, S., et al. (2020). Empirical Asset Pricing via Machine Learning. *Review of Financial Studies*, 33(5).

## 免责声明

本项目仅供学术研究和学习交流，不构成任何投资建议。量化投资有风险，入市需谨慎。
