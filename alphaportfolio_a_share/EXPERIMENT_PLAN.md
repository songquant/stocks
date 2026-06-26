# AlphaPortfolio A股迁移实验方案

## 一、论文核心方法回顾

### 1.1 核心思想
- **直接优化（Direct Construction）**：用深度强化学习（RL）直接优化组合管理目标（如 Sharpe Ratio），替代传统"先预测收益 → 再组合优化"的两步法。
- **端到端训练**：无需标签，通过与历史数据（环境代理）交互，直接搜索最优策略。

### 1.2 网络架构（三组件）

```
┌─────────────────────────────────────────────────────────────────┐
│                    AlphaPortfolio 架构                          │
├─────────────────────────────────────────────────────────────────┤
│  输入：N个资产，每个资产 K×F 维特征序列（K个月，F个特征）       │
│                                                                 │
│  ┌─────────────┐    ┌─────────────┐    ┌──────────────────┐  │
│  │   SREM      │───▶│   CAAN      │───▶│ Portfolio        │  │
│  │ (Transformer│    │ (Cross-Asset│    │ Generator        │  │
│  │  Encoder)   │    │  Attention) │    │ (Softmax/TopK)   │  │
│  └─────────────┘    └─────────────┘    └──────────────────┘  │
│                                                                 │
│  输出：N维组合权重向量 w                                        │
│  目标：最大化 w 的样本外 Sharpe Ratio                            │
└─────────────────────────────────────────────────────────────────┘
```

**Component 1: SREM（Sequence Representation Extraction Module）**
- 输入：单个资产的历史特征序列 `X^(i) ∈ R^{K×F}`
- 论文使用 **Transformer Encoder**（1层，d=256，4 heads，FFN=1024）或 **Bi-LSTM with Historical Attention**
- 输出：资产表示向量 `r^(i)`

**Component 2: CAAN（Cross-Asset Attention Network）**
- 输入：所有资产的 SREM 表示 `{r^(1), ..., r^(N)}`
- 使用跨资产注意力机制，让每个资产"关注"其他资产
- 输出：每个资产的 winner score `s^(i)`（标量）

**Component 3: Portfolio Generator**
- 将 winner score 转化为组合权重
- 论文使用 Top-G 策略：选择多头/空头各 G% 的股票，内部按 winner score 归一化加权

### 1.3 训练机制（Batch/Offline RL）
- 从训练集中**随机抽取**一个月份（不重复），取前 K=12 个月作为输入
- 基于随后 T=12 个月的真实回报计算奖励（Sharpe Ratio）
- 用梯度上升更新参数
- 30个周期，每个周期遍历训练集中所有月份
- 测试期：每年微调（6个周期，学习率递减）

### 1.4 论文关键超参数

| 超参数 | 取值 | 说明 |
|--------|------|------|
| Embedding dim | 256 | 特征嵌入维度 |
| FFN dim | 1024 | 前馈网络维度 |
| Attention heads | 4 | 多头注意力数 |
| TE layers | 1 | Transformer Encoder 层数 |
| Optimizer | SGD | 优化器 |
| Learning rate | 0.0001 | 学习率 |
| Dropout | 0.2 | Dropout比率 |
| Epochs | 30 | 训练周期 |
| Sequence length K | 12 | 输入历史月数 |
| Reward horizon T | 12 | 奖励计算月数 |
| Portfolio selection G | 10% | 多头/空头各选前10% |

### 1.5 论文特征体系

特征分为 **6 大类**，共约 **51 个特征**，每个特征滞后最多 **12 个月**：

1. **价格相关**：月度回报、动量（多期）、波动率、最大日回报
2. **投资相关**：库存变化/总资产、资本支出/总资产、总资产增长率
3. **盈利能力**：ROE、ROA、毛利率、净利率、营业利润/总资产
4. **无形资产**：运营应计、研发/总资产、广告/总资产
5. **价值相关**：市净率、市销率、Tobin Q、企业价值/EBITDA
6. **交易摩擦**：换手率、买卖价差、Amihud 非流动性

> 每个资产在任何时间点有 `51 × 12 = 612` 维输入特征。

---

## 二、A股数据迁移方案

### 2.1 数据源选择

| 数据源 | 类型 | 成本 | 适用数据 | 推荐度 |
|--------|------|------|----------|--------|
| **Tushare** | 官方API | 基础免费 | 日频、财务、宏观 | ⭐⭐⭐⭐⭐ |
| **BaoStock** | 开源库 | 完全免费 | 日频历史（1990起） | ⭐⭐⭐⭐ |
| **AkShare** | 爬虫聚合 | 完全免费 | 行情、另类数据 | ⭐⭐⭐ |
| **聚宽/米筐** | 量化平台 | 回测免费 | 一站式的数据和回测 | ⭐⭐⭐⭐ |

**推荐组合**：
- **主数据**：Tushare（注册获取token，免费获取日频行情和基础财务）
- **备用数据**：BaoStock（免费，无需token，用于交叉验证）
- **回测**：自研回测引擎（用 Backtrader 或纯 Python 实现）

### 2.2 Tushare 数据获取方案

```python
import tushare as ts
# 注册获取token: https://tushare.pro/register
pro = ts.pro_api('your_token')

# 日频行情（前复权）
df = pro.daily(ts_code='000001.SZ', start_date='20100101', end_date='20241231')

# 财务数据（利润表）
df = pro.income(ts_code='000001.SZ', start_date='20100101', end_date='20241231')

# 财务指标（每日更新）
df = pro.fina_indicator(ts_code='000001.SZ')
```

### 2.3 BaoStock 数据获取方案（备用）

```python
import baostock as bs
lg = bs.login()
rs = bs.query_history_k_data_plus(
    "sh.600000",
    "date,code,open,high,low,close,volume,amount,turn,pctChg",
    start_date='2010-01-01', end_date='2024-12-31',
    frequency="d", adjustflag="2"  # 前复权
)
```

### 2.4 数据时间线设计

```
训练期：2010-01 至 2018-12  （108个月）
  ├─ 内部训练：随机抽取24个月窗口（12输入+12奖励）
  └─ 滚动微调：每年用新增数据微调（6个周期）

测试期：2019-01 至 2024-12  （72个月）
  └─ 月度重平衡，每年年初用前一年数据微调模型
```

---

## 三、A股特征工程方案

### 3.1 特征映射（论文 → A股）

由于 A股 无法完全获取 CRSP/Compustat 的 51 个特征，我们设计**精简版特征体系**，约 **25-30 个特征**，每个滞后 **12 个月**：

#### 类别 A：价格/动量（6个特征）

| 特征名 | 计算方式 | 论文对应 |
|--------|----------|----------|
| `ret_m1` | 上月月度回报 | 月度回报 |
| `mom_3m` | 过去3月累计回报（不含当月） | 3月动量 |
| `mom_6m` | 过去6月累计回报（不含当月） | 6月动量 |
| `mom_12m` | 过去12月累计回报（不含当月） | 12月动量 |
| `volatility_12m` | 过去12月日收益标准差（年化） | 波动率 |
| `max_ret_daily` | 过去1月最大日收益 | 最大日回报 |

#### 类别 B：价值指标（4个特征）

| 特征名 | 计算方式 | 数据来源 |
|--------|----------|----------|
| `ep_ttm` | 市盈率倒数（EPS_TTM / 收盘价） | Tushare fina_indicator |
| `bp` | 市净率倒数（每股净资产 / 收盘价） | Tushare fina_indicator |
| `sp_ttm` | 市销率倒数（营业收入_TTM / 市值） | Tushare income + daily |
| `dp` | 股息率（分红 / 市值） | Tushare dividend |

#### 类别 C：盈利/质量（5个特征）

| 特征名 | 计算方式 | 数据来源 |
|--------|----------|----------|
| `roe` | 净资产收益率 | Tushare fina_indicator |
| `roa` | 总资产收益率 | Tushare fina_indicator |
| `gross_profit_margin` | 毛利率 | Tushare fina_indicator |
| `net_profit_margin` | 净利率 | Tushare fina_indicator |
| `asset_turnover` | 总资产周转率 | Tushare fina_indicator |

#### 类别 D：投资/成长（4个特征）

| 特征名 | 计算方式 | 数据来源 |
|--------|----------|----------|
| `asset_growth` | 总资产增长率 | Tushare balancesheet |
| `revenue_growth` | 营收增长率 | Tushare income |
| `capex_to_asset` | 资本支出/总资产 | Tushare cashflow |
| `inv_to_asset` | 存货/总资产 | Tushare balancesheet |

#### 类别 E：交易摩擦/流动性（4个特征）

| 特征名 | 计算方式 | 数据来源 |
|--------|----------|----------|
| `turnover_1m` | 过去1月平均换手率 | Tushare daily |
| `turnover_12m` | 过去12月平均换手率 | Tushare daily |
| `amihud` | Amihud非流动性指标 | 日频计算 |
| `log_market_cap` | 流通市值对数 | Tushare daily |

#### 类别 F：市场状态（1个特征，全局）

| 特征名 | 计算方式 |
|--------|----------|
| `market_volatility` | 沪深300过去12月日收益标准差（年化） |

> **总计**：约 24 个特征 × 12 个月滞后 = 288 维输入/资产。

### 3.2 特征预处理流程

```
原始数据
   │
   ▼
┌─────────────────┐
│ 1. 数据对齐     │  ← 月度截面，NA填充（前向填充+截面中位数）
│ 2. 异常值处理   │  ← 截断至 [-5, +5] 倍标准差
│ 3. 截面标准化   │  ← 每月对每个特征做 rank 标准化（0-1）或 z-score
│ 4. 滞后构建     │  ← 构建 t, t-1, ..., t-11 的12个月特征矩阵
└─────────────────┘
   │
   ▼
特征张量: [N_assets × 12 × 24] （月度截面）
```

### 3.3 特征可用性规则（与论文一致）
- 财务数据：仅在报告期后1个月可用（假设季度报告延迟1个月）
- 日频数据：当月可用
- 缺失值：前向填充（假设与前一个月保持不变），填充后仍缺失则截面中位数填充

---

## 四、A股实验设计

### 4.1 资产池选择

| 方案 | 资产池 | 优势 | 劣势 |
|------|--------|------|------|
| **方案A** | 沪深300成分股 | 大盘、流动性好、与论文一致 | 数量少（300只） |
| **方案B** | 中证800成分股 | 覆盖广、仍有流动性 | 计算量大（800只） |
| **方案C** | 全A股（剔除ST/停牌） | 覆盖面最大 | 小盘股多、流动性差 |

**推荐：方案A（沪深300）**，原因：
1. 论文明确排除小盘股后性能反而提升，说明方法在大盘股上更有效
2. 沪深300成分股流动性好，易于交易，交易成本可控
3. 与论文的 robustness check（排除小盘股）保持一致

### 4.2 资产筛选规则

每月重平衡时，排除以下股票：
- ST/*ST 股票
- 当月停牌超过10个交易日的股票
- 上市不足一年的股票（避免 IPO 效应）
- 换手率过低的股票（流动性不足）

### 4.3 组合构建策略

**与论文一致的 Top-G 策略**：

```
每月月初：
  1. 输入前12个月特征，模型输出所有股票的 winner score
  2. 排序 winner score
  3. 多头：选前 G% 股票，按 winner score softmax 加权
  4. 空头：选后 G% 股票，按 winner score softmax 加权（取负）
  5. 多空组合：w_long = +w_G, w_short = -w_G，净敞口为0
  6. 纯多头：w_long = +w_G，剩余为现金
```

| 参数 | 取值 | 说明 |
|------|------|------|
| G | 10% | 多头/空头各选前10%（30只） |
| 或 G | 20% | 多头/空头各选前20%（60只） |
| 权重方法 | softmax | 按 winner score 指数归一化 |
| 或 | 等权 | 简单等权（用于对比） |

### 4.4 交易成本

A股交易成本（双向）：

| 成本项 | 费率 | 说明 |
|--------|------|------|
| 佣金 | ~0.025% | 券商佣金，最低5元 |
| 印花税 | 0.05% | 仅卖出收取 |
| 过户费 | 0.001% | 沪市 |
| 合计（双边） | ~0.15% | 买入0.025% + 卖出0.075% |

论文中考虑 0.1% 的交易成本后，Sharpe 仍有 ~2.0。我们按 **0.15%** 计算。

**换手率计算**：
```python
turnover_t = 0.5 * sum(|w_{t-1} * (1+r_t) / (1+sum(w*r)) - w_t|)
```

### 4.5 训练与回测流程

```
Phase 1: 初始训练（2010-2018）
  ├─ 特征预处理：构建月度特征面板
  ├─ 训练：30个周期，随机抽取24月窗口
  │     ├─ 输入：前12个月特征 [N×12×24]
  │     ├─ 前向传播：SREM → CAAN → Portfolio → 权重 w
  │     ├─ 奖励：后12个月按 w 计算的 Sharpe Ratio
  │     └─ 更新：梯度上升（最大化Sharpe）
  └─ 保存：最优模型 checkpoint

Phase 2: 样本外测试（2019-2024）
  ├─ 每年1月：用前12个月数据微调模型（6个周期，学习率递减）
  │     └─ 学习率：1e-4 → 5e-5（2周期后）→ 1e-5（4周期后）
  ├─ 每月月初：
  │     ├─ 输入前12个月特征
  │     ├─ 模型输出 winner score
  │     ├─ 构建 Top-G 组合权重
  │     └─ 持有1个月，记录实际回报
  └─ 年末：汇总年度指标

Phase 3: 滚动扩展（可选）
  └─ 每增加1年数据，重新训练或微调
```

---

## 五、评估指标体系

### 5.1 核心指标（与论文一致）

| 指标 | 公式 | 说明 |
|------|------|------|
| **年化收益** | (1 + r_monthly)^12 - 1 | 月度复合年化 |
| **年化标准差** | σ_monthly × √12 | 月度波动年化 |
| **Sharpe Ratio** | (R_p - R_f) / σ_p | 论文核心目标，R_f = 无风险利率（10年期国债收益率） |
| **最大回撤 MDD** | max(P_t - P_s) / P_t, s>t | 峰值到谷底最大跌幅 |
| **月度换手率** | 0.5 × Σ\|w_t - w_{t-1}×(1+r_t)\| | 组合调整幅度 |
| **偏度/峰度** | 三阶/四阶标准化矩 | 回报分布形态 |
| **Calmar Ratio** | 年化收益 / MDD | 收益与回撤比 |
| **Information Ratio** | α / TE | 相对基准的超额收益/跟踪误差 |

### 5.2 基准对比

| 基准 | 说明 |
|------|------|
| **沪深300指数** | 最直接的A股大盘基准 |
| **等权组合** | 所有股票等权，无信息优势 |
| **市值加权** | 按流通市值加权，接近指数 |
| **随机森林排序** | 用 RF 预测收益后排序，两步法对比 |
| **纯动量策略** | 按12月动量排序，传统因子对比 |

### 5.3 风险调整模型（Alpha 检验）

与论文一致，使用多因子模型检验 alpha：
- CAPM：仅市场因子
- Fama-French 3因子：市场、SMB、HML
- Fama-French 5因子：加 RMW、CMA
- 中国版 Carhart 4因子：加 MOM（动量）

> A股因子数据可通过 Tushare 的 `index_daily` 获取风格指数（大盘/小盘、价值/成长等），构建代理因子。

---

## 六、消融实验设计（Ablation Study）

与论文 Table 2 Panel C 一致，验证各组件贡献：

| 实验 | 配置 | 目的 |
|------|------|------|
| **Baseline** | TE + CAAN + RL（完整模型） | 主实验 |
| **Ablation 1** | TE（无CAAN）+ RL | 验证跨资产注意力必要性 |
| **Ablation 2** | CAAN + 监督学习（预测收益后排序） | 验证RL直接优化 vs 两步法 |
| **Ablation 3** | LSTM + CAAN + RL | 验证 Transformer vs LSTM |
| **Ablation 4** | 无序列建模（仅当期截面特征）+ CAAN + RL | 验证时序特征必要性 |

---

## 七、经济蒸馏（Economic Distillation）

论文提出"经济蒸馏"来解释模型决策。A股版本可简化为：

### 7.1 多项式特征敏感性（Polynomial Sensitivity）

1. 在测试期每月，固定模型，将 winner score 对特征做二次多项式回归：
   ```
   s_i = β_0 + Σ_j β_j x_j + Σ_j γ_j x_j^2 + Σ_{j<k} δ_{jk} x_j x_k + ε_i
   ```
2. 统计各特征 |t| 值的均值，识别主导特征
3. 绘制特征重要性热图，观察特征轮替（rotation）

### 7.2 决策归因

- Top 赢家组合：分析哪些特征驱动高分
- Bottom 输家组合：分析哪些特征驱动低分
- 月度热力图：观察特征重要性的时间变化

---

## 八、实验风险与应对

| 风险 | 影响 | 应对 |
|------|------|------|
| 数据获取失败（Tushare限流） | 实验中断 | 用 BaoStock 备份，或降低调用频率 |
| 特征缺失过多 | 模型训练不稳定 | 增加截面中位数填充，或缩减特征集 |
| 训练不收敛/过拟合 | 样本外性能差 | 增加 dropout、降低模型复杂度、早停 |
| A股无法做空 | 纯多头策略受限 | 主要测试纯多头版本；多空可用期货对冲模拟 |
| 计算资源不足 | 训练慢 | 用 LSTM 替代 Transformer，降低维度至128 |
| 论文特征无法完全复现 | 特征差异 | 用价格/量价特征替代，关注方法迁移而非特征复制 |

---

## 九、实施计划与里程碑

| 阶段 | 任务 | 时间 |
|------|------|------|
| **Week 1** | 数据获取：沪深300成分股日频数据（2010-2024） | 2-3天 |
| | 特征工程：计算24个特征，构建月度面板 | 3-4天 |
| **Week 2** | 模型实现：SREM + CAAN + Portfolio Generator | 3-4天 |
| | 训练器：Sharpe Ratio 直接优化 | 2-3天 |
| **Week 3** | 回测引擎：月度重平衡、成本、基准 | 2-3天 |
| | 初始训练 + 样本外测试 | 2-3天 |
| **Week 4** | 消融实验：各组件对比 | 2-3天 |
| | 经济蒸馏：特征重要性分析 | 2-3天 |
| | 报告撰写 + 公众号推文 | 持续 |

---

## 十、代码模块结构

```
alphaportfolio_a_share/
├── data/
│   ├── fetch_tushare.py      # Tushare数据获取
│   ├── fetch_baostock.py     # BaoStock备用获取
│   └── preprocess.py         # 特征工程、预处理
├── models/
│   ├── srem.py               # SREM: Transformer Encoder / LSTM
│   ├── caan.py               # CAAN: Cross-Asset Attention
│   ├── portfolio_generator.py # 组合生成器
│   └── alphaportfolio.py     # 完整模型整合
├── training/
│   ├── trainer.py            # RL训练器（Sharpe优化）
│   └── reward.py             # 奖励函数定义
├── backtest/
│   ├── engine.py             # 回测引擎
│   ├── cost_model.py         # 交易成本模型
│   └── metrics.py            # 评估指标
├── experiments/
│   ├── main.py               # 主实验脚本
│   ├── ablation.py           # 消融实验
│   └── distillation.py       # 经济蒸馏分析
├── utils/
│   ├── config.py             # 配置参数
│   └── visualization.py      # 绘图工具
├── notebooks/
│   └── eda.ipynb             # 数据探索
└── results/
    ├── checkpoints/          # 模型权重
    └── reports/            # 实验报告
```

---

## 附录：关键参考文献

1. Cong, L. W., Tang, K., Wang, J., & Zhang, Y. (2022). AlphaPortfolio: Direct Construction through Deep Reinforcement Learning and Interpretable AI. *Journal of Financial Data Science*, 3(1).
2. Gu, S., Kelly, B., & Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. *Review of Financial Studies*, 33(5).
3. Freyberger, J., Neuhierl, A., & Weber, M. (2020). Dissecting Characteristics Nonparametrically. *Review of Financial Studies*, 33(5).
4. Vaswani, A., et al. (2017). Attention Is All You Need. *NeurIPS*.
