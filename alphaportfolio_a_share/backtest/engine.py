import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import torch
from typing import Dict, List, Optional
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """回测结果"""
    portfolio_returns: pd.Series
    weights_history: Dict
    turnover_history: pd.Series
    cumulative_value: pd.Series
    annual_return: float
    annual_volatility: float
    sharpe_ratio: float
    max_drawdown: float
    calmar_ratio: float
    avg_turnover: float
    
    def to_dict(self):
        return {
            'annual_return': self.annual_return,
            'annual_volatility': self.annual_volatility,
            'sharpe_ratio': self.sharpe_ratio,
            'max_drawdown': self.max_drawdown,
            'calmar_ratio': self.calmar_ratio,
            'avg_turnover': self.avg_turnover,
        }


class BacktestEngine:
    """回测引擎"""
    
    def __init__(self, transaction_cost=0.0015, risk_free_rate=0.025, rebalance_freq='monthly'):
        self.transaction_cost = transaction_cost
        self.risk_free_rate = risk_free_rate
        self.rebalance_freq = rebalance_freq
    
    def run(self, model, features_data, returns_data, months, codes_dict=None, device='cpu'):
        """运行回测"""
        model.eval()
        
        portfolio_returns = []
        weights_history = {}
        turnover_history = []
        
        with torch.no_grad():
            prev_codes = None
            prev_weights = None
            
            for month in months:
                if month not in features_data:
                    continue
                
                features = features_data[month].to(device).unsqueeze(0)
                
                weights, scores = model(features)
                weights = weights[0].cpu().numpy()
                curr_codes = codes_dict.get(month) if codes_dict else None
                
                if month in returns_data:
                    asset_returns = returns_data[month]
                    if isinstance(asset_returns, torch.Tensor):
                        asset_returns = asset_returns.cpu().numpy()
                    
                    portfolio_return = np.sum(weights * asset_returns)
                    
                    if prev_weights is not None and curr_codes is not None and prev_codes is not None:
                        # 将上月权重对齐到本月股票池
                        prev_weights_aligned = np.zeros(len(curr_codes))
                        prev_code_to_idx = {code: i for i, code in enumerate(prev_codes)}
                        for i, code in enumerate(curr_codes):
                            if code in prev_code_to_idx:
                                prev_weights_aligned[i] = prev_weights[prev_code_to_idx[code]]
                        
                        adjusted_prev = prev_weights_aligned * (1 + asset_returns)
                        adjusted_prev = adjusted_prev / (1 + np.sum(prev_weights_aligned * asset_returns) + 1e-10)
                        turnover = 0.5 * np.sum(np.abs(weights - adjusted_prev))
                        cost = turnover * self.transaction_cost
                        portfolio_return -= cost
                        turnover_history.append(turnover)
                    else:
                        turnover_history.append(0.0)
                    
                    portfolio_returns.append(portfolio_return)
                    weights_history[month] = weights
                    prev_weights = weights
                    prev_codes = curr_codes
                else:
                    portfolio_returns.append(0.0)
                    weights_history[month] = weights
                    prev_weights = weights
                    prev_codes = curr_codes
        
        returns_series = pd.Series(portfolio_returns, index=months[:len(portfolio_returns)])
        cumulative = (1 + returns_series).cumprod()
        
        # 使用几何平均计算年化收益（标准量化做法）
        n_months = len(returns_series)
        total_return = cumulative.iloc[-1] - 1 if n_months > 0 else 0.0
        monthly_return_geom = (1 + total_return) ** (1 / n_months) - 1 if n_months > 0 else 0.0
        annual_return_geom = (1 + total_return) ** (12 / n_months) - 1 if n_months > 0 else 0.0
        
        # 保留算术平均作为参考
        monthly_return_arith = returns_series.mean()
        annual_return_arith = (1 + monthly_return_arith) ** 12 - 1
        
        monthly_vol = returns_series.std()
        annual_vol = monthly_vol * np.sqrt(12)
        sharpe = (monthly_return_arith - self.risk_free_rate / 12) / (monthly_vol + 1e-8) * np.sqrt(12)
        
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        calmar = annual_return_geom / abs(max_drawdown) if max_drawdown != 0 else np.inf
        avg_turnover = np.mean(turnover_history) if turnover_history else 0.0
        
        return BacktestResult(
            portfolio_returns=returns_series,
            weights_history=weights_history,
            turnover_history=pd.Series(turnover_history, index=months[:len(turnover_history)]),
            cumulative_value=cumulative,
            annual_return=annual_return_geom,  # 使用几何平均
            annual_volatility=annual_vol,
            sharpe_ratio=sharpe,
            max_drawdown=max_drawdown,
            calmar_ratio=calmar,
            avg_turnover=avg_turnover
        )


class BenchmarkEngine:
    """基准策略回测"""
    
    def __init__(self, transaction_cost=0.0015):
        self.transaction_cost = transaction_cost
    
    def equal_weight(self, returns_panel, months):
        """等权组合"""
        portfolio_returns = []
        for month in months:
            month_data = returns_panel[returns_panel['month'] == month]
            if month_data.empty:
                portfolio_returns.append(0.0)
                continue
            ret = month_data['ret'].mean()
            portfolio_returns.append(ret)
        
        returns_series = pd.Series(portfolio_returns, index=months)
        return self._calc_metrics(returns_series)
    
    def _calc_metrics(self, returns_series):
        """计算绩效指标（使用几何平均年化收益）"""
        cumulative = (1 + returns_series).cumprod()
        n_months = len(returns_series)
        
        # 几何平均年化收益
        total_return = cumulative.iloc[-1] - 1 if n_months > 0 else 0.0
        annual_return = (1 + total_return) ** (12 / n_months) - 1 if n_months > 0 else 0.0
        
        monthly_return = returns_series.mean()
        monthly_vol = returns_series.std()
        annual_vol = monthly_vol * np.sqrt(12)
        sharpe = (monthly_return - 0.025/12) / (monthly_vol + 1e-8) * np.sqrt(12)
        
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        calmar = annual_return / abs(max_drawdown) if max_drawdown != 0 else np.inf
        
        return BacktestResult(
            portfolio_returns=returns_series,
            weights_history={},
            turnover_history=pd.Series(),
            cumulative_value=cumulative,
            annual_return=annual_return,
            annual_volatility=annual_vol,
            sharpe_ratio=sharpe,
            max_drawdown=max_drawdown,
            calmar_ratio=calmar,
            avg_turnover=0.0
        )
