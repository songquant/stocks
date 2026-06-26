import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional
import logging
from pathlib import Path
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MonthlyReturnReward:
    """月度组合收益奖励函数（单个月份返回 portfolio_return，非 Sharpe Ratio）"""
    
    def __init__(self, risk_free_rate=0.025/12, horizon=12, transaction_cost=0.0015):
        self.risk_free_rate = risk_free_rate
        self.horizon = horizon
        self.transaction_cost = transaction_cost
    
    def calculate(self, weights, returns, prev_weights=None):
        """计算组合月度收益（当 returns 为单个月份时，直接返回 portfolio_return）"""
        portfolio_returns = torch.sum(weights.unsqueeze(0) * returns, dim=1)
        
        # 过滤 NaN 和 Inf
        portfolio_returns = torch.where(
            torch.isfinite(portfolio_returns), portfolio_returns, torch.zeros_like(portfolio_returns)
        )
        
        # 去掉全零和无效值
        valid_returns = portfolio_returns[portfolio_returns != 0]
        if len(valid_returns) == 0:
            return torch.tensor(-1.0, device=portfolio_returns.device)  # 惩罚无效组合
        
        if len(valid_returns) == 1:
            # 单个月份：直接返回均值收益（无法计算标准差）
            return valid_returns.mean()
        
        if prev_weights is not None:
            turnover = 0.5 * torch.sum(torch.abs(weights - prev_weights), dim=-1)
            cost = turnover * self.transaction_cost
            valid_returns = valid_returns - cost / len(valid_returns)
        
        mean_return = valid_returns.mean()
        std_return = valid_returns.std(unbiased=False) + 1e-8  # unbiased=False for single element compatibility
        
        if torch.isnan(mean_return) or torch.isnan(std_return) or std_return < 1e-8:
            return mean_return  # fallback to mean return when std is invalid
        
        sharpe = (mean_return - self.risk_free_rate) / std_return * np.sqrt(12)
        return sharpe


class RollingSharpeReward:
    """滚动窗口 Sharpe Ratio 奖励函数（在 Trainer 中累积多个月 portfolio_return 后计算）"""
    
    def __init__(self, risk_free_rate=0.025, window_size=6):
        self.risk_free_rate = risk_free_rate
        self.window_size = window_size
    
    def calculate(self, portfolio_returns):
        """
        portfolio_returns: list of scalar tensors (each month 的 portfolio_return，保留梯度)
        返回: 该窗口的 annualized Sharpe Ratio
        """
        if len(portfolio_returns) < 2:
            # 不足2个月，无法计算标准差，返回平均收益
            return torch.stack(portfolio_returns).mean()
        
        returns_tensor = torch.stack(portfolio_returns)
        mean = returns_tensor.mean()
        std = returns_tensor.std() + 1e-8
        
        if torch.isnan(mean) or torch.isnan(std) or std < 1e-8:
            return mean
        
        # 月度 Sharpe → 年化 Sharpe
        monthly_rf = self.risk_free_rate / 12
        sharpe = (mean - monthly_rf) / std * np.sqrt(12)
        return sharpe


class Trainer:
    """AlphaPortfolio 训练器（支持滚动窗口 Sharpe）"""
    
    def __init__(self, model, optimizer, reward_fn=None, device='cpu', checkpoint_dir='./results/checkpoints', window_size=6):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.history = {'epoch': [], 'train_reward': [], 'val_reward': []}
        self.window_size = window_size
        self.reward_fn = RollingSharpeReward(window_size=window_size) if reward_fn is None else reward_fn
    
    def train_epoch(self, train_data, epoch):
        """训练一个周期（使用滚动窗口 Sharpe）"""
        self.model.train()
        
        months = train_data['months']
        np.random.shuffle(months)
        
        portfolio_returns = []  # 累积 portfolio returns（保留梯度）
        epoch_rewards = []
        
        for month in months:
            if month not in train_data['features'] or month not in train_data['returns']:
                continue
            
            features = train_data['features'][month].to(self.device).unsqueeze(0)
            returns = train_data['returns'][month].to(self.device)
            
            weights, scores = self.model(features)
            pr = torch.sum(weights[0] * returns)
            portfolio_returns.append(pr)
            
            # 当累积了 window_size 个 returns 时，计算 Sharpe 并更新
            if len(portfolio_returns) >= self.window_size:
                reward = self.reward_fn.calculate(portfolio_returns)
                loss = -reward
                
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                
                epoch_rewards.append(reward.item())
                portfolio_returns = []  # 清空，开始下一个窗口
        
        # 处理剩余不足 window_size 的 returns（至少2个才能计算 Sharpe）
        if len(portfolio_returns) >= 2:
            reward = self.reward_fn.calculate(portfolio_returns)
            loss = -reward
            
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            epoch_rewards.append(reward.item())
        elif len(portfolio_returns) == 1:
            # 只剩1个，直接返回均值收益
            reward = portfolio_returns[0]
            loss = -reward
            
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            epoch_rewards.append(reward.item())
        
        avg_reward = np.mean(epoch_rewards) if epoch_rewards else 0.0
        return avg_reward
    
    def validate(self, val_data):
        """验证（使用整个验证集的 Sharpe）"""
        self.model.eval()
        portfolio_returns = []
        
        with torch.no_grad():
            for month in val_data['months']:
                if month not in val_data['features'] or month not in val_data['returns']:
                    continue
                
                features = val_data['features'][month].to(self.device).unsqueeze(0)
                returns = val_data['returns'][month].to(self.device)
                
                weights, _ = self.model(features)
                pr = torch.sum(weights[0] * returns)
                portfolio_returns.append(pr)
        
        if len(portfolio_returns) >= 2:
            reward = self.reward_fn.calculate(portfolio_returns)
            return reward.item()
        elif len(portfolio_returns) == 1:
            return portfolio_returns[0].item()
        else:
            return 0.0
    
    def fit(self, train_data, val_data=None, epochs=30, save_every=5, early_stop_patience=10):
        """完整训练流程"""
        best_val_reward = -np.inf
        patience_counter = 0
        
        for epoch in range(1, epochs + 1):
            train_reward = self.train_epoch(train_data, epoch)
            log_str = f"Epoch {epoch}/{epochs} | Train Sharpe: {train_reward:.4f}"
            
            if val_data is not None:
                val_reward = self.validate(val_data)
                log_str += f" | Val Sharpe: {val_reward:.4f}"
                
                if val_reward > best_val_reward:
                    best_val_reward = val_reward
                    patience_counter = 0
                    self.save_checkpoint('best_model.pt')
                else:
                    patience_counter += 1
                
                if patience_counter >= early_stop_patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break
            
            logger.info(log_str)
            
            self.history['epoch'].append(epoch)
            self.history['train_reward'].append(train_reward)
            if val_data:
                self.history['val_reward'].append(val_reward)
            
            if epoch % save_every == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pt')
        
        with open(self.checkpoint_dir / 'history.json', 'w') as f:
            json.dump(self.history, f, indent=2)
    
    def save_checkpoint(self, filename):
        """保存模型"""
        path = self.checkpoint_dir / filename
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
        }, path)
        logger.info(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, filename):
        """加载模型"""
        path = self.checkpoint_dir / filename
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint.get('history', {})
        logger.info(f"Checkpoint loaded from {path}")
