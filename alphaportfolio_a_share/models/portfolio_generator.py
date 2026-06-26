import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F


class PortfolioGenerator(nn.Module):
    """组合生成器：将 winner score 转化为组合权重"""
    
    def __init__(self, top_g_pct=0.10, weight_method='softmax', long_only=True):
        super().__init__()
        self.top_g_pct = top_g_pct
        self.weight_method = weight_method
        self.long_only = long_only
    
    def forward(self, winner_scores):
        """
        winner_scores: [batch_size, num_assets]
        returns: [batch_size, num_assets]
        """
        batch_size, num_assets = winner_scores.shape
        weights = torch.zeros_like(winner_scores)
        
        for b in range(batch_size):
            scores = winner_scores[b]
            g_count = max(1, int(num_assets * self.top_g_pct))
            
            if self.long_only:
                top_indices = torch.topk(scores, g_count).indices
                
                if self.weight_method == 'softmax':
                    top_scores = scores[top_indices]
                    w = F.softmax(top_scores, dim=0)
                elif self.weight_method == 'equal':
                    w = torch.ones(g_count) / g_count
                else:
                    top_scores = scores[top_indices]
                    w = top_scores / top_scores.sum()
                
                weights[b, top_indices] = w.to(weights.device)
            else:
                # 多头
                top_indices = torch.topk(scores, g_count).indices
                top_scores = scores[top_indices]
                if self.weight_method == 'softmax':
                    w_long = F.softmax(top_scores, dim=0)
                else:
                    w_long = top_scores / top_scores.sum()
                weights[b, top_indices] = w_long.to(weights.device)
                
                # 空头
                bottom_indices = torch.topk(scores, g_count, largest=False).indices
                bottom_scores = -scores[bottom_indices]
                if self.weight_method == 'softmax':
                    w_short = F.softmax(bottom_scores, dim=0)
                else:
                    w_short = bottom_scores / bottom_scores.sum()
                weights[b, bottom_indices] = -w_short.to(weights.device)
        
        return weights


class AlphaPortfolio(nn.Module):
    """完整 AlphaPortfolio 模型：SREM -> CAAN -> Portfolio Generator"""
    
    def __init__(self, srem, caan, portfolio_gen):
        super().__init__()
        self.srem = srem
        self.caan = caan
        self.portfolio_gen = portfolio_gen
    
    def forward(self, features):
        """
        features: [batch_size, num_assets, seq_len, feature_dim]
        returns: weights, winner_scores
        """
        batch_size, num_assets, seq_len, feature_dim = features.shape
        
        representations = []
        for i in range(num_assets):
            asset_features = features[:, i, :, :]
            rep = self.srem(asset_features)
            representations.append(rep)
        
        representations = torch.stack(representations, dim=1)
        winner_scores = self.caan(representations)
        weights = self.portfolio_gen(winner_scores)
        
        return weights, winner_scores
