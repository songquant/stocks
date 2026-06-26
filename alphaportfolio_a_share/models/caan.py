import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class CrossAssetAttention(nn.Module):
    """跨资产注意力机制"""
    
    def __init__(self, d_model=256, num_heads=4, d_k=64, d_v=64, dropout=0.2):
        super().__init__()
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_k
        self.d_v = d_v
        
        self.W_q = nn.Linear(d_model, num_heads * d_k)
        self.W_k = nn.Linear(d_model, num_heads * d_k)
        self.W_v = nn.Linear(d_model, num_heads * d_v)
        self.W_o = nn.Linear(num_heads * d_v, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        self.score_fc = nn.Linear(d_model, 1)
    
    def forward(self, representations):
        """
        representations: [batch_size, num_assets, d_model]
        returns: [batch_size, num_assets]
        """
        batch_size, num_assets, _ = representations.shape
        
        Q = self.W_q(representations)
        K = self.W_k(representations)
        V = self.W_v(representations)
        
        Q = Q.view(batch_size, num_assets, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, num_assets, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, num_assets, self.num_heads, self.d_v).transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, num_assets, -1)
        output = self.W_o(context)
        output = self.layer_norm(output + representations)
        
        winner_scores = self.score_fc(output).squeeze(-1)
        return winner_scores


class CAAN(nn.Module):
    """CAAN 模块"""
    
    def __init__(self, representation_dim=3072, d_model=256,
                 num_heads=4, d_k=64, d_v=64, dropout=0.2):
        super().__init__()
        
        self.projection = nn.Linear(representation_dim, d_model)
        self.cross_attention = CrossAssetAttention(
            d_model=d_model, num_heads=num_heads, 
            d_k=d_k, d_v=d_v, dropout=dropout
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model)
        )
        self.layer_norm = nn.LayerNorm(d_model)
        self.d_model = d_model
    
    def forward(self, representations):
        """
        representations: [batch_size, num_assets, representation_dim]
        returns: [batch_size, num_assets]
        """
        projected = self.projection(representations)
        scores = self.cross_attention(projected)
        return scores
