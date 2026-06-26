"""
SREM (Sequence Representation Extraction Module)
Transformer Encoder 和 LSTM-HA 两种变体
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PositionalEncoding(nn.Module):
    """位置编码"""
    
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:x.size(0), :]


class TransformerEncoderSREM(nn.Module):
    """Transformer Encoder 版本的 SREM"""
    
    def __init__(self, feature_dim, d_model=256, num_heads=4,
                 d_ff=1024, num_layers=1, dropout=0.2, seq_len=12):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.d_model = d_model
        self.seq_len = seq_len
        
        self.input_embedding = nn.Linear(feature_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=seq_len)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_ff,
            dropout=dropout, activation='relu', batch_first=False
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.representation_dim = d_model * seq_len
    
    def forward(self, x):
        """
        x: [batch_size, seq_len, feature_dim]
        returns: [batch_size, d_model * seq_len]
        """
        x = self.input_embedding(x)
        x = x.transpose(0, 1)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        x = x.transpose(0, 1)
        representation = x.reshape(x.size(0), -1)
        return representation


class LSTMHistoricalAttention(nn.Module):
    """LSTM with Historical Attention"""
    
    def __init__(self, feature_dim, hidden_dim=256, num_layers=2,
                 bidirectional=True, dropout=0.2, seq_len=12):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.seq_len = seq_len
        
        self.lstm = nn.LSTM(feature_dim, hidden_dim, num_layers,
                            batch_first=True, bidirectional=bidirectional, dropout=dropout)
        
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.attention_W1 = nn.Linear(lstm_output_dim, lstm_output_dim)
        self.attention_W2 = nn.Linear(lstm_output_dim, lstm_output_dim)
        self.attention_w = nn.Linear(lstm_output_dim, 1)
        self.representation_dim = lstm_output_dim
    
    def forward(self, x):
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        if self.bidirectional:
            h_forward = h_n[-2]
            h_backward = h_n[-1]
            h_last = torch.cat([h_forward, h_backward], dim=1)
        else:
            h_last = h_n[-1]
        
        h_last_expanded = h_last.unsqueeze(1).expand(-1, self.seq_len, -1)
        attn_input = torch.tanh(self.attention_W1(lstm_out) + self.attention_W2(h_last_expanded))
        attn_scores = self.attention_w(attn_input).squeeze(-1)
        attn_weights = F.softmax(attn_scores, dim=1)
        
        representation = torch.bmm(attn_weights.unsqueeze(1), lstm_out).squeeze(1)
        return representation


class SREM(nn.Module):
    """SREM 统一接口"""
    
    def __init__(self, feature_dim=24, d_model=256, num_heads=4,
                 d_ff=1024, num_te_layers=1, dropout=0.2, seq_len=12,
                 use_lstm=False, lstm_hidden=256, lstm_layers=2, 
                 lstm_bidirectional=True):
        super().__init__()
        
        self.use_lstm = use_lstm
        
        if use_lstm:
            self.encoder = LSTMHistoricalAttention(
                feature_dim=feature_dim, hidden_dim=lstm_hidden,
                num_layers=lstm_layers, bidirectional=lstm_bidirectional,
                dropout=dropout, seq_len=seq_len
            )
        else:
            self.encoder = TransformerEncoderSREM(
                feature_dim=feature_dim, d_model=d_model, num_heads=num_heads,
                d_ff=d_ff, num_layers=num_te_layers, dropout=dropout, seq_len=seq_len
            )
        
        self.representation_dim = self.encoder.representation_dim
    
    def forward(self, x):
        return self.encoder(x)
