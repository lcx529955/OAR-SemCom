"""
语义解码器: 将信道输出解压回事实特征

架构 (规范中的模块 3):
- 输入: y [B, N, D_compress] 信道输出 (经过 AWGN)
- 解压每个 token: D_compress -> D
- 输出: fact_features [B, N, D] 用于级联预测头

关键设计:
- 每个 token 的解压 (保留序列结构)
- 与压缩器对称 (逆操作)
- 可选的残差连接
"""

import torch
import torch.nn as nn
import math


class SemanticDecoder(nn.Module):
    """
    语义解码器: 每个 token 的解压 D_compress -> D
    
    输入:
        - y: [B, N, D_compress] 信道输出 (带噪声的压缩特征)
    
    输出:
        - fact_features: [B, N, D] 重建的事实特征
    """
    
    def __init__(self, 
                 d_compress=32,               # 输入维度 D_compress
                 d_out=256,                   # 输出维度 D
                 hidden_dim=128,              # 隐藏层维度
                 n_layers=2,                  # MLP 层数
                 use_residual=False,          # 残差连接 (要求 d_compress==d_out)
                 # 旧参数 (忽略)
                 d_z=None, d_model=None, n_facts=None, use_transformer=None):
        super(SemanticDecoder, self).__init__()
        
        self.d_compress = d_compress
        self.d_out = d_out
        self.use_residual = use_residual and (d_compress == d_out)
        
        # 构建解压 MLP
        layers = []
        current_dim = d_compress
        
        for i in range(n_layers):
            if i == n_layers - 1:
                # 最后一层: 输出维度 D
                next_dim = d_out
                layers.extend([
                    nn.Linear(current_dim, next_dim),
                    nn.LayerNorm(next_dim)
                ])
            else:
                # 中间层: 隐藏层维度
                next_dim = hidden_dim
                layers.extend([
                    nn.Linear(current_dim, next_dim),
                    nn.LayerNorm(next_dim),
                    nn.GELU(),
                    nn.Dropout(0.1)
                ])
            current_dim = next_dim
        
        self.decompress_mlp = nn.Sequential(*layers)
        
        # 输出投影 (可选的特征精炼)
        self.output_proj = nn.Sequential(
            nn.Linear(d_out, d_out),
            nn.LayerNorm(d_out),
            nn.Dropout(0.1)
        )
    
    def forward(self, y):
        """
        前向传播
        
        参数:
            y: [B, N, D_compress] 信道输出
        
        返回:
            fact_features: [B, N, D] 解压后的特征
        """
        # 每个 token 的解压: D_compress -> D
        fact_features = self.decompress_mlp(y)  # [B, N, D]
        
        # 输出特征精炼
        fact_features = self.output_proj(fact_features)  # [B, N, D]
        
        return fact_features
    
    def forward_with_skip(self, y, original_features=None):
        """
        带可选跳跃连接的前向传播，从压缩前的特征连接
        
        参数:
            y: [B, N, D_compress] 信道输出
            original_features: [B, N, D] 可选的压缩前特征
        
        返回:
            fact_features: [B, N, D] 解压后的特征
        """
        fact_features = self.forward(y)
        
        # 添加跳跃连接（如果提供）
        if original_features is not None:
            fact_features = fact_features + 0.1 * original_features
        
        return fact_features