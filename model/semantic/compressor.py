"""
语义压缩器 : 压缩事实特征到低维通道输入

架构:
- 输入: fact_features [B, N, D] 来自 TransformerFusion
- 压缩每个 token: D -> D_compress (通常为 16 或 32)
- 输出: z [B, N, D_compress] 准备发送到 AWGN 信道

关键特性:
- 每个 token 的压缩 (保留序列结构)
- 信道传输的能量归一化
- 可选的量化 (用于离散信道)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticCompressor(nn.Module):
    """
    语义压缩器: 压缩每个 token 的维度 D -> D_compress
    
    输入:
        - fact_features: [B, N, D] 融合后的事实特征
    
    输出:
        - z_compress: [B, N, D_compress] 压缩后的特征，用于信道传输
        - extras: 包含压缩信息的字典
    """
    
    def __init__(self, 
                 d_in=256,                    # 输入维度 D
                 d_compress=32,               # 压缩维度 D_compress
                 hidden_dim=128,              # 隐藏层维度
                 use_energy_norm=True,        # 能量归一化
                 # 旧参数 (忽略)
                 d_z=None, pooling=None, quantization=None, n_bits=None):
        super(SemanticCompressor, self).__init__()
        
        self.d_in = d_in
        self.d_compress = d_compress
        self.use_energy_norm = use_energy_norm
        
        # 压缩 MLP: D -> D_compress (每个 token)
        self.compress_mlp = nn.Sequential(
            nn.Linear(d_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, d_compress)
        )
        
        # 压缩特征的 LayerNorm
        self.output_norm = nn.LayerNorm(d_compress)
    
    def normalize_energy(self, z):
        """
        能量归一化: z = z / ||z||_2 * sqrt(D_compress)
        确保每个 token 在信道传输中具有固定能量
        
        参数:
            z: [B, N, D_compress]
        返回:
            z_norm: 归一化后的特征
        """
        # 标准化沿特征维度
        norm = torch.norm(z, p=2, dim=-1, keepdim=True) + 1e-8
        # 按 sqrt(D_compress) 缩放以保持期望能量
        z_norm = z / norm * (self.d_compress ** 0.5)
        return z_norm
    
    def forward(self, fact_features, normalize=None):
        """
        前向传播
        
        参数:
            fact_features: [B, N, D] 融合后的事实特征
            normalize: bool, 覆盖 use_energy_norm
        
        返回:
            z_compress: [B, N, D_compress] 压缩后的特征
            extras: 包含压缩信息的字典
        """
        B, N, D = fact_features.shape
        
        # 每个 token 的压缩: D -> D_compress
        z_compress = self.compress_mlp(fact_features)  # [B, N, D_compress]
        
        # LayerNorm
        z_compress = self.output_norm(z_compress)
        
        extras = {
            'pre_norm': z_compress.clone()
        }
        
        # 能量归一化
        do_normalize = normalize if normalize is not None else self.use_energy_norm
        if do_normalize:
            z_compress = self.normalize_energy(z_compress)
            extras['normalized'] = True
        
        extras['compression_ratio'] = D / self.d_compress
        
        return z_compress, extras
    
    def get_compression_stats(self, fact_features):
        """获取压缩统计信息用于分析"""
        z_compress, _ = self.forward(fact_features)
        
        stats = {
            'input_shape': list(fact_features.shape),
            'output_shape': list(z_compress.shape),
            'compression_ratio': self.d_in / self.d_compress,
            'input_mean': fact_features.mean().item(),
            'input_std': fact_features.std().item(),
            'output_mean': z_compress.mean().item(),
            'output_std': z_compress.std().item(),
            'output_norm_mean': torch.norm(z_compress, dim=-1).mean().item(),
        }
        return stats