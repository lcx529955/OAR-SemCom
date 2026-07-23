"""
统一融合: 基于 Transformer 解码器的多模态融合

架构 (规格中的模块 2):
1. 统一记忆池: 将投影特征与模态嵌入拼接
   M = [F_img + E_0 + PE_img; F_txt + E_1 + PE_txt; F_aud + E_2 + PE_aud]
2. 可学习的事实查询 Q ∈ (1, N, D) 
3. 6 层 Transformer 解码器，带交叉注意力

输出: (Batch, N, D) 其中 N = num_fact_queries (默认 30)
"""

import torch
import torch.nn as nn
import math

# 导入 LoRA 上下文管理器
from ..lora.context import lora_task_context



class PositionalEncoding(nn.Module):
    """1D 正弦位置编码"""
    
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # 预计算位置编码
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        """
        参数:
            x: [B, seq_len, d_model]
        返回:
            x: [B, seq_len, d_model] 添加了位置编码后的张量
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerFusion(nn.Module):
    """
    统一多模态融合: 基于事实查询的统一多模态融合 Unified Multi-modal Fusion with Fact Queries
    
    关键设计:
    1. 统一记忆池: 所有模态特征投影到 D 维度，并添加模态嵌入
    2. 可学习的事实查询: (1, N, D) 查询用于提取结构化事实
    3. 6 层 Transformer 解码器: 查询对记忆的交叉注意力
    
    输入:
        - img_features: [B, L_img, D] 图像特征序列 (已投影)
        - text_features: [B, L_txt, D] 文本特征序列 (已投影)
        - audio_features: [B, L_aud, D] 音频特征序列 (已投影)
    
    输出:
        - fact_features: [B, N, D] N 个实体的事实特征序列
        - intermediate_features: List[[B, N, D]] 每个解码器层的中间特征 (用于深度监督)
    """
    
    def __init__(self, 
                 d_model=256,                    # 统一特征维度 D
                 n_heads=8,                      # 多头注意力头数
                 n_layers=6,                     # Transformer 解码器层数
                 dim_feedforward=1024,           # 前馈网络维度 (4*D)
                 dropout=0.1,                    # Dropout 比例
                 n_fact_queries=30,              # 事实查询数量 N
                 # 遗留参数 (ignored, for backward compatibility)
                 d_img=None, d_text=None, d_audio=None):
        super(TransformerFusion, self).__init__()
        
        self.d_model = d_model
        self.n_fact_queries = n_fact_queries
        self.n_layers = n_layers
        
        # 1. 模态嵌入 (Segment ID): 0=图像, 1=文本, 2=音频
        self.modality_embed = nn.Embedding(3, d_model)
        nn.init.xavier_uniform_(self.modality_embed.weight)
        
        # 2. 记忆序列的位置编码
        self.pos_embed = PositionalEncoding(d_model, dropout)
        
        # 3. 可学习的事实查询 Q ∈ (1, N, D)
        self.fact_queries = nn.Parameter(torch.randn(1, n_fact_queries, d_model))
        nn.init.xavier_uniform_(self.fact_queries)
        
        # 4. 查询位置编码 (可学习)
        self.query_pos_embed = nn.Parameter(torch.randn(1, n_fact_queries, d_model))
        nn.init.xavier_uniform_(self.query_pos_embed)
        
        # 5. 6 层 Transformer 解码器 (手动构建以获取中间输出)
        self.decoder_layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation='gelu',
                batch_first=True,
                norm_first=True
            )
            for _ in range(n_layers)
        ])
        
        # 6. 输出层归一化
        self.output_norm = nn.LayerNorm(d_model)
        
        # 7. 中间输出的层归一化 (用于深度监督)
        self.intermediate_norms = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(n_layers)
        ])
    
    def _add_modality_embedding(self, features, modality_id, device):
        """为特征添加模态嵌入"""
        seq_len = features.size(1)
        modality_ids = torch.full((seq_len,), modality_id, dtype=torch.long, device=device)
        modality_emb = self.modality_embed(modality_ids)  # [seq_len, D]
        return features + modality_emb.unsqueeze(0)  # [B, seq_len, D]
    
    def forward(self, img_features, text_features, audio_features, 
                task_id=None, return_intermediate=True, modality_mask=None):
        """
        前向传播
        
        参数:
            img_features: [B, L_img, D] 图像特征序列
            text_features: [B, L_txt, D] 文本特征序列
            audio_features: [B, L_aud, D] 音频特征序列
            task_id: str 或 None，多任务 LoRA 的任务标识符
            return_intermediate: bool，是否返回解码器每层的中间输出
            modality_mask: dict 或 None，测试时消融用的模态掩码
                例如: {'image': True, 'text': True, 'audio': False} 表示禁用音频
                默认 None 表示使用全部模态
            
        返回:
            fact_features: [B, N, D] 最终的事实特征序列
            intermediate_features: List[[B, N, D]] 每层的中间输出
        """
        batch_size = img_features.size(0)
        device = img_features.device
        
        # ===== 测试时消融: 将禁用的模态特征置零 =====
        if modality_mask is not None:
            if not modality_mask.get('image', True):
                img_features = torch.zeros_like(img_features)
            if not modality_mask.get('text', True):
                text_features = torch.zeros_like(text_features)
            if not modality_mask.get('audio', True):
                audio_features = torch.zeros_like(audio_features)
        
        # Step 1: 添加模态嵌入 (Segment ID)
        img_proj = self._add_modality_embedding(img_features, 0, device)   # [B, L_img, D]
        text_proj = self._add_modality_embedding(text_features, 1, device)  # [B, L_txt, D]
        audio_proj = self._add_modality_embedding(audio_features, 2, device)  # [B, L_aud, D]
        
        # Step 2: 拼接以形成统一的记忆池
        # M = [F_img + E_0; F_txt + E_1; F_aud + E_2]
        memory = torch.cat([img_proj, text_proj, audio_proj], dim=1)  # [B, L_total, D]
        
        # Step 3: 为记忆添加位置编码
        memory = self.pos_embed(memory)  # [B, L_total, D]
        
        # Step 4: 扩展事实查询到批次维度
        queries = self.fact_queries.expand(batch_size, -1, -1)  # [B, N, D]
        query_pos = self.query_pos_embed.expand(batch_size, -1, -1)  # [B, N, D]
        
        # Step 5: 通过 6 层 Transformer 解码器传递，带有 task_id
        intermediate_features = []
        output = queries + query_pos  # 为查询添加位置编码
        
        for i, layer in enumerate(self.decoder_layers):
            output = self._forward_decoder_layer(layer, output, memory, task_id)
            # 保存每层的中间输出 (归一化) 用于深度监督
            if return_intermediate:
                intermediate_features.append(self.intermediate_norms[i](output))
        
        # Step 6: 最终输出归一化
        fact_features = self.output_norm(output)  # [B, N, D]
        
        return fact_features, intermediate_features
    
    def _forward_decoder_layer(self, layer, tgt, memory, task_id=None):
        """
        通过解码器层前向传播，可选的 task_id 用于 LoRA
        
        LoRA 层将自动从上下文中获取 task_id。
        """
        # 检查该层是否包含 LoRA 注入的线性层
        has_lora = any(hasattr(m, 'lora_A') for m in layer.modules() 
                      if isinstance(m, nn.Linear))
        
        if has_lora and task_id is not None and lora_task_context is not None:
            # 使用上下文管理器为嵌套的 LoRA 层设置 task_id
            with lora_task_context(task_id):
                output = layer(tgt=tgt, memory=memory)
        else:
            # 没有 LoRA 或任务上下文的正常前向传播
            output = layer(tgt=tgt, memory=memory)
        
        return output
    
    def get_attention_weights(self, img_features, text_features, audio_features):
        """
        提取注意力权重以进行可视化
        
        返回:
            cross_attention_weights: 每层的注意力权重列表
        """
        # 存储原始的钩子
        attention_weights = []
        hooks = []
        
        def hook_fn(module, input, output):
            # 对于 TransformerDecoderLayer，我们需要捕获交叉注意力权重
            if hasattr(module, 'multihead_attn'):
                attention_weights.append(module.multihead_attn)
        
        # 注册钩子
        for layer in self.decoder_layers:
            h = layer.register_forward_hook(hook_fn)
            hooks.append(h)
        
        # 前向传播
        _ = self.forward(img_features, text_features, audio_features)
        
        # 移除钩子
        for h in hooks:
            h.remove()
        
        return attention_weights

