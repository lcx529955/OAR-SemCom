"""
属性预测头

架构:
- 输入: h_entity [B, N, D] 来自 ObjectHead
- 多标签分类: num_attribute_classes
- 精炼 MLP: 生成 h_node 用于关系头

输出:
- attr_logits: [B, N, num_attributes] 多标签 logits
- h_node: [B, N, D] 精炼的节点特征用于关系头
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttributeHead(nn.Module):
    """
    属性预测头 Attribute Prediction Head (multi-label) with Cascade Refinement
    
    关键特性:
    1. 接收来自 ObjectHead 的 h_entity (级联)
    2. 多标签属性预测 (BCEWithLogitsLoss)
    3. 生成 h_node 用于关系头
    
    输入:
        - h_entity: [B, N, D] 来自 ObjectHead 的实体特征
    
    输出:
        - attr_logits: [B, N, num_attributes] 属性 logits
        - h_node: [B, N, D] 精炼的节点特征 (用于关系头)
    """
    
    def __init__(self, 
                 d_in=256,                    # 输入维度 D
                 num_attributes=26,           # 属性类别数量
                 hidden_dim=512,              # 隐藏层维度
                 dropout=0.1,                 # Dropout 比例
                 # 遗留参数 (忽略)
                 d_model=None):
        super(AttributeHead, self).__init__()
        
        self.d_in = d_in
        self.num_attributes = num_attributes
        
        # 融合层: 结合 fusion_attr + 来自 Object Head 的 h_entity
        self.fusion_combine = nn.Sequential(
            nn.Linear(2 * d_in, hidden_dim),  # 拼接两个特征
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_in),
            nn.LayerNorm(d_in)
        )
        
        # 精炼 MLP: fused_features -> h_node
        self.refinement_mlp = nn.Sequential(
            nn.Linear(d_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_in),
            nn.LayerNorm(d_in)
        )
        
        # 属性分类器: h_node -> attr_logits (多标签)
        self.classifier = nn.Sequential(
            nn.Linear(d_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_attributes)
        )
        
        # ===== Focal Loss Bias Initialization (关键！) =====
        # 使用 Focal Loss 时必须初始化最后一层 bias 为负数
        # 否则模型开局会被"吓傻"，直接预测所有属性为 0
        # prior_prob=0.01 意味着模型初始预测每个属性的概率为 1%
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)  # ≈ -4.595
        # classifier[-1] 是最后一个 Linear 层
        nn.init.constant_(self.classifier[-1].bias, bias_value)
        print(f"[AttributeHead] Focal Loss Bias Initialization: bias={bias_value:.3f} (prior_prob={prior_prob})")
    
    def forward(self, fusion_attr, h_entity):
        """
        前向传播 (级联来自 Object Head)
        
        参数:
            fusion_attr: [B, N, D] 来自融合模块的任务特定特征 (task='attr')
            h_entity: [B, N, D] 来自 Object Head 的实体特征 (级联)
            
        返回:
            attr_logits: [B, N, num_attributes] 属性 logits
        """
        # 合并 fusion_attr 与来自 Object Head 的 h_entity
        combined = torch.cat([fusion_attr, h_entity], dim=-1)  # [B, N, 2*D]
        fused = self.fusion_combine(combined)  # [B, N, D]
        
        # 精炼: fused -> 属性特征
        h_attr = self.refinement_mlp(fused)  # [B, N, D]
        
        # 添加残差连接
        h_attr = h_attr + fused  # [B, N, D]
        
        # 多标签分类: h_attr -> attr_logits
        attr_logits = self.classifier(h_attr)  # [B, N, num_attributes]
        
        return attr_logits
    
    def get_predictions(self, attr_logits, threshold=0.5):
        """
        获取预测的属性 (多标签)
        
        参数:
            attr_logits: [B, N, num_attributes]
            threshold: 属性存在的概率阈值
            
        返回:
            attr_probs: [B, N, num_attributes] 概率分数
            attr_preds: [B, N, num_attributes] 二值预测
        """
        # Sigmoid 概率值
        attr_probs = torch.sigmoid(attr_logits)  # [B, N, num_attributes]
        
        # 二值预测
        attr_preds = (attr_probs > threshold).float()  # [B, N, num_attributes]
        
        return attr_probs, attr_preds

