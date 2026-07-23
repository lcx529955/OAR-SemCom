"""
目标分类头

Architecture:
- 输入: fact_features [B, N, D]
- 每个 token 的分类: num_object_classes + 1 (no-object)
- 语义初始化: 使用 BERT 嵌入初始化分类器权重
- 精炼 MLP: 生成 h_entity 用于属性头
输出:
- obj_logits: [B, N, num_classes] 分类 logits
- h_entity: [B, N, D] 精炼的实体特征 (用于属性头)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ObjectHead(nn.Module):
    """
    目标分类头 (Object Classification Head) 使用语义初始化
    
    关键特性:
    1. 使用 BERT 嵌入初始化分类器权重
    2. 精炼 MLP 生成 h_entity 用于级联
    3. 支持 "no object" 类别 (索引 0)
    
    输入:
        - fact_features: [B, N, D] 来自解码器的事实特征
    
    输出:
        - obj_logits: [B, N, num_classes] 分类 logits
        - h_entity: [B, N, D] 精炼的实体特征 (用于属性头)
    """
    
    def __init__(self, 
                 d_in=256,                    # 输入维度 D
                 num_classes=151,             # 目标类别数量 + 1 (no-object)
                 hidden_dim=512,              # 隐藏层维度
                 dropout=0.1,                 # Dropout 比例
                 use_semantic_init=True,      # 使用 BERT 语义初始化
                 # 遗留参数 (忽略)
                 d_model=None):
        super(ObjectHead, self).__init__()
        
        self.d_in = d_in
        self.num_classes = num_classes
        self.use_semantic_init = use_semantic_init
        
        # 精炼 MLP: fact_features -> h_entity
        self.refinement_mlp = nn.Sequential(
            nn.Linear(d_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_in),
            nn.LayerNorm(d_in)
        )
        
        # 目标分类器: h_entity -> logits
        self.classifier = nn.Sequential(
            nn.Linear(d_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        # 存储用于语义初始化的标签嵌入
        self._label_embeddings = None
    
    def initialize_from_bert(self, label_embeddings):
        """
        使用 BERT 标签嵌入初始化分类器的最终层
        
        参数:
            label_embeddings: [num_classes, D] 类别名称的 BERT 嵌入
        """
        if label_embeddings is None:
            print("[ObjectHead] 无标签嵌入提供，使用随机初始化")
            return
        
        # 存储嵌入
        self._label_embeddings = label_embeddings.detach()
        
        # 获取最终线性层
        final_linear = self.classifier[-1]
        
        # label_embeddings: [num_classes, D]
        # 我们需要先将 D 投影到 hidden_dim (在 forward 中完成)
        # 所以我们使用投影后的标签嵌入初始化最终层权重
        
        with torch.no_grad():
            # 归一化嵌入
            normalized_emb = F.normalize(label_embeddings, dim=-1)
            
            # 初始化偏置以偏向 "no-object" 类别 (索引 0)
            final_linear.bias.zero_()
            final_linear.bias[0] = 0.1  # 对 no-object 略微偏置
            
            # 投影到分类器维度
            # 权重形状: [num_classes, hidden_dim]
            # 我们初始化以鼓励与标签嵌入的余弦相似度
            # 由于维度不完全匹配，这是一个近似
            if label_embeddings.shape[1] == final_linear.weight.shape[1]:
                final_linear.weight.data = normalized_emb
            else:
                # 如果维度不匹配，则随机投影
                proj = torch.randn(label_embeddings.shape[1], final_linear.weight.shape[1])
                proj = proj / proj.norm(dim=1, keepdim=True)
                final_linear.weight.data = torch.mm(normalized_emb, proj)
        
        print(f"[ObjectHead] 初始化完成，使用 BERT 嵌入: {label_embeddings.shape}")
    
    def forward(self, fusion_obj, return_refined=True):
        """
        使用任务特定的融合特征进行前向传播
        
        参数:
            fusion_obj: [B, N, D] 来自融合的任务特定特征 (task='obj')
            return_refined: bool, 是否返回 h_entity 用于级联
            
        返回:
            obj_logits: [B, N, num_classes] 目标类别 logits
            h_entity: [B, N, D] 精炼的实体特征 (用于属性头级联)
        """
        # Refinement: fusion_obj -> h_entity
        h_entity = self.refinement_mlp(fusion_obj)  # [B, N, D]
        
        # 添加残差连接
        h_entity = h_entity + fusion_obj  # [B, N, D]
        
        # 分类: h_entity -> logits
        obj_logits = self.classifier(h_entity)  # [B, N, num_classes]
        
        if return_refined:
            return obj_logits, h_entity
        return obj_logits
    
    def get_predictions(self, obj_logits, threshold=0.5):
        """
        获取预测的目标类别
        
        参数:
            obj_logits: [B, N, num_classes] 目标类别 logits
            threshold: float, 有效目标的置信度阈值
            
        返回:
            pred_classes: [B, N] 预测的类别索引
            valid_mask: [B, N] 有效（非空）槽的布尔掩码
        """
        # Softmax 概率值
        probs = F.softmax(obj_logits, dim=-1)  # [B, N, num_classes]
        
        # 预测类别 (argmax)
        pred_classes = obj_logits.argmax(dim=-1)  # [B, N]
        
        # 有效掩码: 非 "no-object" (类别 0) 且高置信度
        max_probs = probs.max(dim=-1).values  # [B, N]
        valid_mask = (pred_classes != 0) & (max_probs > threshold)  # [B, N]
        
        return pred_classes, valid_mask
