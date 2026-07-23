"""
关系预测头

Architecture:
- 输入: h_node [B, N, D] 来自 AttributeHead
- 对偶构建: 使用连接性剪枝选择对偶
- 对于每个对偶 (i, j): concat(h_node_i, h_node_j) -> MLP -> 关系 logits
- 支持 "无关系" 类别 (索引 0)
输出:
- rel_logits: [B, num_pairs, num_relations] 关系类别 logits
- pair_indices: [num_pairs, 2] 选中的对偶索引
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RelationHead(nn.Module):
    """
    关系预测头 (Relation Prediction Head) 使用连接性剪枝
    
    关键特性:
    1. 接收来自 AttributeHead 的 h_node 特征 (级联)
    2. 基于目标得分的连接性剪枝
    3. 对每对节点进行关系分类
    
    输入:
        - h_node: [B, N, D] 来自 AttributeHead 的节点特征
        - obj_scores: [B, N] 用于剪枝的目标得分 (可选)
    
    输出:
        - rel_logits: [B, num_pairs, num_relations] 关系类别 logits
        - pair_indices: [num_pairs, 2] 选中的对偶索引
    """
    
    def __init__(self, 
                 d_in=256,                    # 输入维度 D
                 num_relations=51,            # 关系类别数量 + 1 (无关系)
                 hidden_dim=512,              # 隐藏层维度
                 max_pairs=200,               # 最大考虑对偶数量 (从 100 增加)
                 objectness_threshold=0.3,    # 有效目标阈值 (从 0.5 降低)
                 dropout=0.1,                 # Dropout 比例
                 use_global=True,             # 包含全局上下文
                 # 遗留参数 (忽略)
                 d_model=None):
        super(RelationHead, self).__init__()
        
        self.d_in = d_in
        self.num_relations = num_relations
        self.max_pairs = max_pairs
        self.objectness_threshold = objectness_threshold
        self.use_global = use_global
        
        # 实体融合: 将 fusion_rel 与 Object Head 的 h_entity 结合
        # 关系是发生在对象之间的，而不是属性之间
        self.entity_fusion = nn.Sequential(
            nn.Linear(2 * d_in, d_in),
            nn.LayerNorm(d_in),
            nn.GELU()
        )
        
        # 对偶特征维度: [subj; obj; (global)]
        pair_dim = 3 * d_in if use_global else 2 * d_in
        
        # 关系分类器
        self.classifier = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_relations)
        )
        
        # 连接性评分 (用于剪枝)
        self.connectivity_scorer = nn.Sequential(
            nn.Linear(2 * d_in, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def prune_pairs(self, h_node, obj_scores=None, obj_predictions=None, top_k=None):
        """
        连接性剪枝: 为每个样本选择有前景的对偶
        
        参数:
            h_node: [B, N, D] 节点特征
            obj_scores: [B, N] 可选的目标得分
            obj_predictions: [B, N] 可选的预测类别 (0 = 无对象)
            top_k: int, 覆盖最大考虑对偶数量 (max_pairs)
            
        返回:
            all_pairs_list: List of [num_pairs_i, 2] 每个样本的对偶索引
            all_scores_list: List of [num_pairs_i] 每个样本的对偶分数
        """
        B, N, D = h_node.shape
        device = h_node.device
        max_pairs = top_k if top_k else self.max_pairs
        
        all_pairs_list = []
        all_scores_list = []
        
        # 处理批次中的每个样本
        for b in range(B):
            # 确定此样本的有效对象
            if obj_predictions is not None:
                valid_mask = obj_predictions[b] != 0
            elif obj_scores is not None:
                valid_mask = obj_scores[b] > self.objectness_threshold
            else:
                valid_mask = torch.ones(N, dtype=torch.bool, device=device)
            
            valid_indices = valid_mask.nonzero(as_tuple=True)[0]
            num_valid = len(valid_indices)
            
            if num_valid < 2:
                # 对象数量不足，返回空对偶 (将在损失中被过滤)
                pair_indices = torch.zeros((0, 2), dtype=torch.long, device=device)
                scores = torch.zeros(0, device=device)
                all_pairs_list.append(pair_indices)
                all_scores_list.append(scores)
                continue
            
            # 生成有效对象之间的所有可能对偶
            sample_pairs = []
            for i in range(num_valid):
                for j in range(num_valid):
                    if i != j:
                        sample_pairs.append([valid_indices[i].item(), valid_indices[j].item()])
            
            if len(sample_pairs) == 0:
                pair_indices = torch.tensor([[0, 1]], dtype=torch.long, device=device)
                scores = torch.zeros(1, device=device)
                all_pairs_list.append(pair_indices)
                all_scores_list.append(scores)
                continue
            
            sample_pairs = torch.tensor(sample_pairs, dtype=torch.long, device=device)
            
            # 如果对偶数量过多，使用连接性评分进行剪枝
            if sample_pairs.shape[0] > max_pairs:
                # 为此样本的所有对偶打分
                subj_feat = h_node[b, sample_pairs[:, 0], :]  # [num_pairs, D]
                obj_feat = h_node[b, sample_pairs[:, 1], :]   # [num_pairs, D]
                pair_feat = torch.cat([subj_feat, obj_feat], dim=-1)  # [num_pairs, 2D]
                
                scores = self.connectivity_scorer(pair_feat).squeeze(-1)  # [num_pairs]
                
                # 选择 top-k 对偶
                k = min(max_pairs, len(scores))
                top_k_indices = scores.topk(k).indices
                pair_indices = sample_pairs[top_k_indices]
                connectivity_scores = scores[top_k_indices]
            else:
                pair_indices = sample_pairs
                connectivity_scores = torch.ones(sample_pairs.shape[0], device=device)
            
            all_pairs_list.append(pair_indices)
            all_scores_list.append(connectivity_scores)
        
        return all_pairs_list, all_scores_list
    
    def forward(self, fusion_rel, h_entity, pairs=None, obj_scores=None, obj_predictions=None):
        """
        前向传播，使用来自对象头的级联
        
        参数:
            fusion_rel: [B, N, D] 来自融合的任务特定特征 (任务='rel')
            h_entity: [B, N, D] 来自对象头的实体特征 (级联)
                     关系是在对象之间预测的，而不是属性之间！
            pairs: 每个样本的 [num_pairs_i, 2] 列表，或单个 [num_pairs, 2] (可选)
            obj_scores: [B, N] 对象得分 (可选)
            obj_predictions: [B, N] 预测的对象类别 (可选)
                   
        返回:
            rel_logits: [B, max_pairs, num_relations] 关系 logits (填充)
            pairs_list: 每个样本的实际对偶 [num_pairs_i, 2] 列表
        """
        # 合并 fusion_rel 与来自对象头的 h_entity
        # 关系是在检测到的对象之间预测的
        combined_entities = torch.cat([fusion_rel, h_entity], dim=-1)  # [B, N, 2*D]
        fused_entities = self.entity_fusion(combined_entities)  # [B, N, D]
        
        # 处理批次维度
        if fused_entities.dim() == 2:
            fused_entities = fused_entities.unsqueeze(0)
            squeeze_batch = True
        else:
            squeeze_batch = False
        
        B, N, d_in = fused_entities.shape
        device = fused_entities.device
        
        # 获取对偶 (如果未提供则进行剪枝)
        if pairs is None:
            pairs_list, _ = self.prune_pairs(fused_entities, obj_scores, obj_predictions)
        elif isinstance(pairs, list):
            pairs_list = pairs
        else:
            # 单个张量，适用于所有样本
            pairs_list = [pairs] * B
        
        # 分别处理每个样本
        all_rel_logits = []
        # 使用固定的 max_pairs 以确保 DataParallel 兼容性（各 GPU 输出形状一致）
        max_pairs_in_batch = self.max_pairs
        
        for b in range(B):
            sample_pairs = pairs_list[b]  # [num_pairs_i, 2]
            num_pairs = min(sample_pairs.shape[0], max_pairs_in_batch)  # 限制最大对数
            
            if num_pairs == 0:
                # 没有对偶，返回零 (将在损失中被掩码)
                rel_logits_b = torch.zeros(max_pairs_in_batch, self.num_relations, device=device)
            else:
                sample_pairs = sample_pairs[:num_pairs]  # 截断到最大对数
                # 提取对偶的特征 (使用融合的实体特征)
                subj_idx = sample_pairs[:, 0]  # [num_pairs]
                obj_idx = sample_pairs[:, 1]   # [num_pairs]
                
                subj_feat = fused_entities[b, subj_idx, :]  # [num_pairs, d_in]
                obj_feat = fused_entities[b, obj_idx, :]    # [num_pairs, d_in]
                
                # 拼接特征
                if self.use_global:
                    global_feat = fused_entities[b].mean(dim=0, keepdim=True).expand(num_pairs, -1)  # [num_pairs, d_in]
                    pair_feat = torch.cat([subj_feat, obj_feat, global_feat], dim=-1)  # [num_pairs, 3*d_in]
                else:
                    pair_feat = torch.cat([subj_feat, obj_feat], dim=-1)  # [num_pairs, 2*d_in]
                
                # 预测关系
                rel_logits_b = self.classifier(pair_feat)  # [num_pairs, num_relations]
                
                # 填充到 max_pairs_in_batch
                if rel_logits_b.shape[0] < max_pairs_in_batch:
                    padding = torch.zeros(
                        max_pairs_in_batch - rel_logits_b.shape[0],
                        self.num_relations,
                        device=device
                    )
                    rel_logits_b = torch.cat([rel_logits_b, padding], dim=0)
            
            all_rel_logits.append(rel_logits_b)
            
            # 更新 pairs_list 以反映截断后的对数
            if pairs_list[b].shape[0] > max_pairs_in_batch:
                pairs_list[b] = pairs_list[b][:max_pairs_in_batch]
        
        # 堆叠: [B, max_pairs, num_relations]
        rel_logits = torch.stack(all_rel_logits, dim=0)
        
        if squeeze_batch:
            rel_logits = rel_logits.squeeze(0)
            pairs_list = pairs_list[0]
        
        return rel_logits, pairs_list
    
    @staticmethod
    def generate_all_pairs(num_objs, exclude_self=True):
        """生成所有对象对"""
        pairs = []
        for i in range(num_objs):
            for j in range(num_objs):
                if exclude_self and i == j:
                    continue
                pairs.append([i, j])
        return torch.tensor(pairs, dtype=torch.long) if pairs else torch.zeros(0, 2, dtype=torch.long)
    
    def get_predictions(self, rel_logits, pair_indices, threshold=0.5):
        """
        得到预测的关系
        
        参数:
            rel_logits: [B, num_pairs, num_relations]
            pair_indices: [num_pairs, 2]
            threshold: confidence threshold
            
        返回:
            rel_classes: [B, num_pairs] 预测的关系类别
            valid_mask: [B, num_pairs] 有效（非空）关系的掩码
        """
        # Softmax 概率值
        probs = F.softmax(rel_logits, dim=-1)  # [B, num_pairs, num_relations]
        
        # 预测的类别
        rel_classes = rel_logits.argmax(dim=-1)  # [B, num_pairs]
        
        # 有效掩码: 非 "无关系" (类别 0) 且高置信度
        max_probs = probs.max(dim=-1).values  # [B, num_pairs]
        valid_mask = (rel_classes != 0) & (max_probs > threshold)  # [B, num_pairs]
        
        return rel_classes, valid_mask