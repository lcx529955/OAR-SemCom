"""
OAR预测损失函数

Hungarian Matcher（匈牙利匹配器）:
- 基于类别和属性成本将预测与GT匹配 (无边界框)
- 使用 scipy.optimize.linear_sum_assignment

损失函数:
- Object: Focal Loss 用于类别不平衡
- Attribute: BCEWithLogitsLoss (多标签)
- Relation: CrossEntropy
- Deep Supervision: 每个解码器层的辅助损失

Total Loss: L = λ_obj * L_obj + λ_attr * L_attr + λ_rel * L_rel + λ_aux * Σ L_aux_i
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

class HungarianMatcher(nn.Module):
    """
    匈牙利匹配器 (Hungarian Matcher) 用于 OAR 预测 (无边界框)
    
    基于以下内容将预测实体与真实值匹配:
    1. 类别成本: -prob[gt_class] 
    2. 属性成本: 预测与真实属性之间的 BCE
    
    由于没有边界框，因此没有 IoU 成本。
    """
    
    def __init__(self, 
                 cost_class=2.0,              # 类别匹配权重
                 cost_attr=1.0,               # 属性匹配权重
                 use_focal_cost=True):        # 是否使用类似 Focal 的类别成本
        super().__init__()
        self.cost_class = cost_class
        self.cost_attr = cost_attr
        self.use_focal_cost = use_focal_cost
    
    @torch.no_grad()
    def forward(self, outputs, targets):
        """
        执行匈牙利匹配
        
        参数:
            outputs: dict 包含以下内容:
                - 'obj_logits': [B, N, num_classes]
                - 'attr_logits': [B, N, num_attrs] (可选)
            targets: dict 包含以下内容:
                - 'obj_labels': [B, M] GT 对象类别 (M <= N)
                - 'attr_labels': [B, M, num_attrs] GT 属性
                - 'num_objs': [B] 每个样本的 GT 对象数量
        
        返回:
            indices: List[Tuple(Tensor, Tensor)] 每个样本的匹配索引
                     每个元组: (pred_indices, gt_indices)
        """
        B, N, C = outputs['obj_logits'].shape
        
        # 利用 Softmax 计算类别概率
        obj_probs = F.softmax(outputs['obj_logits'], dim=-1)  # [B, N, C]
        
        indices = []
        
        for b in range(B):
            num_gt = targets['num_objs'][b].item() if 'num_objs' in targets else targets['obj_labels'][b].shape[0]
            
            if num_gt == 0:
                # 没有 GT 对象
                indices.append((torch.tensor([], dtype=torch.long, device=obj_probs.device), 
                              torch.tensor([], dtype=torch.long, device=obj_probs.device)))
                continue
            
            # 获取该样本的 GT 类别
            gt_classes = targets['obj_labels'][b, :num_gt]  # [M]
            
            # 类别成本: GT 类别的负对数概率
            if self.use_focal_cost:
                # 类似 Focal 的成本: 对自信错误预测的惩罚更高
                alpha = 0.25
                gamma = 2.0
                prob_gt = obj_probs[b, :, gt_classes]  # [N, M]
                cost_class = -alpha * (1 - prob_gt) ** gamma * torch.log(prob_gt + 1e-8)
            else:
                # 标准负对数概率
                cost_class = -torch.log(obj_probs[b, :, gt_classes] + 1e-8)  # [N, M]
            
            # 属性成本 (如果可用)
            if 'attr_logits' in outputs and 'attr_labels' in targets:
                attr_probs = torch.sigmoid(outputs['attr_logits'][b])  # [N, num_attrs]
                gt_attrs = targets['attr_labels'][b, :num_gt]  # [M, num_attrs]
                
                # 每个 (pred, gt) 对的 BCE 成本
                # attr_probs: [N, A], gt_attrs: [M, A] -> cost: [N, M]
                cost_attr = torch.zeros(N, num_gt, device=obj_probs.device)
                
                # === 修改开始: 修复 AMP 模式下的 binary_cross_entropy 报错 ===
                # 临时关闭 autocast 并强制使用 float32 计算损失矩阵
                with torch.amp.autocast('cuda', enabled=False):
                    # 预先转换为 float32，避免在循环中重复转换
                    curr_attr_probs = attr_probs.float()
                    curr_gt_attrs = gt_attrs.float()
                    
                    for i in range(N):
                        for j in range(num_gt):
                            # 计算二值交叉熵
                            cost_attr[i, j] = F.binary_cross_entropy(
                                curr_attr_probs[i], 
                                curr_gt_attrs[j], 
                                reduction='mean'
                            )
                # === 修改结束 ===
                
            else:
                cost_attr = torch.zeros(N, num_gt, device=obj_probs.device)
            
            # 总成本矩阵
            cost_matrix = self.cost_class * cost_class + self.cost_attr * cost_attr  # [N, M]
            
            # 匈牙利算法
            cost_np = cost_matrix.cpu().numpy()
            pred_idx, gt_idx = linear_sum_assignment(cost_np)
            
            indices.append((
                torch.tensor(pred_idx, dtype=torch.long, device=obj_probs.device),
                torch.tensor(gt_idx, dtype=torch.long, device=obj_probs.device)
            ))
        
        return indices


class FocalLoss(nn.Module):
    """
    针对类别不平衡的 Focal 损失函数 (单标签分类)
    
    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
    
    参数:
        alpha: 权重因子 (默认: 0.25)
        gamma: 聚焦参数 γ >= 0 (默认: 2.0)
        reduction: 'none' | 'mean' | 'sum'
    """
    
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        """
        参数:
            inputs: [N, C] logits
            targets: [N] 类别标签
        """
        # Cross Entropy 本身是混合精度安全的，但为了保险起见，复杂的指数运算也可以强制 float32
        # 不过通常 F.cross_entropy 内部处理得很好，这里维持原状即可
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        p_t = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - p_t) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class MultiLabelFocalLoss(nn.Module):
    """
    针对多标签分类的 Focal 损失函数
    
    解决 BCE + pos_weight 的两个局限:
    1. pos_weight 只管"数量"，不管"难度" - 大量简单负样本的梯度会淹没正样本
    2. Clamping 限制了权重威力 - 真实数据倾斜可能是 1:1000
    
    Focal Loss 通过 (1-pt)^gamma 项:
    - 对简单样本（Easy Negatives）: pt接近1时，该项趋近0，直接"静音"
    - 对困难样本（Hard Positives）: pt很低时，该项趋近1，保持原样
    
    参数:
        alpha: 正样本权重因子 (默认: 0.75，对于稀疏属性场景提高正样本权重)
               0.75 意味着正样本权重 0.75，负样本权重 0.25
        gamma: 聚焦参数 γ >= 0 (默认: 2.0，压制简单样本)
        reduction: 'none' | 'mean' | 'sum'
    """
    
    def __init__(self, alpha=0.75, gamma=2.0, reduction='mean'):
        super(MultiLabelFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        """
        参数:
            inputs: [N, A] logits (未经过 sigmoid)
            targets: [N, A] multi-hot labels (0 或 1)
        """
        # 1. 计算基本的 BCE Loss (不带 reduction，保留每个元素的 loss)
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets.to(inputs.dtype), reduction='none')
        
        # 2. 计算概率 p_t
        # 如果 target是1, pt = sigmoid(input); 如果 target是0, pt = 1 - sigmoid(input)
        # 利用 pt = exp(-bce_loss) 的数学等价性
        pt = torch.exp(-bce_loss)
        
        # 3. 计算 Focal Term: (1 - pt)^gamma
        # 这是核心：对于简单样本(pt高)，该项趋近0，压制其梯度
        focal_term = (1 - pt) ** self.gamma
        
        # 4. 计算 Alpha Term (平衡正负样本)
        # alpha 用于正样本，(1-alpha) 用于负样本
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        
        # 5. 最终 Loss = alpha_t * (1-pt)^gamma * BCE
        loss = alpha_t * focal_term * bce_loss
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class MultiTaskLoss(nn.Module):
    """
    使用匈牙利匹配的 OAR 预测多任务损失
    
    损失组件:
        1. 对象分类: Focal Loss
        2. 语义属性: BCEWithLogitsLoss
        3. 关系: CrossEntropy
        4. 深度监督: 中间解码器输出的辅助损失
    
    参数:
        lambda_obj: 对象损失的权重
        lambda_attr: 属性损失的权重
        lambda_rel: 关系损失的权重
        lambda_aux: 辅助损失（深度监督）的权重
        use_hungarian: 是否使用匈牙利匹配 (默认: True)
        use_focal: 是否对对象使用 Focal Loss (默认: True)
    """
    
    def __init__(self, 
                 lambda_obj=2.0, 
                 lambda_attr=1.0, 
                 lambda_rel=1.0,
                 lambda_aux=0.5,
                 use_hungarian=True,
                 use_focal=True,
                 num_classes=151,
                 num_attributes=26,
                 bg_weight=0.3,  # 背景损失权重（增大可减少过度预测）
                 use_count_penalty=False,  # 是否启用预测数量惩罚
                 lambda_count=0.5,  # 数量惩罚权重
                 attr_focal_alpha=0.75,  # 属性 Focal Loss 的 alpha 参数 (正样本权重，0.75让正样本更受重视)
                 attr_focal_gamma=2.0):  # 属性 Focal Loss 的 gamma 参数
        super(MultiTaskLoss, self).__init__()
        
        self.lambda_obj = lambda_obj
        self.lambda_attr = lambda_attr
        self.lambda_rel = lambda_rel
        self.lambda_aux = lambda_aux
        self.use_hungarian = use_hungarian
        self.use_focal = use_focal
        self.bg_weight = bg_weight  # 保存背景权重
        self.use_count_penalty = use_count_penalty
        self.lambda_count = lambda_count
        
        # 匹配器
        if use_hungarian:
            self.matcher = HungarianMatcher(cost_class=2.0, cost_attr=1.0)
        else:
            self.matcher = None
        
        # 损失函数
        if use_focal:
            self.obj_loss_fn = FocalLoss(alpha=0.25, gamma=2.0, reduction='mean')
        else:
            self.obj_loss_fn = nn.CrossEntropyLoss(reduction='mean')
        
        # 属性损失：使用 MultiLabelFocalLoss 替代 BCEWithLogitsLoss
        # 解决稀疏属性学习困难的问题（pos_weight只管数量不管难度）
        self.attr_loss_fn = MultiLabelFocalLoss(
            alpha=attr_focal_alpha,  # 正样本权重，配合gamma使用
            gamma=attr_focal_gamma,  # 聚焦参数，压制简单负样本
            reduction='mean'
        )
        self.rel_loss_fn = nn.CrossEntropyLoss(reduction='mean')
        
        # "无对象" 类别（背景）的类别权重
        # 前景类别的权重更高
        self.empty_weight = torch.ones(num_classes)
        self.empty_weight[0] = 0.1  # "无对象" 类别的权重较低
    
    def forward(self, predictions, targets, intermediate_outputs=None):
        """
        计算总损失
        
        参数:
            predictions: dict 包含:
                - 'obj_logits': [B, N, num_classes]
                - 'attr_logits': [B, N, num_attrs]
                - 'rel_logits': [B, num_pairs, num_relations]
                - 'rel_pairs': [num_pairs, 2]
            targets: dict 包含:
                - 'obj_labels': [B, M] or [B, N] GT 对象类别
                - 'attr_labels': [B, M, num_attrs] or [B, N, num_attrs]
                - 'triples': List[Tensor] GT 三元组 [K, 3]
                - 'num_objs': [B] GT 对象数量
            intermediate_outputs: 中间解码器输出的列表，用于深度监督
        
        返回:
            total_loss: 标量
            loss_dict: 包含各个损失的字典
        """
        loss_dict = {}
        
        # 获取匹配索引
        if self.use_hungarian:
            indices = self.matcher(predictions, targets)
        else:
            indices = None
        
        # 1. 对象分类损失
        obj_loss = self.compute_object_loss(
            predictions['obj_logits'],
            targets['obj_labels'],
            targets.get('num_objs'),
            indices
        )
        loss_dict['loss_obj'] = obj_loss
        
        # 2. 属性损失
        if 'attr_logits' in predictions and 'attr_labels' in targets:
            attr_loss = self.compute_attribute_loss(
                predictions['attr_logits'],
                targets['attr_labels'],
                targets.get('num_objs'),
                indices,
                targets
            )
            loss_dict['loss_attr'] = attr_loss
        else:
            attr_loss = torch.tensor(0.0, device=predictions['obj_logits'].device)
        
        # 3. 关系损失
        if 'rel_logits' in predictions and 'triples' in targets:
            rel_loss = self.compute_relation_loss(
                predictions['rel_logits'],
                predictions.get('rel_pairs'),
                targets['triples'],
                indices=indices  # 传递匈牙利匹配索引
            )
            loss_dict['loss_rel'] = rel_loss
        else:
            rel_loss = torch.tensor(0.0, device=predictions['obj_logits'].device)
        
        # 4. 深度监督（辅助损失）
        aux_loss = torch.tensor(0.0, device=predictions['obj_logits'].device)
        if intermediate_outputs is not None and len(intermediate_outputs) > 0:
            for i, aux_output in enumerate(intermediate_outputs[:-1]):  # 跳过最后一个（已使用）
                aux_obj_loss = self.compute_object_loss_simple(
                    aux_output, targets['obj_labels'], targets.get('num_objs')
                )
                aux_loss = aux_loss + aux_obj_loss
            aux_loss = aux_loss / max(len(intermediate_outputs) - 1, 1)
            loss_dict['loss_aux'] = aux_loss
        
        # 5. 预测数量惩罚（可选，减少过度预测）
        count_loss = torch.tensor(0.0, device=predictions['obj_logits'].device)
        if self.use_count_penalty:
            count_loss = self.compute_count_penalty(
                predictions['obj_logits'],
                targets['num_objs']
            )
            loss_dict['loss_count'] = count_loss
        
        # 总加权损失
        total_loss = (
            self.lambda_obj * obj_loss +
            self.lambda_attr * attr_loss +
            self.lambda_rel * rel_loss +
            self.lambda_aux * aux_loss +
            self.lambda_count * count_loss
        )
        loss_dict['loss_total'] = total_loss
        
        return total_loss, loss_dict
    
    def compute_object_loss(self, obj_logits, obj_labels, num_objs, indices=None):
        """计算对象分类损失（使用匈牙利匹配）"""
        B, N, C = obj_logits.shape
        device = obj_logits.device
        
        if indices is not None:
            # 使用匹配索引
            total_loss = torch.tensor(0.0, device=device)
            num_matched = 0
            
            for b in range(B):
                pred_idx, gt_idx = indices[b]
                if len(pred_idx) == 0:
                    continue
                
                # 获取匹配的预测和目标
                matched_logits = obj_logits[b, pred_idx]  # [M, C]
                
                # 获取匹配位置的GT标签
                if num_objs is not None:
                    matched_labels = obj_labels[b, gt_idx]  # [M]
                else:
                    matched_labels = obj_labels[b, gt_idx]
                
                # Focal loss
                if len(matched_logits) > 0:
                    loss = self.obj_loss_fn(matched_logits, matched_labels)
                    total_loss = total_loss + loss
                    num_matched += 1
                
                # 还要计算未匹配预测的损失（应该预测为“无对象”）
                all_pred_idx = set(range(N))
                matched_set = set(pred_idx.tolist())
                unmatched_idx = list(all_pred_idx - matched_set)
                
                if len(unmatched_idx) > 0:
                    unmatched_logits = obj_logits[b, unmatched_idx]  # [N-M, C]
                    unmatched_labels = torch.zeros(len(unmatched_idx), dtype=torch.long, device=device)
                    # 使用可配置的背景权重（增大此值可减少过度预测）
                    loss_bg = self.obj_loss_fn(unmatched_logits, unmatched_labels) * self.bg_weight
                    total_loss = total_loss + loss_bg
            
            return total_loss / max(num_matched, 1)
        else:
            # 简单的损失计算（不使用匹配）
            return self.compute_object_loss_simple(obj_logits, obj_labels, num_objs)
    
    def compute_object_loss_simple(self, obj_logits, obj_labels, num_objs=None):
        """简单的对象损失计算（不使用匈牙利匹配）"""
        B, N, C = obj_logits.shape
        
        # 展平
        logits_flat = obj_logits.view(B * N, C)
        
        # 如果需要，扩展标签
        if obj_labels.shape[1] < N:
            # 用“无对象”（0）填充
            padded_labels = torch.zeros(B, N, dtype=torch.long, device=obj_logits.device)
            M = obj_labels.shape[1]
            padded_labels[:, :M] = obj_labels
            labels_flat = padded_labels.view(B * N)
        else:
            labels_flat = obj_labels.view(B * N)
        
        return self.obj_loss_fn(logits_flat, labels_flat)
    
    def compute_attribute_loss(self, attr_logits, attr_labels, num_objs, indices=None, targets=None):
        """计算属性损失（使用匹配 + MultiLabelFocalLoss）
        
        使用 Focal Loss 替代 BCE + pos_weight，解决：
        1. pos_weight 只管"数量"不管"难度" - 大量简单负样本梯度淹没正样本
        2. Clamping 限制权重威力 - 真实数据倾斜可能是 1:1000
        
        Focal Loss 通过 (1-pt)^gamma 自动压制简单样本，无需手动设置 pos_weight
        """
        B, N, A = attr_logits.shape
        device = attr_logits.device
        
        if indices is not None:
            total_loss = torch.tensor(0.0, device=device)
            num_matched = 0
            
            for b in range(B):
                pred_idx, gt_idx = indices[b]
                if len(pred_idx) == 0:
                    continue
                
                matched_logits = attr_logits[b, pred_idx]  # [M, A]
                matched_labels = attr_labels[b, gt_idx]    # [M, A]
                
                if len(matched_logits) > 0:
                    # 仅在前景对象上计算损失（背景不应该有属性）
                    # 获取匹配的对象标签以过滤背景
                    matched_obj_labels = targets['obj_labels'][b, gt_idx] if 'obj_labels' in targets else None
                    
                    # 过滤条件: 是前景对象（类别 > 0）
                    # 注意：不再要求 has_attrs，让模型学习预测"无属性"也是一种信息
                    if matched_obj_labels is not None:
                        is_foreground = matched_obj_labels > 0
                        valid_mask = is_foreground
                    else:
                        # 如果没有对象标签，只过滤掉明显的背景（全零属性且索引靠后的）
                        valid_mask = torch.ones(len(matched_logits), dtype=torch.bool, device=device)
                    
                    if valid_mask.any():
                        matched_logits = matched_logits[valid_mask]
                        matched_labels = matched_labels[valid_mask]
                        
                        # 使用 MultiLabelFocalLoss
                        # Focal Loss 自带机制处理类别不平衡，无需额外 pos_weight
                        loss = self.attr_loss_fn(matched_logits, matched_labels)
                        total_loss = total_loss + loss
                        num_matched += 1
            
            if num_matched == 0:
                return torch.tensor(0.0, device=device)
            
            return total_loss / num_matched
        else:
            # 简单的损失计算（不使用匹配）
            # 直接使用 MultiLabelFocalLoss，无需手动计算 pos_weight
            return self.attr_loss_fn(
                attr_logits.view(-1, A),
                attr_labels.view(-1, A)
            )
    
    def compute_relation_loss(self, rel_logits, pred_pairs, gt_triples_list, indices=None):
        """计算关系损失（使用匹配的负样本）
        
        Args:
            rel_logits: [B, max_pairs, num_rels] 预测的关系logits
            pred_pairs: 每个样本的 [num_pairs_i, 2] 列表，或单个 [num_pairs, 2]
            gt_triples_list: 每个样本的地面真实三元组 [K, 3] 列表
            indices: 来自匈牙利匹配器的 (pred_idx, gt_idx) 元组列表（可选）
        
        Returns:
            loss: 标量
        """
        B, max_pairs, num_rels = rel_logits.shape
        device = rel_logits.device
        
        target_rels = []
        valid_mask = []
        is_positive = []  # 标记是否为正样本（有关系）
        
        for b in range(B):
            gt_triples = gt_triples_list[b]
            sample_pairs = pred_pairs[b] if isinstance(pred_pairs, list) else pred_pairs
            
            if sample_pairs.shape[0] == 0:
                # 该样本没有配对
                target_rels.append(torch.zeros(max_pairs, dtype=torch.long, device=device))
                valid_mask.append(torch.zeros(max_pairs, dtype=torch.bool, device=device))
                is_positive.append(torch.zeros(max_pairs, dtype=torch.bool, device=device))
                continue
            
            num_pairs = sample_pairs.shape[0]
            batch_targets = torch.zeros(max_pairs, dtype=torch.long, device=device)
            batch_valid = torch.zeros(max_pairs, dtype=torch.bool, device=device)
            batch_positive = torch.zeros(max_pairs, dtype=torch.bool, device=device)
            
            # 如果使用匈牙利匹配，构建从预测到GT的索引映射
            pred_to_gt = {}
            if indices is not None and b < len(indices):
                pred_idx, gt_idx = indices[b]
                for p, g in zip(pred_idx.tolist(), gt_idx.tolist()):
                    pred_to_gt[p] = g
            
            # 使用GT索引构建GT关系映射
            gt_rel_map = {}
            for gt_idx in range(gt_triples.shape[0]):
                s, p, o = gt_triples[gt_idx].tolist()
                gt_rel_map[(s, o)] = p
            
            # 将预测的配对与GT匹配
            for p_idx in range(min(num_pairs, max_pairs)):
                pred_subj, pred_obj = sample_pairs[p_idx].tolist()
                
                # 如果存在映射，将预测索引映射到GT索引
                if pred_to_gt:
                    gt_subj = pred_to_gt.get(pred_subj, -1)
                    gt_obj = pred_to_gt.get(pred_obj, -1)
                else:
                    # 没有匹配，使用直接索引
                    gt_subj = pred_subj
                    gt_obj = pred_obj
                
                # 检查该配对是否存在于GT中（使用GT索引）
                if gt_subj >= 0 and gt_obj >= 0 and (gt_subj, gt_obj) in gt_rel_map:
                    # 正样本：存在GT关系
                    batch_targets[p_idx] = gt_rel_map[(gt_subj, gt_obj)]
                    batch_valid[p_idx] = True
                    batch_positive[p_idx] = True
                else:
                    # 负样本：没有关系（类0通常表示'无关系'或背景）
                    batch_targets[p_idx] = 0
                    batch_valid[p_idx] = True  # 也在负样本上训练
                    batch_positive[p_idx] = False
            
            target_rels.append(batch_targets)
            valid_mask.append(batch_valid)
            is_positive.append(batch_positive)
        
        target_rels = torch.stack(target_rels)
        valid_mask = torch.stack(valid_mask)
        is_positive = torch.stack(is_positive)
        
        if valid_mask.sum() > 0:
            valid_logits = rel_logits[valid_mask]
            valid_targets = target_rels[valid_mask]
            valid_positive = is_positive[valid_mask]
            
            # 计算正负样本数量，用于平衡
            num_pos = valid_positive.sum().item()
            num_neg = (~valid_positive).sum().item()
            
            if num_pos > 0 and num_neg > 0:
                # 使用加权损失平衡正负样本
                # 给正样本（有关系）更高的权重
                pos_weight = min(num_neg / num_pos, 10.0)  # 限制最大权重
                
                # 分别计算正负样本损失
                pos_mask = valid_positive
                neg_mask = ~valid_positive
                
                loss_pos = torch.tensor(0.0, device=device)
                loss_neg = torch.tensor(0.0, device=device)
                
                if pos_mask.sum() > 0:
                    loss_pos = F.cross_entropy(valid_logits[pos_mask], valid_targets[pos_mask], reduction='mean')
                
                if neg_mask.sum() > 0:
                    # 对负样本使用较低的权重（因为它们太多了）
                    loss_neg = F.cross_entropy(valid_logits[neg_mask], valid_targets[neg_mask], reduction='mean')
                
                # 组合损失：正样本权重更高
                total_loss = pos_weight * loss_pos + 0.5 * loss_neg
                return total_loss
            else:
                # 只有一种样本时，使用标准损失
                return self.rel_loss_fn(valid_logits, valid_targets)
        
        return torch.tensor(0.0, device=device)
    
    def compute_count_penalty(self, obj_logits, num_objs):
        """
        计算预测数量惩罚，鼓励模型预测接近GT的对象数量
        
        参数:
            obj_logits: [B, N, C] 对象预测logits
            num_objs: [B] 每个样本的GT对象数量
        
        返回:
            count_loss: 数量惩罚损失
        """
        B, N, C = obj_logits.shape
        device = obj_logits.device
        
        # 计算每个样本预测的前景对象数量
        obj_probs = F.softmax(obj_logits, dim=-1)  # [B, N, C]
        
        # 预测为前景的概率（类别 > 0）
        fg_probs = 1 - obj_probs[:, :, 0]  # [B, N]，减去背景类概率
        
        # 预测的对象数量（软计数）
        pred_counts = fg_probs.sum(dim=1)  # [B]
        
        # GT对象数量
        gt_counts = num_objs.to(fg_probs.dtype)  # [B]
        
        # L1损失鼓励预测数量接近GT数量
        count_loss = F.l1_loss(pred_counts, gt_counts, reduction='mean')
        
        return count_loss


# 向后兼容别名
MultiTaskLoss_v1 = MultiTaskLoss