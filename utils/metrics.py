"""
oar的评估指标

执行指标:
- Object Recall@K
- Attribute mAP / F1
- Relation Recall@50 / @100
- Graph Edit Distance (GED)
"""

import torch
import numpy as np
from sklearn.metrics import average_precision_score, f1_score
from scipy.optimize import linear_sum_assignment
import networkx as nx


# E5 (R1.1/R2.1): VG 49 谓词中纯方位/支撑/包含/邻接/朝向类的"空间关系"子集 id。
# 用于量化模型恢复"导航/避障所需的相对空间拓扑"的能力 (vs 占有/动作/材质等非空间谓词)。
# 谓词名见 vocab_mm.json['pred_idx_to_name']。
SPATIAL_PRED_IDS = frozenset({
    1,   # on
    2,   # next to
    4,   # parked on
    5,   # by
    7,   # along
    8,   # against
    9,   # in
    10,  # under
    13,  # sitting in
    15,  # beside
    16,  # walking on
    17,  # at
    18,  # on top of
    19,  # behind
    22,  # near
    23,  # sitting on
    24,  # hanging on
    25,  # in front of
    27,  # above
    28,  # over
    30,  # on side of
    31,  # riding
    32,  # inside
    33,  # attached to
    34,  # around
    36,  # standing on
    37,  # laying on
    39,  # below
    40,  # standing in
    41,  # covering
    42,  # covered in
    47,  # overlays
})


def compute_metrics(predictions, targets, k_list=[20, 50, 100]):
    """
    计算所有评估指标
    
    参数:
        predictions: dict 包含以下内容:
            - 'obj_labels': [B, N] 预测的对象类别
            - 'obj_scores': [B, N] 对象置信度分数
            - 'attr_probs': [B, N, A] 属性概率
            - 'rel_labels': [B, R] 预测的关系类别  
            - 'rel_scores': [B, R] 关系置信度分数
            - 'rel_triplets': [B, R, 2] 主体/对象索引
        targets: dict 包含以下内容:
            - 'obj_labels': [B, N] 真实的对象类别
            - 'attr_labels': [B, N, A] 真实的属性 (多热编码)
            - 'rel_labels': [B, R] 真实的关系类别
            - 'rel_triplets': [B, R, 2] 真实的主体/对象索引
        k_list: Recall@K 的 K 值列表
    
    返回:
        metrics: dict 包含所有计算的评估指标
    """
    metrics = {}
    
    # Object Recall@K
    for k in k_list:
        obj_recall = compute_object_recall_at_k(
            predictions['obj_labels'], 
            predictions['obj_scores'],
            targets['obj_labels'],
            k=k
        )
        metrics[f'obj_recall@{k}'] = obj_recall
    
    # Object Precision@K and F1@K
    for k in k_list:
        obj_precision = compute_object_precision_at_k(
            predictions['obj_labels'],
            predictions['obj_scores'],
            targets['obj_labels'],
            k=k
        )
        metrics[f'obj_precision@{k}'] = obj_precision
        
        # 计算F1分数 (基于已有的recall和新的precision)
        obj_recall = metrics[f'obj_recall@{k}']
        if obj_recall + obj_precision > 0:
            obj_f1 = 2 * (obj_precision * obj_recall) / (obj_precision + obj_recall)
        else:
            obj_f1 = 0.0
        metrics[f'obj_f1@{k}'] = obj_f1
    
    # Attribute Classification Metrics (分类指标)
    attr_metrics = compute_attribute_classification_metrics(
        predictions['attr_probs'],
        targets['attr_labels']
    )
    metrics['attr_accuracy'] = attr_metrics['accuracy']
    metrics['attr_precision'] = attr_metrics['precision']
    metrics['attr_recall'] = attr_metrics['recall']
    metrics['attr_f1'] = attr_metrics['f1']
    
    # 关系Recall@10/15/20/50 以及 mRecall (每类的平均召回率)
    # 遵循场景图生成评估协议；数据集平均~11个关系，最多54个
    for k in [10, 15, 20, 50]:
        rel_recall, mrecall, recall_hits, recall_counts = compute_relation_recall_at_k(
            predictions['rel_labels'],
            predictions['rel_scores'],
            predictions['rel_triplets'],
            predictions['obj_labels'],  # 需要对象类别以进行完整的三元组匹配
            targets['rel_labels'],
            targets['rel_triplets'],
            targets['obj_labels'],
            k=k,
            num_relations=predictions.get('num_relations', 51)
        )
        metrics[f'rel_recall@{k}'] = rel_recall
        metrics[f'rel_mrecall@{k}'] = mrecall

        # E5: 空间关系子集 vs 非空间子集 Recall@K (additive, 不影响既有指标)
        try:
            sp_hits = sum(recall_hits.get(r, 0) for r in SPATIAL_PRED_IDS)
            sp_cnt = sum(recall_counts.get(r, 0) for r in SPATIAL_PRED_IDS)
            nsp_hits = sum(h for r, h in recall_hits.items()
                           if r > 0 and r not in SPATIAL_PRED_IDS)
            nsp_cnt = sum(c for r, c in recall_counts.items()
                          if r > 0 and r not in SPATIAL_PRED_IDS)
            metrics[f'rel_recall_spatial@{k}'] = (sp_hits / sp_cnt) if sp_cnt > 0 else 0.0
            metrics[f'rel_recall_nonspatial@{k}'] = (nsp_hits / nsp_cnt) if nsp_cnt > 0 else 0.0
        except Exception:
            pass

    # Graph Edit Distance
    ged = compute_graph_edit_distance(
        predictions['obj_labels'],
        predictions['rel_labels'],
        predictions['rel_triplets'],
        targets['obj_labels'],
        targets['rel_labels'],
        targets['rel_triplets']
    )
    metrics['graph_edit_distance'] = ged
    
    return metrics


def compute_object_precision_at_k(pred_labels, pred_scores, gt_labels, k=20):
    """
    计算对象Precision@K（考虑类别数量匹配）
    
    参数:
        pred_labels: [B, N] 预测的对象类别
        pred_scores: [B, N] 对象置信度分数
        gt_labels: [B, N] 真实的对象类别 (0 表示填充)
        k: 考虑的前K个预测值
    
    返回:
        precision: batch 的平均准确率
    """
    from collections import Counter
    
    batch_size = pred_labels.size(0)
    precisions = []
    
    for b in range(batch_size):
        # 获取真实对象 (排除标签为 0 的填充)
        gt_objs = gt_labels[b][gt_labels[b] > 0].cpu().numpy()
        if len(gt_objs) == 0:
            continue
        
        # 按分数排序预测值并取前K个
        scores_b = pred_scores[b]
        _, top_k_indices = torch.topk(scores_b, min(k, len(scores_b)))
        pred_top_k = pred_labels[b][top_k_indices].cpu().numpy()
        
        # 过滤掉预测中的填充标签(0)
        pred_top_k_valid = pred_top_k[pred_top_k > 0]
        
        # 如果没有有效预测（都是背景），precision为0
        if len(pred_top_k_valid) == 0:
            precisions.append(0.0)
            continue
        
        # 使用计数器来考虑类别数量（而不是仅检查存在性）
        gt_counter = Counter(gt_objs)
        pred_counter = Counter(pred_top_k_valid)
        
        # 计算正确预测的数量（考虑每个类别的数量）
        matches = 0
        for label, pred_count in pred_counter.items():
            gt_count = gt_counter.get(label, 0)
            # 最多匹配GT中该类别的数量
            matches += min(pred_count, gt_count)
        
        # Precision = 正确预测数 / 预测总数
        precision = matches / len(pred_top_k_valid)
        precisions.append(precision)
    
    return np.mean(precisions) if precisions else 0.0


def compute_object_recall_at_k(pred_labels, pred_scores, gt_labels, k=20):
    """
    计算对象Recall@K（考虑类别数量匹配）
    
    参数:
        pred_labels: [B, N] 预测的对象类别
        pred_scores: [B, N] 对象置信度分数
        gt_labels: [B, N] 真实的对象类别 (0 表示填充)
        k: 考虑的前K个预测值
    
    返回:
        recall: batch 的平均召回率
    """
    from collections import Counter
    
    batch_size = pred_labels.size(0)
    recalls = []
    
    for b in range(batch_size):
        # 获取真实对象 (排除标签为 0 的填充)
        gt_objs = gt_labels[b][gt_labels[b] > 0].cpu().numpy()
        if len(gt_objs) == 0:
            continue
        
        # 按分数排序预测值并取前K个
        scores_b = pred_scores[b]
        _, top_k_indices = torch.topk(scores_b, min(k, len(scores_b)))
        pred_top_k = pred_labels[b][top_k_indices].cpu().numpy()
        
        # 使用计数器来考虑类别数量
        gt_counter = Counter(gt_objs)
        pred_counter = Counter(pred_top_k)
        
        # 计算召回的GT对象数量
        matches = 0
        for label, gt_count in gt_counter.items():
            pred_count = pred_counter.get(label, 0)
            # 最多召回GT中该类别的数量
            matches += min(pred_count, gt_count)
        
        recall = matches / len(gt_objs)
        recalls.append(recall)
    
    return np.mean(recalls) if recalls else 0.0


def compute_attribute_classification_metrics(attr_probs, attr_labels, threshold=0.5):
    """
    计算属性分类指标 (Accuracy, Precision, Recall, F1)
    
    参数:
        attr_probs: [B, N, A] 预测的属性概率
        attr_labels: [B, N, A] 真实的属性 (多热编码)
        threshold: 二值化预测的概率阈值
    
    返回:
        dict: 包含 accuracy, precision, recall, f1 的字典
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score
    
    # 展平到 [B*N, A] (BFloat16需要先转float32才能转numpy)
    attr_probs_flat = attr_probs.view(-1, attr_probs.size(-1)).float().cpu().numpy()
    attr_labels_flat = attr_labels.view(-1, attr_labels.size(-1)).float().cpu().numpy()
    
    # 二值化预测
    attr_preds_flat = (attr_probs_flat > threshold).astype(int)
    
    # 移除没有属性的样本
    has_attr = attr_labels_flat.sum(axis=1) > 0
    if has_attr.sum() == 0:
        return {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
    
    attr_preds_flat = attr_preds_flat[has_attr]
    attr_labels_flat = attr_labels_flat[has_attr]
    
    # 计算样本级别准确率 (Subset Accuracy / Exact Match Ratio)
    # 对于每个样本，所有标签都必须正确才算正确
    exact_match = (attr_preds_flat == attr_labels_flat).all(axis=1).mean()
    
    # 计算标签级别指标 (micro平均 - 适合多标签分类)
    # 展平所有标签用于计算
    y_true_flat = attr_labels_flat.flatten()
    y_pred_flat = attr_preds_flat.flatten()
    
    try:
        # Micro-average: 将所有标签视为一个大的二分类问题
        precision = precision_score(y_true_flat, y_pred_flat, average='binary', zero_division=0)
        recall = recall_score(y_true_flat, y_pred_flat, average='binary', zero_division=0)
        
        # F1分数
        if precision + recall > 0:
            f1 = 2 * (precision * recall) / (precision + recall)
        else:
            f1 = 0.0
            
    except Exception:
        precision = 0.0
        recall = 0.0
        f1 = 0.0
    
    return {
        'accuracy': float(exact_match),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1)
    }


# compute_attribute_f1 已被 compute_attribute_classification_metrics 替代
# 该函数返回完整的分类指标字典，包括 accuracy, precision, recall, f1


def compute_relation_recall_at_k(pred_labels, pred_scores, pred_triplets, pred_obj_labels,
                                  gt_labels, gt_triplets, gt_obj_labels, k=50, num_relations=51):
    """
    计算关系Recall@K，遵循场景图评估协议
    
    该函数与场景图生成论文中的评估方法一致：
    - 基于 (subject_class, predicate, object_class) 三元组进行匹配
    - 按置信度分数对预测进行排序
    - 统计在前K个预测中召回了多少GT三元组
    
    参数:
        pred_labels: [B, R] 预测的关系类别标签
        pred_scores: [B, R] 预测的置信度分数
        pred_triplets: [B, R, 2] 预测的 (subject_idx, object_idx) 对
        pred_obj_labels: [B, N] 预测的对象类别标签
        gt_labels: [B, R] 真实的关系标签 (0 表示填充)
        gt_triplets: [B, R, 2] 真实的 (subject_idx, object_idx) 对  
        gt_obj_labels: [B, N] 真实的对象类别标签
        k: 考虑的前K个预测
        num_relations: 用于mRecall的关系类别总数
    
    返回:
        recall: batch中平均的Recall@K
        mrecall: 每个关系类别的平均Recall
        recall_hits: dict[relation_id -> count] 每个类别的命中数
        recall_counts: dict[relation_id -> count] 每个类别的GT实例数
    """
    batch_size = pred_labels.size(0)
    recalls = []
    
    # 跟踪每个类别的统计信息以计算mRecall
    recall_hits = {}
    recall_counts = {}
    
    for b in range(batch_size):
        # 获取真实关系 (排除标签为0的填充)
        gt_mask = gt_labels[b] > 0
        gt_rel_labels = gt_labels[b][gt_mask]
        gt_rel_triplets = gt_triplets[b][gt_mask]
        
        if len(gt_rel_labels) == 0:
            continue
        
        # 构建GT三元组: (subject_class, predicate, object_class)
        gt_full_triplets = []
        for rel_label, (subj_idx, obj_idx) in zip(gt_rel_labels, gt_rel_triplets):
            subj_idx, obj_idx = int(subj_idx), int(obj_idx)
            subj_class = int(gt_obj_labels[b][subj_idx])
            obj_class = int(gt_obj_labels[b][obj_idx])
            gt_full_triplets.append((subj_class, int(rel_label), obj_class))
        
        # 获取有效的预测 (排除标签为0的填充)
        pred_mask = pred_labels[b] > 0
        if pred_mask.sum() == 0:
            recalls.append(0.0)
            # 即使没有预测，也统计GT实例
            for rel_label in gt_rel_labels:
                rel_id = int(rel_label)
                recall_counts[rel_id] = recall_counts.get(rel_id, 0) + 1
            continue
        
        pred_rel_labels = pred_labels[b][pred_mask]
        pred_rel_scores = pred_scores[b][pred_mask]
        pred_rel_triplets = pred_triplets[b][pred_mask]
        
        # 按分数排序预测 (降序)
        sorted_indices = torch.argsort(pred_rel_scores, descending=True)
        pred_rel_labels = pred_rel_labels[sorted_indices]
        pred_rel_triplets = pred_rel_triplets[sorted_indices]
        
        # 取前K个预测
        k_actual = min(k, len(pred_rel_labels))
        pred_top_k_labels = pred_rel_labels[:k_actual]
        pred_top_k_triplets = pred_rel_triplets[:k_actual]
        
        # 构建预测三元组: (subject_class, predicate, object_class)
        pred_full_triplets = []
        for rel_label, (subj_idx, obj_idx) in zip(pred_top_k_labels, pred_top_k_triplets):
            subj_idx, obj_idx = int(subj_idx), int(obj_idx)
            subj_class = int(pred_obj_labels[b][subj_idx])
            obj_class = int(pred_obj_labels[b][obj_idx])
            pred_full_triplets.append((subj_class, int(rel_label), obj_class))
        
        # 将GT三元组与预测进行匹配
        matched_gt = set()
        for gt_idx, gt_triplet in enumerate(gt_full_triplets):
            for pred_triplet in pred_full_triplets:
                if gt_triplet == pred_triplet:
                    matched_gt.add(gt_idx)
                    break
        
        # 更新每个类别的统计信息
        for gt_idx, rel_label in enumerate(gt_rel_labels):
            rel_id = int(rel_label)
            recall_counts[rel_id] = recall_counts.get(rel_id, 0) + 1
            if gt_idx in matched_gt:
                recall_hits[rel_id] = recall_hits.get(rel_id, 0) + 1
        
        # 计算该样本的Recall
        recall = len(matched_gt) / len(gt_full_triplets)
        recalls.append(recall)
    
    # 计算整体的Recall@K
    overall_recall = np.mean(recalls) if recalls else 0.0
    
    # 计算mRecall (每个关系类别的平均Recall)
    per_class_recalls = []
    for rel_id in range(num_relations):
        if recall_counts.get(rel_id, 0) > 0:
            class_recall = recall_hits.get(rel_id, 0) / recall_counts[rel_id]
            per_class_recalls.append(class_recall)
    
    mrecall = np.mean(per_class_recalls) if per_class_recalls else 0.0
    
    return overall_recall, mrecall, recall_hits, recall_counts


def compute_graph_edit_distance(pred_objs, pred_rels, pred_triplets,
                                 gt_objs, gt_rels, gt_triplets):
    """
    计算预测场景图与真实场景图之间的图编辑距离 (GED)
    
    GED 衡量将预测图转换为真实图所需的最少编辑操作数（节点/边的插入、删除、替换）。
    
    该版本使用对象标签作为节点标识符，以正确比较图。
    
    参数:
        pred_objs: [B, N] 预测的对象标签
        pred_rels: [B, R] 预测的关系标签
        pred_triplets: [B, R, 2] 预测的 (subject_idx, object_idx) 对
        gt_objs: [B, N] 真实的对象标签
        gt_rels: [B, R] 真实的关系标签
        gt_triplets: [B, R, 2] 真实的 (subject_idx, object_idx) 对
    
    返回:
        ged: 归一化的图编辑距离 (0=完全相同, 1=完全不同)
    """
    batch_size = pred_objs.size(0)
    geds = []
    
    for b in range(batch_size):
        # 构建预测图，使用 (位置, 标签) 作为节点ID
        pred_graph = nx.DiGraph()
        pred_obj_mask = pred_objs[b] > 0
        pred_obj_indices = torch.where(pred_obj_mask)[0]
        
        # 创建映射: index -> label
        pred_idx_to_label = {}
        for idx in pred_obj_indices:
            label = int(pred_objs[b][idx])
            node_id = f"pred_{int(idx)}_{label}"  # 包含索引和标签
            pred_graph.add_node(node_id, label=label, idx=int(idx))
            pred_idx_to_label[int(idx)] = node_id
        
        # 添加边
        pred_rel_mask = pred_rels[b] > 0
        pred_rel_indices = torch.where(pred_rel_mask)[0]
        for idx in pred_rel_indices:
            subj_idx = int(pred_triplets[b][idx][0])
            obj_idx = int(pred_triplets[b][idx][1])
            rel_label = int(pred_rels[b][idx])
            
            if subj_idx in pred_idx_to_label and obj_idx in pred_idx_to_label:
                subj_node = pred_idx_to_label[subj_idx]
                obj_node = pred_idx_to_label[obj_idx]
                pred_graph.add_edge(subj_node, obj_node, label=rel_label)
        
        # 构建真实图
        gt_graph = nx.DiGraph()
        gt_obj_mask = gt_objs[b] > 0
        gt_obj_indices = torch.where(gt_obj_mask)[0]
        
        gt_idx_to_label = {}
        for idx in gt_obj_indices:
            label = int(gt_objs[b][idx])
            node_id = f"gt_{int(idx)}_{label}"
            gt_graph.add_node(node_id, label=label, idx=int(idx))
            gt_idx_to_label[int(idx)] = node_id
        
        # 添加边
        gt_rel_mask = gt_rels[b] > 0
        gt_rel_indices = torch.where(gt_rel_mask)[0]
        for idx in gt_rel_indices:
            subj_idx = int(gt_triplets[b][idx][0])
            obj_idx = int(gt_triplets[b][idx][1])
            rel_label = int(gt_rels[b][idx])
            
            if subj_idx in gt_idx_to_label and obj_idx in gt_idx_to_label:
                subj_node = gt_idx_to_label[subj_idx]
                obj_node = gt_idx_to_label[obj_idx]
                gt_graph.add_edge(subj_node, obj_node, label=rel_label)
        
        # 计算GED (按图大小归一化)
        try:
            # 使用基于标签的近似GED
            ged = approximate_graph_edit_distance_by_label(pred_graph, gt_graph)
            max_size = max(pred_graph.number_of_nodes() + pred_graph.number_of_edges(),
                          gt_graph.number_of_nodes() + gt_graph.number_of_edges(), 1)
            normalized_ged = ged / max_size
            geds.append(normalized_ged)
        except Exception as e:
            # 如果GED计算失败，使用1.0（最大距离）
            geds.append(1.0)
    
    return np.mean(geds) if geds else 1.0


def approximate_graph_edit_distance_by_label(g1, g2):
    """
    基于节点标签（而非ID）计算近似图编辑距离 (GED)
    
    该方法通过匹配具有相同对象标签的节点来正确比较图。
    
    参数:
        g1: NetworkX 图 1 (节点具有 'label' 属性)
        g2: NetworkX 图 2 (节点具有 'label' 属性)
    
    返回:
        ged: 近似编辑距离
    """
    # 获取两个图的节点标签
    labels1 = [g1.nodes[n]['label'] for n in g1.nodes()]
    labels2 = [g2.nodes[n]['label'] for n in g2.nodes()]
    
    # 统计标签频率
    from collections import Counter
    label_count1 = Counter(labels1)
    label_count2 = Counter(labels2)
    
    # 节点操作: 基于标签差异
    all_labels = set(label_count1.keys()) | set(label_count2.keys())
    node_ops = 0
    for label in all_labels:
        count1 = label_count1.get(label, 0)
        count2 = label_count2.get(label, 0)
        node_ops += abs(count1 - count2)  # 插入/删除操作
    
    # 边操作: 比较边类型而不考虑节点ID
    # 创建边元组: (subj_label, rel_label, obj_label)
    edges1 = set()
    for u, v in g1.edges():
        subj_label = g1.nodes[u]['label']
        obj_label = g1.nodes[v]['label']
        rel_label = g1.edges[u, v].get('label', -1)
        edges1.add((subj_label, rel_label, obj_label))
    
    edges2 = set()
    for u, v in g2.edges():
        subj_label = g2.nodes[u]['label']
        obj_label = g2.nodes[v]['label']
        rel_label = g2.edges[u, v].get('label', -1)
        edges2.add((subj_label, rel_label, obj_label))
    
    # 边插入/删除操作 (对称差集)
    edge_ops = len(edges1.symmetric_difference(edges2))
    
    return node_ops + edge_ops
