import os
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
import networkx as nx
from PIL import Image


def compute_diff(pred, target, obj_score_threshold=0.5, rel_score_threshold=0.5):
    """计算预测和GT之间的差异
    
    返回:
        diff_info: 包含差异信息的字典
            - gt_obj_classes: GT中的对象类别集合 {obj_class_id, ...}
            - pred_obj_classes: Pred中的对象类别集合 {obj_class_id, ...}
            - gt_relations: GT中的关系集合 {(subj_class, rel_id, obj_class), ...}
            - pred_relations: Pred中的关系集合 {(subj_class, rel_id, obj_class), ...}
            - missing_obj_classes: pred缺少的对象类别
            - extra_obj_classes: pred多余的对象类别
            - missing_relations: pred缺少的关系
            - extra_relations: pred多余的关系
    """
    from collections import Counter
    
    # 提取GT数据 (整数类型不受BFloat16影响)
    gt_obj_labels = target['obj_labels'][0].cpu().numpy()
    gt_rel_labels = target['rel_labels'][0].cpu().numpy()
    gt_rel_triplets = target['rel_triplets'][0].cpu().numpy()
    
    # 提取Pred数据 (scores需要先转float32)
    pred_obj_labels = pred['obj_labels'][0].cpu().numpy()
    pred_obj_scores = pred['obj_scores'][0].float().cpu().numpy()
    pred_rel_labels = pred['rel_labels'][0].cpu().numpy()
    pred_rel_scores = pred['rel_scores'][0].float().cpu().numpy()
    pred_rel_triplets = pred['rel_triplets'][0].cpu().numpy()
    
    # 构建GT对象类别集合
    gt_obj_counter = Counter()
    gt_idx_to_class = {}
    for idx, obj_id in enumerate(gt_obj_labels):
        if obj_id > 0:
            gt_obj_counter[obj_id] += 1
            gt_idx_to_class[idx] = obj_id
    
    # 构建Pred对象类别集合（过滤低置信度）
    pred_obj_counter = Counter()
    pred_idx_to_class = {}
    for idx, obj_id in enumerate(pred_obj_labels):
        if obj_id > 0 and pred_obj_scores[idx] >= obj_score_threshold:
            pred_obj_counter[obj_id] += 1
            pred_idx_to_class[idx] = obj_id
    
    # 计算对象差异
    gt_obj_set = set(gt_obj_counter.keys())
    pred_obj_set = set(pred_obj_counter.keys())
    missing_obj_classes = gt_obj_set - pred_obj_set  # GT有但pred没有
    extra_obj_classes = pred_obj_set - gt_obj_set    # pred有但GT没有
    
    # 构建GT关系集合 (subj_class, rel_id, obj_class)
    gt_relations = set()
    for j in range(len(gt_rel_triplets)):
        subj_idx, obj_idx = gt_rel_triplets[j]
        rel_id = gt_rel_labels[j]
        if subj_idx in gt_idx_to_class and obj_idx in gt_idx_to_class and rel_id > 0:
            subj_class = gt_idx_to_class[subj_idx]
            obj_class = gt_idx_to_class[obj_idx]
            gt_relations.add((int(subj_class), int(rel_id), int(obj_class)))
    
    # 构建Pred关系集合（过滤低置信度）
    pred_relations = set()
    for j in range(len(pred_rel_triplets)):
        subj_idx, obj_idx = pred_rel_triplets[j]
        rel_id = pred_rel_labels[j]
        if (subj_idx in pred_idx_to_class and obj_idx in pred_idx_to_class and 
            rel_id > 0 and pred_rel_scores[j] >= rel_score_threshold):
            subj_class = pred_idx_to_class[subj_idx]
            obj_class = pred_idx_to_class[obj_idx]
            pred_relations.add((int(subj_class), int(rel_id), int(obj_class)))
    
    # 计算关系差异
    missing_relations = gt_relations - pred_relations  # GT有但pred没有
    extra_relations = pred_relations - gt_relations    # pred有但GT没有
    
    return {
        'gt_obj_classes': gt_obj_set,
        'pred_obj_classes': pred_obj_set,
        'gt_relations': gt_relations,
        'pred_relations': pred_relations,
        'missing_obj_classes': missing_obj_classes,
        'extra_obj_classes': extra_obj_classes,
        'missing_relations': missing_relations,
        'extra_relations': extra_relations,
        'gt_idx_to_class': gt_idx_to_class,
        'pred_idx_to_class': pred_idx_to_class,
    }


def visualize_predictions(val_loader, all_predictions, all_targets, all_batches, args, epoch, writer, checkpoint_prefix, folder_name):
    """可视化随机验证样本的预测结果，并用颜色标注差异（只在主进程运行）
    
    颜色规则：
    - GT图中红色：pred缺少的（GT有但pred没有）
    - Pred图中红色：pred和gt不一样的
    - Pred图中蓝色：pred多余的（pred有但gt没有）
    - 绿色/默认色：正确匹配的
    """
    
    print("\n=== 生成可视化 ===")
    
    # 获取标签名称的词汇表
    vocab = val_loader.dataset.vocab
    obj_names = vocab['object_idx_to_name']
    attr_names = vocab['attribute_idx_to_name']
    rel_names = vocab['pred_idx_to_name']
    
    # 随机选择 5 个批次索引
    num_samples = min(5, len(all_predictions))
    batch_indices = random.sample(range(len(all_predictions)), num_samples)
    
    # 创建可视化目录 - 使用 runs/{folder_name}/ 目录和 checkpoint_prefix 命名
    # folder_name 包含 config_prefix + daytime (如 cv_lora_20260127-1959)
    vis_dir = os.path.join('runs', folder_name, checkpoint_prefix, f'epoch_{epoch}')
    os.makedirs(vis_dir, exist_ok=True)
    
    obj_score_threshold = 0.6
    rel_score_threshold = 0.6
    
    for i, batch_idx in enumerate(batch_indices):
        pred = all_predictions[batch_idx]
        target = all_targets[batch_idx]
        batch = all_batches[batch_idx]
        
        # 从批次中选择第一个样本 (sample_in_batch = 0)
        sample_in_batch = 0
        
        # 计算 pred 和 gt 之间的差异
        diff_info = compute_diff(pred, target, obj_score_threshold, rel_score_threshold)
        
        # 创建包含 3 个子图的图形: 原始数据, GT 图, 预测图
        fig = plt.figure(figsize=(24, 8))
        
        # 子图 1: 原始图像和文本
        ax1 = fig.add_subplot(1, 3, 1)
        ax1.axis('off')
        ax1.set_title('Input Data', fontsize=14, fontweight='bold')
        
        # 从批次中获取原始图像和文本
        try:
            # 尝试从原始文件路径获取图像
            img_displayed = False
            if 'img_path' in batch and batch['img_path'] is not None:
                try:
                    img_path = batch['img_path'][sample_in_batch] if isinstance(batch['img_path'], list) else batch['img_path']
                    img = Image.open(img_path).convert('RGB')
                    ax1.imshow(img)
                    img_displayed = True
                except:
                    pass
            
            # 如果没有图像路径，尝试使用张量数据
            if not img_displayed and 'img_data' in batch and batch['img_data'] is not None:
                img_data = batch['img_data'][sample_in_batch]  # 获取批次中的第一个样本
                if isinstance(img_data, torch.Tensor):
                    # 将张量转换为 numpy (BFloat16需要先转float32)
                    img_np = img_data.float().cpu().numpy()
                    
                    if img_np.shape[0] == 3:  # CHW 格式
                        img_np = np.transpose(img_np, (1, 2, 0))
                    
                    # 尝试不同的反归一化策略
                    # 常见的 ImageNet 归一化: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                    if img_np.min() < -0.5:  # 可能使用 ImageNet 统计数据归一化
                        mean = np.array([0.485, 0.456, 0.406])
                        std = np.array([0.229, 0.224, 0.225])
                        img_np = img_np * std + mean
                    elif img_np.min() < 0 and img_np.max() <= 1.5:  # 归一化到 [-1, 1]
                        img_np = (img_np + 1) / 2
                    elif img_np.max() > 1.0:  # 范围在 [0, 255]
                        img_np = img_np / 255.0
                    
                    ax1.imshow(np.clip(img_np, 0, 1))
            
            # 显示文本
            text_info = ""
            if 'text_data' in batch and batch['text_data'] is not None:
                text_data = batch['text_data']
                if isinstance(text_data, list) and len(text_data) > sample_in_batch:
                    text_info = "Text: " + str(text_data[sample_in_batch])[:200]  # 如果太长则截断
                else:
                    text_info = "Text: " + str(text_data)[:200]
            
            if text_info:
                ax1.text(0.5, -0.05, text_info, ha='center', va='top', 
                        transform=ax1.transAxes, fontsize=9, wrap=True,
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        except Exception as e:
            print(f"可视化错误: {e}")
            import traceback
            traceback.print_exc()
            ax1.text(0.5, 0.5, f'输入数据不可用\\n{str(e)[:100]}', 
                    ha='center', va='center', transform=ax1.transAxes, fontsize=12)
        
        # Subplot 2: Ground Truth Graph - 红色标记 pred 缺少的
        ax2 = fig.add_subplot(1, 3, 2)
        ax2.set_title('Ground Truth (Red=Missing in Pred)', fontsize=14, fontweight='bold')
        draw_scene_graph_with_diff(ax2, target, obj_names, attr_names, rel_names, 
                                   is_gt=True, diff_info=diff_info)
        
        # Subplot 3: Prediction Graph - 红色标记错误的，蓝色标记多余的
        ax3 = fig.add_subplot(1, 3, 3)
        ax3.set_title('Prediction (Red=Wrong, Blue=Extra)', fontsize=14, fontweight='bold')
        draw_scene_graph_with_diff(ax3, pred, obj_names, attr_names, rel_names, 
                                   is_gt=False, diff_info=diff_info,
                                   rel_score_threshold=rel_score_threshold, 
                                   obj_score_threshold=obj_score_threshold)
        
        plt.tight_layout()
        
        # 保存图像
        save_path = os.path.join(vis_dir, f'sample_{i+1}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        # 记录到 tensorboard
        img = Image.open(save_path)
        img_array = np.array(img)
        writer.add_image(f'Visualizations/Sample_{i+1}', img_array, epoch, dataformats='HWC')
    
    print(f"Visualizations saved to {vis_dir}")


def draw_scene_graph_with_diff(ax, data, obj_names, attr_names, rel_names, is_gt=True, 
                                diff_info=None, rel_score_threshold=0.1, obj_score_threshold=0.5):
    """使用 networkx 绘制场景图，并用颜色标注差异
    
    颜色规则：
    - GT图：红色=pred缺少的，绿色=匹配的
    - Pred图：红色=错误的（GT中不存在该类别），蓝色=多余的，绿色=正确匹配的
    
    参数:
        ax: matplotlib axes
        data: 包含预测/GT数据的字典
        obj_names: 对象类别名称
        attr_names: 属性名称
        rel_names: 关系名称
        is_gt: 是否是Ground Truth
        diff_info: 差异信息字典
        rel_score_threshold: 关系分数阈值
        obj_score_threshold: 对象分数阈值
    """
    G = nx.DiGraph()
    
    # 提取对象和关系
    if is_gt:
        obj_labels = data['obj_labels'][0].cpu().numpy()  # [N]
        attr_labels = data['attr_labels'][0].cpu().numpy()  # [N, A]
        rel_labels = data['rel_labels'][0].cpu().numpy()  # [M]
        rel_triplets = data['rel_triplets'][0].cpu().numpy()  # [M, 2]
        rel_scores = None
        obj_scores = None
    else:
        obj_labels = data['obj_labels'][0].cpu().numpy()  # [N]
        obj_scores = data['obj_scores'][0].float().cpu().numpy()  # [N]
        attr_probs = data['attr_probs'][0].float().cpu().numpy()  # [N, A]
        rel_labels = data['rel_labels'][0].cpu().numpy()  # [M]
        rel_scores = data['rel_scores'][0].float().cpu().numpy()  # [M]
        rel_triplets = data['rel_triplets'][0].cpu().numpy()  # [M, 2]
    
    # 节点颜色映射
    node_colors = {}
    edge_colors = {}
    idx_to_class = {}
    
    # 添加对象节点 (过滤掉 "No Object" 类别 0)
    valid_nodes = set()  # 记录有效节点索引
    
    for i, obj_id in enumerate(obj_labels):
        if obj_id > 0 and obj_id < len(obj_names):  # 跳过 "No Object" 并检查边界
            # 对于预测，过滤低置信度的对象
            if not is_gt and obj_scores is not None and obj_scores[i] < obj_score_threshold:
                continue
            
            valid_nodes.add(i)
            idx_to_class[i] = obj_id
            obj_name = obj_names[obj_id] if isinstance(obj_names, list) else obj_names.get(obj_id, f'obj_{obj_id}')
            
            # 获取该对象的属性
            if is_gt:
                attrs = [attr_names[a] if isinstance(attr_names, list) else attr_names.get(a, f'attr_{a}')
                        for a in range(len(attr_labels[i])) if attr_labels[i][a] > 0 and a < len(attr_names)]
            else:
                # 获取概率最高的前 k 个属性
                attr_indices = np.argsort(attr_probs[i])[-3:][::-1]  # Top 3
                attrs = [attr_names[a] if isinstance(attr_names, list) else attr_names.get(a, f'attr_{a}')
                        for a in attr_indices if attr_probs[i][a] > 0.3 and a < len(attr_names)]
            
            # 创建节点标签
            node_label = obj_name
            if attrs:
                node_label += '\n(' + ', '.join(attrs[:2]) + ')'  # 最多 2 个属性
            
            if not is_gt:
                node_label += f'\n{obj_scores[i]:.2f}'
            
            G.add_node(i, label=node_label, obj_id=obj_id)
            
            # 确定节点颜色
            if diff_info is not None:
                if is_gt:
                    # GT图：红色=pred缺少的类别
                    if obj_id in diff_info['missing_obj_classes']:
                        node_colors[i] = 'lightcoral'  # 红色
                    else:
                        node_colors[i] = 'lightgreen'  # 绿色（匹配）
                else:
                    # Pred图：
                    if obj_id in diff_info['extra_obj_classes']:
                        node_colors[i] = 'lightskyblue'  # 蓝色（多余）
                    elif obj_id not in diff_info['gt_obj_classes']:
                        node_colors[i] = 'lightcoral'  # 红色（错误/不存在于GT）
                    else:
                        node_colors[i] = 'lightgreen'  # 绿色（正确）
            else:
                node_colors[i] = 'lightblue'
    
    # 添加关系边 - 每对节点只保留概率最高的一条边
    edge_labels = {}
    best_edges = {}  # (subj_idx, obj_idx) -> (rel_id, rel_score, rel_name)
    
    for j in range(len(rel_triplets)):
        subj_idx, obj_idx = rel_triplets[j]
        rel_id = rel_labels[j]
        
        # 跳过如果节点不存在
        if subj_idx not in valid_nodes or obj_idx not in valid_nodes:
            continue
        
        # 跳过如果关系无效（背景关系）
        if rel_id <= 0 or rel_id >= len(rel_names):
            continue
        
        score = rel_scores[j] if rel_scores is not None else 1.0
        
        # 对于预测，过滤低分数的关系
        if not is_gt and score < rel_score_threshold:
            continue
        
        rel_name = rel_names[rel_id] if isinstance(rel_names, list) else rel_names.get(rel_id, f'rel_{rel_id}')
        
        edge_key = (int(subj_idx), int(obj_idx))
        
        # 只保留分数最高的关系
        if edge_key not in best_edges or score > best_edges[edge_key][1]:
            best_edges[edge_key] = (rel_id, score, rel_name)
    
    # 添加最佳边到图中并确定边颜色
    for (subj_idx, obj_idx), (rel_id, score, rel_name) in best_edges.items():
        if not is_gt:
            rel_name += f' ({score:.2f})'
        
        G.add_edge(subj_idx, obj_idx)
        edge_labels[(subj_idx, obj_idx)] = rel_name
        
        # 确定边颜色
        if diff_info is not None:
            subj_class = idx_to_class.get(subj_idx, 0)
            obj_class = idx_to_class.get(obj_idx, 0)
            rel_tuple = (int(subj_class), int(rel_id), int(obj_class))
            
            if is_gt:
                # GT图：红色=pred缺少的关系
                if rel_tuple in diff_info['missing_relations']:
                    edge_colors[(subj_idx, obj_idx)] = 'red'
                else:
                    edge_colors[(subj_idx, obj_idx)] = 'green'
            else:
                # Pred图：
                if rel_tuple in diff_info['extra_relations']:
                    edge_colors[(subj_idx, obj_idx)] = 'blue'  # 多余
                elif rel_tuple not in diff_info['gt_relations']:
                    edge_colors[(subj_idx, obj_idx)] = 'red'  # 错误
                else:
                    edge_colors[(subj_idx, obj_idx)] = 'green'  # 正确
        else:
            edge_colors[(subj_idx, obj_idx)] = 'gray'
    
    # 绘制图 graph
    if len(G.nodes()) == 0:
        ax.text(0.5, 0.5, 'No objects detected', ha='center', va='center',
                transform=ax.transAxes, fontsize=12)
        ax.axis('off')
        return
    
    # 使用 spring 布局以获得更好的可视化效果
    pos = nx.spring_layout(G, k=2, iterations=50)
    
    # 绘制节点（按颜色分组）
    node_labels = {n: G.nodes[n]['label'] for n in G.nodes()}
    node_color_list = [node_colors.get(n, 'lightblue') for n in G.nodes()]
    nx.draw_networkx_nodes(G, pos, node_color=node_color_list, 
                          node_size=3000, alpha=0.9, ax=ax)
    nx.draw_networkx_labels(G, pos, node_labels, font_size=8, ax=ax)
    
    # 绘制边（按颜色分组）
    for edge in G.edges():
        color = edge_colors.get(edge, 'gray')
        nx.draw_networkx_edges(G, pos, edgelist=[edge], edge_color=color,
                              arrows=True, arrowsize=20, 
                              arrowstyle='->', ax=ax, connectionstyle='arc3,rad=0.1',
                              width=2 if color != 'gray' else 1)
    
    # 绘制边标签
    nx.draw_networkx_edge_labels(G, pos, edge_labels, font_size=7, ax=ax)
    
    ax.axis('off')

