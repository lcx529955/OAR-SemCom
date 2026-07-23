"""
Evaluation Script for Scene Graph Generation Model
根据 train.py 中的 validate 函数重写
"""

import argparse
import os
import sys
import json
import gc
import torch
import numpy as np
import random
import matplotlib
matplotlib.use('Agg')  # 无交互式后端
import matplotlib.pyplot as plt
import networkx as nx
from PIL import Image
from tqdm import tqdm

# Set GPU device (如果未设置则使用 GPU 7)
if 'CUDA_VISIBLE_DEVICES' not in os.environ:
    os.environ['CUDA_VISIBLE_DEVICES'] = '7'

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from torch.utils.data import DataLoader
from data.vg_mm import build_vg_dsets, vg_collate_fn
from model.main_model import MultimodalSemanticComm
from model.lora import inject_lora, freeze_original_weights
from utils.losses import MultiTaskLoss
from utils.metrics import compute_metrics
from utils.visualize import compute_diff  # 导入差异计算函数


def get_args():
    parser = argparse.ArgumentParser()
    
    # Model and checkpoint
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    
    # Default dataset path
    default_dataset_path = './dataset/vg/'
    
    # Dataset options
    parser.add_argument('--dataset', default='vg', type=str,
                        help='Dataset to use (default: vg)')
    parser.add_argument('--dataset_path', default=default_dataset_path, type=str,
                        help='Path to the dataset directory')
    
    # Path options - Image
    parser.add_argument('--vocab_json', default=os.path.join(default_dataset_path, 'vocab_mm.json'), type=str,
                        help='Path to vocab json file')
    parser.add_argument('--train_h5', default=os.path.join(default_dataset_path, 'train.h5'), type=str,
                        help='Path to train image h5 file')
    parser.add_argument('--val_h5', default=os.path.join(default_dataset_path, 'val.h5'), type=str,
                        help='Path to validation image h5 file')
    parser.add_argument('--vg_image_dir', default=os.path.join(default_dataset_path, 'images/'), type=str,
                        help='Directory containing VG images')
    
    # Path options - Text
    parser.add_argument('--train_text_h5', default=os.path.join(default_dataset_path, 'train_text.h5'), type=str,
                        help='Path to train text h5 file')
    parser.add_argument('--val_text_h5', default=os.path.join(default_dataset_path, 'val_text.h5'), type=str,
                        help='Path to validation text h5 file')
    
    # Path options - Audio
    parser.add_argument('--train_audio_h5', default=os.path.join(default_dataset_path, 'train_audio.h5'), type=str,
                        help='Path to train audio h5 file')
    parser.add_argument('--val_audio_h5', default=os.path.join(default_dataset_path, 'val_audio.h5'), type=str,
                        help='Path to validation audio h5 file')
    parser.add_argument('--audio_dir', default=os.path.join(default_dataset_path, 'audios/'), type=str,
                        help='Directory containing audio files')
    
    # Path options - Multimodal unified GT
    default_expand_path = os.path.join(os.path.dirname(__file__), '../dataset/annotations')
    parser.add_argument('--train_mm_jsonl', default=os.path.join(default_expand_path, 'vg_multimodal_train.jsonl'), type=str,
                        help='Path to train multimodal relations jsonl file')
    parser.add_argument('--val_mm_jsonl', default=os.path.join(default_expand_path, 'vg_multimodal_val.jsonl'), type=str,
                        help='Path to validation multimodal relations jsonl file')
    
    # Audio processing options
    parser.add_argument('--audio_sample_rate', default=16000, type=int,
                        help='Target sample rate for audio')
    parser.add_argument('--max_audio_length', default=10.0, type=float,
                        help='Maximum audio length in seconds')
    
    # Image options
    parser.add_argument('--image_size', default=(640, 640), type=tuple,
                        help='Image size (height, width) for resizing images')
    
    # DataLoader options
    parser.add_argument('--batch_size', default=16, type=int,
                        help='Batch size for evaluation')
    parser.add_argument('--loader_num_workers', default=8, type=int,
                        help='Number of workers for data loading')
    parser.add_argument('--shuffle_val', default=False, type=bool,
                        help='Whether to shuffle validation data')
    
    # Dataset options
    parser.add_argument('--num_train_samples', default=None, type=int,
                        help='Number of training samples (None for all)')
    
    # Mode options
    parser.add_argument('--simple_mode', default=False, action='store_true',
                        help='Simple mode: only load raw data and unified GT')
    
    # Evaluation settings
    parser.add_argument('--mode', type=str, default='cv', choices=['cv', 'comm'],
                        help='Evaluation mode: cv (baseline) or comm (with channel)')
    parser.add_argument('--snr_db', default=20.0, type=float,
                        help='SNR in dB for comm mode evaluation')
    parser.add_argument('--snr_list', nargs='+', type=float,
                        default=[0, 5, 6, 7, 10, 15],
                        help='List of SNR values to evaluate (for comm mode)')
    parser.add_argument('--bandwidth_list', nargs='+', type=str,
                        default=['low', 'mid', 'high'],
                        help='List of bandwidth modes to evaluate (for comm mode)')
    parser.add_argument('--channel_type', default='awgn',
                        choices=['awgn', 'rayleigh', 'rician'],
                        help='Channel type for comm mode (E1 fading experiment)')
    parser.add_argument('--rician_k', default=2.0, type=float,
                        help='Rician K factor (only used when channel_type=rician)')
    parser.add_argument('--fading_block_len', default=0, type=int,
                        help='Fading block length in symbols (0=block fading, 1=fast fading)')
    parser.add_argument('--priority_order', default='ORA', choices=['ORA', 'OAR'],
                        help='E3 priority ablation: ORA(mid=obj+rel) / OAR(mid=obj+attr)')
    
    # Model options (新架构：D=256, N=30, D_compress=32)
    parser.add_argument('--n_facts', default=30, type=int,
                        help='Number of fact features (N)')
    parser.add_argument('--d_model', default=256, type=int,
                        help='Feature dimension (D)')
    parser.add_argument('--d_compress', default=32, type=int,
                        help='Compression dimension (D_compress)')
    parser.add_argument('--num_classes', default=151, type=int,
                        help='Number of object classes (including no-object)')
    parser.add_argument('--num_attributes', default=26, type=int,
                        help='Number of attributes')
    parser.add_argument('--num_relations', default=51, type=int,
                        help='Number of relation types')
    
    # Encoder options
    parser.add_argument('--img_backbone', default='resnet50', type=str,
                        help='Image backbone (resnet50, swin_t)')
    parser.add_argument('--text_model', default='prajjwal1/bert-tiny', type=str,
                        help='Text encoder model')
    parser.add_argument('--freeze_img_backbone', default=False, action='store_true',
                        help='Freeze image backbone')
    parser.add_argument('--freeze_bert_layers', default=0, type=int,
                        help='Number of BERT layers to freeze')
    
    # Fusion options
    parser.add_argument('--num_decoder_layers', default=6, type=int,
                        help='Number of transformer decoder layers')
    parser.add_argument('--nhead', default=8, type=int,
                        help='Number of attention heads')
    parser.add_argument('--dim_feedforward', default=1024, type=int,
                        help='Feedforward dimension in transformer')
    
    # Head options
    parser.add_argument('--use_connectivity_pruning', default=False, type=bool,
                        help='Use connectivity pruning in relation head')
    parser.add_argument('--top_k_pairs', default=100, type=int,
                        help='Top-k pairs for relation prediction')
    parser.add_argument('--max_relation_pairs', default=200, type=int,
                        help='Maximum number of relation pairs')
    
    # Loss weights
    parser.add_argument('--lambda_cls', default=1.0, type=float,
                        help='Weight for object classification loss')
    parser.add_argument('--lambda_attr', default=30.0, type=float,
                        help='Weight for attribute loss')
    parser.add_argument('--lambda_rel', default=1.0, type=float,
                        help='Weight for relation loss')
    
    # LoRA options (for loading LoRA checkpoints)
    parser.add_argument('--use_lora', default=False, action='store_true',
                        help='Enable LoRA (will be auto-detected from checkpoint)')
    parser.add_argument('--lora_rank', default=8, type=int,
                        help='LoRA rank')
    parser.add_argument('--lora_alpha', default=16, type=float,
                        help='LoRA alpha scaling factor')
    parser.add_argument('--lora_dropout', default=0.1, type=float,
                        help='LoRA dropout rate')
    parser.add_argument('--lora_target_modules', default=None, type=str, nargs='+',
                        help='LoRA target modules')
    
    # Output settings
    parser.add_argument('--output_dir', type=str, default='./eval_results',
                        help='Directory to save results')
    
    # Max batches for quick evaluation
    parser.add_argument('--max_batches', default=None, type=int,
                        help='Maximum number of batches to evaluate (None for all)')
    
    # Visualization options
    parser.add_argument('--num_vis_samples', default=20, type=int,
                        help='Number of samples to visualize (default: 20)')
    parser.add_argument('--vis_obj_threshold', default=0.5, type=float,
                        help='可视化时对象置信度阈值 (default: 0.5)')
    parser.add_argument('--vis_rel_thresholds', default=[0.5], type=float, nargs='+',
                        help='可视化时关系置信度阈值, 可给多个, 每个渲染一份到 _t<thr> 子目录 (default: 0.5)')

    # ===== 多模态消融实验选项 =====
    parser.add_argument('--ablation', default=False, action='store_true',
                        help='运行多模态消融实验（测试时消融）')
    parser.add_argument('--ablation_modes', default=None, type=str, nargs='+',
                        choices=['full', 'img_text', 'img_audio', 'text_audio', 
                                 'img_only', 'text_only', 'audio_only'],
                        help='指定消融模式列表（默认运行全部7种）')
    
    # 混合精度选项
    parser.add_argument('--use_amp', default=False, action='store_true',
                        help='启用混合精度推理 (AMP)，加速评估')
    parser.add_argument('--amp_dtype', default='bfloat16', type=str,
                        choices=['float16', 'bfloat16'],
                        help='混合精度数据类型: float16 (FP16) 或 bfloat16 (BF16，推荐)')
    
    return parser.parse_args()


# ===== 模态消融实验辅助函数 =====
ABLATION_PRESETS = {
    'full': {'image': True, 'text': True, 'audio': True},
    'img_text': {'image': True, 'text': True, 'audio': False},
    'img_audio': {'image': True, 'text': False, 'audio': True},
    'text_audio': {'image': False, 'text': True, 'audio': True},
    'img_only': {'image': True, 'text': False, 'audio': False},
    'text_only': {'image': False, 'text': True, 'audio': False},
    'audio_only': {'image': False, 'text': False, 'audio': True},
}

def get_modality_mask(ablation_mode):
    """
    根据消融模式获取模态掩码
    
    参数:
        ablation_mode: str, 消融模式
        
    返回:
        modality_mask: dict, 模态掩码 {'image': bool, 'text': bool, 'audio': bool}
    """
    return ABLATION_PRESETS.get(ablation_mode, ABLATION_PRESETS['full'])


def get_ablation_mode_description(ablation_mode):
    """获取消融模式的可读描述"""
    descriptions = {
        'full': '全模态 (Image+Text+Audio)',
        'img_text': 'Image+Text (无Audio)',
        'img_audio': 'Image+Audio (无Text)',
        'text_audio': 'Text+Audio (无Image)',
        'img_only': '仅Image',
        'text_only': '仅Text',
        'audio_only': '仅Audio',
    }
    return descriptions.get(ablation_mode, ablation_mode)


def visualize_eval_results(val_loader, all_predictions, all_targets, all_batches,
                           output_dir, config_name, num_samples=20,
                           sample_indices=None,
                           obj_score_threshold=0.5, rel_score_threshold=0.5):
    """
    为评估结果生成可视化
    
    Args:
        val_loader: 验证数据加载器
        all_predictions: 所有预测结果列表
        all_targets: 所有目标列表  
        all_batches: 所有批次数据列表
        output_dir: 输出目录
        config_name: 配置名称（如 'low_snr_10' 或 'cv'）
        num_samples: 可视化样本数量
        sample_indices: 指定要可视化的批次索引列表（保证多种配置可视化相同样本）
    """
    print(f"\n=== 生成可视化 ({config_name}) ===")
    
    # 创建可视化目录
    vis_dir = os.path.join(output_dir, 'visualizations', config_name)
    os.makedirs(vis_dir, exist_ok=True)
    
    # 获取词汇表
    vocab = val_loader.dataset.vocab
    obj_names = vocab['object_idx_to_name']
    rel_names = vocab['pred_idx_to_name']
    
    # 辅助函数：安全获取名称（处理列表和字典）
    def get_name_safe(names, idx, prefix):
        if isinstance(names, dict):
            return names.get(int(idx), f'{prefix}_{idx}')
        elif isinstance(names, list):
            try:
                return names[int(idx)] if int(idx) < len(names) else f'{prefix}_{idx}'
            except:
                return f'{prefix}_{idx}'
        else:
            return f'{prefix}_{idx}'
    
    # 使用外部传入的索引（保证不同配置可视化相同样本），否则随机选择
    if sample_indices is not None:
        batch_indices = [idx for idx in sample_indices if idx < len(all_predictions)]
    else:
        num_samples = min(num_samples, len(all_predictions))
        batch_indices = random.sample(range(len(all_predictions)), num_samples) if num_samples > 0 else []
    
    if len(batch_indices) == 0:
        print("  没有样本可供可视化")
        return
    
    num_samples = len(batch_indices)
    print(f"  渲染阈值: obj>={obj_score_threshold}, rel>={rel_score_threshold}")

    for i, batch_idx in enumerate(batch_indices):
        pred = all_predictions[batch_idx]
        target = all_targets[batch_idx]
        batch = all_batches[batch_idx]
        
        # 从批次中选择第一个样本
        sample_in_batch = 0
        
        # 计算pred和GT之间的差异
        diff_info = compute_diff(pred, target, obj_score_threshold, rel_score_threshold)
        
        # 创建图形
        fig, axes = plt.subplots(1, 3, figsize=(24, 8))
        
        # 子图1: 输入数据
        ax1 = axes[0]
        ax1.axis('off')

        try:
            # 按需从磁盘加载图像（不再依赖缓存的 img_data 张量）
            img_path = None
            if 'img_paths' in batch:
                paths = batch['img_paths']
                if isinstance(paths, list) and sample_in_batch < len(paths):
                    img_path = paths[sample_in_batch]
            if img_path and os.path.exists(img_path):
                with Image.open(img_path) as pil_img:
                    # 统一输入图尺寸(便于拼成整齐网格); 不再叠加标题/说明文字
                    img_np = np.array(pil_img.convert('RGB').resize((640, 480))) / 255.0
                ax1.imshow(img_np, aspect='auto')
            else:
                ax1.text(0.5, 0.5, 'Image not available', ha='center', va='center',
                         transform=ax1.transAxes, fontsize=11)
        except Exception as e:
            print(f"  可视化输入数据错误: {e}")
        
        # 子图2: GT场景图
        ax2 = axes[1]

        try:
            gt_obj_labels = target['obj_labels'][sample_in_batch].cpu().numpy()
            gt_rel_labels = target['rel_labels'][sample_in_batch].cpu().numpy()
            gt_rel_triplets = target['rel_triplets'][sample_in_batch].cpu().numpy()
            
            G_gt = nx.DiGraph()
            node_colors_gt = {}
            edge_colors_gt = {}
            
            # 添加GT节点（带颜色标注）
            for idx, obj_id in enumerate(gt_obj_labels):
                if obj_id > 0:
                    obj_name = get_name_safe(obj_names, obj_id, 'obj')
                    G_gt.add_node(idx, label=obj_name)
                    # 标注颜色：红色=pred缺少的，绿色=匹配的
                    if obj_id in diff_info['missing_obj_classes']:
                        node_colors_gt[idx] = 'lightcoral'  # 红色
                    else:
                        node_colors_gt[idx] = 'lightgreen'  # 绿色
            
            # 添加GT边（带颜色标注）
            for rel_idx in range(len(gt_rel_labels)):
                if gt_rel_labels[rel_idx] > 0:
                    subj, obj = gt_rel_triplets[rel_idx]
                    rel_name = get_name_safe(rel_names, gt_rel_labels[rel_idx], 'rel')
                    if subj in G_gt.nodes() and obj in G_gt.nodes():
                        G_gt.add_edge(int(subj), int(obj), label=rel_name)
                        # 标注颜色：红色=pred缺少的关系
                        subj_class = gt_obj_labels[subj]
                        obj_class = gt_obj_labels[obj]
                        rel_tuple = (int(subj_class), int(gt_rel_labels[rel_idx]), int(obj_class))
                        if rel_tuple in diff_info['missing_relations']:
                            edge_colors_gt[(int(subj), int(obj))] = 'red'
                        else:
                            edge_colors_gt[(int(subj), int(obj))] = 'green'
            
            if len(G_gt.nodes()) > 0:
                pos = nx.spring_layout(G_gt, k=2, iterations=50)
                # 绘制节点
                node_color_list = [node_colors_gt.get(n, 'lightblue') for n in G_gt.nodes()]
                nx.draw_networkx_nodes(G_gt, pos, node_color=node_color_list,
                                     node_size=10800, alpha=0.9, ax=ax2)
                nx.draw_networkx_labels(G_gt, pos, 
                                      labels={n: G_gt.nodes[n]['label'] for n in G_gt.nodes()},
                                      font_size=28, ax=ax2)
                # 绘制边（按颜色）
                for edge in G_gt.edges():
                    color = edge_colors_gt.get(edge, 'gray')
                    nx.draw_networkx_edges(G_gt, pos, edgelist=[edge], 
                                         edge_color=color, arrows=True, arrowsize=15,
                                         arrowstyle='->', ax=ax2, width=2)
                edge_labels = nx.get_edge_attributes(G_gt, 'label')
                nx.draw_networkx_edge_labels(G_gt, pos, edge_labels=edge_labels, ax=ax2, font_size=22)
            else:
                ax2.text(0.5, 0.5, 'No GT objects', ha='center', va='center', transform=ax2.transAxes)
        except Exception as e:
            print(f"  可视化GT错误: {e}")
            ax2.text(0.5, 0.5, f'Error: {e}', ha='center', va='center', transform=ax2.transAxes)
        ax2.axis('off')
        
        # 子图3: 预测场景图
        ax3 = axes[2]

        try:
            pred_obj_labels = pred['obj_labels'][sample_in_batch].cpu().numpy()
            pred_obj_scores = pred['obj_scores'][sample_in_batch].float().cpu().numpy()
            pred_rel_labels = pred['rel_labels'][sample_in_batch].cpu().numpy()
            pred_rel_scores = pred['rel_scores'][sample_in_batch].float().cpu().numpy()
            pred_rel_triplets = pred['rel_triplets'][sample_in_batch].cpu().numpy()
            
            G_pred = nx.DiGraph()
            node_colors_pred = {}
            edge_colors_pred = {}
            pred_idx_to_class = {}
            
            # 添加预测节点（过滤低置信度，带颜色标注）
            for idx, (obj_id, score) in enumerate(zip(pred_obj_labels, pred_obj_scores)):
                if obj_id > 0 and score >= obj_score_threshold:
                    obj_name = get_name_safe(obj_names, obj_id, 'obj')
                    G_pred.add_node(idx, label=f"{obj_name}\n({score:.2f})")
                    pred_idx_to_class[idx] = obj_id
                    # 标注颜色
                    if obj_id in diff_info['extra_obj_classes']:
                        node_colors_pred[idx] = 'lightskyblue'  # 蓝色（多余）
                    elif obj_id not in diff_info['gt_obj_classes']:
                        node_colors_pred[idx] = 'lightcoral'  # 红色（错误）
                    else:
                        node_colors_pred[idx] = 'lightgreen'  # 绿色（正确）
            
            # 添加预测边（带颜色标注）
            for rel_idx in range(len(pred_rel_labels)):
                if pred_rel_labels[rel_idx] > 0 and pred_rel_scores[rel_idx] >= rel_score_threshold:
                    subj, obj = pred_rel_triplets[rel_idx]
                    rel_name = get_name_safe(rel_names, pred_rel_labels[rel_idx], 'rel')
                    if int(subj) in G_pred.nodes() and int(obj) in G_pred.nodes():
                        G_pred.add_edge(int(subj), int(obj), label=f"{rel_name}\n({pred_rel_scores[rel_idx]:.2f})")
                        # 标注颜色
                        subj_class = pred_idx_to_class.get(int(subj), 0)
                        obj_class = pred_idx_to_class.get(int(obj), 0)
                        rel_tuple = (int(subj_class), int(pred_rel_labels[rel_idx]), int(obj_class))
                        if rel_tuple in diff_info['extra_relations']:
                            edge_colors_pred[(int(subj), int(obj))] = 'blue'  # 多余
                        elif rel_tuple not in diff_info['gt_relations']:
                            edge_colors_pred[(int(subj), int(obj))] = 'red'  # 错误
                        else:
                            edge_colors_pred[(int(subj), int(obj))] = 'green'  # 正确
            
            if len(G_pred.nodes()) > 0:
                pos = nx.spring_layout(G_pred, k=2, iterations=50)
                # 绘制节点
                node_color_list = [node_colors_pred.get(n, 'lightblue') for n in G_pred.nodes()]
                nx.draw_networkx_nodes(G_pred, pos, node_color=node_color_list,
                                     node_size=10800, alpha=0.9, ax=ax3)
                nx.draw_networkx_labels(G_pred, pos,
                                      labels={n: G_pred.nodes[n]['label'] for n in G_pred.nodes()},
                                      font_size=28, ax=ax3)
                # 绘制边（按颜色）
                for edge in G_pred.edges():
                    color = edge_colors_pred.get(edge, 'gray')
                    nx.draw_networkx_edges(G_pred, pos, edgelist=[edge],
                                         edge_color=color, arrows=True, arrowsize=15,
                                         arrowstyle='->', ax=ax3, width=2)
                edge_labels = nx.get_edge_attributes(G_pred, 'label')
                nx.draw_networkx_edge_labels(G_pred, pos, edge_labels=edge_labels, ax=ax3, font_size=22)
            else:
                ax3.text(0.5, 0.5, 'No predictions', ha='center', va='center', transform=ax3.transAxes)
        except Exception as e:
            print(f"  可视化预测错误: {e}")
            ax3.text(0.5, 0.5, f'Error: {e}', ha='center', va='center', transform=ax3.transAxes)
        ax3.axis('off')
        
        plt.tight_layout()
        save_path = os.path.join(vis_dir, f'sample_{i+1}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  保存: {save_path}")
    
    print(f"  可视化完成，共 {num_samples} 个样本保存到 {vis_dir}")


def evaluate_at_snr(model, dataloader, criterion, args, snr_db=None, bandwidth_mode='high',
                    modality_mask=None):
    """
    Evaluate model at specific SNR and bandwidth mode (与 train.py 中的 validate 函数对齐)
    
    Args:
        model: the model to evaluate
        dataloader: validation data loader
        criterion: loss function
        args: arguments
        snr_db: SNR in dB (None for CV mode)
        bandwidth_mode: 'low', 'mid', or 'high' (for comm mode)
        modality_mask: dict or None, 模态掩码用于测试时消融
            例如: {'image': True, 'text': True, 'audio': False} 表示禁用音频
            默认 None 表示使用全部模态
    
    Returns:
        results: dict with losses and metrics
    """
    model.eval()
    device = next(model.parameters()).device
    
    total_loss = 0
    total_cls_loss = 0
    total_attr_loss = 0
    total_rel_loss = 0
    
    # Collect all predictions and targets
    all_predictions = []
    all_targets = []
    all_batches = []  # 存储原始批次数据以便可视化
    
    mode = 'cv' if snr_db is None else args.mode
    desc = f"Evaluating (mode={mode}"
    if snr_db is not None:
        desc += f", SNR={snr_db}dB, BW={bandwidth_mode}"
    if modality_mask is not None:
        enabled = [k for k, v in modality_mask.items() if v]
        desc += f", modalities={'+'.join(enabled)}"
    desc += ")"
    
    pbar = tqdm(dataloader, desc=desc)
    
    # 用于按需加载图像的辅助变量（shuffle_val=False 时可靠）
    _dataset = dataloader.dataset
    _sample_offset = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(pbar):
            # 限制批次数量（用于快速评估）
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break
            
            # 准备具有正确键名的批次字典
            model_batch = {}
            
            if 'img_data' in batch and batch['img_data'] is not None:
                model_batch['imgs'] = batch['img_data'].to(device)
            
            if 'audio_data' in batch and batch['audio_data'] is not None:
                model_batch['audios'] = batch['audio_data'].to(device)
            
            # 文本数据 - 直接使用字符串列表
            if 'text_data' in batch and batch['text_data'] is not None:
                model_batch['texts'] = batch['text_data']
            
            # 获取批次大小
            batch_size = model_batch.get('imgs').size(0) if 'imgs' in model_batch else len(model_batch.get('texts', [])) if 'texts' in model_batch else model_batch.get('audios').size(0)
            N = args.n_facts
            
            # 获取展平的数据
            all_objs_flat = batch['all_objs'].to(device)
            all_attrs_flat = batch['all_attrs'].to(device)
            all_triples_flat = batch['all_triples'].to(device)
            obj_to_img = batch['all_obj_to_data']
            triple_to_img = batch['all_triple_to_data']
            
            # 初始化填充张量
            obj_labels = torch.zeros((batch_size, N), dtype=torch.long, device=device)
            attr_labels = torch.zeros((batch_size, N, args.num_attributes), dtype=torch.float, device=device)
            num_objs = torch.zeros(batch_size, dtype=torch.long, device=device)
            
            # 填充对象标签和属性
            for i in range(batch_size):
                img_obj_mask = (obj_to_img == i)
                img_obj_idxs = img_obj_mask.nonzero(as_tuple=False).view(-1)
                n_objs = len(img_obj_idxs)
                
                if n_objs > 0:
                    n_objs = min(n_objs, N)
                    num_objs[i] = n_objs
                    obj_labels[i, :n_objs] = all_objs_flat[img_obj_idxs[:n_objs]]
                    
                    sample_attrs = all_attrs_flat[img_obj_idxs[:n_objs]]
                    for j in range(n_objs):
                        attrs = sample_attrs[j]
                        valid_attrs = attrs[attrs >= 0]
                        if len(valid_attrs) > 0:
                            attr_labels[i, j, valid_attrs] = 1.0
            
            # 将三元组转换为列表格式
            all_triples_list = []
            for i in range(batch_size):
                img_triple_mask = (triple_to_img == i)
                img_triple_idxs = img_triple_mask.nonzero(as_tuple=False).view(-1)
                
                if len(img_triple_idxs) > 0:
                    img_triples = all_triples_flat[img_triple_idxs].clone()
                    img_obj_mask = (obj_to_img == i)
                    img_obj_idxs = img_obj_mask.nonzero(as_tuple=False).view(-1)
                    
                    if len(img_obj_idxs) > 0:
                        offset = img_obj_idxs[0].item()
                        img_triples[:, 0] -= offset
                        img_triples[:, 2] -= offset
                        valid_mask = (img_triples[:, 0] < N) & (img_triples[:, 2] < N)
                        img_triples = img_triples[valid_mask]
                    
                    all_triples_list.append(img_triples)
                else:
                    all_triples_list.append(torch.zeros((0, 3), dtype=torch.long, device=device))
            
            targets = {
                'obj_labels': obj_labels,
                'attr_labels': attr_labels,
                'triples': all_triples_list,
                'num_objs': num_objs
            }
            
            # 前向传播（传入 modality_mask 用于测试时消融）
            # 使用混合精度加速推理
            amp_dtype = torch.bfloat16 if args.amp_dtype == 'bfloat16' else torch.float16
            with torch.amp.autocast('cuda', enabled=args.use_amp, dtype=amp_dtype):
                if mode == 'cv' or snr_db is None:
                    predictions = model(model_batch, mode='cv', modality_mask=modality_mask)
                else:  # comm 模式
                    predictions = model(model_batch, mode='comm', snr_db=snr_db,
                                       bandwidth_mode=bandwidth_mode, modality_mask=modality_mask,
                                       channel_type=getattr(args, 'channel_type', 'awgn'),
                                       rician_k=getattr(args, 'rician_k', 2.0),
                                       fading_block_len=getattr(args, 'fading_block_len', 0),
                                       priority_order=getattr(args, 'priority_order', 'ORA'))
            
            # 计算损失
            loss, loss_dict = criterion(predictions, targets)
            
            # 累加损失
            total_loss += loss.item()
            total_cls_loss += loss_dict.get('loss_obj', 0).item() if isinstance(loss_dict.get('loss_obj', 0), torch.Tensor) else 0
            total_attr_loss += loss_dict.get('loss_attr', 0).item() if isinstance(loss_dict.get('loss_attr', 0), torch.Tensor) else 0
            total_rel_loss += loss_dict.get('loss_rel', 0).item() if isinstance(loss_dict.get('loss_rel', 0), torch.Tensor) else 0
            
            # 准备预测和目标以计算指标
            pred_obj_logits = predictions['obj_logits']  # [B, N, C]
            pred_obj_probs = torch.softmax(pred_obj_logits, dim=-1)  # [B, N, C]
            
            # pred_obj_labels 只从前景类（1~C-1）中选择
            fg_probs = pred_obj_probs[:, :, 1:]  # [B, N, C-1] 排除类别0（背景）
            pred_obj_scores, fg_labels = torch.max(fg_probs, dim=-1)  # [B, N]
            pred_obj_labels = fg_labels + 1  # 加1还原到原始类别索引
            
            pred_attr_probs = torch.sigmoid(predictions['attr_logits'])  # [B, N, A]
            
            # 转换关系预测
            pred_rel_labels_batch = []
            pred_rel_scores_batch = []
            pred_rel_triplets_batch = []
            
            rel_pairs_list = predictions['rel_pairs']  # List of [num_pairs_i, 2]
            max_pairs_limit = predictions['rel_logits'].shape[1]  # rel_logits 的 max_pairs 维度
            
            for b in range(batch_size):
                # 获取此样本的预测对
                sample_pairs = rel_pairs_list[b] if isinstance(rel_pairs_list, list) else rel_pairs_list
                num_pairs = min(sample_pairs.shape[0], max_pairs_limit)  # 限制在 rel_logits 范围内
                
                if num_pairs > 0:
                    sample_pairs = sample_pairs[:num_pairs]  # 截断
                    rel_logits = predictions['rel_logits'][b][:num_pairs]  # [num_pairs, R]
                    rel_probs = torch.softmax(rel_logits, dim=-1)
                    rel_scores, rel_labels = torch.max(rel_probs, dim=-1)
                    
                    pred_rel_labels_batch.append(rel_labels)
                    pred_rel_scores_batch.append(rel_scores)
                    pred_rel_triplets_batch.append(sample_pairs)  # 使用预测的对
                else:
                    pred_rel_labels_batch.append(torch.zeros(0, dtype=torch.long, device=device))
                    pred_rel_scores_batch.append(torch.zeros(0, dtype=torch.float, device=device))
                    pred_rel_triplets_batch.append(torch.zeros((0, 2), dtype=torch.long, device=device))
            
            # 将关系预测填充到相同长度
            max_rels = max(len(x) for x in pred_rel_labels_batch)
            if max_rels == 0:
                max_rels = 1
            
            padded_rel_labels = torch.zeros((batch_size, max_rels), dtype=torch.long, device=device)
            padded_rel_scores = torch.zeros((batch_size, max_rels), dtype=torch.float, device=device)
            padded_rel_triplets = torch.zeros((batch_size, max_rels, 2), dtype=torch.long, device=device)
            
            for b in range(batch_size):
                n_rels = len(pred_rel_labels_batch[b])
                if n_rels > 0:
                    padded_rel_labels[b, :n_rels] = pred_rel_labels_batch[b]
                    padded_rel_scores[b, :n_rels] = pred_rel_scores_batch[b]
                    padded_rel_triplets[b, :n_rels] = pred_rel_triplets_batch[b]
            
            # 准备指标的目标
            target_rel_labels = torch.zeros((batch_size, max_rels), dtype=torch.long, device=device)
            target_rel_triplets = torch.zeros((batch_size, max_rels, 2), dtype=torch.long, device=device)
            
            for b in range(batch_size):
                if len(all_triples_list[b]) > 0:
                    n_rels = min(len(all_triples_list[b]), max_rels)
                    target_rel_labels[b, :n_rels] = all_triples_list[b][:n_rels, 1]  # relation label
                    target_rel_triplets[b, :n_rels] = all_triples_list[b][:n_rels, [0, 2]]  # (subject, object)
            
            # 存储预测和目标
            batch_pred = {
                'obj_labels': pred_obj_labels.detach().cpu(),
                'obj_scores': pred_obj_scores.detach().cpu(),
                'attr_probs': pred_attr_probs.detach().cpu(),
                'rel_labels': padded_rel_labels.detach().cpu(),
                'rel_scores': padded_rel_scores.detach().cpu(),
                'rel_triplets': padded_rel_triplets.detach().cpu(),
                'num_relations': args.num_relations
            }
            
            batch_target = {
                'obj_labels': obj_labels.detach().cpu(),
                'attr_labels': attr_labels.detach().cpu(),
                'rel_labels': target_rel_labels.detach().cpu(),
                'rel_triplets': target_rel_triplets.detach().cpu()
            }
            
            all_predictions.append(batch_pred)
            all_targets.append(batch_target)
            # 保存原始批次以进行可视化，但丢弃大张量（图像/音频）以避免内存泄漏
            # 改用存储图像路径，可视化时按需从磁盘加载
            # 只保留文本和轻量标量，排除所有 tensor 键（场景图标注已在 targets 中）
            _skip_keys = {'img_data', 'audio_data',
                          'img_objs', 'img_attrs', 'img_boxes', 'img_triples',
                          'img_obj_to_data', 'img_triple_to_data',
                          'text_objs', 'text_attrs', 'text_triples',
                          'text_obj_to_data', 'text_triple_to_data',
                          'audio_objs', 'audio_attrs', 'audio_triples',
                          'audio_obj_to_data', 'audio_triple_to_data',
                          'all_objs', 'all_attrs', 'all_triples',
                          'all_obj_to_data', 'all_triple_to_data'}
            batch_lite = {k: v for k, v in batch.items()
                          if k not in _skip_keys}
            # 记录本批次每个样本的图像绝对路径
            img_paths = []
            for _i in range(batch_size):
                _idx = _sample_offset + _i
                try:
                    _rel = _dataset.mm_data[_idx]['image_path']
                    img_paths.append(os.path.join(_dataset.image_dir, _rel))
                except Exception:
                    img_paths.append(None)
            batch_lite['img_paths'] = img_paths
            all_batches.append(batch_lite)
            _sample_offset += batch_size
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'cls': f"{loss_dict.get('loss_obj', 0):.4f}" if isinstance(loss_dict.get('loss_obj', 0), torch.Tensor) else "0.0000",
                'attr': f"{loss_dict.get('loss_attr', 0):.4f}" if isinstance(loss_dict.get('loss_attr', 0), torch.Tensor) else "0.0000",
                'rel': f"{loss_dict.get('loss_rel', 0):.4f}" if isinstance(loss_dict.get('loss_rel', 0), torch.Tensor) else "0.0000"
            })
    
    # 计算平均损失
    num_batches = len(all_predictions) if args.max_batches is not None else len(dataloader)
    avg_losses = {
        'loss': total_loss / num_batches,
        'loss_cls': total_cls_loss / num_batches,
        'loss_attr': total_attr_loss / num_batches,
        'loss_rel': total_rel_loss / num_batches
    }
    
    # 计算评估指标
    print("\nComputing evaluation metrics...")
    
    all_metrics = {
        # 对象指标
        'obj_recall@5': [],
        'obj_recall@10': [],
        'obj_recall@20': [],
        'obj_precision@5': [],
        'obj_precision@10': [],
        'obj_precision@20': [],
        'obj_f1@5': [],
        'obj_f1@10': [],
        'obj_f1@20': [],
        # 关系指标（数据集平均~11个关系，@10/15/20/50 更合理）
        'rel_recall@10': [],
        'rel_recall@15': [],
        'rel_recall@20': [],
        'rel_recall@50': [],
        'rel_mrecall@10': [],
        'rel_mrecall@15': [],
        'rel_mrecall@20': [],
        'rel_mrecall@50': [],
        # E5: 空间关系子集 vs 非空间子集 Recall@K (R1.1/R2.1)
        'rel_recall_spatial@10': [],
        'rel_recall_spatial@20': [],
        'rel_recall_spatial@50': [],
        'rel_recall_nonspatial@10': [],
        'rel_recall_nonspatial@20': [],
        'rel_recall_nonspatial@50': [],
        'graph_edit_distance': []
    }
    
    # 统计 GT 对象数量
    total_gt_objs = 0
    total_samples = 0
    for target in all_targets:
        gt_obj_labels = target['obj_labels']  # [B, N]
        # 统计每个样本的有效 GT 对象数量（非0的类别）
        for b in range(gt_obj_labels.shape[0]):
            num_gt = (gt_obj_labels[b] > 0).sum().item()
            total_gt_objs += num_gt
            total_samples += 1
    avg_gt_objs = total_gt_objs / total_samples if total_samples > 0 else 0
    
    # 计算每个批次的指标（对象使用 5/10/20，关系使用 10/15/20/50）
    for pred, target in zip(all_predictions, all_targets):
        batch_metrics = compute_metrics(pred, target, k_list=[5, 10, 15, 20, 50])
        for key, value in batch_metrics.items():
            if key in all_metrics:
                all_metrics[key].append(value)
    
    # 平均所有批次的指标
    final_metrics = {}
    for key, values in all_metrics.items():
        if values:
            final_metrics[key] = sum(values) / len(values)
        else:
            final_metrics[key] = 0.0
    
    # 打印指标
    print("\nEvaluation Metrics:")
    print(f"  [Statistics] Average GT objects per sample: {avg_gt_objs:.1f}")
    for metric_name, metric_value in final_metrics.items():
        print(f"  {metric_name}: {metric_value:.4f}")
    
    return {
        'losses': avg_losses,
        'metrics': final_metrics,
        'avg_gt_objs': avg_gt_objs,
        'all_predictions': all_predictions,
        'all_targets': all_targets,
        'all_batches': all_batches
    }


def main():
    """Main evaluation function"""
    args = get_args()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load checkpoint
    print(f"\n=== Loading Checkpoint ===")
    print(f"Checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    
    # Get saved args from checkpoint
    saved_args = checkpoint.get('args', {})
    print(f"Model was trained with:")
    print(f"  Mode: {saved_args.get('mode', 'unknown')}")
    print(f"  Epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"  n_facts: {saved_args.get('n_facts', 'unknown')}")
    print(f"  d_model: {saved_args.get('d_model', 'unknown')}")
    print(f"  use_lora: {saved_args.get('use_lora', False)}")
    
    # Auto-detect LoRA from checkpoint
    has_lora_in_checkpoint = any('.original.' in k or '.lora_A.' in k for k in checkpoint['model_state_dict'].keys())
    if has_lora_in_checkpoint:
        print("  [Detected] LoRA weights found in checkpoint")
        args.use_lora = True
        # Load LoRA config from saved args
        args.lora_rank = saved_args.get('lora_rank', 8)
        args.lora_alpha = saved_args.get('lora_alpha', 16)
        args.lora_dropout = saved_args.get('lora_dropout', 0.1)
        args.lora_target_modules = saved_args.get('lora_target_modules', None)
    
    # Update args with saved args where applicable
    if 'n_facts' in saved_args:
        args.n_facts = saved_args['n_facts']
    if 'd_model' in saved_args:
        args.d_model = saved_args['d_model']
    if 'd_compress' in saved_args:
        args.d_compress = saved_args['d_compress']
    if 'image_size' in saved_args:
        args.image_size = tuple(saved_args['image_size']) if isinstance(saved_args['image_size'], list) else saved_args['image_size']
    
    # Build data loaders
    print("\n=== Building Data Loaders ===")
    vocab, train_dset, val_dset = build_vg_dsets(args)
    
    # Get actual vocabulary sizes
    args.num_classes = len(vocab['object_idx_to_name'])
    args.num_attributes = len(vocab['attribute_idx_to_name'])
    args.num_relations = len(vocab['pred_idx_to_name'])
    
    print(f"Vocabulary sizes: classes={args.num_classes}, attrs={args.num_attributes}, relations={args.num_relations}")
    
    val_loader = DataLoader(
        val_dset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.loader_num_workers,
        collate_fn=vg_collate_fn,
        pin_memory=True
    )
    
    print(f"Val batches: {len(val_loader)}")
    
    # Build config
    print("\n=== Building Model ===")
    
    class SimpleConfig:
        pass
    
    config = SimpleConfig()
    config.d_model = args.d_model
    config.n_facts = args.n_facts
    config.d_compress = args.d_compress
    config.snr_db = args.snr_db
    config.img_backbone = args.img_backbone
    config.img_pretrained = True
    config.freeze_img_backbone = args.freeze_img_backbone
    config.text_model = args.text_model
    config.freeze_bert_layers = args.freeze_bert_layers
    config.num_decoder_layers = args.num_decoder_layers
    config.nhead = args.nhead
    config.dim_feedforward = args.dim_feedforward
    config.use_connectivity_pruning = args.use_connectivity_pruning
    config.top_k_pairs = args.top_k_pairs
    config.max_relation_pairs = args.max_relation_pairs
    
    print(f"Model config: n_facts={config.n_facts}, d_model={config.d_model}, d_compress={config.d_compress}")
    
    # Build model
    model = MultimodalSemanticComm(config, vocab).to(device)
    
    # Inject LoRA if needed
    if args.use_lora:
        print(f"\n=== Injecting LoRA (rank={args.lora_rank}, alpha={args.lora_alpha}) ===")
        lora_tasks = ['obj', 'attr', 'rel']  # 多任务 LoRA 的任务列表
        inject_lora(
            model,
            lora_tasks,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            target_modules=args.lora_target_modules,
            verbose=True
        )
        # Freeze original weights (for evaluation, this doesn't matter much)
        freeze_original_weights(model)
    
    # Load model weights
    # 使用智能加载：处理 LoRA 和非 LoRA 混合的 checkpoint
    loaded_state_dict = checkpoint['model_state_dict']
    current_state_dict = model.state_dict()
    
    # 检查 checkpoint 是否是混合模式（部分 LoRA）
    has_lora_in_checkpoint = any('.original.' in k or '.lora_A.' in k for k in loaded_state_dict.keys())
    has_lora_in_model = any('.original.' in k or '.lora_A.' in k for k in current_state_dict.keys())
    
    print(f"  Checkpoint has LoRA: {has_lora_in_checkpoint}")
    print(f"  Model has LoRA: {has_lora_in_model}")
    
    if has_lora_in_model and has_lora_in_checkpoint:
        # 混合模式：checkpoint 部分有 LoRA，部分没有
        # 需要转换没有 LoRA 的部分
        new_state_dict = {}
        matched_keys = 0
        converted_keys = 0
        
        for key, value in loaded_state_dict.items():
            if key in current_state_dict:
                # 直接匹配
                new_state_dict[key] = value
                matched_keys += 1
            else:
                # 尝试转换为 LoRA 格式
                if '.weight' in key and '.original.' not in key:
                    new_key = key.replace('.weight', '.original.weight')
                    if new_key in current_state_dict:
                        new_state_dict[new_key] = value
                        converted_keys += 1
                        continue
                if '.bias' in key and '.original.' not in key:
                    new_key = key.replace('.bias', '.original.bias')
                    if new_key in current_state_dict:
                        new_state_dict[new_key] = value
                        converted_keys += 1
                        continue
        
        print(f"  Directly matched: {matched_keys}, Converted: {converted_keys}")
        model.load_state_dict(new_state_dict, strict=False)
        print("Model weights loaded successfully (with LoRA conversion)")
    else:
        # 标准加载
        model.load_state_dict(loaded_state_dict)
        print("Model weights loaded successfully")
    
    # 确保所有参数都在正确的设备上
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # 混合精度提示
    if args.use_amp:
        dtype_name = "BFloat16 (BF16)" if args.amp_dtype == 'bfloat16' else "Float16 (FP16)"
        print(f"\n=== 混合精度推理已启用: {dtype_name} ===")
    
    # Build loss function (for computing loss during evaluation)
    criterion = MultiTaskLoss(
        num_classes=args.num_classes,
        num_attributes=args.num_attributes,
        lambda_obj=args.lambda_cls,
        lambda_attr=args.lambda_attr,
        lambda_rel=args.lambda_rel,
        use_focal=True,
        use_hungarian=True
    )
    
    # Evaluate
    print("\n=== Starting Evaluation ===")
    
    # 创建输出目录（提前，以便每评估完一种配置立即保存）
    checkpoint_name = os.path.basename(args.checkpoint).replace('.pt', '')
    result_dir = os.path.join(args.output_dir, checkpoint_name)
    os.makedirs(result_dir, exist_ok=True)
    
    results = {}                   # 只保留指标摘要（轻量）
    shared_vis_indices = None      # 所有配置共享的可视化样本索引（第一次评估后确定）
    
    def _save_config(eval_results, result_key):
        """评估完一种配置后，立即保存定量 JSON + 可视化，然后释放大列表"""
        nonlocal shared_vis_indices
        
        # 1. 保存定量 JSON
        single_result_file = os.path.join(result_dir, f'results_{result_key}.json')
        single_result = {
            result_key: {
                'losses': {k: float(v) for k, v in eval_results['losses'].items()},
                'metrics': {k: float(v) for k, v in eval_results['metrics'].items()},
                'avg_gt_objs': float(eval_results['avg_gt_objs'])
            }
        }
        with open(single_result_file, 'w') as f:
            json.dump(single_result, f, indent=2)
        print(f"  -> 定量结果已保存: {single_result_file}")
        
        # 2. 确定共享可视化索引（第一次调用时）
        _total = len(eval_results['all_predictions'])
        if shared_vis_indices is None:
            _n_vis = min(args.num_vis_samples, _total)
            random.seed(20260701)  # 固定可视化抽样, 便于复现同一批样本
            shared_vis_indices = sorted(random.sample(range(_total), _n_vis)) if _n_vis > 0 else []
            print(f"  共 {_total} 个batch，随机选取 {len(shared_vis_indices)} 个用于可视化（所有配置共享）")
        
        # 3. 生成可视化 (可同时渲染多个关系置信度阈值, 各写入 _t<thr> 子目录)
        for _vthr in args.vis_rel_thresholds:
            _suffix = '' if abs(_vthr - 0.5) < 1e-9 else f"_t{_vthr:g}"
            visualize_eval_results(
                val_loader,
                eval_results['all_predictions'],
                eval_results['all_targets'],
                eval_results['all_batches'],
                result_dir,
                result_key + _suffix,
                num_samples=args.num_vis_samples,
                sample_indices=shared_vis_indices,
                obj_score_threshold=args.vis_obj_threshold,
                rel_score_threshold=_vthr,
            )
        
        # 3b. dump 可视化样本原始数据(pred/target/图路径), 供离线 replot 重画, 免去重跑模型
        try:
            import pickle as _pkl
            import torch as _torch
            _dump_path = os.path.join(args.output_dir, 'vis_data.pkl')
            _acc = {}
            if os.path.exists(_dump_path):
                with open(_dump_path, 'rb') as _f:
                    _acc = _pkl.load(_f)
            def _t2n(x):
                if _torch.is_tensor(x):
                    return x.float().cpu().numpy() if _torch.is_floating_point(x) else x.cpu().numpy()
                return x
            _samples = []
            for _bi in shared_vis_indices:
                if _bi >= len(eval_results['all_predictions']):
                    continue
                _pred = eval_results['all_predictions'][_bi]
                _tgt = eval_results['all_targets'][_bi]
                _batch = eval_results['all_batches'][_bi]
                _ip = None
                if isinstance(_batch.get('img_paths'), list) and _batch['img_paths']:
                    _ip = _batch['img_paths'][0]
                _samples.append({
                    'img_path': _ip,
                    'pred': {k: _t2n(_pred[k][0]) for k in ['obj_labels','obj_scores','rel_labels','rel_scores','rel_triplets'] if k in _pred},
                    'target': {k: _t2n(_tgt[k][0]) for k in ['obj_labels','rel_labels','rel_triplets','attr_labels'] if k in _tgt},
                })
            _acc[result_key] = _samples
            if '_vocab' not in _acc:
                _vc = val_loader.dataset.vocab
                _acc['_vocab'] = {'object_idx_to_name': _vc['object_idx_to_name'],
                                  'pred_idx_to_name': _vc['pred_idx_to_name']}
            with open(_dump_path, 'wb') as _f:
                _pkl.dump(_acc, _f)
            print(f"  -> 可视化原始数据已保存: {_dump_path} ({result_key}: {len(_samples)} 样本)")
        except Exception as _e:
            print(f"  可视化数据dump失败: {_e}")

        # 4. 释放大列表，回收内存
        del eval_results['all_predictions'], eval_results['all_targets'], eval_results['all_batches']
        gc.collect()
    
    # ===== 多模态消融实验 =====
    if args.ablation:
        print("\n" + "="*70)
        print("多模态消融实验 (测试时消融)")
        print("="*70)
        
        # 确定要运行的消融模式
        ablation_modes = args.ablation_modes if args.ablation_modes else list(ABLATION_PRESETS.keys())
        print(f"将评估 {len(ablation_modes)} 种模态组合: {ablation_modes}")
        
        for ablation_mode in ablation_modes:
            modality_mask = get_modality_mask(ablation_mode)
            mode_desc = get_ablation_mode_description(ablation_mode)
            
            print(f"\n{'='*60}")
            print(f"消融模式: {ablation_mode} - {mode_desc}")
            print(f"模态掩码: {modality_mask}")
            print(f"{'='*60}")
            
            if args.mode == 'cv':
                eval_results = evaluate_at_snr(
                    model, val_loader, criterion, args, 
                    snr_db=None, modality_mask=modality_mask
                )
                result_key = f'ablation_{ablation_mode}'
            else:
                snr_db = args.snr_db
                eval_results = evaluate_at_snr(
                    model, val_loader, criterion, args,
                    snr_db=snr_db, bandwidth_mode='high', modality_mask=modality_mask
                )
                result_key = f'ablation_{ablation_mode}_snr{int(snr_db)}'
            
            # 保留摘要
            results[result_key] = {
                'losses': eval_results['losses'],
                'metrics': eval_results['metrics'],
                'avg_gt_objs': eval_results['avg_gt_objs']
            }
            
            print(f"\n{ablation_mode} 结果:")
            print(f"  Obj_R@10: {eval_results['metrics'].get('obj_recall@10', 0):.4f}")
            print(f"  Rel_R@20: {eval_results['metrics'].get('rel_recall@20', 0):.4f}")
            print(f"  Rel_R@50: {eval_results['metrics'].get('rel_recall@50', 0):.4f}")
            
            # 立即保存定量结果 + 可视化 + 释放内存
            _save_config(eval_results, result_key)
        
        # 打印消融实验汇总表
        print("\n" + "="*70)
        print("消融实验汇总")
        print("="*70)
        print(f"\n{'模式':<15} {'描述':<25} {'Obj_R@10':<10} {'Rel_R@20':<10} {'Rel_R@50':<10}")
        print("-" * 70)
        
        for ablation_mode in ablation_modes:
            result_key = f'ablation_{ablation_mode}' if args.mode == 'cv' else f'ablation_{ablation_mode}_snr{int(args.snr_db)}'
            if result_key in results:
                r = results[result_key]
                mode_desc = get_ablation_mode_description(ablation_mode)[:25]
                print(f"{ablation_mode:<15} {mode_desc:<25} "
                      f"{r['metrics'].get('obj_recall@10', 0):<10.4f} "
                      f"{r['metrics'].get('rel_recall@20', 0):<10.4f} "
                      f"{r['metrics'].get('rel_recall@50', 0):<10.4f}")
    
    # ===== 常规评估（非消融模式）=====
    elif args.mode == 'cv':
        print("\nEvaluating CV mode (baseline)...")
        eval_results = evaluate_at_snr(model, val_loader, criterion, args, snr_db=None)
        results['cv'] = {
            'losses': eval_results['losses'],
            'metrics': eval_results['metrics'],
            'avg_gt_objs': eval_results['avg_gt_objs']
        }
        
        print("\n" + "="*50)
        print("CV Mode Results:")
        print("="*50)
        print("\nLosses:")
        for key, value in eval_results['losses'].items():
            print(f"  {key}: {value:.4f}")
        print("\nMetrics:")
        for key, value in eval_results['metrics'].items():
            print(f"  {key}: {value:.4f}")
        
        # 立即保存定量结果 + 可视化 + 释放内存
        _save_config(eval_results, 'cv')
    
    else:  # comm mode
        print(f"\nWill evaluate {len(args.bandwidth_list)} bandwidth modes x {len(args.snr_list)} SNR levels")
        print(f"  Bandwidth modes: {args.bandwidth_list}")
        print(f"  SNR levels: {args.snr_list} dB")
        
        for bw_mode in args.bandwidth_list:
            print(f"\n{'='*60}")
            print(f"Bandwidth Mode: {bw_mode.upper()}")
            print(f"{'='*60}")
            
            for snr_db in args.snr_list:
                print(f"\nEvaluating at BW={bw_mode}, SNR={snr_db}dB...")
                eval_results = evaluate_at_snr(model, val_loader, criterion, args, snr_db=snr_db, bandwidth_mode=bw_mode)
                _ch = getattr(args, 'channel_type', 'awgn')
                result_key = f'{bw_mode}_snr_{int(snr_db)}' if _ch == 'awgn' else f'{_ch}_{bw_mode}_snr_{int(snr_db)}'
                results[result_key] = {
                    'losses': eval_results['losses'],
                    'metrics': eval_results['metrics'],
                    'avg_gt_objs': eval_results['avg_gt_objs']
                }
                
                print(f"\nResults at BW={bw_mode}, SNR={snr_db}dB:")
                print("Losses:")
                for key, value in eval_results['losses'].items():
                    print(f"  {key}: {value:.4f}")
                
                # 立即保存定量结果 + 可视化 + 释放内存
                _save_config(eval_results, result_key)
    
    # ===== 保存汇总结果 JSON =====
    if args.ablation:
        output_file = os.path.join(result_dir, f'ablation_results_{args.mode}.json')
    else:
        output_file = os.path.join(result_dir, f'all_results_{args.mode}.json')
    
    results_serializable = {}
    for result_key, eval_results in results.items():
        results_serializable[result_key] = {
            'losses': {k: float(v) for k, v in eval_results['losses'].items()},
            'metrics': {k: float(v) for k, v in eval_results['metrics'].items()},
            'avg_gt_objs': float(eval_results['avg_gt_objs'])
        }
    
    with open(output_file, 'w') as f:
        json.dump(results_serializable, f, indent=2)
    print(f"\n汇总结果已保存到: {output_file}")
    
    print(f"\n=== Evaluation Complete ===")
    print(f"所有结果保存在: {result_dir}/")
    print(f"  - {os.path.basename(output_file)} (汇总)")
    print(f"  - results_<config>.json (各配置定量结果)")
    print(f"  - visualizations/<config>/ (各配置可视化)")
    
    # Print summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    if args.mode == 'comm':
        # 按带宽分组打印结果
        for bw_mode in args.bandwidth_list:
            print(f"\n{'='*70}")
            print(f"Bandwidth: {bw_mode.upper()}")
            print(f"{'='*70}")
            
            # 打印表头
            print(f"\n{'SNR(dB)':<10} {'Loss':<10} {'Obj_R@10':<10} {'Rel_R@20':<10} {'Rel_R@50':<10}")
            print("-" * 60)
            
            for snr_db in args.snr_list:
                _ch = getattr(args, 'channel_type', 'awgn')
                result_key = f'{bw_mode}_snr_{int(snr_db)}' if _ch == 'awgn' else f'{_ch}_{bw_mode}_snr_{int(snr_db)}'
                if result_key in results:
                    r = results[result_key]
                    print(f"{snr_db:<10.0f} {r['losses']['loss']:<10.4f} "
                          f"{r['metrics'].get('obj_recall@10', 0):<10.4f} "
                          f"{r['metrics'].get('rel_recall@20', 0):<10.4f} "
                          f"{r['metrics'].get('rel_recall@50', 0):<10.4f}")
        
        # 详细结果
        print(f"\n{'='*70}")
        print("DETAILED RESULTS")
        print(f"{'='*70}")
    
    for result_key, eval_results in results.items():
        print(f"\n{result_key}:")
        print(f"  Average GT objects per sample: {eval_results['avg_gt_objs']:.1f}")
        print(f"  Losses:")
        print(f"    Total Loss: {eval_results['losses']['loss']:.4f}")
        print(f"    Object Loss: {eval_results['losses']['loss_cls']:.4f}")
        print(f"    Attribute Loss: {eval_results['losses']['loss_attr']:.4f}")
        print(f"    Relation Loss: {eval_results['losses']['loss_rel']:.4f}")
        print(f"  Object Metrics:")
        print(f"    Recall@5: {eval_results['metrics'].get('obj_recall@5', 0):.4f}")
        print(f"    Recall@10: {eval_results['metrics'].get('obj_recall@10', 0):.4f}")
        print(f"    Recall@20: {eval_results['metrics'].get('obj_recall@20', 0):.4f}")
        print(f"    F1@10: {eval_results['metrics'].get('obj_f1@10', 0):.4f}")
        print(f"  Relation Metrics:")
        print(f"    Recall@10: {eval_results['metrics'].get('rel_recall@10', 0):.4f}")
        print(f"    Recall@15: {eval_results['metrics'].get('rel_recall@15', 0):.4f}")
        print(f"    Recall@20: {eval_results['metrics'].get('rel_recall@20', 0):.4f}")
        print(f"    Recall@50: {eval_results['metrics'].get('rel_recall@50', 0):.4f}")
        print(f"    mRecall@10: {eval_results['metrics'].get('rel_mrecall@10', 0):.4f}")
        print(f"    mRecall@20: {eval_results['metrics'].get('rel_mrecall@20', 0):.4f}")
        print(f"    mRecall@50: {eval_results['metrics'].get('rel_mrecall@50', 0):.4f}")
        print(f"  Graph Edit Distance: {eval_results['metrics'].get('graph_edit_distance', 0):.4f}")


if __name__ == '__main__':
    main()
