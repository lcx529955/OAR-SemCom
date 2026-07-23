import argparse
import sys
import os

if 'CUDA_VISIBLE_DEVICES' not in os.environ and 'LOCAL_RANK' not in os.environ and 'RANK' not in os.environ:
    os.environ['CUDA_VISIBLE_DEVICES'] = '7'

from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
import matplotlib

# 分布式训练相关（延迟初始化，避免 fork 问题）
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import torch.multiprocessing as mp

matplotlib.use('Agg')  # 无交互式后端
import networkx as nx
from PIL import Image
import numpy as np
import random
import warnings
warnings.filterwarnings("ignore", message="Grad strides do not match bucket view strides")

# tensorboard --logdir=logs/

# ========== 基础训练（不使用LoRA） ==========
# 从头开始训练（单卡）
# python scripts/train.py --mode cv --lr 0.0008 --batch_size 256

# 手动指定checkpoint恢复训练
# python scripts/train.py --mode cv --lr 0.0008 --batch_size 256 \
#     --resume checkpoints/cv_lr0.0008_bs256_best_model.pt

# 自动加载最新checkpoint恢复训练（会自动匹配相同配置的checkpoint）
# python scripts/train.py --mode cv --lr 0.0008 --batch_size 256 --auto_resume

# ========== 多卡分布式训练 (DDP) ==========
# 使用 torchrun 启动多卡训练（推荐）
# torchrun --nproc_per_node=4 scripts/train.py --distributed --mode cv --lr 0.0002 --batch_size 32

# 使用指定GPU训练（例如使用GPU 0,1,2,3）
# CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 scripts/train.py --distributed --mode cv --lr 0.0002 --batch_size 32

# 多机多卡训练示例（需要在每个节点上运行）
# Node 0: torchrun --nnodes=2 --nproc_per_node=4 --node_rank=0 --master_addr=<MASTER_IP> --master_port=12355 scripts/train.py --distributed
# Node 1: torchrun --nnodes=2 --nproc_per_node=4 --node_rank=1 --master_addr=<MASTER_IP> --master_port=12355 scripts/train.py --distributed

# ========== Multi-Task LoRA训练 ==========
# 阶段1: 仅训练Object头（冻结Attribute和Relation头）
# python scripts/train.py --mode cv --lr 1e-4 --batch_size 64 \
#     --training_stage object_only --num_epochs 10

# 阶段1.5: 训练Object和Attribute头（冻结Relation头）
# python scripts/train.py --mode cv --lr 1e-4 --batch_size 64 \
#     --training_stage object_attr --num_epochs 10

# 阶段2: LoRA Fine-tuning（冻结backbone，训练LoRA + 三个heads，object head用低学习率）
# python scripts/train.py --mode cv --lr 4e-4 --batch_size 32 \
#     --use_lora --lora_rank 8 --lora_alpha 16 \
#     --lora_training_stage finetune --lora_task_sampling weighted \
#     --lora_task_weights 0.3 0.3 0.4 --obj_head_lr_scale 0.1 --num_epochs 20 \
#     --resume checkpoints/20260119-212954/cv_size640_lr0.0004_bs32_best_model.pt

# 阶段3: Joint Fine-tuning（解冻所有权重，极低学习率联合微调）
#     --use_lora --lora_rank 8 --lora_alpha 16 \
#     --lora_training_stage joint --lora_task_sampling random \
#     --num_epochs 10 --resume checkpoints/cv_lora8_finetune_best.pt


# 添加父目录到路径以导入模块
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from torch.utils.data import DataLoader
from data.vg_mm import build_vg_dsets, vg_collate_fn
from model.main_model import MultimodalSemanticComm
from model.lora import inject_lora, freeze_original_weights, unfreeze_original_weights, get_lora_parameters, print_lora_info
from utils.losses import MultiTaskLoss
from utils.metrics import compute_metrics
from utils.args_tools import load_config_yaml, apply_config_to_args
from utils.distributed_tools import setup_distributed, cleanup_distributed, is_main_process, print_on_main, get_model_without_ddp, fix_dataparallel_predictions
from utils.visualize import visualize_predictions
import random


def get_args():
    parser = argparse.ArgumentParser()
    
    # ===== 配置文件选项 (最高优先级) =====
    parser.add_argument('--config', default=None, type=str,
                        help='配置文件路径 (YAML)，会覆盖命令行默认值，但命令行显式指定的参数优先')
    
    # 数据集路径
    default_dataset_path = './dataset/vg/'
    
    # 数据集选项
    parser.add_argument('--dataset', default='vg', type=str,
                        help='使用的数据集 (默认: vg)')
    parser.add_argument('--dataset_path', default=default_dataset_path, type=str,
                        help='数据集目录路径')
    
    # 路径选项 - 图像
    parser.add_argument('--vocab_json', default=os.path.join(default_dataset_path, 'vocab_mm.json'), type=str,
                        help='词汇表 json 文件路径')
    parser.add_argument('--train_h5', default=os.path.join(default_dataset_path, 'train.h5'), type=str,
                        help='训练图像 h5 文件路径')
    parser.add_argument('--val_h5', default=os.path.join(default_dataset_path, 'val.h5'), type=str,
                        help='验证图像 h5 文件路径')
    parser.add_argument('--vg_image_dir', default=os.path.join(default_dataset_path, 'images/'), type=str,
                        help='VG 图像目录路径')
    
    # 路径选项 - 文本
    parser.add_argument('--train_text_h5', default=os.path.join(default_dataset_path, 'train_text.h5'), type=str,
                        help='训练文本 h5 文件路径')
    parser.add_argument('--val_text_h5', default=os.path.join(default_dataset_path, 'val_text.h5'), type=str,
                        help='验证文本 h5 文件路径')
    
    # 路径选项 - 音频
    parser.add_argument('--train_audio_h5', default=os.path.join(default_dataset_path, 'train_audio.h5'), type=str,
                        help='训练音频 h5 文件路径')
    parser.add_argument('--val_audio_h5', default=os.path.join(default_dataset_path, 'val_audio.h5'), type=str,
                        help='验证音频 h5 文件路径')
    parser.add_argument('--audio_dir', default=os.path.join(default_dataset_path, 'audio/'), type=str,
                        help='音频文件目录路径')
    
    # 路径选项 - 多模态统一 GT
    default_expand_path = os.path.join(os.path.dirname(__file__), '../dataset/annotations')
    parser.add_argument('--train_mm_jsonl', default=os.path.join(default_expand_path, 'vg_multimodal_train.jsonl'), type=str,
                        help='训练多模态关系 jsonl 文件路径')
    parser.add_argument('--val_mm_jsonl', default=os.path.join(default_expand_path, 'vg_multimodal_val.jsonl'), type=str,
                        help='验证多模态关系 jsonl 文件路径')
    
    # 音频处理选项
    parser.add_argument('--audio_sample_rate', default=16000, type=int,
                        help='音频目标采样率')
    parser.add_argument('--max_audio_length', default=10.0, type=float,
                        help='音频最大长度（秒）')
    
    # 图像选项
    parser.add_argument('--image_size', default=(640, 640), type=tuple,
                        help='图像大小（高度, 宽度）用于调整图像大小')
    
    # 数据集选项
    parser.add_argument('--num_train_samples', default=None, type=int,
                        help='训练样本数量（None 表示使用全部样本）')
    
    # 数据加载器选项
    parser.add_argument('--batch_size', default=16, type=int,
                        help='训练批次大小')
    parser.add_argument('--loader_num_workers', default=8, type=int,
                        help='数据加载的工作线程数量')
    parser.add_argument('--shuffle_val', default=False, type=bool,
                        help='是否对验证数据进行打乱')
    
    # 模式选项
    parser.add_argument('--simple_mode', default=True, action='store_true',
                        help='简单模式：仅加载原始数据和统一 GT，跳过单独模态的场景图（默认开启）')
    
    # 训练选项
    parser.add_argument('--mode', default='cv', type=str, choices=['cv', 'comm'],
                        help='训练模式：cv（基线）或 comm（带通道）')
    parser.add_argument('--num_epochs', default=20, type=int,
                        help='训练轮数')
    parser.add_argument('--lr', default=2e-4, type=float,
                        help='学习率')
    parser.add_argument('--weight_decay', default=1e-4, type=float,
                        help='权重衰减')
    parser.add_argument('--grad_clip', default=5.0, type=float,
                        help='梯度裁剪阈值')
    parser.add_argument('--use_amp', default=False, action='store_true',
                        help='启用混合精度训练 (AMP)，加速训练并减少显存占用')
    parser.add_argument('--amp_dtype', default='bfloat16', type=str,
                        choices=['float16', 'bfloat16'],
                        help='混合精度训练的数据类型: float16 (FP16) 或 bfloat16 (BF16，更稳定，推荐A800使用)')
    parser.add_argument('--obj_head_lr_scale', default=0.1, type=float,
                        help='object head 学习率相对于主学习率的比例 (默认: 0.1)')
    parser.add_argument('--head_lr_scale', default=0.1, type=float,
                        help='JSCC训练时 Heads 学习率相对于 JSCC 学习率的比例 (默认: 0.1, 即 1/10)')
    
    # 损失权重（平衡各损失的贡献）
    parser.add_argument('--lambda_cls', default=0.1, type=float,
                        help='物体分类损失的权重')
    parser.add_argument('--lambda_attr', default=10000.0, type=float,
                        help='属性损失的权重')
    parser.add_argument('--lambda_rel', default=1, type=float,
                        help='关系损失的权重（增加以提高学习效果）')
    
    # 模型选项（新架构：D=256, N=30, D_compress=32）
    parser.add_argument('--n_facts', default=30, type=int,
                        help='事实特征数量 (N)')
    parser.add_argument('--d_model', default=256, type=int,
                        help='特征维度 (D)')
    parser.add_argument('--d_compress', default=32, type=int,
                        help='压缩维度 (D_compress)')
    parser.add_argument('--num_classes', default=151, type=int,
                        help='物体类别数量（包括无物体）')
    parser.add_argument('--num_attributes', default=26, type=int,
                        help='属性数量')
    parser.add_argument('--num_relations', default=51, type=int,
                        help='关系类型数量')
    
    # 编码器选项
    parser.add_argument('--img_backbone', default='swin_t', type=str,
                        help='图像骨干网络 (resnet50, swin_t)')
    parser.add_argument('--text_model', default='prajjwal1/bert-tiny', type=str,
                        help='文本编码器模型')
    parser.add_argument('--freeze_img_backbone', default=False, action='store_true',
                        help='冻结图像骨干网络')
    parser.add_argument('--freeze_bert_layers', default=0, type=int,
                        help='冻结的 BERT 层数')
    parser.add_argument('--text_drop_prob', default=0.5, type=float,
                        help='Text Modality Dropout 概率，训练时随机将文本特征置零以防止过度依赖文本 (默认: 0.0)')
    
    # 融合选项
    parser.add_argument('--num_decoder_layers', default=6, type=int,
                        help='Transformer 解码器层数')
    parser.add_argument('--nhead', default=8, type=int,
                        help='注意力头数')
    parser.add_argument('--dim_feedforward', default=1024, type=int,
                        help='Transformer 前馈网络维度')
    
    # Head 选项
    parser.add_argument('--use_connectivity_pruning', default=False, type=bool,
                        help='在关系头中使用连接性剪枝')
    parser.add_argument('--top_k_pairs', default=100, type=int,
                        help='关系预测的 Top-k 对数')
    parser.add_argument('--max_relation_pairs', default=200, type=int,
                        help='关系对的最大数量')
    
    # 信道选项（用于 comm 模式）
    # ===== SNR 配置 =====
    parser.add_argument('--snr_db', default=20.0, type=float,
                        help='固定模式下的信噪比（dB）')
    parser.add_argument('--snr_mode', default='fixed', type=str,
                        choices=['fixed', 'random'],
                        help='SNR 采样模式: fixed(使用snr_db), random(在snr_min~snr_max间随机)')
    parser.add_argument('--snr_min', default=0.0, type=float,
                        help='random模式下SNR最小值（dB）')
    parser.add_argument('--snr_max', default=20.0, type=float,
                        help='random模式下SNR最大值（dB）')
    
    # ===== BW 配置 =====
    parser.add_argument('--channel_type', default='awgn', type=str,
                        choices=['awgn', 'rayleigh', 'rician', 'random'],
                        help='信道类型: awgn/rayleigh/rician; random=每batch随机三选一(衰落鲁棒训练)')
    parser.add_argument('--rician_k', default=2.0, type=float,
                        help='Rician K 因子')
    parser.add_argument('--fading_block_len', default=0, type=int,
                        help='衰落块长度(符号数), 0=块衰落, 1=快衰落')
    parser.add_argument('--priority_order', default='ORA', type=str,
                        choices=['ORA', 'OAR'],
                        help='E3优先级消融: ORA(标准 mid=obj+rel) / OAR(消融 mid=obj+attr)')
    parser.add_argument('--nsweep_freeze_backbone', default=False, action='store_true',
                        help='E4-N消融: CV+lora joint 下额外冻结 backbone(img/text/audio), 仅训 fusion(含N个query)+heads, 隔离N的影响并加速')
    parser.add_argument('--bandwidth_mode', default='high', type=str,
                        choices=['low', 'mid', 'high', 'random'],
                        help='O-A-R 分层传输带宽模式: low(仅obj), mid(obj+attr), high(全部), random(随机采样)')
    parser.add_argument('--bandwidth_weights', default=None, type=float, nargs=3,
                        help='random模式下各带宽的采样权重 [low, mid, high] (默认: 均匀分布)')
    parser.add_argument('--disable_noise', default=False, action='store_true',
                        help='[调试] 关闭信道噪声，排查JSCC学习问题')
    
    # 检查点选项
    parser.add_argument('--checkpoint_dir', default='./checkpoints', type=str,
                        help='保存检查点的目录')
    parser.add_argument('--log_dir', default='./logs', type=str,
                        help='保存 tensorboard 日志的目录')
    parser.add_argument('--resume', default='', type=str,
                        help='从指定检查点恢复训练的路径')
    parser.add_argument('--auto_resume', default=False, action='store_true',
                        help='自动从 checkpoint_dir 中的最新检查点恢复训练')
    parser.add_argument('--save_every', default=5, type=int,
                        help='每 N 个 epoch 保存一次检查点')
    parser.add_argument('--no_vis', default=False, action='store_true',
                        help='关闭训练时的可视化输出（避免可视化卡死）')
    
    # 分布式训练选项
    parser.add_argument('--distributed', default=False, action='store_true',
                        help='启用分布式多卡训练 (DDP)')
    parser.add_argument('--local_rank', default=-1, type=int,
                        help='分布式训练的本地 rank (由 torchrun 自动设置)')
    parser.add_argument('--dist_backend', default='nccl', type=str,
                        help='分布式训练后端 (nccl, gloo)')
    parser.add_argument('--world_size', default=1, type=int,
                        help='分布式训练的总进程数 (通常等于 GPU 数)')
    parser.add_argument('--master_addr', default='localhost', type=str,
                        help='分布式训练的主节点地址')
    parser.add_argument('--master_port', default='12355', type=str,
                        help='分布式训练的主节点端口')
    parser.add_argument('--find_unused_parameters', default=False, action='store_true',
                        help='DDP 中是否查找未使用的参数')
    
    # 多卡训练选项（DataParallel 方式，更简单，兼容性更好）
    parser.add_argument('--multi_gpu', default=False, action='store_true',
                        help='启用多卡训练 (DataParallel 方式，单进程多GPU)')
    parser.add_argument('--gpu_ids', default=None, type=str,
                        help='使用的 GPU ID 列表，逗号分隔，如 "0,1,2,3"')
    
    # 评估选项
    parser.add_argument('--eval_only', default=False, action='store_true',
                        help='仅运行评估，不进行训练')
    parser.add_argument('--start_epoch', default=0, type=int,
                        help='手动设置起始训练轮数（默认：0，如果加载checkpoint则会被覆盖，除非设置--force_start_epoch）')
    parser.add_argument('--force_start_epoch', default=False, action='store_true',
                        help='强制使用--start_epoch指定的值，即使加载了checkpoint')
    
    # 训练阶段选项
    parser.add_argument('--training_stage', default='all', type=str,
                        choices=['all', 'object_only', 'object_attr', 'relation_only'],
                        help='训练阶段: all (全部), object_only (仅物体头), object_attr (物体+属性), relation_only (仅关系)')
    
    # 通信模式训练阶段选项
    parser.add_argument('--comm_training_stage', default='jscc_joint', type=str,
                        choices=['jscc_warmup', 'jscc_joint', 'joint_finetune'],
                        help='通信模式训练阶段: jscc_warmup (仅训练JSCC，MSE损失), jscc_joint (JSCC+Heads，纯任务损失+Bypass), joint_finetune (JSCC+Heads，任务损失)')
    parser.add_argument('--task_loss_weight', default=0.1, type=float,
                        help='jscc_warmup阶段 task_loss 的权重 (默认 0.1，避免任务损失过大导致训练不稳定)')
    parser.add_argument('--jscc_warmup_epochs', default=5, type=int,
                        help='JSCC预热阶段的epoch数（仅在joint_finetune模式下自动切换时使用）')
    
    # Multi-Task LoRA 选项
    parser.add_argument('--use_lora', default=False, action='store_true',
                        help='启用 Multi-Task LoRA 以减少负迁移')
    parser.add_argument('--lora_rank', default=8, type=int,
                        help='LoRA rank (默认: 8, 控制容量)')
    parser.add_argument('--lora_alpha', default=16, type=float,
                        help='LoRA alpha 缩放因子 (默认: 16, 通常为 2*rank)')
    parser.add_argument('--lora_dropout', default=0.1, type=float,
                        help='LoRA dropout 率 (默认: 0.1)')
    parser.add_argument('--lora_target_modules', default=None, type=str, nargs='+',
                        help='LoRA 注入的目标模块 (默认: None=所有 Linear/Conv2d)')
    parser.add_argument('--lora_training_stage', default='finetune', type=str,
                        choices=['finetune', 'joint'],
                        help='LoRA 训练阶段: finetune (冻结原始参数，训练 LoRA), joint (解冻所有参数，低学习率)')
    parser.add_argument('--lora_task_sampling', default='random', type=str,
                        choices=['random', 'weighted', 'cyclic'],
                        help='任务采样策略: random, weighted, 或 cyclic')
    parser.add_argument('--lora_task_weights', default=None, type=float, nargs=3,
                        help='加权采样的任务权重 (默认: None) [obj_weight, attr_weight, rel_weight]')
    
    return parser.parse_args()


def train_epoch(model, train_loader, criterion, optimizer, args, epoch, writer, scaler=None):
    """训练一个 epoch"""
    model.train()
    
    total_loss = 0
    total_cls_loss = 0
    total_attr_loss = 0
    total_rel_loss = 0
    
    # ===== Identity Bypass 调度 (jscc_joint 模式) =====
    # bypass_alpha = max(0, 1.0 - epoch * 0.2)
    # epoch 0: alpha=1.0 (100% fusion, 0% JSCC)
    # epoch 1: alpha=0.8 (80% fusion, 20% JSCC)
    # epoch 2: alpha=0.6
    # epoch 3: alpha=0.4
    # epoch 4: alpha=0.2
    # epoch 5+: alpha=0.0 (0% fusion, 100% JSCC)
    if args.mode == 'comm' and args.comm_training_stage == 'jscc_joint':
        bypass_alpha = max(0.0, 1.0 - epoch * 0.2)
        if is_main_process(args):
            print(f"[JSCC Joint] Epoch {epoch}: bypass_alpha = {bypass_alpha:.2f} "
                  f"({bypass_alpha*100:.0f}% fusion + {(1-bypass_alpha)*100:.0f}% JSCC)")
    else:
        bypass_alpha = 0.0  # 其他模式不使用 bypass
    
    # 分布式训练时，需要设置 sampler 的 epoch
    if args.distributed and hasattr(train_loader.sampler, 'set_epoch'):
        train_loader.sampler.set_epoch(epoch)
    
    # 只在主进程显示进度条
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.num_epochs} [Train]", 
                disable=not is_main_process(args))
    
    for batch_idx, batch in enumerate(pbar):
        # 将数据移动到设备
        device = next(model.parameters()).device
        
        # 获取原始模型（用于预分词）
        model_unwrapped = get_model_without_ddp(model)
        
        # 为新模型准备具有正确键名的批次字典
        model_batch = {}
        
        # 移动图像数据
        if 'img_data' in batch and batch['img_data'] is not None:
            model_batch['imgs'] = batch['img_data'].to(device)
        
        # 移动音频数据
        if 'audio_data' in batch and batch['audio_data'] is not None:
            model_batch['audios'] = batch['audio_data'].to(device)
        
        # 文本数据 - 对于 DataParallel，需要预分词为 Tensor
        if 'text_data' in batch and batch['text_data'] is not None:
            if args.multi_gpu:
                # DataParallel 模式：预分词文本为 Tensor，以便正确分割
                tokenized = model_unwrapped.text_encoder.tokenize(batch['text_data'])
                model_batch['texts'] = {
                    'input_ids': tokenized['input_ids'].to(device),
                    'attention_mask': tokenized['attention_mask'].to(device)
                }
            else:
                # 单卡或 DDP 模式：直接使用字符串列表
                model_batch['texts'] = batch['text_data']
        
        # 从统一的 GT 准备目标
        # 数据加载器返回扁平化格式：所有对象/三元组连接在一起
        # 我们需要将其转换为每个样本的格式 [B, N] 以进行损失计算
        
        # 获取批次大小
        batch_size = model_batch.get('imgs').size(0) if 'imgs' in model_batch else len(model_batch.get('texts', [])) if 'texts' in model_batch else model_batch.get('audios').size(0)
        N = args.n_facts
        
        # 获取扁平化数据
        all_objs_flat = batch['all_objs'].to(device)  # [total_objs]
        all_attrs_flat = batch['all_attrs'].to(device)  # [total_objs, max_attrs]
        all_triples_flat = batch['all_triples'].to(device)  # [total_triples, 3]
        obj_to_img = batch['all_obj_to_data']  # [total_objs]
        triple_to_img = batch['all_triple_to_data']  # [total_triples]
        
        # 初始化填充张量
        obj_labels = torch.zeros((batch_size, N), dtype=torch.long, device=device)  # 0 = No Object
        attr_labels = torch.zeros((batch_size, N, args.num_attributes), dtype=torch.float, device=device)
        num_objs = torch.zeros(batch_size, dtype=torch.long, device=device)
        
        # 为每个样本填充对象标签和属性
        for i in range(batch_size):
            # 获取此样本的对象
            img_obj_mask = (obj_to_img == i)
            img_obj_idxs = img_obj_mask.nonzero(as_tuple=False).view(-1)
            n_objs = len(img_obj_idxs)
            
            if n_objs > 0:
                # 限制最大 N 个事实
                n_objs = min(n_objs, N)
                num_objs[i] = n_objs
                
                # 复制对象标签
                obj_labels[i, :n_objs] = all_objs_flat[img_obj_idxs[:n_objs]]
                
                # 复制属性 (转换为多热格式)
                sample_attrs = all_attrs_flat[img_obj_idxs[:n_objs]]  # [n_objs, max_attrs]
                for j in range(n_objs):
                    attrs = sample_attrs[j]
                    valid_attrs = attrs[attrs >= 0]  # 过滤掉 -1 (填充)
                    if len(valid_attrs) > 0:
                        attr_labels[i, j, valid_attrs] = 1.0
        
        # 将三元组转换为具有本地索引的列表格式
        all_triples_list = []
        for i in range(batch_size):
            img_triple_mask = (triple_to_img == i)
            img_triple_idxs = img_triple_mask.nonzero(as_tuple=False).view(-1)
            
            if len(img_triple_idxs) > 0:
                img_triples = all_triples_flat[img_triple_idxs].clone()
                
                # 将全局对象索引转换为本地索引
                img_obj_mask = (obj_to_img == i)
                img_obj_idxs = img_obj_mask.nonzero(as_tuple=False).view(-1)
                
                if len(img_obj_idxs) > 0:
                    offset = img_obj_idxs[0].item()
                    img_triples[:, 0] -= offset  # subject
                    img_triples[:, 2] -= offset  # object
                    
                    # 过滤引用超出 N 的对象的三元组
                    valid_mask = (img_triples[:, 0] < N) & (img_triples[:, 2] < N) & \
                                 (img_triples[:, 0] >= 0) & (img_triples[:, 2] >= 0)
                    img_triples = img_triples[valid_mask]
                    
                    # 额外的安全检查：确保索引在 num_objs 范围内
                    if len(img_triples) > 0:
                        max_idx = img_triples[:, [0, 2]].max().item()
                        if max_idx >= num_objs[i]:
                            # 限制到有效范围
                            img_triples = img_triples[img_triples[:, 0] < num_objs[i]]
                            img_triples = img_triples[img_triples[:, 2] < num_objs[i]]
                
                all_triples_list.append(img_triples)
            else:
                all_triples_list.append(torch.zeros((0, 3), dtype=torch.long, device=device))
        
        targets = {
            'obj_labels': obj_labels,  # [B, N]
            'attr_labels': attr_labels,  # [B, N, num_attrs]
            'triples': all_triples_list,  # List of [M, 3]
            'num_objs': num_objs  # [B]
        }
        
        # 前向传播（使用混合精度）
        # 注意：模型通过 LoRA 自动生成所有 3 个任务特定的特征
        # 无需选择 task_id - 所有任务都并行处理
        amp_dtype = torch.bfloat16 if args.amp_dtype == 'bfloat16' else torch.float16
        with torch.amp.autocast('cuda', enabled=args.use_amp, dtype=amp_dtype):
            if args.mode == 'cv':
                # CV 模式：直接预测，无需通道
                predictions = model(model_batch, mode='cv')
            else:  # comm 模式
                # 通信模式：通过带噪声的通道 (O-A-R 分层传输)
                
                # ===== 1. 采样带宽模式 (BW) =====
                # BW 决定传输多少层数据（物理管道宽度）
                if args.bandwidth_mode == 'random':
                    import random
                    if args.bandwidth_weights:
                        bw_mode = random.choices(['low', 'mid', 'high'], weights=args.bandwidth_weights)[0]
                    else:
                        bw_mode = random.choice(['low', 'mid', 'high'])
                else:
                    bw_mode = args.bandwidth_mode
                
                # ===== 2. 采样信噪比 (SNR) - 与 BW 正交/独立 =====
                # SNR 决定传输过程中的噪声干扰程度
                if args.snr_mode == 'random':
                    import random
                    # 在 [snr_min, snr_max] 范围内均匀采样
                    snr_min = getattr(args, 'snr_min', 0.0)
                    snr_max = getattr(args, 'snr_max', 20.0)
                    snr_db = random.uniform(snr_min, snr_max)
                else:
                    snr_db = args.snr_db

                # ===== 3. 采样信道类型 - random 时每 batch 三选一(衰落鲁棒训练) =====
                if args.channel_type == 'random':
                    import random
                    ch_type = random.choice(['awgn', 'rayleigh', 'rician'])
                else:
                    ch_type = args.channel_type

                predictions = model(model_batch, mode='comm', snr_db=snr_db,
                                   bandwidth_mode=bw_mode, bypass_alpha=bypass_alpha,
                                   channel_type=ch_type, rician_k=args.rician_k,
                                   fading_block_len=args.fading_block_len)
            
            # 修复 DataParallel 输出
            predictions = fix_dataparallel_predictions(predictions, batch_size, args)
            
            # 修复 DataParallel 输出
            predictions = fix_dataparallel_predictions(predictions, batch_size, args)
            
            # 计算损失
            if args.mode == 'comm' and args.comm_training_stage == 'jscc_warmup':
                # ===== JSCC预热阶段: 重建Loss + 任务Loss =====
                # 关键：两个 Loss 都要根据 BW 模式动态计算！
                # 未传输的层 = 补零特征 = Head输出是"瞎猜" = 不应该参与 loss
                
                # 1. 重建 Loss (让 JSCC 学会压缩/解压缩)
                # 已经在 adaptive_jscc.compute_recon_loss 中根据 BW 动态计算
                recon_loss = predictions.get('recon_loss', torch.tensor(0.0, device=device))
                
                # 2. 任务 Loss (让 Heads 适应有损特征)
                # criterion 返回的 loss_dict 中包含 Tensor 形式的各任务 loss
                full_task_loss, loss_dict = criterion(predictions, targets)
                
                # 3. 根据 BW 模式调整 task_loss
                # 获取各任务的 Tensor loss (criterion 返回的是 Tensor)
                obj_loss = loss_dict.get('loss_obj', torch.tensor(0.0, device=device))
                rel_loss = loss_dict.get('loss_rel', torch.tensor(0.0, device=device))
                attr_loss = loss_dict.get('loss_attr', torch.tensor(0.0, device=device))
                
                # 确保是 Tensor
                if not isinstance(obj_loss, torch.Tensor):
                    obj_loss = torch.tensor(obj_loss, device=device, requires_grad=False)
                if not isinstance(rel_loss, torch.Tensor):
                    rel_loss = torch.tensor(rel_loss, device=device, requires_grad=False)
                if not isinstance(attr_loss, torch.Tensor):
                    attr_loss = torch.tensor(attr_loss, device=device, requires_grad=False)
                
                # 根据 BW 模式组合 task_loss
                # 优先级: obj > rel > attr (与信道传输一致)
                if bw_mode == 'low':
                    # 只传了 obj，只算 obj 的 task loss
                    task_loss = obj_loss
                    # DDP 兼容：用 0 乘截断梯度但保持计算图
                    task_loss = task_loss + 0.0 * (predictions['rel_logits'].sum() + predictions['attr_logits'].sum())
                elif bw_mode == 'mid':
                    # 传了 obj + rel，算这两个的 task loss
                    task_loss = obj_loss + rel_loss
                    task_loss = task_loss + 0.0 * predictions['attr_logits'].sum()
                else:  # 'high'
                    # 传了全部，算全部的 task loss
                    task_loss = full_task_loss
                
                # 4. 组合 Loss: 重建 + 任务 (任务损失加权重避免过大)
                task_loss_weight = getattr(args, 'task_loss_weight', 0.1)
                loss = recon_loss + task_loss_weight * task_loss
                
                # 更新 loss_dict (记录实际参与计算的 loss)
                loss_dict['recon_loss'] = recon_loss.item() if isinstance(recon_loss, torch.Tensor) else recon_loss
                loss_dict['task_loss'] = task_loss.item() if isinstance(task_loss, torch.Tensor) else task_loss
                loss_dict['task_loss_weighted'] = (task_loss_weight * task_loss).item() if isinstance(task_loss, torch.Tensor) else task_loss_weight * task_loss
                loss_dict['bw_mode'] = bw_mode
            elif args.mode == 'comm' and args.comm_training_stage == 'jscc_joint':
                # JSCC Joint 阶段：仅使用任务 Loss，不用重建 Loss
                loss, loss_dict = criterion(predictions, targets)
            else:
                # 正常训练：使用任务损失
                loss, loss_dict = criterion(predictions, targets)
        
        # 反向传播（使用混合精度）
        optimizer.zero_grad(set_to_none=True)
        if args.use_amp and scaler is not None:
            # AMP 模式：使用 GradScaler
            scaler.scale(loss).backward()
            
            # 梯度裁剪（需要先 unscale）
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            
            # 更新权重
            scaler.step(optimizer)
            scaler.update()
        else:
            # 标准 FP32 模式
            loss.backward()
            
            # 梯度裁剪
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            
            # 更新权重
            optimizer.step()
        
        # 累加损失
        total_loss += loss.item()
        total_cls_loss += loss_dict.get('loss_obj', 0).item() if isinstance(loss_dict.get('loss_obj', 0), torch.Tensor) else loss_dict.get('loss_obj', 0)
        total_attr_loss += loss_dict.get('loss_attr', 0).item() if isinstance(loss_dict.get('loss_attr', 0), torch.Tensor) else loss_dict.get('loss_attr', 0)
        total_rel_loss += loss_dict.get('loss_rel', 0).item() if isinstance(loss_dict.get('loss_rel', 0), torch.Tensor) else loss_dict.get('loss_rel', 0)
        
        # 更新进度条（只在主进程）
        if args.mode == 'comm' and args.comm_training_stage == 'jscc_warmup':
            # JSCC预热阶段：显示重建Loss + 任务Loss
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'recon': f"{loss_dict.get('recon_loss', 0):.4f}",
                'task': f"{loss_dict.get('task_loss', 0):.4f}",
                'bw': bw_mode[:1].upper(),  # L/M/H
            })
        elif args.mode == 'comm' and args.comm_training_stage == 'jscc_joint':
            # JSCC Joint 阶段：显示任务损失 + bypass_alpha
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'cls': f"{loss_dict.get('loss_obj', 0):.4f}" if isinstance(loss_dict.get('loss_obj', 0), torch.Tensor) else "0.0000",
                'bypass': f"{bypass_alpha:.1f}"
            })
        else:
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'cls': f"{loss_dict.get('loss_obj', 0):.4f}" if isinstance(loss_dict.get('loss_obj', 0), torch.Tensor) else "0.0000",
                'attr': f"{loss_dict.get('loss_attr', 0):.4f}" if isinstance(loss_dict.get('loss_attr', 0), torch.Tensor) else "0.0000",
                'rel': f"{loss_dict.get('loss_rel', 0):.4f}" if isinstance(loss_dict.get('loss_rel', 0), torch.Tensor) else "0.0000"
            })
        
        # 记录到 tensorboard（只在主进程）
        if is_main_process(args) and writer is not None:
            # 使用基于样本数的 global_step，确保多卡训练时步数连续
            # 分布式训练时，len(train_loader) 会变为 total_batches / world_size
            # 所以需要乘以 world_size 来获得真实的全局步数
            samples_per_step = args.batch_size * args.world_size
            batches_per_epoch = len(train_loader) * args.world_size  # 实际的总 batch 数
            global_step = epoch * batches_per_epoch + batch_idx * args.world_size
            writer.add_scalar('Train/Loss', loss.item(), global_step)
            if args.mode == 'comm' and args.comm_training_stage == 'jscc_warmup':
                # JSCC warmup: 记录 recon_loss, task_loss 和各任务 loss
                writer.add_scalar('Train/Recon_Loss', loss_dict.get('recon_loss', 0), global_step)
                writer.add_scalar('Train/Task_Loss', loss_dict.get('task_loss', 0), global_step)
                # 各任务 loss (根据 BW 模式，未传输的任务 loss 可能为 0)
                obj_loss_val = loss_dict.get('loss_obj', 0)
                if isinstance(obj_loss_val, torch.Tensor):
                    obj_loss_val = obj_loss_val.item()
                rel_loss_val = loss_dict.get('loss_rel', 0)
                if isinstance(rel_loss_val, torch.Tensor):
                    rel_loss_val = rel_loss_val.item()
                attr_loss_val = loss_dict.get('loss_attr', 0)
                if isinstance(attr_loss_val, torch.Tensor):
                    attr_loss_val = attr_loss_val.item()
                writer.add_scalar('Train/Loss_Obj', obj_loss_val, global_step)
                writer.add_scalar('Train/Loss_Rel', rel_loss_val, global_step)
                writer.add_scalar('Train/Loss_Attr', attr_loss_val, global_step)
            else:
                writer.add_scalar('Train/Loss_Obj', loss_dict.get('loss_obj', 0), global_step)
                writer.add_scalar('Train/Loss_Attr', loss_dict.get('loss_attr', 0), global_step)
                writer.add_scalar('Train/Loss_Rel', loss_dict.get('loss_rel', 0), global_step)
    
    # 返回平均损失
    num_batches = len(train_loader)
    return {
        'loss': total_loss / num_batches,
        'loss_cls': total_cls_loss / num_batches,
        'loss_attr': total_attr_loss / num_batches,
        'loss_rel': total_rel_loss / num_batches
    }


def validate(model, val_loader, criterion, args, epoch, writer, checkpoint_prefix, folder_name):
    """验证模型"""
    model.eval()
    
    total_loss = 0
    total_cls_loss = 0
    total_attr_loss = 0
    total_rel_loss = 0
    
    # 收集所有预测和目标以计算指标
    all_predictions = []
    all_targets = []
    all_batches = []  # 存储原始批次数据以便可视化
    
    # 只在主进程显示进度条
    pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.num_epochs} [Val]",
                disable=not is_main_process(args))
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(pbar):
            if batch_idx >= 10 and epoch == -1:
                break  # 限制验证为 10 个批次以加快速度
            # 将数据移动到设备
            device = next(model.parameters()).device
            
            # 获取原始模型（用于预分词）
            model_unwrapped = get_model_without_ddp(model)
            
            # 准备具有正确键名的批次字典
            model_batch = {}
            
            if 'img_data' in batch and batch['img_data'] is not None:
                model_batch['imgs'] = batch['img_data'].to(device)
            
            if 'audio_data' in batch and batch['audio_data'] is not None:
                model_batch['audios'] = batch['audio_data'].to(device)
            
            # 文本数据 - 对于 DataParallel，需要预分词为 Tensor
            if 'text_data' in batch and batch['text_data'] is not None:
                if args.multi_gpu:
                    # DataParallel 模式：预分词文本为 Tensor，以便正确分割
                    tokenized = model_unwrapped.text_encoder.tokenize(batch['text_data'])
                    model_batch['texts'] = {
                        'input_ids': tokenized['input_ids'].to(device),
                        'attention_mask': tokenized['attention_mask'].to(device)
                    }
                else:
                    # 单卡或 DDP 模式：直接使用字符串列表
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
            
            # 前向传播（使用混合精度）
            # 模型会自动生成所有 3 个任务特定的特征
            amp_dtype = torch.bfloat16 if args.amp_dtype == 'bfloat16' else torch.float16
            with torch.amp.autocast('cuda', enabled=args.use_amp, dtype=amp_dtype):
                if args.mode == 'cv':
                    predictions = model(model_batch, mode='cv')
                else:  # comm 模式
                    # 验证时使用 high 带宽模式以获得完整性能评估
                    # channel_type=random 时验证固定用 rayleigh(衰落更具代表性)
                    val_ch_type = 'rayleigh' if args.channel_type == 'random' else args.channel_type
                    predictions = model(model_batch, mode='comm', snr_db=args.snr_db, bandwidth_mode='high',
                                       channel_type=val_ch_type, rician_k=args.rician_k,
                                       fading_block_len=args.fading_block_len)
                
                # 修复 DataParallel 输出
                predictions = fix_dataparallel_predictions(predictions, batch_size, args)
            
            # 计算损失
            loss, loss_dict = criterion(predictions, targets)
            
            # 累加损失
            total_loss += loss.item()
            total_cls_loss += loss_dict.get('loss_obj', 0).item() if isinstance(loss_dict.get('loss_obj', 0), torch.Tensor) else 0
            total_attr_loss += loss_dict.get('loss_attr', 0).item() if isinstance(loss_dict.get('loss_attr', 0), torch.Tensor) else 0
            total_rel_loss += loss_dict.get('loss_rel', 0).item() if isinstance(loss_dict.get('loss_rel', 0), torch.Tensor) else 0
            
            # 准备预测和目标以计算指标
            # 转换预测格式
            pred_obj_logits = predictions['obj_logits']  # [B, N, C]
            pred_obj_probs = torch.softmax(pred_obj_logits, dim=-1)  # [B, N, C]
            
            # 对于指标计算，我们需要：
            # 1. pred_obj_labels: 预测的前景类别（从前景类中argmax，不包括背景）
            # 2. pred_obj_scores: 用于排序的置信度分数
            # 
            # 关键修改：pred_obj_labels 只从前景类（1~C-1）中选择
            # 这样才能与 pred_obj_scores 一致
            fg_probs = pred_obj_probs[:, :, 1:]  # [B, N, C-1] 排除类别0（背景）
            pred_obj_scores, fg_labels = torch.max(fg_probs, dim=-1)  # [B, N]
            pred_obj_labels = fg_labels + 1  # 加1还原到原始类别索引（因为排除了背景类0）
            
            pred_attr_probs = torch.sigmoid(predictions['attr_logits'])  # [B, N, A]
            
            # 转换关系预测（rel_pairs 现在是每个样本的列表）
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
                'obj_labels': pred_obj_labels,
                'obj_scores': pred_obj_scores,
                'attr_probs': pred_attr_probs,
                'rel_labels': padded_rel_labels,
                'rel_scores': padded_rel_scores,
                'rel_triplets': padded_rel_triplets,
                'num_relations': args.num_relations
            }
            
            batch_target = {
                'obj_labels': obj_labels,
                'attr_labels': attr_labels,
                'rel_labels': target_rel_labels,
                'rel_triplets': target_rel_triplets
            }
            
            all_predictions.append(batch_pred)
            all_targets.append(batch_target)
            all_batches.append(batch)  # 保存原始批次以进行可视化
            # 更新进度条
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'cls': f"{loss_dict.get('loss_obj', 0):.4f}" if isinstance(loss_dict.get('loss_obj', 0), torch.Tensor) else "0.0000",
                'attr': f"{loss_dict.get('loss_attr', 0):.4f}" if isinstance(loss_dict.get('loss_attr', 0), torch.Tensor) else "0.0000",
                'rel': f"{loss_dict.get('loss_rel', 0):.4f}" if isinstance(loss_dict.get('loss_rel', 0), torch.Tensor) else "0.0000"
            })
    
    # 计算平均损失
    num_batches = len(val_loader)
    avg_losses = {
        'loss': total_loss / num_batches,
        'loss_cls': total_cls_loss / num_batches,
        'loss_attr': total_attr_loss / num_batches,
        'loss_rel': total_rel_loss / num_batches
    }

    # 可视化：从验证集中随机选择 5 个样本（只在主进程进行）
    if is_main_process(args) and not getattr(args, 'no_vis', False):
        visualize_predictions(val_loader, all_predictions, all_targets, all_batches, args, epoch, writer, checkpoint_prefix, folder_name)
    
    # 分布式训练时同步所有进程（确保可视化完成后再继续，避免 NCCL 超时）
    if args.distributed:
        dist.barrier()
    
    # if epoch == -1:
    #     return avg_losses  # 仅进行可视化以加快速度
    
    # 计算评估指标：逐批计算以避免 OOM（只在主进程打印）
    print_on_main("\nComputing evaluation metrics...", args)
    
    all_metrics = {
        # 对象指标 - 使用更小的 K 值（更接近实际 GT 数量）
        'obj_recall@5': [],
        'obj_recall@10': [],
        'obj_recall@20': [],
        'obj_precision@5': [],
        'obj_precision@10': [],
        'obj_precision@20': [],
        'obj_f1@5': [],
        'obj_f1@10': [],
        'obj_f1@20': [],
        # 属性指标（分类指标）
        'attr_accuracy': [],
        'attr_precision': [],
        'attr_recall': [],
        'attr_f1': [],
        # 关系指标
        'rel_recall@10': [],
        'rel_recall@15': [],
        'rel_recall@20': [],
        'rel_recall@50': [],
        'rel_mrecall@10': [],
        'rel_mrecall@15': [],
        'rel_mrecall@20': [],
        'rel_mrecall@50': [],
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
    
    # 计算每个批次的指标（对象使用 5/10/20，关系使用 50/100）
    for pred, target in zip(all_predictions, all_targets):
        batch_metrics = compute_metrics(pred, target, k_list=[5, 10, 20, 50, 100])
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
    
    # 将损失记录到 tensorboard（只在主进程）
    if is_main_process(args) and writer is not None:
        writer.add_scalar('Val/Loss', avg_losses['loss'], epoch)
        writer.add_scalar('Val/Loss_Obj', avg_losses['loss_cls'], epoch)
        writer.add_scalar('Val/Loss_Attr', avg_losses['loss_attr'], epoch)
        writer.add_scalar('Val/Loss_Rel', avg_losses['loss_rel'], epoch)
        
        # 将指标记录到 tensorboard
        for metric_name, metric_value in final_metrics.items():
            writer.add_scalar(f'Val/Metrics/{metric_name}', metric_value, epoch)
    
    # 打印指标（只在主进程）
    if is_main_process(args):
        print("\nEvaluation Metrics:")
        print(f"  [统计] 平均每样本 GT 对象数量: {avg_gt_objs:.1f} (预测 top-K 为 50)")
        for metric_name, metric_value in final_metrics.items():
            print(f"  {metric_name}: {metric_value:.4f}")
    
    avg_losses['metrics'] = final_metrics
    return avg_losses


def save_checkpoint(model, optimizer, epoch, args, filename, folder_name):
    """保存训练检查点（支持 DDP）"""
    # 获取原始模型（不带 DDP 包装）
    model_to_save = get_model_without_ddp(model)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model_to_save.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'args': vars(args)
    }
    
    # 使用 folder_name 子目录 (包含 config 前缀)
    checkpoint_subdir = os.path.join(args.checkpoint_dir, folder_name)
    os.makedirs(checkpoint_subdir, exist_ok=True)
    filepath = os.path.join(checkpoint_subdir, filename)
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def find_latest_checkpoint(checkpoint_dir, prefix=None):
    """在目录中查找最新的检查点"""
    if not os.path.exists(checkpoint_dir):
        return None
    
    checkpoint_files = []
    for f in os.listdir(checkpoint_dir):
        if f.endswith('.pt'):
            # 如果指定了前缀，则只考虑具有该前缀的文件
            if prefix and not f.startswith(prefix):
                continue
            filepath = os.path.join(checkpoint_dir, f)
            if os.path.isfile(filepath):
                checkpoint_files.append(filepath)
    
    if not checkpoint_files:
        return None
    
    # 按修改时间排序，返回最新的文件
    latest_checkpoint = max(checkpoint_files, key=os.path.getmtime)
    return latest_checkpoint


def load_checkpoint(model, optimizer, checkpoint_path, device='cpu', current_config=None):
    """加载检查点（支持 DDP、LoRA 模型转换、以及从旧信道模块到 AdaptiveJSCC 的迁移）
    
    支持的迁移场景:
    1. 非 LoRA → LoRA 模型
    2. 旧信道模块 (compressor/channel/decoder) → AdaptiveJSCC
    3. 训练配置切换（不同config从头训练）
    4. 正常恢复训练
    
    返回:
        tuple: (epoch, is_new_stage) - epoch 为检查点的 epoch，is_new_stage 表示是否为新训练阶段
    """
    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 获取原始模型（不带 DDP 包装）
    model_to_load = get_model_without_ddp(model)
    
    # 获取当前模型的 state_dict 键
    current_state_dict = model_to_load.state_dict()
    loaded_state_dict = checkpoint['model_state_dict']
    
    # 检查模型结构差异
    has_lora_in_model = any('.original.' in k or '.lora_A.' in k for k in current_state_dict.keys())
    has_lora_in_checkpoint = any('.original.' in k or '.lora_A.' in k for k in loaded_state_dict.keys())
    
    # 检查是否从旧信道模块迁移到 AdaptiveJSCC
    has_old_channel_in_ckpt = any(k.startswith(('compressor.', 'channel.', 'decoder.')) for k in loaded_state_dict.keys())
    has_adaptive_jscc_in_model = any(k.startswith('adaptive_jscc.') for k in current_state_dict.keys())
    has_adaptive_jscc_in_ckpt = any(k.startswith('adaptive_jscc.') for k in loaded_state_dict.keys())
    
    is_new_stage = False  # 标记是否为新训练阶段
    is_channel_migration = has_old_channel_in_ckpt and has_adaptive_jscc_in_model and not has_adaptive_jscc_in_ckpt
    
    # 通过checkpoint文件夹名检测配置是否切换
    # 路径格式: checkpoints/20260206-1209_cv_lora_16/xxx.pt
    # 提取文件夹名中的配置部分 (如 cv_lora_16 -> cv_lora, cv_joint, comm 等)
    is_config_switch = False
    if current_config:
        # 获取 checkpoint 所在的文件夹名
        checkpoint_dir = os.path.basename(os.path.dirname(checkpoint_path))
        # 提取日期时间后的配置部分 (格式: YYYYMMDD-HHMM_config_name)
        if '_' in checkpoint_dir:
            checkpoint_config_full = '_'.join(checkpoint_dir.split('_')[1:])  # cv_lora_16, cv_joint 等
            # 去掉可能的数字后缀 (如 cv_lora_16 -> cv_lora)
            checkpoint_config = checkpoint_config_full.rsplit('_', 1)[0] if checkpoint_config_full.rsplit('_', 1)[-1].isdigit() else checkpoint_config_full
            
            if checkpoint_config != current_config:
                print(f"  检测到训练配置切换: {checkpoint_config} -> {current_config}")
                print(f"  (checkpoint 文件夹: {checkpoint_dir})")
                print("  将保留模型参数，作为新训练阶段从 epoch 0 开始")
                is_config_switch = True
                is_new_stage = True
    
    if is_channel_migration:
        print("  检测到从旧信道模块 (compressor/channel/decoder) 迁移到 AdaptiveJSCC...")
        print("  将保留编码器、融合器、Head 参数，信道模块将重新初始化")
        is_new_stage = True
    
    if has_lora_in_model and not has_lora_in_checkpoint:
        print("  检测到从非 LoRA checkpoint 加载到 LoRA 模型，进行键名转换...")
        is_new_stage = True
    
    if is_new_stage:
        print("  这是新的训练阶段，epoch 将从 0 开始")
    
    # 旧信道模块的前缀（需要跳过）
    old_channel_prefixes = ('compressor.', 'channel.', 'decoder.')
    
    # 构建新的 state_dict
    new_state_dict = {}
    loaded_keys = []
    skipped_keys = []
    shape_mismatch_keys = []
    
    for key, value in loaded_state_dict.items():
        # 跳过旧的信道模块参数
        if is_channel_migration and key.startswith(old_channel_prefixes):
            skipped_keys.append(key)
            continue
        
        # 尝试直接匹配
        if key in current_state_dict:
            if value.shape == current_state_dict[key].shape:
                new_state_dict[key] = value
                loaded_keys.append(key)
            else:
                shape_mismatch_keys.append((key, value.shape, current_state_dict[key].shape))
                skipped_keys.append(key)
        elif has_lora_in_model and not has_lora_in_checkpoint:
            # 尝试转换为 LoRA 格式：xxx.weight -> xxx.original.weight
            new_key = None
            if '.weight' in key:
                new_key = key.replace('.weight', '.original.weight')
            elif '.bias' in key:
                new_key = key.replace('.bias', '.original.bias')
            
            if new_key and new_key in current_state_dict:
                if value.shape == current_state_dict[new_key].shape:
                    new_state_dict[new_key] = value
                    loaded_keys.append(f"{key} -> {new_key}")
                else:
                    shape_mismatch_keys.append((key, value.shape, current_state_dict[new_key].shape))
                    skipped_keys.append(key)
            else:
                skipped_keys.append(key)
        else:
            skipped_keys.append(key)
    
    # 统计新模型中缺失的参数
    missing_keys = [k for k in current_state_dict.keys() if k not in new_state_dict]
    
    # 打印加载统计
    print(f"\n  参数加载统计:")
    print(f"    ✓ 成功加载: {len(loaded_keys)} 个参数")
    print(f"    ✗ 跳过: {len(skipped_keys)} 个参数")
    print(f"    ◆ 新增 (随机初始化): {len(missing_keys)} 个参数")
    
    if shape_mismatch_keys:
        print(f"\n  形状不匹配的参数:")
        for key, ckpt_shape, model_shape in shape_mismatch_keys[:5]:
            print(f"    {key}: ckpt {ckpt_shape} vs model {model_shape}")
        if len(shape_mismatch_keys) > 5:
            print(f"    ... 还有 {len(shape_mismatch_keys) - 5} 个")
    
    # 按组件统计
    components = ['img_encoder', 'text_encoder', 'audio_encoder', 'fusion', 
                  'object_head', 'attribute_head', 'relation_head', 'adaptive_jscc']
    print(f"\n  按组件统计:")
    for comp in components:
        loaded_count = sum(1 for k in loaded_keys if comp + '.' in k)
        skipped_count = sum(1 for k in skipped_keys if k.startswith(comp + '.'))
        missing_count = sum(1 for k in missing_keys if k.startswith(comp + '.'))
        if loaded_count > 0 or missing_count > 0:
            status = "✓" if loaded_count > 0 else ("◆ 新增" if missing_count > 0 else "")
            print(f"    {comp:20s}: 加载 {loaded_count:3d}, 跳过 {skipped_count:3d}, 新增 {missing_count:3d}  {status}")
    
    # 使用 strict=False 加载
    model_to_load.load_state_dict(new_state_dict, strict=False)
    
    if is_new_stage:
        print(f"\n  LoRA/AdaptiveJSCC 等新参数保持初始值（将从头训练）")
    
    # 对于新训练阶段，不加载优化器状态
    if optimizer is not None and not is_new_stage:
        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print("  优化器状态已加载")
        except Exception as e:
            print(f"  警告: 无法加载优化器状态 ({e})，将使用新的优化器状态")
    elif is_new_stage:
        print("  跳过加载优化器状态（新训练阶段）")
    
    epoch = checkpoint['epoch']
    
    if is_new_stage:
        print(f"\n  原 checkpoint epoch: {epoch}，新阶段将从 epoch 0 开始")
        return 0, True
    else:
        print(f"\nResumed from epoch {epoch}")
        return epoch, False


def main():
    """主训练函数"""
    args = get_args()
    
    # ========== 加载配置文件 ==========
    if args.config:
        config_path = args.config
        if not os.path.isabs(config_path):
            # 相对路径时，从项目根目录的 configs 文件夹查找
            config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', config_path)
            if not config_path.endswith('.yaml'):
                config_path += '.yaml'
        
        if os.path.exists(config_path):
            print(f"\n=== 加载配置文件: {config_path} ===")
            config = load_config_yaml(config_path)
            if 'description' in config:
                print(f"配置描述: {config['description']}")
            args = apply_config_to_args(args, config)
        else:
            print(f"警告: 配置文件不存在: {config_path}")
    
    # ========== CUDA 初始化检查 ==========
    print(f"\n=== CUDA 环境检查 ===")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device count: {torch.cuda.device_count()}")
        print(f"Current CUDA device: {torch.cuda.current_device()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("WARNING: CUDA not available, falling back to CPU")
    
    # ========== 多卡训练设置 ==========
    # 优先使用 DataParallel（兼容性好，单进程多GPU）
    if args.multi_gpu:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available, cannot use multi-GPU training")
        
        # 解析 GPU IDs
        if args.gpu_ids:
            gpu_ids = [int(x) for x in args.gpu_ids.split(',')]
        else:
            gpu_ids = list(range(torch.cuda.device_count()))
        
        args.distributed = False  # DataParallel 不是分布式
        args.rank = 0
        
        # 显式设置 CUDA 设备并初始化
        torch.cuda.set_device(gpu_ids[0])
        device = torch.device(f'cuda:{gpu_ids[0]}')
        
        print(f"Using DataParallel on GPUs: {gpu_ids}")
        print(f"Primary device: {device}")
    elif args.distributed:
        # DDP 分布式训练（需要 torchrun）
        local_rank, rank, world_size = setup_distributed(args)
        args.rank = rank
        device = torch.device(f'cuda:{local_rank}')
        torch.cuda.set_device(device)
        print_on_main(f"分布式训练: world_size={world_size}, rank={rank}, local_rank={local_rank}", args)
    else:
        # 单卡训练
        args.rank = 0
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Using device: {device}")
    
    # 构建数据加载器
    print("\n=== 构建数据加载器 ===")
    vocab, train_dset, val_dset = build_vg_dsets(args)
    
    # 获取数据中的实际词汇表大小
    actual_num_classes = len(vocab['object_idx_to_name'])
    actual_num_attributes = len(vocab['attribute_idx_to_name'])
    actual_num_relations = len(vocab['pred_idx_to_name'])
    
    print(f"词汇表大小: 类别={actual_num_classes}, 属性={actual_num_attributes}, 关系={actual_num_relations}")
    
    # 更新 args 中的实际大小
    args.num_classes = actual_num_classes
    args.num_attributes = actual_num_attributes
    args.num_relations = actual_num_relations
    
    # 创建数据加载器（带分布式采样器）
    if args.distributed:
        train_sampler = DistributedSampler(train_dset, num_replicas=world_size, rank=rank, shuffle=True)
        val_sampler = DistributedSampler(val_dset, num_replicas=world_size, rank=rank, shuffle=False)
    else:
        train_sampler = None
        val_sampler = None
    
    train_loader = DataLoader(
        train_dset,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        num_workers=args.loader_num_workers,
        collate_fn=vg_collate_fn,
        sampler=train_sampler,
        pin_memory=True,
        drop_last=True  # 分布式训练时丢弃最后不完整的批次
    )
    
    val_loader = DataLoader(
        val_dset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.loader_num_workers,
        collate_fn=vg_collate_fn,
        sampler=val_sampler,
        pin_memory=True
    )
    
    print_on_main(f"训练批次: {len(train_loader)}", args)
    print_on_main(f"验证批次: {len(val_loader)}", args)
    
    # 构建配置
    print_on_main("\n=== 构建配置 ===", args)
    
    # 创建一个简单的配置对象
    class SimpleConfig:
        pass
    
    config = SimpleConfig()
    config.d_model = args.d_model
    config.n_facts = args.n_facts
    config.d_compress = args.d_compress
    config.snr_db = args.snr_db
    config.disable_noise = args.disable_noise  # 调试开关
    # 信道类型在 forward 时按 batch 显式传入(random 需逐 batch 采样);
    # 构建模型时用一个具体类型(random→awgn)避免 __init__ 收到非法值
    config.channel_type = 'awgn' if args.channel_type == 'random' else args.channel_type
    config.rician_k = args.rician_k
    config.fading_block_len = args.fading_block_len
    config.priority_order = args.priority_order
    config.img_backbone = args.img_backbone
    config.img_pretrained = True
    config.freeze_img_backbone = args.freeze_img_backbone
    config.text_model = args.text_model
    config.freeze_bert_layers = args.freeze_bert_layers
    config.text_drop_prob = args.text_drop_prob  # Text Modality Dropout 概率
    config.num_decoder_layers = args.num_decoder_layers
    config.nhead = args.nhead
    config.dim_feedforward = args.dim_feedforward
    config.use_connectivity_pruning = args.use_connectivity_pruning
    config.top_k_pairs = args.top_k_pairs
    config.max_relation_pairs = args.max_relation_pairs
    
    print_on_main(f"Model config: n_facts={config.n_facts}, d_model={config.d_model}, d_compress={config.d_compress}", args)
    if args.text_drop_prob > 0:
        print_on_main(f"Text Modality Dropout: 启用 (text_drop_prob={args.text_drop_prob})", args)
    if args.mode == 'comm':
        print_on_main(f"Communication config: snr_db={args.snr_db}, bandwidth_mode={args.bandwidth_mode}", args)
        if args.disable_noise:
            print_on_main(f"  [调试] 信道噪声已关闭!", args)
        if args.bandwidth_mode == 'random' and args.bandwidth_weights:
            print_on_main(f"  bandwidth_weights: low={args.bandwidth_weights[0]}, mid={args.bandwidth_weights[1]}, high={args.bandwidth_weights[2]}", args)
    
    # 构建模型
    print_on_main(f"\n=== 构建模型 (mode={args.mode}) ===", args)
    model = MultimodalSemanticComm(config, vocab).to(device)
    
    # 统计 LoRA 注入前的参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print_on_main(f"总参数数量: {total_params:,}", args)
    print_on_main(f"可训练参数数量: {trainable_params:,}", args)
    
    # ========== 根据训练阶段冻结模块 ==========
    if args.training_stage == 'object_only':
        print_on_main(f"\n=== 训练阶段: 仅训练 Object 头 ===", args)
        print_on_main("  冻结 Attribute Head...", args)
        for param in model.attribute_head.parameters():
            param.requires_grad = False
        print_on_main("  冻结 Relation Head...", args)
        for param in model.relation_head.parameters():
            param.requires_grad = False
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print_on_main(f"  可训练参数数量: {trainable_params:,}", args)
    elif args.training_stage == 'object_attr':
        print_on_main(f"\n=== 训练阶段: 训练 Object + Attribute 头 ===", args)
        print_on_main("  冻结 Relation Head...", args)
        for param in model.relation_head.parameters():
            param.requires_grad = False
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print_on_main(f"  可训练参数数量: {trainable_params:,}", args)
    elif args.training_stage == 'relation_only':
        print_on_main(f"\n=== 训练阶段: 仅训练 Relation 头 ===", args)
        print_on_main("  冻结 Object Head...", args)
        for param in model.object_head.parameters():
            param.requires_grad = False
        print_on_main("  冻结 Attribute Head...", args)
        for param in model.attribute_head.parameters():
            param.requires_grad = False
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print_on_main(f"  可训练参数数量: {trainable_params:,}", args)
    else:
        print_on_main(f"\n=== 训练阶段: 全部模块 ===", args)
    
    # ========== 多任务 LoRA 注入 ==========
    if args.use_lora:
        print_on_main(f"\n=== 注入多任务 LoRA ===", args)
        print_on_main(f"  LoRA 配置:", args)
        print_on_main(f"    - 任务: ['obj', 'attr', 'rel']", args)
        print_on_main(f"    - Rank: {args.lora_rank}", args)
        print_on_main(f"    - Alpha: {args.lora_alpha}", args)
        print_on_main(f"    - Dropout: {args.lora_dropout}", args)
        print_on_main(f"    - 目标模块: {args.lora_target_modules if args.lora_target_modules else '所有 Linear/Conv2d'}", args)
        print_on_main(f"    - 训练阶段: {args.lora_training_stage}", args)
        print_on_main(f"    - 任务采样: {args.lora_task_sampling}", args)
        print_on_main(f"    - 注入策略: 模块化 (仅编码器 + 融合)", args)
        
        # 注入 LoRA 到特定模块 (编码器 + 融合)
        tasks = ['obj', 'attr', 'rel']
        num_injected = 0
        
        print_on_main("\n  注入 LoRA 到图像编码器...", args)
        num_img = inject_lora(
            model.img_encoder,
            tasks=tasks,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            target_modules=args.lora_target_modules,
            freeze_original=False,
            verbose=False
        )
        num_injected += num_img
        print_on_main(f"    → {num_img} layers injected", args)
        
        print_on_main("  注入 LoRA 到文本编码器...", args)
        num_text = inject_lora(
            model.text_encoder,
            tasks=tasks,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            target_modules=args.lora_target_modules,
            freeze_original=False,
            verbose=False
        )
        num_injected += num_text
        print_on_main(f"    → {num_text} layers injected", args)
        
        print_on_main("  注入 LoRA 到音频编码器...", args)
        num_audio = inject_lora(
            model.audio_encoder,
            tasks=tasks,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            target_modules=args.lora_target_modules,
            freeze_original=False,
            verbose=False
        )
        num_injected += num_audio
        print_on_main(f"    → {num_audio} layers injected", args)
        
        print_on_main("  注入 LoRA 到融合模块...", args)
        num_fusion = inject_lora(
            model.fusion,
            tasks=tasks,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            target_modules=args.lora_target_modules,
            freeze_original=False,
            verbose=False
        )
        num_injected += num_fusion
        print_on_main(f"    → {num_fusion} layers injected", args)
        
        print_on_main(f"\n  Total layers injected: {num_injected}", args)
        print_on_main(f"    - 图像编码器: {num_img}", args)
        print_on_main(f"    - 文本编码器: {num_text}", args)
        print_on_main(f"    - 音频编码器: {num_audio}", args)
        print_on_main(f"    - 融合模块: {num_fusion}", args)
        print_on_main(f"  预测头 (对象/属性/关系): 未注入", args)
        
        # 打印 LoRA 信息（只在主进程）
        if is_main_process(args):
            print("\n  LoRA 参数统计:")
            print_lora_info(model)
        
        # 设置 LoRA 训练阶段
        if args.lora_training_stage == 'finetune':
            print_on_main("\n  LoRA 训练阶段: FINETUNE (冻结backbone原始权重，训练LoRA + 三个heads)", args)
            # 冻结注入模块中的原始权重（backbone）
            freeze_original_weights(model.img_encoder)
            freeze_original_weights(model.text_encoder)
            freeze_original_weights(model.audio_encoder)
            freeze_original_weights(model.fusion)
            # 三个 head (object/attribute/relation) 保持可训练
        elif args.lora_training_stage == 'joint':
            print_on_main("\n  LoRA 训练阶段: JOINT (解冻所有权重，低学习率联合微调)", args)
            # 解冻原始权重以进行联合训练
            unfreeze_original_weights(model.img_encoder)
            unfreeze_original_weights(model.text_encoder)
            unfreeze_original_weights(model.audio_encoder)
            unfreeze_original_weights(model.fusion)
        
        # 将模型移动到设备上以确保 LoRA 层在 GPU 上
        print_on_main("\n  将 LoRA 层移动到设备...", args)
        model = model.to(device)
    
    # ========== 多卡包装模型 ==========
    if args.multi_gpu:
        print(f"\n=== 使用 DataParallel 包装模型 (GPUs: {gpu_ids}) ===")
        model = nn.DataParallel(model, device_ids=gpu_ids)
        model = model.to(device)
    elif args.distributed:
        print_on_main(f"\n=== 使用 DDP 包装模型 (local_rank={local_rank}) ===", args)
        # 确保所有进程的模型参数一致
        for param in model.parameters():
            param.data = param.data.contiguous()
        model = DDP(
            model, 
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=args.find_unused_parameters
        )
    
    # ========== CV 模式下冻结信道模块 ==========
    # CV 模式下即使加载了含有 adaptive_jscc 的检查点，也必须冻结信道模块
    # 防止 CV 训练时意外更新 JSCC 参数
    if args.mode == 'cv':
        model_without_ddp = get_model_without_ddp(model)
        if hasattr(model_without_ddp, 'adaptive_jscc') and model_without_ddp.adaptive_jscc is not None:
            print_on_main("\n=== CV 模式: 冻结 AdaptiveJSCC 模块 ===", args)
            jscc_param_count = 0
            for param in model_without_ddp.adaptive_jscc.parameters():
                param.requires_grad = False
                jscc_param_count += param.numel()
            print_on_main(f"  已冻结 AdaptiveJSCC 参数: {jscc_param_count:,}", args)
            print_on_main(f"  原因: CV 模式专注于视觉语义学习，信道模块不参与训练", args)

        # E4-N 消融: 在 lora joint 解冻全部后, 额外重新冻结 backbone, 仅训 fusion(含 N 个 query)+heads
        # 目的: 隔离 N 的影响(不重训 backbone)并加速; fusion 解冻使 reinit 的 fact_queries/decoder 可重适应新 N
        if getattr(args, 'nsweep_freeze_backbone', False):
            print_on_main("\n=== E4-N 消融: 冻结 backbone, 仅训 fusion(query)+heads ===", args)
            frozen = 0
            for enc in [model_without_ddp.img_encoder, model_without_ddp.text_encoder,
                        model_without_ddp.audio_encoder]:
                for param in enc.parameters():
                    if param.requires_grad:
                        param.requires_grad = False
                        frozen += param.numel()
            trainable = sum(p.numel() for p in model_without_ddp.parameters() if p.requires_grad)
            print_on_main(f"  已冻结 backbone 参数: {frozen:,}", args)
            print_on_main(f"  剩余可训练(fusion+heads): {trainable:,}", args)

    # ========== 通信模式训练阶段设置 ==========
    if args.mode == 'comm':
        model_without_ddp = get_model_without_ddp(model)
        
        if args.comm_training_stage == 'jscc_warmup':
            # 第一阶段：JSCC预热 + Heads 域适应
            # 冻结：Backbone, LoRA, Fusion (特征提取器，不能破坏)
            # 训练：AdaptiveJSCC (JSCC Encoder + Decoder) + 3个 Heads
            # 差分学习率：JSCC 用正常 lr, Heads 用 lr * head_lr_scale
            print_on_main("\n" + "="*60, args)
            print_on_main("=== 通信训练阶段: JSCC预热 (jscc_warmup) ===", args)
            print_on_main("="*60, args)
            print_on_main("  目的: 让JSCC学会重建特征，同时让Heads适应有损特征", args)
            print_on_main("  冻结: Backbone, LoRA, Fusion (特征提取器)", args)
            print_on_main("  训练: AdaptiveJSCC + Object/Attribute/Relation Heads", args)
            print_on_main(f"  差分学习率: JSCC={args.lr}, Heads={args.lr * args.head_lr_scale}", args)
            print_on_main("  损失: 重建Loss + 任务Loss (根据带宽模式动态计算)", args)
            
            # 冻结编码器 backbone
            for param in model_without_ddp.img_encoder.parameters():
                param.requires_grad = False
            for param in model_without_ddp.text_encoder.parameters():
                param.requires_grad = False
            for param in model_without_ddp.audio_encoder.parameters():
                param.requires_grad = False
            
            # 冻结融合模块
            for param in model_without_ddp.fusion.parameters():
                param.requires_grad = False
            
            # 解冻三个Heads (低学习率做域适应)
            for param in model_without_ddp.object_head.parameters():
                param.requires_grad = True
            for param in model_without_ddp.attribute_head.parameters():
                param.requires_grad = True
            for param in model_without_ddp.relation_head.parameters():
                param.requires_grad = True
            
            # 确保 AdaptiveJSCC 可训练
            for param in model_without_ddp.adaptive_jscc.parameters():
                param.requires_grad = True
            
            jscc_params = sum(p.numel() for p in model_without_ddp.adaptive_jscc.parameters() if p.requires_grad)
            head_params = sum(p.numel() for p in model_without_ddp.object_head.parameters() if p.requires_grad) + \
                          sum(p.numel() for p in model_without_ddp.attribute_head.parameters() if p.requires_grad) + \
                          sum(p.numel() for p in model_without_ddp.relation_head.parameters() if p.requires_grad)
            print_on_main(f"  AdaptiveJSCC 参数: {jscc_params:,}", args)
            print_on_main(f"  Heads 参数: {head_params:,} (低学习率域适应)", args)
            print_on_main(f"  总可训练参数: {jscc_params + head_params:,}", args)
            
        elif args.comm_training_stage == 'joint_finetune':
            # 第二阶段：联合微调
            # 冻结：Backbone, LoRA (已经训练好的特征提取器)
            # 训练：AdaptiveJSCC + 3个Heads
            print_on_main("\n" + "="*60, args)
            print_on_main("=== 通信训练阶段: 联合微调 (joint_finetune) ===", args)
            print_on_main("="*60, args)
            print_on_main("  目的: 让Heads学会抗噪，让JSCC学会挑重点传", args)
            print_on_main("  冻结: Backbone, LoRA (特征提取器，防止破坏语义)", args)
            print_on_main("  训练: AdaptiveJSCC + Object/Attribute/Relation Heads", args)
            print_on_main("  损失: 任务Loss (OAR分类损失)", args)
            
            # 冻结编码器 backbone 的原始权重 (保留 LoRA 冻结状态)
            # 注意：如果使用 LoRA，原始权重已经在 LoRA 注入时被冻结
            # 这里额外确保没有 LoRA 的情况下也冻结
            if not args.use_lora:
                for param in model_without_ddp.img_encoder.parameters():
                    param.requires_grad = False
                for param in model_without_ddp.text_encoder.parameters():
                    param.requires_grad = False
                for param in model_without_ddp.audio_encoder.parameters():
                    param.requires_grad = False
                for param in model_without_ddp.fusion.parameters():
                    param.requires_grad = False
            
            # 确保 AdaptiveJSCC 可训练
            for param in model_without_ddp.adaptive_jscc.parameters():
                param.requires_grad = True
            
            # 确保三个Heads可训练
            for param in model_without_ddp.object_head.parameters():
                param.requires_grad = True
            for param in model_without_ddp.attribute_head.parameters():
                param.requires_grad = True
            for param in model_without_ddp.relation_head.parameters():
                param.requires_grad = True
            
            # 统计可训练参数
            jscc_params = sum(p.numel() for p in model_without_ddp.adaptive_jscc.parameters() if p.requires_grad)
            head_params = sum(p.numel() for p in model_without_ddp.object_head.parameters() if p.requires_grad) + \
                          sum(p.numel() for p in model_without_ddp.attribute_head.parameters() if p.requires_grad) + \
                          sum(p.numel() for p in model_without_ddp.relation_head.parameters() if p.requires_grad)
            print_on_main(f"  AdaptiveJSCC 参数: {jscc_params:,}", args)
            print_on_main(f"  Heads 参数: {head_params:,}", args)
            print_on_main(f"  总可训练参数: {jscc_params + head_params:,}", args)
        
        elif args.comm_training_stage == 'jscc_joint':
            # ===== 新策略: JSCC Joint Training (跳过 Warmup) =====
            # 直接让下游任务 (Heads) 来教 JSCC 怎么压缩
            print_on_main("\n" + "="*60, args)
            print_on_main("=== 通信训练阶段: JSCC Joint Training (jscc_joint) ===", args)
            print_on_main("="*60, args)
            print_on_main("  策略: 用任务 Loss 端到端训练，不纠结重建误差", args)
            print_on_main("  冻结: Backbone + LoRA (高质量特征来源)", args)
            print_on_main("  训练: JSCC + Object/Attribute/Relation Heads", args)
            print_on_main("  损失: 纯任务 Loss (无 recon_loss)", args)
            print_on_main("  旁路: Identity Bypass 逐渐从 100%→0%", args)
            
            # 冻结 Backbone (编码器的原始权重)
            for param in model_without_ddp.img_encoder.parameters():
                param.requires_grad = False
            for param in model_without_ddp.text_encoder.parameters():
                param.requires_grad = False
            for param in model_without_ddp.audio_encoder.parameters():
                param.requires_grad = False
            
            # 冻结融合模块
            for param in model_without_ddp.fusion.parameters():
                param.requires_grad = False
            
            # 如果使用 LoRA，确保 LoRA 参数也冻结（已经训练好了）
            if args.use_lora:
                from model.lora.layers import MultiTaskLoRALinear
                for module in model_without_ddp.modules():
                    if isinstance(module, MultiTaskLoRALinear):
                        for param in module.parameters():
                            param.requires_grad = False
            
            # 解冻 AdaptiveJSCC
            for param in model_without_ddp.adaptive_jscc.parameters():
                param.requires_grad = True
            
            # 解冻三个 Heads
            for param in model_without_ddp.object_head.parameters():
                param.requires_grad = True
            for param in model_without_ddp.attribute_head.parameters():
                param.requires_grad = True
            for param in model_without_ddp.relation_head.parameters():
                param.requires_grad = True
            
            # 统计可训练参数
            jscc_params = sum(p.numel() for p in model_without_ddp.adaptive_jscc.parameters() if p.requires_grad)
            head_params = sum(p.numel() for p in model_without_ddp.object_head.parameters() if p.requires_grad) + \
                          sum(p.numel() for p in model_without_ddp.attribute_head.parameters() if p.requires_grad) + \
                          sum(p.numel() for p in model_without_ddp.relation_head.parameters() if p.requires_grad)
            print_on_main(f"  AdaptiveJSCC 参数: {jscc_params:,}", args)
            print_on_main(f"  Heads 参数: {head_params:,}", args)
            print_on_main(f"  总可训练参数: {jscc_params + head_params:,}", args)
    
    # 根据训练阶段设置损失权重
    lambda_obj = args.lambda_cls
    lambda_attr = args.lambda_attr
    lambda_rel = args.lambda_rel
    
    if args.training_stage == 'object_only':
        lambda_attr = 0.0
        lambda_rel = 0.0
        print(f"\n=== 损失权重 (object_only): obj={lambda_obj}, attr={lambda_attr}, rel={lambda_rel} ===")
    elif args.training_stage == 'object_attr':
        lambda_rel = 0.0
        print(f"\n=== 损失权重 (object_attr): obj={lambda_obj}, attr={lambda_attr}, rel={lambda_rel} ===")
    elif args.training_stage == 'relation_only':
        lambda_obj = 0.0
        lambda_attr = 0.0
        print_on_main(f"\n=== 损失权重 (relation_only): obj={lambda_obj}, attr={lambda_attr}, rel={lambda_rel} ===", args)
    else:
        print_on_main(f"\n=== 损失权重 (all): obj={lambda_obj}, attr={lambda_attr}, rel={lambda_rel} ===", args)
    
    # 构建损失函数 (使用 HungarianMatcher 的新架构)
    criterion = MultiTaskLoss(
        num_classes=args.num_classes,
        num_attributes=args.num_attributes,
        lambda_obj=lambda_obj,
        lambda_attr=lambda_attr,
        lambda_rel=lambda_rel,
        use_focal=True,  # 使用 Focal Loss 进行对象分类
        use_hungarian=True  # 使用 Hungarian 匹配
    )
    
    # 构建优化器（使用原始模型参数）
    model_without_ddp = get_model_without_ddp(model)
    if args.mode == 'comm':
        # 通信模式：根据训练阶段设置优化器（优先级最高）
        model_without_ddp = get_model_without_ddp(model)
        
        if args.comm_training_stage == 'jscc_warmup':
            # ===== JSCC预热阶段: 差分学习率 =====
            # JSCC: 正常学习率 (“新来的”，需要大步快跑)
            # Heads: 低学习率 (“老专家”，只需适应新环境，防止灭绝性遗忘)
            print_on_main("\n=== 为 JSCC + Heads 创建优化器 (JSCC预热，差分学习率) ===", args)
            
            jscc_params = [p for p in model_without_ddp.adaptive_jscc.parameters() if p.requires_grad]
            head_params = [p for p in model_without_ddp.object_head.parameters() if p.requires_grad] + \
                          [p for p in model_without_ddp.attribute_head.parameters() if p.requires_grad] + \
                          [p for p in model_without_ddp.relation_head.parameters() if p.requires_grad]
            
            # Heads 学习率 = JSCC 学习率 * head_lr_scale (默认 1/10)
            head_lr = args.lr * args.head_lr_scale
            
            param_groups = [
                {'params': jscc_params, 'lr': args.lr, 'weight_decay': 0.0},  # JSCC: 正常 lr, 无 weight_decay
                {'params': head_params, 'lr': head_lr, 'weight_decay': args.weight_decay},  # Heads: 低 lr
            ]
            
            optimizer = optim.AdamW(param_groups)
            
            jscc_param_count = sum(p.numel() for p in jscc_params)
            head_param_count = sum(p.numel() for p in head_params)
            print_on_main(f"  AdaptiveJSCC: {jscc_param_count:,} 参数 (lr={args.lr}, weight_decay=0)", args)
            print_on_main(f"  Heads: {head_param_count:,} 参数 (lr={head_lr}, scale={args.head_lr_scale})", args)
            print_on_main(f"  总计: {jscc_param_count + head_param_count:,} 个可训练参数", args)
        elif args.comm_training_stage == 'jscc_joint':
            # ===== JSCC Joint 阶段：优化 AdaptiveJSCC + 三个 Heads =====
            print_on_main("\n=== 为 JSCC + Heads 创建优化器 (JSCC Joint) ===", args)
            jscc_params = [p for p in model_without_ddp.adaptive_jscc.parameters() if p.requires_grad]
            obj_head_params = [p for p in model_without_ddp.object_head.parameters() if p.requires_grad]
            other_head_params = [p for p in model_without_ddp.attribute_head.parameters() if p.requires_grad] + \
                                [p for p in model_without_ddp.relation_head.parameters() if p.requires_grad]
            
            # 分层学习率
            obj_head_lr = args.lr * args.obj_head_lr_scale
            param_groups = [
                {'params': jscc_params, 'lr': args.lr, 'weight_decay': 0.0},  # JSCC 不要 weight_decay
                {'params': other_head_params, 'lr': args.lr},
                {'params': obj_head_params, 'lr': obj_head_lr},
            ]
            optimizer = optim.AdamW(
                param_groups,
                weight_decay=args.weight_decay
            )
            jscc_param_count = sum(p.numel() for p in jscc_params)
            obj_head_param_count = sum(p.numel() for p in obj_head_params)
            other_head_param_count = sum(p.numel() for p in other_head_params)
            print_on_main(f"  AdaptiveJSCC 参数: {jscc_param_count:,} (lr={args.lr}, weight_decay=0)", args)
            print_on_main(f"  Attr/Rel Head 参数: {other_head_param_count:,} (lr={args.lr})", args)
            print_on_main(f"  Object Head 参数: {obj_head_param_count:,} (lr={obj_head_lr}, scale={args.obj_head_lr_scale})", args)
            print_on_main(f"  总计 {jscc_param_count + obj_head_param_count + other_head_param_count:,} 个可训练参数", args)
        else:
            # joint_finetune 阶段：优化 AdaptiveJSCC + 三个 Heads
            print_on_main("\n=== 为 AdaptiveJSCC + Heads 创建优化器 (联合微调) ===", args)
            jscc_params = [p for p in model_without_ddp.adaptive_jscc.parameters() if p.requires_grad]
            obj_head_params = [p for p in model_without_ddp.object_head.parameters() if p.requires_grad]
            other_head_params = [p for p in model_without_ddp.attribute_head.parameters() if p.requires_grad] + \
                                [p for p in model_without_ddp.relation_head.parameters() if p.requires_grad]
            
            # 分层学习率
            obj_head_lr = args.lr * args.obj_head_lr_scale
            param_groups = [
                {'params': jscc_params, 'lr': args.lr, 'weight_decay': 0.0},  # JSCC不要weight_decay
                {'params': other_head_params, 'lr': args.lr},
                {'params': obj_head_params, 'lr': obj_head_lr},
            ]
            optimizer = optim.AdamW(
                param_groups,
                weight_decay=args.weight_decay
            )
            jscc_param_count = sum(p.numel() for p in jscc_params)
            obj_head_param_count = sum(p.numel() for p in obj_head_params)
            other_head_param_count = sum(p.numel() for p in other_head_params)
            print_on_main(f"  AdaptiveJSCC 参数: {jscc_param_count:,} (lr={args.lr}, weight_decay=0)", args)
            print_on_main(f"  Attr/Rel Head 参数: {other_head_param_count:,} (lr={args.lr})", args)
            print_on_main(f"  Object Head 参数: {obj_head_param_count:,} (lr={obj_head_lr}, scale={args.obj_head_lr_scale})", args)
            print_on_main(f"  总计 {jscc_param_count + obj_head_param_count + other_head_param_count:,} 个可训练参数", args)
    elif args.use_lora and args.lora_training_stage == 'finetune':
        # LoRA 微调模式：优化 LoRA 参数 + 三个 head 参数（分层学习率）
        print_on_main("\n=== 为 LoRA + 三个 Heads 创建优化器（分层学习率） ===", args)
        lora_params = get_lora_parameters(model_without_ddp)
        obj_head_params = list(model_without_ddp.object_head.parameters())
        other_head_params = list(model_without_ddp.attribute_head.parameters()) + \
                            list(model_without_ddp.relation_head.parameters())
        
        # 分层学习率：object head 使用较低学习率
        obj_head_lr = args.lr * args.obj_head_lr_scale
        param_groups = [
            {'params': lora_params, 'lr': args.lr},
            {'params': other_head_params, 'lr': args.lr},
            {'params': obj_head_params, 'lr': obj_head_lr},
        ]
        optimizer = optim.AdamW(
            param_groups,
            weight_decay=args.weight_decay
        )
        lora_param_count = sum(p.numel() for p in lora_params)
        obj_head_param_count = sum(p.numel() for p in obj_head_params)
        other_head_param_count = sum(p.numel() for p in other_head_params)
        print_on_main(f"  LoRA 参数: {lora_param_count:,} (lr={args.lr})", args)
        print_on_main(f"  Attr/Rel Head 参数: {other_head_param_count:,} (lr={args.lr})", args)
        print_on_main(f"  Object Head 参数: {obj_head_param_count:,} (lr={obj_head_lr}, scale={args.obj_head_lr_scale})", args)
        print_on_main(f"  总计 {lora_param_count + obj_head_param_count + other_head_param_count:,} 个可训练参数", args)
    else:
        # CV 模式（非 LoRA）：优化所有可训练参数
        # 根据 training_stage，部分 head 可能已被冻结
        print_on_main("\n=== 为所有可训练参数创建优化器 ===", args)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.AdamW(
            trainable_params,
            lr=args.lr,
            weight_decay=args.weight_decay
        )
        trainable_count = sum(p.numel() for p in trainable_params)
        print_on_main(f"  可训练参数: {trainable_count:,} (lr={args.lr})", args)
    
    # 设置 tensorboard（只在主进程创建 writer）
    import time
    daytime = time.strftime("%Y%m%d-%H%M")
    
    # 从配置文件名提取模式后缀 (如 cv_lora, comm 等)
    config_suffix = ""
    if args.config:
        # 提取配置文件名（不含路径和扩展名）
        config_name = os.path.basename(args.config)
        if config_name.endswith('.yaml'):
            config_name = config_name[:-5]
        config_suffix = "_" + config_name
    
    # 文件夹名: daytime + config_suffix (如 20260127-1959_cv_lora)
    folder_name = f"{daytime}{config_suffix}"
    
    log_name = f"{args.mode}_size{args.image_size[0]}_lr{args.lr}_bs{args.batch_size}"
    if args.mode == 'comm':
        log_name += f"_snr{args.snr_db}_{args.comm_training_stage}"
    if args.use_lora:
        log_name += f"_lora{args.lora_rank}_{args.lora_training_stage}"
    
    # 只在主进程创建 tensorboard writer
    writer = None
    if is_main_process(args):
        writer = SummaryWriter(os.path.join(args.log_dir, folder_name, log_name))
        print(f"\n=== 本次训练输出目录 ===")
        print(f"  Checkpoints: {os.path.join(args.checkpoint_dir, folder_name)}/")
        print(f"  Logs: {os.path.join(args.log_dir, folder_name, log_name)}/")
        print(f"  Runs: runs/{folder_name}/{log_name}/")
    
    # 设置 checkpoint 前缀以区分不同的运行
    checkpoint_prefix = log_name
    
    # 初始化混合精度训练 Scaler
    scaler = None
    if args.use_amp:
        # BFloat16 模式下 GradScaler 可能不需要，但为了兼容性保留
        scaler = GradScaler(enabled=(args.amp_dtype == 'float16'))
        print_on_main(f"\n=== 混合精度训练 (AMP) 已启用 ===", args)
        dtype_name = "BFloat16 (BF16)" if args.amp_dtype == 'bfloat16' else "Float16 (FP16)"
        print_on_main(f"  数据类型: {dtype_name}", args)
        print_on_main(f"  预期速度提升: 1.5-3x", args)
        if args.amp_dtype == 'bfloat16':
            print_on_main(f"  BF16优势: 更大动态范围，更稳定，A800原生优化", args)
        else:
            print_on_main(f"  GradScaler 已初始化，自动处理梯度缩放", args)
    
    # 加载 checkpoint 如果是恢复训练
    start_epoch = args.start_epoch  # 使用用户指定的起始epoch
    checkpoint_to_load = None
    
    if args.resume:
        # 手动恢复: 使用指定的 checkpoint 路径
        checkpoint_to_load = args.resume
        print_on_main(f"\n手动恢复模式: 从 {checkpoint_to_load} 加载", args)
    elif args.auto_resume:
        # 自动恢复: 查找具有匹配前缀的最新 checkpoint
        checkpoint_to_load = find_latest_checkpoint(args.checkpoint_dir, prefix=checkpoint_prefix)
        if checkpoint_to_load:
            print_on_main(f"\n自动恢复模式: 找到最新的 checkpoint {checkpoint_to_load}", args)
        else:
            print_on_main(f"\n自动恢复模式: 未找到具有前缀 '{checkpoint_prefix}' 的 checkpoint，从头开始训练", args)
    else:
        if start_epoch > 0:
            print_on_main(f"\n从第 {start_epoch} 轮开始训练 (无checkpoint)", args)
        else:
            print_on_main("\n从头开始训练 (无恢复)", args)
    
    if checkpoint_to_load:
        checkpoint_epoch, is_new_stage = load_checkpoint(
            model, optimizer, checkpoint_to_load, 
            device=device, 
            current_config=args.config
        )
        if is_new_stage:
            # 新训练阶段（如从非 LoRA 加载到 LoRA），从 epoch 0 开始
            start_epoch = 0
            print_on_main(f"  新训练阶段，从 epoch 1 开始", args)
        elif args.force_start_epoch:
            print_on_main(f"  强制使用指定的起始epoch: {start_epoch} (checkpoint中的epoch: {checkpoint_epoch})", args)
        else:
            start_epoch = checkpoint_epoch + 1
            print_on_main(f"  从checkpoint的下一轮开始: {start_epoch}", args)
    
    # 仅评估模式
    if args.eval_only:
        print_on_main("\n=== 评估模式 ===", args)
        val_losses = validate(model, val_loader, criterion, args, 0, writer, checkpoint_prefix, folder_name)
        if is_main_process(args):
            print(f"\n验证结果:")
            print(f"  Loss: {val_losses['loss']:.4f}")
            print(f"  Cls Loss: {val_losses['loss_cls']:.4f}")
            print(f"  Attr Loss: {val_losses['loss_attr']:.4f}")
            print(f"  Rel Loss: {val_losses['loss_rel']:.4f}")
        cleanup_distributed()
        exit(0)
    
    # 训练循环
    print_on_main(f"\n=== 开始训练 ({args.mode} 模式) ===", args)
    total_epochs = args.num_epochs
    
    if is_main_process(args):
        if args.use_lora:
            print(f"LoRA 训练策略:")
            print(f"  阶段: {args.lora_training_stage}")
            print(f"  任务采样: {args.lora_task_sampling}")
        else:
            print(f"标准多任务训练")
        
        print(f"总训练轮数: {total_epochs}")
        print(f"学习率: {args.lr}")
        print(f"批量大小: {args.batch_size}")
        if args.distributed:
            print(f"有效批量大小: {args.batch_size * world_size} (每GPU {args.batch_size} x {world_size} GPUs)")
        if args.mode == 'comm':
            print(f"SNR: {args.snr_db} dB")
        print()
    
    best_val_loss = float('inf')
    best_rel_recall = 0.0
    best_obj_f1 = 0.0  # 用于保存最佳模型的指标
    
    # 初始评估 (训练前)
    print_on_main("\n=== 初始评估 (第 0 轮) ===", args)
    initial_val_losses = validate(model, val_loader, criterion, args, -1, writer, checkpoint_prefix, folder_name)
    
    # 分布式训练时同步所有进程
    if args.distributed:
        dist.barrier()
    
    for epoch in range(start_epoch, total_epochs):
        # 训练
        train_losses = train_epoch(model, train_loader, criterion, optimizer, args, epoch, writer, scaler)
        
        # 分布式训练时同步所有进程
        if args.distributed:
            dist.barrier()
        
        # 验证
        val_losses = validate(model, val_loader, criterion, args, epoch, writer, checkpoint_prefix, folder_name)
        
        # 打印轮次总结（只在主进程）
        if is_main_process(args):
            print(f"\n第 {epoch+1}/{total_epochs} 轮总结:")
            print(f"  训练 - Loss: {train_losses['loss']:.4f}, Cls: {train_losses['loss_cls']:.4f}, "
                  f"Attr: {train_losses['loss_attr']:.4f}, Rel: {train_losses['loss_rel']:.4f}")
            print(f"  验证 - Loss: {val_losses['loss']:.4f}, Cls: {val_losses['loss_cls']:.4f}, "
                  f"Attr: {val_losses['loss_attr']:.4f}, Rel: {val_losses['loss_rel']:.4f}")
            
            # 打印关键指标
            if 'metrics' in val_losses:
                metrics = val_losses['metrics']
                current_rel_recall = metrics.get('rel_recall@50', 0)
                current_rel_mrecall = metrics.get('rel_mrecall@50', 0)
                print(f"  对象指标 - R@20: {metrics.get('obj_recall@20', 0):.4f}, "
                      f"P@20: {metrics.get('obj_precision@20', 0):.4f}, "
                      f"F1@20: {metrics.get('obj_f1@20', 0):.4f}")
                print(f"  属性指标 - mAP: {metrics.get('attr_map', 0):.4f}, "
                      f"F1: {metrics.get('attr_f1', 0):.4f}")
                print(f"  关系指标 - R@50: {current_rel_recall:.4f}, "
                      f"mR@50: {current_rel_mrecall:.4f}")
                print(f"  图指标   - GED: {metrics.get('graph_edit_distance', 0):.4f}")
                
                # 跟踪最佳关系召回率
                if current_rel_recall > best_rel_recall:
                    best_rel_recall = current_rel_recall
        
        # 保存检查点（只在主进程）
        if is_main_process(args) and (epoch + 1) % args.save_every == 0:
            save_checkpoint(model, optimizer, epoch, args, f"{checkpoint_prefix}_checkpoint_epoch_{epoch+1}.pt", folder_name)
        
        # 保存最佳模型（根据训练阶段选择不同的指标，只在主进程）
        if is_main_process(args) and 'metrics' in val_losses:
            metrics = val_losses['metrics']
            save_best = False
            metric_name = ""
            metric_value = 0.0
            
            if args.training_stage == 'object_only':
                # 仅训练对象时，使用对象F1@20
                metric_value = metrics.get('obj_f1@20', 0)
                metric_name = 'obj_f1@20'
                if metric_value > best_obj_f1:
                    best_obj_f1 = metric_value
                    save_best = True
            elif args.training_stage == 'object_attr':
                # 训练对象+属性时，使用对象F1和属性mAP的平均
                obj_f1 = metrics.get('obj_f1@20', 0)
                attr_map = metrics.get('attr_map', 0)
                metric_value = (obj_f1 + attr_map) / 2
                metric_name = 'avg(obj_f1@20,attr_map)'
                if metric_value > best_obj_f1:  # 复用变量
                    best_obj_f1 = metric_value
                    save_best = True
            elif args.training_stage == 'relation_only':
                # 仅训练关系时，使用关系recall@50
                metric_value = metrics.get('rel_recall@50', 0)
                metric_name = 'rel_recall@50'
                if metric_value > best_rel_recall:
                    best_rel_recall = metric_value
                    save_best = True
            else:  # 'all' - 全部训练
                # 综合指标：对象F1、属性mAP、关系recall的加权平均
                obj_f1 = metrics.get('obj_f1@20', 0)
                attr_map = metrics.get('attr_map', 0)
                rel_recall = metrics.get('rel_recall@50', 0)
                metric_value = 0.4 * obj_f1 + 0.2 * attr_map + 0.4 * rel_recall
                metric_name = 'weighted_avg'
                if metric_value > best_obj_f1:  # 复用变量
                    best_obj_f1 = metric_value
                    save_best = True
            
            if save_best:
                save_checkpoint(model, optimizer, epoch, args, f"{checkpoint_prefix}_best_model.pt", folder_name)
                print(f"  → 新的最佳模型已保存 ({metric_name}={metric_value:.4f})")
        
        # 同时跟踪最佳loss（仅用于记录）
        if val_losses['loss'] < best_val_loss:
            best_val_loss = val_losses['loss']
        
        if is_main_process(args):
            print()
        
        # 分布式训练时同步所有进程
        if args.distributed:
            dist.barrier()
    
    # 保存最终模型（只在主进程）
    if is_main_process(args):
        save_checkpoint(model, optimizer, args.num_epochs - 1, args, f"{checkpoint_prefix}_final_model.pt", folder_name)
        
        if writer is not None:
            writer.close()
        print("\n=== 训练完成 ===")
        print(f"最佳验证损失: {best_val_loss:.4f}")
        print(f"检查点已保存到: {os.path.join(args.checkpoint_dir, folder_name)}/")
        print(f"日志已保存到: {os.path.join(args.log_dir, folder_name, log_name)}/")
        print(f"可视化已保存到: runs/{folder_name}/{log_name}/")
    
    # 清理分布式训练环境
    cleanup_distributed()


def main_worker(local_rank, args):
    """每个 GPU 进程的入口函数（用于 spawn 方式）"""
    args.local_rank = local_rank
    args.rank = local_rank
    main()


if __name__ == '__main__':
    args = get_args()
    
    if args.distributed and 'RANK' not in os.environ:
        # 使用 spawn 方式启动多进程（不依赖 torchrun）
        # 用法: python scripts/train.py --distributed --world_size 4 ...
        print(f"使用 spawn 方式启动 {args.world_size} 个进程...")
        os.environ['MASTER_ADDR'] = args.master_addr
        os.environ['MASTER_PORT'] = args.master_port
        mp.spawn(main_worker, nprocs=args.world_size, args=(args,))
    else:
        # 单卡训练 或 torchrun 启动的多卡训练
        main()