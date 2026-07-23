import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.nn as nn

def setup_distributed(args):
    """初始化分布式训练环境"""
    if args.distributed:
        # 检查 CUDA 是否可用
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available. Distributed training requires CUDA.")
        
        # 尝试从环境变量获取分布式参数（由 torchrun 设置）
        if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
            args.rank = int(os.environ['RANK'])
            args.world_size = int(os.environ['WORLD_SIZE'])
            args.local_rank = int(os.environ.get('LOCAL_RANK', 0))
        elif 'SLURM_PROCID' in os.environ:
            # SLURM 集群支持
            args.rank = int(os.environ['SLURM_PROCID'])
            args.local_rank = args.rank % torch.cuda.device_count()
        else:
            # 手动设置单机多卡
            if args.local_rank == -1:
                args.local_rank = 0
            args.rank = args.local_rank
        
        # 确保 local_rank 有效
        num_gpus = torch.cuda.device_count()
        if args.local_rank >= num_gpus:
            raise RuntimeError(f"local_rank ({args.local_rank}) >= num_gpus ({num_gpus})")
        
        # 先设置当前进程使用的 GPU
        torch.cuda.set_device(args.local_rank)
        
        # 初始化进程组，指定 device_id 消除警告
        if not dist.is_initialized():
            # 设置环境变量（如果未设置）
            if 'MASTER_ADDR' not in os.environ:
                os.environ['MASTER_ADDR'] = args.master_addr
            if 'MASTER_PORT' not in os.environ:
                os.environ['MASTER_PORT'] = args.master_port
            
            dist.init_process_group(
                backend=args.dist_backend,
                init_method='env://',
                world_size=args.world_size,
                rank=args.rank,
                device_id=torch.device(f'cuda:{args.local_rank}')
            )
        
        # 同步所有进程
        dist.barrier()
        
        return args.local_rank, args.rank, args.world_size
    else:
        # 非分布式模式
        return 0, 0, 1


def cleanup_distributed():
    """清理分布式训练环境"""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(args):
    """判断是否为主进程（rank 0）"""
    if args.distributed:
        return args.rank == 0
    return True


def print_on_main(msg, args):
    """仅在主进程打印信息"""
    if is_main_process(args):
        print(msg)


def get_model_for_training(model, args, device):
    """根据是否分布式训练来包装模型"""
    model = model.to(device)
    
    if args.distributed:
        # 使用 DDP 包装模型
        model = DDP(
            model, 
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            find_unused_parameters=args.find_unused_parameters
        )
    
    return model


def get_model_without_ddp(model):
    """获取不带 DDP/DataParallel 包装的原始模型"""
    if isinstance(model, (DDP, nn.DataParallel)):
        return model.module
    return model


def reduce_tensor(tensor, args):
    """在所有进程间聚合张量（求和）"""
    if not args.distributed:
        return tensor
    
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    return rt


def reduce_tensor_mean(tensor, args):
    """在所有进程间聚合张量（求平均）"""
    if not args.distributed:
        return tensor
    
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= args.world_size
    return rt


def fix_dataparallel_predictions(predictions, batch_size, args):
    """
    修复 DataParallel 输出中的 rel_pairs 列表。
    DataParallel 会将各 GPU 的输出列表简单拼接，但我们需要的是按 batch 组织的列表。
    
    参数:
        predictions: 模型输出字典
        batch_size: 原始 batch 大小
        args: 参数
        
    返回:
        修复后的 predictions
    """
    if not args.multi_gpu:
        return predictions
    
    # rel_pairs 在 DataParallel 下可能被错误处理
    # 原本应该是 List[Tensor]，长度为 B
    # DataParallel 可能将多个 GPU 的列表拼接
    if 'rel_pairs' in predictions:
        rel_pairs = predictions['rel_pairs']
        rel_logits = predictions['rel_logits']
        
        # 检查 rel_pairs 长度是否匹配 batch_size
        if isinstance(rel_pairs, list) and len(rel_pairs) != batch_size:
            # DataParallel 合并了多个 GPU 的列表，需要重新组织
            # rel_logits 的 batch 维度是正确的
            actual_batch_size = rel_logits.shape[0]
            
            if len(rel_pairs) > actual_batch_size:
                # 截取正确数量
                predictions['rel_pairs'] = rel_pairs[:actual_batch_size]
            elif len(rel_pairs) < actual_batch_size:
                # 填充空的 pairs
                device = rel_logits.device
                while len(rel_pairs) < actual_batch_size:
                    rel_pairs.append(torch.zeros((0, 2), dtype=torch.long, device=device))
                predictions['rel_pairs'] = rel_pairs
    
    return predictions

