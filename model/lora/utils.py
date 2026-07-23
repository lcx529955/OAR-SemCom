"""
注入多任务LoRA的实用函数
"""

import torch
import torch.nn as nn
from .layers import MultiTaskLoRALinear, MultiTaskLoRAConv2d


def inject_lora(model, tasks, rank=8, alpha=16, dropout=0.1, 
                target_modules=None, freeze_original=False, verbose=True):
    """
    递归地将多任务 LoRA 注入模型
    
    替换 nn.Linear 和 nn.Conv2d 层为它们的 LoRA 包装版本。
    
    参数:
        model: nn.Module, 要注入 LoRA 的模型
        tasks: List[str], 任务标识符 (例如 ['obj', 'attr', 'rel'])
        rank: int, LoRA 秩 (默认: 8)
        alpha: float, LoRA 缩放因子 (默认: 16)
        dropout: float, LoRA 分支的 dropout 比例 (默认: 0.1)
        target_modules: List[str] 或 None, 如果指定，则仅注入名称包含这些字符串的模块 (例如 ['query', 'value'])
        freeze_original: bool, 是否冻结原始层权重 (默认: False)
        verbose: bool, 是否打印注入信息 (默认: True)
    
    返回:
        int, 注入的层数
    """
    injection_count = 0
    
    # 递归地替换层
    for name, module in model.named_children():
        # 检查是否应注入此模块
        if target_modules is not None:
            should_inject = any(target in name for target in target_modules)
        else:
            should_inject = True
        
        if should_inject:
            # 替换 Linear 层
            if isinstance(module, nn.Linear):
                lora_layer = MultiTaskLoRALinear(
                    module, tasks, rank=rank, alpha=alpha, dropout=dropout
                )
                setattr(model, name, lora_layer)
                injection_count += 1
                if verbose:
                    print(f"  [LoRA] 注入到 Linear: {name} ({module.in_features} -> {module.out_features})")
            
            # 替换 Conv2d 层
            elif isinstance(module, nn.Conv2d):
                lora_layer = MultiTaskLoRAConv2d(
                    module, tasks, rank=rank, alpha=alpha, dropout=dropout
                )
                setattr(model, name, lora_layer)
                injection_count += 1
                if verbose:
                    print(f"  [LoRA] 注入到 Conv2d: {name} ({module.in_channels} -> {module.out_channels})")
        
        # 递归地处理子模块
        child_count = inject_lora(
            module, tasks, rank, alpha, dropout, 
            target_modules, freeze_original=False, verbose=verbose
        )
        injection_count += child_count
    
    # 如果请求，冻结原始权重
    if freeze_original:
        freeze_original_weights(model)
    
    return injection_count


def freeze_original_weights(model):
    """
    冻结模型中所有原始（非 LoRA）权重
    
    这在 LoRA 微调阶段非常有用，此时您只想训练任务特定的 LoRA 参数。
    
    参数:
        model: nn.Module, 注入了 LoRA 的模型
    """
    frozen_count = 0
    
    for name, param in model.named_parameters():
        # 仅冻结不在 LoRA 分支中的参数
        if 'lora_A' not in name and 'lora_B' not in name:
            param.requires_grad = False
            frozen_count += 1
    
    print(f"[LoRA] 冻结了 {frozen_count} 个原始参数")


def unfreeze_original_weights(model):
    """
    解冻模型中的所有参数
    
    参数:
        model: nn.Module
    """
    for param in model.parameters():
        param.requires_grad = True
    
    print("[LoRA] 解冻了所有参数")


def get_lora_parameters(model):
    """
    获取模型中的 LoRA 参数
    
    这对于创建仅训练 LoRA 权重的优化器非常有用。
    
    参数:
        model: nn.Module, 注入了 LoRA 的模型
        
    返回:
        List[nn.Parameter], 仅包含 LoRA 参数
    """
    lora_params = []
    
    for name, param in model.named_parameters():
        if 'lora_A' in name or 'lora_B' in name:
            lora_params.append(param)
    
    return lora_params


def count_lora_parameters(model):
    """
    统计 LoRA 参数与总参数的数量
    
    参数:
        model: nn.Module, 注入了 LoRA 的模型
        
    返回:
        dict, 包含参数数量的字典
    """
    lora_params = 0
    original_params = 0
    
    for name, param in model.named_parameters():
        if 'lora_A' in name or 'lora_B' in name:
            lora_params += param.numel()
        else:
            original_params += param.numel()
    
    total_params = lora_params + original_params
    
    return {
        'total': total_params,
        'original': original_params,
        'lora': lora_params,
        'lora_ratio': lora_params / total_params if total_params > 0 else 0
    }


def merge_lora_weights(model, task_id):
    """
    将 LoRA 权重合并到特定任务的原始层中
    
    这在部署时非常有用，此时您希望消除 LoRA 计算的开销。
    
    参数:
        model: nn.Module, 注入了 LoRA 的模型
        task_id: str, 要合并其 LoRA 权重的任务
    """
    merged_count = 0
    
    for name, module in model.named_modules():
        if isinstance(module, (MultiTaskLoRALinear, MultiTaskLoRAConv2d)):
            try:
                module.merge_weights(task_id)
                merged_count += 1
            except Exception as e:
                print(f"  告警: 无法合并 {name}: {e}")
    
    print(f"[LoRA] 合并了 {merged_count} 个任务 '{task_id}' 的 LoRA 层")


def print_lora_info(model):
    """
    打印详细的 LoRA 注入信息
    
    参数:
        model: nn.Module, 注入了 LoRA 的模型
    """
    print("\n" + "="*70)
    print("Multi-Task LoRA Information")
    print("="*70)
    
    # Count layers
    linear_count = 0
    conv_count = 0
    
    for module in model.modules():
        if isinstance(module, MultiTaskLoRALinear):
            linear_count += 1
        elif isinstance(module, MultiTaskLoRAConv2d):
            conv_count += 1
    
    print(f"  LoRA Linear layers: {linear_count}")
    print(f"  LoRA Conv2d layers: {conv_count}")
    print(f"  Total LoRA layers: {linear_count + conv_count}")
    
    # Count parameters
    param_info = count_lora_parameters(model)
    print(f"\n  总参数数量: {param_info['total']:,}")
    print(f"  原始参数数量: {param_info['original']:,}")
    print(f"  LoRA 参数数量: {param_info['lora']:,}")
    print(f"  LoRA 占比: {param_info['lora_ratio']*100:.2f}%")
    
    # Show tasks
    for module in model.modules():
        if isinstance(module, (MultiTaskLoRALinear, MultiTaskLoRAConv2d)):
            print(f"\n  任务: {module.tasks}")
            print(f"  Rank: {module.rank}")
            print(f"  Alpha: {module.alpha}")
            print(f"  Scaling: {module.scaling}")
            break
    
    print("="*70 + "\n")
