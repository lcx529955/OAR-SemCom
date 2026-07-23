"""
Multi-Task LoRA 层实现

为 Linear 和 Conv2d 层提供任务特定的低秩适配。
"""

import torch
import torch.nn as nn
import math
from .context import get_current_task


class MultiTaskLoRALinear(nn.Module):
    """
    Multi-Task LoRA wrapper for nn.Linear
    
    对于每个任务，维护一个单独的低秩分解:
        output = original(x) + scale * (B @ A @ x)
    其中 A: [r, in_features], B: [out_features, r]
    
    参数:
        original_layer: 要包装的 nn.Linear 层
        tasks: List[str], 任务标识符 (例如 ['obj', 'attr', 'rel'])
        rank: int, LoRA 秩 (默认: 8)
        alpha: float, 缩放因子 (默认: 16)
        dropout: float, LoRA 分支的 dropout 比例 (默认: 0.1)
    """
    
    def __init__(self, original_layer, tasks, rank=8, alpha=16, dropout=0.1):
        super().__init__()
        
        assert isinstance(original_layer, nn.Linear), "original_layer must be nn.Linear"
        
        self.original = original_layer
        self.tasks = tasks
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank  # LoRA 缩放因子
        
        in_features = original_layer.in_features
        out_features = original_layer.out_features
        
        # 创建任务特定的 LoRA 分支
        self.lora_A = nn.ModuleDict()
        self.lora_B = nn.ModuleDict()
        
        for task in tasks:
            # A 矩阵: [rank, in_features]
            lora_A = nn.Linear(in_features, rank, bias=False)
            # 使用 Kaiming uniform 初始化 (与 nn.Linear 默认相同)
            nn.init.kaiming_uniform_(lora_A.weight, a=math.sqrt(5))
            
            # B 矩阵: [out_features, rank]
            lora_B = nn.Linear(rank, out_features, bias=False)
            # 重要: 将 B 初始化为零，使 LoRA 从恒等开始
            nn.init.zeros_(lora_B.weight)
            
            self.lora_A[task] = lora_A
            self.lora_B[task] = lora_B
        
        # LoRA 分支的 Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
    
    # 从原始层暴露属性以兼容 PyTorch 模块
    @property
    def weight(self):
        """暴露原始层的权重"""
        return self.original.weight
    
    @property
    def bias(self):
        """暴露原始层的偏置"""
        return self.original.bias
    
    @property
    def in_features(self):
        """暴露原始层的输入特征数"""
        return self.original.in_features
    
    @property
    def out_features(self):
        """暴露原始层的输出特征数"""
        return self.original.out_features
    
    def forward(self, x, task_id=None):
        """
        前向传播，支持可选的任务特定 LoRA
        
        参数:
            x: 输入张量 [..., in_features]
            task_id: str 或 None, 任务标识符
                    如果为 None，将尝试从上下文中获取
            
        返回:
            output: [..., out_features]
        """
        # 如果未显式提供 task_id，则从上下文中获取
        if task_id is None:
            task_id = get_current_task()
        
        # 原始前向传播
        output = self.original(x)
        
        # 如果 task_id 有效，则添加任务特定的 LoRA
        if task_id is not None and task_id in self.tasks:
            lora_out = self.lora_A[task_id](x)  # [..., rank]
            if self.dropout is not None:
                lora_out = self.dropout(lora_out)
            lora_out = self.lora_B[task_id](lora_out)  # [..., out_features]
            output = output + self.scaling * lora_out
        
        return output
    
    def merge_weights(self, task_id):
        """
        将 LoRA 权重合并到原始层中（用于推理）
        
        参数:
            task_id: str, 要合并的任务
        """
        if task_id not in self.tasks:
            raise ValueError(f"Task {task_id} not found in {self.tasks}")
        
        with torch.no_grad():
            # 计算 LoRA 增量: B @ A
            lora_weight = self.lora_B[task_id].weight @ self.lora_A[task_id].weight
            # 加到原始权重上
            self.original.weight.data += self.scaling * lora_weight


class MultiTaskLoRAConv2d(nn.Module):
    """
    多任务 LoRA 包装器，用于 nn.Conv2d
    
    使用 1x1 卷积进行低秩适配以减少参数。
    对于每个任务: output = original(x) + scale * (Conv_B @ Conv_A @ x)
    
    参数:
        original_layer: 要包装的 nn.Conv2d 层
        tasks: List[str], 任务标识符
        rank: int, LoRA 秩 (默认: 8)
        alpha: float, 缩放因子 (默认: 16)
        dropout: float, dropout 率 (默认: 0.1)
    """
    
    def __init__(self, original_layer, tasks, rank=8, alpha=16, dropout=0.1):
        super().__init__()
        
        assert isinstance(original_layer, nn.Conv2d), "original_layer must be nn.Conv2d"
        
        self.original = original_layer
        self.tasks = tasks
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        
        in_channels = original_layer.in_channels
        out_channels = original_layer.out_channels
        
        # 创建任务特定的 LoRA 分支 (1x1 卷积)
        self.lora_A = nn.ModuleDict()
        self.lora_B = nn.ModuleDict()
        
        for task in tasks:
            # A: [in_channels -> rank] with 1x1 conv
            lora_A = nn.Conv2d(in_channels, rank, kernel_size=1, bias=False)
            nn.init.kaiming_uniform_(lora_A.weight, a=math.sqrt(5))
            
            # B: [rank -> out_channels] with 1x1 conv
            lora_B = nn.Conv2d(rank, out_channels, kernel_size=1, bias=False)
            # 初始化 B 权重为零
            nn.init.zeros_(lora_B.weight)
            
            self.lora_A[task] = lora_A
            self.lora_B[task] = lora_B
        
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None
    
    # 从原始层暴露属性以兼容 PyTorch 模块
    @property
    def weight(self):
        """暴露原始层的权重"""
        return self.original.weight
    
    @property
    def bias(self):
        """暴露原始层的偏置"""
        return self.original.bias
    
    @property
    def in_channels(self):
        """暴露原始层的输入通道数"""
        return self.original.in_channels
    
    @property
    def out_channels(self):
        """暴露原始层的输出通道数"""
        return self.original.out_channels
    
    @property
    def kernel_size(self):
        """暴露原始层的卷积核大小"""
        return self.original.kernel_size
    
    @property
    def stride(self):
        """暴露原始层的步幅"""
        return self.original.stride
    
    @property
    def padding(self):
        """暴露原始层的填充"""
        return self.original.padding
    
    def forward(self, x, task_id=None):
        """
        前向传播，带有可选的任务特定 LoRA
        
        参数:
            x: 输入张量 [B, in_channels, H, W]
            task_id: str 或 None, 任务标识符
                    如果为 None，将尝试从上下文中获取
            
        返回:
            output: [B, out_channels, H', W']
        """
        # 如果未显式提供 task_id，则从上下文中获取
        if task_id is None:
            task_id = get_current_task()
        
        # 原始前向传播
        output = self.original(x)
        
        # 如果 task_id 有效，则添加任务特定的 LoRA
        if task_id is not None and task_id in self.tasks:
            lora_out = self.lora_A[task_id](x)  # [B, rank, H, W]
            if self.dropout is not None:
                lora_out = self.dropout(lora_out)
            lora_out = self.lora_B[task_id](lora_out)  # [B, out_channels, H', W']
            
            # 处理由于原始卷积步幅/填充导致的尺寸不匹配
            if lora_out.shape != output.shape:
                # 应用与原始卷积相同的池化/调整大小以匹配维度
                if output.shape[2:] != lora_out.shape[2:]:
                    lora_out = nn.functional.adaptive_avg_pool2d(
                        lora_out, output.shape[2:]
                    )
            
            output = output + self.scaling * lora_out
        
        return output
    
    def merge_weights(self, task_id):
        """
        将 LoRA 权重合并到原始层中（用于推理）
        注意：仅适用于原始层为 1x1 卷积的情况
        
        参数:
            task_id: str, 要合并的任务
        """
        if task_id not in self.tasks:
            raise ValueError(f"Task {task_id} not found in {self.tasks}")
        
        # 仅在原始层也是 1x1 卷积时合并
        if self.original.kernel_size == (1, 1):
            with torch.no_grad():
                # 计算 LoRA 增量
                lora_A_weight = self.lora_A[task_id].weight  # [rank, in_ch, 1, 1]
                lora_B_weight = self.lora_B[task_id].weight  # [out_ch, rank, 1, 1]
                
                # 合并: 重塑为 2D，矩阵相乘，重塑回原始形状
                lora_delta = (lora_B_weight.squeeze(-1).squeeze(-1) @ 
                             lora_A_weight.squeeze(-1).squeeze(-1))
                lora_delta = lora_delta.unsqueeze(-1).unsqueeze(-1)
                
                self.original.weight.data += self.scaling * lora_delta
        else:
            print(f"警告: 无法合并非 1x1 Conv2d 的 LoRA (kernel_size={self.original.kernel_size})")
