"""
Multi-Task LoRA (Low-Rank Adaptation) Module

Supports multiple task-specific LoRA branches to reduce negative transfer
in multi-task learning scenarios.

Target Tasks: ['obj', 'attr', 'rel']
"""

from .layers import MultiTaskLoRALinear, MultiTaskLoRAConv2d
from .utils import (
    inject_lora, 
    freeze_original_weights, 
    unfreeze_original_weights,
    get_lora_parameters,
    count_lora_parameters,
    merge_lora_weights,
    print_lora_info
)
from .context import (
    lora_task_context,
    set_lora_task,
    get_current_task,
    set_current_task,
    clear_current_task,
)

__all__ = [
    'MultiTaskLoRALinear',
    'MultiTaskLoRAConv2d',
    'inject_lora',
    'freeze_original_weights',
    'unfreeze_original_weights',
    'get_lora_parameters',
    'count_lora_parameters',
    'merge_lora_weights',
    'print_lora_info',
    'lora_task_context',
    'set_lora_task',
    'get_current_task',
    'set_current_task',
    'clear_current_task',
]

