"""
LoRA 任务上下文管理器

提供了一种简洁的方式来为嵌套的 LoRA 层设置 task_id，而无需通过每个函数调用传递它。
"""

import threading
from contextlib import contextmanager


# Thread-local storage for task_id
_task_context = threading.local()


def get_current_task():
    """
    获取当前上下文中的 task_id
    
    返回:
        str 或 None: 当前的 task_id
    """
    return getattr(_task_context, 'task_id', None)


def set_current_task(task_id):
    """
    在上下文中设置当前的 task_id
    
    参数:
        task_id: str 或 None
    """
    _task_context.task_id = task_id


def clear_current_task():
    """清除上下文中的当前 task_id"""
    if hasattr(_task_context, 'task_id'):
        delattr(_task_context, 'task_id')


@contextmanager
def lora_task_context(task_id):
    """
    上下文管理器，用于设置 LoRA 的 task_id
    
    Usage:
        with lora_task_context('obj'):
            output = model(input)
    
    Args:
        task_id: str 或 None, 任务标识符
    
    Yields:
        None
    """
    # 保存旧的 task_id
    old_task_id = get_current_task()
    
    # 设置新的 task_id
    set_current_task(task_id)
    
    try:
        yield
    finally:
        # 恢复旧的 task_id
        if old_task_id is not None:
            set_current_task(old_task_id)
        else:
            clear_current_task()


# 方便的别名
set_lora_task = lora_task_context
