"""
文本编码器：BERT-based (HuggingFace transformers)

架构:
- Backbone: 预训练 BERT (bert-base-uncased 或更小的变体)
- 提取最后隐藏状态 (序列输出)
- 线性投影到 D 维度

输出: (Batch, L_txt, D) 其中 L_txt = 序列长度
"""

import os
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, BertTokenizer, BertModel

# 导入 LoRA 上下文管理器
try:
    from ..lora.context import lora_task_context
except ImportError:
    lora_task_context = None

# 使用 HuggingFace 中国镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'


class TextEncoder(nn.Module):
    """
    文本编码器：使用 BERT
    
    输入:
        - text_descriptions: List[str] 或预先分词的输入
    
    输出:
        - text_features: [B, L_txt, D] 文本特征序列
    """
    
    def __init__(self, 
                 d_model=256,                          # 输出维度 D
                 model_name='prajjwal1/bert-tiny',     # BERT 模型
                 freeze_layers=0,                      # 冻结的层数
                 max_length=128,                       # 最大序列长度
                 # 兼容性参数（忽略）
                 d_out=None,
                 pooling=None):
        super(TextEncoder, self).__init__()
        
        self.d_model = d_model
        self.model_name = model_name
        self.max_length = max_length
        
        # 加载分词器和模型
        print(f"正在加载 {model_name}...")
        
        # Load tokenizer and model from the HuggingFace Hub.
        # Caching is handled automatically via the HF_HOME / TRANSFORMERS_CACHE env vars.
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)
        
        # 获取 BERT 隐藏层大小
        self.bert_hidden_size = self.bert.config.hidden_size
        
        # 冻结指定的层
        if freeze_layers > 0:
            self._freeze_layers(freeze_layers)
        
        # 投影层: bert_hidden_size -> d_model
        self.projection = nn.Sequential(
            nn.Linear(self.bert_hidden_size, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(0.1)
        )
    
    def _freeze_layers(self, freeze_layers):
        """冻结 BERT 的前几层"""
        # 冻结嵌入层
        if freeze_layers >= 1:
            for param in self.bert.embeddings.parameters():
                param.requires_grad = False
        
        # 冻结编码器层
        if hasattr(self.bert, 'encoder') and hasattr(self.bert.encoder, 'layer'):
            num_layers = len(self.bert.encoder.layer)
            layers_to_freeze = min(freeze_layers - 1, num_layers)
            for i in range(layers_to_freeze):
                for param in self.bert.encoder.layer[i].parameters():
                    param.requires_grad = False
        print(f"[TextEncoder] 冻结了 {freeze_layers} 层")
    
    def freeze_backbone(self):
        """冻结所有 BERT 参数"""
        for param in self.bert.parameters():
            param.requires_grad = False
        print("[TextEncoder] BERT backbone 冻结完成")
    
    def unfreeze_backbone(self):
        """解冻所有 BERT 参数"""
        for param in self.bert.parameters():
            param.requires_grad = True
        print("[TextEncoder] BERT backbone 解冻完成")
    
    def forward(self, text_descriptions, task_id=None, return_attention=False):
        """
        前向传播
        
        参数:
            text_descriptions: List[str] 或 str 或 dict (预分词的 {input_ids, attention_mask})
            task_id: str 或 None, 多任务 LoRA 的任务标识符
            return_attention: bool, 是否返回注意力权重
        
        返回:
            text_features: [B, L_txt, D] 文本特征序列
            attention_weights: 可选, 如果 return_attention=True
        """
        # 检查是否是预分词的输入（用于 DataParallel 兼容）
        if isinstance(text_descriptions, dict) and 'input_ids' in text_descriptions:
            # 预分词输入：直接使用，Tensor 已经在正确的设备上
            input_ids = text_descriptions['input_ids']
            attention_mask = text_descriptions['attention_mask']
            # 输入已经被 DataParallel 分割并移动到正确的设备
        else:
            # 处理单个字符串输入
            if isinstance(text_descriptions, str):
                text_descriptions = [text_descriptions]
            
            # 分词文本
            encoded = self.tokenizer(
                text_descriptions,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors='pt'
            )
            
            # 移动到与模型相同的设备（通过 projection 层获取设备，更健壮）
            device = next(self.projection.parameters()).device
            input_ids = encoded['input_ids'].to(device)
            attention_mask = encoded['attention_mask'].to(device)
        
        # 获取带有任务上下文的 BERT 输出
        # BERT 内部的 LoRA 层会自动从上下文中获取 task_id
        if task_id is not None and lora_task_context is not None:
            with lora_task_context(task_id):
                outputs = self.bert(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_attentions=return_attention
                )
        else:
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=return_attention
            )
        
        # 获取完整的序列输出（最后一层隐藏状态）
        sequence_output = outputs.last_hidden_state  # [B, seq_len, hidden_size]
        
        # 投影到 d_model (投影层可能包含 LoRA)
        text_features = self._forward_projection(sequence_output, task_id)  # [B, seq_len, D]
        
        if return_attention:
            return text_features, outputs.attentions
        return text_features
    
    def _forward_projection(self, x, task_id=None):
        """通过投影层前向传播，可选 task_id"""
        for module in self.projection:
            if hasattr(module, 'lora_A'):
                x = module(x, task_id)
            else:
                x = module(x)
        return x
    
    def tokenize(self, text_descriptions):
        """
        预分词文本，返回 Tensor（用于 DataParallel 兼容）
        
        参数:
            text_descriptions: List[str] 或 str, 文本描述
            
        返回:
            dict: {'input_ids': Tensor, 'attention_mask': Tensor}
        """
        if isinstance(text_descriptions, str):
            text_descriptions = [text_descriptions]
        
        encoded = self.tokenizer(
            text_descriptions,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        return {
            'input_ids': encoded['input_ids'],
            'attention_mask': encoded['attention_mask']
        }
    
    def get_label_embeddings(self, labels):
        """
        获取类/属性/关系名称的 BERT 嵌入
        用于分类头的语义初始化
        
        参数:
            labels: List[str] 类/属性/关系名称
            
        返回:
            embeddings: [num_labels, D] 标签嵌入
        """
        with torch.no_grad():
            # 分词所有标签
            encoded = self.tokenizer(
                labels,
                padding=True,
                truncation=True,
                max_length=32,
                return_tensors='pt'
            )
            
            device = next(self.bert.parameters()).device
            input_ids = encoded['input_ids'].to(device)
            attention_mask = encoded['attention_mask'].to(device)
            
            # 获取 BERT 输出
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            # 使用每个标签的 [CLS] token 嵌入
            cls_embeddings = outputs.last_hidden_state[:, 0, :]  # [num_labels, hidden_size]
            
            # 投影到 d_model
            label_embeddings = self.projection(cls_embeddings)  # [num_labels, D]
        
        return label_embeddings

