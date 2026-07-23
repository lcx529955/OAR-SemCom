"""
主模型：多模态语义通信模型 Multi-modal Semantic Communication Model (Module 7 from specification)

两种操作模式:
    1. CV 模式 (mode='cv'): 
       编码器 → 融合 → 级联头
       (跳过压缩、信道、解码器)
       
    2. 通信模式 (mode='comm'):
       编码器 → 融合 → AdaptiveJSCC(O-A-R分层传输) → 级联头
       (完整的语义通信管道，支持变长传输)
       
    O-A-R 分层传输 (优先级 Object > Relation > Attribute):
       - 'low' 模式: 仅传输目标层 Object (1x 带宽)
       - 'mid' 模式: 传输目标层 + 关系层 Object+Relation (2x 带宽)
       - 'high' 模式: 传输全部三层 Object+Relation+Attribute (3x 带宽)
Architecture:
    - D = 256 (统一特征维度)
    - N = 30 (最大实体数 / 事实查询数)
    - 级联头: 物体 → 属性 → 关系
    - Hungarian 匹配 (无边界框)
    - 深度监督 (解码器层的辅助损失)

Key Features:
    - freeze_backbone(): 冻结图像/音频 CNN 骨干网络
    - freeze_language_model(): 冻结 BERT
    - Semantic Initialization: 使用 BERT 标签嵌入初始化物体头
"""

import torch
import torch.nn as nn
import os

from .encoders import ImageEncoder, TextEncoder, AudioEncoder
from .fusion.transformer import TransformerFusion
from .semantic.adaptive_jscc import AdaptiveJSCC
from .heads.object_head import ObjectHead
from .heads.attribute_head import AttributeHead
from .heads.relation_head import RelationHead

# Set HuggingFace mirror
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'


class MultimodalSemanticComm(nn.Module):
    """
    多模态语义通信模型 Multi-modal Semantic Communication Model with Multi-Task LoRA
    
    完整的多模态场景图生成系统，通过语义通信实现
    
    架构 (3 个并行任务特定路径):
        
        编码 (任务特定):
            - 物体任务:    图像/文本/音频 → img_obj, text_obj, audio_obj
            - 属性任务:    图像/文本/音频 → img_attr, text_attr, audio_attr
            - 关系任务:    图像/文本/音频 → img_rel, text_rel, audio_rel
            (LoRA 在编码器中激活以获取任务特定特征)
        
        融合 (任务特定):
            - 物体任务:    (img_obj, text_obj, audio_obj) → fusion_obj
            - 属性任务:    (img_attr, text_attr, audio_attr) → fusion_attr
            - 关系任务:    (img_rel, text_rel, audio_rel) → fusion_rel
            (LoRA 在融合中激活以实现任务特定的特征整合)
        
        预测头 (级联):
            - 物体: fusion_obj → obj_logits, h_entity
            - 属性: fusion_attr + h_entity → attr_logits
            - 关系: fusion_rel + h_entity → rel_logits
            (预测头中不使用 LoRA - 纯任务模块)
        
    多任务LoRA (Multi-Task LoRA):
        - 编码器: 89 个 LoRA 层 (图像:54, 文本:14, 音频:21)
        - 融合: 16 个 LoRA 层
        - 总计: 105 个 LoRA 层, +4.22% 参数
        - 3 个任务: 'obj', 'attr', 'rel'
    
    参数:
        config: 包含模型超参数的配置对象/字典
        vocab: 包含物体/关系类别映射的词汇表字典
    """
    
    def __init__(self, config, vocab):
        super(MultimodalSemanticComm, self).__init__()
        
        self.config = config
        self.vocab = vocab
        
        # ===== 核心维度 (D=256, N=30) =====
        self.d_model = getattr(config, 'd_model', 256)           # D
        self.n_facts = getattr(config, 'n_facts', 30)            # N
        self.d_compress = getattr(config, 'd_compress', 32)      # D_compress
        self.disable_noise = getattr(config, 'disable_noise', False)  # 调试：关闭信道噪声
        self.channel_type = getattr(config, 'channel_type', 'awgn')   # awgn/rayleigh/rician
        self.rician_k = getattr(config, 'rician_k', 2.0)              # Rician K 因子
        self.fading_block_len = getattr(config, 'fading_block_len', 0)  # 0=块衰落
        self.priority_order = getattr(config, 'priority_order', 'ORA')  # ORA标准/OAR消融

        # ===== Modality Dropout (文本遮蔽) =====
        # 训练时以一定概率随机将文本特征置零，防止模型过度依赖文本
        self.text_drop_prob = getattr(config, 'text_drop_prob', 0.0)  # 默认不使用
        
        # 获取词汇表大小
        self.num_classes = len(vocab['object_idx_to_name']) if 'object_idx_to_name' in vocab else 151
        self.num_attrs = len(vocab.get('attribute_idx_to_name', {})) if 'attribute_idx_to_name' in vocab else 26
        self.num_relations = len(vocab['pred_idx_to_name']) if 'pred_idx_to_name' in vocab else 51
        
        # ========== 模块 1: 编码器 ==========
        print(f"初始化编码器 (D={self.d_model})...")
        
        # 图像编码器: ResNet-50 骨干网络 → [B, L_img, D]
        self.img_encoder = ImageEncoder(
            d_model=self.d_model,
            backbone=getattr(config, 'img_backbone', 'resnet50'),
            pretrained=getattr(config, 'img_pretrained', True),
            freeze_backbone=getattr(config, 'freeze_img_backbone', False)
        )
        
        # 文本编码器: BERT → [B, L_txt, D]
        text_model = getattr(config, 'text_model', 'prajjwal1/bert-tiny')
        self.text_encoder = TextEncoder(
            d_model=self.d_model,
            model_name=text_model,
            freeze_layers=getattr(config, 'freeze_bert_layers', 0)
        )
        
        # 音频编码器: CNN → [B, L_aud, D]
        self.audio_encoder = AudioEncoder(
            d_model=self.d_model,
            n_mels=getattr(config, 'n_mels', 128),
            sample_rate=getattr(config, 'sample_rate', 16000),
            freeze_backbone=getattr(config, 'freeze_audio_backbone', False)
        )
        
        # ========== 模块 2: 融合 ==========
        print(f"初始化融合 (6 层 Transformer 解码器, N={self.n_facts})...")
        self.fusion = TransformerFusion(
            d_model=self.d_model,
            n_heads=getattr(config, 'fusion_nheads', 8),
            n_layers=getattr(config, 'fusion_layers', 6),
            dim_feedforward=self.d_model * 4,
            n_fact_queries=self.n_facts,
            dropout=getattr(config, 'fusion_dropout', 0.1)
        )
        
        # ========== 模块 3: 自适应联合源信道编码 (O-A-R 分层传输) ==========
        print(f"初始化 AdaptiveJSCC (D_compress={self.d_compress}, noise={'关闭' if self.disable_noise else '开启'})...")
        
        # AdaptiveJSCC: 支持 O-A-R 分层传输的自适应 JSCC 模块
        # - 三个独立的编码器/解码器用于 obj/attr/rel
        # - 根据带宽模式动态裁剪传输内容
        # - 接收端自动补全缺失部分
        self.adaptive_jscc = AdaptiveJSCC(
            d_model=self.d_model,
            d_compress=self.d_compress,
            hidden_dim=self.d_model // 2,
            use_layer_norm=True,
            disable_noise=self.disable_noise,  # 调试开关
            channel_type=self.channel_type,
            rician_k=self.rician_k,
            fading_block_len=self.fading_block_len,
            priority_order=self.priority_order
        )
        
        # ========== 模块 4: 级联头 ==========
        print(f"初始化级联头...")
        # Object head: fact_features → obj_logits, h_entity
        self.object_head = ObjectHead(
            d_in=self.d_model,
            num_classes=self.num_classes,
            hidden_dim=self.d_model * 2,
            dropout=getattr(config, 'head_dropout', 0.1),
            use_semantic_init=getattr(config, 'use_semantic_init', True)
        )
        
        # Attribute head: fusion_attr + h_entity → attr_logits
        self.attribute_head = AttributeHead(
            d_in=self.d_model,
            num_attributes=self.num_attrs,
            hidden_dim=self.d_model * 2,
            dropout=getattr(config, 'head_dropout', 0.1)
        )
        
        # Relation head: fusion_rel + h_entity → rel_logits
        self.relation_head = RelationHead(
            d_in=self.d_model,
            num_relations=self.num_relations,
            hidden_dim=self.d_model * 2,
            max_pairs=getattr(config, 'max_relation_pairs', 500),
            use_global=getattr(config, 'rel_use_global', True),
            dropout=getattr(config, 'head_dropout', 0.1)
        )
        
        # ========== 语义初始化 ==========
        self._semantic_init_done = False
        
        print(f"模型初始化成功!")
        print(f"  - D={self.d_model}, N={self.n_facts}, D_compress={self.d_compress}")
        print(f"  - 类别数: {self.num_classes}, 属性数: {self.num_attrs}, 关系数: {self.num_relations}")
        print(f"  - 压缩比: {self.d_model / self.d_compress:.1f}x 每个 token")
    
    def initialize_semantic_weights(self, object_names=None, attribute_names=None):
        """
        使用 BERT 语义嵌入初始化分类头
        
        参数:
            object_names: List[str] 对象类别名称
            attribute_names: List[str] 属性类别名称
        """
        if self._semantic_init_done:
            return
        
        print("使用 BERT 初始化语义权重...")
        # 如果未提供对象名称，则从词汇表中获取
        if object_names is None and 'object_idx_to_name' in self.vocab:
            object_names = [self.vocab['object_idx_to_name'].get(i, f'object_{i}') 
                          for i in range(self.num_classes)]
        
        if object_names is not None:
            # 获取对象名称的 BERT 嵌入
            label_embeddings = self.text_encoder.get_label_embeddings(object_names)
            self.object_head.initialize_from_bert(label_embeddings)
        
        self._semantic_init_done = True
    
    def freeze_backbone(self):
        """冻结图像和音频编码器骨干"""
        self.img_encoder.freeze_backbone()
        self.audio_encoder.freeze_backbone()
        print("[Model] 图像和音频骨干已冻结")
    
    def unfreeze_backbone(self):
        """解冻图像和音频编码器骨干"""
        self.img_encoder.unfreeze_backbone()
        self.audio_encoder.unfreeze_backbone()
        print("[Model] 图像和音频骨干已解冻")
    
    def freeze_language_model(self):
        """冻结 BERT 文本编码器"""
        self.text_encoder.freeze_backbone()
        print("[Model] BERT 文本编码器已冻结")
    
    def unfreeze_language_model(self):
        """解冻 BERT 文本编码器"""
        self.text_encoder.unfreeze_backbone()
        print("[Model] BERT 文本编码器已解冻")
    
    def encode(self, batch, task_id=None):
        """
        编码多模态输入
        
        参数:
            batch: dict，包含以下键:
                - 'imgs': [B, 3, H, W] 图像
                - 'texts': List[str] 文本描述
                - 'audios': [B, audio_length] 音频波形
            task_id: str or None, 多任务 LoRA 的任务标识
                
        返回:
            img_features: [B, L_img, D]
            text_features: [B, L_txt, D]
            audio_features: [B, L_aud, D]
        """
        # 图像编码: [B, 3, H, W] → [B, L_img, D]
        imgs = batch.get('imgs') if 'imgs' in batch else batch.get('img_data')
        img_features = self.img_encoder(imgs, task_id=task_id)
        
        # 文本编码: List[str] → [B, L_txt, D]
        texts = batch.get('texts') if 'texts' in batch else batch.get('text_data')
        text_features = self.text_encoder(texts, task_id=task_id)
        
        # ===== Text Modality Dropout (文本遮蔽) =====
        # 仅在训练时生效，以 text_drop_prob 的概率将整个样本的文本特征置零
        # 目的：防止模型过度依赖文本特征而忽略视觉特征
        if self.training and self.text_drop_prob > 0:
            batch_size = text_features.size(0)
            # 为每个样本独立生成 mask (0 或 1)
            # mask=0 表示该样本的文本被 drop，mask=1 表示保留
            text_mask = (torch.rand(batch_size, device=text_features.device) >= self.text_drop_prob).float()
            # 扩展 mask 维度以匹配 text_features: [B] -> [B, 1, 1]
            text_mask = text_mask.view(batch_size, 1, 1)
            # 应用 mask: mask=0 的样本，所有 text_features 变为 0
            text_features = text_features * text_mask
        
        # 音频编码: [B, audio_length] → [B, L_aud, D]
        audios = batch.get('audios') if 'audios' in batch else batch.get('audio_data')
        audio_features = self.audio_encoder(audios, task_id=task_id)
        
        return img_features, text_features, audio_features
    
    def get_task_specific_features(self, batch, return_intermediate=False, modality_mask=None):
        """
        获取从编码到融合的所有 3 个任务特定特征。
        这确保了训练和推理之间的一致性。
        
        参数:
            batch: dict，包含 'imgs', 'texts', 'audios'
            return_intermediate: bool，是否返回中间输出
            modality_mask: dict 或 None，测试时消融用的模态掩码
                例如: {'image': True, 'text': True, 'audio': False} 表示禁用音频
                默认 None 表示使用全部模态（训练时不传此参数）
            
        返回:
            features_dict: dict，包含以下键:
                - img_obj, text_obj, audio_obj, fusion_obj
                - img_attr, text_attr, audio_attr, fusion_attr
                - img_rel, text_rel, audio_rel, fusion_rel
                - intermediate_outputs (如果请求)
        """
        from .lora import lora_task_context
        
        features_dict = {}
        
        # Task 1: 目标检测
        with lora_task_context('obj'):
            img_obj, text_obj, audio_obj = self.encode(batch, task_id='obj')
            fusion_obj, inter_obj = self.fusion(
                img_obj, text_obj, audio_obj,
                task_id='obj',
                return_intermediate=return_intermediate,
                modality_mask=modality_mask
            )
        features_dict['img_obj'] = img_obj
        features_dict['text_obj'] = text_obj
        features_dict['audio_obj'] = audio_obj
        features_dict['fusion_obj'] = fusion_obj
        
        # Task 2: 属性挖掘
        with lora_task_context('attr'):
            img_attr, text_attr, audio_attr = self.encode(batch, task_id='attr')
            fusion_attr, inter_attr = self.fusion(
                img_attr, text_attr, audio_attr,
                task_id='attr',
                return_intermediate=return_intermediate,
                modality_mask=modality_mask
            )
        features_dict['img_attr'] = img_attr
        features_dict['text_attr'] = text_attr
        features_dict['audio_attr'] = audio_attr
        features_dict['fusion_attr'] = fusion_attr
        
        # Task 3: 关系推断
        with lora_task_context('rel'):
            img_rel, text_rel, audio_rel = self.encode(batch, task_id='rel')
            fusion_rel, inter_rel = self.fusion(
                img_rel, text_rel, audio_rel,
                task_id='rel',
                return_intermediate=return_intermediate,
                modality_mask=modality_mask
            )
        features_dict['img_rel'] = img_rel
        features_dict['text_rel'] = text_rel
        features_dict['audio_rel'] = audio_rel
        features_dict['fusion_rel'] = fusion_rel
        
        if return_intermediate:
            features_dict['intermediate_outputs'] = {
                'obj': inter_obj,
                'attr': inter_attr,
                'rel': inter_rel
            }
        
        return features_dict
    
    def forward(self, batch, mode='comm', snr_db=None, 
                predict_relations=True, relation_pairs=None,
                return_features=False, return_intermediate=False,
                task_id=None, bandwidth_mode='high', bypass_alpha=0.0,
                modality_mask=None,
                channel_type=None, rician_k=None, fading_block_len=None,
                priority_order=None):
        """
        前向传播，支持两种操作模式
        
        参数:
            batch: dict，来自数据加载器的多模态数据
            mode: str, 'cv' 或 'comm'
                'cv': CV 模式（跳过压缩/信道/解码器）
                'comm': 通信模式（完整 O-A-R 分层传输管道）
            snr_db: float 或 None，信道信噪比（dB）
            predict_relations: bool，是否预测关系
            relation_pairs: Tensor [num_pairs, 2] 或 None
            return_features: bool，是否返回中间特征
            return_intermediate: bool，返回解码器层输出以进行深度监督
            task_id: str 或 None，多任务 LoRA 的任务标识（例如 'obj', 'attr', 'rel'）
            bandwidth_mode: str, 'low'/'mid'/'high' 带宽模式
                'low': 仅传输目标层 Object (1x 带宽)
                'mid': 传输目标层 + 关系层 Object+Relation (2x 带宽)
                'high': 传输全部三层 Object+Relation+Attribute (3x 带宽)
            bypass_alpha: float, Identity Bypass 混合系数 (0.0~1.0)
                - 1.0: 100% 原始 fusion 特征 (bypass JSCC)
                - 0.0: 100% JSCC 重建特征 (正常通信)
                - 训练时: alpha = max(0, 1.0 - epoch * 0.2) 逐渐减小
            modality_mask: dict 或 None，测试时消融用的模态掩码
                例如: {'image': True, 'text': True, 'audio': False} 表示禁用音频
                默认 None 表示使用全部模态（训练时不传此参数）
            
        返回:
            predictions: dict，包含 OAR 输出
            features: dict，包含中间特征（如果 return_features=True）
        """
        # ==================================================================
        # Step 1-2: 编码和融合（所有 3 个任务）
        # ==================================================================
        # 每个任务通过 LoRA 从编码器和融合模块获取任务特定特征
        from .lora import lora_task_context
        
        predictions = {}
        features = {} if return_features else None
        
        # 获取所有任务特定特征（编码器 + 融合），传入模态掩码用于测试时消融
        task_features = self.get_task_specific_features(
            batch, return_intermediate=return_intermediate, modality_mask=modality_mask
        )
        
        # 提取 3 个任务的融合输出
        fusion_obj = task_features['fusion_obj']
        fusion_attr = task_features['fusion_attr']
        fusion_rel = task_features['fusion_rel']
        
        if return_features:
            # 存储所有中间特征
            features.update(task_features)
        
        if mode == 'cv':
            # ===== CV 模式: 直接使用任务特定的融合特征（不经过压缩/信道/解码器） =====
            # 用于 heads 的特征就是原始融合特征
            head_obj = fusion_obj
            head_attr = fusion_attr
            head_rel = fusion_rel
            
        elif mode == 'comm':
            # ===== 通信模式: O-A-R 分层传输 =====
            # 使用 AdaptiveJSCC 进行分层传输
            # - 'low': 仅传输 obj (attr/rel 补零)
            # - 'mid': 传输 obj + rel (attr 补零)
            # - 'high': 传输全部 obj + rel + attr
            
            rec_obj, rec_attr, rec_rel, jscc_extras = self.adaptive_jscc(
                fusion_obj, fusion_attr, fusion_rel,
                bandwidth_mode=bandwidth_mode,
                snr_db=snr_db,
                return_extras=True,
                channel_type=channel_type,
                rician_k=rician_k,
                fading_block_len=fading_block_len,
                priority_order=priority_order
            )

            # ===== 计算重建损失 (用于 jscc_warmup 阶段) =====
            # Loss = fusion_obj/attr/rel vs rec_obj/attr/rel
            recon_loss, recon_loss_dict = self.adaptive_jscc.compute_recon_loss(
                fusion_obj, fusion_attr, fusion_rel,
                rec_obj, rec_attr, rec_rel,
                bandwidth_mode=bandwidth_mode,
                priority_order=priority_order,
                loss_type='cosine_l1'
            )
            predictions['recon_loss'] = recon_loss  # 重建损失 (Tensor)
            predictions['recon_mse'] = recon_loss   # 兼容旧代码
            predictions['recon_loss_dict'] = recon_loss_dict
            
            # ===== Identity Bypass: 混合原始特征和 JSCC 特征 =====
            # bypass_alpha=1.0: 100% fusion (训练初期，给 Heads 拐杖)
            # bypass_alpha=0.0: 100% JSCC (训练后期，正常通信)
            if bypass_alpha > 0:
                head_obj = bypass_alpha * fusion_obj + (1 - bypass_alpha) * rec_obj
                head_attr = bypass_alpha * fusion_attr + (1 - bypass_alpha) * rec_attr
                head_rel = bypass_alpha * fusion_rel + (1 - bypass_alpha) * rec_rel
            else:
                # bypass_alpha=0 时直接用 JSCC 输出，避免不必要的计算
                head_obj = rec_obj
                head_attr = rec_attr
                head_rel = rec_rel
            
            # 记录 bypass_alpha 用于监控
            predictions['bypass_alpha'] = bypass_alpha
            predictions['bandwidth_mode'] = bandwidth_mode
            predictions['bandwidth_ratio'] = jscc_extras['bandwidth_ratio']
            
            if return_features:
                features['rec_obj'] = rec_obj
                features['rec_attr'] = rec_attr
                features['rec_rel'] = rec_rel
                features['jscc_extras'] = jscc_extras
                features['bandwidth_mode'] = bandwidth_mode
                features['snr_db'] = snr_db
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'cv' or 'comm'.")
        
        # ==================================================================
        # Step 3: 级联预测头（使用重建/原始特征）
        # ==================================================================
        
        # Step 3.1: Object Head (input: head_obj)
        with lora_task_context('obj'):
            obj_logits, h_entity = self.object_head(head_obj, return_refined=True)
        predictions['obj_logits'] = obj_logits
        
        # Step 3.2: Attribute Head (input: head_attr + h_entity from Object Head)
        with lora_task_context('attr'):
            attr_logits = self.attribute_head(head_attr, h_entity)
        predictions['attr_logits'] = attr_logits
        
        # Step 3.3: Relation Head (input: head_rel + h_entity from Object Head)
        # 关系是对象之间的，而不是属性之间的！
        if predict_relations:
            # 获取对象预测以进行连接性剪枝
            obj_predictions = obj_logits.argmax(dim=-1)  # [B, N]
            
            # 获取对象置信度分数以进行剪枝
            obj_probs = torch.softmax(obj_logits, dim=-1)
            obj_scores = obj_probs.max(dim=-1).values  # [B, N]
            
            with lora_task_context('rel'):
                rel_logits, rel_pairs = self.relation_head(
                    head_rel, h_entity,  # 使用 h_entity 而不是 h_node！
                    pairs=relation_pairs,
                    obj_predictions=obj_predictions,
                    obj_scores=obj_scores
                )
            predictions['rel_logits'] = rel_logits
            predictions['rel_pairs'] = rel_pairs
        
        # 存储中间输出以进行深度监督
        if return_intermediate and 'intermediate_outputs' in task_features:
            predictions['intermediate_outputs'] = task_features['intermediate_outputs']
        
        if return_features:
            features['h_entity'] = h_entity
            return predictions, features
        
        return predictions
    
    def count_parameters(self):
        """统计模型参数"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        components = {
            'img_encoder': sum(p.numel() for p in self.img_encoder.parameters()),
            'text_encoder': sum(p.numel() for p in self.text_encoder.parameters()),
            'audio_encoder': sum(p.numel() for p in self.audio_encoder.parameters()),
            'fusion': sum(p.numel() for p in self.fusion.parameters()),
            'adaptive_jscc': sum(p.numel() for p in self.adaptive_jscc.parameters()),
            'object_head': sum(p.numel() for p in self.object_head.parameters()),
            'attribute_head': sum(p.numel() for p in self.attribute_head.parameters()),
            'relation_head': sum(p.numel() for p in self.relation_head.parameters()),
        }
        
        return {
            'total': total,
            'trainable': trainable,
            'components': components
        }


def load_checkpoint_with_adaptive_jscc(model, checkpoint_path, device='cpu'):
    """
    加载旧 checkpoint 到新模型（带 AdaptiveJSCC）
    
    策略:
    - 保留: 编码器、融合器、预测头的参数
    - 跳过: 旧的 compressor/channel/decoder 参数
    - 新增: adaptive_jscc 使用随机初始化
    
    参数:
        model: 新模型实例
        checkpoint_path: checkpoint 文件路径
        device: 设备
        
    返回:
        loaded_keys: 成功加载的参数键
        skipped_keys: 跳过的参数键（旧信道模块）
        missing_keys: 新模型有但 checkpoint 没有的键（新 JSCC 模块）
    """
    print(f"\n加载 checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 获取 checkpoint 中的 state_dict
    if 'model_state_dict' in checkpoint:
        ckpt_state_dict = checkpoint['model_state_dict']
    else:
        ckpt_state_dict = checkpoint
    
    # 当前模型的 state_dict
    model_state_dict = model.state_dict()
    
    # 分类参数
    loaded_keys = []
    skipped_keys = []
    missing_keys = []
    
    # 旧信道模块的前缀（需要跳过）
    old_channel_prefixes = ('compressor.', 'channel.', 'decoder.')
    
    # 新 JSCC 模块的前缀
    new_jscc_prefix = 'adaptive_jscc.'
    
    # 构建新的 state_dict
    new_state_dict = {}
    
    for key, value in ckpt_state_dict.items():
        # 跳过旧的信道模块参数
        if key.startswith(old_channel_prefixes):
            skipped_keys.append(key)
            continue
        
        # 检查是否在新模型中存在
        if key in model_state_dict:
            # 检查形状是否匹配
            if value.shape == model_state_dict[key].shape:
                new_state_dict[key] = value
                loaded_keys.append(key)
            else:
                print(f"  [形状不匹配] {key}: ckpt {value.shape} vs model {model_state_dict[key].shape}")
                skipped_keys.append(key)
        else:
            skipped_keys.append(key)
    
    # 检查新模型中有但 checkpoint 没有的键
    for key in model_state_dict.keys():
        if key not in new_state_dict:
            missing_keys.append(key)
    
    # 加载参数
    model.load_state_dict(new_state_dict, strict=False)
    
    return loaded_keys, skipped_keys, missing_keys


# 测试代码
if __name__ == '__main__':
    print("\n" + "="*70)
    print("测试 MultimodalSemanticComm 模型 - Checkpoint 兼容性测试")
    print("="*70)
    
    # 创建配置
    class Config:
        # 核心维度 (新规格)
        d_model = 256          # D
        n_facts = 30           # N
        d_compress = 32        # D_compress
        
        # 编码器
        img_backbone = 'resnet50'
        img_pretrained = True
        freeze_img_backbone = False
        
        text_model = 'prajjwal1/bert-tiny'
        freeze_bert_layers = 0
        
        n_mels = 128
        sample_rate = 16000
        freeze_audio_backbone = False
        
        # 融合 (6 层解码器)
        fusion_nheads = 8
        fusion_layers = 6
        fusion_dropout = 0.1
        
        # 信道
        use_energy_norm = True
        use_channel_layer = False
        
        # 头部
        head_dropout = 0.1
        max_relation_pairs = 100
        rel_use_global = True
        use_semantic_init = False
    
    # 创建词汇表
    vocab = {
        'object_idx_to_name': {i: f'obj_{i}' for i in range(151)},
        'pred_idx_to_name': {i: f'rel_{i}' for i in range(51)},
        'attribute_idx_to_name': {i: f'attr_{i}' for i in range(26)},
    }
    
    config = Config()
    
    print("\n=== Test 1: 模型初始化 ===")
    model = MultimodalSemanticComm(config, vocab)
    
    param_info = model.count_parameters()
    print(f"\n模型参数:")
    print(f"  总计: {param_info['total']:,}")
    print(f"  可训练: {param_info['trainable']:,}")
    print(f"\n组件分解:")
    for name, count in param_info['components'].items():
        print(f"  {name:20s}: {count:>12,}")
    
    print("\n" + "="*70)
    print("=== Test 2: 加载 Checkpoint 并检查兼容性 ===")
    
    checkpoint_path = "checkpoints/20260127-1959/cv_size640_lr0.0002_bs16_lora8_finetune_best_model.pt"
    
    # 检查文件是否存在
    if os.path.exists(checkpoint_path):
        loaded_keys, skipped_keys, missing_keys = load_checkpoint_with_adaptive_jscc(
            model, checkpoint_path, device='cpu'
        )
        
        print(f"\n参数加载统计:")
        print(f"  ✓ 成功加载: {len(loaded_keys)} 个参数")
        print(f"  ✗ 跳过 (旧信道模块): {len(skipped_keys)} 个参数")
        print(f"  ◆ 新增 (AdaptiveJSCC): {len(missing_keys)} 个参数")
        
        # 按模块分类显示
        print(f"\n跳过的旧参数 (前10个):")
        for key in skipped_keys[:10]:
            print(f"    - {key}")
        if len(skipped_keys) > 10:
            print(f"    ... 还有 {len(skipped_keys) - 10} 个")
        
        print(f"\n新增的参数 (adaptive_jscc):")
        jscc_keys = [k for k in missing_keys if k.startswith('adaptive_jscc.')]
        for key in jscc_keys[:10]:
            print(f"    + {key}")
        if len(jscc_keys) > 10:
            print(f"    ... 还有 {len(jscc_keys) - 10} 个")
        
        # 按组件统计加载情况
        print(f"\n按组件统计:")
        components = ['img_encoder', 'text_encoder', 'audio_encoder', 'fusion', 
                      'object_head', 'attribute_head', 'relation_head', 'adaptive_jscc']
        for comp in components:
            loaded_count = sum(1 for k in loaded_keys if k.startswith(comp + '.'))
            missing_count = sum(1 for k in missing_keys if k.startswith(comp + '.'))
            skipped_count = sum(1 for k in skipped_keys if k.startswith(comp + '.'))
            status = "✓" if loaded_count > 0 else ("◆ 新增" if missing_count > 0 else "✗")
            print(f"    {comp:20s}: 加载 {loaded_count:3d}, 跳过 {skipped_count:3d}, 新增 {missing_count:3d}  {status}")
        
        print("\n  ✓ Checkpoint 加载成功！编码器/融合器/Head 参数已保留，信道模块已替换")
    else:
        print(f"  ⚠ Checkpoint 文件不存在: {checkpoint_path}")
        print("  跳过 checkpoint 加载测试...")
    
    model.eval()
    
    # 创建虚拟批次
    print("\n" + "="*70)
    print("=== Test 3: CV 模式 ===")
    batch_size = 2
    batch = {
        'imgs': torch.randn(batch_size, 3, 640, 640),
        'texts': ["a person riding a bike", "a dog in the park"],
        'audios': torch.randn(batch_size, 16000 * 5)
    }
    
    with torch.no_grad():
        preds_cv = model(batch, mode='cv', predict_relations=True)
    
    print(f"预测结果:")
    print(f"  对象 logits: {preds_cv['obj_logits'].shape}")
    print(f"  属性 logits: {preds_cv['attr_logits'].shape}")
    print(f"  关系 logits: {preds_cv['rel_logits'].shape}")
    rel_pairs = preds_cv['rel_pairs']
    if isinstance(rel_pairs, list):
        print(f"  关系对: List[Tensor], len={len(rel_pairs)}, 每个形状: {[p.shape for p in rel_pairs[:2]]}...")
    else:
        print(f"  关系对: {rel_pairs.shape}")
    print("  ✓ CV 模式工作正常！")
    
    print("\n" + "="*70)
    print("=== Test 4: 通信模式 (O-A-R 分层传输) ===")
    for bw_mode in ['low', 'mid', 'high']:
        print(f"\n--- 带宽模式: {bw_mode} ---")
        with torch.no_grad():
            preds_comm, features = model(
                batch, mode='comm', snr_db=20, 
                predict_relations=True, return_features=True,
                return_intermediate=True, bandwidth_mode=bw_mode
            )
        
        print(f"  带宽占用: {preds_comm['bandwidth_ratio']:.1%}")
        print(f"  重建 MSE: {preds_comm['recon_mse']:.6f}")
        print(f"  重建损失详情: {preds_comm['recon_loss_dict']}")
        print(f"  对象 logits: {preds_comm['obj_logits'].shape}")
        print(f"  属性 logits: {preds_comm['attr_logits'].shape}")
        print(f"  关系 logits: {preds_comm['rel_logits'].shape}")
    
    print("\n  ✓ 通信模式 (O-A-R 分层传输) 工作正常！")
    
    print("\n" + "="*70)
    print("=== Test 5: 冻结/解冻 ===")
    model.freeze_backbone()
    model.freeze_language_model()
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"  冻结的参数: {frozen_params:,}")
    
    model.unfreeze_backbone()
    model.unfreeze_language_model()
    print("  ✓ 冻结/解冻工作正常！")
    
    print("\n" + "="*70)
    print("所有测试通过！✓")
    print("="*70)

