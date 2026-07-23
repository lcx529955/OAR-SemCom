"""
图像编码器：Image Encoder: ResNet-50 / Swin-Transformer Backbone + Flatten Feature Map

架构:
- Backbone: ResNet-50 或 Swin-Transformer (预训练)
- 移除最终的全连接层，保留空间特征图
- 1x1 卷积投影到 D 维度
- 展平为序列 + 2D 正弦位置编码
输出: (Batch, L_img, D) 其中 L_img = H' * W' (例如，对于 256x256 输入，L_img = 8*8=64)
"""

import torch
import torch.nn as nn
import torchvision
import math

# 导入 LoRA 上下文管理器
try:
    from ..lora.context import lora_task_context
except ImportError:
    lora_task_context = None


class PositionEmbeddingSine2D(nn.Module):
    """
    2D 正弦位置编码，用于空间特征图
    与 DETR 的位置编码相同
    """
    def __init__(self, d_model, temperature=10000, normalize=True, scale=None):
        super().__init__()
        self.d_model = d_model
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("标准化 normalize 应该为 True 如果传入了 scale")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, x):
        """
        参数:
            x: [B, C, H, W] 特征图
        返回:
            pos: [B, H*W, d_model] 展平的位置编码
        """
        B, C, H, W = x.shape
        device = x.device
        
        # 创建 2D 位置网格
        y_embed = torch.arange(H, dtype=torch.float32, device=device).unsqueeze(1).repeat(1, W)
        x_embed = torch.arange(W, dtype=torch.float32, device=device).unsqueeze(0).repeat(H, 1)
        
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (H + eps) * self.scale
            x_embed = x_embed / (W + eps) * self.scale
        
        # 创建正弦嵌入
        num_pos_feats = self.d_model // 2
        dim_t = torch.arange(num_pos_feats, dtype=torch.float32, device=device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / num_pos_feats)
        
        pos_x = x_embed[:, :, None] / dim_t  # [H, W, num_pos_feats]
        pos_y = y_embed[:, :, None] / dim_t  # [H, W, num_pos_feats]
        
        pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
        pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
        
        pos = torch.cat((pos_y, pos_x), dim=2)  # [H, W, d_model]
        pos = pos.flatten(0, 1)  # [H*W, d_model]
        pos = pos.unsqueeze(0).expand(B, -1, -1)  # [B, H*W, d_model]
        
        return pos


class ImageEncoder(nn.Module):
    """
    图像编码器：使用 ResNet-50 或 Swin-Transformer 骨干网络
    
    输入:
        - img: [B, 3, H, W] RGB 图像
    
    输出:
        - img_features: [B, L_img, D] 图像特征序列，带有 2D 位置编码
          其中 L_img = (H/32) * (W/32) 对于 ResNet-50
    """
    
    def __init__(self, 
                 d_model=256,              # 输出特征维度 D
                 backbone='resnet50',      # 'resnet50' 或 'swin_t'
                 pretrained=True,
                 freeze_backbone=False,
                 # 兼容性参数（忽略）
                 num_queries=None,
                 d_out=None,
                 nhead=None,
                 num_decoder_layers=None,
                 dim_feedforward=None,
                 dropout=None):
        super(ImageEncoder, self).__init__()
        
        self.d_model = d_model
        self.backbone_name = backbone
        
        # 构建骨干网络
        if backbone == 'resnet50':
            self._build_resnet50(pretrained)
            self.backbone_channels = 2048
            self.downsample_factor = 32
        elif backbone == 'swin_t':
            self._build_swin_transformer(pretrained)
            self.backbone_channels = 768
            self.downsample_factor = 32
        else:
            raise ValueError(f"未知的骨干网络: {backbone}")
        
        # 冻结骨干网络（如果指定）
        if freeze_backbone:
            self.freeze_backbone()
        
        # 1x1 卷积投影: backbone_channels -> d_model
        self.proj = nn.Conv2d(self.backbone_channels, d_model, kernel_size=1)
        
        # 2D 正弦位置编码
        self.pos_encoding = PositionEmbeddingSine2D(d_model)
        
        # 层归一化
        self.norm = nn.LayerNorm(d_model)
    
    def _build_resnet50(self, pretrained):
        """构建 ResNet-50 骨干网络"""
        if pretrained:
            weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1
        else:
            weights = None
        resnet = torchvision.models.resnet50(weights=weights)
        # 移除 avgpool 和 fc，保留到 layer4 的层
        # 输出: [B, 2048, H/32, W/32]
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
    
    def _build_swin_transformer(self, pretrained):
        """构建 Swin-Transformer-Tiny 骨干网络"""
        if pretrained:
            weights = torchvision.models.Swin_T_Weights.IMAGENET1K_V1
        else:
            weights = None
        swin = torchvision.models.swin_t(weights=weights)
        # 存储 swin 组件
        self._use_swin = True
        self.swin_features = swin.features
        self.swin_norm = swin.norm
        self.swin_permute = swin.permute
    
    def freeze_backbone(self):
        """冻结骨干网络参数"""
        if hasattr(self, 'backbone'):
            for param in self.backbone.parameters():
                param.requires_grad = False
        if hasattr(self, 'swin_features'):
            for param in self.swin_features.parameters():
                param.requires_grad = False
        print(f"[ImageEncoder] Backbone {self.backbone_name} frozen")
    
    def unfreeze_backbone(self):
        """解冻骨干网络参数"""
        if hasattr(self, 'backbone'):
            for param in self.backbone.parameters():
                param.requires_grad = True
        if hasattr(self, 'swin_features'):
            for param in self.swin_features.parameters():
                param.requires_grad = True
        print(f"[ImageEncoder] Backbone {self.backbone_name} unfrozen")
    
    def forward(self, img, task_id=None):
        """
        前向传播
        
        参数:
            img: [B, 3, H, W] 输入图像
            task_id: str 或 None，多任务 LoRA 的任务标识符
            
        返回:
            img_features: [B, L_img, D] 图像特征序列，带有位置编码
        """
        B = img.size(0)
        
        # 使用上下文管理器传播 LoRA 的 task_id
        if task_id is not None and lora_task_context is not None:
            with lora_task_context(task_id):
                x = self._forward_with_lora(img)
        else:
            x = self._forward_with_lora(img)
        
        # 获取位置编码
        pos = self.pos_encoding(x)  # [B, H'*W', D]
        
        # 展平空间维度
        B, D, H, W = x.shape
        x = x.flatten(2).permute(0, 2, 1)  # [B, H'*W', D]
        
        # 添加位置编码
        x = x + pos
        
        # 层归一化
        x = self.norm(x)
        
        return x  # [B, L_img, D]
    
    def _forward_with_lora(self, img):
        """使用上下文管理器支持 LoRA 的内部前向传播"""
        if self.backbone_name == 'swin_t' and hasattr(self, '_use_swin'):
            # Swin Transformer 前向传播
            x = self.swin_features(img)  # [B, H', W', C]
            x = self.swin_norm(x)
            x = x.permute(0, 3, 1, 2)  # [B, C, H', W']
        else:
            # ResNet 前向传播
            x = self.backbone(img)  # [B, 2048, H/32, W/32]
        
        # 投影到 d_model (LoRA 层会自动从上下文中检测 task_id)
        x = self.proj(x)  # [B, D, H', W']
        return x


# 测试代码
if __name__ == '__main__':
    print("测试 ImageEncoder...")
    
    # 测试 ResNet-50 骨干网络
    print("\n=== 测试 1: ResNet-50 骨干网络 ===")
    encoder = ImageEncoder(d_model=256, backbone='resnet50', pretrained=False)
    img = torch.randn(2, 3, 256, 256)
    features = encoder(img)
    print(f"  输入: {img.shape}")
    print(f"  输出: {features.shape}")
    # 256/32 = 8, so L_img = 8*8 = 64
    assert features.shape == (2, 64, 256), f"Expected (2, 64, 256), got {features.shape}"
    print("  ✓ ResNet-50 测试通过")
    
    # 测试参数数量
    print("\n=== 测试 2: 参数数量 ===")
    total_params = sum(p.numel() for p in encoder.parameters())
    trainable_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    print(f"  总参数量: {total_params:,}")
    print(f"  可训练参数量 : {trainable_params:,}")
    
    # 测试冻结/解冻
    print("\n=== 测试 3: 冻结/解冻 ===")
    encoder.freeze_backbone()
    trainable_after_freeze = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    print(f"  冻结后可训练参数量: {trainable_after_freeze:,}")
    encoder.unfreeze_backbone()
    trainable_after_unfreeze = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    print(f"  解冻后可训练参数量: {trainable_after_unfreeze:,}")
    
    print("\n✓ 所有 ImageEncoder 测试通过！")