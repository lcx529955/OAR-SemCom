"""
音频编码器： Mel-spectrogram + CNN (VGGish-style)

架构:
- 从波形中提取 Mel-spectrogram
- CNN 主干网络 (ResNet-18 适配谱图)
- 输出: 展平空间特征, 无全局池化
- 投影到 D 维度
输出: (Batch, L_aud, D) 其中 L_aud = 时间帧数 (取决于音频长度和 hop_length)
"""

import math
import torch
import torch.nn as nn
import torchvision
import torchaudio

# 导入 LoRA 上下文管理器
try:
    from ..lora.context import lora_task_context
except ImportError:
    lora_task_context = None


class PositionEmbeddingSine1D(nn.Module):
    """1D 正弦位置编码，用于时间特征"""
    def __init__(self, d_model, max_len=5000, temperature=10000):
        super().__init__()
        self.d_model = d_model
        self.temperature = temperature
        
        # 预计算位置编码
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(temperature) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        参数:
            x: [B, L, D] or just L (sequence length)
        返回:
            pos_encoding: [L, D] 位置编码
        """
        if isinstance(x, int):
            seq_len = x
        else:
            seq_len = x.shape[1]
        return self.pe[:seq_len, :]


class AudioEncoder(nn.Module):
    """
    音频编码器：使用 Mel-spectrogram + CNN
    
    输入:
        - waveforms: [B, audio_length] 音频波形
    
    输出:
        - audio_features: [B, L_aud, D] 音频特征序列
    """
    
    def __init__(self, 
                 d_model=256,                          # 输出维度 D
                 n_mels=128,                           # Mel 频率数
                 sample_rate=16000,                    # 采样率
                 n_fft=1024,                           # FFT 窗口大小
                 hop_length=512,                       # Hop 长度
                 freeze_backbone=False,               # 冻结 CNN
                 # 兼容性参数（忽略）
                 d_out=None):
        super(AudioEncoder, self).__init__()
        
        self.d_model = d_model
        self.n_mels = n_mels
        self.sample_rate = sample_rate
        
        # Mel-spectrogram transform
        # 输入: [B, audio_length] -> 输出: [B, n_mels, time_frames]
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            power=2.0,  # 功率谱
        )
        
        # 将幅度谱转换为分贝尺度以获得更好的范围
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()
        
        # CNN 主干网络: 适配谱图的 ResNet-18
        resnet18 = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        
        # 修改第一层卷积以接受 1 通道输入 (mel-spectrogram)
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # 使用预训练权重初始化 (在通道维度上取平均)
        self.conv1.weight.data = resnet18.conv1.weight.data.mean(dim=1, keepdim=True)
        
        self.bn1 = resnet18.bn1
        self.relu = resnet18.relu
        self.maxpool = resnet18.maxpool
        
        self.layer1 = resnet18.layer1  # 64 通道
        self.layer2 = resnet18.layer2  # 128 通道
        self.layer3 = resnet18.layer3  # 256 通道
        self.layer4 = resnet18.layer4  # 512 通道 (输出)
        
        # 投影层: 512 (ResNet 输出) -> d_model
        # 使用 Conv1d 在通道维度上进行投影
        self.proj = nn.Conv2d(512, d_model, kernel_size=1)
        
        # 1D 时间序列位置编码
        self.pos_encoding = PositionEmbeddingSine1D(d_model)
        
        # 输出的 LayerNorm
        self.layer_norm = nn.LayerNorm(d_model)
        
        # 如果指定，冻结主干网络
        if freeze_backbone:
            self.freeze_backbone()
    
    def freeze_backbone(self):
        """冻结 CNN 主干网络参数"""
        for name, param in self.named_parameters():
            if 'proj' not in name and 'layer_norm' not in name:
                param.requires_grad = False
        print("[AudioEncoder] CNN 主干网络已冻结")
    
    def unfreeze_backbone(self):
        """解冻 CNN 主干网络参数"""
        for param in self.parameters():
            param.requires_grad = True
        print("[AudioEncoder] CNN 主干网络已解冻")
    
    def extract_mel_spectrogram(self, waveforms):
        """将波形转换为 Mel 频谱图"""
        # waveforms: [B, audio_length]
        # mel_spec: [B, n_mels, time_frames]
        mel_spec = self.mel_transform(waveforms)
        
        # 转换为分贝尺度
        mel_spec_db = self.amplitude_to_db(mel_spec)
        
        # 为 CNN 添加通道维度: [B, 1, n_mels, time_frames]
        mel_spec_db = mel_spec_db.unsqueeze(1)
        
        return mel_spec_db
    
    def forward(self, waveforms, task_id=None):
        """
        前向传播
        
        参数:
            waveforms: [B, audio_length] 音频波形
            task_id: str 或 None, 多任务 LoRA 的任务标识符
        
        返回:
            audio_features: [B, L_aud, D] 音频特征序列
        """
        # 将波形转换为 Mel 频谱图
        mel_spec = self.extract_mel_spectrogram(waveforms)  # [B, 1, n_mels, time_frames]
        
        # 使用上下文管理器传播 LoRA task_id
        if task_id is not None and lora_task_context is not None:
            with lora_task_context(task_id):
                x = self._forward_cnn(mel_spec)
        else:
            x = self._forward_cnn(mel_spec)
        
        B, D, H, W = x.shape
        
        # 展平空间维度并转置
        # 将时间 (W) 视为序列，在频率 (H) 上进行池化
        x = x.mean(dim=2)  # [B, D, W] - 在频率维度上池化
        x = x.permute(0, 2, 1)  # [B, W, D] - W 是时间序列
        
        # 添加位置编码
        L_aud = x.shape[1]
        pos_enc = self.pos_encoding(L_aud)  # [L_aud, D]
        x = x + pos_enc.unsqueeze(0)  # [B, L_aud, D]
        
        # LayerNorm
        audio_features = self.layer_norm(x)  # [B, L_aud, D]
        
        return audio_features
    
    def _forward_cnn(self, mel_spec):
        """内部 CNN 前向传播，支持通过上下文的 LoRA"""
        x = self.conv1(mel_spec)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)  # [B, 512, H, W]
        
        # 投影到 d_model (LoRA 层会自动从上下文中检测 task_id)
        x = self.proj(x)  # [B, D, H, W]
        return x

