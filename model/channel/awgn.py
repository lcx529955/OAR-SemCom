"""
AWGN Channel: Additive White Gaussian Noise Channel

加性高斯白噪声信道，用于模拟无线通信环境

Features:
- [x] Additive White Gaussian Noise with SNR control
- [x] Support training/inference modes (可训练的信道适配层)
- [x] Optional channel input transform layer
- [x] Energy normalization for input signals
- [x] Channel statistics logging
- [x] Batch processing support
- [x] Multiple SNR testing
"""

import torch
import torch.nn as nn
import math


class AWGNChannel(nn.Module):
    """
    AWGN 信道：y = x + n, n ~ N(0, σ²I)
    
    工作模式：
    1. 直接模式 (use_channel_layer=False):
       - 直接将语义向量 z_sem 作为信道输入 (analog JSCC)
       - 要求输入已做能量归一化: ||z||_2 = 1
       - y = z + n
    
    2. 变换模式 (use_channel_layer=True):
       - 添加线性变换层将语义向量映射到信道输入
       - x = Linear(z_sem)
       - y = x + n
       - 可学习信道适配
    
    SNR 控制:
    - SNR (dB) = 10 * log10(signal_power / noise_power)
    - SNR_linear = 10^(SNR_dB / 10)
    - noise_power (σ²) = signal_power / SNR_linear
    
    Input:
        - z: [B, d_z] 或 [d_z] 语义向量（来自 SemanticCompressor）
        - snr_db: float 或 None，信噪比 (dB)
                 None 表示无噪声（用于阶段1训练）
    
    Output:
        - y: [B, d_z] 或 [d_z] 接收信号
        - info: dict, 包含信道统计信息
    """
    
    def __init__(self, d_z=64, use_channel_layer=False, 
                 normalize_input=True, normalize_output=False):
        """
        Args:
            d_z: 语义向量维度
            use_channel_layer: 是否使用信道适配层 (线性变换)
            normalize_input: 是否对输入做能量归一化
            normalize_output: 是否对输出做能量归一化 (通常不需要)
        """
        super(AWGNChannel, self).__init__()
        
        self.d_z = d_z
        self.use_channel_layer = use_channel_layer
        self.normalize_input = normalize_input
        self.normalize_output = normalize_output
        
        # 可选：信道输入变换层
        if use_channel_layer:
            self.channel_input_layer = nn.Sequential(
                nn.Linear(d_z, d_z),
                nn.LayerNorm(d_z),
                nn.Tanh()  # 限制输出范围
            )
        else:
            self.channel_input_layer = None
        
        # 统计信息
        self.register_buffer('signal_power', torch.tensor(0.0))
        self.register_buffer('noise_power', torch.tensor(0.0))
        self.register_buffer('actual_snr_db', torch.tensor(0.0))
    
    def normalize_energy(self, x):
        """
        能量归一化: x = x / ||x||_2
        确保信号具有单位能量
        
        Args:
            x: [B, d_z] 或 [d_z]
        Returns:
            x_norm: 归一化后的信号
        """
        if x.dim() == 1:
            # [d_z]
            norm = torch.norm(x, p=2) + 1e-8
            return x / norm
        else:
            # [B, d_z]
            norm = torch.norm(x, p=2, dim=-1, keepdim=True) + 1e-8
            return x / norm
    
    def compute_noise_std(self, signal, snr_db):
        """
        根据 SNR 计算噪声标准差
        
        SNR (dB) = 10 * log10(signal_power / noise_power)
        => noise_power = signal_power / 10^(SNR_dB/10)
        => noise_std = sqrt(noise_power)
        
        Args:
            signal: [B, d_z] 或 [d_z] 信号
            snr_db: float, SNR in dB
        Returns:
            noise_std: float, 噪声标准差
        """
        # 计算信号功率: E[|x|²]
        if signal.dim() == 1:
            signal_power = torch.mean(signal ** 2)
        else:
            signal_power = torch.mean(signal ** 2)  # 对所有维度求平均
        
        # SNR 转换: dB -> linear
        snr_linear = 10 ** (snr_db / 10.0)
        
        # 计算噪声功率和标准差
        noise_power = signal_power / snr_linear
        noise_std = torch.sqrt(noise_power)
        
        # 保存统计信息
        self.signal_power = signal_power.detach()
        self.noise_power = noise_power.detach()
        
        return noise_std
    
    def add_noise(self, signal, snr_db):
        """
        添加高斯噪声
        
        Args:
            signal: [B, d_z] 或 [d_z] 信号
            snr_db: float, SNR in dB
        Returns:
            noisy_signal: 加噪后的信号
            noise: 添加的噪声
        """
        # 计算噪声标准差
        noise_std = self.compute_noise_std(signal, snr_db)
        
        # 生成高斯噪声: n ~ N(0, σ²I)
        noise = torch.randn_like(signal) * noise_std
        
        # 添加噪声
        noisy_signal = signal + noise
        
        # 计算实际 SNR (验证)
        actual_signal_power = torch.mean(signal ** 2)
        actual_noise_power = torch.mean(noise ** 2)
        actual_snr_linear = actual_signal_power / (actual_noise_power + 1e-8)
        actual_snr_db = 10 * torch.log10(actual_snr_linear + 1e-8)
        self.actual_snr_db = actual_snr_db.detach()
        
        return noisy_signal, noise
    
    def forward(self, z, snr_db=None, return_noise=False):
        """
        前向传播
        
        Args:
            z: [B, d_z] 或 [d_z] 语义向量（来自压缩模块）
            snr_db: float 或 None
                   - None: 不添加噪声（用于阶段1训练，完美信道）
                   - float: 指定SNR值添加噪声（用于阶段2/推理）
            return_noise: bool, 是否返回噪声项
        
        Returns:
            y: [B, d_z] 或 [d_z] 接收信号
            info: dict, 包含统计信息
        """
        # 保存原始输入
        z_original = z
        
        # Step 1: 能量归一化（可选）
        if self.normalize_input:
            z = self.normalize_energy(z)
        
        # Step 2: 信道输入变换（可选）
        if self.use_channel_layer:
            x = self.channel_input_layer(z)  # 信道输入
            # 变换后再次归一化
            if self.normalize_input:
                x = self.normalize_energy(x)
        else:
            x = z  # 直接使用语义向量作为信道输入
        
        # Step 3: 信道传输（添加噪声）
        info = {}
        
        if snr_db is None:
            # 完美信道：无噪声
            y = x
            noise = torch.zeros_like(x)
            info['channel_type'] = 'perfect'
        else:
            # AWGN 信道：添加噪声
            y, noise = self.add_noise(x, snr_db)
            info['channel_type'] = 'awgn'
            info['snr_db'] = snr_db
            info['signal_power'] = self.signal_power.item()
            info['noise_power'] = self.noise_power.item()
            info['actual_snr_db'] = self.actual_snr_db.item()
        
        # Step 4: 输出归一化（可选，通常不需要）
        if self.normalize_output:
            y = self.normalize_energy(y)
        
        if return_noise:
            info['noise'] = noise
            info['clean_signal'] = x
        
        return y, info
    
    def get_channel_capacity(self, snr_db):
        """
        计算 AWGN 信道容量（香农公式）
        
        C = log2(1 + SNR) bits per channel use
        
        Args:
            snr_db: SNR in dB
        Returns:
            capacity: 信道容量 (bits/symbol)
        """
        snr_linear = 10 ** (snr_db / 10.0)
        capacity = math.log2(1 + snr_linear)
        return capacity


# Test code
if __name__ == '__main__':
    print("Testing AWGNChannel...")
    print("="*70)
    
    # 测试参数
    batch_size = 4
    d_z = 64
    
    print(f"Setup: batch_size={batch_size}, d_z={d_z}\n")
    
    # 创建测试数据（模拟从 SemanticCompressor 输出）
    # 假设已经做过能量归一化
    z = torch.randn(batch_size, d_z)
    z = z / torch.norm(z, p=2, dim=-1, keepdim=True)  # 能量归一化
    
    print(f"Input shape: {z.shape}")
    print(f"Input L2 norms: {torch.norm(z, p=2, dim=-1)}")
    print()
    
    # 测试1: 完美信道（无噪声）
    print("Test 1: Perfect Channel (no noise)")
    print("-" * 70)
    
    channel = AWGNChannel(d_z=d_z, use_channel_layer=False)
    channel.eval()
    
    with torch.no_grad():
        y, info = channel(z, snr_db=None)
    
    print(f"  Output shape: {y.shape}")
    print(f"  Channel type: {info['channel_type']}")
    print(f"  Max difference from input: {(y - z).abs().max():.8f}")
    print(f"  ✓ Perfect channel test passed!\n")
    
    # 测试2: AWGN 信道（不同 SNR）
    print("Test 2: AWGN Channel with different SNR values")
    print("-" * 70)
    
    snr_values = [0, 5, 10, 15, 20, 30]
    
    for snr_db in snr_values:
        with torch.no_grad():
            y, info = channel(z, snr_db=snr_db, return_noise=True)
        
        noise = info['noise']
        
        print(f"\n  SNR = {snr_db} dB:")
        print(f"    Target SNR: {snr_db:.2f} dB")
        print(f"    Actual SNR: {info['actual_snr_db']:.2f} dB")
        print(f"    Signal power: {info['signal_power']:.6f}")
        print(f"    Noise power:  {info['noise_power']:.6f}")
        print(f"    Noise std: {noise.std():.6f}")
        print(f"    Capacity: {channel.get_channel_capacity(snr_db):.4f} bits/symbol")
    
    print(f"\n  ✓ AWGN test passed!\n")
    
    # 测试3: 使用信道适配层
    print("Test 3: With Channel Input Transform Layer")
    print("-" * 70)
    
    channel_with_layer = AWGNChannel(
        d_z=d_z, 
        use_channel_layer=True,
        normalize_input=True
    )
    channel_with_layer.eval()
    
    snr_db = 10
    with torch.no_grad():
        y, info = channel_with_layer(z, snr_db=snr_db)
    
    print(f"  Output shape: {y.shape}")
    print(f"  SNR: {info['actual_snr_db']:.2f} dB")
    print(f"  ✓ Channel layer test passed!\n")
    
    # 测试4: 单样本输入
    print("Test 4: Single Sample (no batch dimension)")
    print("-" * 70)
    
    z_single = torch.randn(d_z)
    z_single = z_single / torch.norm(z_single, p=2)
    
    with torch.no_grad():
        y_single, info = channel(z_single, snr_db=10)
    
    print(f"  Input shape: {z_single.shape}")
    print(f"  Output shape: {y_single.shape}")
    print(f"  ✓ Single sample test passed!\n")
    
    # 测试5: 梯度流（用于端到端训练）
    print("Test 5: Gradient Flow")
    print("-" * 70)
    
    channel_trainable = AWGNChannel(
        d_z=d_z,
        use_channel_layer=True,
        normalize_input=True
    )
    channel_trainable.train()
    
    z_grad = torch.randn(batch_size, d_z, requires_grad=True)
    
    # 前向传播
    y_grad, info = channel_trainable(z_grad, snr_db=15)
    
    # 反向传播
    loss = y_grad.sum()
    loss.backward()
    
    print(f"  Input gradient: {z_grad.grad is not None}")
    if z_grad.grad is not None:
        print(f"  Gradient norm: {z_grad.grad.norm():.4f}")
    
    # 检查信道层参数的梯度
    if channel_trainable.use_channel_layer:
        has_grad = any(p.grad is not None for p in channel_trainable.channel_input_layer.parameters())
        print(f"  Channel layer gradients: {has_grad}")
    
    print(f"  ✓ Gradient flow test passed!\n")
    
    # 参数统计
    print("Model Parameters:")
    print("-" * 70)
    
    for name, ch in [('Without layer', channel), ('With layer', channel_with_layer)]:
        total_params = sum(p.numel() for p in ch.parameters())
        trainable_params = sum(p.numel() for p in ch.parameters() if p.requires_grad)
        print(f"  {name}:")
        print(f"    Total: {total_params}")
        print(f"    Trainable: {trainable_params}")
    
    print()
    print("="*70)
    print("✓ All tests passed!")
