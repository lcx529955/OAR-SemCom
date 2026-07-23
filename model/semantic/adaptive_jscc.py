"""
自适应联合源信道编码模块 (Adaptive JSCC)

实现 O-A-R 分层传输：
- 目标层 (Object): 最高优先级，始终传输
- 关系层 (Relation): 中等优先级
- 属性层 (Attribute): 较低优先级

带宽模式:
- 'low': 仅传输目标层 (1x 带宽)
- 'mid': 传输目标层 + 关系层 (2x 带宽)  
- 'high': 传输全部三层 (3x 带宽)

物理层实现:
- 发送端: 根据模式裁剪特征，拼接后发送
- 信道: 仅承载被选中的数据
- 接收端: 拆分数据，补全缺失部分
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SemanticEncoder(nn.Module):
    """语义压缩编码器"""
    
    def __init__(self, d_in, d_compress, hidden_dim=None, use_layer_norm=True):
        super().__init__()
        
        if hidden_dim is None:
            hidden_dim = d_in // 2
        
        self.net = nn.Sequential(
            # 1. 关键：先把输入强行拉回标准正态分布 (Mean=0, Std=1)
            # 这解决了 fusion_obj 分布不可控的问题
            nn.LayerNorm(d_in),
            
            # 2. 压缩 (用两层，给一点非线性能力)
            nn.Linear(d_in, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_compress)
        )
    
    def forward(self, x):
        return self.net(x)


class SemanticDecoder(nn.Module):
    """语义解码器"""
    
    def __init__(self, d_compress, d_out, hidden_dim=None, use_layer_norm=True):
        super().__init__()
        
        if hidden_dim is None:
            hidden_dim = d_out // 2
        
        self.net = nn.Sequential(
            nn.Linear(d_compress, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_out)
            # Decoder 输出不需要 LayerNorm，让它自由拟合输入的幅度
        )
    
    def forward(self, z):
        return self.net(z)


class Channel(nn.Module):
    """统一信道模型: awgn / rayleigh / rician

    关键设计：
    1. 带宽(BW) 和 信噪比(SNR) 是正交的两个维度
       - BW 决定 payload 长度 L（传多少数据）
       - SNR 决定噪声强度（数据有多脏）

    2. 噪声功率计算考虑了实际传输的数据量
       - noise_std = sqrt(total_energy / (2 * B * L * SNR_linear))
       - L 随 BW 变化：low=N*Dc, mid=2*N*Dc, high=3*N*Dc
       - 保证不同 BW / 不同信道下的 SNR 定义一致

    3. 信道类型:
       - 'awgn'    : y = x + n              （与旧实现逐位一致，复现旧结果）
       - 'rayleigh': 复符号块衰落 + 接收端完美 CSI 均衡  h ~ CN(0,1)
       - 'rician'  : 同上，含 LOS 分量, K=rician_k; K→∞ 退化为 AWGN, K=0 退化为 Rayleigh
       衰落处理: 实值 [B,L] 配对成复符号 [B,L/2]
         x_c = pair(x);  y_c = h ⊙ x_c + n_c;  x̂_c = conj(h)/|h|² ⊙ y_c = x_c + n_c/h

    4. 评估时也添加噪声（除非显式禁用）
       - 只有 disable_noise=True 或 snr_db=None 时才跳过噪声
    """

    def __init__(self, channel_type='awgn', rician_k=2.0,
                 fading_block_len=0, disable_noise=False):
        """
        参数:
            channel_type: 'awgn' / 'rayleigh' / 'rician'
            rician_k: Rician K 因子 (LOS/NLOS 功率比)
            fading_block_len: 每个信道增益 h 覆盖的连续符号数; 0 表示整条 payload 共享一个 h(块衰落), 1 表示快衰落
            disable_noise: 调试开关, 关闭噪声
        """
        super().__init__()
        self.channel_type = channel_type
        self.rician_k = rician_k
        self.fading_block_len = fading_block_len
        self.disable_noise = disable_noise

    def _sample_h(self, B, n_sym, device, dtype):
        """采样复信道增益 h: [B, n_sym] complex, E[|h|²]=1"""
        blk = self.fading_block_len if self.fading_block_len > 0 else n_sym
        n_blk = (n_sym + blk - 1) // blk
        # 复高斯 CN(0,1): 实虚部各 N(0, 1/2)
        hr = torch.randn(B, n_blk, device=device, dtype=dtype) / math.sqrt(2)
        hi = torch.randn(B, n_blk, device=device, dtype=dtype) / math.sqrt(2)
        h_nlos = torch.complex(hr, hi)
        if self.channel_type == 'rician':
            K = self.rician_k
            los = math.sqrt(K / (K + 1.0))
            sca = math.sqrt(1.0 / (K + 1.0))
            h = los * torch.complex(torch.ones_like(hr), torch.zeros_like(hi)) + sca * h_nlos
        else:  # rayleigh
            h = h_nlos
        # 扩展回每符号, 并裁剪到 n_sym
        h = h.repeat_interleave(blk, dim=1)[:, :n_sym]
        return h

    def forward(self, x, snr_db=20.0):
        """
        参数:
            x: [B, L] 发送信号 (已展平，L 随 BW 变化，L 恒为偶数)
            snr_db: 信噪比 (dB)
        返回:
            y: [B, L] 接收信号
            info: dict 信道信息
        """
        # 仅在显式禁用噪声或 snr_db 为 None 时跳过噪声
        if self.disable_noise or snr_db is None:
            return x, {'noise': None, 'snr_db': snr_db,
                       'channel_type': self.channel_type,
                       'noise_disabled': True}

        B, L = x.shape  # L 随 bandwidth_mode 变化

        # 计算整个 batch 的总信号能量
        total_energy = torch.sum(x ** 2)
        # SNR (线性)
        snr_linear = 10 ** (snr_db / 10)
        # 噪声标准差(每实维): sqrt(E_signal / (2 * num_symbols * SNR))
        noise_std = torch.sqrt(total_energy / (2 * B * L * snr_linear))

        if self.channel_type == 'awgn':
            # ===== AWGN: y = x + n (与旧实现逐位一致) =====
            noise = noise_std * torch.randn_like(x)
            y = x + noise
            return y, {
                'noise': noise,
                'snr_db': snr_db,
                'noise_std': noise_std.item(),
                'signal_energy': total_energy.item(),
                'num_symbols': B * L,
                'channel_type': 'awgn',
                'noise_disabled': False
            }

        # ===== 衰落信道: 实值 [B,L] -> 复符号 [B,L/2] =====
        # view_as_complex 不支持 BFloat16 (AMP autocast), 统一在 float32 下计算后转回
        orig_dtype = x.dtype
        xf = x.float()
        nstd = noise_std.float()
        x_c = torch.view_as_complex(xf.view(B, L // 2, 2).contiguous())  # [B, L/2]
        h = self._sample_h(B, L // 2, x.device, torch.float32)           # [B, L/2]
        # 复噪声: 实虚部各 noise_std (与实值 AWGN 每实维方差一致)
        n_c = torch.complex(nstd * torch.randn_like(x_c.real),
                            nstd * torch.randn_like(x_c.imag))
        y_c = h * x_c + n_c
        # 接收端完美 CSI 均衡: x̂ = conj(h)/|h|² · y = x + n/h
        x_hat_c = y_c * torch.conj(h) / (h.abs() ** 2 + 1e-12)
        y = torch.view_as_real(x_hat_c).reshape(B, L).to(orig_dtype)    # 还原实值 [B,L]

        return y, {
            'noise': None,
            'snr_db': snr_db,
            'noise_std': noise_std.item(),
            'signal_energy': total_energy.item(),
            'num_symbols': B * L,
            'channel_type': self.channel_type,
            'rician_k': self.rician_k,
            'h_abs_mean': h.abs().mean().item(),
            'noise_disabled': False
        }


# 向后兼容别名: 旧代码引用 AWGNChannel 仍可用 (默认 awgn 行为)
AWGNChannel = Channel


class AdaptiveJSCC(nn.Module):
    """
    自适应联合源信道编码模块
    
    实现 O-A-R 分层传输，支持三种带宽模式（优先级 Object > Relation > Attribute）：
    - 'low': 仅传输目标层 (Object)
    - 'mid': 传输目标层 + 关系层 (Object + Relation)
    - 'high': 传输全部三层 (Object + Relation + Attribute)
    
    架构:
        编码: fusion_obj/attr/rel → enc_obj/attr/rel → tx_obj/attr/rel
        打包: 根据模式拼接 → tx_payload (变长)
        信道: tx_payload → rx_payload (AWGN)
        拆包: rx_payload → rx_obj/attr/rel (缺失部分补零)
        解码: rx_obj/attr/rel → dec_obj/attr/rel → rec_obj/attr/rel
    """
    
    BANDWIDTH_MODES = ['low', 'mid', 'high']
    
    def __init__(self, d_model, d_compress, hidden_dim=None, use_layer_norm=True, disable_noise=False,
                 channel_type='awgn', rician_k=2.0, fading_block_len=0, priority_order='ORA'):
        """
        参数:
            d_model: 特征维度 (D=256)
            d_compress: 压缩维度 (D_compress=32)
            hidden_dim: 编码器/解码器隐藏层维度
            use_layer_norm: 是否使用层归一化
            disable_noise: 关闭信道噪声（调试用）
            channel_type: 信道类型 'awgn' / 'rayleigh' / 'rician'
            rician_k: Rician K 因子
            fading_block_len: 衰落块长度 (0=块衰落, 1=快衰落)
            priority_order: 优先级排序 'ORA'(标准 mid=obj+rel) / 'OAR'(消融 mid=obj+attr)
        """
        super().__init__()
        self.priority_order = priority_order
        
        self.d_model = d_model
        self.d_compress = d_compress
        
        if hidden_dim is None:
            hidden_dim = d_model // 2
        
        # ===== 三个独立的编码器 =====
        self.enc_obj = SemanticEncoder(d_model, d_compress, hidden_dim, use_layer_norm)
        self.enc_attr = SemanticEncoder(d_model, d_compress, hidden_dim, use_layer_norm)
        self.enc_rel = SemanticEncoder(d_model, d_compress, hidden_dim, use_layer_norm)
        
        # ===== 信道 (awgn / rayleigh / rician) =====
        self.channel = Channel(channel_type=channel_type, rician_k=rician_k,
                               fading_block_len=fading_block_len, disable_noise=disable_noise)
        
        # ===== 三个独立的解码器 =====
        self.dec_obj = SemanticDecoder(d_compress, d_model, hidden_dim, use_layer_norm)
        self.dec_attr = SemanticDecoder(d_compress, d_model, hidden_dim, use_layer_norm)
        self.dec_rel = SemanticDecoder(d_compress, d_model, hidden_dim, use_layer_norm)
        
        print(f"[AdaptiveJSCC] 初始化完成:")
        print(f"  - 特征维度 D={d_model}, 压缩维度 D_compress={d_compress}")
        print(f"  - 压缩比: {d_model / d_compress:.1f}x 每个 token")
        print(f"  - 带宽模式: low (1x), mid (2x), high (3x)")
        print(f"  - 信道: {channel_type}" + (f" (K={rician_k})" if channel_type == 'rician' else ""))
        print(f"  - 噪声: {'关闭' if disable_noise else '开启'}")
    
    def get_bandwidth_ratio(self, mode):
        """获取带宽占用比例"""
        if mode == 'low':
            return 1.0 / 3.0  # 仅 obj
        elif mode == 'mid':
            return 2.0 / 3.0  # obj + rel
        else:  # 'high'
            return 1.0  # 全部
    
    def forward(self, fusion_obj, fusion_attr, fusion_rel,
                bandwidth_mode='high', snr_db=20.0, return_extras=False,
                channel_type=None, rician_k=None, fading_block_len=None,
                priority_order=None):
        """
        前向传播
        
        参数:
            fusion_obj: [B, N, D] 目标层融合特征
            fusion_attr: [B, N, D] 属性层融合特征
            fusion_rel: [B, N, D] 关系层融合特征
            bandwidth_mode: str, 'low'/'mid'/'high'
            snr_db: float, 信噪比 (dB)
            return_extras: bool, 是否返回额外信息
            
        返回:
            rec_obj: [B, N, D] 重建的目标特征
            rec_attr: [B, N, D] 重建的属性特征
            rec_rel: [B, N, D] 重建的关系特征
            extras: dict (如果 return_extras=True)
        """
        B, N, D = fusion_obj.shape
        device = fusion_obj.device
        # 优先级排序: 'ORA'(默认 mid=obj+rel) / 'OAR'(消融 mid=obj+attr)
        priority_order = priority_order or getattr(self, 'priority_order', 'ORA')

        # ========== 1. 独立编码 ==========
        tx_obj = self.enc_obj(fusion_obj)    # [B, N, D_c]
        tx_attr = self.enc_attr(fusion_attr)  # [B, N, D_c]
        tx_rel = self.enc_rel(fusion_rel)    # [B, N, D_c]
        
        D_c = self.d_compress
        
        # ========== 2. 物理层打包 (变长传输) ==========
        # 将 3D tensor 展平为 2D 以便拼接
        tx_obj_flat = tx_obj.view(B, -1)      # [B, N*D_c]
        tx_attr_flat = tx_attr.view(B, -1)    # [B, N*D_c]
        tx_rel_flat = tx_rel.view(B, -1)      # [B, N*D_c]
        
        if bandwidth_mode == 'low':
            # 仅传输目标层
            tx_payload = tx_obj_flat
            transmitted_layers = ['obj']
        elif bandwidth_mode == 'mid':
            if priority_order == 'OAR':
                # 消融: 目标层 + 属性层
                tx_payload = torch.cat([tx_obj_flat, tx_attr_flat], dim=1)
                transmitted_layers = ['obj', 'attr']
            else:  # 'ORA' 标准: 目标层 + 关系层 (关系优先级高于属性)
                tx_payload = torch.cat([tx_obj_flat, tx_rel_flat], dim=1)
                transmitted_layers = ['obj', 'rel']
        else:  # 'high'
            # 传输全部三层
            tx_payload = torch.cat([tx_obj_flat, tx_rel_flat, tx_attr_flat], dim=1)
            transmitted_layers = ['obj', 'rel', 'attr']
        
        # 记录实际传输的数据量
        actual_symbols = tx_payload.shape[1]
        max_symbols = 3 * N * D_c
        bandwidth_ratio = actual_symbols / max_symbols
        
        # ========== 3. 过信道 ==========
        # 评估时可临时覆盖信道类型, 无需重建模型即可切换 awgn/rayleigh/rician
        if channel_type is not None:
            self.channel.channel_type = channel_type
        if rician_k is not None:
            self.channel.rician_k = rician_k
        if fading_block_len is not None:
            self.channel.fading_block_len = fading_block_len
        rx_payload, channel_info = self.channel(tx_payload, snr_db=snr_db)
        
        # ========== 4. 接收端拆包与补全 ==========
        segment_size = N * D_c  # 每个层的数据量
        
        if bandwidth_mode == 'low':
            # 仅收到 obj
            rx_obj_flat = rx_payload
            rx_attr_flat = torch.zeros(B, segment_size, device=device)
            rx_rel_flat = torch.zeros(B, segment_size, device=device)
        elif bandwidth_mode == 'mid':
            if priority_order == 'OAR':
                # 收到 obj + attr
                rx_obj_flat, rx_attr_flat = torch.split(rx_payload, segment_size, dim=1)
                rx_rel_flat = torch.zeros(B, segment_size, device=device)
            else:  # 'ORA' 收到 obj + rel
                rx_obj_flat, rx_rel_flat = torch.split(rx_payload, segment_size, dim=1)
                rx_attr_flat = torch.zeros(B, segment_size, device=device)
        else:  # 'high'
            # 收到全部 (顺序: obj, rel, attr)
            rx_obj_flat, rx_rel_flat, rx_attr_flat = torch.split(rx_payload, segment_size, dim=1)
        
        # 恢复 3D 形状
        rx_obj = rx_obj_flat.view(B, N, D_c)
        rx_attr = rx_attr_flat.view(B, N, D_c)
        rx_rel = rx_rel_flat.view(B, N, D_c)
        
        # ========== 5. 语义解码 ==========
        rec_obj = self.dec_obj(rx_obj)    # [B, N, D]
        rec_attr = self.dec_attr(rx_attr)  # [B, N, D]
        rec_rel = self.dec_rel(rx_rel)    # [B, N, D]
        
        if return_extras:
            extras = {
                'bandwidth_mode': bandwidth_mode,
                'bandwidth_ratio': bandwidth_ratio,
                'actual_symbols': actual_symbols,
                'max_symbols': max_symbols,
                'transmitted_layers': transmitted_layers,
                'snr_db': snr_db,
                'channel_info': channel_info,
                # 压缩后的特征（用于分析）
                'tx_obj': tx_obj,
                'tx_attr': tx_attr,
                'tx_rel': tx_rel,
                'rx_obj': rx_obj,
                'rx_attr': rx_attr,
                'rx_rel': rx_rel,
            }
            return rec_obj, rec_attr, rec_rel, extras
        
        return rec_obj, rec_attr, rec_rel
    
    def compute_recon_loss(self, fusion_obj, fusion_attr, fusion_rel,
                           rec_obj, rec_attr, rec_rel, bandwidth_mode='high',
                           loss_type='cosine_l1', priority_order=None):
        """
        计算重建损失 (仅对实际传输的层计算)
        
        关键设计 (DDP 兼容):
        - 未传输的层: 用 0.0 * output.sum() 截断梯度，但保持计算图完整
        - 这样 DDP 不会因为 "unused parameters" 而报错
        
        参数:
            fusion_*: 原始融合特征
            rec_*: 重建特征
            bandwidth_mode: 带宽模式
            loss_type: 损失类型
            
        返回:
            recon_loss: 重建损失
            loss_dict: 各层损失详情
        """
        def calc_loss(rec, target):
            # Cosine + L1 组合损失
            # Cosine: 保证方向正确（对幅度不敏感）
            # L1: 保证幅度正确
            # 展平到 [B, -1] 计算 cosine
            rec_flat = rec.reshape(rec.size(0), -1)
            target_flat = target.reshape(target.size(0), -1)
            cos_sim = F.cosine_similarity(rec_flat, target_flat, dim=-1).mean()
            loss_cosine = 1 - cos_sim
            loss_l1 = F.l1_loss(rec, target)
            # 组合：前期靠 Cosine 找方向，靠 L1 找幅度
            return 10.0 * loss_cosine + 1.0 * loss_l1
        
        priority_order = priority_order or getattr(self, 'priority_order', 'ORA')
        # 实际传输 rel 的条件: high, 或 (mid 且 ORA); 传输 attr 的条件: high, 或 (mid 且 OAR)
        rel_active = (bandwidth_mode == 'high') or (bandwidth_mode == 'mid' and priority_order == 'ORA')
        attr_active = (bandwidth_mode == 'high') or (bandwidth_mode == 'mid' and priority_order == 'OAR')

        # ===== Object Loss: 永远计算 =====
        loss_obj = calc_loss(rec_obj, fusion_obj)
        recon_loss = loss_obj
        loss_dict = {'loss_obj': loss_obj.item()}

        # ===== Relation Loss: 仅对实际传输 rel 的模式计算 =====
        if rel_active:
            loss_rel = calc_loss(rec_rel, fusion_rel)
            recon_loss = recon_loss + loss_rel
            loss_dict['loss_rel'] = loss_rel.item()
        else:
            # 未传输: 用 0.0 * sum() 截断梯度但保持计算图 (安抚 DDP)
            recon_loss = recon_loss + 0.0 * rec_rel.sum()

        # ===== Attribute Loss: 仅对实际传输 attr 的模式计算 =====
        if attr_active:
            loss_attr = calc_loss(rec_attr, fusion_attr)
            recon_loss = recon_loss + loss_attr
            loss_dict['loss_attr'] = loss_attr.item()
        else:
            # low/mid 模式: 用 0.0 * sum() 截断梯度但保持计算图 (安抚 DDP)
            recon_loss = recon_loss + 0.0 * rec_attr.sum()
        
        # 归一化：除以实际参与计算的层数
        num_active_layers = {'low': 1, 'mid': 2, 'high': 3}[bandwidth_mode]
        recon_loss = recon_loss / num_active_layers
        
        loss_dict['loss_type'] = loss_type
        loss_dict['num_active_layers'] = num_active_layers
        return recon_loss, loss_dict
