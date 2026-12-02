import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# =========================================================================
# =========================================================================
class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


# =========================================================================
# [Helper 1] Modern ECG Block (Pseudo-1D)
# 物理意义：严格限制卷积在时间维，导联间无空间卷积
# =========================================================================
class ModernECGBlock(nn.Module):
    def __init__(self, dim, kernel_size=31, drop_path=0., layer_scale_init=1e-6):
        super().__init__()
        # Depthwise Conv: Groups=dim, Height=1
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=(1, kernel_size),
                                padding=(0, kernel_size // 2), groups=dim)

        self.norm = nn.LayerNorm(dim, eps=1e-6)

        # Pointwise Convs (Channel Mixing)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)

        self.gamma = nn.Parameter(layer_scale_init * torch.ones((dim)),
                                  requires_grad=True) if layer_scale_init > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # [B, H, W, C]
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)
        x = input + self.drop_path(x)
        return x


# =========================================================================
# [Helper 2] ECG Positional Embedding
# =========================================================================
class ECGPositionalEmbedding(nn.Module):
    def __init__(self, num_leads, max_time, dim):
        super().__init__()
        self.lead_embed = nn.Parameter(torch.randn(1, num_leads, 1, dim) * 0.02)
        self.time_proj = nn.Linear(1, dim)

    def forward(self, x):
        B, C, H, W = x.shape
        grid = torch.linspace(-1, 1, W, device=x.device).view(1, 1, W, 1)
        t_emb = self.time_proj(grid)
        curr_leads = min(H, self.lead_embed.shape[1])
        l_emb = self.lead_embed[:, :curr_leads, :, :]
        # Space + Time
        pos = t_emb.permute(0, 3, 1, 2) + l_emb.permute(0, 3, 1, 2)
        return pos

    # =========================================================================


# [Helper 3] Refined CrossScaleViT (OOM Fixed: Lead-wise Attention)

# =========================================================================
class RefinedCrossScaleViT(nn.Module):
    def __init__(self, dim, shallow_dim, num_heads=8):
        super().__init__()

        # 降维投影
        self.kv_proj = nn.Conv2d(shallow_dim, dim, kernel_size=(1, 8), stride=(1, 8))
        self.pos_embed_layer = ECGPositionalEmbedding(num_leads=12, max_time=4096, dim=dim)

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True, dropout=0.1)

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(dim * 4, dim)
        )
        self.norm_ffn = nn.LayerNorm(dim)
        self.ls = nn.Parameter(1e-5 * torch.ones(dim))

    def forward(self, x_deep, x_shallow):
        B, C, H, W = x_deep.shape
        # x_deep: [B, 256, 12, 512]

        # 1. 注入位置编码 (保持 4D 结构，确保 Lead Info 被正确加入)
        pos_deep = self.pos_embed_layer(x_deep)
        x_deep_pos = x_deep + pos_deep

        x_shallow_tok = self.kv_proj(x_shallow)  # [B, 256, 12, 128]
        pos_shallow = self.pos_embed_layer(x_shallow_tok)
        x_shallow_pos = x_shallow_tok + pos_shallow

        # =================================================================
        # [Critical Fix] Lead-wise Reshape
        # 动作：[B, C, H, W] -> [B, H, W, C] -> [B*H, W, C]
        # 意义：将 12 个导联视为独立的样本进行 Attention，互不干扰
        # =================================================================
        q = x_deep_pos.permute(0, 2, 3, 1).reshape(B * H, W, C)

        W_s = x_shallow_pos.shape[3]
        k = x_shallow_pos.permute(0, 2, 3, 1).reshape(B * H, W_s, C)

        # 2. Attention (显存消耗降低 ~12 倍)
        q = self.norm_q(q)
        k = self.norm_kv(k)
        attn_out, _ = self.cross_attn(query=q, key=k, value=k)

        # 3. Residual & FFN
        # 此时 attn_out 是 [B*H, W, C]
        # 恢复形状用于残差连接: [B*H, W, C] -> [B, H, W, C] -> [B, C, H, W]
        attn_out = attn_out.view(B, H, W, C).permute(0, 3, 1, 2)

        x = x_deep + self.ls.view(C, 1, 1) * attn_out  # LayerScale 广播

        # FFN (同样使用 Permute 处理)
        x_perm = x.permute(0, 2, 3, 1)  # [B, H, W, C]
        x_out = x_perm + self.ffn(self.norm_ffn(x_perm))

        return x_out.permute(0, 3, 1, 2)


# =========================================================================
# [Helper 4] FPN Fusion
# =========================================================================
class FPNFusion(nn.Module):
    def __init__(self, dims, out_dim=128):
        super().__init__()
        self.projs = nn.ModuleList([nn.Conv2d(d, out_dim, 1) for d in dims])
        self.smooth = nn.Sequential(
            nn.Conv2d(out_dim * len(dims), out_dim, kernel_size=(1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(out_dim),
            nn.SiLU(inplace=True)
        )

    def forward(self, features):
        target_size = features[1].shape[2:]
        processed = []
        for i, feat in enumerate(features):
            x = self.projs[i](feat)
            if x.shape[2:] != target_size:
                x = F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)
            processed.append(x)
        x_cat = torch.cat(processed, dim=1)
        return self.smooth(x_cat)


# =========================================================================
# [Helper 5] Query2Label Head
# =========================================================================
class Query2Label_Head(nn.Module):
    def __init__(self, num_classes, dim, nhead=8, num_layers=2):
        super().__init__()
        self.label_queries = nn.Parameter(torch.randn(num_classes, dim))
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model=dim, nhead=nhead, batch_first=True, dim_feedforward=dim * 4),
            num_layers=num_layers
        )
        self.fc = nn.Linear(dim, 1)
        self.pos_embed = ECGPositionalEmbedding(num_leads=12, max_time=4096, dim=dim)

    def forward(self, x):
        B, C, H, W = x.shape
        pos = self.pos_embed(x)
        memory = (x + pos).flatten(2).transpose(1, 2)  # [B, HW, C]
        tgt = self.label_queries.unsqueeze(0).expand(B, -1, -1)
        out = self.decoder(tgt=tgt, memory=memory)
        return self.fc(out).squeeze(-1)


# =========================================================================
# [Main Model] ResUNet_MSC_LC
# =========================================================================
class MSS_net(nn.Module):
    def __init__(self, nOUT, in_ch=1, base_dim=64):
        super(MSS_net, self).__init__()

        # 1. Stem
        self.inconv = nn.Sequential(
            nn.Conv2d(in_ch, base_dim, kernel_size=(1, 15), stride=(1, 2), padding=(0, 7), bias=False),
            nn.BatchNorm2d(base_dim),
            nn.SiLU()
        )

        # 2. Encoder
        self.stage1 = nn.Sequential(ModernECGBlock(base_dim, drop_path=0.01), ModernECGBlock(base_dim, drop_path=0.01))
        self.down1 = nn.Conv2d(base_dim, base_dim * 2, kernel_size=(1, 2), stride=(1, 2))

        self.stage2 = nn.Sequential(ModernECGBlock(base_dim * 2, drop_path=0.05),
                                    ModernECGBlock(base_dim * 2, drop_path=0.05))
        self.down2 = nn.Conv2d(base_dim * 2, base_dim * 4, kernel_size=(1, 2), stride=(1, 2))

        self.stage3 = nn.Sequential(ModernECGBlock(base_dim * 4, drop_path=0.1),
                                    ModernECGBlock(base_dim * 4, drop_path=0.1))

        # 3. Bridge
        self.bridge = RefinedCrossScaleViT(dim=base_dim * 4, shallow_dim=base_dim * 2)

        # 4. Fusion
        self.fusion = FPNFusion(dims=[base_dim, base_dim * 2, base_dim * 4], out_dim=128)

        # 5. Head
        self.q2l_head = Query2Label_Head(num_classes=nOUT, dim=128, nhead=8)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.constant_(m.bias, 0)

    def forward(self, x):
        if x.dim() == 3: x = x.unsqueeze(1)

        x0 = self.inconv(x)

        x1 = self.stage1(x0)
        x2 = self.down1(x1)
        x2 = self.stage2(x2)

        x3 = self.down2(x2)
        x3 = self.stage3(x3)

        x3_enhanced = self.bridge(x_deep=x3, x_shallow=x2)

        x_fused = self.fusion([x1, x2, x3_enhanced])

        out = self.q2l_head(x_fused)
        return out


