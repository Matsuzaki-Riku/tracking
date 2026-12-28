import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_motion_target(x: torch.Tensor, delta: int = 1, eps: float = 1e-6) -> torch.Tensor:
    """
    x: (B, C, T, V)
    時間差分モーションを計算し、サンプル内で正規化して返す
    """
    motion = torch.zeros_like(x)
    motion[:, :, :-delta, :] = x[:, :, delta:, :] - x[:, :, :-delta, :]
    # 各サンプルの時空間方向で平均0・分散1に正規化
    mean = motion.mean(dim=(2, 3), keepdim=True)
    std = motion.std(dim=(2, 3), keepdim=True)
    return (motion - mean) / (std + eps)


def symmetric_info_nce(z_g: torch.Tensor, z_t: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    """
    z_g, z_t: L2正規化済み埋め込み (B, D)
    """
    logits = torch.matmul(z_g, z_t.T) / tau  # (B, B)
    labels = torch.arange(z_g.size(0), device=z_g.device)
    loss_g2t = F.cross_entropy(logits, labels)
    loss_t2g = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_g2t + loss_t2g)


class MLPHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SATDGFormerSSL(nn.Module):
    def __init__(
        self,
        gnet_backbone: nn.Module,  # 出力: (B, D_g, T', V)
        tnet_backbone: nn.Module,  # 出力: (B, D_t, T, V)
        d_g: int = 256,
        d_t: int = 256,
        proj_dim: int = 128,
        in_channels: int = 3,
        tau: float = 0.1,
    ):
        super().__init__()
        self.tau = tau

        # 1. Online Encoders
        self.gnet = gnet_backbone
        self.tnet = tnet_backbone

        # 2. EMA Teacher Encoder (Gnet側のみ保持)
        self.gnet_ema = copy.deepcopy(gnet_backbone)
        for p in self.gnet_ema.parameters():
            p.requires_grad = False

        # 3. Projection & Prediction Heads
        self.proj_g = MLPHead(d_g, d_g, proj_dim)
        self.proj_g_ema = copy.deepcopy(self.proj_g)
        for p in self.proj_g_ema.parameters():
            p.requires_grad = False

        self.proj_t = MLPHead(d_t, d_t, proj_dim)
        self.pred_t = MLPHead(proj_dim, proj_dim // 2, proj_dim)

        # 4. マスク用学習可能トークン & 軽量モーションデコーダ (Tnet用)
        self.mask_token = nn.Parameter(torch.zeros(1, in_channels, 1, 1))
        nn.init.normal_(self.mask_token, std=0.02)

        self.motion_decoder = nn.Sequential(
            nn.Conv2d(d_t, d_t // 2, kernel_size=1),
            nn.BatchNorm2d(d_t // 2),
            nn.GELU(),
            nn.Conv2d(d_t // 2, in_channels, kernel_size=1),
        )

    @torch.no_grad()
    def update_ema(self, momentum: float = 0.996):
        """Gnet とその Projection Head の EMA パラメータを更新"""
        for p_q, p_k in zip(self.gnet.parameters(), self.gnet_ema.parameters()):
            p_k.data.mul_(momentum).add_(p_q.data, alpha=1.0 - momentum)
        for p_q, p_k in zip(self.proj_g.parameters(), self.proj_g_ema.parameters()):
            p_k.data.mul_(momentum).add_(p_q.data, alpha=1.0 - momentum)

    def forward(
        self,
        x_view1: torch.Tensor,  # (B, C, T, V) Gnet用
        x_view2: torch.Tensor,  # (B, C, T, V) Tnet用（マスク前）
        mask: torch.Tensor,     # (B, 1, T, V) 1=マスク対象, 0=可視
        lambdas=(1.0, 0.5, 1.0),
    ):
        lam_con, lam_distill, lam_mmp = lambdas

        # --- Gnet ストリーム (Online) ---
        feat_g = self.gnet(x_view1)                       # (B, D_g, T', V)
        h_g = feat_g.mean(dim=(2, 3))                     # Global Average Pooling -> (B, D_g)
        z_g = F.normalize(self.proj_g(h_g), dim=-1)       # (B, proj_dim)

        # --- Gnet ストリーム (EMA Teacher, stop-gradient) ---
        with torch.no_grad():
            feat_g_ema = self.gnet_ema(x_view1)
            h_g_ema = feat_g_ema.mean(dim=(2, 3))
            z_g_ema = F.normalize(self.proj_g_ema(h_g_ema), dim=-1)

        # --- Tnet ストリーム (マスク入力) ---
        x_masked = x_view2 * (1.0 - mask) + self.mask_token * mask
        feat_t = self.tnet(x_masked)                      # (B, D_t, T, V)
        h_t = feat_t.mean(dim=(2, 3))                     # (B, D_t)
        z_t = F.normalize(self.proj_t(h_t), dim=-1)       # (B, proj_dim)
        p_t = F.normalize(self.pred_t(z_t), dim=-1)       # Predictor 出力

        # --- 損失 1: クロスストリーム対照損失 ---
        loss_con = symmetric_info_nce(z_g, z_t, tau=self.tau)

        # --- 損失 2: 非対称自己蒸留損失 (Gnet_ema -> Tnet) ---
        loss_distill = (1.0 - (p_t * z_g_ema).sum(dim=-1)).mean()

        # --- 損失 3: マスク動作予測損失 (Tnet) ---
        pred_motion = self.motion_decoder(feat_t)         # (B, C, T, V)
        target_motion = compute_motion_target(x_view2, delta=1)
        sq_err = (pred_motion - target_motion).pow(2).mean(dim=1, keepdim=True)  # (B, 1, T, V)
        loss_mmp = (sq_err * mask).sum() / (mask.sum() + 1e-6)

        loss_total = (
            lam_con * loss_con
            + lam_distill * loss_distill
            + lam_mmp * loss_mmp
        )
        return loss_total, {
            "con": loss_con.item(),
            "distill": loss_distill.item(),
            "mmp": loss_mmp.item(),
        }