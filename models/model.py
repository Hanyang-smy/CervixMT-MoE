"""Swin + position-aware mixture-of-experts model used by CervixMT-MoE.

GateNet sees visual features only. The three-class epithelial-position signal
modulates each expert internally and is also fused before the final 5-way head.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
import timm


class PositionModulatedExpert(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int, pos_dim: int = 32):
        super().__init__()
        self.pos_net = nn.Sequential(
            nn.Linear(3, 64), nn.GELU(), nn.Linear(64, pos_dim), nn.GELU()
        )
        self.gamma_net = nn.Linear(pos_dim, in_features)
        self.beta_net = nn.Linear(pos_dim, in_features)
        self.feature_net = nn.Sequential(
            nn.Linear(in_features, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, in_features)
        )

    def forward(self, x: torch.Tensor, pos_onehot: torch.Tensor) -> torch.Tensor:
        pos_feat = self.pos_net(pos_onehot)
        gamma = 1.0 + torch.tanh(self.gamma_net(pos_feat))
        beta = torch.tanh(self.beta_net(pos_feat))
        return self.feature_net(x * gamma + beta)


class PositionAwareMoE(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int, num_experts: int = 3):
        super().__init__()
        if num_experts < 1:
            raise ValueError("num_experts must be >= 1")
        self.num_experts = num_experts
        self.experts = nn.ModuleList([
            PositionModulatedExpert(in_features, hidden_dim) for _ in range(num_experts)
        ])
        # Routing is based exclusively on the global visual representation.
        self.gate = nn.Sequential(
            nn.BatchNorm1d(in_features), nn.Linear(in_features, 256),
            nn.ReLU(), nn.Linear(256, num_experts)
        )
        self.res_scale = nn.Parameter(torch.tensor(0.73))

    def forward(self, x: torch.Tensor, pos_onehot: torch.Tensor, return_gate: bool = False):
        weights = torch.softmax(self.gate(x), dim=-1)
        expert_outputs = torch.stack([expert(x, pos_onehot) for expert in self.experts], dim=1)
        moe_out = torch.sum(weights.unsqueeze(-1) * expert_outputs, dim=1)
        out = x + self.res_scale * moe_out
        return (out, weights) if return_gate else out


class OptimizedSwinMoE(nn.Module):
    def __init__(self, backbone: nn.Module, in_features: int, hidden_dim: int,
                 num_experts: int = 3):
        super().__init__()
        self.backbone = backbone
        # timm's num_classes=0 backbone has no classification head; keep compatibility
        if hasattr(self.backbone, "head"):
            self.backbone.head = nn.Identity()
        self.moe = PositionAwareMoE(in_features, hidden_dim, num_experts)
        self.pos_embedder = nn.Embedding(3, 256)
        self.pos_feature = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.1))
        self.fusion = nn.Sequential(
            nn.Linear(in_features + 256, 1024), nn.GELU(), nn.Dropout(0.3)
        )
        self.position_head = nn.Sequential(nn.LayerNorm(in_features), nn.Linear(in_features, 3))
        self.classifier = nn.Sequential(
            nn.LayerNorm(1024), nn.Dropout(0.3), nn.Linear(1024, 5)
        )

    def forward(self, x: torch.Tensor, class3_label: torch.Tensor | None = None,
                return_gate: bool = False):
        feat = self.backbone(x)
        if isinstance(feat, (tuple, list)):
            feat = feat[0]
        if feat.ndim == 4:
            # Support both channels-last and channels-first feature maps.
            if feat.shape[-1] >= feat.shape[1]:
                feat = feat.reshape(feat.shape[0], -1, feat.shape[-1]).mean(1)
            else:
                feat = feat.mean(dim=(2, 3))
        elif feat.ndim == 3:
            feat = feat.mean(dim=1)
        pos_logits = self.position_head(feat)
        used_label = pos_logits.argmax(dim=1) if class3_label is None else class3_label.long()
        pos_onehot = F.one_hot(used_label, num_classes=3).to(dtype=feat.dtype)
        if return_gate:
            enhanced_feat, gate_weights = self.moe(feat, pos_onehot, return_gate=True)
        else:
            enhanced_feat = self.moe(feat, pos_onehot)
            gate_weights = None
        pos_emb = self.pos_feature(self.pos_embedder(used_label))
        fused = torch.cat([enhanced_feat, pos_emb], dim=1)
        main_logits = self.classifier(self.fusion(fused))
        if return_gate:
            return main_logits, pos_logits, gate_weights
        return main_logits, pos_logits


def build_model(num_experts: int = 3, pretrained_path: str | None = None,
                pretrained: bool = False, drop_path_rate: float = 0.1) -> OptimizedSwinMoE:
    """Build the paper backbone. Local checkpoint loading is optional and explicit."""
    backbone = timm.create_model(
        "swin_base_patch4_window7_224", pretrained=pretrained, num_classes=0,
        drop_path_rate=drop_path_rate
    )
    if pretrained_path:
        checkpoint = torch.load(pretrained_path, map_location="cpu")
        state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
        missing, unexpected = backbone.load_state_dict(state, strict=False)
        print(f"Loaded backbone checkpoint: {pretrained_path}")
        print(f"Backbone missing keys: {len(missing)}, unexpected keys: {len(unexpected)}")
    in_features = backbone.num_features
    return OptimizedSwinMoE(backbone, in_features, in_features * 4, num_experts)
