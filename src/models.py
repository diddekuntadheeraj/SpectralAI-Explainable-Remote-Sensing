from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config


class BandAttention(nn.Module):
    """Channel/band-wise attention producing interpretable per-band weights."""

    def __init__(self, in_channels: int, reduction: int = 2) -> None:
        super().__init__()
        hidden = max(4, in_channels // reduction)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, in_channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        weights = self.net(x)  # (B, C)
        return x * weights.unsqueeze(-1).unsqueeze(-1), weights


class SpatialAttention(nn.Module):
    """Spatial attention module highlighting salient land-cover regions."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=pad, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * attn, attn


class ResConvBlock(nn.Module):
    """Residual 2D convolutional block with BatchNorm, GELU, and optional downsampling."""

    def __init__(self, in_ch: int, out_ch: int, pool: bool = True) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.skip = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False), nn.BatchNorm2d(out_ch))
            if in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.GELU()
        self.pool = nn.MaxPool2d(2) if pool else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.conv(x) + self.skip(x))
        return self.pool(out)


class SpectralSpatialCNN(nn.Module):
    """
    Dual-branch Spectral-Spatial CNN with Band Attention, Residual Spatial Attention,
    and Gated Feature Fusion.
    """

    def __init__(
        self,
        in_channels: int = config.IN_CHANNELS,
        num_classes: int = config.NUM_CLASSES,
        feature_dim: int = 128,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.feature_dim = feature_dim

        self.band_attention = BandAttention(in_channels)

        # 3A: Spectral Encoder (1x1 convolutions capture per-pixel band combinations)
        self.spectral_encoder = nn.Sequential(
            nn.AvgPool2d(2),
            nn.Conv2d(in_channels, 24, kernel_size=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
        )

        # 3B: Spatial Encoder (strided stem + ResNet-style spatial hierarchy)
        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
        )                                                        # 64 -> 32
        self.stage2 = ResConvBlock(24, 48, pool=True)            # 32 -> 16
        self.stage3 = ResConvBlock(48, 96, pool=True)            # 16 -> 8
        self.spatial_target_layer = self.stage3                  # Grad-CAM target
        self.spatial_attention = SpatialAttention(kernel_size=5)

        # 4: Gated Feature Fusion
        self.spec_proj = nn.Linear(48, feature_dim)
        self.spat_proj = nn.Linear(96, feature_dim)
        self.gate = nn.Sequential(
            nn.Linear(48 + 96, feature_dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(feature_dim)
        self.dropout = nn.Dropout(0.25)
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward_details(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x_weighted, band_weights = self.band_attention(x)
        spec_feat = self.spectral_encoder(x_weighted)
        z_spec = F.adaptive_avg_pool2d(spec_feat, 1).flatten(1)  # (B, 48)

        s1 = self.stage1(x_weighted)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        s3_att, spatial_attn_map = self.spatial_attention(s3)
        z_spat = F.adaptive_avg_pool2d(s3_att, 1).flatten(1)  # (B, 128)

        g = self.gate(torch.cat([z_spec, z_spat], dim=1))
        fused = g * self.spec_proj(z_spec) + (1.0 - g) * self.spat_proj(z_spat)
        z = self.norm(F.gelu(fused))
        logits = self.classifier(self.dropout(z))
        return {
            "logits": logits,
            "features": z,
            "z_spectral": z_spec,
            "z_spatial": z_spat,
            "band_weights": band_weights,
            "spatial_attn": spatial_attn_map,
            "spatial_map": s3,
        }

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_details(x)["features"]

    def classify_from_features(self, z: torch.Tensor) -> torch.Tensor:
        return self.classifier(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_details(x)["logits"]


class TransformerBlock(nn.Module):
    """Lightweight pre-norm Transformer encoder block."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 2.0, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class LightweightSpectralViT(nn.Module):
    """
    Lightweight Spectral-Spatial Vision Transformer designed for CPU/GPU training
    on 13-band 64x64 EuroSAT-MS imagery.
    """

    def __init__(
        self,
        in_channels: int = config.IN_CHANNELS,
        num_classes: int = config.NUM_CLASSES,
        image_size: int = config.IMAGE_SIZE,
        patch_size: int = 8,
        embed_dim: int = 64,
        depth: int = 3,
        num_heads: int = 4,
        feature_dim: int = 128,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        num_patches = self.grid_size * self.grid_size

        self.band_attention = BandAttention(in_channels)
        self.spectral_stem = nn.Sequential(
            nn.Conv2d(in_channels, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
        )
        stem_patch = max(1, patch_size // 2)
        self.patch_embed = nn.Conv2d(24, embed_dim, kernel_size=stem_patch, stride=stem_patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim) * 0.02)
        self.pos_drop = nn.Dropout(0.1)

        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, mlp_ratio=2.0, dropout=0.1) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head_proj = nn.Sequential(
            nn.Linear(embed_dim * 2, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
        )
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward_details(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        b = x.shape[0]
        x_weighted, band_weights = self.band_attention(x)
        stem = self.spectral_stem(x_weighted)
        patches = self.patch_embed(stem)  # (B, E, G, G)
        tokens = patches.flatten(2).transpose(1, 2)  # (B, N, E)
        cls_tokens = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat([cls_tokens, tokens], dim=1) + self.pos_embed
        tokens = self.pos_drop(tokens)

        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.norm(tokens)

        patch_grid = tokens[:, 1:].transpose(1, 2).reshape(b, -1, self.grid_size, self.grid_size)
        cls_out = tokens[:, 0]
        patch_mean = patch_grid.mean(dim=(2, 3))
        z = self.head_proj(torch.cat([cls_out, patch_mean], dim=1))
        logits = self.classifier(self.dropout(z))
        return {
            "logits": logits,
            "features": z,
            "band_weights": band_weights,
            "patch_grid": patch_grid,
        }

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_details(x)["features"]

    def classify_from_features(self, z: torch.Tensor) -> torch.Tensor:
        return self.classifier(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_details(x)["logits"]


def build_model(
    arch: str,
    in_channels: int = config.IN_CHANNELS,
    num_classes: int = config.NUM_CLASSES,
) -> nn.Module:
    arch = arch.lower()
    if arch == "cnn":
        return SpectralSpatialCNN(in_channels=in_channels, num_classes=num_classes)
    if arch == "vit":
        return LightweightSpectralViT(in_channels=in_channels, num_classes=num_classes)
    raise ValueError(f"Unknown model architecture: {arch}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_checkpoint(ckpt_name: str = "cnn_best.pt") -> Tuple[nn.Module, Dict]:
    path = config.MODEL_DIR / ckpt_name
    ckpt = torch.load(path, map_location=config.DEVICE, weights_only=False)
    model = build_model(
        ckpt["arch"],
        in_channels=ckpt["in_channels"],
        num_classes=len(ckpt["class_names"]),
    ).to(config.DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt
