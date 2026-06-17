from __future__ import annotations

import hashlib

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vnet import VNet


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class URMHead(nn.Module):
    """Unified Representation Matching module from Eq. 1-3."""

    def __init__(self, channels: int, num_classes: int) -> None:
        super().__init__()
        self.adapter = nn.Sequential(
            ConvBNReLU(channels, channels, 1),
            ConvBNReLU(channels, channels, 3),
            ConvBNReLU(channels, channels, 1),
        )
        hidden = max(channels // 4, 4)
        self.excitation = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.classifier = nn.Conv3d(channels, num_classes, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        z = self.adapter(features)
        z = z * self.excitation(z)
        return self.classifier(z)


class PrototypeProjector(nn.Module):
    """Predicts Gaussian mean and log-variance for prototype alignment."""

    def __init__(self, channels: int, embed_dim: int = 32) -> None:
        super().__init__()
        self.mean = nn.Conv3d(channels, embed_dim, kernel_size=1)
        self.logvar = nn.Conv3d(channels, embed_dim, kernel_size=1)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu = self.mean(features)
        logvar = torch.clamp(self.logvar(features), min=-8.0, max=5.0)
        return mu, logvar


class EFCLIPHead(nn.Module):
    """Embedding Fusion CLIP module from Eq. 9-10.

    If CLIP text embeddings are unavailable, the training code can pass stable
    hashed embeddings. This keeps experiments runnable offline while preserving
    the same contrastive interface.
    """

    def __init__(self, channels: int, num_classes: int, text_embed_dim: int = 512) -> None:
        super().__init__()
        self.visual_proj = nn.Conv3d(channels, text_embed_dim, kernel_size=1)
        self.logit_proj = nn.Conv3d(num_classes, text_embed_dim, kernel_size=1)
        self.temperature = nn.Parameter(torch.tensor(0.07))

    def forward(self, features: torch.Tensor, logits: torch.Tensor, text_embeddings: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        visual = self.visual_proj(features)
        prob_embed = self.logit_proj(probs)
        fused = visual * prob_embed
        global_feature = fused.mean(dim=(2, 3, 4))
        global_feature = F.normalize(global_feature, dim=1)
        text_embeddings = F.normalize(text_embeddings, dim=1)
        return global_feature @ text_embeddings.t() / self.temperature.clamp_min(1e-4)


class PAVLModel(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        base_channels: int = 16,
        proto_dim: int = 32,
        text_embed_dim: int = 512,
    ) -> None:
        super().__init__()
        self.backbone = VNet(in_channels, num_classes, base_channels)
        channels = self.backbone.feature_channels
        self.urm = URMHead(channels, num_classes)
        self.prototype = PrototypeProjector(channels, proto_dim)
        self.efclip = EFCLIPHead(channels, num_classes, text_embed_dim)

    def forward(self, x: torch.Tensor, text_embeddings: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        out = self.backbone(x)
        logits = out["logits"]
        features = out["features"]
        mu, logvar = self.prototype(features)
        result = {
            "logits": logits,
            "features": features,
            "urm_logits": self.urm(features),
            "proto_mu": mu,
            "proto_logvar": logvar,
        }
        if text_embeddings is not None:
            result["clip_logits"] = self.efclip(features, logits, text_embeddings)
        return result


def hashed_text_embeddings(class_names: list[str], dim: int = 512, device: torch.device | None = None) -> torch.Tensor:
    """Offline fallback for text embeddings.

    Use precomputed CLIP embeddings for paper-faithful experiments. This helper
    exists so tests and smoke runs do not need network access or CLIP weights.
    """

    vectors = []
    for name in class_names:
        seed = int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        vectors.append(torch.randn(dim, generator=gen))
    emb = torch.stack(vectors, dim=0)
    return F.normalize(emb, dim=1).to(device=device)
