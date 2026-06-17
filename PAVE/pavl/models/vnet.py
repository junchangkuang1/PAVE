from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, n_convs: int = 2, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for i in range(n_convs):
            layers.extend(
                [
                    nn.Conv3d(in_channels if i == 0 else out_channels, out_channels, kernel_size=3, padding=1),
                    nn.InstanceNorm3d(out_channels),
                    nn.PReLU(out_channels),
                ]
            )
        if dropout > 0:
            layers.append(nn.Dropout3d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, n_convs: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.InstanceNorm3d(out_channels),
            nn.PReLU(out_channels),
        )
        self.conv = ConvBlock(out_channels, out_channels, n_convs=n_convs, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.down(x))


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, n_convs: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose3d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.InstanceNorm3d(out_channels),
            nn.PReLU(out_channels),
        )
        self.conv = ConvBlock(out_channels + skip_channels, out_channels, n_convs=n_convs, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-3:] != skip.shape[-3:]:
            x = F.interpolate(x, size=skip.shape[-3:], mode="trilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class VNet(nn.Module):
    """Compact V-Net style 3D segmentation backbone.

    The paper states all methods use V-Net. This implementation follows the
    common encoder-decoder V-Net pattern and returns both logits and decoder
    features for the PAVL auxiliary losses.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        base_channels: int = 16,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        c = base_channels
        self.enc1 = ConvBlock(in_channels, c, n_convs=1)
        self.enc2 = DownBlock(c, c * 2, n_convs=2)
        self.enc3 = DownBlock(c * 2, c * 4, n_convs=3)
        self.enc4 = DownBlock(c * 4, c * 8, n_convs=3, dropout=dropout)
        self.bottleneck = DownBlock(c * 8, c * 16, n_convs=3, dropout=dropout)

        self.dec4 = UpBlock(c * 16, c * 8, c * 8, n_convs=3, dropout=dropout)
        self.dec3 = UpBlock(c * 8, c * 4, c * 4, n_convs=3)
        self.dec2 = UpBlock(c * 4, c * 2, c * 2, n_convs=2)
        self.dec1 = UpBlock(c * 2, c, c, n_convs=1)
        self.out_conv = nn.Conv3d(c, num_classes, kernel_size=1)
        self.feature_channels = c

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b = self.bottleneck(e4)
        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        feat = self.dec1(d2, e1)
        logits = self.out_conv(feat)
        return {"logits": logits, "features": feat}
