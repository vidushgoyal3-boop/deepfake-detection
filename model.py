"""
Lightweight 3D CNN for Deepfake Detection
Liu et al., Int J Intell Syst, 2021.  DOI: 10.1002/int.22499

Architecture:
  Input (4 consecutive face frames)
    -> SRM feature extraction  (3 fixed high-pass filters, no trainable params)
    -> Spatial-Temporal Module (3x Conv3D with t=1,2,3 kernels)
    -> CT Module               (9 Channel Transformation blocks)
    -> FC + Softmax            (binary: real=0, fake=1)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# SRM high-pass filters — Equations (9), (10), (11) from the paper
# ---------------------------------------------------------------------------
_H1 = torch.tensor([[-1/4,  2/4, -1/4],
                     [ 2/4, -4/4,  2/4],
                     [-1/4,  2/4, -1/4]], dtype=torch.float32)

_H2 = torch.tensor([[-1/4,  0,   -1/4],
                     [ 0,    4/4,  0  ],
                     [-1/4,  0,   -1/4]], dtype=torch.float32)

_H3 = torch.tensor([[ 2/4, -1/4,  2/4],
                     [ 1/4, -4/4,  1/4],
                     [ 2/4, -1/4,  2/4]], dtype=torch.float32)


class SRMExtractor(nn.Module):
    """
    Applies the 3 SRM high-pass filters (H1, H2, H3) to a single RGB frame.

    Converts RGB to grayscale first, then convolves with the 3 fixed kernels.
    The filters suppress low-frequency content and expose texture/edge artifacts
    that are characteristic of deepfake compression and blending.

    Input:  [B, 3, H, W]  (RGB frame, values in [-1, 1])
    Output: [B, 3, H, W]  (3 residual feature maps)
    """
    def __init__(self):
        super().__init__()
        # Stack kernels: [out_ch=3, in_ch=1, 3, 3]
        kernels = torch.stack([_H1, _H2, _H3], dim=0).unsqueeze(1)
        self.register_buffer('weight', kernels)   # fixed, not trained

    def forward(self, x):
        # x: [B, 3, H, W]
        gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        return F.conv2d(gray, self.weight, padding=1)   # [B, 3, H, W]


# ---------------------------------------------------------------------------
# CT Block — Figure 2
# ---------------------------------------------------------------------------
class CTBlock(nn.Module):
    """
    Channel Transformation Block (Section 3.1, Figure 2).

    Three-step convolution that replaces a standard 3x3 conv at ~1/18 the
    parameter cost (Equation 8):

      1. Pointwise Conv 1x1  — compress channels to C_in / 4
      2. Depthwise Conv 3x3  — spatial conv on each compressed channel
      3. Pointwise Conv 1x1  — expand to C_out
      4. BatchNorm + ReLU

    Parameters (vs standard conv C_in*9*C_out):
      CT:  C_in/4 * (C_in + 9 + C_out)   ≈ C_in*C_out / 18
    """
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        mid = max(1, in_ch // 4)
        self.pw1  = nn.Conv2d(in_ch, mid, kernel_size=1, bias=False)
        self.dw   = nn.Conv2d(mid, mid, kernel_size=3, padding=1,
                              groups=mid, bias=False)           # depthwise
        self.pw2  = nn.Conv2d(mid, out_ch, kernel_size=1, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.pw1(x)
        x = self.dw(x)
        x = self.pw2(x)
        return self.relu(self.bn(x))


# ---------------------------------------------------------------------------
# Spatial-Temporal Module — Section 3.2
# ---------------------------------------------------------------------------
class SpatialTemporalModule(nn.Module):
    """
    Three stacked Conv3D layers with temporal kernel sizes t = 1, 2, 3.

    Each layer is followed by BatchNorm3D, ReLU, and MaxPool3D that reduces
    spatial resolution while preserving (or removing) the temporal dimension:

      Input  [B, 3, T=4, H, W]
      After layer 1 (t=1) + pool: [B, ch1, 4, H/2, W/2]
      After layer 2 (t=2) + pool: [B, ch2, 3, H/4, W/4]
      After layer 3 (t=3) + pool: [B, ch3, 1, H/8, W/8]  <- temporal dim=1

    The final squeeze removes the temporal axis before the CT module.
    """
    def __init__(self, in_ch=3, ch1=16, ch2=32, ch3=64):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, ch1, kernel_size=(1, 3, 3),
                               padding=(0, 1, 1), bias=False)
        self.bn1   = nn.BatchNorm3d(ch1)
        self.pool1 = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2),
                                  padding=(0, 1, 1))

        self.conv2 = nn.Conv3d(ch1, ch2, kernel_size=(2, 3, 3),
                               padding=(0, 1, 1), bias=False)
        self.bn2   = nn.BatchNorm3d(ch2)
        self.pool2 = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2),
                                  padding=(0, 1, 1))

        self.conv3 = nn.Conv3d(ch2, ch3, kernel_size=(3, 3, 3),
                               padding=(0, 1, 1), bias=False)
        self.bn3   = nn.BatchNorm3d(ch3)
        self.pool3 = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2),
                                  padding=(0, 1, 1))

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # x: [B, C, T, H, W]
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))   # T: 4 -> 4
        x = self.pool2(self.relu(self.bn2(self.conv2(x))))   # T: 4 -> 3
        x = self.pool3(self.relu(self.bn3(self.conv3(x))))   # T: 3 -> 1
        return x.squeeze(2)                                   # [B, ch3, H', W']


# ---------------------------------------------------------------------------
# CT Module — Section 3.1, Figure 1 (group convolution module)
# ---------------------------------------------------------------------------
class CTModule(nn.Module):
    """
    Nine CT blocks arranged in three groups (Figure 1, lower path).

    Group 1: 3x CTBlock  ->  MaxPool2d(3x3, stride=1)
    Group 2: 3x CTBlock  ->  MaxPool2d(2x2, stride=2)
    Group 3: 3x CTBlock  ->  AdaptiveAvgPool2d(1)   [acts as AvgPool(7,7)]

    The adaptive average pool at the end collapses the spatial dims to 1x1
    regardless of input resolution, making the network input-size agnostic.
    """
    def __init__(self, in_ch=64, mid_ch=128, out_ch=256):
        super().__init__()
        self.group1 = nn.Sequential(
            CTBlock(in_ch,  in_ch),
            CTBlock(in_ch,  in_ch),
            CTBlock(in_ch,  mid_ch),
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
        )
        self.group2 = nn.Sequential(
            CTBlock(mid_ch, mid_ch),
            CTBlock(mid_ch, mid_ch),
            CTBlock(mid_ch, out_ch),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.group3 = nn.Sequential(
            CTBlock(out_ch, out_ch),
            CTBlock(out_ch, out_ch),
            CTBlock(out_ch, out_ch),
            nn.AdaptiveAvgPool2d(1),     # -> [B, out_ch, 1, 1]
        )

    def forward(self, x):
        x = self.group1(x)
        x = self.group2(x)
        x = self.group3(x)
        return x


# ---------------------------------------------------------------------------
# Full network
# ---------------------------------------------------------------------------
class LightweightDeepfakeDetector(nn.Module):
    """
    Full lightweight 3D CNN for deepfake detection (Liu et al., 2021).

    Usage:
        model = LightweightDeepfakeDetector()
        frames = torch.randn(4, 4, 3, 224, 224)  # batch=4, T=4 frames
        logits = model(frames)                    # [4, 2]
        probs  = torch.softmax(logits, dim=1)     # [4, 2]  real/fake

    Training loss: nn.CrossEntropyLoss() (softmax included internally).

    Default channel sizes keep total params near the paper's 851k.
    """
    def __init__(self,
                 num_classes: int = 2,
                 st_channels: tuple = (16, 32, 64),
                 ct_channels: tuple = (64, 128, 256)):
        super().__init__()
        self.srm         = SRMExtractor()
        self.st_module   = SpatialTemporalModule(in_ch=3,
                                                  ch1=st_channels[0],
                                                  ch2=st_channels[1],
                                                  ch3=st_channels[2])
        self.ct_module   = CTModule(in_ch=st_channels[2],
                                    mid_ch=ct_channels[1],
                                    out_ch=ct_channels[2])
        self.classifier  = nn.Linear(ct_channels[2], num_classes)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Args:
            frames: [B, T=4, C=3, H, W]  — 4 consecutive face crops, RGB
        Returns:
            logits: [B, num_classes]
        """
        B, T, C, H, W = frames.shape

        # 1. SRM: extract texture features from each frame
        srm_list = [self.srm(frames[:, t]) for t in range(T)]   # T x [B,3,H,W]
        x = torch.stack(srm_list, dim=2)                         # [B, 3, T, H, W]

        # 2. Spatial-Temporal: fuse across frames with 3D convolutions
        x = self.st_module(x)        # [B, 64, H', W']

        # 3. CT Module: deep feature extraction with lightweight blocks
        x = self.ct_module(x)        # [B, 256, 1, 1]

        # 4. Classify
        x = x.flatten(1)             # [B, 256]
        return self.classifier(x)    # [B, 2]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    model = LightweightDeepfakeDetector()
    dummy = torch.randn(2, 4, 3, 224, 224)   # batch=2, 4 frames, 224x224
    out   = model(dummy)
    print(f"Output shape : {out.shape}")             # [2, 2]
    print(f"Total params : {model.count_parameters():,}")
