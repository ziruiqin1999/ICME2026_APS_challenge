import torch.nn as nn


class BaseBackbone(nn.Module):
    """
    所有 backbone 的统一接口：
    - forward(x) -> feature map [B, C, H, W]
    - num_features: 输出通道数 C
    """

    def __init__(self):
        super().__init__()
        self.out_channels = None

    @property
    def num_features(self):
        return self.out_channels

    def freeze(self):
        for p in self.parameters():
            p.requires_grad = False

    def unfreeze(self):
        for p in self.parameters():
            p.requires_grad = True