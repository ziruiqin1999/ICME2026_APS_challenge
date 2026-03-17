import torch
import torch.nn as nn


class ConvBNAct(nn.Module):
    """
    基础卷积块
    Conv + BN + GELU
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
    ):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class MultiScaleFusion(nn.Module):
    """
    多尺度特征提取 + 融合模块
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        branch_channels = out_channels // 4
        remain = out_channels - branch_channels * 4

        c1 = branch_channels
        c2 = branch_channels
        c3 = branch_channels
        c4 = branch_channels + remain

        # 不同感受野分支
        self.branch1 = ConvBNAct(in_channels, c1, kernel_size=1)

        self.branch2 = ConvBNAct(
            in_channels,
            c2,
            kernel_size=3,
            padding=1,
        )

        self.branch3 = ConvBNAct(
            in_channels,
            c3,
            kernel_size=5,
            padding=2,
        )

        self.branch4 = ConvBNAct(
            in_channels,
            c4,
            kernel_size=3,
            padding=2,
            dilation=2,
        )

        # 融合
        self.fuse = ConvBNAct(out_channels, out_channels, kernel_size=1)

    def forward(self, x):

        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)

        out = torch.cat([b1, b2, b3, b4], dim=1)
        out = self.fuse(out)

        return out