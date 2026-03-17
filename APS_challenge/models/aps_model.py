import torch
import torch.nn as nn
import timm


class ConvBNAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class ChannelAttention(nn.Module):
    """
    简单 SE 风格通道注意力
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.pool(x)
        w = self.mlp(w)
        return x * w


class SpatialAttention(nn.Module):
    """
    简单空间注意力
    """
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x):
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.cat([avg_map, max_map], dim=1)
        attn = self.conv(attn)
        attn = self.act(attn)
        return x * attn


class MultiScaleFusion(nn.Module):
    """
    多尺度分支：
    1x1 / 3x3 / 5x5
    然后做融合，再叠加通道和空间注意力
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.branch1 = ConvBNAct(in_channels, out_channels, kernel_size=1, padding=0)
        self.branch3 = ConvBNAct(in_channels, out_channels, kernel_size=3, padding=1)
        self.branch5 = ConvBNAct(in_channels, out_channels, kernel_size=5, padding=2)

        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels * 3, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

        self.channel_attn = ChannelAttention(out_channels)
        self.spatial_attn = SpatialAttention(kernel_size=7)

    def forward(self, x):
        f1 = self.branch1(x)
        f3 = self.branch3(x)
        f5 = self.branch5(x)

        f = torch.cat([f1, f3, f5], dim=1)
        f = self.fuse(f)

        f = self.channel_attn(f)
        f = self.spatial_attn(f)
        return f


class APSMultiScaleClassifier(nn.Module):
    def __init__(
        self,
        num_classes=17,
        backbone_name="convnext_tiny",
        pretrained=True,
        feat_dim=256,
        hidden_dim=512,
        dropout=0.3,
        aux_loss=True,
    ):
        super().__init__()
        self.aux_loss = aux_loss

        # 不做 global_pool，保留 feature map
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
        )

        if not hasattr(self.backbone, "num_features"):
            raise ValueError(f"Backbone {backbone_name} has no attribute num_features")

        in_channels = self.backbone.num_features

        # 多尺度融合主干头
        self.ms_fusion = MultiScaleFusion(in_channels, feat_dim)

        # 全局池化
        self.pool = nn.AdaptiveAvgPool2d(1)

        # 主分类头
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

        # 辅助头：直接对 backbone feature 做分类
        # 训练时可加辅助监督，让特征别学歪
        if self.aux_loss:
            self.aux_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(in_channels, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes),
            )

    def forward(self, x):
        # timm 大多数模型都支持 forward_features
        feat_map = self.backbone.forward_features(x)   # [B, C, H, W] for convnext

        ms_feat = self.ms_fusion(feat_map)             # [B, feat_dim, H, W]
        pooled = self.pool(ms_feat)                    # [B, feat_dim, 1, 1]
        logits = self.classifier(pooled)               # [B, num_classes]

        if self.aux_loss:
            aux_logits = self.aux_head(feat_map)
            return {
                "logits": logits,
                "aux_logits": aux_logits,
            }

        return {
            "logits": logits,
        }