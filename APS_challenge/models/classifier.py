import torch
import torch.nn as nn

from models.backbones import build_backbone
from models.modules.multi_scale import ConvBNAct, MultiScaleFusion


class APSClassifier(nn.Module):
    def __init__(
        self,
        num_classes=17,
        backbone_source="timm",
        backbone_name="convnext_tiny",
        pretrained=True,
        hidden_dim=512,
        dropout=0.3,
        freeze_backbone=False,
        **backbone_kwargs,
    ):
        super().__init__()

        self.feature_extractor = build_backbone(
            source=backbone_source,
            model_name=backbone_name,
            pretrained=pretrained,
            **backbone_kwargs,
        )

        if freeze_backbone:
            self.feature_extractor.freeze()

        in_channels = self.feature_extractor.num_features

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        feat_map = self.feature_extractor(x)   # [B, C, H, W]
        pooled = self.pool(feat_map)           # [B, C, 1, 1]
        logits = self.classifier(pooled)       # [B, num_classes]
        return logits


class APSMultiScaleClassifier(nn.Module):
    def __init__(
        self,
        num_classes=17,
        backbone_source="timm",
        backbone_name="convnext_tiny",
        pretrained=True,
        hidden_dim=512,
        dropout=0.3,
        freeze_backbone=False,
        neck_dim=256,
        use_residual=True,
        **backbone_kwargs,
    ):
        super().__init__()

        self.feature_extractor = build_backbone(
            source=backbone_source,
            model_name=backbone_name,
            pretrained=pretrained,
            **backbone_kwargs,
        )

        if freeze_backbone:
            self.feature_extractor.freeze()

        in_channels = self.feature_extractor.num_features
        self.use_residual = use_residual

        self.reduce = ConvBNAct(
            in_channels=in_channels,
            out_channels=neck_dim,
            kernel_size=1,
        )

        self.multi_scale = MultiScaleFusion(
            in_channels=neck_dim,
            out_channels=neck_dim,
        )

        self.refine = ConvBNAct(
            in_channels=neck_dim,
            out_channels=neck_dim,
            kernel_size=3,
            padding=1,
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(neck_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward_backbone_features(self, x):
        x = self.feature_extractor(x)       # [B, C, H, W]
        x = self.pool(x)                    # [B, C, 1, 1]
        x = torch.flatten(x, 1)             # [B, C]
        return x

    def forward_features(self, x):
        feat_map = self.feature_extractor(x)       # [B, C, H, W]
        feat_map = self.reduce(feat_map)           # [B, neck_dim, H, W]

        multi_feat = self.multi_scale(feat_map)    # [B, neck_dim, H, W]

        if self.use_residual:
            feat_map = feat_map + multi_feat
        else:
            feat_map = multi_feat

        feat_map = self.refine(feat_map)           # [B, neck_dim, H, W]

        pooled = self.pool(feat_map)               # [B, neck_dim, 1, 1]
        feat = torch.flatten(pooled, 1)            # [B, neck_dim]
        return feat

    def forward(self, x):
        feat_map = self.feature_extractor(x)       # [B, C, H, W]
        # print("feat_map shape:", feat_map.shape)
        
        feat_map = self.reduce(feat_map)           # [B, neck_dim, H, W]

        multi_feat = self.multi_scale(feat_map)    # [B, neck_dim, H, W]

        if self.use_residual:
            feat_map = feat_map + multi_feat
        else:
            feat_map = multi_feat

        feat_map = self.refine(feat_map)           # [B, neck_dim, H, W]

        pooled = self.pool(feat_map)               # [B, neck_dim, 1, 1]
        logits = self.classifier(pooled)           # [B, num_classes]

        return logits