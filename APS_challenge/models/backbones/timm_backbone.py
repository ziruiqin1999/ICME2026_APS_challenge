import timm
import torch

from .base import BaseBackbone


class TimmBackbone(BaseBackbone):
    """
    将 timm 模型包装成统一的多层 feature extractor。
    输出为 list[Tensor]，每个元素都是 [B, C, H, W]。

    例如 convnext_tiny + 448x448 输入时，可能输出：
    feats[0]: [B, 96, 112, 112]
    feats[1]: [B, 192, 56, 56]
    feats[2]: [B, 384, 28, 28]
    feats[3]: [B, 768, 14, 14]
    """

    def __init__(
        self,
        model_name="convnext_tiny",
        pretrained=True,
        out_indices=(0, 1, 2, 3),
    ):
        super().__init__()

        self.model_name = model_name
        self.out_indices = out_indices

        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=out_indices,
        )

        if not hasattr(self.model, "feature_info"):
            raise ValueError(f"Model {model_name} does not support feature_info")

        self.out_channels = self.model.feature_info.channels()
        self.reductions = self.model.feature_info.reduction()

    def forward(self, x: torch.Tensor):
        feats = self.model(x)

        if not isinstance(feats, (list, tuple)):
            raise TypeError(
                f"Expected list/tuple of feature maps, but got {type(feats)}"
            )

        for i, feat in enumerate(feats):
            if not torch.is_tensor(feat):
                raise TypeError(
                    f"Feature at index {i} is not a tensor, got {type(feat)}"
                )
            if feat.dim() != 4:
                raise ValueError(
                    f"Feature at index {i} should be [B, C, H, W], "
                    f"but got shape {tuple(feat.shape)}"
                )

        return feats