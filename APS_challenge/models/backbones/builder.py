from .timm_backbone import TimmBackbone


def build_backbone(
    source="timm",
    model_name="convnext_tiny",
    pretrained=True,
    **kwargs,
):
    """
    统一 backbone 构造器
    以后可以在这里扩展 clip / open_clip / microsoft / hf 等来源
    """

    if source == "timm":
        return TimmBackbone(
            model_name=model_name,
            pretrained=pretrained,
        )

    raise ValueError(f"Unsupported backbone source: {source}")