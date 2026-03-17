from models.classifier import APSClassifier, APSMultiScaleClassifier


def build_model(args):
    model_name = getattr(args, "model_name", "aps_classifier")

    if model_name == "aps_multiscale":
        model = APSMultiScaleClassifier(
            num_classes=args.num_classes,
            backbone_source=args.backbone_source,
            backbone_name=args.backbone_name,
            pretrained=args.pretrained,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            freeze_backbone=args.freeze_backbone,
            neck_dim=args.neck_dim,
            use_residual=args.use_residual,
        )
    else:
        model = APSClassifier(
            num_classes=args.num_classes,
            backbone_source=args.backbone_source,
            backbone_name=args.backbone_name,
            pretrained=args.pretrained,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            freeze_backbone=args.freeze_backbone,
        )

    return model