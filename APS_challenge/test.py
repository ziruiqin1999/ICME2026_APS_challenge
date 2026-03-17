import os
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.detection_datasets import APSImageDataset
from models.builder import build_model
from utils import (
    build_val_transform,
    build_logger,
    load_checkpoint,
)


def parse_gpu_ids(gpu_ids_str):
    return [int(x) for x in gpu_ids_str.split(",") if x.strip() != ""]


@torch.no_grad()
def predict(model, loader, device, save_txt_path, logger):
    model.eval()
    results = []

    dataset = loader.dataset
    sample_idx = 0

    pbar = tqdm(loader, desc="Test", leave=False)

    for batch in pbar:
        if len(batch) != 2:
            raise ValueError(
                f"Test loader should return (image, label), "
                f"but got batch with length {len(batch)}"
            )

        images, _ = batch
        images = images.to(device, non_blocking=True)

        logits = model(images)

        if not torch.is_tensor(logits):
            raise TypeError(f"Model output must be a tensor, but got {type(logits)}")
        if logits.ndim != 2:
            raise ValueError(f"Logits shape should be [B, C], but got {tuple(logits.shape)}")

        preds = torch.argmax(logits, dim=1).cpu().tolist()
        batch_size = len(preds)

        for i, pred in enumerate(preds):
            image_path = dataset.samples[sample_idx + i]["image_path"]
            image_name = os.path.basename(image_path)
            results.append((image_name, int(pred)))

        sample_idx += batch_size

    if sample_idx != len(dataset):
        raise RuntimeError(
            f"Prediction count mismatch: processed {sample_idx}, "
            f"but dataset has {len(dataset)} samples"
        )

    save_txt_path = Path(save_txt_path)
    save_txt_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_txt_path, "w", encoding="utf-8") as f:
        for image_name, pred in results:
            f.write(f"{image_name} {pred}\n")

    logger(f"Prediction txt saved to: {save_txt_path}")
    logger(f"Total predictions: {len(results)}")


def main(args):
    gpu_ids = parse_gpu_ids(args.gpu_ids)
    use_cuda = torch.cuda.is_available() and len(gpu_ids) > 0

    if use_cuda:
        device = torch.device(f"cuda:{gpu_ids[0]}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    os.makedirs(args.save_dir, exist_ok=True)
    logger = build_logger(args.save_dir)

    logger(f"Using device: {device}")
    logger(f"GPU ids: {gpu_ids if use_cuda else 'cpu'}")
    logger(f"Model name: {args.model_name}")
    logger(f"Backbone: {args.backbone_source}/{args.backbone_name}")
    logger(f"Image size: {args.image_size}")
    logger(f"Test json: {args.test_json}")
    logger(f"Checkpoint: {args.ckpt_path}")
    logger(f"Save dir: {args.save_dir}")

    transform = build_val_transform(args.image_size)

    test_dataset = APSImageDataset(
        json_path=args.test_json,
        transform=transform,
    )
    logger(f"Test samples: {len(test_dataset)}")

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_cuda,
        drop_last=False,
    )

    model = build_model(args)
    model = model.to(device)

    start_epoch, best_metric = load_checkpoint(
        checkpoint_path=args.ckpt_path,
        model=model,
        optimizer=None,
        scheduler=None,
        scaler=None,
        map_location="cpu",
    )
    logger(f"Checkpoint loaded from: {args.ckpt_path}")
    logger(f"Checkpoint epoch: {start_epoch}")
    logger(f"Checkpoint best_acc: {best_metric}")

    if use_cuda and len(gpu_ids) > 1 and args.use_dataparallel:
        logger(f"Using DataParallel on GPUs: {gpu_ids}")
        model = nn.DataParallel(model, device_ids=gpu_ids)

    predict(
        model=model,
        loader=test_loader,
        device=device,
        save_txt_path=Path(args.save_dir) / args.output_txt,
        logger=logger,
    )

    logger("Test finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # data
    parser.add_argument(
        "--test_json",
        type=str,
        default="APS_challenge/data/val_annotations.json",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="APS_challenge/test_outputs",
    )
    parser.add_argument(
        "--output_txt",
        type=str,
        default="result5.txt",
    )

    # checkpoint
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default="APS_challenge/checkpoint/last.pth",
    )

    # model
    parser.add_argument("--num_classes", type=int, default=17)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--hidden_dim", type=int, default=512)

    parser.add_argument(
        "--model_name",
        type=str,
        default="aps_classifier",
        choices=["aps_classifier", "aps_multiscale"],
    )
    parser.add_argument("--neck_dim", type=int, default=256)
    parser.add_argument("--use_residual", action="store_true")

    parser.add_argument("--backbone_source", type=str, default="timm")
    parser.add_argument("--backbone_name", type=str, default="convnext_tiny")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--freeze_backbone", action="store_true")

    # test
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)

    # gpu
    parser.add_argument(
        "--gpu_ids",
        type=str,
        default="1",
        help="Comma separated gpu ids, e.g. '0' or '0,1'",
    )
    parser.add_argument(
        "--use_dataparallel",
        action="store_true",
        help="Enable nn.DataParallel when multiple GPUs are provided",
    )

    args = parser.parse_args()
    main(args)