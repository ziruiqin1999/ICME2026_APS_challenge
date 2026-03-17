import os
import time
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.detection_datasets import APSImageDataset
from models.builder import build_model
from utils import (
    build_train_transform,
    print_trainable_parameters,
    save_checkpoint,
    load_checkpoint,
    build_logger,
)


def compute_accuracy(logits, labels):
    preds = torch.argmax(logits, dim=1)
    correct = (preds == labels).sum().item()
    total = labels.size(0)
    return correct, total


def train_one_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    pbar = tqdm(loader, desc="Train", leave=False)

    for batch in pbar:
        if len(batch) != 2:
            raise ValueError(
                f"Train loader should return (image, label), but got batch with length {len(batch)}"
            )

        images, labels = batch
        images = images.to(device, non_blocking=True)
        labels = torch.as_tensor(labels, dtype=torch.long, device=device)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        correct, batch_size = compute_accuracy(logits, labels)

        total_loss += loss.item() * batch_size
        total_correct += correct
        total_samples += batch_size

        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples
        pbar.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{avg_acc:.4f}")

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    pbar = tqdm(loader, desc="Val", leave=False)

    for batch in pbar:
        if len(batch) != 2:
            raise ValueError(
                f"Val loader should return (image, label), but got batch with length {len(batch)}"
            )

        images, labels = batch
        images = images.to(device, non_blocking=True)
        labels = torch.as_tensor(labels, dtype=torch.long, device=device)

        logits = model(images)
        loss = criterion(logits, labels)

        correct, batch_size = compute_accuracy(logits, labels)

        total_loss += loss.item() * batch_size
        total_correct += correct
        total_samples += batch_size

        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples
        pbar.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{avg_acc:.4f}")

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc


def build_optimizer(model, args):
    return torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )


def build_scheduler(optimizer, args):
    if args.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
            eta_min=args.min_lr,
        )

    if args.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=args.step_size,
            gamma=args.gamma,
        )

    if args.scheduler == "none":
        return None

    raise ValueError(f"Unsupported scheduler: {args.scheduler}")


def parse_gpu_ids(gpu_ids_str):
    return [int(x) for x in gpu_ids_str.split(",") if x.strip() != ""]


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
    logger(f"Hidden dim: {args.hidden_dim}")
    logger(f"Neck dim: {args.neck_dim}")
    logger(f"Use residual: {args.use_residual}")
    logger(f"Train json: {args.train_json}")
    logger(f"Val json: {args.val_json}")
    logger(f"Save dir: {args.save_dir}")
    logger(f"Resume path: {args.resume if args.resume else 'None'}")

    transform = build_train_transform(args.image_size)

    train_dataset = APSImageDataset(
        json_path=args.train_json,
        transform=transform,
    )
    logger(f"Train samples: {len(train_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=use_cuda,
        drop_last=False,
    )

    use_val = args.val_json is not None and str(args.val_json).strip() != ""

    if use_val:
        val_dataset = APSImageDataset(
            json_path=args.val_json,
            transform=transform,
        )
        logger(f"Val samples: {len(val_dataset)}")

        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=use_cuda,
            drop_last=False,
        )
    else:
        val_loader = None
        logger("No validation set provided. Validation will be skipped.")

    model = build_model(args)
    print_trainable_parameters(model, logger=logger)
    model = model.to(device)

    # 调试阶段默认建议单卡。只有明确需要时再开 DataParallel。
    if use_cuda and len(gpu_ids) > 1 and args.use_dataparallel:
        logger(f"Using DataParallel on GPUs: {gpu_ids}")
        model = nn.DataParallel(model, device_ids=gpu_ids)

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, args)
    scheduler = build_scheduler(optimizer, args)
    scaler = torch.cuda.amp.GradScaler() if args.amp and use_cuda else None

    start_epoch = 0
    best_metric = 0.0
    best_metric_name = "val_acc" if use_val else "train_acc"

    if args.resume is not None and str(args.resume).strip() != "":
        start_epoch, best_metric = load_checkpoint(
        checkpoint_path=args.resume,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        map_location=device,
    )

    # 先做一次 dry forward，定位 forward 阶段是否正常
    logger("Running one dry forward pass before training...")
    model.eval()
    with torch.no_grad():
        batch = next(iter(train_loader))
        if len(batch) != 2:
            raise ValueError(f"Expected batch length 2, got {len(batch)}")

        images, labels = batch
        images = images.to(device, non_blocking=True)
        labels = torch.as_tensor(labels, dtype=torch.long, device=device)

        logits = model(images)
        logger(
            f"Dry forward success: images={tuple(images.shape)}, "
            f"logits={tuple(logits.shape)}"
        )
    model.train()

    logger("Start training...")

    for epoch in range(start_epoch + 1, args.epochs + 1):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            scaler=scaler,
        )

        if use_val:
            val_loss, val_acc = validate_one_epoch(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
            )
            current_metric = val_acc
        else:
            val_loss, val_acc = None, None
            current_metric = train_acc

        if scheduler is not None:
            scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - start_time

        if use_val:
            logger(
                f"Epoch [{epoch}/{args.epochs}] "
                f"lr={lr:.6e} "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
                f"time={elapsed:.1f}s"
            )
        else:
            logger(
                f"Epoch [{epoch}/{args.epochs}] "
                f"lr={lr:.6e} "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"time={elapsed:.1f}s"
            )

        save_checkpoint(
            save_path=Path(args.save_dir) / "last.pth",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_acc=best_metric,
            args=args,
            scaler=scaler,
        )

        if current_metric > best_metric:
            best_metric = current_metric
            save_checkpoint(
                save_path=Path(args.save_dir) / "best.pth",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_acc=best_metric,
                args=args,
                scaler=scaler,
            )
            logger(f"Saved new best model with {best_metric_name}={best_metric:.4f}")

    logger(f"Training finished. Best {best_metric_name} = {best_metric:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # data
    parser.add_argument(
        "--train_json",
        type=str,
        default="APS_challenge/data/train_annotations.json",
    )
    parser.add_argument(
        "--val_json",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="APS_challenge/checkpoint",
    )

    # model
    parser.add_argument("--num_classes", type=int, default=17)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--hidden_dim", type=int, default=512)

    parser.add_argument(
        "--model_name",
        type=str,
        default="aps_multiscale",
        choices=["aps_classifier", "aps_multiscale"],
    )
    parser.add_argument("--neck_dim", type=int, default=256)
    parser.add_argument("--use_residual", action="store_true")

    parser.add_argument("--backbone_source", type=str, default="timm")
    parser.add_argument("--backbone_name", type=str, default="convnext_tiny")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--freeze_backbone", action="store_true")

    # training
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--weight_decay", type=float, default=1e-4)

    parser.add_argument(
        "--scheduler",
        type=str,
        default="cosine",
        choices=["cosine", "step", "none"],
    )
    parser.add_argument("--step_size", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.1)

    parser.add_argument("--amp", action="store_true")

    # resume
    parser.add_argument(
        "--resume",
        type=str,
        # default="APS_challenge/checkpoint/last.pth",
        default=None,
        help="Path to checkpoint for resuming training",
    )

    # gpu
    parser.add_argument(
        "--gpu_ids",
        type=str,
        default="0",
        help="Comma separated gpu ids, e.g. '0' or '0,1'",
    )
    parser.add_argument(
        "--use_dataparallel",
        action="store_true",
        help="Enable nn.DataParallel when multiple GPUs are provided",
    )

    args = parser.parse_args()
    main(args)