from pathlib import Path
import torch
import torch.nn as nn


def get_model_state_dict(model):
    if hasattr(model, "module"):
        return model.module.state_dict()
    return model.state_dict()


def save_checkpoint(
    save_path,
    model,
    optimizer,
    scheduler,
    epoch,
    best_acc,
    args,
    scaler=None,
):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    model_state = get_model_state_dict(model)

    ckpt = {
        "model": model_state,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "best_acc": best_acc,
        "args": vars(args) if hasattr(args, "__dict__") else args,
    }

    if scaler is not None:
        ckpt["scaler"] = scaler.state_dict()

    torch.save(ckpt, save_path)


def load_checkpoint(
    checkpoint_path,
    model,
    optimizer=None,
    scheduler=None,
    scaler=None,
    map_location="cpu",
    strict=True,
):
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=map_location)

    ckpt_state_dict = checkpoint["model"]
    model_state_dict = model.state_dict()

    ckpt_has_module = any(k.startswith("module.") for k in ckpt_state_dict.keys())
    model_has_module = any(k.startswith("module.") for k in model_state_dict.keys())

    if ckpt_has_module and not model_has_module:
        # ckpt 是多卡保存的，当前模型是单卡
        new_state_dict = {}
        for k, v in ckpt_state_dict.items():
            new_state_dict[k[len("module."):]] = v
        ckpt_state_dict = new_state_dict

    elif not ckpt_has_module and model_has_module:
        # ckpt 是单卡保存的，当前模型是多卡
        new_state_dict = {}
        for k, v in ckpt_state_dict.items():
            new_state_dict["module." + k] = v
        ckpt_state_dict = new_state_dict

    model.load_state_dict(ckpt_state_dict, strict=strict)

    if optimizer is not None and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])

    if scheduler is not None and checkpoint.get("scheduler") is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])

    if scaler is not None and checkpoint.get("scaler") is not None:
        scaler.load_state_dict(checkpoint["scaler"])

    epoch = checkpoint.get("epoch", 0)
    best_acc = checkpoint.get("best_acc", 0.0)

    return epoch, best_acc