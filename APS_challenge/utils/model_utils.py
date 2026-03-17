def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    return {
        "total": total_params,
        "trainable": trainable_params,
        "frozen": frozen_params,
    }


def format_num_params(num_params):
    if num_params >= 1e6:
        return f"{num_params / 1e6:.2f}M"
    if num_params >= 1e3:
        return f"{num_params / 1e3:.2f}K"
    return str(num_params)


def print_trainable_parameters(model, logger=print):
    stats = count_parameters(model)

    logger("Model Parameter Statistics:")
    logger(f"  Total params     : {stats['total']} ({format_num_params(stats['total'])})")
    logger(f"  Trainable params : {stats['trainable']} ({format_num_params(stats['trainable'])})")
    logger(f"  Frozen params    : {stats['frozen']} ({format_num_params(stats['frozen'])})")