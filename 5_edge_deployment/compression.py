import copy
import torch


def weight_tensors(model):
    return [(m, "weight") for m in model.modules()
            if m is not model and hasattr(m, "weight") and isinstance(m.weight, torch.Tensor)
            and m.weight.dim() == 2]


def quantize_int8(model):
    model = copy.deepcopy(model)
    with torch.no_grad():
        for m, _ in weight_tensors(model):
            s = m.weight.abs().max() / 127
            if s > 0:
                m.weight.copy_(torch.round(m.weight / s).clamp(-127, 127) * s)
    return model


def storage_bytes(model, int8=False):
    total = 0
    weights = {id(m.weight) for m, _ in weight_tensors(model)}
    for p in model.parameters():
        if id(p) in weights:
            nnz = int((p != 0).sum())
            dense = nnz == p.numel()
            per = (1 if int8 else 4) + (0 if dense else 2)
            total += (p.numel() if dense else nnz) * per + (4 if int8 else 0)
        else:
            total += p.numel() * 4
    return total
