"""AdamW ownership and parameter grouping."""

import torch
from torch import nn


def adamw(block, *, lr, weight_decay):
    decay, no_decay = [], []
    for root in block:
        for module in root.modules():
            for name, parameter in module.named_parameters(recurse=False):
                group = no_decay if name.endswith("bias") or isinstance(module, nn.LayerNorm) else decay
                group.append(parameter)
    return torch.optim.AdamW([dict(params=decay, weight_decay=weight_decay),
                             dict(params=no_decay, weight_decay=0.)],
                            lr=lr, betas=(0.9, 0.999))
