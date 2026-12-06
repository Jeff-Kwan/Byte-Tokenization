"""AdamW parameter roles, learning rates and optimizer updates."""
import math
import torch

def make_optimizer(model, lr, *, weight_decay=.01, fused=None, capturable=False):
    """One shared LR/decay, with bias and normalization weights exempt from decay."""
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight decay must be finite and nonnegative")
    norm_types = (torch.nn.LayerNorm, torch.nn.RMSNorm, torch.nn.GroupNorm,
                  torch.nn.modules.batchnorm._NormBase,
                  torch.nn.modules.instancenorm._InstanceNorm)
    exempt = {id(parameter) for module in model.modules()
              for name, parameter in module.named_parameters(recurse=False)
              if name == "bias" or isinstance(module, norm_types)}
    parameters = list(model.parameters())
    groups = []
    for no_decay in (False, True):
        selected = [p for p in parameters if (id(p) in exempt) == no_decay]
        if selected:
            groups.append(dict(params=selected, weight_decay=0. if no_decay else weight_decay))
    return torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay,
                             fused=fused, capturable=capturable)


def optimizer_step(model, optimizer, max_grad_norm=None):
    """Clip the accumulated global model gradient before AdamW updates."""
    norm = None
    if max_grad_norm is not None:
        if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
            raise ValueError("max gradient norm must be finite and positive")
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return norm



def set_learning_rate(optimizer, lr):
    for group in optimizer.param_groups:
        if isinstance(group["lr"], torch.Tensor):
            group["lr"].fill_(lr)
        else:
            group["lr"] = lr



def make_training_optimizer(model, config, *, lr=None):
    """Use exactly the configured parameter roles in every training-step caller."""
    full_step = config.cuda_graph_train_step
    return make_optimizer(model, config.lr if lr is None else lr,
        weight_decay=config.weight_decay,
        fused=True if full_step else None, capturable=full_step)
