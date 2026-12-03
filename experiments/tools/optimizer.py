"""AdamW parameter roles, learning rates and optimizer updates."""
import math
import torch

DEFAULT_GATE_LR_MULTIPLIER = 0.1


def tokenizer_parameters(model):
    """Fine-stage encoder through token fusion.

    Covers the fine embedding, the first (fine) stage, the emission gate, the
    interval pooling with its normalization, and the scale-fusion module, but
    not the coarse stage or the readout.
    """
    stages = getattr(model, "stages", None)
    if stages is None or len(stages) == 0:
        raise ValueError("tokenizer LR multiplier requires a model with fine stages")
    modules = [getattr(model, "embedding", None), stages[0]]
    modules.extend(getattr(model, "gates", ()) or ())
    modules.extend(getattr(model, "pooling", ()) or ())
    modules.extend(getattr(model, "pool_norms", ()) or ())
    modules.append(getattr(model, "merge", None))
    return [p for module in modules if module is not None for p in module.parameters()]



def _gate_output_decay(groups, model, weight_decay):
    """Split only scalar gate readout weights, preserving their LR group."""
    if weight_decay is None:
        return groups
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("gate output weight decay must be finite and nonnegative")
    weights = set()
    for gate in getattr(model, "gates", ()):
        output = gate[-1] if isinstance(gate, torch.nn.Sequential) else gate
        if not isinstance(output, torch.nn.Linear) or output.out_features != 1:
            raise ValueError("gate output decay requires a scalar linear readout")
        weights.add(id(output.weight))
    result = []
    for group in groups:
        special = [p for p in group["params"] if id(p) in weights]
        ordinary = [p for p in group["params"] if id(p) not in weights]
        if ordinary:
            result.append(dict(group, params=ordinary))
        if special:
            result.append(dict(group, params=special, weight_decay=weight_decay))
    return result



def _exclude_bias_norm_decay(groups, model):
    """Split decay within each LR group by module role, not tensor rank."""
    norm_types = (torch.nn.LayerNorm, torch.nn.RMSNorm, torch.nn.GroupNorm,
                  torch.nn.modules.batchnorm._NormBase,
                  torch.nn.modules.instancenorm._InstanceNorm)
    exempt = set()
    for module in model.modules():
        for name, parameter in module.named_parameters(recurse=False):
            if name == "bias" or isinstance(module, norm_types):
                exempt.add(id(parameter))
    result = []
    for group in groups:
        for no_decay in (False, True):
            parameters = [p for p in group['params'] if (id(p) in exempt) == no_decay]
            if parameters:
                result.append(dict(group, params=parameters, **({'weight_decay': 0.} if no_decay else {})))
    return result



def _optimizer_groups(groups, model, gate_output_weight_decay):
    return _exclude_bias_norm_decay(_gate_output_decay(groups, model, gate_output_weight_decay), model)



def make_optimizer(model, lr, gate_lr_multiplier=DEFAULT_GATE_LR_MULTIPLIER,
                   tokenizer_lr_multiplier=None, gate_output_weight_decay=None, weight_decay=.01,
                   fused=None, capturable=False):
    """Separate emission-gate weights, or the whole tokenizer group, from the rest."""
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight decay must be finite and nonnegative")
    if not math.isfinite(gate_lr_multiplier) or gate_lr_multiplier < 0:
        raise ValueError("gate LR multiplier must be finite and nonnegative")
    if tokenizer_lr_multiplier is not None:
        if (not math.isfinite(tokenizer_lr_multiplier) or tokenizer_lr_multiplier <= 0):
            raise ValueError("tokenizer LR multiplier must be finite and positive")
        if gate_lr_multiplier != 1:
            raise ValueError("a tokenizer LR multiplier covers the gate; set the gate multiplier to 1")
        tokenizer_ids = {id(p) for p in tokenizer_parameters(model)}
        tokenizer, rest = [], []
        for parameter in model.parameters():
            (tokenizer if id(parameter) in tokenizer_ids else rest).append(parameter)
        if not tokenizer:
            raise ValueError("tokenizer LR multiplier found no tokenizer parameters")
        groups = [dict(params=rest, lr=lr, lr_multiplier=1.),
                  dict(params=tokenizer, lr=lr * tokenizer_lr_multiplier, lr_multiplier=tokenizer_lr_multiplier)]
        return torch.optim.AdamW(_optimizer_groups(groups, model, gate_output_weight_decay), lr=lr, weight_decay=weight_decay, fused=fused, capturable=capturable)
    gate_ids = {id(p) for gate in getattr(model, "gates", ()) for p in gate.parameters()}
    gate, rest = [], []
    for parameter in model.parameters():
        (gate if id(parameter) in gate_ids else rest).append(parameter)
    groups = [dict(params=rest, lr=lr, lr_multiplier=1.)]
    if gate:
        groups.append(dict(params=gate, lr=lr * gate_lr_multiplier, lr_multiplier=gate_lr_multiplier))
    return torch.optim.AdamW(_optimizer_groups(groups, model, gate_output_weight_decay), lr=lr, weight_decay=weight_decay, fused=fused, capturable=capturable)



def optimizer_step(model, optimizer, max_grad_norm=None):
    """Clip the accumulated global model gradient before AdamW updates."""
    norm = None
    if max_grad_norm is not None:
        if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
            raise ValueError("max gradient norm must be finite and positive")
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    return norm



def set_learning_rate(optimizer, lr):
    for group in optimizer.param_groups:
        value = lr * group["lr_multiplier"]
        if isinstance(group["lr"], torch.Tensor):
            group["lr"].fill_(value)
        else:
            group["lr"] = value



def learning_rate_metrics(config, lr):
    tokenizer = getattr(config, "tokenizer_lr_multiplier", None)
    rates = dict(lr=lr, gate_lr=lr * (tokenizer if tokenizer is not None else config.gate_lr_multiplier))
    if tokenizer is not None:
        rates["tokenizer_lr"] = lr * tokenizer
    return rates



def make_training_optimizer(model, config, *, lr=None):
    """Use exactly the configured parameter roles in every training-step caller."""
    full_step = config.cuda_graph_train_step
    return make_optimizer(model, config.lr if lr is None else lr,
        config.gate_lr_multiplier, config.tokenizer_lr_multiplier,
        config.gate_output_weight_decay, weight_decay=config.weight_decay,
        fused=True if full_step else None, capturable=full_step)
