"""Validation and optional routing interventions on held-out bytes."""
import torch
import numpy as np
from torch.nn import functional as F
from experiments.data import open_bytes
from experiments.tools.metrics import Metrics, boundary_example
from experiments.tools.scoring import autocast, score


def validation_batches(config, stream, starts, lengths, device):
    """Fixed training B/T; zero-length dummy rows keep the final batch static."""
    batch = config.batch_size
    for offset in range(0, len(starts), batch):
        sizes = lengths[offset:offset+batch]
        raw = np.zeros((batch, config.length), dtype=np.uint8)
        for row, (start, length) in enumerate(zip(starts[offset:offset+batch], sizes)):
            if not 0 < length <= config.length or start < 0 or start+length > len(stream):
                raise ValueError('invalid validation window')
            raw[row, :length] = stream[start:start+length]
        tokens = torch.from_numpy(raw).to(device=device, dtype=torch.long)
        valid = torch.tensor([*sizes, *([0]*(batch-len(sizes)))], device=device)
        yield offset, tokens, valid, sizes


def add_valid_metrics(metrics, result, tokens, lengths):
    """Score only real bytes, retaining the first-byte prior and byte weighting."""
    for row, length in enumerate(lengths):
        view = dict(result)
        costs = result['byte_costs'][row:row+1, :, :length]
        view.update(byte_costs=costs, byte_loss=costs.mean(), prediction_active=None, prediction_windows=1)
        view.pop('executed_routes', None)
        for key in ('actions', 'probabilities', 'eligible'):
            view[key] = tuple(x[row:row+1, :, :length] for x in result[key])
        if 'ntp_loss' in view:
            view['ntp_loss'] = costs[:, :1].mean()
        metrics.add(view, tokens[row:row+1, :length])


def validation_score(model, tokens, valid, config, **kwargs):
    if model.gates:
        kwargs['valid_lengths'] = valid
    return score(model, tokens, config, **kwargs)


@torch.no_grad()
def initial_reference(config, instances, stream, starts, device, lengths=None):
    reference = {"starts": starts, "models": {name: {} for name in instances}}
    if lengths is not None:
        reference["lengths"] = lengths
    if not getattr(config, "routing_diagnostics", True):
        return reference
    for name, model in instances.items():
        model.eval()
        masks = []
        metrics = Metrics(config)
        sizes = lengths if lengths is not None else [min(config.length,len(stream)-x) for x in starts]
        for offset, tokens, valid, real_lengths in validation_batches(config,stream,starts,sizes,device):
            with autocast(device):
                result = validation_score(model, tokens, valid, config)
            add_valid_metrics(metrics, result, tokens, real_lengths)
            masks.extend(tuple(mask[row:row+1,:,:n].cpu() for mask in result['actions'])
                         for row,n in enumerate(real_lengths))
            del result
        reference["models"][name] = {"masks": masks, "metrics": metrics.summary()}
    return reference



def randomized_routes(actions, generator, lengths=None):
    if lengths is not None:
        shuffled = tuple(torch.zeros_like(mask) for mask in actions)
        for row, length in enumerate(lengths):
            values = randomized_routes(tuple(mask[row:row+1,:,:length] for mask in actions), generator)
            for target, value in zip(shuffled, values):target[row:row+1,:,:length] = value
        return shuffled
    # A common permutation preserves nesting and the count of effective
    # boundaries at every level. The final byte cannot affect a future byte.
    order = torch.rand(actions[0][..., :-1].shape, generator=generator).argsort(-1).to(actions[0].device)
    return tuple(torch.cat((mask[..., :-1].gather(-1, order), mask[..., -1:]), -1) for mask in actions)



@torch.no_grad()
def evaluate_models(config, instances, reference, device):
    stream = open_bytes(config.data, config.eval_split)
    diagnostics = getattr(config, "routing_diagnostics", True)
    starts = reference["starts"]
    lengths = reference.get("lengths", [min(config.length, len(stream) - start) for start in starts])
    report = dict(emission_policy="stochastic" if getattr(config, "stochastic_evaluation", False) else "threshold-0.5",
                  split=config.eval_split, windows=len(starts), window_length=config.length,
                  bytes_scored=sum(lengths), batch_size=config.batch_size, right_padded=True,
                  models={}, at_initialization={}, comparisons={})
    for name, model in instances.items():
        model.eval()
        torch.manual_seed(config.seed + 3)
        shuffle = torch.Generator().manual_seed(config.seed + 4)
        saved = reference["models"][name]
        if diagnostics:
            report["at_initialization"][name] = saved["metrics"]
        learned = Metrics(config)
        controls = {}
        examples = []
        for offset, tokens, valid, real_lengths in validation_batches(config,stream,starts,lengths,device):
            with autocast(device):
                result = validation_score(model, tokens, valid, config)
                add_valid_metrics(learned, result, tokens, real_lengths)
                actions = result["actions"]
                del result
                if not diagnostics or not actions:
                    continue
                random_masks = randomized_routes(actions, shuffle, real_lengths)
                initial = []
                for level in range(len(actions)):
                    rows = [F.pad(saved['masks'][offset+row][level].to(device),
                                  (0,config.length-n)) for row,n in enumerate(real_lengths)]
                    rows += [torch.zeros_like(rows[0]) for _ in range(config.batch_size-len(rows))]
                    initial.append(torch.cat(rows,0))
                modes = (("initialization_routes",tuple(initial),False),
                         ("randomized_routes",random_masks,False),
                         ("zero_coarse_prediction",actions,True))
                for mode, masks, ablate in modes:
                    replay = validation_score(model,tokens,valid,config,actions=masks,ablate_coarse=ablate)
                    add_valid_metrics(controls.setdefault(mode,Metrics(config)),replay,tokens,real_lengths)
                    del replay
                for row,n in enumerate(real_lengths):
                    if offset+row >= 3:break
                    examples.append(dict(offset=starts[offset+row],
                        learned=[boundary_example(tokens[row:row+1,:n],m[row:row+1,:,:n]) for m in actions],
                        randomized=[boundary_example(tokens[row:row+1,:n],m[row:row+1,:,:n]) for m in random_masks]))
        report["models"][name] = learned.summary()
        if controls:
            comparison = {mode: metrics.summary() for mode, metrics in controls.items()}
            comparison["boundary_examples"] = examples
            report["comparisons"][name] = comparison
    return report
