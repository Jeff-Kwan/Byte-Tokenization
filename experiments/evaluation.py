"""Validation and optional routing interventions on held-out bytes."""
import torch
from experiments.data import open_bytes, windows
from experiments.metrics import Metrics, boundary_example
from experiments.scoring import autocast, score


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
        for i, start in enumerate(starts):
            tokens = windows(stream, [start], lengths[i] if lengths is not None else config.length, device)
            with autocast(device):
                result = score(model, tokens, config)
            metrics.add(result, tokens)
            masks.append(tuple(mask.cpu() for mask in result["actions"]))
            del result
        reference["models"][name] = {"masks": masks, "metrics": metrics.summary()}
    return reference



def randomized_routes(actions, generator):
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
                  bytes_scored=sum(lengths),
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
        for i, start in enumerate(starts):
            tokens = windows(stream, [start], lengths[i], device)
            with autocast(device):
                result = score(model, tokens, config)
                learned.add(result, tokens)
                actions = result["actions"]
                del result
                if not diagnostics or not actions:
                    continue
                random_masks = randomized_routes(actions, shuffle)
                modes = (
                    ("initialization_routes", tuple(m.to(device) for m in saved["masks"][i]), False),
                    ("randomized_routes", random_masks, False),
                    ("zero_coarse_prediction", actions, True),
                )
                for mode, masks, ablate in modes:
                    replay = score(model, tokens, config, actions=masks, ablate_coarse=ablate)
                    controls.setdefault(mode, Metrics(config)).add(replay, tokens)
                    del replay
                if i < 3:
                    examples.append(dict(offset=start,
                                         learned=[boundary_example(tokens, m) for m in actions],
                                         randomized=[boundary_example(tokens, m) for m in random_masks]))
        report["models"][name] = learned.summary()
        if controls:
            comparison = {mode: metrics.summary() for mode, metrics in controls.items()}
            comparison["boundary_examples"] = examples
            report["comparisons"][name] = comparison
    return report

