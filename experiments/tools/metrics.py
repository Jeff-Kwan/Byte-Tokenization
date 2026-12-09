"""Detached training/evaluation summaries with one packed host transfer."""
import math
import numpy as np
import torch


def boundary_example(tokens, actions, limit=120):
    # repr keeps splits within a multi-byte character visible and unambiguous.
    raw = bytes(tokens[0, :limit].tolist())
    cuts = np.flatnonzero(actions[0, 0, :limit].cpu().numpy()) + 1
    groups = []
    start = 0
    for end in cuts:
        groups.append(repr(raw[start:end]))
        start = end
    if start < len(raw):
        groups.append(repr(raw[start:]) + " (open)")
    return " | ".join(groups)



def emitted_length_histogram(actions):
    """Device histogram of completed intervals, including duplicate routes."""
    length = actions.size(-1)
    positions = torch.arange(1, length + 1, device=actions.device)
    ends = torch.where(actions, positions, 0).cummax(-1).values
    previous = torch.nn.functional.pad(ends[..., :-1], (1, 0))
    lengths = positions - previous
    histogram = torch.zeros(length + 1, dtype=torch.int64, device=actions.device)
    histogram.scatter_add_(0, lengths.flatten(), actions.to(torch.int64).flatten())
    return histogram



class Metrics:
    """Accumulate detached device summaries, then transfer one packed report.

    Training callers disable details unless a histogram was requested. Evaluation
    keeps full diagnostics by default. Sparse training logs describe logged
    batches, not averages of unlogged steps.
    """

    def __init__(self, config, *, details=True):
        self.details = details
        self.bytes = self.windows = 0
        self.has_ntp = False
        self.has_latent = False
        self._values = None
        self._histograms = []
        self._gate_count = None
        self._latent_levels = None

    @torch.no_grad()
    def add(self, result, tokens):
        self.bytes += tokens.numel()
        self.windows += tokens.size(0)
        self.has_ntp |= "ntp_loss" in result
        device = result["byte_loss"].device
        def scalar(value):
            return (value.detach().double() if isinstance(value, torch.Tensor) else
                    torch.full((), value, device=device, dtype=torch.float64))
        values = [scalar(result["byte_loss"]) * tokens.numel(),
                  scalar(result["route_loss"]) * tokens.size(0) if result["actions"] else scalar(0.),
                  scalar(result.get("ntp_loss", 0.)) * tokens.numel(),
                  scalar(result.get("executed_routes", 0))]
        count = len(result["actions"])
        if self._gate_count is None:
            self._gate_count = count
        if count != self._gate_count:
            raise ValueError("gate count changed within a metrics accumulator")
        for i, (actions, probs, eligible) in enumerate(zip(
                result["actions"], result["probabilities"], result["eligible"], strict=True)):
            values.extend([eligible.sum().double(), actions.sum().double(),
                           (probs.detach().float() * eligible).sum().double()])
            if self.details:
                histogram = emitted_length_histogram(actions)
                if i == len(self._histograms):
                    self._histograms.append(histogram)
                else:
                    previous = self._histograms[i]
                    width = max(previous.numel(), histogram.numel())
                    self._histograms[i] = (torch.nn.functional.pad(previous, (0, width - previous.numel())) +
                                           torch.nn.functional.pad(histogram, (0, width - histogram.numel())))
        if 'latent_ntp_loss' in result:
            self.has_latent = True
            pairs = scalar(result['latent_ntp_pairs'])
            values.extend((scalar(result['latent_ntp_loss']) * pairs, pairs))
        latent_levels = result.get('latent_ntp_levels', {})
        keys = tuple(sorted(latent_levels))
        if self._latent_levels is None:
            self._latent_levels = keys
        if keys != self._latent_levels:
            raise ValueError('latent objective levels changed within a metrics accumulator')
        for level in keys:
            item = latent_levels[level]
            pairs = scalar(item['pairs'])
            values.extend((scalar(item['loss']) * pairs, pairs))
        packed = torch.stack(values)
        self._values = packed if self._values is None else self._values + packed

    def summary(self):
        if self._values is None:
            raise ValueError("cannot summarize empty metrics")
        # Histograms join the same transfer; only small count arrays reach Python.
        packed = torch.cat([self._values, *(h.double() for h in self._histograms)])
        values = packed.cpu().tolist()
        byte_nll = values[0] / self.bytes
        metrics = dict(byte_nll=byte_nll, byte_perplexity=math.exp(byte_nll), gates=[], prediction_bytes=self.bytes)
        cursor = self._values.numel()
        for i in range(self._gate_count):
            eligible, emitted, probability = values[4+3*i:7+3*i]
            gate = dict(eligible=int(eligible), emitted=int(emitted),
                        emission_frequency=emitted / eligible if eligible else None,
                        emission_probability=probability / eligible if eligible else None)
            if self.details:
                size = self._histograms[i].numel()
                histogram_key = "token_length_counts_bytes" if i == 0 else "token_length_counts_middle_tokens"
                gate[histogram_key] = {length:int(count) for length, count in
                                                     enumerate(values[cursor:cursor+size]) if count}
                cursor += size
            if i > 0:
                byte_eligible = values[4]
                gate.update(level=i, native_axis='middle_tokens',
                            byte_equivalent_emission_frequency=emitted / byte_eligible if byte_eligible else None)
            metrics["gates"].append(gate)
        if values[3]:
            metrics["executed_routes_per_window"] = values[3] / self.windows
        if self.has_latent:
            offset = 4 + 3 * self._gate_count
            numerator, pairs = values[offset:offset+2]
            metrics['latent_ntp_loss'] = numerator / pairs if pairs else 0.
            metrics['latent_ntp_pairs'] = int(pairs)
        if self._latent_levels:
            offset = 4 + 3 * self._gate_count + (2 if self.has_latent else 0)
            metrics['latent_ntp_levels'] = {}
            for i, level in enumerate(self._latent_levels):
                numerator, pairs = values[offset+2*i:offset+2*i+2]
                metrics['latent_ntp_levels'][level] = dict(loss=numerator/pairs if pairs else 0., pairs=int(pairs))
        if self.has_ntp:
            metrics["ntp_nll"] = values[2] / self.bytes
        if self._gate_count:
            metrics["route_surrogate"] = values[1] / self.windows
        return metrics

