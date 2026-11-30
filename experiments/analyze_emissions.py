"""Where do emission boundaries fall, and is that better than chance?

Loads a trained attention hierarchy, samples routes on validation windows, and
reports the byte context around each emission: word ends, word starts, inside
words, whitespace/punctuation, plus patch-length distributions and a
rate-matched chance control. Also prints a marked passage with `|` boundaries.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.experiment import autocast, book_windows, models, open_bytes, windows


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", help="Explicit checkpoint; defaults to RUN/weights.pt")
    p.add_argument("--output", help="Report path; defaults to RUN/emission-placement.json")
    p.add_argument("--windows", type=int, default=16)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--passage", type=int, default=256)
    p.add_argument("--seed", type=int, default=1234)
    return p.parse_args()


def is_word(byte):
    return (48 <= byte <= 57) or (65 <= byte <= 90) or (97 <= byte <= 122)


def is_space(byte):
    return byte in b" \t\n\r\v\f"


def categories(previous, following):
    """Classify a boundary after ``previous`` with ``following`` next in the window."""
    pw, fw = is_word(previous), is_word(following)
    return dict(
        word_end=pw and not fw,
        word_start=(not pw) and fw,
        inside_word=pw and fw,
        after_space=is_space(previous),
        before_space=is_space(following),
        before_newline=following == 10,
        after_punctuation=(not is_word(previous)) and (not is_space(previous)),
    )


def render(tokens, actions, limit):
    raw = bytes(tokens[:limit].tolist())
    cuts = np.flatnonzero(actions[:limit]) + 1
    pieces, start = [], 0
    for end in cuts:
        pieces.append(raw[start:end].decode("utf-8", "replace"))
        start = end
    if start < len(raw):
        pieces.append(raw[start:].decode("utf-8", "replace"))
    return "|".join(pieces).replace("\n", "\\n")


def main():
    args = parse_args()
    run = Path(args.run)
    config = argparse.Namespace(**json.loads((run / "config.json").read_text()))
    config.compile = False
    device = torch.device("cuda")
    torch.manual_seed(args.seed)

    data = open_bytes(config.data, config.eval_split)
    if getattr(config, "within_book", False):
        offsets = book_windows(config.data, config.eval_split, len(data), config.length)
        full = [s for s, length in offsets.items() if length == config.length]
    else:
        full = range(0, len(data) - config.length + 1, config.length)
    if args.windows < 1 or args.batch < 1 or not len(full):
        raise ValueError("positive windows/batch and at least one full validation window are required")
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(full, size=min(args.windows, len(full)), replace=False)

    model = models(config, device)["-".join(map(str, config.layers_per_scale[0]))]
    model.load_state_dict(torch.load(Path(args.checkpoint) if args.checkpoint else run / "weights.pt", map_location=device, weights_only=True)[
        "-".join(map(str, config.layers_per_scale[0]))])
    model.eval()

    emitted = {key: 0 for key in ("word_end", "word_start", "inside_word", "after_space",
                                  "before_space", "before_newline", "after_punctuation")}
    chance = {key: 0 for key in emitted}
    positions = 0
    total_positions = 0
    patches = []
    emission_count = 0
    classified_emissions = 0
    passages = []
    with torch.no_grad():
        for start in range(0, len(chosen), args.batch):
            tokens = windows(data, list(chosen[start:start + args.batch]), config.length, device)
            with autocast(device):
                result = model(tokens, config.group_size)
            actions = result["actions"][0].cpu().numpy()
            raw = tokens.cpu().numpy().astype(np.uint8)
            batches, routes = raw.shape[0], actions.shape[1]
            if not passages:
                passages.append(render(tokens[0].cpu(), actions[0, 0], min(args.passage, config.length)))
            previous = raw[:, :-1].astype(np.int16)
            following = raw[:, 1:].astype(np.int16)
            marked = actions[..., :-1]
            classified_emissions += int(marked.sum())
            letters = lambda x: ((x >= 48) & (x <= 57)) | ((x >= 65) & (x <= 90)) | ((x >= 97) & (x <= 122))
            spaces = lambda x: np.isin(x, np.frombuffer(b" \t\n\r\v\f", dtype=np.uint8))
            pw, fw = letters(previous), letters(following)
            ps, fs = spaces(previous), spaces(following)
            flags = dict(word_end=pw & ~fw, word_start=(~pw) & fw, inside_word=pw & fw,
                         after_space=ps, before_space=fs, before_newline=following == 10,
                         after_punctuation=(~pw) & (~ps))
            for key, flag in flags.items():
                emitted[key] += int((marked & flag[:, None, :]).sum())
                chance[key] += int(flag.sum())
            positions += batches * (config.length - 1)
            total_positions += batches * routes * (config.length - 1)
            ends = [np.flatnonzero(row) + 1 for route in actions for row in route]
            for indices in ends:
                interval = np.diff(indices, prepend=0)
                patches.append(interval)
                emission_count += interval.size

    total = classified_emissions
    summary = dict(
        run=str(run), checkpoint=str(Path(args.checkpoint) if args.checkpoint else run / "weights.pt"), seed=args.seed, window_offsets=chosen.tolist(), windows=len(chosen), routes=len(chosen) * config.group_size,
        emissions=emission_count,
        classified_emissions=classified_emissions,
        eligible_positions=total_positions,
        rate=classified_emissions / total_positions if total_positions else 0.,
        categories={key: dict(observed=emitted[key], chance_positions=chance[key],
                              observed_rate=emitted[key] / total if total else 0.,
                              chance_rate=chance[key] / positions if positions else 0.,
                              lift=(emitted[key] / total) / (chance[key] / positions)
                              if total and chance[key] else None)
                    for key in emitted},
        passage=passages[0] if passages else None,
    )
    lengths = np.concatenate(patches) if patches else np.empty(0)
    summary["patch_bytes"] = (dict(mean=float(lengths.mean()), median=float(np.median(lengths)),
                                   p90=float(np.quantile(lengths, .9)), one_byte=float(np.mean(lengths == 1)))
                              if lengths.size else dict(mean=None, median=None, p90=None, one_byte=None))
    print(json.dumps(summary, indent=2))
    print("\nmarked passage:\n" + (summary["passage"] or ""))
    out = Path(args.output) if args.output else run / "emission-placement.json"
    out.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
