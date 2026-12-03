"""Top-k byte generation after a random validation passage."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.data import open_bytes, offsets, book_windows
from experiments.tools.config import load_config
from experiments.tools.model_factory import models
from experiments.tools.scoring import autocast


@torch.inference_mode()
def generate(model, prompt, new_bytes, context_length, top_k=4, seed=1234):
    """Return continuation bytes, using p>=0.5 routing and last-position logits.

    No KV cache: recompute the current context. Fixed right padding avoids a new
    fine-layer shape at every byte. Beyond the context limit, slide the window
    and recompute routing/positions. Sample from the top-k next-byte logits at
    temperature 1, using a local RNG so generation does not change global RNG.
    """
    if new_bytes < 0 or context_length < 1:
        raise ValueError('new_bytes must be nonnegative and context_length positive')
    if not prompt:
        raise ValueError('generation requires a nonempty prompt')
    if top_k < 1:
        raise ValueError('top_k must be positive')
    if not new_bytes:
        return b''
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    generated = bytearray()
    capacity = min(context_length, len(prompt) + new_bytes)
    tokens = torch.zeros(1, capacity, dtype=torch.long, device=device)
    valid = torch.empty(1, dtype=torch.long, device=device)
    # Keep history on device; the only per-byte readback is the selected byte.
    sequence = torch.tensor(list(prompt), dtype=torch.long, device=device)
    while len(generated) < new_bytes:
        length = min(sequence.numel(), capacity)
        tokens.zero_()
        tokens[0, :length].copy_(sequence[-length:])
        valid.fill_(length)
        with autocast(device):
            result = model(tokens, 1, threshold=.5, valid_lengths=valid)
        logits = result['logits'][0, 0, length-1].float()
        values, indices = logits.topk(min(top_k, logits.numel()))
        next_byte = indices[torch.multinomial(values.softmax(-1), 1, generator=rng)]
        value = int(next_byte.item())
        if not 0 <= value <= 255:
            raise ValueError('checkpoint readout predicts a non-byte token')
        generated.append(value)
        sequence = torch.cat((sequence[-context_length:], next_byte))
        del result
    return bytes(generated)


def validation_prompt(config, length, seed):
    """Uniform random byte offset among passages fitting within a validation book."""
    if length < 1:
        raise ValueError('prompt length must be positive')
    stream = open_bytes(config.data, 'validation')
    rng = np.random.default_rng(seed)
    if config.within_book:
        boundaries = np.load(Path(config.data)/'validation_offsets.npy', allow_pickle=False)
        # Reuse the dataset helper's offset validation before sampling.
        book_windows(config.data, 'validation', len(stream), max(len(stream), 1))
        choices = np.maximum(np.diff(boundaries).astype(np.int64)-length+1, 0)
        total = int(choices.sum())
        if not total:
            raise ValueError('no validation book can supply the requested prompt')
        draw = int(rng.integers(total))
        cumulative = choices.cumsum()
        book = int(np.searchsorted(cumulative, draw, side='right'))
        start = int(boundaries[book]) + draw - (int(cumulative[book-1]) if book else 0)
    else:
        start = offsets(stream, length, 1, rng)[0]
        book = None
    return bytes(stream[start:start+length]), dict(split='validation', byte_offset=start, book_index=book)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='saved run containing config.json and weights.pt')
    parser.add_argument('--checkpoint', type=Path, help='explicit checkpoint instead of RUN/weights.pt')
    parser.add_argument('--model-key', help='required when the checkpoint contains several models')
    parser.add_argument('--output', type=Path, required=True, help='new output directory, normally under runs/')
    parser.add_argument('--new-bytes', type=int, default=256)
    parser.add_argument('--prompt-bytes', type=int, default=512)
    parser.add_argument('--top-k', type=int, default=4, help='sample among the k highest next-byte logits')
    parser.add_argument('--seed', type=int, default=1234, help='validation passage and generation seed')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args(argv)
    if args.new_bytes < 1 or args.prompt_bytes < 1 or args.top_k < 1:
        parser.error('new-bytes, prompt-bytes and top-k must be positive')
    config = load_config(args.run/'config.json')
    if args.prompt_bytes > config.length:
        parser.error('prompt-bytes must not exceed the checkpoint context length')
    checkpoint = args.checkpoint or args.run/'weights.pt'
    torch.set_num_threads(config.cpu_threads or 1)
    torch.manual_seed(args.seed)
    instances = models(config, 'cpu')
    key = args.model_key
    if key is None:
        if len(instances) != 1:
            parser.error('choose --model-key from: '+', '.join(instances))
        key = next(iter(instances))
    if key not in instances:
        parser.error('unknown model-key; choose from: '+', '.join(instances))
    model = instances.pop(key)
    del instances
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = saved if all(isinstance(value, torch.Tensor) for value in saved.values()) else saved[key]
    model.load_state_dict(state)
    del state, saved
    if args.device == 'cuda':
        from cuda_runtime.backend_lifetime import install_backend_lifetime_guards
        install_backend_lifetime_guards()
    model = model.to(args.device).eval()
    prompt, source = validation_prompt(config, args.prompt_bytes, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(run=str(args.run.resolve()), checkpoint=str(checkpoint.resolve()), model_key=key,
                  decoding='top-k sampling', top_k=args.top_k, temperature=1,
                  emission_threshold=.5, seed=args.seed,
                  context_length=config.length, new_bytes=args.new_bytes,
                  samples={})
    continuation = generate(model, prompt, args.new_bytes, config.length, args.top_k, args.seed)
    (args.output/'validation-prompt.bin').write_bytes(prompt)
    (args.output/'validation-generated.bin').write_bytes(continuation)
    text = f'PROMPT:\n{prompt.decode("utf-8", errors="replace")}\n\nGENERATED:\n{continuation.decode("utf-8", errors="replace")}\n'
    (args.output/'validation.txt').write_text(text, encoding='utf-8')
    report['samples']['validation'] = dict(prompt_bytes=len(prompt), generated_bytes=len(continuation), source=source)
    print(f'validation: {args.output/"validation.txt"}', flush=True)
    (args.output/'generation.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
