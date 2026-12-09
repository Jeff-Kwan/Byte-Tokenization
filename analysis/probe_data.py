"""Shared checkpoint inference and immutable cache I/O for analysis probes."""
import numpy as np
import torch
from experiments.data import open_bytes
from experiments.tools.evaluation import validation_batches
from experiments.tools.scoring import autocast


def probe_parser(description):
    """Shared input contract for the two emission-relative analyses."""
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=description)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--runs', type=Path, nargs='+', help='run directories with config.json and weights.pt')
    source.add_argument('--cache', type=Path, help='reuse a probe cache; performs no model inference')
    parser.add_argument('--checkpoints', type=Path, nargs='+', help='one explicit checkpoint per run')
    parser.add_argument('--model-keys', nargs='+', help='one model key per run; required for multi-model checkpoints')
    parser.add_argument('--labels', nargs='+', help='unique display label per run')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--windows', type=int, help='shared full validation windows (collection default 32)')
    parser.add_argument('--seed', type=int, help='collection seed (default 1234); cached geometry is immutable')
    parser.add_argument('--level', type=int, help='emission level, byte=0, middle=1 (collection default 0)')
    parser.add_argument('--threshold', type=float, help='deterministic emission threshold (collection default 0.5)')
    return parser


def project_policy(result, level, length):
    """Project one route's native decisions to raw bytes; absent decisions stay unavailable."""
    actions = result['actions'][level][:, 0]
    probabilities = result['probabilities'][level][:, 0]
    eligible = result['eligible'][level][:, 0]
    if 'byte_times' in result:
        times = result['byte_times'][level][:, 0]
    elif level == 0:
        times = torch.arange(length, device=actions.device).expand_as(actions)
    else:
        raise ValueError('upper policy needs explicit raw-byte decision timestamps')
    valid = eligible & (times >= 0) & (times < length)
    index = times.clamp(0, length-1).long()
    shape = (actions.size(0), length)
    def scatter(values):
        return values.new_zeros(shape).scatter_add_(1, index, values * valid)
    return dict(emissions=scatter(actions.to(torch.int64)).bool(),
                probabilities=scatter(probabilities), eligible=scatter(valid.to(torch.int64)).bool(),
                byte_times=times)


def probe_data(args):
    """Collect once, or load immutable aligned costs/masks/gate probabilities/raw bytes on CPU.

    This is inference I/O, not another analysis entrypoint. Both probes use the
    same validation sampler, checkpoint selection and cache/provenance contract.
    Configured B/T and model implementations are preserved; dummy final rows use
    the production validation mask. One deterministic route avoids duplicate work.
    """
    import hashlib
    import json
    from pathlib import Path

    def sha(path):
        digest = hashlib.sha256()
        with Path(path).open('rb') as file:
            for block in iter(lambda: file.read(1024 * 1024), b''):
                digest.update(block)
        return digest.hexdigest()

    def load(cache):
        meta = json.loads((cache / 'probe-manifest.json').read_text())
        if meta.get('schema') not in ('byte-emission-probe-v1', 'byte-emission-probe-v2') or not meta.get('models'):
            raise ValueError('unsupported probe cache schema')
        level = meta.get('level', 0)
        if type(level) is not int or level < 0 or (meta['schema'] == 'byte-emission-probe-v1' and level != 0):
            raise ValueError('invalid cached emission level')
        raw = np.load(cache / 'tokens.npy', allow_pickle=False)
        if raw.ndim != 2 or raw.dtype != np.uint8 or raw.shape != (meta['window_count'], meta['window_length']):
            raise ValueError('invalid cached token geometry')
        arrays = {}
        for entry in meta['models']:
            with np.load(cache / entry['arrays'], allow_pickle=False) as archive:
                if meta['schema'] == 'byte-emission-probe-v2' and not {'eligible', 'probabilities', 'byte_times', 'native_eligible'} <= set(archive.files):
                    raise ValueError('v2 cache requires explicit native eligibility and timestamps')
                times = archive['byte_times'] if 'byte_times' in archive else None
                native = archive['native_eligible'] if 'native_eligible' in archive else None
                costs, masks = archive['costs'], archive['emissions']
                probabilities = archive['probabilities'] if 'probabilities' in archive else None
                eligible = archive['eligible'] if 'eligible' in archive else np.ones(raw.shape, dtype=bool)
            if costs.shape != raw.shape or masks.shape != raw.shape or masks.dtype != np.bool_:
                raise ValueError('probe arrays must match the shared [windows, bytes] tokens')
            if not np.isfinite(costs).all():
                raise ValueError('nonfinite byte costs in probe cache')
            if entry['label'] in arrays:
                raise ValueError('duplicate probe label')
            if probabilities is not None and (probabilities.shape != raw.shape or
                    not np.isfinite(probabilities).all() or
                    np.any((probabilities < 0) | (probabilities > 1))):
                raise ValueError('gate probabilities must be finite aligned arrays in [0,1]')
            if eligible.shape != raw.shape or eligible.dtype != np.bool_ or np.any(masks & ~eligible):
                raise ValueError('invalid cached policy eligibility')
            if times is not None or native is not None:
                if times is None or native is None or times.ndim != 2 or times.shape != native.shape or times.shape[0] != len(raw) or native.dtype != np.bool_ or not np.issubdtype(times.dtype, np.integer):
                    raise ValueError('invalid native policy timestamp geometry')
                mapped = np.zeros(raw.shape, dtype=bool)
                for row, (position, available) in enumerate(zip(times, native)):
                    observed = position[available]
                    if np.any((observed < 0) | (observed >= raw.shape[1])) or np.any(observed[1:] <= observed[:-1]):
                        raise ValueError('eligible native timestamps must be unique increasing raw-byte positions')
                    mapped[row, observed] = True
                if not np.array_equal(mapped, eligible):
                    raise ValueError('native timestamps disagree with projected eligibility')
            arrays[entry['label']] = dict(costs=costs, emissions=masks, probabilities=probabilities, eligible=eligible,
                                          byte_times=times, native_eligible=native)
        return meta, raw, arrays

    args.output.mkdir(parents=True, exist_ok=True)
    if args.cache is not None:
        if any(value is not None for value in (args.checkpoints, args.model_keys, args.labels)):
            raise ValueError('checkpoint/key/label overrides apply to --runs only')
        cached = load(args.cache)
        meta = cached[0]
        if getattr(args, 'level', None) is not None and args.level != meta.get('level', 0):
            raise ValueError('cached emission level is immutable; collect a new cache')
        if args.seed is not None and args.seed != meta['seed']:
            raise ValueError('cached collection seed is immutable; collect a new cache')
        if args.windows is not None and args.windows != meta['window_count']:
            raise ValueError('cached window selection is immutable; collect a new cache')
        if args.threshold is not None and args.threshold != meta['policy']['threshold']:
            raise ValueError('cached emission threshold is immutable; collect a new cache')
        return cached
    level = 0 if getattr(args, 'level', None) is None else args.level
    if level < 0:
        raise ValueError('emission level must be nonnegative')
    count = 32 if args.windows is None else args.windows
    threshold = .5 if args.threshold is None else args.threshold
    if count < 1 or not 0 <= threshold <= 1:
        raise ValueError('positive windows and threshold in [0,1] required')
    from experiments.tools.config import load_config
    from experiments.tools.model_factory import models
    from experiments.data import book_windows
    runs = args.runs
    for name in ('checkpoints', 'model_keys', 'labels'):
        values = getattr(args, name)
        if values is not None and len(values) != len(runs):
            raise ValueError(f'--{name.replace("_", "-")} needs one value per run')
    labels = args.labels or [path.name for path in runs]
    if len(set(labels)) != len(labels):
        raise ValueError('run basenames are not unique; provide unique --labels')
    cache = args.output / 'cache'
    if cache.exists():
        raise FileExistsError(f'{cache} already exists; use --cache to reuse it')
    configs = [load_config(run / 'config.json') for run in runs]
    first = configs[0]
    corpus = Path(first.data) / 'validation.bin'
    signature = (corpus.resolve(), first.length, first.within_book)
    for config in configs[1:]:
        if ((Path(config.data) / 'validation.bin').resolve(), config.length, config.within_book) != signature:
            raise ValueError('matched comparison requires the same validation corpus/window length/tiling')
    stream = open_bytes(first.data, 'validation')
    candidates = ([start for start, n in book_windows(first.data, 'validation', len(stream), first.length).items()
                   if n == first.length] if first.within_book else
                  list(range(0, len(stream)-first.length+1, first.length)))
    if len(candidates) < count:
        raise ValueError(f'only {len(candidates)} full windows available; requested {count}')
    seed = 1234 if args.seed is None else args.seed
    starts = np.random.default_rng(seed).choice(candidates, count, replace=False).tolist()
    raw = np.stack([stream[start:start+first.length] for start in starts])
    cache.mkdir()
    np.save(cache / 'tokens.npy', raw, allow_pickle=False)
    meta = dict(schema='byte-emission-probe-v2', split='validation', seed=seed, level=level,
                policy=dict(kind='deterministic-threshold', threshold=threshold),
                data=dict(path=str(corpus.resolve()), sha256=sha(corpus)),
                starts=starts, window_length=first.length, window_count=len(starts),
                bytes=int(raw.size), models=[])
    torch.set_num_threads(1)
    from cuda_runtime.backend_lifetime import install_backend_lifetime_guards
    install_backend_lifetime_guards()
    for i, (run, config, label) in enumerate(zip(runs, configs, labels)):
        checkpoint = args.checkpoints[i] if args.checkpoints else run / 'weights.pt'
        instances = models(config, 'cpu')
        key = args.model_keys[i] if args.model_keys else None
        if key is None:
            if len(instances) != 1:
                raise ValueError('multi-model run requires --model-keys')
            key = next(iter(instances))
        if key not in instances:
            raise ValueError(f'unknown model key {key!r}; choices: {list(instances)}')
        model = instances.pop(key)
        del instances
        if level >= len(model.gates):
            raise ValueError(f'emission level {level} unavailable; model has {len(model.gates)} gates')
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        state = saved if all(isinstance(value, torch.Tensor) for value in saved.values()) else saved[key]
        model.load_state_dict(state)
        del saved, state
        model = model.to('cuda').eval()
        costs, masks, probabilities, eligibility, native_times, native_eligible = [], [], [], [], [], []
        with torch.no_grad():
            for _, tokens, valid, lengths in validation_batches(config, stream, starts, [first.length]*len(starts), 'cuda'):
                with autocast(torch.device('cuda')):
                    result = model(tokens, 1, threshold=threshold, valid_lengths=valid)
                n = len(lengths)
                costs.append(result['byte_costs'][:n, 0].float().cpu().numpy())
                chosen = project_policy(result, level, first.length)
                masks.append(chosen['emissions'][:n].cpu().numpy())
                probabilities.append(chosen['probabilities'][:n].float().cpu().numpy())
                eligibility.append(chosen['eligible'][:n].cpu().numpy())
                native_times.append(chosen['byte_times'][:n].cpu().numpy())
                native_eligible.append(result['eligible'][level][:n, 0].cpu().numpy())
                del result
        filename = f'model-{i:03d}.npz'
        slots = max(a.shape[1] for a in native_times)
        pad = lambda arrays, value: np.concatenate([np.pad(a, ((0,0),(0,slots-a.shape[1])), constant_values=value) for a in arrays])
        np.savez_compressed(cache / filename, costs=np.concatenate(costs), emissions=np.concatenate(masks),
                            probabilities=np.concatenate(probabilities), eligible=np.concatenate(eligibility),
                            byte_times=pad(native_times, -1), native_eligible=pad(native_eligible, False))
        meta['models'].append(dict(label=label, run=str(run.resolve()), checkpoint=str(checkpoint.resolve()),
            checkpoint_sha256=sha(checkpoint), config_sha256=sha(run / 'config.json'), model_key=key, arrays=filename))
        print(f'{label}: collected {len(starts)} validation windows', flush=True)
        del model
        torch.cuda.empty_cache()
    (cache / 'probe-manifest.json').write_text(json.dumps(meta, indent=2)+'\n')
    return load(cache)
