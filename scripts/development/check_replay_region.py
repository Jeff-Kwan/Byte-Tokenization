"""Run an exact saved selected/reward region, optionally under Compute Sanitizer.

Use the run's frozen source first on PYTHONPATH when reproducing an older run.
This helper executes the native packed region (including configured compilation),
not a reconstruction of its historical graph-cache residency or replay history.
Snapshots are trusted local torch.save artifacts; never load untrusted snapshots.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import time
from types import SimpleNamespace

import torch


def restore_tree(value, device):
    """Restore tensor leaves without accidentally losing saved gradient flags."""
    if isinstance(value, torch.Tensor):
        return value.to(device).detach().requires_grad_(value.requires_grad)
    if isinstance(value, tuple):
        return tuple(restore_tree(x, device) for x in value)
    if isinstance(value, list):
        return [restore_tree(x, device) for x in value]
    if isinstance(value, dict):
        return {key: restore_tree(x, device) for key, x in value.items()}
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='flushed JSONL diagnostics')
    parser.add_argument('--backward', action='store_true', help='backpropagate mean selected byte NLL')
    parser.add_argument('--replay',action='store_true',help='capture selected forward/backward before testing; no inner fences during capture')
    parser.add_argument('--repetitions',type=int,default=1)
    args = parser.parse_args()
    snapshot = torch.load(args.snapshot, map_location='cpu', weights_only=False)
    if snapshot['region'] not in ('selected', 'reward'):
        raise ValueError('snapshot region must be selected or reward')
    if args.backward and snapshot['region'] != 'selected':
        raise ValueError('reward region is no-grad; --backward requires selected snapshot')
    if args.replay and (snapshot['region']!='selected' or not args.backward):
        raise ValueError('--replay requires selected --backward')
    if args.repetitions<1:raise ValueError('repetitions must be positive')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stream = args.output.open('w', buffering=1)

    def emit(event, **fields):
        stream.write(json.dumps(dict(event=event, time=time.time(), **fields)) + '\n')
        stream.flush()

    @contextmanager
    def phase(name):
        emit('enter', phase=name)
        torch.cuda.nvtx.range_push(name)
        try:
            yield
            torch.cuda.synchronize()
        except BaseException as error:
            emit('failed', phase=name, error=repr(error))
            raise
        finally:
            torch.cuda.nvtx.range_pop()
        emit('completed', phase=name)

    try:
        from experiments.experiment import models
        config = SimpleNamespace(**snapshot['config'])
        math_options = snapshot.get('math', {})
        tf32 = bool(math_options.get('matmul_tf32', math_options.get('tf32', False)))
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = bool(math_options.get('cudnn_tf32', tf32))
        with phase('restore_model'):
            instances = models(config, 'cuda')
            if len(instances) != 1:
                raise ValueError('region snapshot must identify one model')
            model = next(iter(instances.values()))
            model.load_state_dict(snapshot['model_state'])
            model.train()
            values = restore_tree(snapshot['args'], 'cuda')
        if len(values) != 6:
            raise ValueError('expected (tokens, fine, rows, masks, ablate, prepared)')
        tokens, fine, rows, masks, ablate, prepared = values
        kwargs = snapshot.get('kwargs', {})
        logical_rows = rows.numel()
        counts = masks.sum(-1).cpu().tolist()
        max_rows = kwargs.get('max_rows')
        # RewardGraphs pads rows only when bucket_reward_rows is configured.
        physical_rows = logical_rows
        if snapshot['region'] == 'reward' and getattr(config, 'bucket_reward_rows', False):
            physical_rows = min(1 << (logical_rows - 1).bit_length(),
                                max_rows or (1 << (logical_rows - 1).bit_length()))
            rows = torch.nn.functional.pad(rows, (0, physical_rows - logical_rows))
            masks = torch.nn.functional.pad(masks, (0, 0, 0, physical_rows - logical_rows))
        emit('inputs', region=snapshot['region'], token_shape=list(tokens.shape),
             fine_shape=list(fine.shape), logical_rows=logical_rows,
             physical_rows=physical_rows, slots=snapshot['slots'], counts=counts,
             row_indices=values[2].cpu().tolist(), kwargs=kwargs,
             tf32=tf32, autocast='bfloat16', compile=getattr(config, 'compile', False))
        # Wrap outer region methods, leaving their tensor computations intact.
        # forward_prepared is called directly, so module forward hooks miss it.
        pool = model.pooling[0]
        original_pool = pool.forward_prepared
        def pool_forward(*a, **k):
            if args.replay:return original_pool(*a,**k)
            with phase('pool'):
                return original_pool(*a, **k)
        pool.forward_prepared = pool_forward
        original_merge = model.merge.forward
        def merge_forward(*a, **k):
            if args.replay:return original_merge(*a,**k)
            with phase('fusion'):
                return original_merge(*a, **k)
        model.merge.forward = merge_forward
        if model.post is not None:
            original_post = model.post.forward
            def post_forward(*a, **k):
                if args.replay:return original_post(*a,**k)
                with phase('post_decoder'):
                    return original_post(*a, **k)
            model.post.forward = post_forward
        objective_name = '_packed_byte_objective' if hasattr(model, '_packed_byte_objective') else '_byte_objective'
        original_objective = getattr(model, objective_name)
        def objective(*a, **k):
            if args.replay:return original_objective(*a,**k)
            with phase('readout_ce'):
                return original_objective(*a, **k)
        setattr(model, objective_name, objective)
        def run_stage(index, sequence):
            with phase(f'coarse_stage_{index}'):
                return model.stages[index](sequence)
        run_stage.coarse_bucket_size = getattr(config, 'coarse_bucket_size', 1024)
        context = torch.no_grad() if snapshot['region'] == 'reward' else nullcontext()
        with phase('input_fence'):
            pass
        with context, torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=math_options.get('cache_enabled', True)):
            replay=None
            if args.replay:
                from experiments.region_graph import SelectedRegion,capture_region
                region=SelectedRegion(model,snapshot['slots'],ablate,kwargs.get('identity_rows',False))
                replay=capture_region(region,(tokens,fine,rows,masks,*(prepared or ())))
            for repetition in range(args.repetitions):
                emit('iteration',index=repetition,replay=args.replay)
                model.zero_grad(set_to_none=True)
                for value in (fine,*(prepared or ())):value.grad=None
                with phase(snapshot['region'] + '_forward'):
                    if replay is not None:
                        costs=replay(tokens,fine,rows,masks,*(prepared or ()))
                        output=(region.scores,costs)
                    else:
                        output = model._packed_route_objective(
                            tokens, fine, rows, masks, run_stage, ablate,
                            slots=snapshot['slots'], prepared=prepared,
                            identity_rows=kwargs.get('identity_rows', False))
                if args.backward:
                    with phase('backward'):
                        output[1][:logical_rows].mean().backward()
        emit('success', output_shapes=[list(x.shape) for x in output],
             output_means=[x[:logical_rows].detach().float().mean().item() for x in output],
             peak_allocated_bytes=torch.cuda.max_memory_allocated(),
             peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except BaseException as error:
        emit('error', error=repr(error))
        raise
    finally:
        stream.close()


if __name__ == '__main__':
    main()
