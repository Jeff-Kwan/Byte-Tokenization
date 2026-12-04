"""Frozen predictor cost anchors and the hierarchy's accepted work features."""
import json
import math
import os
from pathlib import Path

import torch


def work_features(model):
    """The accepted predictor work proxy; shared by preparation and validation."""
    return dict(
        coarse_parameters=sum(p.numel() for p in model.stages[1].parameters()),
        coarse_width=model.coarse_dim,
        coarse_layers=len(model.stages[1]),
        byte_parameters=(sum(p.numel() for p in model.post.parameters()) if model.post is not None else 0)
            + sum(p.numel() for p in model.readout.parameters())
            + (sum(p.numel() for p in model.merge.parameters()) if model.merge is not None else 0),
    )


def artifact_identity(model):
    """Cheap setup metadata, without component measurements or state transfers."""
    device = next(model.parameters()).device
    # These are model-owned execution choices, never transient mask/cache sizes.
    fields = ('heads', 'head_dim', 'window', 'position_encoding', 'backend', 'tile',
              'slots_per_patch', 'attention_block_size', 'eps', 'normalized_shape',
              'dropout', 'approximate', 'inplace', 'fused_regions', 'use_compile',
              'compile_preparation')
    execution = []
    for name, module in model.named_modules():
        options = {key: value for key in fields if key in vars(module)
                   for value in (vars(module)[key],)
                   if value is None or isinstance(value, (bool, int, float, str, tuple, list))}
        execution.append(dict(name=name, type=type(module).__module__+'.'+type(module).__qualname__,
                              options=json.loads(json.dumps(options))))
    workspace = os.environ.get('TORCH_CUBLAS_WORKSPACE_CACHE', '0')
    # Match c10 check_env: only 1/true enables the legacy workspace cache.
    workspace = str(int(workspace == '1' or workspace.lower() == 'true'))
    backend = dict(cuda=torch.version.cuda, cublas_workspace_cache=workspace,
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        flash_sdp=torch.backends.cuda.flash_sdp_enabled(),
        math_sdp=torch.backends.cuda.math_sdp_enabled(),
        mem_efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled(),
        cudnn_sdp=torch.backends.cuda.cudnn_sdp_enabled())
    return dict(work_features=work_features(model), model_execution=execution, backend=backend,
        model_parameter_shapes={name: list(p.shape) for name, p in model.named_parameters()},
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device))


class PredictorCosts:
    def __init__(self, model, path, regions, *, execution_protocol=None):
        if not path:
            raise ValueError(
                'Hierarchy replay requires --replay-costs with offline selected/reward '
                'anchors. Training resolves them automatically at setup; direct runtime '
                'callers can prepare them with diagnostics.replay_costs.')
        self.values = json.loads(Path(path).read_text())
        self.execution_protocol=execution_protocol
        expected=execution_protocol or 'separate-predictors'
        if expected not in ('separate-predictors','reward-first-shared-training-v1'):
            raise ValueError('unknown replay execution protocol')
        if self.values.get('execution_protocol','separate-predictors')!=expected:
            raise ValueError('replay costs describe a different execution protocol')
        if self.values.get('status') != 'measured':
            raise ValueError('replay cost artifact must be complete (status=measured)')
        identity = artifact_identity(model)
        for field, expected in identity.items():
            if self.values.get(field) != expected:
                raise ValueError(f'incompatible replay cost artifact {field}; prepare matching offline anchors')
        for name in regions:
            anchor = self.values.get('regions', {}).get(name)
            if anchor is None:
                raise ValueError(f'replay cost artifact has no {name!r} region')
            capacity = anchor.get('capacity', ())
            if len(capacity) != 3 or any(type(x) is not int or x <= 0 for x in capacity):
                raise ValueError(f'invalid {name} cost capacity')
            for field in ('native_ms', 'replay_ms', 'capture_ms', 'retire_ms'):
                value = anchor.get(field)
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError(f'invalid {name} {field}; expected finite nonnegative milliseconds')
        if execution_protocol=='reward-first-shared-training-v1':
            for name in regions:
                anchor=self.values['regions'][name]
                for role in ('reward','ntp'):
                    row=anchor.get('roles',{}).get(role)
                    if row is None:
                        raise ValueError(f'missing {name}/{role} shared-provider anchors')
                    for field in ('native_ms','replay_ms'):
                        value=row.get(field)
                        if type(value) not in (int,float) or not math.isfinite(value) or value<0:
                            raise ValueError(f'invalid {name}/{role}/{field}')
                if any(anchor[field]!=anchor['roles']['ntp'][field] for field in ('native_ms','replay_ms')):
                    raise ValueError('scalar anchor must equal full-training NTP role')
        for field, value in identity['work_features'].items():
            setattr(self, field, value)

    def work(self, capacity):
        rows, length, coarse = capacity
        # Accepted parameter-linear + global-attention work proxy, unchanged.
        return max(1., rows * (2 * length * self.byte_parameters +
                    2 * coarse * self.coarse_parameters +
                    4 * coarse * coarse * self.coarse_width * self.coarse_layers))

    def get(self, region, capacity, role=None):
        anchor = self.values['regions'][region]
        ratio = self.work(capacity) / self.work(tuple(anchor['capacity']))
        row=anchor if role is None else anchor.get('roles',{}).get(role)
        if row is None:
            raise ValueError('request role has no frozen cost anchor')
        return row['native_ms'] * ratio, row['replay_ms'] * ratio, anchor['capture_ms']

    def retire(self, region):
        return self.values['regions'].get(region, {}).get('retire_ms', 0.)
