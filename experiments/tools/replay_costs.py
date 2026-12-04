"""Resolve frozen replay costs, calibrating once in an isolated setup worker."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from model.runtime.execution import shared_pool_eligible
from model.runtime.replay_costs import PredictorCosts, artifact_identity


def ensure_replay_costs(model, config):
    if getattr(config, 'native_variable_regions', False):
        return None
    if not model.gates or not config.cuda_graph_backbone:
        return config.replay_costs
    shared = shared_pool_eligible(config)
    protocol = 'reward-first-shared-training-v1' if shared else 'separate-predictors'
    regions = ['selected'] + (['reward'] if config.cuda_graph_reward and not shared else [])

    def suitable(path):
        if not path:
            return False
        try:
            PredictorCosts(model, path, regions, execution_protocol=protocol)
        except (OSError, ValueError, KeyError, TypeError):
            return False
        return True

    if suitable(config.replay_costs):
        return str(Path(config.replay_costs).resolve())
    # Batch and protocol affect the anchors; RNG/optimizer/training state lives
    # exclusively in the parent and is never passed through calibration.
    identity = dict(model=artifact_identity(model), protocol=protocol,
        batch_size=config.microbatch_size or config.batch_size,
        length=config.length, group_size=config.group_size,
        bucket=config.coarse_bucket_size,
        bucket_reward_rows=config.bucket_reward_rows)
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    import os
    cache = Path(os.environ.get('BYTE_REPLAY_COST_CACHE', Path(__file__).resolve().parents[2] / 'cache/replay-costs'))
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / (digest + '.json')
    if suitable(destination):
        return str(destination.resolve())
    print('Preparing replay costs (isolated setup): ' + str(destination), flush=True)
    with tempfile.TemporaryDirectory(prefix='prepare-', dir=cache) as temporary:
        temporary = Path(temporary)
        saved = dict(vars(config))
        saved.update(batch_size=identity['batch_size'], microbatch_size=None)
        config_path = temporary / 'config.json'
        config_path.write_text(json.dumps(saved, indent=2)+'\n')
        candidate = temporary / 'costs.json'
        subprocess.run([sys.executable, '-u', '-m', 'diagnostics.replay_costs',
            '--config', str(config_path), '--output', str(candidate),
            '--execution-protocol', protocol], check=True)
        # Never publish partial, foreign-device or otherwise incompatible data.
        PredictorCosts(model, candidate, regions, execution_protocol=protocol)
        candidate.replace(destination)
    return str(destination.resolve())
