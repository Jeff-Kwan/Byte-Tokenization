"""Configuration and runtime construction shared by measurement callers."""
from pathlib import Path
from model.runtime.backbone_graph import AttentionBackboneGraphs

CONFIG=Path(__file__).resolve().parents[1]/'configs/pg19-hierarchy-128d.json'


def config():
    from experiments.tools.config import load_config
    c=load_config(CONFIG)
    c.data=str((CONFIG.parents[1]/c.data).resolve())
    return c


def runtime(model,c):
    return AttentionBackboneGraphs(model,c.coarse_graph_cache,
        selected_replay=c.cuda_graph_selected,reward_replay=c.cuda_graph_reward,
        coarse_bucket_size=c.coarse_bucket_size,
        reward_cache=c.reward_graph_cache,reward_cache_gib=c.reward_graph_cache_gib,
        reward_admission_hits=c.reward_graph_admission_hits,bucket_reward_rows=c.bucket_reward_rows,
        reward_cache_policy='bucket')
