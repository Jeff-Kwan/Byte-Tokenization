import argparse
import json
from pathlib import Path
from experiments.experiment import models,make_optimizer
from experiments.prepare_pg19_fusion_queue import VARIANTS


def test_fusion_queue_has_only_requested_scientific_differences():
    configs=[json.loads(Path(f'configs/pg19-128d-fusion-{name}.json').read_text()) for name in VARIANTS]
    allowed={'output','scale_integration','lambda_gate_confidence'}
    common={k:v for k,v in configs[0].items() if k not in allowed}
    for c in configs:
        assert {k:v for k,v in c.items() if k not in allowed}==common
        assert (c['width'],c['head_dim'],c['length'],c['batch_size'],c['group_size'])==(128,32,16384,16,3)
        assert c['emission_ceiling']==.5 and c['filter_all_nul_windows']
        assert c['epochs']==1 and c['lambda_emit']==.1
        assert not c['detailed_replay_logging']
        m=next(iter(models(argparse.Namespace(**dict(c,compile=False,fused_regions=False)),'cpu').values()))
        optimizer=make_optimizer(m,c['lr'],c['gate_lr_multiplier'],weight_decay=c['weight_decay'])
        groups={id(p):g for g in optimizer.param_groups for p in g['params']}
        assert groups[id(m.gates[0].bias)]['weight_decay']==0
        assert groups[id(m.merge.skip_norm.weight)]['weight_decay']==0
        assert groups[id(m.gates[0].weight)]['weight_decay']==.1
    assert [c['scale_integration'] for c in configs]==['film','co-modulation','slot-flex','film']
    assert [c['lambda_gate_confidence'] for c in configs]==[0,0,0,.1]
