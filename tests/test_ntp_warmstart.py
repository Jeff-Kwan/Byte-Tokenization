import copy
import torch
from experiments.experiment import models,initialize_tokenizer
from experiments.hierarchy_readiness import config


def test_warmstart_scope_and_ntp_only_gradients(tmp_path):
    c=config();c.compile=False;c.coarse_mixer='swa';c.scale_integration='film'
    c.group_size=1;c.lambda_route=0;c.lambda_emit=0;c.lambda_gate_confidence=0
    torch.manual_seed(19);name,m=next(iter(models(c,torch.device('cpu')).items()))
    initial=copy.deepcopy(m.state_dict());source={k:v+1 for k,v in initial.items()}
    path=tmp_path/'weights.pt';torch.save({name:source},path)
    report=initialize_tokenizer({name:m},path)
    for key,value in m.state_dict().items():
        torch.testing.assert_close(value,source[key] if key in report['loaded'][name] else initial[key])
    assert all(not p.requires_grad for p in m.gates.parameters())
    # Dense causal SDPA oracle: CPU FlexAttention has no backward support.
    from model.local_attention import LocalAttention
    for module in m.modules():
        if isinstance(module,LocalAttention):
            module.attention=lambda q,k,v,**kwargs: torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True)
    x=torch.randint(256,(2,32));r=m(x,1)
    torch.testing.assert_close(r['loss'],r['byte_loss'])
    assert r['route_loss']==0 and r['unique_routes']==2
    r['loss'].backward()
    assert all(p.grad is None for p in m.gates.parameters())
    assert m.embedding.weight.grad is not None
